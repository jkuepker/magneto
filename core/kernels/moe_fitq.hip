// kernels/moe_fitq.hip — IEEE-Strict `gfx1201` (RDNA 4, wave32) FITQ v1.0 Decode, Conformance,
// Rotation+A8 Quantizer, Grouped MoE SIMT (`v_dot4_i32_iu8`), and Lookup-Table Kernels.
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`) by `cmake/HipR9700.cmake`.
// Zero register spills (`PRIV=0, VSP=0, SSP=0`), `rows_exact` 0-bit-diff (`R=1..16`), and
// 100% bit-exact conformance with FITQ v1.0 (`FORMAT.md`) across all 7 code types (`t2`..`t6`),
// `plain8`, `int8row`, `packedrow`, and all power-of-2 rotations `rot_in` in [1..4096], `rot_out` in [1..128].

#include "fitq_device.cuh"
#include "fitq_p30_decode.hpp"
#include "fitq_p30w2_moe.hpp"
#include "fitq_p31_moe.hpp"
#include <atomic>
#include <cstdlib>

namespace magneto::kernels {

using namespace fitq_dev;

namespace {

// ============================================================================
// 1. General Ring Decoder (Arbitrary `nvals = 32*m`, Used for G0 & `packedrow`)
// ============================================================================

__device__ __forceinline__ uint32_t ring_window_dev(const uint32_t* __restrict__ w,
                                                    uint32_t B,
                                                    uint32_t e,
                                                    uint32_t L) {
    // s0 = (e - L) mod B (B <= 256*12 = 3072, always fits in u32 cleanly)
    const uint32_t s0 = (e + B - L) % B;
    uint32_t s = 0u;
    // Fast path when B is a multiple of 32 (all 256-value tiles and all non-padded rings)
    if ((B & 31u) == 0u) {
        const uint32_t nw = B >> 5;
        const uint32_t j0 = s0 >> 5;
        const uint32_t j1 = (j0 + 1u < nw) ? (j0 + 1u) : 0u;
        const uint32_t off = s0 & 31u;
        s = fitq_align_msb_window(w[j0], w[j1], off);
        if (L == 24u) s >>= 8;
        return s;
    }
    // Tail rings with pad bits (`t2p5` / `t3p5` with `r % 256 != 0`): exact bit-by-bit circular window
    for (uint32_t i = 0u; i < L; ++i) {
        uint32_t pos = s0 + i;
        if (pos >= B) pos -= B;
        const uint32_t bit = (w[pos >> 5] >> (31u - (pos & 31u))) & 1u;
        s = (s << 1) | bit;
    }
    return s;
}

template <int CT>
__device__ __forceinline__ uint32_t decode_ring_step_dev(const uint32_t* __restrict__ ring_w,
                                                         uint32_t n_steps,
                                                         uint32_t t) {
    using Tr = FitqTraits<CT>;
    const uint32_t B_c = n_steps * Tr::kS;
    const uint32_t x   = ring_window_dev(ring_w, B_c, (t + 1u) * Tr::kS, Tr::kL);
    const uint32_t ph  = t & 3u;
    if constexpr (!Tr::kSplit) {
        return word_syav_dev(x, ph);
    } else {
        const uint32_t W_c = (B_c + 31u) >> 5;
        const uint32_t* wf = ring_w + W_c;
        const uint32_t cv  = Tr::kQ2 ? coarse_q2_dev(x, ph) : coarse_q3_dev(x, ph);
        uint32_t fv = 0u;
        if constexpr (Tr::kF == 2u) {
            fv = (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
        } else if constexpr (Tr::kF == 3u) {
            const uint32_t g = t >> 3;
            const uint32_t s = t & 7u;
            const uint32_t u0 = wf[3u * g + 0u];
            const uint32_t u1 = wf[3u * g + 1u];
            const uint32_t u2 = wf[3u * g + 2u];
            if      (s == 0u) fv = u0 & 0x07070707u;
            else if (s == 1u) fv = (u0 >> 3) & 0x07070707u;
            else if (s == 2u) fv = u1 & 0x07070707u;
            else if (s == 3u) fv = (u1 >> 3) & 0x07070707u;
            else if (s == 4u) fv = u2 & 0x07070707u;
            else if (s == 5u) fv = (u2 >> 3) & 0x07070707u;
            else if (s == 6u) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            else              fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        } else {
            const uint32_t u = wf[t >> 1];
            fv = ((t & 1u) != 0u) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
        }
        return Tr::kSc * cv + Tr::kDelta * fv;
    }
}

template <int CT>
__global__ void k_fitq_decode_rings(const uint32_t* __restrict__ streams,
                                    uint8_t* __restrict__ q_out,
                                    uint32_t nvals,
                                    uint32_t ring_words,
                                    uint32_t num_rings) {
    const uint32_t ring_idx = blockIdx.x;
    if (ring_idx >= num_rings) return;
    const uint32_t n_steps = nvals >> 2;
    const uint32_t* rw = streams + static_cast<uint64_t>(ring_idx) * ring_words;
    uint32_t* dst32    = reinterpret_cast<uint32_t*>(q_out + static_cast<uint64_t>(ring_idx) * nvals);
    for (uint32_t t = threadIdx.x; t < n_steps; t += blockDim.x) {
        dst32[t] = decode_ring_step_dev<CT>(rw, n_steps, t);
    }
}

// ============================================================================
// 2. Fused Input Rotation `R_in` (`rot_in` 1..4096) + Dynamic A8 Quantizer (§9.2)
// ============================================================================
// 256 threads (8 waves) per token row.
// LDS: `smem[4096]` floats (16 KiB) + `red[8]` floats/ints -> 3-4 WGs/CU on gfx1201, PRIV=0!

__device__ __forceinline__ uint32_t pack4_i8(int32_t a, int32_t b, int32_t c, int32_t d) {
    return (static_cast<uint32_t>(a & 0xFF)) |
           (static_cast<uint32_t>(b & 0xFF) << 8) |
           (static_cast<uint32_t>(c & 0xFF) << 16) |
           (static_cast<uint32_t>(d & 0xFF) << 24);
}

__device__ __forceinline__ void block_hadamard_lds(float* __restrict__ smem,
                                                   uint32_t n_elems,
                                                   uint32_t block,
                                                   uint32_t tid) {
    if (block <= 1u) return;
    uint32_t step = 1u;
    if (block >= 128u && (n_elems & 127u) == 0u) {
        // Wave32 register+shfl butterfly for strides 1..64 (7 stages, ZERO LDS barriers!)
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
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

// Zero-LDS-Hadamard wave32-per-256-block `R_in` + A8 quantizer (`rot_in == 256`, `K <= 2304`, `K % 256 == 0`).
// Uses only 72 B LDS & 2 barriers total (vs 16 KiB & 12 barriers), 100% 0-bit-diff with `block_hadamard_lds`!
__device__ __forceinline__ void fitq_rot256_quant_row(const uint16_t* __restrict__ xr,
                                                      const uint32_t* __restrict__ sign_in_u32,
                                                      int8_t* __restrict__ ar,
                                                      float* __restrict__ amax_dst,
                                                      int32_t* __restrict__ sum_a_dst,
                                                      uint32_t n_waves) {
    __shared__ float   red_f[16];
    __shared__ int32_t red_i[16];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint4 raw = reinterpret_cast<const uint4*>(xr + wave * 256u)[lane];
    float v[8] = {
        bf_lo(raw.x), bf_hi(raw.x),
        bf_lo(raw.y), bf_hi(raw.y),
        bf_lo(raw.z), bf_hi(raw.z),
        bf_lo(raw.w), bf_hi(raw.w)
    };
    const uint32_t sw = sign_in_u32[wave * 8u + (lane >> 2)] >> ((lane & 3u) << 3);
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
        v[j] *= 0.0625f; // exact 1.0f / sqrtf(256.0f)
        lmax = fmaxf(lmax, fabsf(v[j]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    }
    if (lane == 0u) red_f[wave] = lmax;
    lds_barrier();

    float amax = red_f[0];
    for (uint32_t w = 1u; w < n_waves; ++w) {
        amax = fmaxf(amax, red_f[w]);
    }
    const float inv_s = 127.0f / amax;

    int32_t q[8];
    int32_t lsum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int32_t qi = static_cast<int32_t>(rintf(v[j] * inv_s));
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        q[j] = qi;
        lsum += qi;
    }
    uint2 packed;
    packed.x = pack4_i8(q[0], q[1], q[2], q[3]);
    packed.y = pack4_i8(q[4], q[5], q[6], q[7]);
    reinterpret_cast<uint2*>(ar + wave * 256u)[lane] = packed;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor(lsum, off);
    }
    if (lane == 0u) red_i[wave] = lsum;
    lds_barrier();

    if (tid == 0u) {
        int32_t sum_a = 0;
        for (uint32_t w = 0u; w < n_waves; ++w) sum_a += red_i[w];
        *amax_dst  = amax;
        *sum_a_dst = sum_a;
    }
}

__global__ __launch_bounds__(288, 4)
void k_fitq_rotate_quant_a8_fast256(const uint16_t* __restrict__ x_bf16,
                                    const uint32_t* __restrict__ sign_in_u32,
                                    int8_t* __restrict__ a_i8_out,
                                    float* __restrict__ amax_out,
                                    int32_t* __restrict__ sum_a_out,
                                    uint32_t M,
                                    uint32_t K) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    fitq_rot256_quant_row(x_bf16 + static_cast<uint64_t>(row) * K,
                          sign_in_u32,
                          a_i8_out + static_cast<uint64_t>(row) * K,
                          amax_out + row,
                          sum_a_out + row,
                          K >> 8);
}

// Zero-LDS-Hadamard `rot_in == 256` quantizer for wide K (`K = 3072` -> CHUNKS=1, `K = 9216` -> CHUNKS=3, 384T = 12 waves).
template <uint32_t CHUNKS_PER_WAVE>
__global__ __launch_bounds__(384, 2)
void k_fitq_rotate_quant_a8_fast256_wide(const uint16_t* __restrict__ x_bf16,
                                         const uint32_t* __restrict__ sign_in_u32,
                                         int8_t* __restrict__ a_i8_out,
                                         float* __restrict__ amax_out,
                                         int32_t* __restrict__ sum_a_out,
                                         uint32_t M,
                                         uint32_t K) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;

    __shared__ float   red_f[16];
    __shared__ int32_t red_i[16];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint16_t* xr  = x_bf16 + static_cast<uint64_t>(row) * K;
    int8_t*         ar  = a_i8_out + static_cast<uint64_t>(row) * K;

    float v[CHUNKS_PER_WAVE][8];
    float lmax = 1e-8f;

    #pragma unroll
    for (uint32_t c = 0u; c < CHUNKS_PER_WAVE; ++c) {
        const uint32_t blk = wave * CHUNKS_PER_WAVE + c;
        const uint4 raw = reinterpret_cast<const uint4*>(xr + blk * 256u)[lane];
        v[c][0] = bf_lo(raw.x); v[c][1] = bf_hi(raw.x);
        v[c][2] = bf_lo(raw.y); v[c][3] = bf_hi(raw.y);
        v[c][4] = bf_lo(raw.z); v[c][5] = bf_hi(raw.z);
        v[c][6] = bf_lo(raw.w); v[c][7] = bf_hi(raw.w);

        const uint32_t sw = sign_in_u32[blk * 8u + (lane >> 2)] >> ((lane & 3u) << 3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if ((sw >> j) & 1u) v[c][j] = -v[c][j];
        }
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const float a = v[c][j], b = v[c][j + 1];
            v[c][j] = a + b; v[c][j + 1] = a - b;
        }
        #pragma unroll
        for (int j = 0; j < 8; j += 4) {
            const float a0 = v[c][j], b0 = v[c][j + 2], a1 = v[c][j + 1], b1 = v[c][j + 3];
            v[c][j] = a0 + b0; v[c][j + 2] = a0 - b0;
            v[c][j + 1] = a1 + b1; v[c][j + 3] = a1 - b1;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = v[c][j], b = v[c][j + 4];
            v[c][j] = a + b; v[c][j + 4] = a - b;
        }
        #pragma unroll
        for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
            const bool hi = (lane & mask) != 0u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float b = __shfl_xor(v[c][j], static_cast<int>(mask));
                v[c][j] = hi ? (b - v[c][j]) : (v[c][j] + b);
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[c][j] *= 0.0625f;
            lmax = fmaxf(lmax, fabsf(v[c][j]));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    if (lane == 0u) red_f[wave] = lmax;
    lds_barrier();

    float amax = red_f[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 12u; ++w) amax = fmaxf(amax, red_f[w]);
    const float inv_s = 127.0f / amax;

    int32_t lsum = 0;
    #pragma unroll
    for (uint32_t c = 0u; c < CHUNKS_PER_WAVE; ++c) {
        const uint32_t blk = wave * CHUNKS_PER_WAVE + c;
        int32_t q[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int32_t qi = static_cast<int32_t>(rintf(v[c][j] * inv_s));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            q[j] = qi;
            lsum += qi;
        }
        uint2 packed;
        packed.x = pack4_i8(q[0], q[1], q[2], q[3]);
        packed.y = pack4_i8(q[4], q[5], q[6], q[7]);
        reinterpret_cast<uint2*>(ar + blk * 256u)[lane] = packed;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);
    if (lane == 0u) red_i[wave] = lsum;
    lds_barrier();

    if (tid == 0u) {
        int32_t sum_a = 0;
        #pragma unroll
        for (uint32_t w = 0u; w < 12u; ++w) sum_a += red_i[w];
        amax_out[row]  = amax;
        sum_a_out[row] = sum_a;
    }
}

// Fast 1-LDS-barrier `rot_in == 1024`, `K == 3072` (`wo_ud`) quantizer (384T = 3 groups x 4 waves, exact 0-bit-diff!).
__global__ __launch_bounds__(384, 2)
void k_fitq_rotate_quant_a8_fast1024_k3072(const uint16_t* __restrict__ x_bf16,
                                           const uint32_t* __restrict__ sign_in_u32,
                                           int8_t* __restrict__ a_i8_out,
                                           float* __restrict__ amax_out,
                                           int32_t* __restrict__ sum_a_out,
                                           uint32_t M) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;

    __shared__ float   s_buf[3][4][256]; // 12 KiB
    __shared__ float   red_f[12];
    __shared__ int32_t red_i[12];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;   // 0..11
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = wave >> 2;  // 0..2 (3 x 1024 chunks)
    const uint32_t gw   = wave & 3u;  // 0..3 (4 x 256 sub-chunks)

    const uint16_t* xr = x_bf16 + static_cast<uint64_t>(row) * 3072u;
    int8_t*         ar = a_i8_out + static_cast<uint64_t>(row) * 3072u;

    const uint4 raw = reinterpret_cast<const uint4*>(xr + wave * 256u)[lane];
    float v[8] = {
        bf_lo(raw.x), bf_hi(raw.x),
        bf_lo(raw.y), bf_hi(raw.y),
        bf_lo(raw.z), bf_hi(raw.z),
        bf_lo(raw.w), bf_hi(raw.w)
    };
    const uint32_t sw = sign_in_u32[wave * 8u + (lane >> 2)] >> ((lane & 3u) << 3);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if ((sw >> j) & 1u) v[j] = -v[j];
    }

    // Strides 1, 2, 4, 8, 16, 32, 64, 128 completely in registers + wave shfl_xor!
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float a0 = v[j], b0 = v[j + 2], a1 = v[j + 1], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        v[j] = a + b; v[j + 4] = a - b;
    }
    #pragma unroll
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
        const bool hi = (lane & mask) != 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float b = __shfl_xor(v[j], static_cast<int>(mask));
            v[j] = hi ? (b - v[j]) : (v[j] + b);
        }
    }

    // Single LDS exchange for final 4-point butterfly (strides 256 & 512)
    float* dst_s = &s_buf[grp][gw][lane * 8u];
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst_s[j] = v[j];
    lds_barrier();

    // Each thread owns 2 contiguous positions `i0 = gw*64 + lane*2` and `i0+1` across all 4 sub-blocks `sb=0..3`
    const uint32_t i0 = gw * 64u + lane * 2u;
    float out_v[2][4]; // [elem 0..1][sb 0..3]
    float lmax = 1e-8f;
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        const uint32_t idx = i0 + static_cast<uint32_t>(e);
        const float a0 = s_buf[grp][0][idx];
        const float a1 = s_buf[grp][1][idx];
        const float a2 = s_buf[grp][2][idx];
        const float a3 = s_buf[grp][3][idx];
        // Stride 256 then Stride 512 (exact IEEE order matching block_hadamard_lds!)
        const float b0 = a0 + a1, b1 = a0 - a1;
        const float b2 = a2 + a3, b3 = a2 - a3;
        out_v[e][0] = (b0 + b2) * 0.03125f; // 1.0f / sqrtf(1024.0f)
        out_v[e][1] = (b1 + b3) * 0.03125f;
        out_v[e][2] = (b0 - b2) * 0.03125f;
        out_v[e][3] = (b1 - b3) * 0.03125f;
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            lmax = fmaxf(lmax, fabsf(out_v[e][sb]));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    if (lane == 0u) red_f[wave] = lmax;
    lds_barrier();

    float amax = red_f[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 12u; ++w) amax = fmaxf(amax, red_f[w]);
    const float inv_s = 127.0f / amax;

    int32_t lsum = 0;
    #pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        int32_t q0 = static_cast<int32_t>(rintf(out_v[0][sb] * inv_s));
        int32_t q1 = static_cast<int32_t>(rintf(out_v[1][sb] * inv_s));
        if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
        lsum += q0 + q1;
        const uint16_t pack2 = static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                               (static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
        *reinterpret_cast<uint16_t*>(ar + grp * 1024u + static_cast<uint32_t>(sb) * 256u + i0) = pack2;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);
    if (lane == 0u) red_i[wave] = lsum;
    lds_barrier();

    if (tid == 0u) {
        int32_t sum_a = 0;
        #pragma unroll
        for (uint32_t w = 0u; w < 12u; ++w) sum_a += red_i[w];
        amax_out[row]  = amax;
        sum_a_out[row] = sum_a;
    }
}

// Fast 2-barrier `rot_in == 2048` quantizer (`NBLKS == 1` -> K=2048, `NBLKS == 2` -> K=4096):
//   Wave w runs 256-pt WHT in registers (zero LDS), swaps across 8 waves via one 8 KiB LDS pass,
//   runs final 8-pt WHT in registers and writes coalesced A8 directly from registers (0-bit-diff vs block_hadamard_lds).
template <uint32_t NBLKS>
__global__ __launch_bounds__(256, 2)
void k_fitq_rotate_quant_a8_fast2048(const uint16_t* __restrict__ x_bf16,
                                     const uint32_t* __restrict__ sign_in_u32,
                                     int8_t* __restrict__ a_i8_out,
                                     float* __restrict__ amax_out,
                                     int32_t* __restrict__ sum_a_out,
                                     uint32_t M) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;

    __shared__ float   s_buf[8][256];  // 8 KiB
    __shared__ float   red_f[8];
    __shared__ int32_t red_i[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K    = NBLKS * 2048u;
    const uint16_t* xr  = x_bf16 + static_cast<uint64_t>(row) * K;
    int8_t*         ar  = a_i8_out + static_cast<uint64_t>(row) * K;
    constexpr float kInvSqrt2048 = 0.02209708691207961f;  // 1.0f / sqrtf(2048.0f)

    float y[NBLKS][8];
    float lmax = 1e-8f;

    // Issue every block's activation + sign-word global loads up front (they do not depend on the LDS
    // exchange), so for `NBLKS == 2` block 1's loads overlap block 0's whole WHT instead of waiting
    // behind its `lds_barrier()`. No floating-point operation is touched.
    uint4    raw_all[NBLKS];
    uint32_t sw_all[NBLKS];
    #pragma unroll
    for (uint32_t blk = 0u; blk < NBLKS; ++blk) {
        raw_all[blk] = reinterpret_cast<const uint4*>(xr + blk * 2048u + wave * 256u)[lane];
        sw_all[blk]  = sign_in_u32[(blk * 64u) + wave * 8u + (lane >> 2)];
    }

    #pragma unroll
    for (uint32_t blk = 0u; blk < NBLKS; ++blk) {
        const uint4 raw = raw_all[blk];
        float v[8] = {
            bf_lo(raw.x), bf_hi(raw.x),
            bf_lo(raw.y), bf_hi(raw.y),
            bf_lo(raw.z), bf_hi(raw.z),
            bf_lo(raw.w), bf_hi(raw.w)
        };
        const uint32_t sw = sw_all[blk] >> ((lane & 3u) << 3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if ((sw >> j) & 1u) v[j] = -v[j];
        }
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const float a = v[j], b = v[j + 1];
            v[j] = a + b; v[j + 1] = a - b;
        }
        #pragma unroll
        for (int j = 0; j < 8; j += 4) {
            const float a0 = v[j], b0 = v[j + 2], a1 = v[j + 1], b1 = v[j + 3];
            v[j] = a0 + b0; v[j + 2] = a0 - b0;
            v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = v[j], b = v[j + 4];
            v[j] = a + b; v[j + 4] = a - b;
        }
        #pragma unroll
        for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
            const bool hi = (lane & mask) != 0u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float b = __shfl_xor(v[j], static_cast<int>(mask));
                v[j] = hi ? (b - v[j]) : (v[j] + b);
            }
        }
        float* dst_s = &s_buf[wave][lane * 8u];
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst_s[j] = v[j];
        lds_barrier();

        const float x0 = s_buf[0][tid], x1 = s_buf[1][tid], x2 = s_buf[2][tid], x3 = s_buf[3][tid];
        const float x4 = s_buf[4][tid], x5 = s_buf[5][tid], x6 = s_buf[6][tid], x7 = s_buf[7][tid];
        const float a0 = x0 + x1, a1 = x0 - x1;
        const float a2 = x2 + x3, a3 = x2 - x3;
        const float a4 = x4 + x5, a5 = x4 - x5;
        const float a6 = x6 + x7, a7 = x6 - x7;
        const float b0 = a0 + a2, b2 = a0 - a2;
        const float b1 = a1 + a3, b3 = a1 - a3;
        const float b4 = a4 + a6, b6 = a4 - a6;
        const float b5 = a5 + a7, b7 = a5 - a7;
        y[blk][0] = (b0 + b4) * kInvSqrt2048;
        y[blk][1] = (b1 + b5) * kInvSqrt2048;
        y[blk][2] = (b2 + b6) * kInvSqrt2048;
        y[blk][3] = (b3 + b7) * kInvSqrt2048;
        y[blk][4] = (b0 - b4) * kInvSqrt2048;
        y[blk][5] = (b1 - b5) * kInvSqrt2048;
        y[blk][6] = (b2 - b6) * kInvSqrt2048;
        y[blk][7] = (b3 - b7) * kInvSqrt2048;
        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) lmax = fmaxf(lmax, fabsf(y[blk][sb]));
        if constexpr (NBLKS > 1u) {
            if (blk + 1u < NBLKS) lds_barrier();
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    if (lane == 0u) red_f[wave] = lmax;
    lds_barrier();

    float amax = red_f[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) amax = fmaxf(amax, red_f[w]);
    const float inv_s = 127.0f / amax;

    int32_t lsum = 0;
    #pragma unroll
    for (uint32_t blk = 0u; blk < NBLKS; ++blk) {
        int8_t* dst = ar + blk * 2048u;
        #pragma unroll
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            int32_t qi = static_cast<int32_t>(rintf(y[blk][sb] * inv_s));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            lsum += qi;
            dst[sb * 256u + tid] = static_cast<int8_t>(qi);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);
    if (lane == 0u) red_i[wave] = lsum;
    lds_barrier();

    if (tid == 0u) {
        int32_t sum_a = 0;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) sum_a += red_i[w];
        amax_out[row]  = amax;
        sum_a_out[row] = sum_a;
    }
}

// Fused 4-slot rotate+quantize for non-stacked FITQ `in_proj` (wq/wk/wv/gate_r, K=2304, rot_in=256) in 1 launch!
__global__ __launch_bounds__(288, 4)
void k_fitq_rotate_quant_a8_quad(const uint16_t* __restrict__ x_q,
                                 const uint16_t* __restrict__ x_k,
                                 const uint16_t* __restrict__ x_v,
                                 const uint32_t* __restrict__ sin_q,
                                 const uint32_t* __restrict__ sin_k,
                                 const uint32_t* __restrict__ sin_v,
                                 const uint32_t* __restrict__ sin_gr,
                                 int8_t* __restrict__ a8_quad,
                                 float* __restrict__ amax_quad,
                                 int32_t* __restrict__ suma_quad,
                                 uint32_t M) {
    const uint32_t row  = blockIdx.x;
    const uint32_t slot = blockIdx.y;
    if (row >= M || slot >= 4u) return;

    const uint16_t* x_src = (slot == 1u) ? x_k : ((slot == 2u) ? x_v : x_q);
    const uint32_t* sin_p = (slot == 0u) ? sin_q
                          : ((slot == 1u) ? sin_k
                          : ((slot == 2u) ? sin_v : sin_gr));
    const uint64_t out_row = static_cast<uint64_t>(slot) * M + row;
    fitq_rot256_quant_row(x_src + static_cast<uint64_t>(row) * 2304u,
                          sin_p,
                          a8_quad + out_row * 2304u,
                          amax_quad + out_row,
                          suma_quad + out_row,
                          9u);
}

// Zero-LDS-Hadamard wave32-per-128-block per-expert `R_in` + A8 quantizer (`rot_in == 128`, `K <= 1152`, `K % 128 == 0`).
__global__ __launch_bounds__(288, 4)
void k_fitq_rotate_quant_a8_expert_fast128(const uint16_t* __restrict__ x_bf16,
                                           const int32_t* __restrict__ ids_or_off,
                                           bool is_grouped_off,
                                           uint32_t num_experts,
                                           const uint32_t* __restrict__ sign_in_table,
                                           int8_t* __restrict__ a_i8_out,
                                           float* __restrict__ amax_out,
                                           int32_t* __restrict__ sum_a_out,
                                           uint32_t total_pairs,
                                           uint32_t K) {
    const uint32_t row = blockIdx.x;
    if (row >= total_pairs) return;
    if (is_grouped_off && row >= static_cast<uint32_t>(ids_or_off[num_experts])) return;

    __shared__ float   red_f[16];
    __shared__ int32_t red_i[16];

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t n_waves = K >> 7;

    uint32_t e = 0u;
    if (!is_grouped_off) {
        e = static_cast<uint32_t>(ids_or_off[row]);
    } else {
        if (lane == 0u) {
            uint32_t lo = 0u, hi = num_experts;
            while (lo + 1u < hi) {
                const uint32_t mid = (lo + hi) >> 1;
                if (static_cast<uint32_t>(ids_or_off[mid]) <= row) lo = mid;
                else hi = mid;
            }
            e = lo;
        }
        e = __shfl(e, 0);
    }
    const uint32_t sign_stride = (K + 31u) >> 5;
    const uint32_t* sin_u32    = sign_in_table + static_cast<uint64_t>(e) * sign_stride;

    const uint16_t* xr = x_bf16 + static_cast<uint64_t>(row) * K;
    int8_t*         ar = a_i8_out + static_cast<uint64_t>(row) * K;

    const uint2 raw = reinterpret_cast<const uint2*>(xr + wave * 128u)[lane];
    float v0 = bf_lo(raw.x), v1 = bf_hi(raw.x);
    float v2 = bf_lo(raw.y), v3 = bf_hi(raw.y);
    const uint32_t sw = sin_u32[wave * 4u + (lane >> 3)] >> ((lane & 7u) << 2);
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
        const bool hi = (lane & mask) != 0u;
        const float b0 = __shfl_xor(v0, static_cast<int>(mask));
        const float b1 = __shfl_xor(v1, static_cast<int>(mask));
        const float b2 = __shfl_xor(v2, static_cast<int>(mask));
        const float b3 = __shfl_xor(v3, static_cast<int>(mask));
        v0 = hi ? (b0 - v0) : (v0 + b0);
        v1 = hi ? (b1 - v1) : (v1 + b1);
        v2 = hi ? (b2 - v2) : (v2 + b2);
        v3 = hi ? (b3 - v3) : (v3 + b3);
    }

    const float inv_h = 1.0f / sqrtf(128.0f);
    v0 *= inv_h; v1 *= inv_h; v2 *= inv_h; v3 *= inv_h;

    float lmax = fmaxf(fmaxf(1e-8f, fabsf(v0)), fmaxf(fabsf(v1), fmaxf(fabsf(v2), fabsf(v3))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    }
    if (lane == 0u) red_f[wave] = lmax;
    lds_barrier();

    float amax = red_f[0];
    for (uint32_t w = 1u; w < n_waves; ++w) amax = fmaxf(amax, red_f[w]);
    const float inv_s = 127.0f / amax;

    auto qclamp = [&](float x) -> int32_t {
        int32_t qi = static_cast<int32_t>(rintf(x * inv_s));
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        return qi;
    };
    const int32_t q0 = qclamp(v0), q1 = qclamp(v1), q2 = qclamp(v2), q3 = qclamp(v3);
    reinterpret_cast<uint32_t*>(ar + wave * 128u)[lane] = pack4_i8(q0, q1, q2, q3);

    int32_t lsum = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor(lsum, off);
    }
    if (lane == 0u) red_i[wave] = lsum;
    lds_barrier();

    if (tid == 0u) {
        int32_t sum_a = 0;
        for (uint32_t w = 0u; w < n_waves; ++w) sum_a += red_i[w];
        amax_out[row]  = amax;
        sum_a_out[row] = sum_a;
    }
}

// P17 W4 `MAGNETO_FITQ_ROT256_EXPERT_P17`: zero-LDS-Hadamard wave32 per-expert `rot_in == 256` quantizer for `K in {256, 512}`
// (`kWpp` = waves per pair: 1 => `K = 256`, 8 pairs / block; 2 => `K = 512`, 4 pairs / block; 256 threads = 8 waves).
// The 256-point strict Hadamard / scale / quantize chain is verbatim `fitq_rot256_quant_row` (itself 0-bit-diff vs
// `block_hadamard_lds` inside `k_fitq_rotate_quant_a8_expert`); `fmaxf` and wrapping int32 sums are order-independent, so the
// intra-/cross-wave reductions are exact. `K = 256` needs NO LDS and NO barrier; `K = 512` exchanges the 2 wave maxima / sums
// through `red_f` / `red_i` (2 `lds_barrier()`s reached by ALL 8 waves: invalid pairs (`row >= total_pairs`, or
// `row >= off[E]` with `is_grouped_off`) are PREDICATED, never returned, once past the block-uniform padding exit).
// Per-expert sign table stride `(K + 31) >> 5 == K / 32` words.
template <uint32_t kWpp>
__global__ __launch_bounds__(256, 4)
void k_fitq_rotate_quant_a8_expert_fast256(const uint16_t* __restrict__ x_bf16,
                                           const int32_t* __restrict__ ids_or_off,
                                           bool is_grouped_off,
                                           uint32_t num_experts,
                                           const uint32_t* __restrict__ sign_in_table,
                                           int8_t* __restrict__ a_i8_out,
                                           float* __restrict__ amax_out,
                                           int32_t* __restrict__ sum_a_out,
                                           uint32_t total_pairs) {
    static_assert(kWpp == 1u || kWpp == 2u, "kWpp must be 1 (K=256) or 2 (K=512)");
    constexpr uint32_t kK             = kWpp * 256u;
    constexpr uint32_t kPairsPerBlock = 8u / kWpp;
    if (blockIdx.x * kPairsPerBlock >= total_pairs) return; // block-uniform, before any barrier

    __shared__ float   red_f[8] __attribute__((unused));
    __shared__ int32_t red_i[8] __attribute__((unused));

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t pib  = wave / kWpp; // pair within the block
    const uint32_t sub  = wave % kWpp; // 256-chunk within the pair
    const uint32_t row  = blockIdx.x * kPairsPerBlock + pib;

    bool valid = row < total_pairs; // wave-uniform; both waves of a pair agree
    if (valid && is_grouped_off) valid = row < static_cast<uint32_t>(ids_or_off[num_experts]);

    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float lmax = 1e-8f;
    if (valid) {
        uint32_t e = 0u;
        if (!is_grouped_off) {
            e = static_cast<uint32_t>(ids_or_off[row]);
        } else {
            if (lane == 0u) {
                uint32_t lo = 0u, hi = num_experts;
                while (lo + 1u < hi) {
                    const uint32_t mid = (lo + hi) >> 1;
                    if (static_cast<uint32_t>(ids_or_off[mid]) <= row) lo = mid;
                    else hi = mid;
                }
                e = lo;
            }
            e = __shfl(e, 0);
        }
        const uint32_t* sin_u32 = sign_in_table + static_cast<uint64_t>(e) * (kK >> 5);
        const uint16_t* xr      = x_bf16 + static_cast<uint64_t>(row) * kK;

        const uint4 raw = reinterpret_cast<const uint4*>(xr + sub * 256u)[lane];
        v[0] = bf_lo(raw.x); v[1] = bf_hi(raw.x);
        v[2] = bf_lo(raw.y); v[3] = bf_hi(raw.y);
        v[4] = bf_lo(raw.z); v[5] = bf_hi(raw.z);
        v[6] = bf_lo(raw.w); v[7] = bf_hi(raw.w);
        const uint32_t sw = sin_u32[sub * 8u + (lane >> 2)] >> ((lane & 3u) << 3);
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
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] *= 0.0625f; // exact 1.0f / sqrtf(256.0f)
            lmax = fmaxf(lmax, fabsf(v[j]));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    }
    float amax = lmax;
    if constexpr (kWpp == 2u) {
        if (lane == 0u) red_f[wave] = lmax;
        lds_barrier();
        amax = fmaxf(red_f[pib * 2u], red_f[pib * 2u + 1u]);
    }
    const float inv_s = 127.0f / amax;

    int32_t lsum = 0;
    if (valid) {
        int32_t q[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int32_t qi = static_cast<int32_t>(rintf(v[j] * inv_s));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            q[j] = qi;
            lsum += qi;
        }
        uint2 packed;
        packed.x = pack4_i8(q[0], q[1], q[2], q[3]);
        packed.y = pack4_i8(q[4], q[5], q[6], q[7]);
        int8_t* ar = a_i8_out + static_cast<uint64_t>(row) * kK;
        reinterpret_cast<uint2*>(ar + sub * 256u)[lane] = packed;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor(lsum, off);
    }
    if constexpr (kWpp == 1u) {
        if (valid && lane == 0u) {
            amax_out[row]  = amax;
            sum_a_out[row] = lsum;
        }
    } else {
        if (lane == 0u) red_i[wave] = lsum;
        lds_barrier();
        if (valid && sub == 0u && lane == 0u) {
            amax_out[row]  = amax;
            sum_a_out[row] = red_i[pib * 2u] + red_i[pib * 2u + 1u];
        }
    }
}

// P17 `MAGNETO_FITQ_P8_R128_P17`: dense `rot_in == 128` wave-register rotation + A8 quantizer for ANY `K % 128 == 0`
// up to 4096 (Plain8 trunk tensors K = 2048 / 4096 as well as K <= 1152). Wave `w` of the 8-wave block owns 128-point
// chunks `w, w + 8, ...` (`NCW = ceil(K / 1024)` per wave in {1, 2, 4}); the strict 7-stage Hadamard runs entirely in
// registers (stage order, `hi ? b - a : a + b` form and the final `* (1.0f / sqrtf(128.0f))` are verbatim
// `block_hadamard_lds` / `k_fitq_rotate_quant_a8_expert_fast128`) so zero LDS is touched by the transform; the only LDS
// is 2 x 8 words of cross-wave amax / sum_a reduction (2 barriers). `max` and int32 `+` are order-independent =>
// 0-bit-diff vs `k_fitq_rotate_quant_a8`. Wave-uniform chunk predicate; every wave reaches both barriers.
//
// P17 W3 `kSwiglu == true` (`launch_fitq_swiglu_rot_quant_a8`): `x_bf16` is the GATE tensor and `up_bf16` the UP tensor
// (both `[M, K]`); each loaded element pair is first replaced by the exact BF16 `launch_fitq_swiglu_bf16_inplace` result
// (`fitq_swiglu_pack2`), so everything downstream sees the bits the two-launch pipeline would have stored. `kSwiglu == false`
// never reads `up_bf16` (pass `nullptr`).
__device__ __forceinline__ uint32_t fitq_swiglu_pack2(uint32_t g2, uint32_t u2) {
    const float g0 = bf_lo(g2), g1 = bf_hi(g2);
    const float u0 = bf_lo(u2), u1 = bf_hi(u2);
    // Textually `k_fitq_swiglu_bf16_inplace`: `s = g / (1.0f + expf(-g)); out = bf16_rne(s * u)`.
    const float s0 = g0 / (1.0f + expf(-g0));
    const float s1 = g1 / (1.0f + expf(-g1));
    return static_cast<uint32_t>(f2bf_rne(s0 * u0)) | (static_cast<uint32_t>(f2bf_rne(s1 * u1)) << 16);
}

template <uint32_t NCW, bool kSwiglu = false>
__global__ __launch_bounds__(256, 4)
void k_fitq_rotate_quant_a8_fast128_anyk(const uint16_t* __restrict__ x_bf16,
                                         const uint16_t* __restrict__ up_bf16,
                                         const uint32_t* __restrict__ sign_in_u32,
                                         int8_t* __restrict__ a_i8_out,
                                         float* __restrict__ amax_out,
                                         int32_t* __restrict__ sum_a_out,
                                         uint32_t M,
                                         uint32_t K) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    (void)up_bf16;

    __shared__ float   red_f[8];
    __shared__ int32_t red_i[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nch  = K >> 7;

    const uint16_t* xr = x_bf16 + static_cast<uint64_t>(row) * K;
    int8_t*         ar = a_i8_out + static_cast<uint64_t>(row) * K;

    // All global loads up front (independent of the reductions).
    uint2    raw_all[NCW];
    uint32_t sw_all[NCW];
    #pragma unroll
    for (uint32_t c = 0u; c < NCW; ++c) {
        const uint32_t ch = wave + c * 8u;
        raw_all[c] = make_uint2(0u, 0u);
        sw_all[c]  = 0u;
        if (ch < nch) {
            raw_all[c] = reinterpret_cast<const uint2*>(xr + ch * 128u)[lane];
            if constexpr (kSwiglu) {
                const uint2 u2 = reinterpret_cast<const uint2*>(up_bf16 + static_cast<uint64_t>(row) * K + ch * 128u)[lane];
                raw_all[c] = make_uint2(fitq_swiglu_pack2(raw_all[c].x, u2.x), fitq_swiglu_pack2(raw_all[c].y, u2.y));
            }
            sw_all[c]  = sign_in_u32[ch * 4u + (lane >> 3)] >> ((lane & 7u) << 2);
        }
    }

    const float inv_h = 1.0f / sqrtf(128.0f);
    float y[NCW][4];
    float lmax = 1e-8f;
    #pragma unroll
    for (uint32_t c = 0u; c < NCW; ++c) {
        y[c][0] = 0.0f; y[c][1] = 0.0f; y[c][2] = 0.0f; y[c][3] = 0.0f;
        const uint32_t ch = wave + c * 8u;
        if (ch < nch) { // wave-uniform
            float v0 = bf_lo(raw_all[c].x), v1 = bf_hi(raw_all[c].x);
            float v2 = bf_lo(raw_all[c].y), v3 = bf_hi(raw_all[c].y);
            const uint32_t sw = sw_all[c];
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
                const bool hi = (lane & mask) != 0u;
                const float b0 = __shfl_xor(v0, static_cast<int>(mask));
                const float b1 = __shfl_xor(v1, static_cast<int>(mask));
                const float b2 = __shfl_xor(v2, static_cast<int>(mask));
                const float b3 = __shfl_xor(v3, static_cast<int>(mask));
                v0 = hi ? (b0 - v0) : (v0 + b0);
                v1 = hi ? (b1 - v1) : (v1 + b1);
                v2 = hi ? (b2 - v2) : (v2 + b2);
                v3 = hi ? (b3 - v3) : (v3 + b3);
            }
            v0 *= inv_h; v1 *= inv_h; v2 *= inv_h; v3 *= inv_h;
            y[c][0] = v0; y[c][1] = v1; y[c][2] = v2; y[c][3] = v3;
            lmax = fmaxf(lmax, fabsf(v0));
            lmax = fmaxf(lmax, fabsf(v1));
            lmax = fmaxf(lmax, fabsf(v2));
            lmax = fmaxf(lmax, fabsf(v3));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    if (lane == 0u) red_f[wave] = lmax;
    lds_barrier();

    float amax = red_f[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) amax = fmaxf(amax, red_f[w]);
    const float inv_s = 127.0f / amax;

    int32_t lsum = 0;
    #pragma unroll
    for (uint32_t c = 0u; c < NCW; ++c) {
        const uint32_t ch = wave + c * 8u;
        if (ch < nch) { // wave-uniform
            int32_t q[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int32_t qi = static_cast<int32_t>(rintf(y[c][j] * inv_s));
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                q[j] = qi;
                lsum += qi;
            }
            reinterpret_cast<uint32_t*>(ar + ch * 128u)[lane] = pack4_i8(q[0], q[1], q[2], q[3]);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);
    if (lane == 0u) red_i[wave] = lsum;
    lds_barrier();

    if (tid == 0u) {
        int32_t sum_a = 0;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) sum_a += red_i[w];
        amax_out[row]  = amax;
        sum_a_out[row] = sum_a;
    }
}

__device__ __forceinline__ float block_reduce_max_f32(float v, float* __restrict__ red, uint32_t tid) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off));
    }
    const uint32_t wave = tid >> 5;
    if ((tid & 31u) == 0u) red[wave] = v;
    lds_barrier();
    if (wave == 0u) {
        float m = (tid < 8u) ? red[tid] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor(m, off));
        }
        if (tid == 0u) red[0] = m;
    }
    lds_barrier();
    return red[0];
}

__device__ __forceinline__ int32_t block_reduce_sum_i32(int32_t v, int32_t* __restrict__ red, uint32_t tid) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off);
    }
    const uint32_t wave = tid >> 5;
    if ((tid & 31u) == 0u) red[wave] = v;
    lds_barrier();
    if (wave == 0u) {
        int32_t s = (tid < 8u) ? red[tid] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            s += __shfl_xor(s, off);
        }
        if (tid == 0u) red[0] = s;
    }
    lds_barrier();
    return red[0];
}

__global__ __launch_bounds__(256, 2)
void k_fitq_rotate_quant_a8(const uint16_t* __restrict__ x_bf16,
                            const uint32_t* __restrict__ sign_in_u32,
                            int8_t* __restrict__ a_i8_out,
                            float* __restrict__ amax_out,
                            int32_t* __restrict__ sum_a_out,
                            uint32_t M,
                            uint32_t K,
                            uint32_t rot_in) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    const uint32_t tid = threadIdx.x;

    __shared__ float   smem[4096];
    __shared__ float   red_f[8];
    __shared__ int32_t red_i[8];

    const uint16_t* xr = x_bf16 + static_cast<uint64_t>(row) * K;
    int8_t*         ar = a_i8_out + static_cast<uint64_t>(row) * K;

    if (K <= 4096u) {
        // Single-pass in 16 KiB LDS: load + sign_in -> Hadamard -> amax -> quantize + sum_a
        for (uint32_t i = tid; i < K; i += 256u) {
            float v = bf2f(xr[i]);
            if (rot_in > 1u) v *= fitq_sign_at(sign_in_u32, i);
            smem[i] = v;
        }
        lds_barrier();
        block_hadamard_lds(smem, K, rot_in, tid);

        float local_max = 1e-8f;
        for (uint32_t i = tid; i < K; i += 256u) {
            local_max = fmaxf(local_max, fabsf(smem[i]));
        }
        const float amax = block_reduce_max_f32(local_max, red_f, tid);
        const float inv_s = 127.0f / amax;

        int32_t local_sum = 0;
        for (uint32_t i = tid; i < K; i += 256u) {
            const float qf = rintf(smem[i] * inv_s);
            int32_t qi = static_cast<int32_t>(qf);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            ar[i] = static_cast<int8_t>(qi);
            local_sum += qi;
        }
        const int32_t sum_a = block_reduce_sum_i32(local_sum, red_i, tid);
        if (tid == 0u) {
            amax_out[row]  = amax;
            sum_a_out[row] = sum_a;
        }
        return;
    }

    // K > 4096 (still zero global scratch!): 2 passes over 4096-element chunks (always multiple of rot_in <= 4096)
    const uint32_t chunk_sz = (rot_in > 1u) ? ((4096u / rot_in) * rot_in) : 4096u;
    float local_max = 1e-8f;
    for (uint32_t base = 0u; base < K; base += chunk_sz) {
        const uint32_t len = min(chunk_sz, K - base);
        for (uint32_t i = tid; i < len; i += 256u) {
            float v = bf2f(xr[base + i]);
            if (rot_in > 1u) v *= fitq_sign_at(sign_in_u32, base + i);
            smem[i] = v;
        }
        lds_barrier();
        block_hadamard_lds(smem, len, rot_in, tid);
        for (uint32_t i = tid; i < len; i += 256u) {
            local_max = fmaxf(local_max, fabsf(smem[i]));
        }
        lds_barrier();
    }
    const float amax = block_reduce_max_f32(local_max, red_f, tid);
    const float inv_s = 127.0f / amax;

    int32_t local_sum = 0;
    for (uint32_t base = 0u; base < K; base += chunk_sz) {
        const uint32_t len = min(chunk_sz, K - base);
        for (uint32_t i = tid; i < len; i += 256u) {
            float v = bf2f(xr[base + i]);
            if (rot_in > 1u) v *= fitq_sign_at(sign_in_u32, base + i);
            smem[i] = v;
        }
        lds_barrier();
        block_hadamard_lds(smem, len, rot_in, tid);
        for (uint32_t i = tid; i < len; i += 256u) {
            const float qf = rintf(smem[i] * inv_s);
            int32_t qi = static_cast<int32_t>(qf);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            ar[base + i] = static_cast<int8_t>(qi);
            local_sum += qi;
        }
        lds_barrier();
    }
    const int32_t sum_a = block_reduce_sum_i32(local_sum, red_i, tid);
    if (tid == 0u) {
        amax_out[row]  = amax;
        sum_a_out[row] = sum_a;
    }
}

// P17 W3 generic fused BF16 SwiGLU + `R_in` + A8 quantizer (any `K`, any power-of-2 `rot_in <= 4096`): `k_fitq_rotate_quant_a8`
// verbatim, except every `bf2f(xr[i])` is the BF16 `launch_fitq_swiglu_bf16_inplace` result of `(gate[i], up[i])`
// (recomputed in the 2-pass `K > 4096` path; SwiGLU is a pure function of its inputs) => 0-bit-diff vs the two launches.
__device__ __forceinline__ float fitq_swiglu_bf16_f32(uint16_t g_bf16, uint16_t u_bf16) {
    const float g = bf2f(g_bf16);
    const float u = bf2f(u_bf16);
    const float s = g / (1.0f + expf(-g));
    return bf2f(f2bf_rne(s * u));
}

__global__ __launch_bounds__(256, 2)
void k_fitq_swiglu_rotate_quant_a8(const uint16_t* __restrict__ gate_bf16,
                                   const uint16_t* __restrict__ up_bf16,
                                   const uint32_t* __restrict__ sign_in_u32,
                                   int8_t* __restrict__ a_i8_out,
                                   float* __restrict__ amax_out,
                                   int32_t* __restrict__ sum_a_out,
                                   uint32_t M,
                                   uint32_t K,
                                   uint32_t rot_in) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    const uint32_t tid = threadIdx.x;

    __shared__ float   smem[4096];
    __shared__ float   red_f[8];
    __shared__ int32_t red_i[8];

    const uint16_t* gr = gate_bf16 + static_cast<uint64_t>(row) * K;
    const uint16_t* ur = up_bf16 + static_cast<uint64_t>(row) * K;
    int8_t*         ar = a_i8_out + static_cast<uint64_t>(row) * K;

    if (K <= 4096u) {
        for (uint32_t i = tid; i < K; i += 256u) {
            float v = fitq_swiglu_bf16_f32(gr[i], ur[i]);
            if (rot_in > 1u) v *= fitq_sign_at(sign_in_u32, i);
            smem[i] = v;
        }
        lds_barrier();
        block_hadamard_lds(smem, K, rot_in, tid);

        float local_max = 1e-8f;
        for (uint32_t i = tid; i < K; i += 256u) {
            local_max = fmaxf(local_max, fabsf(smem[i]));
        }
        const float amax = block_reduce_max_f32(local_max, red_f, tid);
        const float inv_s = 127.0f / amax;

        int32_t local_sum = 0;
        for (uint32_t i = tid; i < K; i += 256u) {
            const float qf = rintf(smem[i] * inv_s);
            int32_t qi = static_cast<int32_t>(qf);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            ar[i] = static_cast<int8_t>(qi);
            local_sum += qi;
        }
        const int32_t sum_a = block_reduce_sum_i32(local_sum, red_i, tid);
        if (tid == 0u) {
            amax_out[row]  = amax;
            sum_a_out[row] = sum_a;
        }
        return;
    }

    const uint32_t chunk_sz = (rot_in > 1u) ? ((4096u / rot_in) * rot_in) : 4096u;
    float local_max = 1e-8f;
    for (uint32_t base = 0u; base < K; base += chunk_sz) {
        const uint32_t len = min(chunk_sz, K - base);
        for (uint32_t i = tid; i < len; i += 256u) {
            float v = fitq_swiglu_bf16_f32(gr[base + i], ur[base + i]);
            if (rot_in > 1u) v *= fitq_sign_at(sign_in_u32, base + i);
            smem[i] = v;
        }
        lds_barrier();
        block_hadamard_lds(smem, len, rot_in, tid);
        for (uint32_t i = tid; i < len; i += 256u) {
            local_max = fmaxf(local_max, fabsf(smem[i]));
        }
        lds_barrier();
    }
    const float amax = block_reduce_max_f32(local_max, red_f, tid);
    const float inv_s = 127.0f / amax;

    int32_t local_sum = 0;
    for (uint32_t base = 0u; base < K; base += chunk_sz) {
        const uint32_t len = min(chunk_sz, K - base);
        for (uint32_t i = tid; i < len; i += 256u) {
            float v = fitq_swiglu_bf16_f32(gr[base + i], ur[base + i]);
            if (rot_in > 1u) v *= fitq_sign_at(sign_in_u32, base + i);
            smem[i] = v;
        }
        lds_barrier();
        block_hadamard_lds(smem, len, rot_in, tid);
        for (uint32_t i = tid; i < len; i += 256u) {
            const float qf = rintf(smem[i] * inv_s);
            int32_t qi = static_cast<int32_t>(qf);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            ar[base + i] = static_cast<int8_t>(qi);
            local_sum += qi;
        }
        lds_barrier();
    }
    const int32_t sum_a = block_reduce_sum_i32(local_sum, red_i, tid);
    if (tid == 0u) {
        amax_out[row]  = amax;
        sum_a_out[row] = sum_a;
    }
}

// Per-expert `R_in` + A8 quantizer for MoE intermediate `mid_bf16 [total_pairs, I]`
__global__ __launch_bounds__(256, 2)
void k_fitq_rotate_quant_a8_expert(const uint16_t* __restrict__ x_bf16,
                                   const int32_t* __restrict__ ids_or_off,
                                   bool is_grouped_off,
                                   uint32_t num_experts,
                                   const uint32_t* __restrict__ sign_in_table,
                                   int8_t* __restrict__ a_i8_out,
                                   float* __restrict__ amax_out,
                                   int32_t* __restrict__ sum_a_out,
                                   uint32_t total_pairs,
                                   uint32_t K,
                                   uint32_t rot_in) {
    const uint32_t row = blockIdx.x;
    if (row >= total_pairs) return;
    if (is_grouped_off && row >= static_cast<uint32_t>(ids_or_off[num_experts])) return;
    const uint32_t tid = threadIdx.x;

    uint32_t e = 0u;
    if (rot_in > 1u) {
        if (!is_grouped_off) {
            e = static_cast<uint32_t>(ids_or_off[row]);
        } else {
            // Binary search in `off[0..num_experts]` for `off[e] <= row < off[e+1]`
            uint32_t lo = 0u, hi = num_experts;
            while (lo + 1u < hi) {
                const uint32_t mid = (lo + hi) >> 1;
                if (static_cast<uint32_t>(ids_or_off[mid]) <= row) lo = mid;
                else hi = mid;
            }
            e = lo;
        }
    }
    const uint32_t sign_stride = (K + 31u) >> 5;
    const uint32_t* sign_in_u32 = (rot_in > 1u) ? (sign_in_table + static_cast<uint64_t>(e) * sign_stride) : nullptr;

    __shared__ float   smem[4096];
    __shared__ float   red_f[8];
    __shared__ int32_t red_i[8];

    const uint16_t* xr = x_bf16 + static_cast<uint64_t>(row) * K;
    int8_t*         ar = a_i8_out + static_cast<uint64_t>(row) * K;

    for (uint32_t i = tid; i < K; i += 256u) {
        float v = bf2f(xr[i]);
        if (rot_in > 1u) v *= fitq_sign_at(sign_in_u32, i);
        smem[i] = v;
    }
    lds_barrier();
    block_hadamard_lds(smem, K, rot_in, tid);

    float local_max = 1e-8f;
    for (uint32_t i = tid; i < K; i += 256u) {
        local_max = fmaxf(local_max, fabsf(smem[i]));
    }
    const float amax = block_reduce_max_f32(local_max, red_f, tid);
    const float inv_s = 127.0f / amax;

    int32_t local_sum = 0;
    for (uint32_t i = tid; i < K; i += 256u) {
        const float qf = rintf(smem[i] * inv_s);
        int32_t qi = static_cast<int32_t>(qf);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        ar[i] = static_cast<int8_t>(qi);
        local_sum += qi;
    }
    const int32_t sum_a = block_reduce_sum_i32(local_sum, red_i, tid);
    if (tid == 0u) {
        amax_out[row]  = amax;
        sum_a_out[row] = sum_a;
    }
}

// ============================================================================
// 3. SIMT Dense A8 Decode / Verify (`M = 1..16`, `v_dot4_i32_iu8`, Fused `R_out^{-1}`)
// ============================================================================
// Block = 256 threads (8 waves), covering `BN = 128` output rows (16 rows per wave).
// Guarantees `rows_exact` 0-bit-diff (`M=1` == every row of `M=2..16`) and `PRIV=0`!

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_a8_simt(const int8_t* __restrict__ a_i8,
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
                          uint16_t* __restrict__ y_out2,
                          uint32_t split_n) {
    const uint32_t nb   = blockIdx.x; // 128-row output tile
    const uint32_t row0 = nb * 128u;
    if (row0 >= N) return;
    // P17 W4 split output (BF16 only; see `k_fitq_dense_splitk_p2`): same tile remap, `ld_out` / `dcol0` / `y_bf` are the
    // unchanged pre-P17 values when no split is requested.
    const bool     use_split2 = (!out_is_f32 && y_out2 != nullptr && split_n > 0u && split_n < N && (split_n & 127u) == 0u);
    const bool     in_second  = (use_split2 && row0 >= split_n);
    const uint32_t ld_out     = use_split2 ? (in_second ? (N - split_n) : split_n)
                                           : ((out_stride > 0u) ? out_stride : N);
    const uint32_t dcol0      = in_second ? (row0 - split_n) : row0;
    uint16_t* const y_bf      = in_second ? y_out2 : static_cast<uint16_t*>(y_out);

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    const bool     valid_w = (row_w < N);

    const uint32_t nt_k = K >> 4;
    constexpr int32_t kC256 = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;
    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;
    const float s_row_val = (row_g < N) ? __half2float(__ushort_as_half(s_row_f16[row_g])) : 0.0f;

    // 4-row micro-batching keeps accumulators at 4 VGPRs (`PRIV=0`) with 4x weight reuse!
    __shared__ float s_y[4][128];

    const uint32_t* streams = static_cast<const uint32_t*>(w_payload);
    const uint8_t*  p8_u8   = static_cast<const uint8_t*>(w_payload);
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mr = min(4u, M - m0);
        int32_t acc[4] = {0, 0, 0, 0};

        if (valid_w && nt_k > 0u) {
            const uint32_t ti = row_w >> 4;
            const uint32_t* row_st = streams + static_cast<uint64_t>(ti) * nt_k * FitqTraits<CT>::kW;
            uint2 cur_regs = make_uint2(0u, 0u);
            if constexpr (!IS_PLAIN8) {
                cur_regs = fetch_tile_16x16_regs<CT>(row_st, lane);
            }
            for (uint32_t tj = 0u; tj < nt_k; ++tj) {
                uint2 next_regs = make_uint2(0u, 0u);
                if constexpr (!IS_PLAIN8) {
                    if (tj + 1u < nt_k) {
                        next_regs = fetch_tile_16x16_regs<CT>(row_st + static_cast<uint64_t>(tj + 1u) * FitqTraits<CT>::kW, lane);
                    }
                }
                uint2 q8;
                if constexpr (IS_PLAIN8) {
                    q8 = load_plain8_tile_16x16_wave32(p8_u8, N, K, row_w, tj << 4, lane);
                } else {
                    q8 = unpack_tile_16x16_regs<CT>(cur_regs, lmap);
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
        }

        // Reduce the two k_half halves (lane XOR 16) and write rotated float into LDS `s_y`
        #pragma unroll
        for (uint32_t dm = 0u; dm < 4u; ++dm) {
            if (dm < mr) {
                const int32_t tot = acc[dm] + __shfl_xor(acc[dm], 16);
                if (k_half == 0u) {
                    const float tok_s = (amax_f32[m0 + dm] / 127.0f) * eff_unit * (1.0f / 256.0f);
                    const float centered = 256.0f * static_cast<float>(tot) -
                                           static_cast<float>(kC256) * static_cast<float>(sum_a_i32[m0 + dm]);
                    s_y[dm][wave * 16u + n_sub] = (row_g < N) ? (centered * tok_s * s_row_val) : 0.0f;
                }
            }
        }
        lds_barrier();

        // Fused `R_out^{-1}` (`rot_out` in 1..128) across 128 cols: waves 0..mr-1 each handle 1 token row!
        if (wave < mr) {
            wave32_hadamard_lds_128_strict(s_y[wave], lane, rot_out);
            const uint32_t col4 = lane * 4u;
            if (out_is_f32) {
                float* dst = static_cast<float*>(y_out) + static_cast<uint64_t>(m0 + wave) * ld_out + dcol0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = row0 + col4 + i;
                    if (g_col < N) {
                        float v = s_y[wave][col4 + i];
                        if (rot_out > 1u) v *= fitq_sign_at(out_signs_u32, g_col);
                        dst[i] = v;
                    }
                }
            } else {
                uint16_t* dst = y_bf + static_cast<uint64_t>(m0 + wave) * ld_out + dcol0 + col4;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = row0 + col4 + i;
                    if (g_col < N) {
                        float v = s_y[wave][col4 + i];
                        if (rot_out > 1u) v *= fitq_sign_at(out_signs_u32, g_col);
                        dst[i] = f2bf_rne(v);
                    }
                }
            }
        }
        lds_barrier();
    }
}

// Multi-row (`mr <= MR`) wave32 Plain8 int32 dot over uint4 chunks `[i, i_end)` (stride 32): the weight chunks are
// 2-way prefetched (`w_row[i]` / `w_row[i + 32]` issued together) so two independent 512 B wave loads are in flight.
// Pure wrapping int32 sums (associative) => bit-identical to the 1-chunk-per-iteration walk. `a_rows` = row 0 of the
// tile (row stride `K` bytes). Low VGPR: acc[MR] + 8 (wv0/wv1) + 8 (av0/av1) + addressing.
template <uint32_t MR>
__device__ __forceinline__ void p8_multi_row_dot(const uint4* __restrict__ w_row,
                                                 const int8_t* __restrict__ a_rows,
                                                 uint32_t K,
                                                 uint32_t mr,
                                                 uint32_t i,
                                                 uint32_t i_end,
                                                 int32_t (&acc)[MR]) {
    for (; i + 32u < i_end; i += 64u) {
        const uint4 wv0 = w_row[i];
        const uint4 wv1 = w_row[i + 32u];
        #pragma unroll
        for (uint32_t dm = 0u; dm < MR; ++dm) {
            if (dm < mr) {
                const uint4* ar = reinterpret_cast<const uint4*>(a_rows + static_cast<uint64_t>(dm) * K);
                const uint4 av0 = ar[i];
                const uint4 av1 = ar[i + 32u];
                acc[dm] = fitq_sudot4(av0.x, wv0.x, acc[dm]);
                acc[dm] = fitq_sudot4(av0.y, wv0.y, acc[dm]);
                acc[dm] = fitq_sudot4(av0.z, wv0.z, acc[dm]);
                acc[dm] = fitq_sudot4(av0.w, wv0.w, acc[dm]);
                acc[dm] = fitq_sudot4(av1.x, wv1.x, acc[dm]);
                acc[dm] = fitq_sudot4(av1.y, wv1.y, acc[dm]);
                acc[dm] = fitq_sudot4(av1.z, wv1.z, acc[dm]);
                acc[dm] = fitq_sudot4(av1.w, wv1.w, acc[dm]);
            }
        }
    }
    if (i < i_end) {
        const uint4 wv = w_row[i];
        #pragma unroll
        for (uint32_t dm = 0u; dm < MR; ++dm) {
            if (dm < mr) {
                const uint4 av = reinterpret_cast<const uint4*>(a_rows + static_cast<uint64_t>(dm) * K)[i];
                acc[dm] = fitq_sudot4(av.x, wv.x, acc[dm]);
                acc[dm] = fitq_sudot4(av.y, wv.y, acc[dm]);
                acc[dm] = fitq_sudot4(av.z, wv.z, acc[dm]);
                acc[dm] = fitq_sudot4(av.w, wv.w, acc[dm]);
            }
        }
    }
}

// 100%-coalesced wave32 `uint4` Plain8 GEMV for `rot_out == 1` (both `F32` and `BF16` outputs, `M = 1..16`):
// 1 output row per wave32 (32 lanes x 16 B = 512 B/iter contiguous), ZERO LDS, ZERO barriers, 0-bit-diff!
// `M == 1` uses 2x-unrolled dual accumulators; `M <= 4` uses low-VGPR 4-row pass; `M >= 5` uses 8-row tile pass
// to halve GDDR6 weight traffic at `M = 5..16`.
template <bool kOutF32>
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_coalesced(const int8_t* __restrict__ a_i8,
                             const float* __restrict__ amax_f32,
                             const int32_t* __restrict__ sum_a_i32,
                             const uint8_t* __restrict__ p8_u8,
                             const uint16_t* __restrict__ s_row_f16,
                             void* __restrict__ y_out,
                             uint32_t M,
                             uint32_t N,
                             uint32_t K,
                             uint32_t ld_out) {
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 8u + wave;
    if (r >= N) return;

    const uint32_t k16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r) * K);
    const float  sr    = __half2float(__ushort_as_half(s_row_f16[r]));

    if (M == 1u) {
        const uint4* a_row = reinterpret_cast<const uint4*>(a_i8);
        int32_t acc0 = 0, acc1 = 0;
        uint32_t i = lane;
        for (; i + 32u < k16; i += 64u) {
            const uint4 w0 = w_row[i];
            const uint4 a0 = a_row[i];
            const uint4 w1 = w_row[i + 32u];
            const uint4 a1 = a_row[i + 32u];
            acc0 = fitq_sudot4(a0.x, w0.x, acc0);
            acc0 = fitq_sudot4(a0.y, w0.y, acc0);
            acc0 = fitq_sudot4(a0.z, w0.z, acc0);
            acc0 = fitq_sudot4(a0.w, w0.w, acc0);
            acc1 = fitq_sudot4(a1.x, w1.x, acc1);
            acc1 = fitq_sudot4(a1.y, w1.y, acc1);
            acc1 = fitq_sudot4(a1.z, w1.z, acc1);
            acc1 = fitq_sudot4(a1.w, w1.w, acc1);
        }
        if (i < k16) {
            const uint4 w0 = w_row[i];
            const uint4 a0 = a_row[i];
            acc0 = fitq_sudot4(a0.x, w0.x, acc0);
            acc0 = fitq_sudot4(a0.y, w0.y, acc0);
            acc0 = fitq_sudot4(a0.z, w0.z, acc0);
            acc0 = fitq_sudot4(a0.w, w0.w, acc0);
        }
        int32_t tot = acc0 + acc1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_xor(tot, off);
        }
        if (lane == 0u) {
            const float tok_s = (amax_f32[0] / 127.0f) * (1.0f / 256.0f);
            const float centered = 256.0f * static_cast<float>(tot) -
                                   static_cast<float>(128 * 256) * static_cast<float>(sum_a_i32[0]);
            const float v = centered * tok_s * sr;
            if constexpr (kOutF32) {
                static_cast<float*>(y_out)[r] = v;
            } else {
                static_cast<uint16_t*>(y_out)[r] = f2bf_rne(v);
            }
        }
        return;
    }

    if (M <= 4u) {
        int32_t acc[4] = {0, 0, 0, 0};
        p8_multi_row_dot<4u>(w_row, a_i8, K, M, lane, k16, acc);
        #pragma unroll
        for (uint32_t dm = 0u; dm < 4u; ++dm) {
            if (dm < M) {
                int32_t tot = acc[dm];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tot += __shfl_xor(tot, off);
                }
                if (lane == 0u) {
                    const float tok_s = (amax_f32[dm] / 127.0f) * (1.0f / 256.0f);
                    const float centered = 256.0f * static_cast<float>(tot) -
                                           static_cast<float>(128 * 256) * static_cast<float>(sum_a_i32[dm]);
                    const float v = centered * tok_s * sr;
                    const uint64_t idx = static_cast<uint64_t>(dm) * ld_out + r;
                    if constexpr (kOutF32) {
                        static_cast<float*>(y_out)[idx] = v;
                    } else {
                        static_cast<uint16_t*>(y_out)[idx] = f2bf_rne(v);
                    }
                }
            }
        }
        return;
    }

    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mr = min(8u, M - m0);
        int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        p8_multi_row_dot<8u>(w_row, a_i8 + static_cast<uint64_t>(m0) * K, K, mr, lane, k16, acc);
        #pragma unroll
        for (uint32_t dm = 0u; dm < 8u; ++dm) {
            if (dm < mr) {
                int32_t tot = acc[dm];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tot += __shfl_xor(tot, off);
                }
                if (lane == 0u) {
                    const float tok_s = (amax_f32[m0 + dm] / 127.0f) * (1.0f / 256.0f);
                    const float centered = 256.0f * static_cast<float>(tot) -
                                           static_cast<float>(128 * 256) * static_cast<float>(sum_a_i32[m0 + dm]);
                    const float v = centered * tok_s * sr;
                    const uint64_t idx = static_cast<uint64_t>(m0 + dm) * ld_out + r;
                    if constexpr (kOutF32) {
                        static_cast<float*>(y_out)[idx] = v;
                    } else {
                        static_cast<uint16_t*>(y_out)[idx] = f2bf_rne(v);
                    }
                }
            }
        }
    }
}

// `M == 1` Plain8 GEMV, 2 output rows per wave32 (`r0 = 2 * (blockIdx.x * 4 + wave)`, `r1 = r0 + 1`), 4 waves (128
// threads) = 8 rows per block. Both rows share the loaded activation registers `a0..a3` (4 `uint4` per 128-chunk trip),
// halving activation traffic per weight byte; 8 independent int32 accumulators keep 8 weight `uint4` loads in flight.
// ZERO LDS, ZERO barriers. `N = 2048` => 256 blocks = 1024 waves (clear of the 2048-wave stall).
//   `kFused == false`: Split-K p1 (`blockIdx.y = split`), writes `partial_i32[split * N + row]` (consumed by
//                      `k_fitq_dense_splitk_p2`).
//   `kFused == true` : single pass (`num_splits == 1`), applies the exact IEEE-strict epilogue of
//                      `k_fitq_dense_splitk_p2` for `rot_out <= 1` (Plain8: `kC256 = 128*256`, `eff_unit = 1.0f`):
//                      `(256.0f * float(tot) - float(128*256) * float(suma)) * tok_s * sr` -> BF16-RNE / F32 store.
// Wrapping int32 sums are associative => bit-identical to the 1-row kernels (`rows_exact` 0-bit-diff).
// P17 W3: the K-walk + lane reduction lives in `fitq_p8_m1_2row_dot` (wave-uniform `r0 < N`), shared verbatim with
// `k_fitq_dense_plain8_fused_sk<kM1 = true>`; `tot0` / `tot1` are the lane-reduced int32 totals of rows `r0` / `r1`.
__device__ __forceinline__ void fitq_p8_m1_2row_dot(const int8_t* __restrict__ a_i8,
                                                    const uint8_t* __restrict__ p8_u8,
                                                    uint32_t r0,
                                                    uint32_t r1,
                                                    uint32_t K,
                                                    uint32_t split,
                                                    uint32_t num_splits,
                                                    uint32_t lane,
                                                    int32_t& tot0_out,
                                                    int32_t& tot1_out) {
    const uint32_t k16   = K >> 4;
    const uint32_t chunk = (k16 + num_splits - 1u) / num_splits;
    const uint32_t i_beg = split * chunk;
    const uint32_t i_end = min(k16, i_beg + chunk);

    const uint4* w_row0 = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r0) * K);
    const uint4* w_row1 = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r1) * K);
    const uint4* a_row  = reinterpret_cast<const uint4*>(a_i8);

    int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0; // row r0
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0; // row r1
    uint32_t i = i_beg + lane;
    for (; i + 96u < i_end; i += 128u) {
        const uint4 a0 = a_row[i];
        const uint4 a1 = a_row[i + 32u];
        const uint4 a2 = a_row[i + 64u];
        const uint4 a3 = a_row[i + 96u];
        const uint4 u0 = w_row0[i];
        const uint4 u1 = w_row0[i + 32u];
        const uint4 u2 = w_row0[i + 64u];
        const uint4 u3 = w_row0[i + 96u];
        const uint4 v0 = w_row1[i];
        const uint4 v1 = w_row1[i + 32u];
        const uint4 v2 = w_row1[i + 64u];
        const uint4 v3 = w_row1[i + 96u];
        c0 = fitq_sudot4(a0.x, u0.x, c0); d0 = fitq_sudot4(a0.x, v0.x, d0);
        c1 = fitq_sudot4(a1.x, u1.x, c1); d1 = fitq_sudot4(a1.x, v1.x, d1);
        c2 = fitq_sudot4(a2.x, u2.x, c2); d2 = fitq_sudot4(a2.x, v2.x, d2);
        c3 = fitq_sudot4(a3.x, u3.x, c3); d3 = fitq_sudot4(a3.x, v3.x, d3);
        c0 = fitq_sudot4(a0.y, u0.y, c0); d0 = fitq_sudot4(a0.y, v0.y, d0);
        c1 = fitq_sudot4(a1.y, u1.y, c1); d1 = fitq_sudot4(a1.y, v1.y, d1);
        c2 = fitq_sudot4(a2.y, u2.y, c2); d2 = fitq_sudot4(a2.y, v2.y, d2);
        c3 = fitq_sudot4(a3.y, u3.y, c3); d3 = fitq_sudot4(a3.y, v3.y, d3);
        c0 = fitq_sudot4(a0.z, u0.z, c0); d0 = fitq_sudot4(a0.z, v0.z, d0);
        c1 = fitq_sudot4(a1.z, u1.z, c1); d1 = fitq_sudot4(a1.z, v1.z, d1);
        c2 = fitq_sudot4(a2.z, u2.z, c2); d2 = fitq_sudot4(a2.z, v2.z, d2);
        c3 = fitq_sudot4(a3.z, u3.z, c3); d3 = fitq_sudot4(a3.z, v3.z, d3);
        c0 = fitq_sudot4(a0.w, u0.w, c0); d0 = fitq_sudot4(a0.w, v0.w, d0);
        c1 = fitq_sudot4(a1.w, u1.w, c1); d1 = fitq_sudot4(a1.w, v1.w, d1);
        c2 = fitq_sudot4(a2.w, u2.w, c2); d2 = fitq_sudot4(a2.w, v2.w, d2);
        c3 = fitq_sudot4(a3.w, u3.w, c3); d3 = fitq_sudot4(a3.w, v3.w, d3);
    }
    for (; i + 32u < i_end; i += 64u) {
        const uint4 a0 = a_row[i];
        const uint4 a1 = a_row[i + 32u];
        const uint4 u0 = w_row0[i];
        const uint4 u1 = w_row0[i + 32u];
        const uint4 v0 = w_row1[i];
        const uint4 v1 = w_row1[i + 32u];
        c0 = fitq_sudot4(a0.x, u0.x, c0); d0 = fitq_sudot4(a0.x, v0.x, d0);
        c1 = fitq_sudot4(a1.x, u1.x, c1); d1 = fitq_sudot4(a1.x, v1.x, d1);
        c0 = fitq_sudot4(a0.y, u0.y, c0); d0 = fitq_sudot4(a0.y, v0.y, d0);
        c1 = fitq_sudot4(a1.y, u1.y, c1); d1 = fitq_sudot4(a1.y, v1.y, d1);
        c0 = fitq_sudot4(a0.z, u0.z, c0); d0 = fitq_sudot4(a0.z, v0.z, d0);
        c1 = fitq_sudot4(a1.z, u1.z, c1); d1 = fitq_sudot4(a1.z, v1.z, d1);
        c0 = fitq_sudot4(a0.w, u0.w, c0); d0 = fitq_sudot4(a0.w, v0.w, d0);
        c1 = fitq_sudot4(a1.w, u1.w, c1); d1 = fitq_sudot4(a1.w, v1.w, d1);
    }
    if (i < i_end) {
        const uint4 a0 = a_row[i];
        const uint4 u0 = w_row0[i];
        const uint4 v0 = w_row1[i];
        c0 = fitq_sudot4(a0.x, u0.x, c0); d0 = fitq_sudot4(a0.x, v0.x, d0);
        c0 = fitq_sudot4(a0.y, u0.y, c0); d0 = fitq_sudot4(a0.y, v0.y, d0);
        c0 = fitq_sudot4(a0.z, u0.z, c0); d0 = fitq_sudot4(a0.z, v0.z, d0);
        c0 = fitq_sudot4(a0.w, u0.w, c0); d0 = fitq_sudot4(a0.w, v0.w, d0);
    }
    int32_t tot0 = (c0 + c1) + (c2 + c3);
    int32_t tot1 = (d0 + d1) + (d2 + d3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tot0 += __shfl_xor(tot0, off);
        tot1 += __shfl_xor(tot1, off);
    }
    tot0_out = tot0;
    tot1_out = tot1;
}

template <bool kFused, bool kOutF32>
__global__ __launch_bounds__(128, 4)
void k_fitq_dense_plain8_m1_2row(const int8_t* __restrict__ a_i8,
                                 const float* __restrict__ amax_f32,
                                 const int32_t* __restrict__ sum_a_i32,
                                 const uint8_t* __restrict__ p8_u8,
                                 const uint16_t* __restrict__ s_row_f16,
                                 int32_t* __restrict__ partial_i32,
                                 void* __restrict__ y_out,
                                 uint32_t N,
                                 uint32_t K,
                                 uint32_t num_splits) {
    const uint32_t wave  = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t r0    = (blockIdx.x * 4u + wave) * 2u;
    const uint32_t split = blockIdx.y;
    if (r0 >= N || split >= num_splits) return; // wave-uniform; no barriers in this kernel
    const bool     has1 = (r0 + 1u) < N;
    const uint32_t r1   = has1 ? (r0 + 1u) : r0; // clamp: duplicate row 0, result discarded
    int32_t tot0 = 0, tot1 = 0;
    fitq_p8_m1_2row_dot(a_i8, p8_u8, r0, r1, K, split, num_splits, lane, tot0, tot1);
    if constexpr (kFused) {
        (void)partial_i32;
        if (lane == 0u) {
            const float tok_s = (amax_f32[0] / 127.0f) * (1.0f / 256.0f);
            const float bias  = static_cast<float>(128 * 256) * static_cast<float>(sum_a_i32[0]);
            const float sr0   = __half2float(__ushort_as_half(s_row_f16[r0]));
            const float v0    = (256.0f * static_cast<float>(tot0) - bias) * tok_s * sr0;
            if constexpr (kOutF32) static_cast<float*>(y_out)[r0] = v0;
            else                   static_cast<uint16_t*>(y_out)[r0] = f2bf_rne(v0);
            if (has1) {
                const float sr1 = __half2float(__ushort_as_half(s_row_f16[r1]));
                const float v1  = (256.0f * static_cast<float>(tot1) - bias) * tok_s * sr1;
                if constexpr (kOutF32) static_cast<float*>(y_out)[r1] = v1;
                else                   static_cast<uint16_t*>(y_out)[r1] = f2bf_rne(v1);
            }
        }
    } else {
        (void)amax_f32; (void)sum_a_i32; (void)s_row_f16; (void)y_out;
        if (lane == 0u) {
            int32_t* dst = partial_i32 + static_cast<uint64_t>(split) * N;
            dst[r0] = tot0;
            if (has1) dst[r1] = tot1;
        }
    }
}

// 100%-coalesced wave32 `uint4` Split-K Plain8 GEMV for decode (`M <= 16`, `N <= 9216`):
// 1 output row per wave32 (512 contiguous bytes/iter!), ZERO LDS in p1, 0-bit-diff exact int32!
//
// P17 W3: the per-wave body lives in `fitq_p8_splitk_row_dot` (wave-uniform `r < N && split < num_splits` required) so
// `k_fitq_dense_plain8_fused_sk` runs the VERY SAME dot / lane-reduce / partial-store code (0-bit-diff by construction).
__device__ __forceinline__ void fitq_p8_splitk_row_dot(const int8_t* __restrict__ a_i8,
                                                       const uint8_t* __restrict__ p8_u8,
                                                       int32_t* __restrict__ partial_i32,
                                                       uint32_t M,
                                                       uint32_t N,
                                                       uint32_t K,
                                                       uint32_t num_splits,
                                                       uint32_t r,
                                                       uint32_t split,
                                                       uint32_t lane) {
    const uint32_t k16   = K >> 4;
    const uint32_t chunk = (k16 + num_splits - 1u) / num_splits;
    const uint32_t i_beg = split * chunk;
    const uint32_t i_end = min(k16, i_beg + chunk);

    const uint4* w_row = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r) * K);

    if (M == 1u) {
        const uint4* a_row = reinterpret_cast<const uint4*>(a_i8);
        // 4 independent int32 accumulators + all 8 uint4 loads (4 weight, 4 activation) issued before any dot:
        // 4x deeper memory-level parallelism than the former 2x unroll. Pure wrapping int32 sums are
        // associative, so the total is bit-identical to any other accumulation order.
        int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        uint32_t i = i_beg + lane;
        for (; i + 96u < i_end; i += 128u) {
            const uint4 w0 = w_row[i];
            const uint4 w1 = w_row[i + 32u];
            const uint4 w2 = w_row[i + 64u];
            const uint4 w3 = w_row[i + 96u];
            const uint4 a0 = a_row[i];
            const uint4 a1 = a_row[i + 32u];
            const uint4 a2 = a_row[i + 64u];
            const uint4 a3 = a_row[i + 96u];
            acc0 = fitq_sudot4(a0.x, w0.x, acc0);
            acc1 = fitq_sudot4(a1.x, w1.x, acc1);
            acc2 = fitq_sudot4(a2.x, w2.x, acc2);
            acc3 = fitq_sudot4(a3.x, w3.x, acc3);
            acc0 = fitq_sudot4(a0.y, w0.y, acc0);
            acc1 = fitq_sudot4(a1.y, w1.y, acc1);
            acc2 = fitq_sudot4(a2.y, w2.y, acc2);
            acc3 = fitq_sudot4(a3.y, w3.y, acc3);
            acc0 = fitq_sudot4(a0.z, w0.z, acc0);
            acc1 = fitq_sudot4(a1.z, w1.z, acc1);
            acc2 = fitq_sudot4(a2.z, w2.z, acc2);
            acc3 = fitq_sudot4(a3.z, w3.z, acc3);
            acc0 = fitq_sudot4(a0.w, w0.w, acc0);
            acc1 = fitq_sudot4(a1.w, w1.w, acc1);
            acc2 = fitq_sudot4(a2.w, w2.w, acc2);
            acc3 = fitq_sudot4(a3.w, w3.w, acc3);
        }
        // 2x-unrolled mid tail (covers short splits such as K=2048 / num_splits=2 => 64 chunks per split).
        for (; i + 32u < i_end; i += 64u) {
            const uint4 w0 = w_row[i];
            const uint4 w1 = w_row[i + 32u];
            const uint4 a0 = a_row[i];
            const uint4 a1 = a_row[i + 32u];
            acc0 = fitq_sudot4(a0.x, w0.x, acc0);
            acc1 = fitq_sudot4(a1.x, w1.x, acc1);
            acc0 = fitq_sudot4(a0.y, w0.y, acc0);
            acc1 = fitq_sudot4(a1.y, w1.y, acc1);
            acc0 = fitq_sudot4(a0.z, w0.z, acc0);
            acc1 = fitq_sudot4(a1.z, w1.z, acc1);
            acc0 = fitq_sudot4(a0.w, w0.w, acc0);
            acc1 = fitq_sudot4(a1.w, w1.w, acc1);
        }
        if (i < i_end) {
            const uint4 w0 = w_row[i];
            const uint4 a0 = a_row[i];
            acc0 = fitq_sudot4(a0.x, w0.x, acc0);
            acc0 = fitq_sudot4(a0.y, w0.y, acc0);
            acc0 = fitq_sudot4(a0.z, w0.z, acc0);
            acc0 = fitq_sudot4(a0.w, w0.w, acc0);
        }
        int32_t tot = (acc0 + acc1) + (acc2 + acc3);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_xor(tot, off);
        }
        if (lane == 0u) {
            partial_i32[static_cast<uint64_t>(split) * N + r] = tot;
        }
        return;
    }

    if (M <= 4u) {
        int32_t acc[4] = {0, 0, 0, 0};
        p8_multi_row_dot<4u>(w_row, a_i8, K, M, i_beg + lane, i_end, acc);
        #pragma unroll
        for (uint32_t dm = 0u; dm < 4u; ++dm) {
            if (dm < M) {
                int32_t tot = acc[dm];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tot += __shfl_xor(tot, off);
                }
                if (lane == 0u) {
                    partial_i32[(static_cast<uint64_t>(split) * M + dm) * N + r] = tot;
                }
            }
        }
        return;
    }

    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mr = min(8u, M - m0);
        int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        p8_multi_row_dot<8u>(w_row, a_i8 + static_cast<uint64_t>(m0) * K, K, mr, i_beg + lane, i_end, acc);
        #pragma unroll
        for (uint32_t dm = 0u; dm < 8u; ++dm) {
            if (dm < mr) {
                int32_t tot = acc[dm];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tot += __shfl_xor(tot, off);
                }
                if (lane == 0u) {
                    partial_i32[(static_cast<uint64_t>(split) * M + (m0 + dm)) * N + r] = tot;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_dense_plain8_splitk_p1(const int8_t* __restrict__ a_i8,
                                   const uint8_t* __restrict__ p8_u8,
                                   int32_t* __restrict__ partial_i32,
                                   uint32_t M,
                                   uint32_t N,
                                   uint32_t K,
                                   uint32_t num_splits) {
    const uint32_t wave  = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t r     = blockIdx.x * 8u + wave;
    const uint32_t split = blockIdx.y;
    if (r >= N || split >= num_splits) return;
    fitq_p8_splitk_row_dot(a_i8, p8_u8, partial_i32, M, N, K, num_splits, r, split, lane);
}

// Split-K Packed (`t2`..`t6`) SIMT GEMV p1 for decode (`M <= 16`, `N <= 4096`, `K % 64 == 0`):
// identical tile walk / `v_dot4_i32_iu8` lane mapping as `k_fitq_dense_a8_simt<CT, false>`, restricted to the
// contiguous K-tile range [tj_beg, tj_end) of split `blockIdx.y`. Writes the exact (k_half-reduced) int32 partial
// per (split, token, row) into `partial_i32[(split * M + m) * N + row]`.
// `UseLdsA == false`: ZERO LDS, ZERO barriers (early return safe). `UseLdsA == true`: the block's `M` activation
// slices `a_i8[m, k_slice]` are staged into LDS once (row stride = slice bytes; one block-uniform barrier, executed by
// ALL waves BEFORE the wave-level `row_w >= N` return); the host only picks this instantiation when
// `M * max_slice_bytes <= kFitqDenseALdsBytes`. The per-row K-reduction order is identical in both instantiations.
//
// `M == 1` K-range walk. `a` addresses K-tile `tj` at `a + ((tj - a_base_tile) << 4)` (global row with base 0, or an
// LDS slice with base `tj_beg`).
template <int CT>
__device__ __forceinline__ int32_t fitq_dense_packed_m1_range(const int8_t* __restrict__ a,
                                                              uint32_t a_base_tile,
                                                              const uint32_t* __restrict__ row_st,
                                                              uint32_t tj_beg,
                                                              uint32_t tj_end,
                                                              uint32_t lane,
                                                              uint32_t k_half) {
    // 4-tile groups, register double-buffered: the next group's 4 independent tile fetches (and this
    // group's 4 activation loads) are all in flight before the first unpack/dot of the current group.
    // Pure wrapping int32 sums (associative) => bit-identical to the 1-tile-ahead walk.
    constexpr uint32_t kU = 4u;
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);
    int32_t acc = 0;
    if (tj_beg < tj_end) {
        uint2 cur_regs[kU];
        #pragma unroll
        for (uint32_t u = 0u; u < kU; ++u) {
            cur_regs[u] = (tj_beg + u < tj_end)
                ? fetch_tile_16x16_regs<CT>(
                      row_st + static_cast<uint64_t>(tj_beg + u) * FitqTraits<CT>::kW, lane)
                : make_uint2(0u, 0u);
        }
        for (uint32_t tj = tj_beg; tj < tj_end; tj += kU) {
            uint2 next_regs[kU];
            #pragma unroll
            for (uint32_t u = 0u; u < kU; ++u) {
                next_regs[u] = (tj + kU + u < tj_end)
                    ? fetch_tile_16x16_regs<CT>(
                          row_st + static_cast<uint64_t>(tj + kU + u) * FitqTraits<CT>::kW, lane)
                    : make_uint2(0u, 0u);
            }
            uint2 a8[kU];
            #pragma unroll
            for (uint32_t u = 0u; u < kU; ++u) {
                a8[u] = (tj + u < tj_end)
                    ? *reinterpret_cast<const uint2*>(a + ((tj + u - a_base_tile) << 4) + (k_half << 3))
                    : make_uint2(0u, 0u);
            }
            #pragma unroll
            for (uint32_t u = 0u; u < kU; ++u) {
                if (tj + u < tj_end) {
                    const uint2 q8 = unpack_tile_16x16_regs<CT>(cur_regs[u], lmap);
                    acc = fitq_sudot4(a8[u].x, q8.x, acc);
                    acc = fitq_sudot4(a8[u].y, q8.y, acc);
                }
            }
            #pragma unroll
            for (uint32_t u = 0u; u < kU; ++u) cur_regs[u] = next_regs[u];
        }
    }
    return acc;
}

// Max total LDS bytes (`M * slice_bytes`) staged by `k_fitq_dense_packed_splitk_p1<CT, true>`.
inline constexpr uint32_t kFitqDenseALdsBytes = 8192u; // 8 KiB/WG => >= 4 WGs/CU (K <= 6144 M=1..2, K=2048 M=1..8)

// The p1 body is shared VERBATIM by `k_fitq_dense_packed_splitk_p1` (Split-K p1 launch) and
// `k_fitq_dense_packed_fused_sk` (P17 W4 single-launch Split-K), so the two are 0-bit-diff by construction. It RETURNS to its
// caller (never exits the kernel): the fused kernel must reach its arrival barrier with EVERY wave. Its only barrier
// (`UseLdsA`) is block-uniform and sits before the wave-level `row_w >= N` return.
template <int CT, bool UseLdsA>
__device__ __forceinline__ void fitq_dense_packed_splitk_p1_body(const int8_t* __restrict__ a_i8,
                                                                 const uint32_t* __restrict__ streams,
                                                                 int32_t* __restrict__ partial_i32,
                                                                 uint32_t M,
                                                                 uint32_t N,
                                                                 uint32_t K,
                                                                 uint32_t num_splits) {
    const uint32_t nb    = blockIdx.x; // 128-row output tile
    const uint32_t split = blockIdx.y;
    const uint32_t row0  = nb * 128u;
    if (row0 >= N || split >= num_splits) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;

    const uint32_t nt_k   = K >> 4;
    const uint32_t chunk  = nt_k / num_splits; // exact: K % 64 == 0 and num_splits in {2, 4}
    const uint32_t tj_beg = split * chunk;
    const uint32_t tj_end = (split + 1u == num_splits) ? nt_k : (tj_beg + chunk);

    // Activation source: the global rows (`a_stride = K`, tile base 0) or the block's LDS slices.
    const int8_t* a_src    = a_i8;
    uint32_t      a_stride = K;
    uint32_t      a_tj0    = 0u;
    if constexpr (UseLdsA) {
        // Everything up to here is block-uniform (kernel args + block indices), so this barrier is never divergent.
        __shared__ int8_t s_a[kFitqDenseALdsBytes] __attribute__((aligned(16)));
        const uint32_t slice_bytes = (tj_end > tj_beg) ? ((tj_end - tj_beg) << 4) : 0u;
        const uint32_t q = slice_bytes >> 3;
        for (uint32_t m = 0u; m < M; ++m) {
            const uint2* src = reinterpret_cast<const uint2*>(
                a_i8 + static_cast<uint64_t>(m) * K + (static_cast<uint64_t>(tj_beg) << 4));
            uint2* dst = reinterpret_cast<uint2*>(s_a + static_cast<uint64_t>(m) * slice_bytes);
            for (uint32_t i = tid; i < q; i += 256u) dst[i] = src[i];
        }
        lds_barrier();
        a_src    = s_a;
        a_stride = slice_bytes;
        a_tj0    = tj_beg;
    }
    if (row_w >= N) return; // wave-uniform
    const uint32_t row_g  = row_w + n_sub;

    const uint32_t  ti     = row_w >> 4;
    const uint32_t* row_st = streams + static_cast<uint64_t>(ti) * nt_k * FitqTraits<CT>::kW;
    const auto      lmap   = make_fitq_tile_lane_map<CT>(lane);

    if (M == 1u) {
        const int32_t acc = fitq_dense_packed_m1_range<CT>(a_src, a_tj0, row_st, tj_beg, tj_end, lane, k_half);
        const int32_t tot = acc + __shfl_xor(acc, 16);
        if (k_half == 0u && row_g < N) {
            partial_i32[static_cast<uint64_t>(split) * N + row_g] = tot;
        }
        return;
    }

    if (M <= 4u) {
        int32_t acc[4] = {0, 0, 0, 0};
        if (tj_beg < tj_end) {
            // 2-tile groups, register double-buffered: the next group's 2 tile fetches are in flight while the
            // current group is unpacked / dotted. Pure wrapping int32 sums => bit-identical to the 1-tile walk.
            constexpr uint32_t kU = 2u;
            uint2 cur_regs[kU];
            #pragma unroll
            for (uint32_t u = 0u; u < kU; ++u) {
                cur_regs[u] = (tj_beg + u < tj_end)
                    ? fetch_tile_16x16_regs<CT>(
                          row_st + static_cast<uint64_t>(tj_beg + u) * FitqTraits<CT>::kW, lane)
                    : make_uint2(0u, 0u);
            }
            for (uint32_t tj = tj_beg; tj < tj_end; tj += kU) {
                uint2 next_regs[kU];
                #pragma unroll
                for (uint32_t u = 0u; u < kU; ++u) {
                    next_regs[u] = (tj + kU + u < tj_end)
                        ? fetch_tile_16x16_regs<CT>(
                              row_st + static_cast<uint64_t>(tj + kU + u) * FitqTraits<CT>::kW, lane)
                        : make_uint2(0u, 0u);
                }
                #pragma unroll
                for (uint32_t u = 0u; u < kU; ++u) {
                    if (tj + u < tj_end) {
                        const uint2 q8 = unpack_tile_16x16_regs<CT>(cur_regs[u], lmap);
                        const uint32_t col_off = ((tj + u - a_tj0) << 4) + (k_half << 3);
                        #pragma unroll
                        for (uint32_t dm = 0u; dm < 4u; ++dm) {
                            if (dm < M) {
                                const uint2 a8 = *reinterpret_cast<const uint2*>(
                                    a_src + static_cast<uint64_t>(dm) * a_stride + col_off);
                                acc[dm] = fitq_sudot4(a8.x, q8.x, acc[dm]);
                                acc[dm] = fitq_sudot4(a8.y, q8.y, acc[dm]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (uint32_t u = 0u; u < kU; ++u) cur_regs[u] = next_regs[u];
            }
        }
        #pragma unroll
        for (uint32_t dm = 0u; dm < 4u; ++dm) {
            if (dm < M) {
                const int32_t tot = acc[dm] + __shfl_xor(acc[dm], 16);
                if (k_half == 0u && row_g < N) {
                    partial_i32[(static_cast<uint64_t>(split) * M + dm) * N + row_g] = tot;
                }
            }
        }
        return;
    }

    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mr = min(8u, M - m0);
        int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        if (tj_beg < tj_end) {
            constexpr uint32_t kU = 2u; // 2-tile register double-buffering (see the `M <= 4` branch)
            uint2 cur_regs[kU];
            #pragma unroll
            for (uint32_t u = 0u; u < kU; ++u) {
                cur_regs[u] = (tj_beg + u < tj_end)
                    ? fetch_tile_16x16_regs<CT>(
                          row_st + static_cast<uint64_t>(tj_beg + u) * FitqTraits<CT>::kW, lane)
                    : make_uint2(0u, 0u);
            }
            for (uint32_t tj = tj_beg; tj < tj_end; tj += kU) {
                uint2 next_regs[kU];
                #pragma unroll
                for (uint32_t u = 0u; u < kU; ++u) {
                    next_regs[u] = (tj + kU + u < tj_end)
                        ? fetch_tile_16x16_regs<CT>(
                              row_st + static_cast<uint64_t>(tj + kU + u) * FitqTraits<CT>::kW, lane)
                        : make_uint2(0u, 0u);
                }
                #pragma unroll
                for (uint32_t u = 0u; u < kU; ++u) {
                    if (tj + u < tj_end) {
                        const uint2 q8 = unpack_tile_16x16_regs<CT>(cur_regs[u], lmap);
                        const uint32_t col_off = ((tj + u - a_tj0) << 4) + (k_half << 3);
                        #pragma unroll
                        for (uint32_t dm = 0u; dm < 8u; ++dm) {
                            if (dm < mr) {
                                const uint2 a8 = *reinterpret_cast<const uint2*>(
                                    a_src + static_cast<uint64_t>(m0 + dm) * a_stride + col_off);
                                acc[dm] = fitq_sudot4(a8.x, q8.x, acc[dm]);
                                acc[dm] = fitq_sudot4(a8.y, q8.y, acc[dm]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (uint32_t u = 0u; u < kU; ++u) cur_regs[u] = next_regs[u];
            }
        }

        #pragma unroll
        for (uint32_t dm = 0u; dm < 8u; ++dm) {
            if (dm < mr) {
                const int32_t tot = acc[dm] + __shfl_xor(acc[dm], 16);
                if (k_half == 0u && row_g < N) {
                    partial_i32[(static_cast<uint64_t>(split) * M + (m0 + dm)) * N + row_g] = tot;
                }
            }
        }
    }
}

template <int CT, bool UseLdsA>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_packed_splitk_p1(const int8_t* __restrict__ a_i8,
                                   const uint32_t* __restrict__ streams,
                                   int32_t* __restrict__ partial_i32,
                                   uint32_t M,
                                   uint32_t N,
                                   uint32_t K,
                                   uint32_t num_splits) {
    fitq_dense_packed_splitk_p1_body<CT, UseLdsA>(a_i8, streams, partial_i32, M, N, K, num_splits);
}

// ============================================================================
// P17 W4 `MAGNETO_FITQ_PACKED_FUSED_SK_P17`: single-launch Packed Split-K (`k_fitq_dense_packed_splitk_p1` body +
// `k_fitq_dense_splitk_p2` epilogue) with a self-resetting arrival counter. Mirrors `k_fitq_dense_plain8_fused_sk`.
// ============================================================================
// Grid `(gx_p1, num_splits)` (identical to the p1 launch); ONE block == one (128-column tile `nb = blockIdx.x`, K split), so
// the tile counter `counters[nb]` expects exactly `num_splits` arrivals (`num_splits` in {2, 4}). Every block runs the p1 body
// (exact int32 partials in the p1 layout `partial_i32[(split * M + m) * N + row]`), then: `release`-fence (agent) by every
// thread -> LDS-only barrier -> thread 0 `fetch_add`s the counter. The LAST arrival resets the counter to 0 (self-resetting:
// back-to-back launches and `hipGraph` replays need no memset) and runs the `k_fitq_dense_splitk_p2` epilogue verbatim for its
// tile's 128 columns x `M` tokens (wave `w` owns tokens `w, w + 8, ...`; lane `l` owns the 4 columns `4l..4l+3`, so the
// `rot_out` Hadamard is `wave32_hadamard_lds_128_strict` on a wave-private `s_y[wave]`). NO acquire fence (it lowers to
// `global_inv` on gfx1201): the partials are read with `__hip_atomic_load(RELAXED, AGENT)` (device-coherent, bypasses the
// non-coherent L0) and were drained by the release fences before the ticket. Wrapping int32 sums are associative =>
// bit-identical to p1 + p2. ZERO `__syncthreads()`. Blocks past `N` / `num_splits` (2048-wave-stall padding) return BEFORE any
// barrier / arrival and are not counted. `UseLdsA` selects the activation-staging p1 body (see `kFitqDenseALdsBytes`).
template <int CT, bool UseLdsA>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_packed_fused_sk(const int8_t* __restrict__ a_i8,
                                  const uint32_t* __restrict__ streams,
                                  const float* __restrict__ amax_f32,
                                  const int32_t* __restrict__ sum_a_i32,
                                  const uint16_t* __restrict__ s_row_f16,
                                  const uint32_t* __restrict__ out_signs_u32,
                                  void* __restrict__ y_out,
                                  uint16_t* __restrict__ y_out2,
                                  int32_t* partial_i32,
                                  uint32_t* counters,
                                  uint32_t M,
                                  uint32_t N,
                                  uint32_t K,
                                  uint32_t rot_out,
                                  uint32_t num_splits,
                                  uint32_t ld_out,
                                  float eff_unit,
                                  bool out_is_f32,
                                  uint32_t split_n) {
    // LDS budget: epilogue `s_y` (4 KiB) + `s_last` + (UseLdsA) the 8 KiB activation stage of the p1 body => <= 12.1 KiB/WG
    // (>= 5 WGs/CU of the 64 KiB LDS), well inside `__launch_bounds__(256, 2)`.
    static_assert(8u * 128u * sizeof(float) + sizeof(uint32_t) + (UseLdsA ? kFitqDenseALdsBytes : 0u) <= 16384u,
                  "k_fitq_dense_packed_fused_sk LDS budget");
    __shared__ float    s_y[8][128];
    __shared__ uint32_t s_last;

    const uint32_t nb    = blockIdx.x;
    const uint32_t split = blockIdx.y;
    if (nb * 128u >= N || split >= num_splits) return; // block-uniform, before any barrier / arrival

    fitq_dense_packed_splitk_p1_body<CT, UseLdsA>(a_i8, streams, partial_i32, M, N, K, num_splits);

    // ---- arrival: release (every thread's partial stores) -> LDS barrier -> one relaxed agent fetch_add ----
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (tid == 0u) {
        const uint32_t prev = __hip_atomic_fetch_add(counters + nb, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const bool     last = (prev + 1u == num_splits);
        if (last) {
            // Every arrival of this tile has happened (no other block touches `counters[nb]` again in this launch).
            __hip_atomic_store(counters + nb, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        s_last = last ? 1u : 0u;
    }
    lds_barrier();
    if (s_last == 0u) return; // no acquire fence on purpose (it lowers to `global_inv` on gfx1201)

    // ---- last arrival: exact `k_fitq_dense_splitk_p2` epilogue for columns [col0, col0 + 128) x tokens [0, M) ----
    constexpr int32_t kC256 = FitqTraits<CT>::kC256;
    const uint32_t col0 = nb * 128u;
    const uint32_t col4 = lane * 4u;
    const uint64_t split_stride = static_cast<uint64_t>(M) * N;
    // P17 W4 split output: identical remap to `k_fitq_dense_splitk_p2` (a 128-column tile lies wholly on one side).
    const bool     use_split2 = (!out_is_f32 && y_out2 != nullptr && split_n > 0u && split_n < N && (split_n & 127u) == 0u);
    const bool     in_second  = (use_split2 && col0 >= split_n);
    const uint32_t ld_dst     = use_split2 ? (in_second ? (N - split_n) : split_n) : ld_out;
    const uint32_t dcol0      = in_second ? (col0 - split_n) : col0;
    uint16_t* const y_bf      = in_second ? y_out2 : static_cast<uint16_t*>(y_out);
    for (uint32_t m = wave; m < M; m += 8u) {
        const float tok_s = (amax_f32[m] / 127.0f) * eff_unit * (1.0f / 256.0f);
        float val[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t col = col0 + col4 + j;
            float v = 0.0f;
            if (col < N) {
                int32_t tot = 0;
                for (uint32_t s2 = 0u; s2 < num_splits; ++s2) {
                    tot += __hip_atomic_load(partial_i32 + static_cast<uint64_t>(s2) * split_stride +
                                                 static_cast<uint64_t>(m) * N + col,
                                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                const float centered = 256.0f * static_cast<float>(tot) -
                                       static_cast<float>(kC256) * static_cast<float>(sum_a_i32[m]);
                const float sr       = __half2float(__ushort_as_half(s_row_f16[col]));
                v = centered * tok_s * sr;
            }
            val[j] = v;
        }
        const uint64_t out_idx = static_cast<uint64_t>(m) * ld_dst + dcol0 + col4;
        if (rot_out <= 1u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (col0 + col4 + j < N) {
                    if (out_is_f32) static_cast<float*>(y_out)[out_idx + j] = val[j];
                    else            y_bf[out_idx + j] = f2bf_rne(val[j]);
                }
            }
        } else {
            s_y[wave][col4 + 0u] = val[0];
            s_y[wave][col4 + 1u] = val[1];
            s_y[wave][col4 + 2u] = val[2];
            s_y[wave][col4 + 3u] = val[3];
            wave32_hadamard_lds_128_strict(s_y[wave], lane, rot_out);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t g_col = col0 + col4 + j;
                if (g_col < N) {
                    const float o = s_y[wave][col4 + j] * fitq_sign_at(out_signs_u32, g_col);
                    if (out_is_f32) static_cast<float*>(y_out)[out_idx + j] = o;
                    else            y_bf[out_idx + j] = f2bf_rne(o);
                }
            }
        }
    }
}

// Generalized Split-K p2 (Plain8 `kC256 = 128*256, eff_unit = 1` or any Packed CT `kC256 = FitqTraits<CT>::kC256,
// eff_unit = unit`): exact int32 sum of the `num_splits` partials (int32 wrap-around addition is associative, so the
// total is bit-identical to the single-pass accumulator), then the SAME float epilogue / fused `R_out^{-1}` /
// `out_signs` / BF16-or-F32 store as `k_fitq_dense_a8_simt` => 0-bit-diff (`rows_exact`) vs single-pass.
__global__ __launch_bounds__(128, 2)
void k_fitq_dense_splitk_p2(const int32_t* __restrict__ partial_i32,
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
                            int32_t kC256,
                            float eff_unit,
                            bool out_is_f32,
                            uint16_t* __restrict__ y_out2,
                            uint32_t split_n) {
    const uint32_t nb   = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (m >= M || row0 >= N) return;
    // P17 W4 split output (BF16 only; `split_n % 128 == 0` => a 128-column tile lies wholly on one side): columns
    // `< split_n` -> `y_out` (stride `split_n`), columns `>= split_n` -> `y_out2` at `col - split_n` (stride `N - split_n`).
    // Without a split `ld_dst == ld_out`, `dcol0 == row0` and `y_bf == y_out` (the pre-P17 stores, unchanged).
    const bool     use_split2 = (!out_is_f32 && y_out2 != nullptr && split_n > 0u && split_n < N && (split_n & 127u) == 0u);
    const bool     in_second  = (use_split2 && row0 >= split_n);
    const uint32_t ld_dst     = use_split2 ? (in_second ? (N - split_n) : split_n) : ld_out;
    const uint32_t dcol0      = in_second ? (row0 - split_n) : row0;
    uint16_t* const y_bf      = in_second ? y_out2 : static_cast<uint16_t*>(y_out);

    __shared__ float s_y[128];
    const uint32_t tid   = threadIdx.x;
    const uint32_t row_g = row0 + tid;

    int32_t tot = 0;
    float   val = 0.0f;
    if (row_g < N) {
        // Issue the (up to 4) independent partial loads together; wrapping int32 sums are associative,
        // so the total is bit-identical to the sequential walk.
        const uint64_t split_stride = static_cast<uint64_t>(M) * N;
        const int32_t* pp = partial_i32 + static_cast<uint64_t>(m) * N + row_g;
        uint32_t s = 0u;
        for (; s + 4u <= num_splits; s += 4u) {
            const int32_t p0 = pp[static_cast<uint64_t>(s) * split_stride];
            const int32_t p1 = pp[static_cast<uint64_t>(s + 1u) * split_stride];
            const int32_t p2 = pp[static_cast<uint64_t>(s + 2u) * split_stride];
            const int32_t p3 = pp[static_cast<uint64_t>(s + 3u) * split_stride];
            tot += (p0 + p1) + (p2 + p3);
        }
        for (; s < num_splits; ++s) {
            tot += pp[static_cast<uint64_t>(s) * split_stride];
        }
        const float tok_s    = (amax_f32[m] / 127.0f) * eff_unit * (1.0f / 256.0f);
        const float centered = 256.0f * static_cast<float>(tot) -
                               static_cast<float>(kC256) * static_cast<float>(sum_a_i32[m]);
        const float sr       = __half2float(__ushort_as_half(s_row_f16[row_g]));
        val = centered * tok_s * sr;
    }

    // Fast path when `rot_out <= 1`: ZERO LDS and ZERO barrier! Every lane computes its exact `val`; each aligned
    // group of 4 consecutive lanes then gathers the 4 neighbours with wave-uniform `__shfl_down` (all 32 lanes
    // participate before any branch) and lane `(tid & 3) == 0` emits ONE 16 B (F32) / 8 B (BF16) store.
    // Ragged `N` tails / unaligned `ld_out` or base fall back to the exact scalar stores.
    if (rot_out <= 1u) {
        const uint64_t idx = static_cast<uint64_t>(m) * ld_dst + dcol0 + tid;
        if (out_is_f32) {
            const float v1 = __shfl_down(val, 1);
            const float v2 = __shfl_down(val, 2);
            const float v3 = __shfl_down(val, 3);
            if ((tid & 3u) == 0u) {
                float* dst = static_cast<float*>(y_out) + idx;
                if ((row_g + 3u) < N && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                    *reinterpret_cast<float4*>(dst) = make_float4(val, v1, v2, v3);
                } else {
                    const float vv[4] = {val, v1, v2, v3};
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        if (row_g + i < N) dst[i] = vv[i];
                    }
                }
            }
        } else {
            const uint32_t b0 = static_cast<uint32_t>(f2bf_rne(val));
            const uint32_t b1 = __shfl_down(b0, 1);
            const uint32_t b2 = __shfl_down(b0, 2);
            const uint32_t b3 = __shfl_down(b0, 3);
            if ((tid & 3u) == 0u) {
                uint16_t* dst = y_bf + idx;
                if ((row_g + 3u) < N && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
                    *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
                } else {
                    const uint32_t bb[4] = {b0, b1, b2, b3};
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        if (row_g + i < N) dst[i] = static_cast<uint16_t>(bb[i]);
                    }
                }
            }
        }
        return;
    }

    s_y[tid] = val;
    lds_barrier();

    if (tid < 32u) {
        wave32_hadamard_lds_128_strict(s_y, tid, rot_out);
        const uint32_t col4 = tid * 4u;
        // Full 4-column group with a naturally aligned destination => one 16 B (F32) / 8 B (BF16) store;
        // otherwise (ragged `N` tail / unaligned `ld_out` or base) the exact scalar path below.
        const bool full4 = (row0 + col4 + 3u) < N;
        if (out_is_f32) {
            float* dst = static_cast<float*>(y_out) + static_cast<uint64_t>(m) * ld_dst + dcol0 + col4;
            if (full4 && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                float4 v4;
                v4.x = s_y[col4 + 0u] * fitq_sign_at(out_signs_u32, row0 + col4 + 0u);
                v4.y = s_y[col4 + 1u] * fitq_sign_at(out_signs_u32, row0 + col4 + 1u);
                v4.z = s_y[col4 + 2u] * fitq_sign_at(out_signs_u32, row0 + col4 + 2u);
                v4.w = s_y[col4 + 3u] * fitq_sign_at(out_signs_u32, row0 + col4 + 3u);
                *reinterpret_cast<float4*>(dst) = v4;
            } else {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = row0 + col4 + i;
                    if (g_col < N) {
                        dst[i] = s_y[col4 + i] * fitq_sign_at(out_signs_u32, g_col);
                    }
                }
            }
        } else {
            uint16_t* dst = y_bf + static_cast<uint64_t>(m) * ld_dst + dcol0 + col4;
            if (full4 && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
                uint32_t o[4];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    o[i] = static_cast<uint32_t>(
                        f2bf_rne(s_y[col4 + i] * fitq_sign_at(out_signs_u32, row0 + col4 + i)));
                }
                *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
            } else {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t g_col = row0 + col4 + i;
                    if (g_col < N) {
                        dst[i] = f2bf_rne(s_y[col4 + i] * fitq_sign_at(out_signs_u32, g_col));
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ float fitq_sign_bit(uint32_t word, uint32_t i) {
    return (((word >> i) & 1u) != 0u) ? -1.0f : 1.0f;
}

// Single-pass Plain8 GEMV with fused `rot_out == 128` Hadamard (`kOutF32` = false/true, `kM` in 1..4, `K <= 4096`):
// 1 block owns 128 output rows (`nb = blockIdx.x`, `row0 = nb * 128u`) across all `kM` tokens (`grid.y = 1`).
// Stages `a_i8[0..kM-1, 0..K)` ONCE into `<= 16 KiB` LDS `s_a`; each of the 8 waves owns 16 contiguous output rows
// (`row0 + wave * 16u + dr`) and streams the weight matrix ONCE across all `kM` tokens (4 rows at a time,
// 100%-coalesced `uint4` loads), accumulating exact wrapping int32 via `fitq_sudot4`. Writes `kM * 128` scaled
// floats into `s_y[kM][128]`; waves `0..kM-1` run `wave32_hadamard_lds_128_strict` concurrently, apply
// `out_signs_u32`, and emit vectorized `float4`/`uint2` stores.
// Wrapping int32 sums are associative => 0-bit-diff vs `k_fitq_dense_plain8_splitk_p1 + k_fitq_dense_splitk_p2`.
template <bool kOutF32, uint32_t kM>
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_rot128_singlepass(const int8_t* __restrict__ a_i8,
                                     const float* __restrict__ amax_f32,
                                     const int32_t* __restrict__ sum_a_i32,
                                     const uint8_t* __restrict__ p8_u8,
                                     const uint16_t* __restrict__ s_row_f16,
                                     const uint32_t* __restrict__ out_signs_u32,
                                     void* __restrict__ y_out,
                                     uint32_t N,
                                     uint32_t K,
                                     uint32_t ld_out) {
    static_assert(kM >= 1u && kM <= 4u, "kM must be in 1..4");
    const uint32_t nb   = blockIdx.x;
    const uint32_t row0 = nb * 128u;
    if (row0 >= N) return;

    __shared__ int8_t s_a[kM * 4096u] __attribute__((aligned(16)));
    __shared__ float  s_y[kM][128]    __attribute__((aligned(16)));

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k16  = K >> 4; // (K & 63u) == 0u && K <= 4096u => k16 <= 256, multiple of 4

    // Stage `a_i8[0..kM-1, 0..K)` into LDS `s_a` once (at most 1 uint4 load/thread/token since k16 <= 256).
    uint4* s_a4 = reinterpret_cast<uint4*>(s_a);
    #pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
        if (tid < k16) {
            const uint4* a_glob = reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(m) * K);
            s_a4[m * k16 + tid] = a_glob[tid];
        }
    }
    lds_barrier();

    const uint32_t r_base = row0 + wave * 16u;
    const uint64_t K64    = static_cast<uint64_t>(K);
    float tok_s[kM];
    float bias[kM];
    #pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
        tok_s[m] = (amax_f32[m] / 127.0f) * (1.0f / 256.0f);
        bias[m]  = static_cast<float>(128 * 256) * static_cast<float>(sum_a_i32[m]);
    }

    // Each wave processes its 16 output rows in 4 groups of 4 rows, reading weights ONCE for all `kM` tokens.
    for (uint32_t dr0 = 0u; dr0 < 16u; dr0 += 4u) {
        const uint32_t r0 = r_base + dr0;
        const uint4*   w0 = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r0 + 0u) * K64);
        const uint4*   w1 = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r0 + 1u) * K64);
        const uint4*   w2 = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r0 + 2u) * K64);
        const uint4*   w3 = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r0 + 3u) * K64);

        int32_t acc0[kM], acc1[kM], acc2[kM], acc3[kM];
        #pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            acc0[m] = 0; acc1[m] = 0; acc2[m] = 0; acc3[m] = 0;
        }
        for (uint32_t i = lane; i < k16; i += 32u) {
            const uint4 wv0 = w0[i];
            const uint4 wv1 = w1[i];
            const uint4 wv2 = w2[i];
            const uint4 wv3 = w3[i];
            #pragma unroll
            for (uint32_t m = 0u; m < kM; ++m) {
                const uint4 av = s_a4[m * k16 + i];
                acc0[m] = fitq_sudot4(av.x, wv0.x, acc0[m]);
                acc1[m] = fitq_sudot4(av.x, wv1.x, acc1[m]);
                acc2[m] = fitq_sudot4(av.x, wv2.x, acc2[m]);
                acc3[m] = fitq_sudot4(av.x, wv3.x, acc3[m]);
                acc0[m] = fitq_sudot4(av.y, wv0.y, acc0[m]);
                acc1[m] = fitq_sudot4(av.y, wv1.y, acc1[m]);
                acc2[m] = fitq_sudot4(av.y, wv2.y, acc2[m]);
                acc3[m] = fitq_sudot4(av.y, wv3.y, acc3[m]);
                acc0[m] = fitq_sudot4(av.z, wv0.z, acc0[m]);
                acc1[m] = fitq_sudot4(av.z, wv1.z, acc1[m]);
                acc2[m] = fitq_sudot4(av.z, wv2.z, acc2[m]);
                acc3[m] = fitq_sudot4(av.z, wv3.z, acc3[m]);
                acc0[m] = fitq_sudot4(av.w, wv0.w, acc0[m]);
                acc1[m] = fitq_sudot4(av.w, wv1.w, acc1[m]);
                acc2[m] = fitq_sudot4(av.w, wv2.w, acc2[m]);
                acc3[m] = fitq_sudot4(av.w, wv3.w, acc3[m]);
            }
        }

        const float sr0 = (lane == 0u) ? __half2float(__ushort_as_half(s_row_f16[r0 + 0u])) : 0.0f;
        const float sr1 = (lane == 0u) ? __half2float(__ushort_as_half(s_row_f16[r0 + 1u])) : 0.0f;
        const float sr2 = (lane == 0u) ? __half2float(__ushort_as_half(s_row_f16[r0 + 2u])) : 0.0f;
        const float sr3 = (lane == 0u) ? __half2float(__ushort_as_half(s_row_f16[r0 + 3u])) : 0.0f;
        const uint32_t sy_off = wave * 16u + dr0;

        #pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            int32_t t0 = acc0[m], t1 = acc1[m], t2 = acc2[m], t3 = acc3[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                t0 += __shfl_xor(t0, off);
                t1 += __shfl_xor(t1, off);
                t2 += __shfl_xor(t2, off);
                t3 += __shfl_xor(t3, off);
            }
            if (lane == 0u) {
                s_y[m][sy_off + 0u] = (256.0f * static_cast<float>(t0) - bias[m]) * tok_s[m] * sr0;
                s_y[m][sy_off + 1u] = (256.0f * static_cast<float>(t1) - bias[m]) * tok_s[m] * sr1;
                s_y[m][sy_off + 2u] = (256.0f * static_cast<float>(t2) - bias[m]) * tok_s[m] * sr2;
                s_y[m][sy_off + 3u] = (256.0f * static_cast<float>(t3) - bias[m]) * tok_s[m] * sr3;
            }
        }
    }
    lds_barrier();

    if (wave < kM) {
        wave32_hadamard_lds_128_strict(s_y[wave], lane, 128u);
        const uint32_t col4 = lane * 4u;
        const uint32_t osw  = out_signs_u32[(row0 + col4) >> 5] >> (col4 & 31u);
        if constexpr (kOutF32) {
            float* dst = static_cast<float*>(y_out) + static_cast<uint64_t>(wave) * ld_out + row0 + col4;
            float4 v4;
            v4.x = s_y[wave][col4 + 0u] * fitq_sign_bit(osw, 0u);
            v4.y = s_y[wave][col4 + 1u] * fitq_sign_bit(osw, 1u);
            v4.z = s_y[wave][col4 + 2u] * fitq_sign_bit(osw, 2u);
            v4.w = s_y[wave][col4 + 3u] * fitq_sign_bit(osw, 3u);
            if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                *reinterpret_cast<float4*>(dst) = v4;
            } else {
                dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
            }
        } else {
            uint16_t* dst = static_cast<uint16_t*>(y_out) + static_cast<uint64_t>(wave) * ld_out + row0 + col4;
            const uint32_t b0 = static_cast<uint32_t>(f2bf_rne(s_y[wave][col4 + 0u] * fitq_sign_bit(osw, 0u)));
            const uint32_t b1 = static_cast<uint32_t>(f2bf_rne(s_y[wave][col4 + 1u] * fitq_sign_bit(osw, 1u)));
            const uint32_t b2 = static_cast<uint32_t>(f2bf_rne(s_y[wave][col4 + 2u] * fitq_sign_bit(osw, 2u)));
            const uint32_t b3 = static_cast<uint32_t>(f2bf_rne(s_y[wave][col4 + 3u] * fitq_sign_bit(osw, 3u)));
            if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
                *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
            } else {
                dst[0] = static_cast<uint16_t>(b0); dst[1] = static_cast<uint16_t>(b1);
                dst[2] = static_cast<uint16_t>(b2); dst[3] = static_cast<uint16_t>(b3);
            }
        }
    }
}

// Register-resident M == 1 single-pass Plain8 GEMV + fused `rot_out == 128` Hadamard (`kK` == 2048 or 4096):
// 1 block owns 128 output rows across 16 waves (8 rows/wave, `blockDim = 512`), staging `a_i8` ONCE in wave
// registers (`a_reg[kNVec]`, ZERO LDS reads inside the K-loop) and bursting 4 rows at a time in parallel.
// Wrapping int32 sums are associative => 0-bit-diff vs Split-K `k_fitq_dense_plain8_m1_2row + splitk_p2`.
template <bool kOutF32, uint32_t kK>
__global__ __launch_bounds__(512, 2)
void k_fitq_plain8_rot128_m1_reg(const int8_t* __restrict__ a_i8,
                                 const float* __restrict__ amax_f32,
                                 const int32_t* __restrict__ sum_a_i32,
                                 const uint8_t* __restrict__ p8_u8,
                                 const uint16_t* __restrict__ s_row_f16,
                                 const uint32_t* __restrict__ out_signs_u32,
                                 void* __restrict__ y_out,
                                 uint32_t N,
                                 uint32_t ld_out,
                                 uint16_t* __restrict__ y_out2,
                                 uint32_t split_n) {
    static_assert(kK == 2048u || kK == 4096u, "kK must be 2048 or 4096");
    constexpr uint32_t kNVec = (kK >> 4) / 32u; // 4 for K=2048, 8 for K=4096
    const uint32_t row0 = blockIdx.x * 128u;
    if (row0 >= N) return;

    __shared__ float s_y[128] __attribute__((aligned(16)));

    const uint32_t wave = threadIdx.x >> 5; // 0..15
    const uint32_t lane = threadIdx.x & 31u;

    const uint4* a_glob = reinterpret_cast<const uint4*>(a_i8);
    uint4 a_reg[kNVec];
    #pragma unroll
    for (uint32_t s = 0u; s < kNVec; ++s) {
        a_reg[s] = a_glob[s * 32u + lane];
    }

    const float tok_s = (amax_f32[0] / 127.0f) * (1.0f / 256.0f);
    const float bias  = static_cast<float>(128 * 256) * static_cast<float>(sum_a_i32[0]);
    const uint32_t r_base = row0 + wave * 8u;
    const uint64_t K64    = static_cast<uint64_t>(kK);

    #pragma unroll
    for (uint32_t dr0 = 0u; dr0 < 8u; dr0 += 4u) {
        const uint32_t r0 = r_base + dr0;
        const uint4* w0 = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r0 + 0u) * K64);
        const uint4* w1 = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r0 + 1u) * K64);
        const uint4* w2 = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r0 + 2u) * K64);
        const uint4* w3 = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r0 + 3u) * K64);

        int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        #pragma unroll
        for (uint32_t s = 0u; s < kNVec; ++s) {
            const uint32_t idx = s * 32u + lane;
            const uint4 wv0 = w0[idx];
            const uint4 wv1 = w1[idx];
            const uint4 wv2 = w2[idx];
            const uint4 wv3 = w3[idx];
            const uint4 av  = a_reg[s];
            c0 = fitq_sudot4(av.x, wv0.x, c0);
            c1 = fitq_sudot4(av.x, wv1.x, c1);
            c2 = fitq_sudot4(av.x, wv2.x, c2);
            c3 = fitq_sudot4(av.x, wv3.x, c3);
            c0 = fitq_sudot4(av.y, wv0.y, c0);
            c1 = fitq_sudot4(av.y, wv1.y, c1);
            c2 = fitq_sudot4(av.y, wv2.y, c2);
            c3 = fitq_sudot4(av.y, wv3.y, c3);
            c0 = fitq_sudot4(av.z, wv0.z, c0);
            c1 = fitq_sudot4(av.z, wv1.z, c1);
            c2 = fitq_sudot4(av.z, wv2.z, c2);
            c3 = fitq_sudot4(av.z, wv3.z, c3);
            c0 = fitq_sudot4(av.w, wv0.w, c0);
            c1 = fitq_sudot4(av.w, wv1.w, c1);
            c2 = fitq_sudot4(av.w, wv2.w, c2);
            c3 = fitq_sudot4(av.w, wv3.w, c3);
        }
        const float sr0 = (lane == 0u) ? __half2float(__ushort_as_half(s_row_f16[r0 + 0u])) : 0.0f;
        const float sr1 = (lane == 0u) ? __half2float(__ushort_as_half(s_row_f16[r0 + 1u])) : 0.0f;
        const float sr2 = (lane == 0u) ? __half2float(__ushort_as_half(s_row_f16[r0 + 2u])) : 0.0f;
        const float sr3 = (lane == 0u) ? __half2float(__ushort_as_half(s_row_f16[r0 + 3u])) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            c0 += __shfl_xor(c0, off);
            c1 += __shfl_xor(c1, off);
            c2 += __shfl_xor(c2, off);
            c3 += __shfl_xor(c3, off);
        }
        if (lane == 0u) {
            const uint32_t sy_off = wave * 8u + dr0;
            s_y[sy_off + 0u] = (256.0f * static_cast<float>(c0) - bias) * tok_s * sr0;
            s_y[sy_off + 1u] = (256.0f * static_cast<float>(c1) - bias) * tok_s * sr1;
            s_y[sy_off + 2u] = (256.0f * static_cast<float>(c2) - bias) * tok_s * sr2;
            s_y[sy_off + 3u] = (256.0f * static_cast<float>(c3) - bias) * tok_s * sr3;
        }
    }
    lds_barrier();

    if (wave == 0u) {
        wave32_hadamard_lds_128_strict(s_y, lane, 128u);
        const uint32_t col4 = lane * 4u;
        const uint32_t osw  = out_signs_u32[(row0 + col4) >> 5] >> (col4 & 31u);
        if constexpr (kOutF32) {
            float* dst = static_cast<float*>(y_out) + row0 + col4;
            float4 v4;
            v4.x = s_y[col4 + 0u] * fitq_sign_bit(osw, 0u);
            v4.y = s_y[col4 + 1u] * fitq_sign_bit(osw, 1u);
            v4.z = s_y[col4 + 2u] * fitq_sign_bit(osw, 2u);
            v4.w = s_y[col4 + 3u] * fitq_sign_bit(osw, 3u);
            if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                *reinterpret_cast<float4*>(dst) = v4;
            } else {
                dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
            }
        } else {
            // P17 W4 split output (`M == 1`: row stride irrelevant): tile `>= split_n` -> `y_out2 + (row0 - split_n)`.
            const bool use_split2 = (y_out2 != nullptr && split_n > 0u && split_n < N && (split_n & 127u) == 0u);
            uint16_t*  dst = (use_split2 && row0 >= split_n)
                                 ? (y_out2 + (row0 - split_n) + col4)
                                 : (static_cast<uint16_t*>(y_out) + row0 + col4);
            const uint32_t b0 = static_cast<uint32_t>(f2bf_rne(s_y[col4 + 0u] * fitq_sign_bit(osw, 0u)));
            const uint32_t b1 = static_cast<uint32_t>(f2bf_rne(s_y[col4 + 1u] * fitq_sign_bit(osw, 1u)));
            const uint32_t b2 = static_cast<uint32_t>(f2bf_rne(s_y[col4 + 2u] * fitq_sign_bit(osw, 2u)));
            const uint32_t b3 = static_cast<uint32_t>(f2bf_rne(s_y[col4 + 3u] * fitq_sign_bit(osw, 3u)));
            if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
                *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
            } else {
                dst[0] = static_cast<uint16_t>(b0); dst[1] = static_cast<uint16_t>(b1);
                dst[2] = static_cast<uint16_t>(b2); dst[3] = static_cast<uint16_t>(b3);
            }
        }
    }
    (void)ld_out;
    if constexpr (kOutF32) { (void)y_out2; (void)split_n; }
}

// Fused 4-projection Plain8 GEMV (`wq[3072] | wk[1024] | wv[1024] | gate_r[3456]` = 8576 rows, K=2304):
// Runs ALL 4 matrices concurrently across all 64 CUs (`1072` blocks, ZERO Split-K, 2x unrolled M=1 fast path)!
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_inproj4_p1(const int8_t* __restrict__ a8_quad,
                              const uint8_t* __restrict__ wq_u8,
                              const uint8_t* __restrict__ wk_u8,
                              const uint8_t* __restrict__ wv_u8,
                              const uint8_t* __restrict__ wgr_u8,
                              int32_t* __restrict__ partial_i32,
                              uint32_t M) {
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 8u + wave;
    if (r >= 8576u) return;

    uint32_t slot = 0u;
    uint32_t lr   = r;
    const uint8_t* w_base = wq_u8;
    if (r >= 5120u) {
        slot = 3u; lr = r - 5120u; w_base = wgr_u8;
    } else if (r >= 4096u) {
        slot = 2u; lr = r - 4096u; w_base = wv_u8;
    } else if (r >= 3072u) {
        slot = 1u; lr = r - 3072u; w_base = wk_u8;
    }

    constexpr uint32_t kK   = 2304u;
    constexpr uint32_t kK16 = kK >> 4; // 144 uint4s
    const uint4* w_row = reinterpret_cast<const uint4*>(w_base + static_cast<uint64_t>(lr) * kK);
    const int8_t* a_slot = a8_quad + static_cast<uint64_t>(slot) * M * kK;

    if (M == 1u) {
        const uint4* a_row = reinterpret_cast<const uint4*>(a_slot);
        int32_t acc0 = 0, acc1 = 0;
        uint32_t i = lane;
        for (; i + 32u < kK16; i += 64u) {
            const uint4 w0 = w_row[i];
            const uint4 a0 = a_row[i];
            const uint4 w1 = w_row[i + 32u];
            const uint4 a1 = a_row[i + 32u];
            acc0 = fitq_sudot4(a0.x, w0.x, acc0);
            acc0 = fitq_sudot4(a0.y, w0.y, acc0);
            acc0 = fitq_sudot4(a0.z, w0.z, acc0);
            acc0 = fitq_sudot4(a0.w, w0.w, acc0);
            acc1 = fitq_sudot4(a1.x, w1.x, acc1);
            acc1 = fitq_sudot4(a1.y, w1.y, acc1);
            acc1 = fitq_sudot4(a1.z, w1.z, acc1);
            acc1 = fitq_sudot4(a1.w, w1.w, acc1);
        }
        if (i < kK16) {
            const uint4 w0 = w_row[i];
            const uint4 a0 = a_row[i];
            acc0 = fitq_sudot4(a0.x, w0.x, acc0);
            acc0 = fitq_sudot4(a0.y, w0.y, acc0);
            acc0 = fitq_sudot4(a0.z, w0.z, acc0);
            acc0 = fitq_sudot4(a0.w, w0.w, acc0);
        }
        int32_t tot = acc0 + acc1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_xor(tot, off);
        }
        if (lane == 0u) partial_i32[r] = tot;
        return;
    }

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mr = min(4u, M - m0);
        int32_t acc[4] = {0, 0, 0, 0};
        for (uint32_t i = lane; i < kK16; i += 32u) {
            const uint4 wv = w_row[i];
            #pragma unroll
            for (uint32_t dm = 0u; dm < 4u; ++dm) {
                if (dm < mr) {
                    const uint4 av = reinterpret_cast<const uint4*>(
                        a_slot + static_cast<uint64_t>(m0 + dm) * kK)[i];
                    acc[dm] = fitq_sudot4(av.x, wv.x, acc[dm]);
                    acc[dm] = fitq_sudot4(av.y, wv.y, acc[dm]);
                    acc[dm] = fitq_sudot4(av.z, wv.z, acc[dm]);
                    acc[dm] = fitq_sudot4(av.w, wv.w, acc[dm]);
                }
            }
        }
        #pragma unroll
        for (uint32_t dm = 0u; dm < 4u; ++dm) {
            if (dm < mr) {
                int32_t tot = acc[dm];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tot += __shfl_xor(tot, off);
                }
                if (lane == 0u) {
                    partial_i32[static_cast<uint64_t>(m0 + dm) * 8576u + r] = tot;
                }
            }
        }
    }
}

// Fused Epilogue + Hadamard-128 + OutSigns + Direct Split Store for `inproj4` (`wq|wk|wv|gate|r` -> 5 outputs)!
__global__ __launch_bounds__(128, 2)
void k_fitq_plain8_inproj4_p2_split(const int32_t* __restrict__ partial_i32,
                                    const float* __restrict__ amax_quad,
                                    const int32_t* __restrict__ suma_quad,
                                    const uint16_t* __restrict__ sr_q,
                                    const uint16_t* __restrict__ sr_k,
                                    const uint16_t* __restrict__ sr_v,
                                    const uint16_t* __restrict__ sr_gr,
                                    const uint32_t* __restrict__ os_q,
                                    const uint32_t* __restrict__ os_k,
                                    const uint32_t* __restrict__ os_v,
                                    const uint32_t* __restrict__ os_gr,
                                    uint16_t* __restrict__ out_q,
                                    uint16_t* __restrict__ out_gate,
                                    uint16_t* __restrict__ out_k,
                                    uint16_t* __restrict__ out_v,
                                    uint16_t* __restrict__ out_r,
                                    uint32_t M) {
    const uint32_t row0 = blockIdx.x * 128u;
    const uint32_t m    = blockIdx.y;
    if (m >= M || row0 >= 8576u) return;

    uint32_t slot = 0u, local_row0 = row0;
    const uint16_t* sr_p = sr_q;
    const uint32_t* os_p = os_q;
    uint16_t* dst_base   = out_q + static_cast<uint64_t>(m) * 3072u + row0;

    if (row0 >= 8192u) {
        slot = 3u; local_row0 = row0 - 5120u; sr_p = sr_gr; os_p = os_gr;
        dst_base = out_r + static_cast<uint64_t>(m) * 384u + (row0 - 8192u);
    } else if (row0 >= 5120u) {
        slot = 3u; local_row0 = row0 - 5120u; sr_p = sr_gr; os_p = os_gr;
        dst_base = out_gate + static_cast<uint64_t>(m) * 3072u + (row0 - 5120u);
    } else if (row0 >= 4096u) {
        slot = 2u; local_row0 = row0 - 4096u; sr_p = sr_v; os_p = os_v;
        dst_base = out_v + static_cast<uint64_t>(m) * 1024u + (row0 - 4096u);
    } else if (row0 >= 3072u) {
        slot = 1u; local_row0 = row0 - 3072u; sr_p = sr_k; os_p = os_k;
        dst_base = out_k + static_cast<uint64_t>(m) * 1024u + (row0 - 3072u);
    }

    __shared__ float s_y[128];
    const uint32_t tid   = threadIdx.x;
    const uint32_t row_g = row0 + tid;
    const uint32_t lr_g  = local_row0 + tid;

    const int32_t tot      = partial_i32[static_cast<uint64_t>(m) * 8576u + row_g];
    const uint32_t sm_idx  = slot * M + m;
    const float tok_s      = (amax_quad[sm_idx] / 127.0f) * (1.0f / 256.0f);
    const float centered   = 256.0f * static_cast<float>(tot) -
                             static_cast<float>(128 * 256) * static_cast<float>(suma_quad[sm_idx]);
    const float sr         = __half2float(__ushort_as_half(sr_p[lr_g]));
    s_y[tid] = centered * tok_s * sr;
    lds_barrier();

    if (tid < 32u) {
        wave32_hadamard_lds_128_strict(s_y, tid, 128u);
        const uint32_t col4 = tid * 4u;
        uint16_t* dst = dst_base + col4;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float v = s_y[col4 + i] * fitq_sign_at(os_p, local_row0 + col4 + i);
            dst[i] = f2bf_rne(v);
        }
    }
}

// Fused Epilogue + Hadamard-128 + OutSigns + Direct Split Store for stacked `in_proj5` (`q|gate|k|v|r`, 8576 rows)!
__global__ __launch_bounds__(128, 2)
void k_fitq_plain8_inproj5_p2_split(const int32_t* __restrict__ partial_i32,
                                    const float* __restrict__ amax_f32,
                                    const int32_t* __restrict__ sum_a_i32,
                                    const uint16_t* __restrict__ s_row_f16,
                                    const uint32_t* __restrict__ out_signs_u32,
                                    uint16_t* __restrict__ out_q,
                                    uint16_t* __restrict__ out_gate,
                                    uint16_t* __restrict__ out_k,
                                    uint16_t* __restrict__ out_v,
                                    uint16_t* __restrict__ out_r,
                                    uint32_t M) {
    const uint32_t row0 = blockIdx.x * 128u;
    const uint32_t m    = blockIdx.y;
    if (m >= M || row0 >= 8576u) return;

    uint16_t* dst_base = out_q + static_cast<uint64_t>(m) * 3072u + row0;
    if (row0 >= 8192u) {
        dst_base = out_r + static_cast<uint64_t>(m) * 384u + (row0 - 8192u);
    } else if (row0 >= 7168u) {
        dst_base = out_v + static_cast<uint64_t>(m) * 1024u + (row0 - 7168u);
    } else if (row0 >= 6144u) {
        dst_base = out_k + static_cast<uint64_t>(m) * 1024u + (row0 - 6144u);
    } else if (row0 >= 3072u) {
        dst_base = out_gate + static_cast<uint64_t>(m) * 3072u + (row0 - 3072u);
    }

    __shared__ float s_y[128];
    const uint32_t tid   = threadIdx.x;
    const uint32_t row_g = row0 + tid;

    const int32_t tot    = partial_i32[static_cast<uint64_t>(m) * 8576u + row_g];
    const float tok_s    = (amax_f32[m] / 127.0f) * (1.0f / 256.0f);
    const float centered = 256.0f * static_cast<float>(tot) -
                           static_cast<float>(128 * 256) * static_cast<float>(sum_a_i32[m]);
    const float sr       = __half2float(__ushort_as_half(s_row_f16[row_g]));
    s_y[tid] = centered * tok_s * sr;
    lds_barrier();

    if (tid < 32u) {
        wave32_hadamard_lds_128_strict(s_y, tid, 128u);
        const uint32_t col4 = tid * 4u;
        uint16_t* dst = dst_base + col4;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float v = s_y[col4 + i] * fitq_sign_at(out_signs_u32, row0 + col4 + i);
            dst[i] = f2bf_rne(v);
        }
    }
}

// ============================================================================
// 4. SIMT Dense A16 Reference Path (`M = 1..16`, FP32 Acc, `rot_in=1` or Pre-Rotated)
// ============================================================================

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_a16_simt(const float* __restrict__ x_rot_f32,
                           const void* __restrict__ w_payload,
                           const uint16_t* __restrict__ s_row_f16,
                           const uint32_t* __restrict__ out_signs_u32,
                           uint16_t* __restrict__ y_bf16_out,
                           uint32_t M,
                           uint32_t N,
                           uint32_t K,
                           uint32_t rot_out,
                           float unit) {
    const uint32_t nb   = blockIdx.x;
    const uint32_t row0 = nb * 128u;
    if (row0 >= N) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    const bool     valid_w = (row_w < N);

    const uint32_t nt_k = K >> 4;
    constexpr float kCentre = IS_PLAIN8 ? 128.0f : (static_cast<float>(FitqTraits<CT>::kC256) / 256.0f);
    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;
    const float s_row_val = (row_g < N) ? __half2float(__ushort_as_half(s_row_f16[row_g])) : 0.0f;

    __shared__ float s_y[4][128];

    const uint32_t* streams = static_cast<const uint32_t*>(w_payload);
    const uint8_t*  p8_u8   = static_cast<const uint8_t*>(w_payload);

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mr = min(4u, M - m0);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (valid_w) {
            const uint32_t ti = row_w >> 4;
            for (uint32_t tj = 0u; tj < nt_k; ++tj) {
                uint2 q8;
                if constexpr (IS_PLAIN8) {
                    q8 = load_plain8_tile_16x16_wave32(p8_u8, N, K, row_w, tj << 4, lane);
                } else {
                    const uint32_t* tw = streams + (static_cast<uint64_t>(ti) * nt_k + tj) * FitqTraits<CT>::kW;
                    q8 = decode_tile_16x16_wave32<CT>(tw, lane);
                }
                const float w0 = (static_cast<float>((q8.x >>  0) & 0xFFu) - kCentre) * eff_unit;
                const float w1 = (static_cast<float>((q8.x >>  8) & 0xFFu) - kCentre) * eff_unit;
                const float w2 = (static_cast<float>((q8.x >> 16) & 0xFFu) - kCentre) * eff_unit;
                const float w3 = (static_cast<float>((q8.x >> 24) & 0xFFu) - kCentre) * eff_unit;
                const float w4 = (static_cast<float>((q8.y >>  0) & 0xFFu) - kCentre) * eff_unit;
                const float w5 = (static_cast<float>((q8.y >>  8) & 0xFFu) - kCentre) * eff_unit;
                const float w6 = (static_cast<float>((q8.y >> 16) & 0xFFu) - kCentre) * eff_unit;
                const float w7 = (static_cast<float>((q8.y >> 24) & 0xFFu) - kCentre) * eff_unit;
                const uint32_t col_off = (tj << 4) + (k_half << 3);
                #pragma unroll
                for (uint32_t dm = 0u; dm < 4u; ++dm) {
                    if (dm < mr) {
                        const float* xp = x_rot_f32 + static_cast<uint64_t>(m0 + dm) * K + col_off;
                        acc[dm] += xp[0] * w0 + xp[1] * w1 + xp[2] * w2 + xp[3] * w3
                                 + xp[4] * w4 + xp[5] * w5 + xp[6] * w6 + xp[7] * w7;
                    }
                }
            }
        }

        #pragma unroll
        for (uint32_t dm = 0u; dm < 4u; ++dm) {
            if (dm < mr) {
                const float tot = acc[dm] + __shfl_xor(acc[dm], 16);
                if (k_half == 0u) {
                    s_y[dm][wave * 16u + n_sub] = valid_w ? (tot * s_row_val) : 0.0f;
                }
            }
        }
        lds_barrier();

        if (wave < mr) {
            wave32_hadamard_lds_128_strict(s_y[wave], lane, rot_out);
            const uint32_t col4 = lane * 4u;
            uint16_t* dst = y_bf16_out + static_cast<uint64_t>(m0 + wave) * N + row0 + col4;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t g_col = row0 + col4 + i;
                if (g_col < N) {
                    float v = s_y[wave][col4 + i];
                    if (rot_out > 1u) v *= fitq_sign_at(out_signs_u32, g_col);
                    dst[i] = f2bf_rne(v);
                }
            }
        }
        lds_barrier();
    }
}

// ============================================================================
// 5. Grouped MoE SIMT Decode / Verify (`w13` + `SiTU` and `w2`, `R = 1..16`)
// ============================================================================
// `w13`: grid = (ceil(I/128), R*topk), 256T (8 waves).
//   Each block computes BOTH gate [nb*128..+128) AND up [I + nb*128..+128) for one (r, k) pair,
//   applies w13 `R_out^{-1}`, computes exact `ink_situ_bf16`, and writes `mid_bf16 [pair, nb*128..+128)`!
//   Because every (r, k) pair is independent, `R=1` == every row of `R=2..16` (0-bit-diff!).

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_a8_simt(const int8_t* __restrict__ a_i8,
                            const float* __restrict__ amax_f32,
                            const int32_t* __restrict__ sum_a_i32,
                            const int32_t* __restrict__ expert_ids,
                            const float* __restrict__ expert_wts,
                            const void* __restrict__ w13_payload,
                            const uint16_t* __restrict__ w13_srow_f16,
                            const uint32_t* __restrict__ w13_osigns_u32,
                            uint16_t* __restrict__ mid_bf16_out,
                            uint32_t R,
                            uint32_t topk,
                            uint32_t H,
                            uint32_t I,
                            uint32_t rot_out,
                            float unit,
                            float gate_cap,
                            float up_cap,
                            uint32_t act) {
    const uint32_t nb   = blockIdx.x;
    const uint32_t pair = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (pair >= R * topk || row0 >= I) return;

    const uint32_t r  = pair / topk;
    const uint32_t e  = static_cast<uint32_t>(expert_ids[pair]);
    const float    wt = expert_wts[pair];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    const bool     valid_w = (row_w < I);

    const uint32_t nt_k = H >> 4;
    const uint32_t N2   = I * 2u;
    constexpr int32_t kC256 = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;
    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;

    const int8_t* ar = a_i8 + static_cast<uint64_t>(r) * H;
    int32_t acc_g = 0;
    int32_t acc_u = 0;

    if (valid_w && nt_k > 0u) {
        const uint32_t ti_g = row_w >> 4;
        const uint32_t ti_u = (I + row_w) >> 4;
        const auto lmap = make_fitq_tile_lane_map<CT>(lane);
        if constexpr (IS_PLAIN8) {
            const uint8_t* exp_base = static_cast<const uint8_t*>(w13_payload) +
                                      static_cast<uint64_t>(e) * N2 * H;
            for (uint32_t tj = 0u; tj < nt_k; ++tj) {
                const uint2 a8 = *reinterpret_cast<const uint2*>(ar + (tj << 4) + (k_half << 3));
                const uint2 qg = load_plain8_tile_16x16_wave32(exp_base, N2, H, row_w, tj << 4, lane);
                const uint2 qu = load_plain8_tile_16x16_wave32(exp_base, N2, H, I + row_w, tj << 4, lane);
                acc_g = fitq_sudot4(a8.x, qg.x, acc_g);
                acc_g = fitq_sudot4(a8.y, qg.y, acc_g);
                acc_u = fitq_sudot4(a8.x, qu.x, acc_u);
                acc_u = fitq_sudot4(a8.y, qu.y, acc_u);
            }
        } else {
            const uint64_t exp_words = static_cast<uint64_t>(N2 >> 4) * nt_k * FitqTraits<CT>::kW;
            const uint32_t* exp_base = static_cast<const uint32_t*>(w13_payload) + e * exp_words;
            const uint32_t* g_row = exp_base + static_cast<uint64_t>(ti_g) * nt_k * FitqTraits<CT>::kW;
            const uint32_t* u_row = exp_base + static_cast<uint64_t>(ti_u) * nt_k * FitqTraits<CT>::kW;
            uint2 rg_cur = fetch_tile_16x16_regs<CT>(g_row, lane);
            uint2 ru_cur = fetch_tile_16x16_regs<CT>(u_row, lane);
            for (uint32_t tj = 0u; tj < nt_k; ++tj) {
                uint2 rg_nxt = make_uint2(0u, 0u), ru_nxt = make_uint2(0u, 0u);
                if (tj + 1u < nt_k) {
                    const uint64_t noff = static_cast<uint64_t>(tj + 1u) * FitqTraits<CT>::kW;
                    rg_nxt = fetch_tile_16x16_regs<CT>(g_row + noff, lane);
                    ru_nxt = fetch_tile_16x16_regs<CT>(u_row + noff, lane);
                }
                const uint2 a8 = *reinterpret_cast<const uint2*>(ar + (tj << 4) + (k_half << 3));
                const uint2 qg = unpack_tile_16x16_regs<CT>(rg_cur, lmap);
                const uint2 qu = unpack_tile_16x16_regs<CT>(ru_cur, lmap);
                rg_cur = rg_nxt;
                ru_cur = ru_nxt;
                acc_g = fitq_sudot4(a8.x, qg.x, acc_g);
                acc_g = fitq_sudot4(a8.y, qg.y, acc_g);
                acc_u = fitq_sudot4(a8.x, qu.x, acc_u);
                acc_u = fitq_sudot4(a8.y, qu.y, acc_u);
            }
        }
    }

    __shared__ float s_g[128];
    __shared__ float s_u[128];

    const int32_t tot_g = acc_g + __shfl_xor(acc_g, 16);
    const int32_t tot_u = acc_u + __shfl_xor(acc_u, 16);
    if (k_half == 0u) {
        const float tok_s = (amax_f32[r] / 127.0f) * eff_unit * (1.0f / 256.0f);
        const float bias  = static_cast<float>(kC256) * static_cast<float>(sum_a_i32[r]);
        const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
        const float sg = (row_g < I) ? __half2float(__ushort_as_half(sr_e[row_g])) : 0.0f;
        const float su = (row_g < I) ? __half2float(__ushort_as_half(sr_e[I + row_g])) : 0.0f;
        s_g[wave * 16u + n_sub] = valid_w ? ((256.0f * static_cast<float>(tot_g) - bias) * tok_s * sg) : 0.0f;
        s_u[wave * 16u + n_sub] = valid_w ? ((256.0f * static_cast<float>(tot_u) - bias) * tok_s * su) : 0.0f;
    }
    lds_barrier();

    if (wave == 0u) wave32_hadamard_lds_128_strict(s_g, lane, rot_out);
    if (wave == 1u) wave32_hadamard_lds_128_strict(s_u, lane, rot_out);
    lds_barrier();

    if (wave == 0u) {
        const uint32_t os_stride = (N2 + 31u) >> 5;
        const uint32_t* os_e = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;
        const uint32_t col4 = lane * 4u;
        uint16_t* dst = mid_bf16_out + static_cast<uint64_t>(pair) * I + row0 + col4;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t g_col = row0 + col4 + i;
            if (g_col < I) {
                float vg = s_g[col4 + i];
                float vu = s_u[col4 + i];
                if (rot_out > 1u) {
                    vg *= fitq_sign_at(os_e, g_col);
                    vu *= fitq_sign_at(os_e, I + g_col);
                }
                dst[i] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
            }
        }
    }
}

template <int CT, bool IS_PLAIN8>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_a8_simt(const int8_t* __restrict__ mid_a8,
                           const float* __restrict__ mid_amax,
                           const int32_t* __restrict__ mid_suma,
                           const int32_t* __restrict__ expert_ids,
                           const void* __restrict__ w2_payload,
                           const uint16_t* __restrict__ w2_srow_f16,
                           const uint32_t* __restrict__ w2_osigns_u32,
                           uint16_t* __restrict__ y_pair_bf16_out,
                           uint32_t R,
                           uint32_t topk,
                           uint32_t H,
                           uint32_t I,
                           uint32_t rot_out,
                           float unit) {
    const uint32_t nb   = blockIdx.x;
    const uint32_t pair = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (pair >= R * topk || row0 >= H) return;

    const uint32_t e = static_cast<uint32_t>(expert_ids[pair]);

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    const bool     valid_w = (row_w < H);

    const uint32_t nt_k = I >> 4;
    constexpr int32_t kC256 = IS_PLAIN8 ? (128 * 256) : FitqTraits<CT>::kC256;
    const float eff_unit = IS_PLAIN8 ? 1.0f : unit;

    const int8_t* ar = mid_a8 + static_cast<uint64_t>(pair) * I;
    int32_t acc = 0;

    if (valid_w && nt_k > 0u) {
        const uint32_t ti = row_w >> 4;
        const auto lmap = make_fitq_tile_lane_map<CT>(lane);
        if constexpr (IS_PLAIN8) {
            const uint8_t* exp_base = static_cast<const uint8_t*>(w2_payload) +
                                      static_cast<uint64_t>(e) * H * I;
            for (uint32_t tj = 0u; tj < nt_k; ++tj) {
                const uint2 a8 = *reinterpret_cast<const uint2*>(ar + (tj << 4) + (k_half << 3));
                const uint2 q8 = load_plain8_tile_16x16_wave32(exp_base, H, I, row_w, tj << 4, lane);
                acc = fitq_sudot4(a8.x, q8.x, acc);
                acc = fitq_sudot4(a8.y, q8.y, acc);
            }
        } else {
            const uint64_t exp_words = static_cast<uint64_t>(H >> 4) * nt_k * FitqTraits<CT>::kW;
            const uint32_t* exp_base = static_cast<const uint32_t*>(w2_payload) + e * exp_words;
            const uint32_t* w_row = exp_base + static_cast<uint64_t>(ti) * nt_k * FitqTraits<CT>::kW;
            uint2 r_cur = fetch_tile_16x16_regs<CT>(w_row, lane);
            for (uint32_t tj = 0u; tj < nt_k; ++tj) {
                uint2 r_nxt = make_uint2(0u, 0u);
                if (tj + 1u < nt_k) {
                    r_nxt = fetch_tile_16x16_regs<CT>(w_row + static_cast<uint64_t>(tj + 1u) * FitqTraits<CT>::kW, lane);
                }
                const uint2 a8 = *reinterpret_cast<const uint2*>(ar + (tj << 4) + (k_half << 3));
                const uint2 q8 = unpack_tile_16x16_regs<CT>(r_cur, lmap);
                r_cur = r_nxt;
                acc = fitq_sudot4(a8.x, q8.x, acc);
                acc = fitq_sudot4(a8.y, q8.y, acc);
            }
        }
    }

    __shared__ float s_y[128];
    const int32_t tot = acc + __shfl_xor(acc, 16);
    if (k_half == 0u) {
        const float tok_s = (mid_amax[pair] / 127.0f) * eff_unit * (1.0f / 256.0f);
        const float bias  = static_cast<float>(kC256) * static_cast<float>(mid_suma[pair]);
        const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
        const float sr = (row_g < H) ? __half2float(__ushort_as_half(sr_e[row_g])) : 0.0f;
        s_y[wave * 16u + n_sub] = valid_w ? ((256.0f * static_cast<float>(tot) - bias) * tok_s * sr) : 0.0f;
    }
    lds_barrier();

    if (wave == 0u) {
        wave32_hadamard_lds_128_strict(s_y, lane, rot_out);
        const uint32_t os_stride = (H + 31u) >> 5;
        const uint32_t* os_e = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;
        const uint32_t col4 = lane * 4u;
        uint16_t* dst = y_pair_bf16_out + static_cast<uint64_t>(pair) * H + row0 + col4;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t g_col = row0 + col4 + i;
            if (g_col < H) {
                float v = s_y[col4 + i];
                if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                dst[i] = f2bf_rne(v);
            }
        }
    }
}

// ============================================================================
// 6. GPU Embedding / Table Lookup (`int8row` & `packedrow`, All 7 Codes)
// ============================================================================

__global__ void k_fitq_embed_int8row(const int32_t* __restrict__ token_ids,
                                     const uint8_t* __restrict__ u8_tbl,
                                     const uint16_t* __restrict__ scale_f16,
                                     void* __restrict__ out_ptr,
                                     uint32_t num_tokens,
                                     uint32_t vocab_rows,
                                     uint32_t d,
                                     bool out_is_f32) {
    const uint32_t tok = blockIdx.x;
    if (tok >= num_tokens) return;
    int32_t id = token_ids[tok];
    if (id < 0 || static_cast<uint32_t>(id) >= vocab_rows) id = 0;
    const float sc = __half2float(__ushort_as_half(scale_f16[id]));
    const uint8_t* src = u8_tbl + static_cast<uint64_t>(id) * d;
    if (out_is_f32) {
        float* dst = static_cast<float*>(out_ptr) + static_cast<uint64_t>(tok) * d;
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            dst[i] = sc * static_cast<float>(static_cast<int32_t>(src[i]) - 128);
        }
    } else {
        uint16_t* dst = static_cast<uint16_t*>(out_ptr) + static_cast<uint64_t>(tok) * d;
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            dst[i] = f2bf_rne(sc * static_cast<float>(static_cast<int32_t>(src[i]) - 128));
        }
    }
}

template <int CT>
__global__ void k_fitq_embed_packedrow(const int32_t* __restrict__ token_ids,
                                       const uint32_t* __restrict__ streams_tbl,
                                       const uint16_t* __restrict__ scale_f16,
                                       void* __restrict__ out_ptr,
                                       uint32_t num_tokens,
                                       uint32_t vocab_rows,
                                       uint32_t d,
                                       uint32_t stride_words,
                                       float unit,
                                       bool out_is_f32) {
    using Tr = FitqTraits<CT>;
    const uint32_t tok = blockIdx.x;
    if (tok >= num_tokens) return;
    int32_t id = token_ids[tok];
    if (id < 0 || static_cast<uint32_t>(id) >= vocab_rows) id = 0;

    const float sc = __half2float(__ushort_as_half(scale_f16[id]));
    constexpr float kCentre = static_cast<float>(Tr::kC256) / 256.0f;
    const uint32_t* rw = streams_tbl + static_cast<uint64_t>(id) * stride_words;
    const uint32_t full = d >> 8;
    const uint32_t tail = d & 255u;

    const uint32_t total_steps = d >> 2;
    for (uint32_t s = threadIdx.x; s < total_steps; s += blockDim.x) {
        const uint32_t piece = s >> 6; // s / 64 (each full piece has 64 steps = 256 values)
        uint32_t r = 0u;
        if (piece < full) {
            r = decode_ring_step_dev<CT>(rw + piece * Tr::kW, 64u, s & 63u);
        } else {
            r = decode_ring_step_dev<CT>(rw + full * Tr::kW, tail >> 2, s - (full << 6));
        }
        const uint32_t c0 = s << 2;
        if (out_is_f32) {
            float* dst = static_cast<float*>(out_ptr) + static_cast<uint64_t>(tok) * d + c0;
            #pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) {
                const uint8_t q = static_cast<uint8_t>((r >> (8u * v)) & 0xFFu);
                dst[v] = ((static_cast<float>(q) - kCentre) * unit) * sc;
            }
        } else {
            uint16_t* dst = static_cast<uint16_t*>(out_ptr) + static_cast<uint64_t>(tok) * d + c0;
            #pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) {
                const uint8_t q = static_cast<uint8_t>((r >> (8u * v)) & 0xFFu);
                dst[v] = f2bf_rne(((static_cast<float>(q) - kCentre) * unit) * sc);
            }
        }
    }
}

// ============================================================================
// 7. Single-Launch Concurrent Heterogeneous-Expert MoE SIMT (`R = 1..16`, `rows_exact`)
// ============================================================================
// All 256 threads in a block share the exact same expert `e` (`desc.code_type`), so the
// `switch (desc.code_type)` dispatch is 100% wave-uniform with ZERO divergence, executing
// ALL 8 active experts across all 64 CUs concurrently in ONE launch (instead of up to 7)!

inline constexpr int32_t kFitqC256Table[7] = {
    FitqTraits<0>::kC256, FitqTraits<1>::kC256, FitqTraits<2>::kC256,
    FitqTraits<3>::kC256, FitqTraits<4>::kC256, FitqTraits<5>::kC256,
    FitqTraits<6>::kC256
};

// P17 `MAGNETO_FITQ_DEC_NT_P17`: decode (`M <= 16`) FITQ weight tile fetch. `NT == true` issues the same per-lane
// `uint32` loads as `fetch_tile_16x16_regs<CT>` but with the gfx12 non-temporal hint (`th:TH_LOAD_NT`): each expert
// weight tile is read exactly once per token step, so it must not evict the activation / partial rows from L2.
// Pure load-hint change => bit-identical registers. Prefill (`fitq_wmma.hip`) keeps temporal loads.
template <int CT, bool NT>
__device__ __forceinline__ uint2 fitq_fetch_w_tile(const uint32_t* __restrict__ tile_ptr, uint32_t lane) {
    if constexpr (!NT) {
        return fetch_tile_16x16_regs<CT>(tile_ptr, lane);
    } else {
        using Tr = FitqTraits<CT>;
        const uint32_t wc = (lane < Tr::kWc) ? __builtin_nontemporal_load(tile_ptr + lane) : 0u;
        uint32_t wf = 0u;
        if constexpr (Tr::kSplit) {
            wf = (lane < Tr::kWf) ? __builtin_nontemporal_load(tile_ptr + Tr::kWc + lane) : 0u;
        }
        return make_uint2(wc, wf);
    }
}

template <int CT>
__device__ __forceinline__ void fitq_moe_w13_dot_ct(const int8_t* __restrict__ ar,
                                                    const uint32_t* __restrict__ exp_base,
                                                    uint32_t ti_g,
                                                    uint32_t ti_u,
                                                    uint32_t nt_k,
                                                    uint32_t lane,
                                                    uint32_t k_half,
                                                    int32_t& acc_g,
                                                    int32_t& acc_u) {
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* g_row = exp_base + static_cast<uint64_t>(ti_g) * nt_k * FitqTraits<CT>::kW;
    const uint32_t* u_row = exp_base + static_cast<uint64_t>(ti_u) * nt_k * FitqTraits<CT>::kW;
    uint2 rg_cur = fetch_tile_16x16_regs<CT>(g_row, lane);
    uint2 ru_cur = fetch_tile_16x16_regs<CT>(u_row, lane);
    for (uint32_t tj = 0u; tj < nt_k; ++tj) {
        uint2 rg_nxt = make_uint2(0u, 0u), ru_nxt = make_uint2(0u, 0u);
        if (tj + 1u < nt_k) {
            const uint64_t noff = static_cast<uint64_t>(tj + 1u) * FitqTraits<CT>::kW;
            rg_nxt = fetch_tile_16x16_regs<CT>(g_row + noff, lane);
            ru_nxt = fetch_tile_16x16_regs<CT>(u_row + noff, lane);
        }
        const uint2 a8 = *reinterpret_cast<const uint2*>(ar + (tj << 4) + (k_half << 3));
        const uint2 qg = unpack_tile_16x16_regs<CT>(rg_cur, lmap);
        const uint2 qu = unpack_tile_16x16_regs<CT>(ru_cur, lmap);
        rg_cur = rg_nxt;
        ru_cur = ru_nxt;
        acc_g = fitq_sudot4(a8.x, qg.x, acc_g);
        acc_g = fitq_sudot4(a8.y, qg.y, acc_g);
        acc_u = fitq_sudot4(a8.x, qu.x, acc_u);
        acc_u = fitq_sudot4(a8.y, qu.y, acc_u);
    }
}

template <int CT>
__device__ __forceinline__ void fitq_moe_w2_dot_ct(const int8_t* __restrict__ ar,
                                                   const uint32_t* __restrict__ exp_base,
                                                   uint32_t ti,
                                                   uint32_t nt_k,
                                                   uint32_t lane,
                                                   uint32_t k_half,
                                                   int32_t& acc) {
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* w_row = exp_base + static_cast<uint64_t>(ti) * nt_k * FitqTraits<CT>::kW;
    uint2 r_cur = fetch_tile_16x16_regs<CT>(w_row, lane);
    for (uint32_t tj = 0u; tj < nt_k; ++tj) {
        uint2 r_nxt = make_uint2(0u, 0u);
        if (tj + 1u < nt_k) {
            r_nxt = fetch_tile_16x16_regs<CT>(w_row + static_cast<uint64_t>(tj + 1u) * FitqTraits<CT>::kW, lane);
        }
        const uint2 a8 = *reinterpret_cast<const uint2*>(ar + (tj << 4) + (k_half << 3));
        const uint2 q8 = unpack_tile_16x16_regs<CT>(r_cur, lmap);
        r_cur = r_nxt;
        acc = fitq_sudot4(a8.x, q8.x, acc);
        acc = fitq_sudot4(a8.y, q8.y, acc);
    }
}

template <int CT, bool NT = false>
__device__ __forceinline__ void fitq_moe_w13_dot_ct_range(const int8_t* __restrict__ ar,
                                                          const uint32_t* __restrict__ exp_base,
                                                          uint32_t ti_g,
                                                          uint32_t ti_u,
                                                          uint32_t nt_k,
                                                          uint32_t tj_beg,
                                                          uint32_t tj_end,
                                                          uint32_t lane,
                                                          uint32_t k_half,
                                                          int32_t& acc_g,
                                                          int32_t& acc_u,
                                                          uint32_t a_base_tile = 0u) {
    if (tj_beg >= tj_end) return;
    // `ar` addresses K-tile `tj` at `ar + ((tj - a_base_tile) << 4)`: 0 for the full global row, `tj_beg` when `ar`
    // is an LDS copy of just this block's K-slice.
    // 2-tile groups, register double-buffered (mirrors `k_fitq_dense_packed_splitk_p1`): the next group's 2 gate +
    // 2 up tile fetches (and this group's 2 activation loads) are all in flight before the first unpack/dot.
    // Pure wrapping int32 sums (associative) => bit-identical to the 1-tile-ahead walk.
    constexpr uint32_t kU = 2u;
    constexpr uint64_t kWd = FitqTraits<CT>::kW;
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* g_row = exp_base + static_cast<uint64_t>(ti_g) * nt_k * kWd;
    const uint32_t* u_row = exp_base + static_cast<uint64_t>(ti_u) * nt_k * kWd;
    uint2 rg_cur[kU], ru_cur[kU];
    #pragma unroll
    for (uint32_t u = 0u; u < kU; ++u) {
        const bool ok = (tj_beg + u) < tj_end;
        const uint64_t off = static_cast<uint64_t>(tj_beg + u) * kWd;
        rg_cur[u] = ok ? fitq_fetch_w_tile<CT, NT>(g_row + off, lane) : make_uint2(0u, 0u);
        ru_cur[u] = ok ? fitq_fetch_w_tile<CT, NT>(u_row + off, lane) : make_uint2(0u, 0u);
    }
    for (uint32_t tj = tj_beg; tj < tj_end; tj += kU) {
        uint2 rg_nxt[kU], ru_nxt[kU];
        #pragma unroll
        for (uint32_t u = 0u; u < kU; ++u) {
            const bool ok = (tj + kU + u) < tj_end;
            const uint64_t noff = static_cast<uint64_t>(tj + kU + u) * kWd;
            rg_nxt[u] = ok ? fitq_fetch_w_tile<CT, NT>(g_row + noff, lane) : make_uint2(0u, 0u);
            ru_nxt[u] = ok ? fitq_fetch_w_tile<CT, NT>(u_row + noff, lane) : make_uint2(0u, 0u);
        }
        uint2 a8[kU];
        #pragma unroll
        for (uint32_t u = 0u; u < kU; ++u) {
            a8[u] = ((tj + u) < tj_end)
                ? *reinterpret_cast<const uint2*>(ar + ((tj + u - a_base_tile) << 4) + (k_half << 3))
                : make_uint2(0u, 0u);
        }
        #pragma unroll
        for (uint32_t u = 0u; u < kU; ++u) {
            if ((tj + u) < tj_end) {
                const uint2 qg = unpack_tile_16x16_regs<CT>(rg_cur[u], lmap);
                const uint2 qu = unpack_tile_16x16_regs<CT>(ru_cur[u], lmap);
                acc_g = fitq_sudot4(a8[u].x, qg.x, acc_g);
                acc_g = fitq_sudot4(a8[u].y, qg.y, acc_g);
                acc_u = fitq_sudot4(a8[u].x, qu.x, acc_u);
                acc_u = fitq_sudot4(a8[u].y, qu.y, acc_u);
            }
        }
        #pragma unroll
        for (uint32_t u = 0u; u < kU; ++u) {
            rg_cur[u] = rg_nxt[u];
            ru_cur[u] = ru_nxt[u];
        }
    }
}

template <int CT, bool NT = false>
__device__ __forceinline__ void fitq_moe_w2_dot_ct_range(const int8_t* __restrict__ ar,
                                                         const uint32_t* __restrict__ exp_base,
                                                         uint32_t ti,
                                                         uint32_t nt_k,
                                                         uint32_t tj_beg,
                                                         uint32_t tj_end,
                                                         uint32_t lane,
                                                         uint32_t k_half,
                                                         int32_t& acc) {
    if (tj_beg >= tj_end) return;
    // 4-tile groups, register double-buffered (identical structure to `k_fitq_dense_packed_splitk_p1`, `M == 1`):
    // the next group's 4 independent tile fetches (and this group's 4 activation loads) are in flight before the
    // first unpack/dot. Pure wrapping int32 sums (associative) => bit-identical to the 1-tile-ahead walk.
    constexpr uint32_t kU = 4u;
    constexpr uint64_t kWd = FitqTraits<CT>::kW;
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* w_row = exp_base + static_cast<uint64_t>(ti) * nt_k * kWd;
    uint2 cur_regs[kU];
    #pragma unroll
    for (uint32_t u = 0u; u < kU; ++u) {
        cur_regs[u] = ((tj_beg + u) < tj_end)
            ? fitq_fetch_w_tile<CT, NT>(w_row + static_cast<uint64_t>(tj_beg + u) * kWd, lane)
            : make_uint2(0u, 0u);
    }
    for (uint32_t tj = tj_beg; tj < tj_end; tj += kU) {
        uint2 next_regs[kU];
        #pragma unroll
        for (uint32_t u = 0u; u < kU; ++u) {
            next_regs[u] = ((tj + kU + u) < tj_end)
                ? fitq_fetch_w_tile<CT, NT>(w_row + static_cast<uint64_t>(tj + kU + u) * kWd, lane)
                : make_uint2(0u, 0u);
        }
        uint2 a8[kU];
        #pragma unroll
        for (uint32_t u = 0u; u < kU; ++u) {
            a8[u] = ((tj + u) < tj_end)
                ? *reinterpret_cast<const uint2*>(ar + ((tj + u) << 4) + (k_half << 3))
                : make_uint2(0u, 0u);
        }
        #pragma unroll
        for (uint32_t u = 0u; u < kU; ++u) {
            if ((tj + u) < tj_end) {
                const uint2 q8 = unpack_tile_16x16_regs<CT>(cur_regs[u], lmap);
                acc = fitq_sudot4(a8[u].x, q8.x, acc);
                acc = fitq_sudot4(a8[u].y, q8.y, acc);
            }
        }
        #pragma unroll
        for (uint32_t u = 0u; u < kU; ++u) cur_regs[u] = next_regs[u];
    }
}

// Code-type dispatch of the `w13` K-range dot (`ar` = global activation row with `a_base_tile == 0`, or an LDS copy
// of the block's K-slice with `a_base_tile == tj_beg`).
// P17 W3 `kMode` (`MAGNETO_FITQ_MOE_T46_SIMT_P17`; host picks it from the exact tensor `code_mask`):
//   0 = generic 7-way switch (reference); 1 = every expert is t4 or t6 (2-way, no t0/t1/t2/t3/t5 bodies);
//   2 = every expert is t4; 3 = every expert is t6 (no runtime code-type branch at all).
// Same per-code dot bodies => bit-identical to mode 0 whenever the mask contract holds (mask is a superset of the codes).
template <bool NT = false, uint32_t kMode = 0u>
__device__ __forceinline__ void fitq_moe_w13_dispatch_range(uint32_t ct,
                                                            const int8_t* __restrict__ ar,
                                                            const uint32_t* __restrict__ exp_base,
                                                            uint32_t ti_g,
                                                            uint32_t ti_u,
                                                            uint32_t nt_k,
                                                            uint32_t tj_beg,
                                                            uint32_t tj_end,
                                                            uint32_t lane,
                                                            uint32_t k_half,
                                                            int32_t& acc_g,
                                                            int32_t& acc_u,
                                                            uint32_t a_base_tile) {
    if constexpr (kMode == 2u) {
        (void)ct;
        fitq_moe_w13_dot_ct_range<4, NT>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile);
        return;
    } else if constexpr (kMode == 3u) {
        (void)ct;
        fitq_moe_w13_dot_ct_range<6, NT>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile);
        return;
    } else if constexpr (kMode == 1u) {
        if (ct == 4u) {
            fitq_moe_w13_dot_ct_range<4, NT>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile);
        } else {
            fitq_moe_w13_dot_ct_range<6, NT>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile);
        }
        return;
    }
    switch (ct) {
        case 0u: fitq_moe_w13_dot_ct_range<0, NT>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile); break;
        case 1u: fitq_moe_w13_dot_ct_range<1, NT>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile); break;
        case 2u: fitq_moe_w13_dot_ct_range<2, NT>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile); break;
        case 3u: fitq_moe_w13_dot_ct_range<3, NT>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile); break;
        case 4u: fitq_moe_w13_dot_ct_range<4, NT>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile); break;
        case 5u: fitq_moe_w13_dot_ct_range<5, NT>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile); break;
        case 6u: fitq_moe_w13_dot_ct_range<6, NT>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile); break;
        default: break;
    }
}

// Max K-slice (bytes) of an activation row staged into LDS by `k_fitq_moe_w13_het_simt_splitk_p1<true>`.
inline constexpr uint32_t kFitqW13ALdsBytes = 2048u;

// Host: cached `MAGNETO_FITQ_W13_LDS_A` (default 1 = on; `0` selects the zero-LDS baseline instantiation) and
// `MAGNETO_FITQ_DENSE_LDS_A` (same semantics for the dense packed Split-K p1).
inline bool fitq_env_flag_default_on(const char* name) {
    const char* v = std::getenv(name);
    return !(v != nullptr && v[0] == '0');
}
inline bool fitq_w13_lds_a_enabled() {
    static const bool v = fitq_env_flag_default_on("MAGNETO_FITQ_W13_LDS_A");
    return v;
}
inline bool fitq_dense_lds_a_enabled() {
    static const bool v = fitq_env_flag_default_on("MAGNETO_FITQ_DENSE_LDS_A");
    return v;
}
// Host: largest per-block `w13` activation slice (bytes) for `H` / `splits` fits the LDS staging buffer.
inline bool fitq_w13_lds_a_fits(uint32_t H, uint32_t splits) {
    const uint32_t nt_k  = H >> 4;
    const uint32_t chunk = (nt_k + splits - 1u) / splits;
    return fitq_w13_lds_a_enabled() && chunk != 0u && (chunk << 4) <= kFitqW13ALdsBytes;
}

// P17 `MAGNETO_FITQ_DEC_NT_P17` ([P17-W1 pruned] opt-in "1"; default 0 keeps temporal decode weight loads).
static std::atomic<int> g_dec_nt_p17_override{-1};
inline bool fitq_dec_nt_p17_enabled() {
    const int ov = g_dec_nt_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = []() {
        const char* s = std::getenv("MAGNETO_FITQ_DEC_NT_P17");
        return s != nullptr && s[0] == '1';
    }();
    return v;
}

// P17 `MAGNETO_FITQ_P8_R128_P17` (default ON): dense `rot_in == 128` wave-register `k_fitq_rotate_quant_a8_fast128_anyk`
// for `K % 128 == 0 && K <= 4096` (`0` => generic LDS `k_fitq_rotate_quant_a8`). Same -1 / 0 / 1 test override.
static std::atomic<int> g_p8_r128_p17_override{-1};
inline bool fitq_p8_r128_p17_enabled() {
    const int ov = g_p8_r128_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = fitq_env_flag_default_on("MAGNETO_FITQ_P8_R128_P17");
    return v;
}

// P17 W3 `MAGNETO_FITQ_MOE_T46_SIMT_P17` (default ON, `0` disables): decode Split-K het MoE `w13` / `w2` p1 kernels
// specialized at compile time when the tensor `code_mask` holds only t4 (0x10) and/or t6 (0x40).
static std::atomic<int> g_t46_simt_p17_override{-1};
inline bool fitq_t46_simt_p17_enabled() {
    const int ov = g_t46_simt_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = fitq_env_flag_default_on("MAGNETO_FITQ_MOE_T46_SIMT_P17");
    return v;
}
// 0 = generic, 1 = t4 and t6, 2 = t4 only, 3 = t6 only. `code_mask == 0` (unknown) and any other bit => generic.
inline uint32_t fitq_t46_simt_mode(uint32_t code_mask) {
    if (!fitq_t46_simt_p17_enabled()) return 0u;
    if ((code_mask & 0x2Fu) != 0u || (code_mask & 0x50u) == 0u) return 0u;
    if (code_mask == 0x10u) return 2u;
    if (code_mask == 0x40u) return 3u;
    return 1u;
}

// P17 W3 `MAGNETO_FITQ_P8_FUSED_SK_P17` (default ON, `0` disables): single-launch Plain8 Split-K + epilogue with
// self-resetting arrival counters (needs `FitqDenseParams::splitk_has_counters`).
static std::atomic<int> g_p8_fused_sk_p17_override{-1};
inline bool fitq_p8_fused_sk_p17_enabled() {
    const int ov = g_p8_fused_sk_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = fitq_env_flag_default_on("MAGNETO_FITQ_P8_FUSED_SK_P17");
    return v;
}

// P17 W4 `MAGNETO_FITQ_MOE_PREP_E256_P17` (default ON, `0` disables): single-block deterministic LDS group-prep (+ optional
// tile build) for `E == 256 && total_pairs <= 512`.
static std::atomic<int> g_moe_prep_e256_p17_override{-1};
inline bool fitq_moe_prep_e256_p17_enabled() {
    const int ov = g_moe_prep_e256_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = fitq_env_flag_default_on("MAGNETO_FITQ_MOE_PREP_E256_P17");
    return v;
}

// P17 W4 `MAGNETO_FITQ_ROT256_EXPERT_P17` (default ON, `0` disables): zero-LDS-Hadamard wave32 per-expert `rot_in == 256`
// quantizer for `K in {256, 512}`.
static std::atomic<int> g_rot256_expert_p17_override{-1};
inline bool fitq_rot256_expert_p17_enabled() {
    const int ov = g_rot256_expert_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = fitq_env_flag_default_on("MAGNETO_FITQ_ROT256_EXPERT_P17");
    return v;
}

// P17 W4 `MAGNETO_FITQ_PACKED_FUSED_SK_P17` (default ON, `0` disables): single-launch Packed Split-K + epilogue with
// self-resetting arrival counters (needs `FitqDenseParams::splitk_has_counters`).
static std::atomic<int> g_packed_fused_sk_p17_override{-1};
inline bool fitq_packed_fused_sk_p17_enabled() {
    const int ov = g_packed_fused_sk_p17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = fitq_env_flag_default_on("MAGNETO_FITQ_PACKED_FUSED_SK_P17");
    return v;
}

// ============================================================================
// P24 Lever 4A (`MAGNETO_FITQ_SHARED_FUSE_P24`): BF16 Shared-Expert Helpers
// ============================================================================
// Exact 0-bit-diff mirrors of `k_shared_gate_up_x` / `_t1` and `k_shared_down_combine_x` / `_t1`:
//   - `shared_gate_up`: 256T, `c = tid * 8`, `bf_dot8` + `wave32_sum` + ascending wave sum w = 0..7 + IEEE-strict
//     `sigmoid` / `silu` / `f2bf_rne`.
//   - `shared_down_combine`: `ci = j*32 + lane`, `bf_dot8` + `wave32_sum`, `v = rt + sgt * a`, `f2bf_rne` / `float`.
//   - Identical arithmetic across `T = 1` (SIMT) and `T = 2..16` (SIMT / WMMA).

static std::atomic<int>      g_shared_fuse_p24_override{-1};
static std::atomic<uint64_t> g_shared_fuse_p24_w13_launches{0u};
static std::atomic<uint64_t> g_shared_fuse_p24_down_launches{0u};
static std::atomic<uint64_t> g_dense_bm16_p25_down_launches{0u};

inline uint32_t fitq_avoid_2048_stall_gy(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t waves_per_blk) noexcept {
    const uint64_t per_y = static_cast<uint64_t>(gx) * static_cast<uint64_t>(gz) * static_cast<uint64_t>(waves_per_blk);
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

struct FitqSimtSharedGateUpArgs {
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

struct FitqSimtSharedDownArgs {
    const uint16_t* mid;
    const float*    sg;
    const uint16_t* down_w;
    void*           sh_out;
    uint32_t        Is;
    uint32_t        sh_out_is_f32;
};

__device__ __forceinline__ float fitq_simt_sh_sigmoid_f32(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float fitq_simt_sh_silu_f32(float v) { return v / (1.0f + expf(-v)); }

// Exact 0-bit-diff mirror of `k_shared_gate_up_x_t1` (4 output rows/block, T == 1, H <= 2048, H % 8 == 0, 256 B LDS).
__device__ __forceinline__ void fitq_simt_bf16_shared_gate_up_4row(const uint16_t* __restrict__ x,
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
    if (r0 >= rows) return; // block-uniform, before any barrier
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wave   = tid >> 5;
    const uint32_t c      = tid * 8u;
    const bool     active = (c < hidden);
    const uint32_t r1     = r0 + 1u;
    const uint32_t r2     = r0 + 2u;
    const uint32_t r3     = r0 + 3u;
    const bool     has_r1 = r1 < rows;
    const bool     has_r2 = r2 < rows;
    const bool     has_r3 = r3 < rows;

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wg0 = z4, wu0 = z4, wg1 = z4, wu1 = z4, wg2 = z4, wu2 = z4, wg3 = z4, wu3 = z4;
    uint4 xv  = z4;
    if (active) {
        xv  = *reinterpret_cast<const uint4*>(x + c);
        wg0 = *reinterpret_cast<const uint4*>((r0 < inter ? gw + static_cast<uint64_t>(r0) * hidden : ginp) + c);
        if (r0 < inter) wu0 = *reinterpret_cast<const uint4*>(uw + static_cast<uint64_t>(r0) * hidden + c);
        if (has_r1) {
            wg1 = *reinterpret_cast<const uint4*>((r1 < inter ? gw + static_cast<uint64_t>(r1) * hidden : ginp) + c);
            if (r1 < inter) wu1 = *reinterpret_cast<const uint4*>(uw + static_cast<uint64_t>(r1) * hidden + c);
        }
        if (has_r2) {
            wg2 = *reinterpret_cast<const uint4*>((r2 < inter ? gw + static_cast<uint64_t>(r2) * hidden : ginp) + c);
            if (r2 < inter) wu2 = *reinterpret_cast<const uint4*>(uw + static_cast<uint64_t>(r2) * hidden + c);
        }
        if (has_r3) {
            wg3 = *reinterpret_cast<const uint4*>((r3 < inter ? gw + static_cast<uint64_t>(r3) * hidden : ginp) + c);
            if (r3 < inter) wu3 = *reinterpret_cast<const uint4*>(uw + static_cast<uint64_t>(r3) * hidden + c);
        }
    }

    const float g0 = wave32_sum(bf_dot8(wg0, xv));
    const float u0 = wave32_sum(bf_dot8(wu0, xv));
    const float g1 = wave32_sum(bf_dot8(wg1, xv));
    const float u1 = wave32_sum(bf_dot8(wu1, xv));
    const float g2 = wave32_sum(bf_dot8(wg2, xv));
    const float u2 = wave32_sum(bf_dot8(wu2, xv));
    const float g3 = wave32_sum(bf_dot8(wg3, xv));
    const float u3 = wave32_sum(bf_dot8(wu3, xv));
    if (lane == 0u) {
        s_part[(0u * 2u + 0u) * kWaves + wave] = g0;
        s_part[(0u * 2u + 1u) * kWaves + wave] = u0;
        s_part[(1u * 2u + 0u) * kWaves + wave] = g1;
        s_part[(1u * 2u + 1u) * kWaves + wave] = u1;
        s_part[(2u * 2u + 0u) * kWaves + wave] = g2;
        s_part[(2u * 2u + 1u) * kWaves + wave] = u2;
        s_part[(3u * 2u + 0u) * kWaves + wave] = g3;
        s_part[(3u * 2u + 1u) * kWaves + wave] = u3;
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
                sgate[0] = fitq_simt_sh_sigmoid_f32(g);
            } else {
                const float* spu = &s_part[(tid * 2u + 1u) * kWaves];
                float        u   = spu[0];
                #pragma unroll
                for (uint32_t w = 1u; w < kWaves; ++w) u += spu[w];
                mid[r] = f2bf_rne(fitq_simt_sh_silu_f32(g) * u);
            }
        }
    }
}

// Exact 0-bit-diff mirror of `k_shared_gate_up_x` (2 output rows/block, T in [1..16], H <= 2048, H % 8 == 0, 2 KiB LDS).
__device__ __forceinline__ void fitq_simt_bf16_shared_gate_up_2row(const uint16_t* __restrict__ x,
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
                sgate[tt] = fitq_simt_sh_sigmoid_f32(g);
            } else {
                const float* spu = &s_part[((tt * 2u + q) * 2u + 1u) * kWaves];
                float        u   = spu[0];
                #pragma unroll
                for (uint32_t w = 1u; w < kWaves; ++w) u += spu[w];
                mid[static_cast<uint64_t>(tt) * inter + r] = f2bf_rne(fitq_simt_sh_silu_f32(g) * u);
            }
        }
    }
}

// Split-K Pass 1 for Het MoE `w13` (`R <= 4`, `S = 4` -> 288 blocks at R=1, exact int32!).
// `UseLdsA == false`: ZERO LDS, ZERO barriers (the original kernel). `UseLdsA == true`: the block's
// `a_i8[r, k_slice]` is staged into LDS once (one block-uniform barrier, executed by ALL waves before the wave-level
// `row_w >= I` return) so the redundant per-tile activation loads become `ds_read_b64`; the host only selects this
// instantiation when the largest slice `((ceil(H/16 / splits)) * 16)` is <= `kFitqW13ALdsBytes`.
// The K-reduction order is identical in both instantiations.
template <bool UseLdsA, bool NT = false, uint32_t kMode = 0u>
__device__ __forceinline__ void fitq_moe_w13_het_simt_splitk_p1_body(const int8_t* __restrict__ a_i8,
                                                                     const int32_t* __restrict__ expert_ids,
                                                                     const uint32_t* __restrict__ w13_slab,
                                                                     const FitqExpertDesc* __restrict__ descs,
                                                                     int32_t* __restrict__ partial_i32,
                                                                     int8_t* __restrict__ s_a,
                                                                     uint32_t R,
                                                                     uint32_t topk,
                                                                     uint32_t H,
                                                                     uint32_t I,
                                                                     uint32_t num_splits) {
    const uint32_t nb    = blockIdx.x;
    const uint32_t pair  = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t total_pairs = R * topk;
    const uint32_t row0  = nb * 128u;
    if (pair >= total_pairs || row0 >= I || split >= num_splits) return;

    const uint32_t e = static_cast<uint32_t>(expert_ids[pair]);
    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;

    const uint32_t nt_k   = H >> 4;
    const uint32_t chunk  = (nt_k + num_splits - 1u) / num_splits;
    const uint32_t tj_beg = split * chunk;
    const uint32_t tj_end = min(nt_k, tj_beg + chunk);

    const uint32_t r  = pair / topk;
    const int8_t*  ar = a_i8 + static_cast<uint64_t>(r) * H;

    if constexpr (UseLdsA) {
        // Everything up to here is block-uniform (kernel args + block indices), so this barrier is never divergent.
        const uint32_t slice_bytes = (tj_end > tj_beg) ? ((tj_end - tj_beg) << 4) : 0u;
        const uint2* src = reinterpret_cast<const uint2*>(ar + (static_cast<uint64_t>(tj_beg) << 4));
        uint2* dst       = reinterpret_cast<uint2*>(s_a);
        for (uint32_t i = tid; i < (slice_bytes >> 3); i += 256u) dst[i] = src[i];
        lds_barrier();
        if (row_w >= I) return;

        int32_t acc_g = 0, acc_u = 0;
        const uint32_t ti_g = row_w >> 4;
        const uint32_t ti_u = (I + row_w) >> 4;
        const uint32_t* exp_base = w13_slab + desc.payload_offset_u32;
        fitq_moe_w13_dispatch_range<NT, kMode>(ct, s_a, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half,
                                    acc_g, acc_u, tj_beg);
        const int32_t tot_g = acc_g + __shfl_xor(acc_g, 16);
        const int32_t tot_u = acc_u + __shfl_xor(acc_u, 16);
        if (k_half == 0u && row_g < I) {
            const uint64_t slot_base = (static_cast<uint64_t>(split) * total_pairs + pair) * (2ULL * I);
            partial_i32[slot_base + row_g]     = tot_g;
            partial_i32[slot_base + I + row_g] = tot_u;
        }
        return;
    }

    if (row_w >= I) return;
    int32_t acc_g = 0, acc_u = 0;

    const uint32_t ti_g = row_w >> 4;
    const uint32_t ti_u = (I + row_w) >> 4;
    const uint32_t* exp_base = w13_slab + desc.payload_offset_u32;
    fitq_moe_w13_dispatch_range<NT, kMode>(ct, ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half,
                                acc_g, acc_u, 0u);

    const int32_t tot_g = acc_g + __shfl_xor(acc_g, 16);
    const int32_t tot_u = acc_u + __shfl_xor(acc_u, 16);
    if (k_half == 0u && row_g < I) {
        const uint64_t slot_base = (static_cast<uint64_t>(split) * total_pairs + pair) * (2ULL * I);
        partial_i32[slot_base + row_g]     = tot_g;
        partial_i32[slot_base + I + row_g] = tot_u;
    }
}

template <bool UseLdsA, bool NT = false, uint32_t kMode = 0u>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_het_simt_splitk_p1(const int8_t* __restrict__ a_i8,
                                       const int32_t* __restrict__ expert_ids,
                                       const uint32_t* __restrict__ w13_slab,
                                       const FitqExpertDesc* __restrict__ descs,
                                       int32_t* __restrict__ partial_i32,
                                       uint32_t R,
                                       uint32_t topk,
                                       uint32_t H,
                                       uint32_t I,
                                       uint32_t num_splits) {
    if constexpr (UseLdsA) {
        __shared__ int8_t s_a[kFitqW13ALdsBytes] __attribute__((aligned(16)));
        fitq_moe_w13_het_simt_splitk_p1_body<true, NT, kMode>(a_i8, expert_ids, w13_slab, descs, partial_i32, s_a,
                                                              R, topk, H, I, num_splits);
    } else {
        fitq_moe_w13_het_simt_splitk_p1_body<false, NT, kMode>(a_i8, expert_ids, w13_slab, descs, partial_i32, nullptr,
                                                               R, topk, H, I, num_splits);
    }
}

// P24 Lever 4A: Split-K Pass 1 with co-dispatched BF16 `shared_gate_up` on `blockIdx.y >= sh_args.routed_gy_limit`.
// Unioned 2 KiB LDS (`s_a` / `s_part` disjoint per block => ZERO LDS increase when `UseLdsA == true`).
template <bool UseLdsA, bool NT = false, uint32_t kMode = 0u>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_het_simt_splitk_p1_shared(const int8_t* __restrict__ a_i8,
                                              const int32_t* __restrict__ expert_ids,
                                              const uint32_t* __restrict__ w13_slab,
                                              const FitqExpertDesc* __restrict__ descs,
                                              int32_t* __restrict__ partial_i32,
                                              uint32_t R,
                                              uint32_t topk,
                                              uint32_t H,
                                              uint32_t I,
                                              uint32_t num_splits,
                                              FitqSimtSharedGateUpArgs sh_args) {
    union SharedMem {
        alignas(16) int8_t s_a[kFitqW13ALdsBytes];
        alignas(16) float  s_part[16u * 2u * 2u * 8u]; // 2 KiB
    };
    __shared__ SharedMem sh;
    if (blockIdx.y >= sh_args.routed_gy_limit) {
        if (blockIdx.x >= sh_args.gx_routed) return;
        const uint32_t sh_blk =
            ((blockIdx.y - sh_args.routed_gy_limit) * sh_args.z_stride + blockIdx.z) * sh_args.gx_routed + blockIdx.x;
        if (sh_args.T == 1u) {
            fitq_simt_bf16_shared_gate_up_4row(sh_args.x, sh_args.gw, sh_args.uw, sh_args.ginp, sh_args.mid, sh_args.sg,
                                               H, sh_args.Is, sh_blk, sh.s_part);
        } else {
            fitq_simt_bf16_shared_gate_up_2row(sh_args.x, sh_args.gw, sh_args.uw, sh_args.ginp, sh_args.mid, sh_args.sg,
                                               sh_args.T, H, sh_args.Is, sh_blk, sh.s_part);
        }
        return;
    }
    fitq_moe_w13_het_simt_splitk_p1_body<UseLdsA, NT, kMode>(a_i8, expert_ids, w13_slab, descs, partial_i32, sh.s_a,
                                                             R, topk, H, I, num_splits);
}

// Wave-local LDS fence: orders this wave's LDS writes before its (other-lane) LDS reads WITHOUT a block barrier.
// Only valid when every LDS region is touched by exactly one wave (no cross-wave sharing).
__device__ __forceinline__ void wave_lds_fence() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    asm volatile("s_wait_dscnt 0" ::: "memory");
#else
    __syncthreads();
#endif
}

// ============================================================================
// P17 W3 `MAGNETO_FITQ_P8_FUSED_SK_P17`: single-launch Plain8 Split-K (`k_fitq_dense_plain8_splitk_p1` /
// `k_fitq_dense_plain8_m1_2row<false, *>` + `k_fitq_dense_splitk_p2`) with a self-resetting arrival counter.
// ============================================================================
// Grid `(gx_p1, num_splits)`, identical to the p1 launch (8 output rows per block: `kM1 == false` => 256 threads, 1 row /
// wave, `fitq_p8_splitk_row_dot`; `kM1 == true` => 128 threads, 2 rows / wave, `fitq_p8_m1_2row_dot`, `M == 1` only).
// Every block stores its exact int32 partials `partial_i32[(split * M + m) * N + row]` (p1 layout), then arrives on the
// counter of its 128-column tile `tile = blockIdx.x / 16` (16 blocks x `num_splits` arrivals per tile). The LAST arrival
// resets the counter to 0 (self-resetting => consecutive launches / `hipGraph` replays need no memset) and runs the
// `k_fitq_dense_splitk_p2` epilogue verbatim for the tile's 128 columns x `M` tokens. Wave `w` owns tokens `w, w + kWaves,
// ...`; lane `l` owns the 4 columns `4l..4l+3` of the tile, so the 128-point Hadamard (`rot_out > 1`) is
// `wave32_hadamard_lds_128_strict` on a wave-private `s_y[wave]` (each lane only touches its own 4 slots => no LDS sync).
//
// Memory model (no spinning, so no co-residency requirement): every thread `release`-fences (agent) its partial stores, ONE
// LDS-only barrier, thread 0 `fetch_add`s the counter. The last block emits NO acquire fence (`__builtin_amdgcn_fence(ACQUIRE,
// "agent")` lowers to `global_inv` on gfx1201, failing the `global_inv == 0` gate): it reads every partial with
// `__hip_atomic_load(..., RELAXED, AGENT)`, which is device-coherent and bypasses the non-coherent CU L0 straight to GL2, and
// all partial stores were drained (`s_wait_storecnt`) by the release fences before the ticket. Same pattern as
// `k_q4_router_topk_bf16_wmma_w15` / `k_fitq_dense_a8_wmma_bm16_splitk_fused`. int32 sums are associative => bit-identical to p1 + p2.
// ZERO `__syncthreads()` (LDS-only `s_wait_dscnt 0; s_barrier`). Blocks with `blockIdx.x * 8 >= N` (2048-wave-stall padding)
// return BEFORE any barrier / arrival and are not counted in the expected arrivals.
template <bool kM1, bool kOutF32>
__global__ __launch_bounds__(kM1 ? 128 : 256, 2)
void k_fitq_dense_plain8_fused_sk(const int8_t* __restrict__ a_i8,
                                  const float* __restrict__ amax_f32,
                                  const int32_t* __restrict__ sum_a_i32,
                                  const uint8_t* __restrict__ p8_u8,
                                  const uint16_t* __restrict__ s_row_f16,
                                  const uint32_t* __restrict__ out_signs_u32,
                                  void* __restrict__ y_out,
                                  int32_t* partial_i32,
                                  uint32_t* counters,
                                  uint32_t M,
                                  uint32_t N,
                                  uint32_t K,
                                  uint32_t rot_out,
                                  uint32_t num_splits,
                                  uint32_t ld_out,
                                  uint16_t* __restrict__ y_out2,
                                  uint32_t split_n) {
    constexpr uint32_t kThreads = kM1 ? 128u : 256u;
    constexpr uint32_t kWaves   = kThreads / 32u;
    __shared__ float    s_y[kWaves][128];
    __shared__ uint32_t s_last;

    const uint32_t bx    = blockIdx.x;
    const uint32_t split = blockIdx.y;
    if (bx * 8u >= N || split >= num_splits) return; // block-uniform, before any barrier / arrival

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if constexpr (kM1) {
        const uint32_t r0 = (bx * 4u + wave) * 2u;
        if (r0 < N) { // wave-uniform
            const bool     has1 = (r0 + 1u) < N;
            const uint32_t r1   = has1 ? (r0 + 1u) : r0;
            int32_t t0 = 0, t1 = 0;
            fitq_p8_m1_2row_dot(a_i8, p8_u8, r0, r1, K, split, num_splits, lane, t0, t1);
            if (lane == 0u) {
                int32_t* dst = partial_i32 + static_cast<uint64_t>(split) * N;
                dst[r0] = t0;
                if (has1) dst[r1] = t1;
            }
        }
    } else {
        const uint32_t r = bx * 8u + wave;
        if (r < N) fitq_p8_splitk_row_dot(a_i8, p8_u8, partial_i32, M, N, K, num_splits, r, split, lane);
    }

    // ---- arrival: release (every thread's stores) -> LDS barrier -> one relaxed agent fetch_add ----
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    const uint32_t tile = bx >> 4;
    if (tid == 0u) {
        const uint32_t nb8    = (N + 7u) >> 3;
        const uint32_t nblk   = min(16u, nb8 - tile * 16u);
        const uint32_t expect = nblk * num_splits;
        const uint32_t prev   = __hip_atomic_fetch_add(counters + tile, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const bool     last   = (prev + 1u == expect);
        if (last) {
            // Every arrival of this tile has happened (no other block touches `counters[tile]` again in this launch).
            __hip_atomic_store(counters + tile, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        s_last = last ? 1u : 0u;
    }
    lds_barrier();
    if (s_last == 0u) return; // no acquire fence on purpose (it lowers to `global_inv` on gfx1201): see the memory-model note above

    // ---- last arrival: exact `k_fitq_dense_splitk_p2` epilogue for columns [col0, col0 + 128) x tokens [0, M) ----
    constexpr float kUnit = 1.0f;                      // Plain8: `eff_unit`
    constexpr float kC256 = static_cast<float>(128 * 256);
    const uint32_t col0 = tile * 128u;
    const uint32_t col4 = lane * 4u;
    const uint64_t split_stride = static_cast<uint64_t>(M) * N;
    // P17 W4 split output (BF16 only; a 128-column tile lies wholly on one side because `split_n % 128 == 0`).
    const bool     use_split2 = (!kOutF32 && y_out2 != nullptr && split_n > 0u && split_n < N && (split_n & 127u) == 0u);
    const bool     in_second  = (use_split2 && col0 >= split_n);
    const uint32_t ld_dst     = use_split2 ? (in_second ? (N - split_n) : split_n) : ld_out;
    const uint32_t dcol0      = in_second ? (col0 - split_n) : col0;
    uint16_t* const y_bf      = in_second ? y_out2 : static_cast<uint16_t*>(y_out);
    (void)y_bf;
    for (uint32_t m = wave; m < M; m += kWaves) {
        const float tok_s = (amax_f32[m] / 127.0f) * kUnit * (1.0f / 256.0f);
        const float bias  = kC256 * static_cast<float>(sum_a_i32[m]);
        float val[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t col = col0 + col4 + j;
            float v = 0.0f;
            if (col < N) {
                int32_t tot = 0;
                for (uint32_t s2 = 0u; s2 < num_splits; ++s2) {
                    tot += __hip_atomic_load(partial_i32 + static_cast<uint64_t>(s2) * split_stride +
                                                 static_cast<uint64_t>(m) * N + col,
                                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                const float centered = 256.0f * static_cast<float>(tot) - bias;
                const float sr       = __half2float(__ushort_as_half(s_row_f16[col]));
                v = centered * tok_s * sr;
            }
            val[j] = v;
        }
        const uint64_t out_idx = static_cast<uint64_t>(m) * ld_dst + dcol0 + col4;
        if (rot_out <= 1u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (col0 + col4 + j < N) {
                    if constexpr (kOutF32) static_cast<float*>(y_out)[out_idx + j] = val[j];
                    else                   y_bf[out_idx + j] = f2bf_rne(val[j]);
                }
            }
        } else {
            s_y[wave][col4 + 0u] = val[0];
            s_y[wave][col4 + 1u] = val[1];
            s_y[wave][col4 + 2u] = val[2];
            s_y[wave][col4 + 3u] = val[3];
            wave32_hadamard_lds_128_strict(s_y[wave], lane, rot_out);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t g_col = col0 + col4 + j;
                if (g_col < N) {
                    const float o = s_y[wave][col4 + j] * fitq_sign_at(out_signs_u32, g_col);
                    if constexpr (kOutF32) static_cast<float*>(y_out)[out_idx + j] = o;
                    else                   y_bf[out_idx + j] = f2bf_rne(o);
                }
            }
        }
    }
}

// Exact int32 sum over `num_splits` partials of 4 contiguous columns at `p4` (+ `s * split_stride`), `vec_ok`
// (16 B aligned base, `split_stride % 4 == 0`): one `int4` per split (2 splits in flight); otherwise scalar.
// Wrapping int32 sums are associative => bit-identical to the sequential per-column walk.
__device__ __forceinline__ void fitq_sum_splits_4(const int32_t* p4,
                                                  uint64_t split_stride,
                                                  uint32_t num_splits,
                                                  bool vec_ok,
                                                  int32_t (&t)[4]) {
    t[0] = 0; t[1] = 0; t[2] = 0; t[3] = 0;
    uint32_t s = 0u;
    if (vec_ok) {
        for (; s + 4u <= num_splits; s += 4u) {
            const uint64_t o0 = static_cast<uint64_t>(s) * split_stride;
            const int4 v0 = *reinterpret_cast<const int4*>(p4 + o0);
            const int4 v1 = *reinterpret_cast<const int4*>(p4 + o0 + split_stride);
            const int4 v2 = *reinterpret_cast<const int4*>(p4 + o0 + 2ull * split_stride);
            const int4 v3 = *reinterpret_cast<const int4*>(p4 + o0 + 3ull * split_stride);
            t[0] += (v0.x + v1.x) + (v2.x + v3.x);
            t[1] += (v0.y + v1.y) + (v2.y + v3.y);
            t[2] += (v0.z + v1.z) + (v2.z + v3.z);
            t[3] += (v0.w + v1.w) + (v2.w + v3.w);
        }
    }
    for (; s < num_splits; ++s) {
        const int32_t* p = p4 + static_cast<uint64_t>(s) * split_stride;
        t[0] += p[0]; t[1] += p[1]; t[2] += p[2]; t[3] += p[3];
    }
}

// Same as `fitq_sum_splits_4` for the gate (`pg`) and up (`pu`) column groups, loads of both interleaved.
__device__ __forceinline__ void fitq_sum_splits_gu4(const int32_t* pg,
                                                    const int32_t* pu,
                                                    uint64_t split_stride,
                                                    uint32_t num_splits,
                                                    bool vec_ok,
                                                    int32_t (&tg)[4],
                                                    int32_t (&tu)[4]) {
    tg[0] = 0; tg[1] = 0; tg[2] = 0; tg[3] = 0;
    tu[0] = 0; tu[1] = 0; tu[2] = 0; tu[3] = 0;
    uint32_t s = 0u;
    if (vec_ok) {
        // 4 splits per trip: 8 independent `int4` loads in flight (wrapping int32 sums are associative => exact).
        for (; s + 4u <= num_splits; s += 4u) {
            const uint64_t o0 = static_cast<uint64_t>(s) * split_stride;
            const uint64_t o1 = o0 + split_stride;
            const uint64_t o2 = o1 + split_stride;
            const uint64_t o3 = o2 + split_stride;
            const int4 g0 = *reinterpret_cast<const int4*>(pg + o0);
            const int4 u0 = *reinterpret_cast<const int4*>(pu + o0);
            const int4 g1 = *reinterpret_cast<const int4*>(pg + o1);
            const int4 u1 = *reinterpret_cast<const int4*>(pu + o1);
            const int4 g2 = *reinterpret_cast<const int4*>(pg + o2);
            const int4 u2 = *reinterpret_cast<const int4*>(pu + o2);
            const int4 g3 = *reinterpret_cast<const int4*>(pg + o3);
            const int4 u3 = *reinterpret_cast<const int4*>(pu + o3);
            tg[0] += (g0.x + g1.x) + (g2.x + g3.x); tg[1] += (g0.y + g1.y) + (g2.y + g3.y);
            tg[2] += (g0.z + g1.z) + (g2.z + g3.z); tg[3] += (g0.w + g1.w) + (g2.w + g3.w);
            tu[0] += (u0.x + u1.x) + (u2.x + u3.x); tu[1] += (u0.y + u1.y) + (u2.y + u3.y);
            tu[2] += (u0.z + u1.z) + (u2.z + u3.z); tu[3] += (u0.w + u1.w) + (u2.w + u3.w);
        }
        for (; s + 2u <= num_splits; s += 2u) {
            const uint64_t o0 = static_cast<uint64_t>(s) * split_stride;
            const uint64_t o1 = o0 + split_stride;
            const int4 g0 = *reinterpret_cast<const int4*>(pg + o0);
            const int4 u0 = *reinterpret_cast<const int4*>(pu + o0);
            const int4 g1 = *reinterpret_cast<const int4*>(pg + o1);
            const int4 u1 = *reinterpret_cast<const int4*>(pu + o1);
            tg[0] += g0.x + g1.x; tg[1] += g0.y + g1.y; tg[2] += g0.z + g1.z; tg[3] += g0.w + g1.w;
            tu[0] += u0.x + u1.x; tu[1] += u0.y + u1.y; tu[2] += u0.z + u1.z; tu[3] += u0.w + u1.w;
        }
    }
    for (; s < num_splits; ++s) {
        const uint64_t o = static_cast<uint64_t>(s) * split_stride;
        tg[0] += pg[o + 0u]; tg[1] += pg[o + 1u]; tg[2] += pg[o + 2u]; tg[3] += pg[o + 3u];
        tu[0] += pu[o + 0u]; tu[1] += pu[o + 1u]; tu[2] += pu[o + 2u]; tu[3] += pu[o + 3u];
    }
}

// 4 contiguous fp16 row scales -> float (`vec_ok`: 8 B aligned => one `uint2` load).
__device__ __forceinline__ void fitq_load_f16x4(const uint16_t* p, bool vec_ok, float (&o)[4]) {
    uint32_t h[4];
    if (vec_ok) {
        const uint2 t = *reinterpret_cast<const uint2*>(p);
        h[0] = t.x & 0xFFFFu; h[1] = t.x >> 16;
        h[2] = t.y & 0xFFFFu; h[3] = t.y >> 16;
    } else {
        h[0] = p[0]; h[1] = p[1]; h[2] = p[2]; h[3] = p[3];
    }
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        o[i] = __half2float(__ushort_as_half(static_cast<uint16_t>(h[i])));
    }
}

// Fused Split-K Pass 2 for `w13` (`I == 1152`, `rot_out == 128`, `w2_rot_in == 128`):
// Reduces splits -> R_out^-1 WHT -> SiTU -> w2 R_in WHT + A8 quantize directly (ZERO mid_bf16 VRAM traffic, 0-bit-diff!).
__global__ __launch_bounds__(288, 2)
void k_fitq_moe_w13_het_simt_splitk_p2_quant(const int32_t* __restrict__ partial_i32,
                                             const float* __restrict__ amax_f32,
                                             const int32_t* __restrict__ sum_a_i32,
                                             const int32_t* __restrict__ expert_ids,
                                             const float* __restrict__ expert_wts,
                                             const FitqExpertDesc* __restrict__ descs,
                                             const uint16_t* __restrict__ w13_srow_f16,
                                             const uint32_t* __restrict__ w13_osigns_u32,
                                             const uint32_t* __restrict__ w2_sign_in_table,
                                             int8_t* __restrict__ mid_a8_out,
                                             float* __restrict__ mid_amax_out,
                                             int32_t* __restrict__ mid_suma_out,
                                             uint32_t R,
                                             uint32_t topk,
                                             uint32_t num_splits,
                                             float gate_cap,
                                             float up_cap) {
    constexpr uint32_t I = 1152u;
    constexpr uint32_t N2 = 2304u;
    const uint32_t pair = blockIdx.x;
    const uint32_t total_pairs = R * topk;
    if (pair >= total_pairs) return;

    __shared__ float   s_g[9][128];
    __shared__ float   s_u[9][128];
    __shared__ float   red_f[9];
    __shared__ int32_t red_i[9];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;   // 0..8 (9 x 128 = 1152)
    const uint32_t lane = tid & 31u;

    const uint32_t e  = static_cast<uint32_t>(expert_ids[pair]);
    const uint32_t r  = pair / topk;
    const float    wt = expert_wts[pair];
    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const float tok_s = (amax_f32[r] / 127.0f) * desc.unit * (1.0f / 256.0f);
    const float bias  = static_cast<float>(kFitqC256Table[ct]) * static_cast<float>(sum_a_i32[r]);
    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;

    const uint32_t row0 = wave * 128u;
    const uint32_t col4 = lane * 4u;
    const uint64_t split_stride = static_cast<uint64_t>(total_pairs) * N2;

    {
        // One 16 B `int4` per split for the 4 contiguous gate columns (+ 4 up columns) and one 8 B `uint2` per
        // scale group instead of 4 strided scalar loads per split.
        const bool vec_ok = ((reinterpret_cast<uintptr_t>(partial_i32) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(sr_e) & 7u) == 0u);
        const int32_t* pg = partial_i32 + static_cast<uint64_t>(pair) * N2 + row0 + col4;
        int32_t tot_g[4], tot_u[4];
        fitq_sum_splits_gu4(pg, pg + I, split_stride, num_splits, vec_ok, tot_g, tot_u);
        float sgv[4], suv[4];
        fitq_load_f16x4(sr_e + row0 + col4, vec_ok, sgv);
        fitq_load_f16x4(sr_e + I + row0 + col4, vec_ok, suv);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            s_g[wave][col4 + i] = (256.0f * static_cast<float>(tot_g[i]) - bias) * tok_s * sgv[i];
            s_u[wave][col4 + i] = (256.0f * static_cast<float>(tot_u[i]) - bias) * tok_s * suv[i];
        }
    }

    // All 9 waves execute independent 128-point WHTs in parallel — ZERO block barrier!
    wave32_hadamard_lds_128_strict(s_g[wave], lane, 128u);
    wave32_hadamard_lds_128_strict(s_u[wave], lane, 128u);

    const uint32_t* os_e = w13_osigns_u32 + static_cast<uint64_t>(e) * (N2 >> 5);
    const uint32_t* w2_sin_e = w2_sign_in_table + static_cast<uint64_t>(e) * (I >> 5);
    const uint32_t sw = w2_sin_e[wave * 4u + (lane >> 3)] >> ((lane & 7u) << 2);

    // `row0 + col4` is a multiple of 4: the 4 output-sign bits of each lane live in ONE 32-bit word per half.
    const uint32_t osg = os_e[(row0 + col4) >> 5] >> ((row0 + col4) & 31u);
    const uint32_t osu = os_e[(I + row0 + col4) >> 5] >> ((I + row0 + col4) & 31u);
    float v[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float vg = s_g[wave][col4 + i] * fitq_sign_bit(osg, i);
        const float vu = s_u[wave][col4 + i] * fitq_sign_bit(osu, i);
        // Round through BF16 for exact 0-bit-diff with mid_bf16_tmp + rotate_quant_a8_expert!
        float x = bf2f(ink_situ_bf16(vg, vu, wt, gate_cap, up_cap));
        if ((sw >> i) & 1u) x = -x;
        v[i] = x;
    }

    // In-register `rot_in == 128` WHT butterfly (exact match to k_fitq_rotate_quant_a8_expert_fast128!)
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
        const bool hi = (lane & mask) != 0u;
        const float b0 = __shfl_xor(v[0], static_cast<int>(mask));
        const float b1 = __shfl_xor(v[1], static_cast<int>(mask));
        const float b2 = __shfl_xor(v[2], static_cast<int>(mask));
        const float b3 = __shfl_xor(v[3], static_cast<int>(mask));
        v[0] = hi ? (b0 - v[0]) : (v[0] + b0);
        v[1] = hi ? (b1 - v[1]) : (v[1] + b1);
        v[2] = hi ? (b2 - v[2]) : (v[2] + b2);
        v[3] = hi ? (b3 - v[3]) : (v[3] + b3);
    }

    const float inv_h = 1.0f / sqrtf(128.0f);
    v[0] *= inv_h; v[1] *= inv_h; v[2] *= inv_h; v[3] *= inv_h;

    float lmax = fmaxf(fmaxf(1e-8f, fabsf(v[0])), fmaxf(fabsf(v[1]), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    if (lane == 0u) red_f[wave] = lmax;
    lds_barrier();

    float amax = red_f[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 9u; ++w) amax = fmaxf(amax, red_f[w]);
    const float inv_s = 127.0f / amax;

    auto qclamp = [&](float x) -> int32_t {
        int32_t qi = static_cast<int32_t>(rintf(x * inv_s));
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        return qi;
    };
    const int32_t q0 = qclamp(v[0]), q1 = qclamp(v[1]), q2 = qclamp(v[2]), q3 = qclamp(v[3]);
    int8_t* ar = mid_a8_out + static_cast<uint64_t>(pair) * I;
    reinterpret_cast<uint32_t*>(ar + row0)[lane] = pack4_i8(q0, q1, q2, q3);

    int32_t lsum = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);
    if (lane == 0u) red_i[wave] = lsum;
    lds_barrier();

    if (tid == 0u) {
        int32_t sum_a = 0;
        #pragma unroll
        for (uint32_t w = 0u; w < 9u; ++w) sum_a += red_i[w];
        mid_amax_out[pair] = amax;
        mid_suma_out[pair] = sum_a;
    }
}

// Fused Split-K Pass 2 for Het MoE `w13` with `I = NWAVES * 256`, `rot_out == 128`, `w2_rot_in == 256`, `SiluSwiglu`:
// Qwen4 FITQ 5.00bpw (TP=2: NWAVES=1, I=256, 0 block barriers!; TP=1: NWAVES=2, I=512). Exact 0-bit-diff vs
// k_fitq_moe_w13_het_a8_simt_all + launch_fitq_rotate_quant_a8_expert!
template <uint32_t NWAVES>
__global__ __launch_bounds__(NWAVES * 32u, 4)
void k_fitq_moe_w13_het_simt_splitk_p2_quant_rot256(const int32_t* __restrict__ partial_i32,
                                                    const float* __restrict__ amax_f32,
                                                    const int32_t* __restrict__ sum_a_i32,
                                                    const int32_t* __restrict__ expert_ids,
                                                    const float* __restrict__ expert_wts,
                                                    const FitqExpertDesc* __restrict__ descs,
                                                    const uint16_t* __restrict__ w13_srow_f16,
                                                    const uint32_t* __restrict__ w13_osigns_u32,
                                                    const uint32_t* __restrict__ w2_sign_in_table,
                                                    int8_t* __restrict__ mid_a8_out,
                                                    float* __restrict__ mid_amax_out,
                                                    int32_t* __restrict__ mid_suma_out,
                                                    uint32_t R,
                                                    uint32_t topk,
                                                    uint32_t num_splits) {
    constexpr uint32_t I  = NWAVES * 256u;
    constexpr uint32_t N2 = I * 2u;
    const uint32_t pair = blockIdx.x;
    const uint32_t total_pairs = R * topk;
    if (pair >= total_pairs) return;

    __shared__ float   s_g[NWAVES][128];
    __shared__ float   s_u[NWAVES][128];
    __shared__ float   s_x[NWAVES][256];
    __shared__ float   red_f[NWAVES];
    __shared__ int32_t red_i[NWAVES];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t e  = static_cast<uint32_t>(expert_ids[pair]);
    const uint32_t r  = pair / topk;
    const float    wt = expert_wts[pair];
    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const float tok_s = (amax_f32[r] / 127.0f) * desc.unit * (1.0f / 256.0f);
    const float bias  = static_cast<float>(kFitqC256Table[ct]) * static_cast<float>(sum_a_i32[r]);
    const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
    const uint32_t* os_e = w13_osigns_u32 + static_cast<uint64_t>(e) * (N2 >> 5);
    const uint64_t split_stride = static_cast<uint64_t>(total_pairs) * N2;
    const uint32_t col4 = lane * 4u;

    const bool vec_ok = ((reinterpret_cast<uintptr_t>(partial_i32) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(sr_e) & 7u) == 0u);
    #pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t half_row0 = wave * 256u + h * 128u;
        {
            const int32_t* pg = partial_i32 + static_cast<uint64_t>(pair) * N2 + half_row0 + col4;
            int32_t tot_g[4], tot_u[4];
            fitq_sum_splits_gu4(pg, pg + I, split_stride, num_splits, vec_ok, tot_g, tot_u);
            float sgv[4], suv[4];
            fitq_load_f16x4(sr_e + half_row0 + col4, vec_ok, sgv);
            fitq_load_f16x4(sr_e + I + half_row0 + col4, vec_ok, suv);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                s_g[wave][col4 + i] = (256.0f * static_cast<float>(tot_g[i]) - bias) * tok_s * sgv[i];
                s_u[wave][col4 + i] = (256.0f * static_cast<float>(tot_u[i]) - bias) * tok_s * suv[i];
            }
        }
        wave32_hadamard_lds_128_strict(s_g[wave], lane, 128u);
        wave32_hadamard_lds_128_strict(s_u[wave], lane, 128u);
        const uint32_t osg = os_e[(half_row0 + col4) >> 5] >> ((half_row0 + col4) & 31u);
        const uint32_t osu = os_e[(I + half_row0 + col4) >> 5] >> ((I + half_row0 + col4) & 31u);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float vg = s_g[wave][col4 + i] * fitq_sign_bit(osg, i);
            const float vu = s_u[wave][col4 + i] * fitq_sign_bit(osu, i);
            // Round through BF16 (exact SiluSwiglu arithmetic matching fitq_moe_act_bf16!)
            const uint16_t xb = f2bf_rne((vg / (1.0f + expf(-vg))) * vu * wt);
            s_x[wave][h * 128u + col4 + i] = bf2f(xb);
        }
    }
    // `s_x[wave]` is strictly wave-private: a wave-local LDS fence suffices (no block barrier).
    wave_lds_fence();

    const uint32_t* w2_sin_e = w2_sign_in_table + static_cast<uint64_t>(e) * (I >> 5);
    const uint32_t  sw       = w2_sin_e[wave * 8u + (lane >> 2)] >> ((lane & 3u) << 3);
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = s_x[wave][lane * 8u + static_cast<uint32_t>(j)];
        if ((sw >> j) & 1u) x = -x;
        v[j] = x;
    }

    // In-register `rot_in == 256` WHT butterfly (exact match to k_fitq_rotate_quant_a8_fast256 / expert generic!)
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float a0 = v[j], b0 = v[j + 2], a1 = v[j + 1], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        v[j] = a + b; v[j + 4] = a - b;
    }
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
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));

    float amax;
    if constexpr (NWAVES == 1u) {
        amax = lmax;
    } else {
        if (lane == 0u) red_f[wave] = lmax;
        lds_barrier();
        amax = red_f[0];
        #pragma unroll
        for (uint32_t w = 1u; w < NWAVES; ++w) amax = fmaxf(amax, red_f[w]);
    }
    const float inv_s = 127.0f / amax;

    int32_t q[8];
    int32_t lsum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int32_t qi = static_cast<int32_t>(rintf(v[j] * inv_s));
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        q[j] = qi;
        lsum += qi;
    }
    uint2 packed;
    packed.x = pack4_i8(q[0], q[1], q[2], q[3]);
    packed.y = pack4_i8(q[4], q[5], q[6], q[7]);
    int8_t* ar = mid_a8_out + static_cast<uint64_t>(pair) * I;
    reinterpret_cast<uint2*>(ar + wave * 256u)[lane] = packed;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);
    if constexpr (NWAVES == 1u) {
        if (tid == 0u) {
            mid_amax_out[pair] = amax;
            mid_suma_out[pair] = lsum;
        }
    } else {
        if (lane == 0u) red_i[wave] = lsum;
        lds_barrier();
        if (tid == 0u) {
            int32_t sum_a = 0;
            #pragma unroll
            for (uint32_t w = 0u; w < NWAVES; ++w) sum_a += red_i[w];
            mid_amax_out[pair] = amax;
            mid_suma_out[pair] = sum_a;
        }
    }
}

// Split-K Pass 1 for Het MoE `w2` (`R <= 4`, `S = 2` -> 288 blocks at R=1, ZERO LDS, ZERO barriers, exact int32!).
template <bool NT = false, uint32_t kMode = 0u>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_het_simt_splitk_p1(const int8_t* __restrict__ mid_a8,
                                      const int32_t* __restrict__ expert_ids,
                                      const uint32_t* __restrict__ w2_slab,
                                      const FitqExpertDesc* __restrict__ descs,
                                      int32_t* __restrict__ partial_i32,
                                      uint32_t R,
                                      uint32_t topk,
                                      uint32_t H,
                                      uint32_t I,
                                      uint32_t num_splits) {
    const uint32_t nb    = blockIdx.x;
    const uint32_t pair  = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t total_pairs = R * topk;
    const uint32_t row0  = nb * 128u;
    if (pair >= total_pairs || row0 >= H || split >= num_splits) return;

    const uint32_t e = static_cast<uint32_t>(expert_ids[pair]);
    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    if (row_w >= H) return;

    const uint32_t nt_k   = I >> 4;
    const uint32_t chunk  = (nt_k + num_splits - 1u) / num_splits;
    const uint32_t tj_beg = split * chunk;
    const uint32_t tj_end = min(nt_k, tj_beg + chunk);

    const int8_t* ar = mid_a8 + static_cast<uint64_t>(pair) * I;
    int32_t acc = 0;

    const uint32_t ti = row_w >> 4;
    const uint32_t* exp_base = w2_slab + desc.payload_offset_u32;
    if constexpr (kMode == 2u) {
        fitq_moe_w2_dot_ct_range<4, NT>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc);
    } else if constexpr (kMode == 3u) {
        fitq_moe_w2_dot_ct_range<6, NT>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc);
    } else if constexpr (kMode == 1u) {
        if (ct == 4u) fitq_moe_w2_dot_ct_range<4, NT>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc);
        else          fitq_moe_w2_dot_ct_range<6, NT>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc);
    } else switch (ct) {
        case 0u: fitq_moe_w2_dot_ct_range<0, NT>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc); break;
        case 1u: fitq_moe_w2_dot_ct_range<1, NT>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc); break;
        case 2u: fitq_moe_w2_dot_ct_range<2, NT>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc); break;
        case 3u: fitq_moe_w2_dot_ct_range<3, NT>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc); break;
        case 4u: fitq_moe_w2_dot_ct_range<4, NT>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc); break;
        case 5u: fitq_moe_w2_dot_ct_range<5, NT>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc); break;
        case 6u: fitq_moe_w2_dot_ct_range<6, NT>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc); break;
        default: break;
    }

    const int32_t tot = acc + __shfl_xor(acc, 16);
    if (k_half == 0u && row_g < H) {
        partial_i32[(static_cast<uint64_t>(split) * total_pairs + pair) * H + row_g] = tot;
    }
}

// P24 Lever 4A: Fused BF16 `shared_down_combine` epilogue for SIMT `w2` combine (`s_y[8][128]` -> `sh_out`).
// Wave `wave` owns columns `[row0 + wave * 16 .. +16)` (disjoint across waves -> ZERO extra LDS, ZERO extra block
// barriers!). Computes `rt = sum_{k=0..7} s_y[k][c]` + `sg[r] * dot(down_w[n], mid[r])` in exact bit-identical order to
// `k_shared_down_combine_x` / `_t1` and writes directly to `sh.sh_out` (`F32` or `BF16`).
template <uint32_t kShNJ>
__device__ __forceinline__ void fitq_simt_w2_shared_combine_epilogue(float (&s_y)[8][128],
                                                                     const FitqSimtSharedDownArgs& sh,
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
        // Is <= 256: 4 columns/step (4 uint4 loads in flight per lane, 20 VGPRs total).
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
                auto combine_col = [&](uint32_t q, float a_val) -> float {
                    float rt_v = 0.0f;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) rt_v += s_y[k][c0 + q];
                    return rt_v + sgt * a_val;
                };
                if (has0) s_y[0][c0 + 0u] = combine_col(0u, a0);
                if (has1) s_y[0][c0 + 1u] = combine_col(1u, a1);
                if (has2) s_y[0][c0 + 2u] = combine_col(2u, a2);
                if (has3) s_y[0][c0 + 3u] = combine_col(3u, a3);
            }
        }
    } else {
        // 256 < Is <= 512: 2 columns/step (4 uint4 loads in flight per lane, 24 VGPRs total).
        #pragma unroll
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
                auto combine_col = [&](uint32_t q, float a_val) -> float {
                    float rt_v = 0.0f;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) rt_v += s_y[k][c0 + q];
                    return rt_v + sgt * a_val;
                };
                if (has0) s_y[0][c0 + 0u] = combine_col(0u, a0);
                if (has1) s_y[0][c0 + 1u] = combine_col(1u, a1);
            }
        }
    }
    wave_lds_fence();
    if (lane < 16u) {
        const uint32_t g_col = row0 + wave * 16u + lane;
        if (g_col < H) {
            const float    v   = s_y[0][wave * 16u + lane];
            const uint64_t idx = static_cast<uint64_t>(r) * H + g_col;
            if (sh.sh_out_is_f32 != 0u) {
                static_cast<float*>(sh.sh_out)[idx] = v;
            } else {
                static_cast<uint16_t*>(sh.sh_out)[idx] = f2bf_rne(v);
            }
        }
    }
}

// Fused Split-K Pass 2 + top-k expert combine directly to `out_ptr [R, H]` (BF16 or FP32 partial for EP=2).
// `kShared == true` (P24): fuses BF16 `shared_down_combine` directly into `sh_args.sh_out` (0-bit-diff).
template <bool kShared = false, uint32_t kShNJ = 1u>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_het_simt_splitk_p2_combine(const int32_t* __restrict__ partial_i32,
                                              const float* __restrict__ mid_amax,
                                              const int32_t* __restrict__ mid_suma,
                                              const int32_t* __restrict__ expert_ids,
                                              const FitqExpertDesc* __restrict__ descs,
                                              const uint16_t* __restrict__ w2_srow_f16,
                                              const uint32_t* __restrict__ w2_osigns_u32,
                                              void* __restrict__ out_ptr,
                                              uint32_t R,
                                              uint32_t H,
                                              uint32_t num_splits,
                                              bool out_is_f32,
                                              FitqSimtSharedDownArgs sh_args = {}) {
    constexpr uint32_t topk = 8u;
    const uint32_t nb   = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (r >= R || row0 >= H) return;

    __shared__ float s_y[8][128]; // 4 KiB (1 row per active expert k=0..7)

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;   // 0..7 -> expert slot k
    const uint32_t lane = tid & 31u;
    const uint32_t col4 = lane * 4u;

    const uint32_t total_pairs = R * topk;
    const uint32_t pair = r * topk + wave;
    const uint32_t e    = static_cast<uint32_t>(expert_ids[pair]);
    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;

    if (ct < 7u) {
        const float tok_s = (mid_amax[pair] / 127.0f) * desc.unit * (1.0f / 256.0f);
        const float bias  = static_cast<float>(kFitqC256Table[ct]) * static_cast<float>(mid_suma[pair]);
        const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
        const uint64_t split_stride = static_cast<uint64_t>(total_pairs) * H;

        const uint32_t os_stride = (H + 31u) >> 5;
        const uint32_t* os_e = w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride;
        const bool full_vec = ((row0 + 128u) <= H) && ((H & 3u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(partial_i32) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(sr_e) & 7u) == 0u);
        if (full_vec) {
            const int32_t* p4 = partial_i32 + static_cast<uint64_t>(pair) * H + row0 + col4;
            int32_t tot[4];
            fitq_sum_splits_4(p4, split_stride, num_splits, true, tot);
            float srv[4];
            fitq_load_f16x4(sr_e + row0 + col4, true, srv);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                s_y[wave][col4 + i] = (256.0f * static_cast<float>(tot[i]) - bias) * tok_s * srv[i];
            }
            wave32_hadamard_lds_128_strict(s_y[wave], lane, 128u);
            const uint32_t osw = os_e[(row0 + col4) >> 5] >> ((row0 + col4) & 31u);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float v = s_y[wave][col4 + i] * fitq_sign_bit(osw, i);
                // Match y_pair BF16 intermediate rounding for exact 0-bit-diff!
                s_y[wave][col4 + i] = bf2f(f2bf_rne(v));
            }
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t g_col = row0 + col4 + i;
                int32_t tot = 0;
                if (g_col < H) {
                    for (uint32_t s = 0u; s < num_splits; ++s) {
                        tot += partial_i32[static_cast<uint64_t>(s) * split_stride + static_cast<uint64_t>(pair) * H + g_col];
                    }
                    const float sr = __half2float(__ushort_as_half(sr_e[g_col]));
                    s_y[wave][col4 + i] = (256.0f * static_cast<float>(tot) - bias) * tok_s * sr;
                } else {
                    s_y[wave][col4 + i] = 0.0f;
                }
            }
            wave32_hadamard_lds_128_strict(s_y[wave], lane, 128u);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t g_col = row0 + col4 + i;
                if (g_col < H) {
                    const float v = s_y[wave][col4 + i] * fitq_sign_at(os_e, g_col);
                    // Match y_pair BF16 intermediate rounding for exact 0-bit-diff!
                    s_y[wave][col4 + i] = bf2f(f2bf_rne(v));
                }
            }
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) s_y[wave][col4 + i] = 0.0f;
    }
    lds_barrier();

    if constexpr (kShared) {
        fitq_simt_w2_shared_combine_epilogue<kShNJ>(s_y, sh_args, r, row0, H, wave, lane);
        return;
    }

    // Waves 0..3 (tid < 128) are whole waves: the `__shfl_down`s below are wave-uniform.
    if (tid < 128u) {
        const uint32_t g_col = row0 + tid;
        float sum = 0.0f;
        if (g_col < H) {
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) sum += s_y[k][tid];
        }
        const float s1 = __shfl_down(sum, 1);
        const float s2 = __shfl_down(sum, 2);
        const float s3 = __shfl_down(sum, 3);
        const uint64_t idx = static_cast<uint64_t>(r) * H + g_col;
        if ((lane & 3u) == 0u && (g_col + 3u) < H) {
            if (out_is_f32) {
                float* dst = static_cast<float*>(out_ptr) + idx;
                if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                    *reinterpret_cast<float4*>(dst) = make_float4(sum, s1, s2, s3);
                } else {
                    dst[0] = sum; dst[1] = s1; dst[2] = s2; dst[3] = s3;
                }
            } else {
                uint16_t* dst = static_cast<uint16_t*>(out_ptr) + idx;
                const uint32_t b0 = f2bf_rne(sum), b1 = f2bf_rne(s1);
                const uint32_t b2 = f2bf_rne(s2), b3 = f2bf_rne(s3);
                if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
                    *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
                } else {
                    dst[0] = static_cast<uint16_t>(b0); dst[1] = static_cast<uint16_t>(b1);
                    dst[2] = static_cast<uint16_t>(b2); dst[3] = static_cast<uint16_t>(b3);
                }
            }
        } else if ((lane & 3u) == 0u && g_col < H) {
            // Ragged tail of the row (fewer than 4 valid columns left from this lane quad).
            for (uint32_t j = 0u; j < 4u && (g_col + j) < H; ++j) {
                const float val = (j == 0u) ? sum : ((j == 1u) ? s1 : ((j == 2u) ? s2 : s3));
                if (out_is_f32) {
                    static_cast<float*>(out_ptr)[idx + j] = val;
                } else {
                    static_cast<uint16_t*>(out_ptr)[idx + j] = f2bf_rne(val);
                }
            }
        }
    }
}

// Max `I` (K of `w2`) handled by the true single-pass `w2 + combine` kernel (one 2 KiB LDS activation buffer).
inline constexpr uint32_t kFitqW2SpMaxI = 2048u;

// TRUE single-pass `w2` + top-k combine (no Split-K scratch, no second launch, no atomics, no global fences, no
// `__device__` globals, LDS-only barriers). One 256-thread block owns one `(r, nb)` 128-column output tile:
//   for slot = 0..7 (block-uniform expert `e = expert_ids[r*8 + slot]`, `ct = descs[e].code_type`):
//     stage `mid_a8[pair, 0..I)` into LDS (double-buffered, 1 barrier / slot), every wave computes the FULL-K int32 dot
//     of its 16 rows (`fitq_moe_w2_dot_ct_range` over `[0, I/16)`), k_half-reduces and writes the scaled
//     pre-Hadamard value `(256*tot - bias) * tok_s * sr` to `s_y[slot][row]`  (0 for `ct >= 7`).
//   then wave `slot` runs the 128-point strict Hadamard + output sign + BF16 rounding on `s_y[slot]` (8 waves in
//   parallel), and waves 0..3 sum `k = 0..7` in FP32 and store `out_ptr` -- verbatim the `p2_combine` epilogue.
// Wrapping int32 sums are associative, so the full-K `tot` equals the Split-K sum bit-for-bit; every FP32 op after
// that is the same expression in the same order as `k_fitq_moe_w2_het_simt_splitk_p2_combine` => 0-bit-diff.
// Early exit `r >= R || row0 >= H` is block-uniform and precedes every barrier.
template <bool kShared = false, uint32_t kShNJ = 1u>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_het_simt_fused_combine(const int8_t* __restrict__ mid_a8,
                                          const float* __restrict__ mid_amax,
                                          const int32_t* __restrict__ mid_suma,
                                          const int32_t* __restrict__ expert_ids,
                                          const uint32_t* __restrict__ w2_slab,
                                          const FitqExpertDesc* __restrict__ descs,
                                          const uint16_t* __restrict__ w2_srow_f16,
                                          const uint32_t* __restrict__ w2_osigns_u32,
                                          void* __restrict__ out_ptr,
                                          uint32_t R,
                                          uint32_t H,
                                          uint32_t I,
                                          bool out_is_f32,
                                          FitqSimtSharedDownArgs sh_args = {}) {
    constexpr uint32_t topk = 8u;
    const uint32_t nb   = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (r >= R || row0 >= H) return;

    __shared__ int8_t s_mid[2u * kFitqW2SpMaxI] __attribute__((aligned(16))); // 2 x 2 KiB (double buffer)
    __shared__ float  s_y[8][128];                                              // 4 KiB (1 row per expert slot)

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    const uint32_t nt_k   = I >> 4;

    uint32_t buf = 0u;
    for (uint32_t slot = 0u; slot < topk; ++slot) {
        const uint32_t pair = r * topk + slot;
        const uint32_t e    = static_cast<uint32_t>(expert_ids[pair]);
        const FitqExpertDesc desc = descs[e];
        const uint32_t ct = desc.code_type;
        if (ct < 7u) { // block-uniform
            int8_t* mid = s_mid + buf * kFitqW2SpMaxI;
            const uint2* src = reinterpret_cast<const uint2*>(mid_a8 + static_cast<uint64_t>(pair) * I);
            uint2* dst       = reinterpret_cast<uint2*>(mid);
            for (uint32_t i = tid; i < (I >> 3); i += 256u) dst[i] = src[i];
            lds_barrier();

            int32_t acc = 0;
            if (row_w < H) { // wave-uniform
                const uint32_t  ti       = row_w >> 4;
                const uint32_t* exp_base = w2_slab + desc.payload_offset_u32;
                switch (ct) {
                    case 0u: fitq_moe_w2_dot_ct_range<0>(mid, exp_base, ti, nt_k, 0u, nt_k, lane, k_half, acc); break;
                    case 1u: fitq_moe_w2_dot_ct_range<1>(mid, exp_base, ti, nt_k, 0u, nt_k, lane, k_half, acc); break;
                    case 2u: fitq_moe_w2_dot_ct_range<2>(mid, exp_base, ti, nt_k, 0u, nt_k, lane, k_half, acc); break;
                    case 3u: fitq_moe_w2_dot_ct_range<3>(mid, exp_base, ti, nt_k, 0u, nt_k, lane, k_half, acc); break;
                    case 4u: fitq_moe_w2_dot_ct_range<4>(mid, exp_base, ti, nt_k, 0u, nt_k, lane, k_half, acc); break;
                    case 5u: fitq_moe_w2_dot_ct_range<5>(mid, exp_base, ti, nt_k, 0u, nt_k, lane, k_half, acc); break;
                    default: fitq_moe_w2_dot_ct_range<6>(mid, exp_base, ti, nt_k, 0u, nt_k, lane, k_half, acc); break;
                }
            }
            const int32_t tot = acc + __shfl_xor(acc, 16);
            if (k_half == 0u) {
                float v = 0.0f;
                if (row_g < H) {
                    const float tok_s = (mid_amax[pair] / 127.0f) * desc.unit * (1.0f / 256.0f);
                    const float bias  = static_cast<float>(kFitqC256Table[ct]) * static_cast<float>(mid_suma[pair]);
                    const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
                    const float sr = __half2float(__ushort_as_half(sr_e[row_g]));
                    v = (256.0f * static_cast<float>(tot) - bias) * tok_s * sr;
                }
                s_y[slot][wave * 16u + n_sub] = v;
            }
            buf ^= 1u; // the other buffer is staged next; its previous readers are fenced by the next barrier
        } else {
            if (tid < 128u) s_y[slot][tid] = 0.0f;
        }
    }
    lds_barrier(); // publishes every `s_y[slot][*]` to wave `slot`

    {
        const uint32_t pair = r * topk + wave;
        const uint32_t e    = static_cast<uint32_t>(expert_ids[pair]);
        const uint32_t ct   = descs[e].code_type;
        if (ct < 7u) { // wave-uniform
            const uint32_t col4 = lane * 4u;
            wave32_hadamard_lds_128_strict(s_y[wave], lane, 128u);
            const uint32_t os_stride = (H + 31u) >> 5;
            const uint32_t* os_e = w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t g_col = row0 + col4 + i;
                if (g_col < H) {
                    const float v = s_y[wave][col4 + i] * fitq_sign_at(os_e, g_col);
                    // Match y_pair BF16 intermediate rounding for exact 0-bit-diff!
                    s_y[wave][col4 + i] = bf2f(f2bf_rne(v));
                }
            }
        }
    }
    lds_barrier();

    if constexpr (kShared) {
        fitq_simt_w2_shared_combine_epilogue<kShNJ>(s_y, sh_args, r, row0, H, wave, lane);
        return;
    }

    // Waves 0..3 (tid < 128) are whole waves: the `__shfl_down`s below are wave-uniform.
    if (tid < 128u) {
        const uint32_t g_col = row0 + tid;
        float sum = 0.0f;
        if (g_col < H) {
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) sum += s_y[k][tid];
        }
        const float s1 = __shfl_down(sum, 1);
        const float s2 = __shfl_down(sum, 2);
        const float s3 = __shfl_down(sum, 3);
        const uint64_t idx = static_cast<uint64_t>(r) * H + g_col;
        if ((lane & 3u) == 0u && (g_col + 3u) < H) {
            if (out_is_f32) {
                float* dst = static_cast<float*>(out_ptr) + idx;
                if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                    *reinterpret_cast<float4*>(dst) = make_float4(sum, s1, s2, s3);
                } else {
                    dst[0] = sum; dst[1] = s1; dst[2] = s2; dst[3] = s3;
                }
            } else {
                uint16_t* dst = static_cast<uint16_t*>(out_ptr) + idx;
                const uint32_t b0 = f2bf_rne(sum), b1 = f2bf_rne(s1);
                const uint32_t b2 = f2bf_rne(s2), b3 = f2bf_rne(s3);
                if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
                    *reinterpret_cast<uint2*>(dst) = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
                } else {
                    dst[0] = static_cast<uint16_t>(b0); dst[1] = static_cast<uint16_t>(b1);
                    dst[2] = static_cast<uint16_t>(b2); dst[3] = static_cast<uint16_t>(b3);
                }
            }
        } else if ((lane & 3u) == 0u && g_col < H) {
            // Ragged tail of the row (fewer than 4 valid columns left from this lane quad).
            for (uint32_t j = 0u; j < 4u && (g_col + j) < H; ++j) {
                const float val = (j == 0u) ? sum : ((j == 1u) ? s1 : ((j == 2u) ? s2 : s3));
                if (out_is_f32) {
                    static_cast<float*>(out_ptr)[idx + j] = val;
                } else {
                    static_cast<uint16_t*>(out_ptr)[idx + j] = f2bf_rne(val);
                }
            }
        }
    }
}

template <bool kShared = false>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_het_a8_simt_all(const int8_t* __restrict__ a_i8,
                                    const float* __restrict__ amax_f32,
                                    const int32_t* __restrict__ sum_a_i32,
                                    const int32_t* __restrict__ expert_ids,
                                    const float* __restrict__ expert_wts,
                                    const uint32_t* __restrict__ w13_slab,
                                    const FitqExpertDesc* __restrict__ descs,
                                    const uint16_t* __restrict__ w13_srow_f16,
                                    const uint32_t* __restrict__ w13_osigns_u32,
                                    uint16_t* __restrict__ mid_bf16_out,
                                    uint32_t R,
                                    uint32_t topk,
                                    uint32_t H,
                                    uint32_t I,
                                    uint32_t rot_out,
                                    float gate_cap,
                                    float up_cap,
                                    uint32_t act,
                                    FitqSimtSharedGateUpArgs sh_args = {}) {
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
                fitq_simt_bf16_shared_gate_up_4row(sh_args.x, sh_args.gw, sh_args.uw, sh_args.ginp, sh_args.mid,
                                                   sh_args.sg, H, sh_args.Is, sh_blk, sh.s_part);
            } else {
                fitq_simt_bf16_shared_gate_up_2row(sh_args.x, sh_args.gw, sh_args.uw, sh_args.ginp, sh_args.mid,
                                                   sh_args.sg, sh_args.T, H, sh_args.Is, sh_blk, sh.s_part);
            }
            return;
        }
    }

    const uint32_t nb   = blockIdx.x;
    const uint32_t pair = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (pair >= R * topk || row0 >= I) return;

    const uint32_t e = static_cast<uint32_t>(expert_ids[pair]);
    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t r  = pair / topk;
    const float    wt = expert_wts[pair];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    const bool     valid_w = (row_w < I);

    const uint32_t nt_k = H >> 4;
    const uint32_t N2   = I * 2u;
    const int32_t  kC256 = kFitqC256Table[ct];

    const int8_t* ar = a_i8 + static_cast<uint64_t>(r) * H;
    int32_t acc_g = 0;
    int32_t acc_u = 0;

    if (valid_w && nt_k > 0u) {
        const uint32_t ti_g = row_w >> 4;
        const uint32_t ti_u = (I + row_w) >> 4;
        const uint32_t* exp_base = w13_slab + desc.payload_offset_u32;
        switch (ct) {
            case 0u: fitq_moe_w13_dot_ct<0>(ar, exp_base, ti_g, ti_u, nt_k, lane, k_half, acc_g, acc_u); break;
            case 1u: fitq_moe_w13_dot_ct<1>(ar, exp_base, ti_g, ti_u, nt_k, lane, k_half, acc_g, acc_u); break;
            case 2u: fitq_moe_w13_dot_ct<2>(ar, exp_base, ti_g, ti_u, nt_k, lane, k_half, acc_g, acc_u); break;
            case 3u: fitq_moe_w13_dot_ct<3>(ar, exp_base, ti_g, ti_u, nt_k, lane, k_half, acc_g, acc_u); break;
            case 4u: fitq_moe_w13_dot_ct<4>(ar, exp_base, ti_g, ti_u, nt_k, lane, k_half, acc_g, acc_u); break;
            case 5u: fitq_moe_w13_dot_ct<5>(ar, exp_base, ti_g, ti_u, nt_k, lane, k_half, acc_g, acc_u); break;
            case 6u: fitq_moe_w13_dot_ct<6>(ar, exp_base, ti_g, ti_u, nt_k, lane, k_half, acc_g, acc_u); break;
            default: break;
        }
    }

    const int32_t tot_g = acc_g + __shfl_xor(acc_g, 16);
    const int32_t tot_u = acc_u + __shfl_xor(acc_u, 16);
    if (k_half == 0u) {
        const float tok_s = (amax_f32[r] / 127.0f) * desc.unit * (1.0f / 256.0f);
        const float bias  = static_cast<float>(kC256) * static_cast<float>(sum_a_i32[r]);
        const uint16_t* sr_e = w13_srow_f16 + static_cast<uint64_t>(e) * N2;
        const float sg = (row_g < I) ? __half2float(__ushort_as_half(sr_e[row_g])) : 0.0f;
        const float su = (row_g < I) ? __half2float(__ushort_as_half(sr_e[I + row_g])) : 0.0f;
        sh.rt.s_g[wave * 16u + n_sub] = valid_w ? ((256.0f * static_cast<float>(tot_g) - bias) * tok_s * sg) : 0.0f;
        sh.rt.s_u[wave * 16u + n_sub] = valid_w ? ((256.0f * static_cast<float>(tot_u) - bias) * tok_s * su) : 0.0f;
    }
    lds_barrier();

    if (wave == 0u) wave32_hadamard_lds_128_strict(sh.rt.s_g, lane, rot_out);
    if (wave == 1u) wave32_hadamard_lds_128_strict(sh.rt.s_u, lane, rot_out);
    lds_barrier();

    if (wave == 0u) {
        const uint32_t os_stride = (N2 + 31u) >> 5;
        const uint32_t* os_e = (rot_out > 1u) ? (w13_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;
        const uint32_t col4 = lane * 4u;
        uint16_t* dst = mid_bf16_out + static_cast<uint64_t>(pair) * I + row0 + col4;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t g_col = row0 + col4 + i;
            if (g_col < I) {
                float vg = sh.rt.s_g[col4 + i];
                float vu = sh.rt.s_u[col4 + i];
                if (rot_out > 1u) {
                    vg *= fitq_sign_at(os_e, g_col);
                    vu *= fitq_sign_at(os_e, I + g_col);
                }
                dst[i] = fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_het_a8_simt_all(const int8_t* __restrict__ mid_a8,
                                   const float* __restrict__ mid_amax,
                                   const int32_t* __restrict__ mid_suma,
                                   const int32_t* __restrict__ expert_ids,
                                   const uint32_t* __restrict__ w2_slab,
                                   const FitqExpertDesc* __restrict__ descs,
                                   const uint16_t* __restrict__ w2_srow_f16,
                                   const uint32_t* __restrict__ w2_osigns_u32,
                                   uint16_t* __restrict__ y_pair_bf16_out,
                                   uint32_t R,
                                   uint32_t topk,
                                   uint32_t H,
                                   uint32_t I,
                                   uint32_t rot_out) {
    const uint32_t nb   = blockIdx.x;
    const uint32_t pair = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (pair >= R * topk || row0 >= H) return;

    const uint32_t e = static_cast<uint32_t>(expert_ids[pair]);
    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    const bool     valid_w = (row_w < H);

    const uint32_t nt_k  = I >> 4;
    const int32_t  kC256 = kFitqC256Table[ct];

    const int8_t* ar = mid_a8 + static_cast<uint64_t>(pair) * I;
    int32_t acc = 0;

    if (valid_w && nt_k > 0u) {
        const uint32_t ti = row_w >> 4;
        const uint32_t* exp_base = w2_slab + desc.payload_offset_u32;
        switch (ct) {
            case 0u: fitq_moe_w2_dot_ct<0>(ar, exp_base, ti, nt_k, lane, k_half, acc); break;
            case 1u: fitq_moe_w2_dot_ct<1>(ar, exp_base, ti, nt_k, lane, k_half, acc); break;
            case 2u: fitq_moe_w2_dot_ct<2>(ar, exp_base, ti, nt_k, lane, k_half, acc); break;
            case 3u: fitq_moe_w2_dot_ct<3>(ar, exp_base, ti, nt_k, lane, k_half, acc); break;
            case 4u: fitq_moe_w2_dot_ct<4>(ar, exp_base, ti, nt_k, lane, k_half, acc); break;
            case 5u: fitq_moe_w2_dot_ct<5>(ar, exp_base, ti, nt_k, lane, k_half, acc); break;
            case 6u: fitq_moe_w2_dot_ct<6>(ar, exp_base, ti, nt_k, lane, k_half, acc); break;
            default: break;
        }
    }

    __shared__ float s_y[128];
    const int32_t tot = acc + __shfl_xor(acc, 16);
    if (k_half == 0u) {
        const float tok_s = (mid_amax[pair] / 127.0f) * desc.unit * (1.0f / 256.0f);
        const float bias  = static_cast<float>(kC256) * static_cast<float>(mid_suma[pair]);
        const uint16_t* sr_e = w2_srow_f16 + static_cast<uint64_t>(e) * H;
        const float sr = (row_g < H) ? __half2float(__ushort_as_half(sr_e[row_g])) : 0.0f;
        s_y[wave * 16u + n_sub] = valid_w ? ((256.0f * static_cast<float>(tot) - bias) * tok_s * sr) : 0.0f;
    }
    lds_barrier();

    if (wave == 0u) {
        wave32_hadamard_lds_128_strict(s_y, lane, rot_out);
        const uint32_t os_stride = (H + 31u) >> 5;
        const uint32_t* os_e = (rot_out > 1u) ? (w2_osigns_u32 + static_cast<uint64_t>(e) * os_stride) : nullptr;
        const uint32_t col4 = lane * 4u;
        uint16_t* dst = y_pair_bf16_out + static_cast<uint64_t>(pair) * H + row0 + col4;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t g_col = row0 + col4 + i;
            if (g_col < H) {
                float v = s_y[col4 + i];
                if (rot_out > 1u) v *= fitq_sign_at(os_e, g_col);
                dst[i] = f2bf_rne(v);
            }
        }
    }
}

// ============================================================================
// 8. MoE Combine, Prefill Grouping & Serving Helpers
// ============================================================================

__global__ __launch_bounds__(288, 2)
void k_fitq_moe_combine_bf16_vec8(const uint16_t* __restrict__ y_pair,
                                  uint16_t* __restrict__ out_bf16,
                                  uint32_t R,
                                  uint32_t topk,
                                  uint32_t H) {
    const uint32_t r  = blockIdx.y;
    const uint32_t v  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t h8 = H >> 3;
    if (r >= R || v >= h8) return;
    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t base = static_cast<uint64_t>(r) * topk;
    for (uint32_t k = 0u; k < topk; ++k) {
        const uint4 x = reinterpret_cast<const uint4*>(y_pair + (base + k) * H)[v];
        s[0] += bf_lo(x.x); s[1] += bf_hi(x.x);
        s[2] += bf_lo(x.y); s[3] += bf_hi(x.y);
        s[4] += bf_lo(x.z); s[5] += bf_hi(x.z);
        s[6] += bf_lo(x.w); s[7] += bf_hi(x.w);
    }
    uint4 out;
    out.x = static_cast<uint32_t>(f2bf_rne(s[0])) | (static_cast<uint32_t>(f2bf_rne(s[1])) << 16);
    out.y = static_cast<uint32_t>(f2bf_rne(s[2])) | (static_cast<uint32_t>(f2bf_rne(s[3])) << 16);
    out.z = static_cast<uint32_t>(f2bf_rne(s[4])) | (static_cast<uint32_t>(f2bf_rne(s[5])) << 16);
    out.w = static_cast<uint32_t>(f2bf_rne(s[6])) | (static_cast<uint32_t>(f2bf_rne(s[7])) << 16);
    reinterpret_cast<uint4*>(out_bf16 + static_cast<uint64_t>(r) * H)[v] = out;
}

__global__ __launch_bounds__(256, 2)
void k_fitq_moe_combine_bf16(const uint16_t* __restrict__ y_pair,
                             uint16_t* __restrict__ out_bf16,
                             uint32_t R,
                             uint32_t topk,
                             uint32_t H) {
    const uint32_t r = blockIdx.y;
    const uint32_t h = blockIdx.x * 256u + threadIdx.x;
    if (r >= R || h >= H) return;
    float sum = 0.0f;
    const uint64_t base = static_cast<uint64_t>(r) * topk;
    for (uint32_t k = 0u; k < topk; ++k) {
        sum += bf2f(y_pair[(base + k) * H + h]);
    }
    out_bf16[static_cast<uint64_t>(r) * H + h] = f2bf_rne(sum);
}

// Single-block LDS fused group-prep for `E <= 128 && total_pairs <= 256` (`M <= 32`):
// Replaces 4 kernel launches + global atomics with 1 launch (-144 launches/step on VerifyChain, c=8, c=16!).
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_group_prep_small_fused(const int32_t* __restrict__ expert_ids,
                                       int32_t* __restrict__ off,
                                       int32_t* __restrict__ tok_pair_pos,
                                       int32_t* __restrict__ sorted_src_pair,
                                       uint32_t total_pairs,
                                       uint32_t E,
                                       uint32_t ep_lo,
                                       uint32_t ep_hi) {
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_cur[128];
    const uint32_t tid = threadIdx.x;
    if (tid < E) s_cnt[tid] = 0;
    lds_barrier();

    uint32_t my_e = E;
    bool local = false;
    if (tid < total_pairs) {
        my_e  = static_cast<uint32_t>(expert_ids[tid]);
        local = (my_e >= ep_lo && my_e < ep_hi && my_e < E);
        if (local) atomicAdd(&s_cnt[my_e], 1);
    }
    lds_barrier();

    if (tid < 32u) {
        const uint32_t b = tid * 4u;
        const int32_t c0 = (b + 0u < E) ? s_cnt[b + 0u] : 0;
        const int32_t c1 = (b + 1u < E) ? s_cnt[b + 1u] : 0;
        const int32_t c2 = (b + 2u < E) ? s_cnt[b + 2u] : 0;
        const int32_t c3 = (b + 3u < E) ? s_cnt[b + 3u] : 0;
        const int32_t sum4 = c0 + c1 + c2 + c3;
        int32_t scan = sum4;
        #pragma unroll
        for (uint32_t shf = 1u; shf < 32u; shf <<= 1) {
            const int32_t v = __shfl_up(scan, static_cast<int>(shf));
            if (tid >= shf) scan += v;
        }
        const int32_t base = scan - sum4;
        if (b + 0u < E) { s_cur[b + 0u] = base;                off[b + 0u] = base; }
        if (b + 1u < E) { s_cur[b + 1u] = base + c0;           off[b + 1u] = base + c0; }
        if (b + 2u < E) { s_cur[b + 2u] = base + c0 + c1;      off[b + 2u] = base + c0 + c1; }
        if (b + 3u < E) { s_cur[b + 3u] = base + c0 + c1 + c2; off[b + 3u] = base + c0 + c1 + c2; }
        if (tid == 31u) { off[E] = scan; }
    }
    lds_barrier();

    if (tid < total_pairs) {
        if (local) {
            const int32_t dst = atomicAdd(&s_cur[my_e], 1);
            tok_pair_pos[tid]    = dst;
            sorted_src_pair[dst] = static_cast<int32_t>(tid);
        } else {
            tok_pair_pos[tid] = -1;
        }
    }
}

// P17 W4 `MAGNETO_FITQ_MOE_PREP_E256_P17`: single-block, ATOMIC-FREE, DETERMINISTIC group-prep for `E == 256` (`ep_lo == 0`,
// `hi == 256`) and `total_pairs <= 512`: ONE launch replaces `zero_counts + count_experts + prefix_sum_off + assign_sorted`
// (and, with `kBuildTiles`, the following `k_fitq_moe_build_tiles`). Thread `e = threadIdx.x` owns expert `e`:
//   1. `expert_ids` -> LDS (2 pairs / thread; ids >= 256 as uint32 (incl. negatives) are non-local: `tok_pair_pos = -1`).
//   2. thread `e` counts its matches (broadcast `uint4` LDS reads) -> `cnt`; block exclusive scan => `off[0..256]`.
//   3. thread `e` walks the pairs in ASCENDING `p` and assigns `pos = off[e] + k++` => within one expert the order is
//      ascending `p` (the atomic baseline's order is arrival-dependent; every consumer is order-agnostic inside an expert).
//   4. `kBuildTiles`: `nt = ceil(cnt / tile_bm)`, second exclusive scan, `tile_desc[base + j] = (e << 16) | (j * tile_bm)` and
//      `num_tiles` (tile_ws + 0 / tile_ws + 256 B) bit-for-bit identical to `k_fitq_moe_build_tiles`.
// Exactly ONE `lds_barrier()` after the staging and ONE after the wave sums (both block-uniform; zero `__syncthreads()`).
template <bool kBuildTiles>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_group_prep_e256_fused(const int32_t* __restrict__ expert_ids,
                                      int32_t* __restrict__ off,
                                      int32_t* __restrict__ tok_pair_pos,
                                      int32_t* __restrict__ sorted_src_pair,
                                      uint8_t* __restrict__ tile_ws,
                                      uint32_t total_pairs,
                                      uint32_t tile_bm) {
    __shared__ uint32_t s_ids[512] __attribute__((aligned(16)));
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_wsum_t[8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    (void)tile_ws;
    (void)tile_bm;
    (void)s_wsum_t;

    #pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t p = tid + h * 256u;
        uint32_t id = 0xFFFFFFFFu; // sentinel: never equals an expert id in [0, 256)
        if (p < total_pairs) {
            id = static_cast<uint32_t>(expert_ids[p]);
            if (id >= 256u) {
                tok_pair_pos[p] = -1;
                id = 0xFFFFFFFFu;
            }
        }
        s_ids[p] = id;
    }
    lds_barrier();

    const uint4*   s_ids4 = reinterpret_cast<const uint4*>(s_ids);
    const uint32_t n4     = (total_pairs + 3u) >> 2; // pairs `[total_pairs, 4 * n4)` hold the sentinel
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < n4; ++i) {
        const uint4 v = s_ids4[i];
        cnt += static_cast<uint32_t>(v.x == tid) + static_cast<uint32_t>(v.y == tid) +
               static_cast<uint32_t>(v.z == tid) + static_cast<uint32_t>(v.w == tid);
    }

    // Intra-wave inclusive scans (counts, and tiles when requested), wave totals -> LDS, ONE barrier.
    uint32_t incl = cnt;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
        const uint32_t t = __shfl_up(incl, static_cast<int>(d), 32);
        if (lane >= d) incl += t;
    }
    uint32_t nt     = 0u;
    uint32_t incl_t = 0u;
    if constexpr (kBuildTiles) {
        nt     = (cnt + tile_bm - 1u) / tile_bm;
        incl_t = nt;
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1) {
            const uint32_t t = __shfl_up(incl_t, static_cast<int>(d), 32);
            if (lane >= d) incl_t += t;
        }
    }
    if (lane == 31u) {
        s_wsum[wave] = incl;
        if constexpr (kBuildTiles) s_wsum_t[wave] = incl_t;
    }
    lds_barrier();

    uint32_t wbase = 0u, total = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t t = s_wsum[w];
        if (w < wave) wbase += t;
        total += t;
    }
    const uint32_t excl = wbase + (incl - cnt);
    off[tid] = static_cast<int32_t>(excl);
    if (tid == 255u) off[256] = static_cast<int32_t>(total);

    // Ascending-`p` assignment inside expert `tid`.
    uint32_t pos = excl;
    for (uint32_t i = 0u; i < n4; ++i) {
        const uint4 v = s_ids4[i];
        if (v.x == tid) { tok_pair_pos[4u * i + 0u] = static_cast<int32_t>(pos); sorted_src_pair[pos] = static_cast<int32_t>(4u * i + 0u); ++pos; }
        if (v.y == tid) { tok_pair_pos[4u * i + 1u] = static_cast<int32_t>(pos); sorted_src_pair[pos] = static_cast<int32_t>(4u * i + 1u); ++pos; }
        if (v.z == tid) { tok_pair_pos[4u * i + 2u] = static_cast<int32_t>(pos); sorted_src_pair[pos] = static_cast<int32_t>(4u * i + 2u); ++pos; }
        if (v.w == tid) { tok_pair_pos[4u * i + 3u] = static_cast<int32_t>(pos); sorted_src_pair[pos] = static_cast<int32_t>(4u * i + 3u); ++pos; }
    }

    if constexpr (kBuildTiles) {
        uint32_t tbase = 0u, ttotal = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t t = s_wsum_t[w];
            if (w < wave) tbase += t;
            ttotal += t;
        }
        tbase += incl_t - nt;
        uint32_t* num_tiles_u32 = reinterpret_cast<uint32_t*>(tile_ws);
        uint32_t* tile_desc_u32 = reinterpret_cast<uint32_t*>(tile_ws + 256u);
        for (uint32_t j = 0u; j < nt; ++j) {
            tile_desc_u32[tbase + j] = (tid << 16) | (j * tile_bm);
        }
        if (tid == 0u) *num_tiles_u32 = ttotal;
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_moe_zero_counts(int32_t* __restrict__ counts, uint32_t E) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < E) counts[i] = 0;
}

__global__ __launch_bounds__(256, 2)
void k_fitq_moe_count_experts(const int32_t* __restrict__ expert_ids,
                              int32_t* __restrict__ counts,
                              uint32_t total_pairs,
                              uint32_t E,
                              uint32_t ep_lo,
                              uint32_t ep_hi) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < total_pairs) {
        const uint32_t e = static_cast<uint32_t>(expert_ids[i]);
        if (e >= ep_lo && e < ep_hi && e < E) atomicAdd(&counts[e], 1);
    }
}

// Single-block 256-thread exact exclusive scan over ANY E (one pass per 256-expert chunk, carried total):
// wave32 `__shfl_up` inclusive scan -> 8 wave totals in LDS (`lds_barrier()`, g_inv=0) -> per-thread exclusive
// offset. Writes off[e] = counts[e] = exclusive prefix (cursor reset for the scatter pass) and off[E] = total.
// Integer adds => bit-identical to the serial loop for every E (E <= 256 is a single pass).
__global__ __launch_bounds__(256, 1)
void k_fitq_moe_prefix_sum_off(int32_t* __restrict__ counts,
                               int32_t* __restrict__ off,
                               uint32_t E) {
    __shared__ int32_t s_wsum[8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    int32_t carry = 0;
    for (uint32_t base = 0u; base < E; base += 256u) {
        const uint32_t e = base + tid;
        const int32_t  c = (e < E) ? counts[e] : 0;
        int32_t scan = c;
        #pragma unroll
        for (uint32_t shf = 1u; shf < 32u; shf <<= 1) {
            const int32_t v = __shfl_up(scan, static_cast<int>(shf));
            if (lane >= shf) scan += v;
        }
        if (lane == 31u) s_wsum[wave] = scan;
        lds_barrier();

        int32_t wbase = 0;
        int32_t total = 0;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const int32_t t = s_wsum[w];
            if (w < wave) wbase += t;
            total += t;
        }
        if (e < E) {
            const int32_t excl = carry + wbase + (scan - c);
            off[e]    = excl;
            counts[e] = excl;
        }
        carry += total;
        lds_barrier(); // every wave has read s_wsum before the next chunk overwrites it
    }
    if (tid == 0u) off[E] = carry;
}

__global__ __launch_bounds__(256, 2)
void k_fitq_moe_assign_sorted(const int32_t* __restrict__ expert_ids,
                              int32_t* __restrict__ cursors,
                              int32_t* __restrict__ tok_pair_pos,
                              int32_t* __restrict__ sorted_src_pair,
                              uint32_t total_pairs,
                              uint32_t E,
                              uint32_t ep_lo,
                              uint32_t ep_hi) {
    const uint32_t p = blockIdx.x * 256u + threadIdx.x;
    if (p < total_pairs) {
        const uint32_t e = static_cast<uint32_t>(expert_ids[p]);
        if (e >= ep_lo && e < ep_hi && e < E) {
            const int32_t dst = atomicAdd(&cursors[e], 1);
            tok_pair_pos[p]      = dst;
            sorted_src_pair[dst] = static_cast<int32_t>(p);
        } else {
            tok_pair_pos[p] = -1;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_moe_gather_a8(const int8_t* __restrict__ a_i8,
                          const float* __restrict__ amax_f32,
                          const int32_t* __restrict__ suma_i32,
                          const float* __restrict__ expert_wts,
                          const int32_t* __restrict__ sorted_src_pair,
                          int8_t* __restrict__ a_sorted,
                          float* __restrict__ amax_sorted,
                          int32_t* __restrict__ suma_sorted,
                          float* __restrict__ wts_sorted,
                          uint32_t total_pairs,
                          uint32_t topk,
                          uint32_t H,
                          const int32_t* __restrict__ active_pairs_ptr) {
    const uint32_t dst = blockIdx.x;
    if (dst >= total_pairs) return;
    if (active_pairs_ptr != nullptr && dst >= static_cast<uint32_t>(*active_pairs_ptr)) return;
    const uint32_t src_p = static_cast<uint32_t>(sorted_src_pair[dst]);
    const uint32_t r     = src_p / topk;
    if (threadIdx.x == 0u) {
        amax_sorted[dst] = amax_f32[r];
        suma_sorted[dst] = suma_i32[r];
        wts_sorted[dst]  = expert_wts[src_p];
    }
    const uint4* src4 = reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(r) * H);
    uint4*       dst4 = reinterpret_cast<uint4*>(a_sorted + static_cast<uint64_t>(dst) * H);
    const uint32_t n4 = H >> 4;
    for (uint32_t i = threadIdx.x; i < n4; i += 256u) {
        dst4[i] = src4[i];
    }
}

__global__ __launch_bounds__(288, 2)
void k_fitq_moe_scatter_combine_bf16_vec8(const uint16_t* __restrict__ y_pair,
                                          const int32_t* __restrict__ tok_pair_pos,
                                          void* __restrict__ out_ptr,
                                          uint32_t R,
                                          uint32_t topk,
                                          uint32_t H,
                                          bool out_is_f32) {
    const uint32_t r  = blockIdx.y;
    const uint32_t v  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t h8 = H >> 3;
    if (r >= R) return;

    __shared__ int32_t s_pos[16];
    if (threadIdx.x < topk) {
        s_pos[threadIdx.x] = tok_pair_pos[static_cast<uint64_t>(r) * topk + threadIdx.x];
    }
    lds_barrier();
    if (v >= h8) return;

    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = 0u; k < topk; ++k) {
        const int32_t pos = s_pos[k];
        if (pos < 0) continue;
        const uint4 x = reinterpret_cast<const uint4*>(y_pair + static_cast<uint64_t>(pos) * H)[v];
        s[0] += bf_lo(x.x); s[1] += bf_hi(x.x);
        s[2] += bf_lo(x.y); s[3] += bf_hi(x.y);
        s[4] += bf_lo(x.z); s[5] += bf_hi(x.z);
        s[6] += bf_lo(x.w); s[7] += bf_hi(x.w);
    }
    if (out_is_f32) {
        float* dst_f = static_cast<float*>(out_ptr) + static_cast<uint64_t>(r) * H + static_cast<uint64_t>(v) * 8u;
        reinterpret_cast<float4*>(dst_f)[0] = make_float4(s[0], s[1], s[2], s[3]);
        reinterpret_cast<float4*>(dst_f)[1] = make_float4(s[4], s[5], s[6], s[7]);
    } else {
        uint4 out;
        out.x = static_cast<uint32_t>(f2bf_rne(s[0])) | (static_cast<uint32_t>(f2bf_rne(s[1])) << 16);
        out.y = static_cast<uint32_t>(f2bf_rne(s[2])) | (static_cast<uint32_t>(f2bf_rne(s[3])) << 16);
        out.z = static_cast<uint32_t>(f2bf_rne(s[4])) | (static_cast<uint32_t>(f2bf_rne(s[5])) << 16);
        out.w = static_cast<uint32_t>(f2bf_rne(s[6])) | (static_cast<uint32_t>(f2bf_rne(s[7])) << 16);
        reinterpret_cast<uint4*>(static_cast<uint16_t*>(out_ptr) + static_cast<uint64_t>(r) * H)[v] = out;
    }
}

// P23 `MAGNETO_FITQ_PF_P23` (`topk == 8`): same math as `k_fitq_moe_scatter_combine_bf16_vec8` but all 8 pair rows are
// loaded BEFORE the first add (8 x 16 B in flight per thread instead of 1 per loop trip), with NO LDS / barrier: the
// 8 positions are block-uniform (`r = blockIdx.y`) scalar loads. The FP32 sums are still `s += bf16` in slot order
// k = 0..7 skipping `pos < 0` => bit-identical. Slots with `pos < 0` load a valid row of the SAME token (`any`, never
// summed); if no slot is valid the row is all-zero exactly like the reference (no load at all).
__global__ __launch_bounds__(288, 2)
void k_fitq_moe_scatter_combine_bf16_vec8_k8(const uint16_t* __restrict__ y_pair,
                                             const int32_t* __restrict__ tok_pair_pos,
                                             void* __restrict__ out_ptr,
                                             uint32_t R,
                                             uint32_t H,
                                             bool out_is_f32) {
    constexpr uint32_t kTopk = 8u;
    const uint32_t r  = blockIdx.y;
    const uint32_t v  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t h8 = H >> 3;
    if (r >= R || v >= h8) return;

    int32_t pos[kTopk];
    #pragma unroll
    for (uint32_t k = 0u; k < kTopk; ++k) pos[k] = tok_pair_pos[static_cast<uint64_t>(r) * kTopk + k];
    int32_t any = -1;
    #pragma unroll
    for (uint32_t k = 0u; k < kTopk; ++k) any = (any < 0) ? pos[k] : any;

    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (any >= 0) { // block-uniform
        uint4 x[kTopk];
        #pragma unroll
        for (uint32_t k = 0u; k < kTopk; ++k) {
            const uint32_t pk = static_cast<uint32_t>(pos[k] >= 0 ? pos[k] : any);
            x[k] = reinterpret_cast<const uint4*>(y_pair + static_cast<uint64_t>(pk) * H)[v];
        }
        #pragma unroll
        for (uint32_t k = 0u; k < kTopk; ++k) {
            if (pos[k] >= 0) {
                s[0] += bf_lo(x[k].x); s[1] += bf_hi(x[k].x);
                s[2] += bf_lo(x[k].y); s[3] += bf_hi(x[k].y);
                s[4] += bf_lo(x[k].z); s[5] += bf_hi(x[k].z);
                s[6] += bf_lo(x[k].w); s[7] += bf_hi(x[k].w);
            }
        }
    }
    if (out_is_f32) {
        float* dst_f = static_cast<float*>(out_ptr) + static_cast<uint64_t>(r) * H + static_cast<uint64_t>(v) * 8u;
        reinterpret_cast<float4*>(dst_f)[0] = make_float4(s[0], s[1], s[2], s[3]);
        reinterpret_cast<float4*>(dst_f)[1] = make_float4(s[4], s[5], s[6], s[7]);
    } else {
        uint4 out;
        out.x = static_cast<uint32_t>(f2bf_rne(s[0])) | (static_cast<uint32_t>(f2bf_rne(s[1])) << 16);
        out.y = static_cast<uint32_t>(f2bf_rne(s[2])) | (static_cast<uint32_t>(f2bf_rne(s[3])) << 16);
        out.z = static_cast<uint32_t>(f2bf_rne(s[4])) | (static_cast<uint32_t>(f2bf_rne(s[5])) << 16);
        out.w = static_cast<uint32_t>(f2bf_rne(s[6])) | (static_cast<uint32_t>(f2bf_rne(s[7])) << 16);
        reinterpret_cast<uint4*>(static_cast<uint16_t*>(out_ptr) + static_cast<uint64_t>(r) * H)[v] = out;
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_moe_scatter_combine_bf16(const uint16_t* __restrict__ y_pair,
                                     const int32_t* __restrict__ tok_pair_pos,
                                     void* __restrict__ out_ptr,
                                     uint32_t R,
                                     uint32_t topk,
                                     uint32_t H,
                                     bool out_is_f32) {
    const uint32_t r = blockIdx.y;
    const uint32_t h = blockIdx.x * 256u + threadIdx.x;
    if (r >= R || h >= H) return;
    float sum = 0.0f;
    const uint64_t base = static_cast<uint64_t>(r) * topk;
    for (uint32_t k = 0u; k < topk; ++k) {
        const int32_t pos = tok_pair_pos[base + k];
        if (pos >= 0) {
            sum += bf2f(y_pair[static_cast<uint64_t>(pos) * H + h]);
        }
    }
    const uint64_t idx = static_cast<uint64_t>(r) * H + h;
    if (out_is_f32) {
        static_cast<float*>(out_ptr)[idx] = sum;
    } else {
        static_cast<uint16_t*>(out_ptr)[idx] = f2bf_rne(sum);
    }
}

// P24 Lever 4A (`MAGNETO_FITQ_SHARED_FUSE_P24`): Fused routed scatter-combine + BF16 `shared_down_combine` (`T <= 16`).
// Each wave owns 2 adjacent output columns `(n0, n1)`, caching `down_w[n0..n1, 0..Is)` ONCE in registers across all `T`
// tokens (100% weight reuse identical to `k_shared_down_combine_x`), overlapping parallel `y_pair` loads with `bf_dot8`,
// accumulating `rt` in exact ascending slot order `k = 0..topk-1`, and writing `sh_out = rt + sg[t] * a` directly
// (eliminating the `shared_down_combine` launch AND the `rt` HBM roundtrip; 0-bit-diff vs separate path & `T=1`).
template <bool kOutBf16, uint32_t kShNJ>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_scatter_combine_shared_bf16(const uint16_t* __restrict__ y_pair,
                                            const int32_t* __restrict__ tok_pair_pos,
                                            uint32_t R,
                                            uint32_t topk,
                                            uint32_t H,
                                            FitqSimtSharedDownArgs sh) {
    const uint32_t blk_n0 = blockIdx.x * 16u;
    if (blk_n0 >= H) return; // block-uniform before any barrier

    __shared__ int32_t s_pos[16u * 16u]; // 1 KiB (used when topk <= 16)
    __shared__ float   s_sg[16u];        // 64 B

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid < R) s_sg[tid] = sh.sg[tid];
    if (topk <= 16u) {
        const uint32_t total_pos = R * topk;
        for (uint32_t i = tid; i < total_pos; i += 256u) {
            s_pos[i] = tok_pair_pos[i];
        }
    }
    lds_barrier();

    const uint32_t n0 = blk_n0 + wave * 2u;
    if (n0 >= H) return; // wave-uniform, no barriers below

    const bool     has_n1 = (n0 + 1u) < H;
    const uint32_t nch    = sh.Is >> 3;
    const uint64_t base0  = static_cast<uint64_t>(n0) * sh.Is;
    const bool     y_a4   = ((reinterpret_cast<uintptr_t>(y_pair) & 3u) == 0u) && ((H & 1u) == 0u);

    uint4 w0[kShNJ];
    uint4 w1[kShNJ];
    #pragma unroll
    for (uint32_t j = 0u; j < kShNJ; ++j) {
        const uint32_t ci = j * 32u + lane;
        w0[j] = make_uint4(0u, 0u, 0u, 0u);
        w1[j] = make_uint4(0u, 0u, 0u, 0u);
        if (ci < nch) {
            w0[j] = *reinterpret_cast<const uint4*>(sh.down_w + base0 + ci * 8u);
            if (has_n1) w1[j] = *reinterpret_cast<const uint4*>(sh.down_w + base0 + static_cast<uint64_t>(sh.Is) + ci * 8u);
        }
    }

    for (uint32_t t = 0u; t < R; ++t) {
        // Issue parallel routed `y_pair` loads across lanes `0..topk-1` BEFORE `bf_dot8` to hide HBM latency.
        int32_t pk  = -1;
        float   yp0 = 0.0f;
        float   yp1 = 0.0f;
        if (topk <= 16u && lane < topk) {
            pk = s_pos[t * topk + lane];
            if (pk >= 0) {
                const uint16_t* yrow = y_pair + static_cast<uint64_t>(pk) * H + n0;
                if (has_n1 && y_a4) {
                    const uint32_t packed = *reinterpret_cast<const uint32_t*>(yrow);
                    yp0 = bf_lo(packed);
                    yp1 = bf_hi(packed);
                } else {
                    yp0 = bf2f(yrow[0]);
                    if (has_n1) yp1 = bf2f(yrow[1]);
                }
            }
        }

        const uint16_t* mr = sh.mid + static_cast<uint64_t>(t) * sh.Is;
        float a0 = 0.0f;
        float a1 = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < kShNJ; ++j) {
            const uint32_t ci = j * 32u + lane;
            if (ci < nch) {
                const uint4 mv = *reinterpret_cast<const uint4*>(mr + ci * 8u);
                a0 += bf_dot8(w0[j], mv);
                if (has_n1) a1 += bf_dot8(w1[j], mv);
            }
        }
        a0 = wave32_sum(a0);
        a1 = wave32_sum(a1);

        // Exact ascending `k = 0..topk-1` FP32 routed sum (skipping `pos < 0` identically to scatter_combine_bf16).
        float rt0 = 0.0f;
        float rt1 = 0.0f;
        if (topk <= 16u) {
            const uint32_t valid_mask = static_cast<uint32_t>(__ballot((pk >= 0) ? 1 : 0));
            for (uint32_t k = 0u; k < topk; ++k) {
                const float v0 = __shfl(yp0, static_cast<int>(k));
                const float v1 = __shfl(yp1, static_cast<int>(k));
                if ((valid_mask >> k) & 1u) {
                    rt0 += v0;
                    rt1 += v1;
                }
            }
        } else if (lane == 0u) {
            const uint64_t pbase = static_cast<uint64_t>(t) * topk;
            for (uint32_t k = 0u; k < topk; ++k) {
                const int32_t pos = tok_pair_pos[pbase + k];
                if (pos >= 0) {
                    const uint16_t* yrow = y_pair + static_cast<uint64_t>(pos) * H + n0;
                    rt0 += bf2f(yrow[0]);
                    if (has_n1) rt1 += bf2f(yrow[1]);
                }
            }
        }

        if (lane == 0u) {
            const uint64_t o   = static_cast<uint64_t>(t) * H + n0;
            const float    sgt = s_sg[t];
            const float    v0  = rt0 + sgt * a0;
            if constexpr (kOutBf16) static_cast<uint16_t*>(sh.sh_out)[o] = f2bf_rne(v0);
            else                    static_cast<float*>(sh.sh_out)[o]    = v0;
            if (has_n1) {
                const float v1 = rt1 + sgt * a1;
                if constexpr (kOutBf16) static_cast<uint16_t*>(sh.sh_out)[o + 1u] = f2bf_rne(v1);
                else                    static_cast<float*>(sh.sh_out)[o + 1u]    = v1;
            }
        }
    }
}

// P25 (`MAGNETO_FITQ_DENSE_BM16_P25`): Decoupled two-phase fused scatter-combine + BF16 `shared_down_combine` (`R <= 16`,
// `topk <= 16`). Phase 1 computes `down_w` GEMV per `(t, col)` into padded `s_sh[16][17]`; Phase 2 assigns all
// `16 x 16` `(t = tid >> 4, col = tid & 15)` elements concurrently with 16-lane coalesced `y_pair` loads (8 in flight
// when `kTopk8`), exact ascending `k = 0..topk-1` sum, and 16-lane coalesced stores (zero `__shfl` broadcasts, 0-bit-diff).
template <bool kOutBf16, uint32_t kShNJ, bool kTopk8>
__global__ __launch_bounds__(256, 3)
void k_fitq_moe_scatter_combine_shared_bf16_p25(const uint16_t* __restrict__ y_pair,
                                                const int32_t* __restrict__ tok_pair_pos,
                                                uint32_t R,
                                                uint32_t topk,
                                                uint32_t H,
                                                FitqSimtSharedDownArgs sh) {
    const uint32_t blk_n0 = blockIdx.x * 16u;
    if (blk_n0 >= H) return; // block-uniform before any barrier

    __shared__ int32_t s_pos[16u * 16u];
    __shared__ float   s_sg[16u];
    __shared__ float   s_sh[16u][17u]; // +1 padding eliminates LDS bank conflicts on col writes/reads

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid < R) s_sg[tid] = sh.sg[tid];
    const uint32_t eff_topk  = kTopk8 ? 8u : topk;
    const uint32_t total_pos = R * eff_topk;
    for (uint32_t i = tid; i < total_pos; i += 256u) {
        s_pos[i] = tok_pair_pos[i];
    }
    lds_barrier();

    // Phase 1: shared_down GEMV (waves 0..7 -> 2 columns each). No wave returns before the second barrier.
    const uint32_t n0 = blk_n0 + wave * 2u;
    if (n0 < H) {
        const bool     has_n1 = (n0 + 1u) < H;
        const uint32_t nch    = sh.Is >> 3;
        const uint64_t base0  = static_cast<uint64_t>(n0) * sh.Is;

        uint4 w0[kShNJ];
        uint4 w1[kShNJ];
        #pragma unroll
        for (uint32_t j = 0u; j < kShNJ; ++j) {
            const uint32_t ci = j * 32u + lane;
            w0[j] = make_uint4(0u, 0u, 0u, 0u);
            w1[j] = make_uint4(0u, 0u, 0u, 0u);
            if (ci < nch) {
                w0[j] = *reinterpret_cast<const uint4*>(sh.down_w + base0 + ci * 8u);
                if (has_n1) w1[j] = *reinterpret_cast<const uint4*>(sh.down_w + base0 + static_cast<uint64_t>(sh.Is) + ci * 8u);
            }
        }

        for (uint32_t t = 0u; t < R; ++t) {
            const uint16_t* mr = sh.mid + static_cast<uint64_t>(t) * sh.Is;
            float a0 = 0.0f;
            float a1 = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < kShNJ; ++j) {
                const uint32_t ci = j * 32u + lane;
                if (ci < nch) {
                    const uint4 mv = *reinterpret_cast<const uint4*>(mr + ci * 8u);
                    a0 += bf_dot8(w0[j], mv);
                    if (has_n1) a1 += bf_dot8(w1[j], mv);
                }
            }
            a0 = wave32_sum(a0);
            a1 = wave32_sum(a1);
            if (lane == 0u) {
                s_sh[t][wave * 2u] = a0;
                if (has_n1) s_sh[t][wave * 2u + 1u] = a1;
            }
        }
    }
    lds_barrier();

    // Phase 2: all (t, col) pairs in parallel with 16-lane coalesced HBM loads and stores.
    const uint32_t t     = tid >> 4;
    const uint32_t col   = tid & 15u;
    const uint32_t g_col = blk_n0 + col;
    if (t < R && g_col < H) {
        float rt = 0.0f;
        if constexpr (kTopk8) {
            const uint32_t base = t * 8u;
            int32_t pk[8];
            float   yv[8];
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                pk[k] = s_pos[base + k];
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                yv[k] = (pk[k] >= 0) ? bf2f(y_pair[static_cast<uint64_t>(pk[k]) * H + g_col]) : 0.0f;
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                if (pk[k] >= 0) rt += yv[k];
            }
        } else {
            const uint32_t base = t * topk;
            for (uint32_t k = 0u; k < topk; ++k) {
                const int32_t pk = s_pos[base + k];
                if (pk >= 0) rt += bf2f(y_pair[static_cast<uint64_t>(pk) * H + g_col]);
            }
        }
        const float    v = rt + s_sg[t] * s_sh[t][col];
        const uint64_t o = static_cast<uint64_t>(t) * H + g_col;
        if constexpr (kOutBf16) static_cast<uint16_t*>(sh.sh_out)[o] = f2bf_rne(v);
        else                    static_cast<float*>(sh.sh_out)[o]    = v;
    }
}

// P33 (`MAGNETO_FITQ_MOE_COMB_P33`): fused routed scatter-combine + BF16 `shared_down_combine` for `R <= 16`, `H == 2048`,
// `topk == 8`, `Is <= 256` (`Is % 8 == 0`, one 8-wide chunk per lane, `nch = Is / 8 <= 32`), 0-bit-diff vs
// `k_fitq_moe_scatter_combine_shared_bf16` / `_p25` (same per-element `bf_dot8` + `wave32_sum` lane partition, same ascending
// `k = 0..7` routed sum skipping `pos < 0`, same `rt + sg * a` + `f2bf_rne`; every output row depends only on token `t`'s own
// pairs => `rows_exact`). Differences vs P25 are scheduling only:
//   (1) the routed `tok_pair_pos` (global, 16-lane broadcast) + `y_pair` gather (8 independent coalesced 4-byte loads per
//       thread = 2 adjacent columns) are issued BEFORE the `down_w` / `mid` loads and the GEMV, so their HBM latency hides
//       behind phase 1;
//   (2) `down_w` rows are loaded ONCE per wave into registers (2 columns / wave) and reused across all `R` tokens, whose `mid`
//       rows are loaded 8 at a time and reduced as 8 independent `wave32_sum` chains (ILP instead of a serial per-token chain);
//   (3) 128 phase-2 threads each own 2 adjacent columns of one token (4-byte `y_pair` loads, 4 / 8-byte output stores).
// ONE `lds_barrier()` (LDS-only), every early exit precedes it block-uniformly, zero atomics, `y_pair` / `down_w` read-only.
template <bool kOutBf16>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_scatter_combine_shared_bf16_p33(const uint16_t* __restrict__ y_pair,
                                                const int32_t* __restrict__ tok_pair_pos,
                                                uint32_t R,
                                                uint32_t H,
                                                FitqSimtSharedDownArgs sh) {
    const uint32_t blk_n0 = blockIdx.x * 16u;
    if (blk_n0 >= H) return; // block-uniform before any barrier

    __shared__ float s_sh[16u][17u]; // +1 padding: conflict-free column writes / reads
    __shared__ float s_sg[16u];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    // (1) Routed gather prefetch (phase-2 mapping: thread = (token t2, column pair c2)).
    const uint32_t t2   = tid >> 3;
    const uint32_t c2   = (tid & 7u) << 1;
    const bool     act2 = (tid < 128u) && (t2 < R);
    int32_t  pk[8];
    uint32_t yv[8];
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        pk[k] = -1;
        yv[k] = 0u;
    }
    if (act2) {
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) pk[k] = tok_pair_pos[t2 * 8u + k];
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (pk[k] >= 0) {
                yv[k] = *reinterpret_cast<const uint32_t*>(y_pair + static_cast<uint64_t>(pk[k]) * H + blk_n0 + c2);
            }
        }
    }
    if (tid < R) s_sg[tid] = sh.sg[tid];

    // (2) Phase 1: shared_down GEMV, waves 0..7 x 2 columns, `down_w` cached in registers across all tokens.
    {
        const uint32_t n0   = blk_n0 + wave * 2u; // < H (blk_n0 + 15 < H since H % 16 == 0)
        const uint32_t nch  = sh.Is >> 3;
        const bool     lact = lane < nch;
        uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1 = make_uint4(0u, 0u, 0u, 0u);
        if (lact) {
            const uint64_t base0 = static_cast<uint64_t>(n0) * sh.Is;
            w0 = *reinterpret_cast<const uint4*>(sh.down_w + base0 + lane * 8u);
            w1 = *reinterpret_cast<const uint4*>(sh.down_w + base0 + static_cast<uint64_t>(sh.Is) + lane * 8u);
        }
        for (uint32_t tb = 0u; tb < R; tb += 8u) { // wave-uniform
            uint4 mv[8];
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                mv[i] = make_uint4(0u, 0u, 0u, 0u);
                if (lact && (tb + i) < R) {
                    mv[i] = *reinterpret_cast<const uint4*>(sh.mid + static_cast<uint64_t>(tb + i) * sh.Is + lane * 8u);
                }
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                float a0 = 0.0f;
                float a1 = 0.0f;
                if (lact) {
                    a0 += bf_dot8(w0, mv[i]);
                    a1 += bf_dot8(w1, mv[i]);
                }
                a0 = wave32_sum(a0);
                a1 = wave32_sum(a1);
                if (lane == 0u && (tb + i) < R) {
                    s_sh[tb + i][wave * 2u]      = a0;
                    s_sh[tb + i][wave * 2u + 1u] = a1;
                }
            }
        }
    }
    lds_barrier();

    // (3) Phase 2: exact ascending-slot routed sum + `rt + sg * a`.
    if (act2) {
        float rt0 = 0.0f;
        float rt1 = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (pk[k] >= 0) {
                rt0 += bf_lo(yv[k]);
                rt1 += bf_hi(yv[k]);
            }
        }
        const float    sgt = s_sg[t2];
        const float    v0  = rt0 + sgt * s_sh[t2][c2];
        const float    v1  = rt1 + sgt * s_sh[t2][c2 + 1u];
        const uint64_t o   = static_cast<uint64_t>(t2) * H + blk_n0 + c2;
        if constexpr (kOutBf16) {
            *reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(sh.sh_out) + o) =
                static_cast<uint32_t>(f2bf_rne(v0)) | (static_cast<uint32_t>(f2bf_rne(v1)) << 16);
        } else {
            *reinterpret_cast<float2*>(static_cast<float*>(sh.sh_out) + o) = make_float2(v0, v1);
        }
    }
}

// P30W2 (`MAGNETO_FITQ_MOE_W2_ATOMIC_SH_P30W2`): BF16 shared-down SEED for the atomic `w2` (`R <= 16`). Phase 1 is
// verbatim `k_fitq_moe_scatter_combine_shared_bf16_p25` (waves 0..7 x 2 columns, `down_w` rows cached in registers,
// `bf_dot8` + `wave32_sum`); phase 2 writes `dst_f32[t, col] = sg[t] * shared_down[t, col]` with 16-lane coalesced PLAIN
// stores (the exact product the legacy combine adds to its routed sum). The routed `w2` then `atomicAdd`s onto it, so no
// `y_pair` / `tok_pair_pos` is read here. ONE barrier; block-uniform exit only before it; zero atomics / fences.
template <uint32_t kShNJ>
__global__ __launch_bounds__(256, 3)
void k_fitq_moe_shared_down_seed_p30w2(uint32_t R,
                                       uint32_t H,
                                       FitqSimtSharedDownArgs sh,
                                       float* __restrict__ dst_f32) {
    const uint32_t blk_n0 = blockIdx.x * 16u;
    if (blk_n0 >= H) return; // block-uniform before any barrier

    __shared__ float s_sg[16u];
    __shared__ float s_sh[16u][17u]; // +1 padding: conflict-free column writes / reads

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid < R) s_sg[tid] = sh.sg[tid];

    const uint32_t n0 = blk_n0 + wave * 2u;
    if (n0 < H) { // wave-uniform; no barrier inside
        const bool     has_n1 = (n0 + 1u) < H;
        const uint32_t nch    = sh.Is >> 3;
        const uint64_t base0  = static_cast<uint64_t>(n0) * sh.Is;

        uint4 w0[kShNJ];
        uint4 w1[kShNJ];
        #pragma unroll
        for (uint32_t j = 0u; j < kShNJ; ++j) {
            const uint32_t ci = j * 32u + lane;
            w0[j] = make_uint4(0u, 0u, 0u, 0u);
            w1[j] = make_uint4(0u, 0u, 0u, 0u);
            if (ci < nch) {
                w0[j] = *reinterpret_cast<const uint4*>(sh.down_w + base0 + ci * 8u);
                if (has_n1) w1[j] = *reinterpret_cast<const uint4*>(sh.down_w + base0 + static_cast<uint64_t>(sh.Is) + ci * 8u);
            }
        }

        for (uint32_t t = 0u; t < R; ++t) {
            const uint16_t* mr = sh.mid + static_cast<uint64_t>(t) * sh.Is;
            float a0 = 0.0f;
            float a1 = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < kShNJ; ++j) {
                const uint32_t ci = j * 32u + lane;
                if (ci < nch) {
                    const uint4 mv = *reinterpret_cast<const uint4*>(mr + ci * 8u);
                    a0 += bf_dot8(w0[j], mv);
                    if (has_n1) a1 += bf_dot8(w1[j], mv);
                }
            }
            a0 = wave32_sum(a0);
            a1 = wave32_sum(a1);
            if (lane == 0u) {
                s_sh[t][wave * 2u] = a0;
                if (has_n1) s_sh[t][wave * 2u + 1u] = a1;
            }
        }
    }
    lds_barrier();

    const uint32_t t     = tid >> 4;
    const uint32_t col   = tid & 15u;
    const uint32_t g_col = blk_n0 + col;
    if (t < R && g_col < H) {
        dst_f32[static_cast<uint64_t>(t) * H + g_col] = s_sg[t] * s_sh[t][col];
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_split_inproj5_bf16(const uint16_t* __restrict__ stacked,
                               uint16_t* __restrict__ out_q,
                               uint16_t* __restrict__ out_gate,
                               uint16_t* __restrict__ out_k,
                               uint16_t* __restrict__ out_v,
                               uint16_t* __restrict__ out_r,
                               uint32_t M) {
    // Stacked row = 8576 BF16 = 1072 x uint4 (16 bytes = 8 BF16 each):
    //   [0..384)    -> q (3072)
    //   [384..768)  -> gate (3072)
    //   [768..896)  -> k (1024)
    //   [896..1024) -> v (1024)
    //   [1024..1072)-> r (384)
    const uint32_t m = blockIdx.y;
    if (m >= M) return;
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= 1072u) return;
    const uint4 val = reinterpret_cast<const uint4*>(stacked + static_cast<uint64_t>(m) * 8576u)[idx];
    if (idx < 384u) {
        reinterpret_cast<uint4*>(out_q + static_cast<uint64_t>(m) * 3072u)[idx] = val;
    } else if (idx < 768u) {
        reinterpret_cast<uint4*>(out_gate + static_cast<uint64_t>(m) * 3072u)[idx - 384u] = val;
    } else if (idx < 896u) {
        reinterpret_cast<uint4*>(out_k + static_cast<uint64_t>(m) * 1024u)[idx - 768u] = val;
    } else if (idx < 1024u) {
        reinterpret_cast<uint4*>(out_v + static_cast<uint64_t>(m) * 1024u)[idx - 896u] = val;
    } else {
        reinterpret_cast<uint4*>(out_r + static_cast<uint64_t>(m) * 384u)[idx - 1024u] = val;
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_split_inproj2_bf16(const uint16_t* __restrict__ stacked,
                               uint16_t* __restrict__ out_gate,
                               uint16_t* __restrict__ out_r,
                               uint32_t M) {
    // Stacked row = 3456 BF16 = 432 x uint4: [0..384) -> gate (3072), [384..432) -> r (384)
    const uint32_t m = blockIdx.y;
    if (m >= M) return;
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= 432u) return;
    const uint4 val = reinterpret_cast<const uint4*>(stacked + static_cast<uint64_t>(m) * 3456u)[idx];
    if (idx < 384u) {
        reinterpret_cast<uint4*>(out_gate + static_cast<uint64_t>(m) * 3072u)[idx] = val;
    } else {
        reinterpret_cast<uint4*>(out_r + static_cast<uint64_t>(m) * 384u)[idx - 384u] = val;
    }
}

// Exact FP32-accumulated BF16 GEMV/GEMM for tiny exact layers (`sink_proj [24, 2304]`, `kv_taps [64, 2304]`).
// 1 wave32 per `(m, n)` output element -> exact `rows_exact` 0-bit-diff for all `M = 1..4224`!
__global__ __launch_bounds__(256, 2)
void k_fitq_small_bf16_proj(const uint16_t* __restrict__ x_bf16,
                            const uint16_t* __restrict__ w_bf16,
                            uint16_t* __restrict__ out_y0,
                            uint16_t* __restrict__ out_y1,
                            uint32_t M,
                            uint32_t N,
                            uint32_t K,
                            uint32_t split_n) {
    const uint32_t m    = blockIdx.y;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + wave;
    if (m >= M || n >= N) return;

    const uint16_t* xr = x_bf16 + static_cast<uint64_t>(m) * K;
    const uint16_t* wr = w_bf16 + static_cast<uint64_t>(n) * K;
    float acc = 0.0f;
    const uint32_t k4 = K >> 2;
    for (uint32_t i = lane; i < k4; i += 32u) {
        const uint2 xv = reinterpret_cast<const uint2*>(xr)[i];
        const uint2 wv = reinterpret_cast<const uint2*>(wr)[i];
        acc += bf_lo(xv.x) * bf_lo(wv.x) + bf_hi(xv.x) * bf_hi(wv.x)
             + bf_lo(xv.y) * bf_lo(wv.y) + bf_hi(xv.y) * bf_hi(wv.y);
    }
    acc = wave32_sum(acc);
    if (lane == 0u) {
        const uint16_t bv = f2bf_rne(acc);
        if (out_y1 != nullptr && n >= split_n) {
            out_y1[static_cast<uint64_t>(m) * (N - split_n) + (n - split_n)] = bv;
        } else {
            const uint32_t stride0 = (out_y1 != nullptr) ? split_n : N;
            out_y0[static_cast<uint64_t>(m) * stride0 + n] = bv;
        }
    }
}

// Fused exact BF16 aux projection (`sink_proj [24]` from x_q + optional `k_taps [32]` from x_k + `v_taps [32]` from x_v)
// in ONE launch for decode/verify (`M < 16`, 0-bit-diff with `k_fitq_small_bf16_proj`)!
__global__ __launch_bounds__(256, 2)
void k_fitq_aux_bf16_proj_fused(const uint16_t* __restrict__ x_q,
                                const uint16_t* __restrict__ x_k,
                                const uint16_t* __restrict__ x_v,
                                const uint16_t* __restrict__ w_sink,
                                const uint16_t* __restrict__ w_ktaps,
                                const uint16_t* __restrict__ w_vtaps,
                                uint16_t* __restrict__ out_sink,
                                uint16_t* __restrict__ out_ktaps,
                                uint16_t* __restrict__ out_vtaps,
                                uint32_t M,
                                uint32_t K,
                                uint32_t total_n) {
    const uint32_t m    = blockIdx.y;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + wave;
    if (m >= M || n >= total_n) return;

    const uint16_t* x_src = x_q;
    const uint16_t* w_src = w_sink;
    uint16_t*       y_dst = out_sink;
    uint32_t        ln    = n;
    uint32_t        ld_y  = 24u;
    if (n >= 56u) {
        x_src = x_v; w_src = w_vtaps; y_dst = out_vtaps; ln = n - 56u; ld_y = 32u;
    } else if (n >= 24u) {
        x_src = x_k; w_src = w_ktaps; y_dst = out_ktaps; ln = n - 24u; ld_y = 32u;
    }

    const uint16_t* xr = x_src + static_cast<uint64_t>(m) * K;
    const uint16_t* wr = w_src + static_cast<uint64_t>(ln) * K;
    float acc = 0.0f;
    const uint32_t k4 = K >> 2;
    for (uint32_t i = lane; i < k4; i += 32u) {
        const uint2 xv = reinterpret_cast<const uint2*>(xr)[i];
        const uint2 wv = reinterpret_cast<const uint2*>(wr)[i];
        acc += bf_lo(xv.x) * bf_lo(wv.x) + bf_hi(xv.x) * bf_hi(wv.x)
             + bf_lo(xv.y) * bf_lo(wv.y) + bf_hi(xv.y) * bf_hi(wv.y);
    }
    acc = wave32_sum(acc);
    if (lane == 0u) {
        y_dst[static_cast<uint64_t>(m) * ld_y + ln] = f2bf_rne(acc);
    }
}

__device__ __forceinline__ uint8_t fitq_f32_to_fp8_e4m3fn(float x) {
    uint32_t bits = __float_as_uint(x);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    bits &= 0x7FFFFFFFu;
    if (bits >= 0x7F800000u) return sign | 0x7Eu; // clamp Inf/NaN -> max finite 448
    if (bits >= 0x43E00000u) return sign | 0x7Eu; // >= 448.0f -> 448 (0x7E)
    if (bits < 0x3A800000u)  return sign;         // < 2^-10 -> 0 (exact half-subnormal underflow)
    int32_t exp  = static_cast<int32_t>(bits >> 23) - 127;
    uint32_t man = bits & 0x7FFFFFu;
    if (exp < -6) {
        // Subnormal E4M3: value = (m / 8) * 2^-6; shift implicit 1.mantissa right by (-6 - exp)
        const int32_t shift = (-6 - exp) + 20;
        const uint32_t full = 0x800000u | man;
        const uint32_t q    = full >> shift;
        const uint32_t rem  = full & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        uint32_t r = q + ((rem > half || (rem == half && (q & 1u))) ? 1u : 0u);
        if (r >= 8u) return sign | 0x08u; // promoted to smallest normal (exp=1, m=0)
        return sign | static_cast<uint8_t>(r);
    }
    const uint32_t q    = man >> 20;
    const uint32_t rem  = man & 0xFFFFFu;
    uint32_t m_round = q + ((rem > 0x80000u || (rem == 0x80000u && (q & 1u))) ? 1u : 0u);
    int32_t  e_fp8   = exp + 7;
    if (m_round >= 8u) {
        m_round = 0u;
        ++e_fp8;
    }
    if (e_fp8 >= 15 && m_round >= 7u) return sign | 0x7Eu; // avoid 0x7F NaN
    if (e_fp8 > 15) return sign | 0x7Eu;
    return sign | static_cast<uint8_t>((e_fp8 << 3) | m_round);
}

__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_unrotate_to_fp8(const uint8_t* __restrict__ u8_in,
                                   const uint16_t* __restrict__ s_row_f16,
                                   const uint32_t* __restrict__ sign_in_u32,
                                   uint8_t* __restrict__ fp8_out,
                                   float* __restrict__ scale_f32_out,
                                   uint32_t rows,
                                   uint32_t cols,
                                   uint32_t rot_in) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;

    __shared__ float smem[4096];
    __shared__ float red_f[8];

    const float sr = __half2float(__ushort_as_half(s_row_f16[r]));
    const uint8_t* src = u8_in + static_cast<uint64_t>(r) * cols;
    for (uint32_t c = tid; c < cols; c += 256u) {
        smem[c] = (static_cast<float>(src[c]) - 128.0f) * sr;
    }
    lds_barrier();
    block_hadamard_lds(smem, cols, rot_in, tid);

    float local_max = 0.0f;
    for (uint32_t c = tid; c < cols; c += 256u) {
        float v = smem[c];
        if (rot_in > 1u) v *= fitq_sign_at(sign_in_u32, c);
        smem[c] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }
    const float amax  = block_reduce_max_f32(local_max, red_f, tid);
    const float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    const float inv_s = 1.0f / scale;

    uint8_t* dst = fp8_out + static_cast<uint64_t>(r) * cols;
    for (uint32_t c = tid; c < cols; c += 256u) {
        dst[c] = fitq_f32_to_fp8_e4m3fn(smem[c] * inv_s);
    }
    if (tid == 0u) {
        scale_f32_out[r] = scale;
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_swiglu_bf16_inplace(uint16_t* __restrict__ gate_inout,
                                const uint16_t* __restrict__ up_in,
                                uint64_t num_elems) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i >= num_elems) return;
    const float g = bf2f(gate_inout[i]);
    const float u = bf2f(up_in[i]);
    const float s = g / (1.0f + expf(-g));
    gate_inout[i] = f2bf_rne(s * u);
}

__global__ __launch_bounds__(256, 2)
void k_fitq_p2p_add_bf16_inplace_vec8(uint16_t* __restrict__ dst_inout,
                                      const uint16_t* __restrict__ src_peer,
                                      uint64_t num_vec8) {
    const uint64_t v = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (v >= num_vec8) return;
    const uint4 a = reinterpret_cast<const uint4*>(dst_inout)[v];
    const uint4 b = reinterpret_cast<const uint4*>(src_peer)[v];
    uint4 out;
    out.x = static_cast<uint32_t>(f2bf_rne(bf_lo(a.x) + bf_lo(b.x))) |
            (static_cast<uint32_t>(f2bf_rne(bf_hi(a.x) + bf_hi(b.x))) << 16);
    out.y = static_cast<uint32_t>(f2bf_rne(bf_lo(a.y) + bf_lo(b.y))) |
            (static_cast<uint32_t>(f2bf_rne(bf_hi(a.y) + bf_hi(b.y))) << 16);
    out.z = static_cast<uint32_t>(f2bf_rne(bf_lo(a.z) + bf_lo(b.z))) |
            (static_cast<uint32_t>(f2bf_rne(bf_hi(a.z) + bf_hi(b.z))) << 16);
    out.w = static_cast<uint32_t>(f2bf_rne(bf_lo(a.w) + bf_lo(b.w))) |
            (static_cast<uint32_t>(f2bf_rne(bf_hi(a.w) + bf_hi(b.w))) << 16);
    reinterpret_cast<uint4*>(dst_inout)[v] = out;
}

__global__ __launch_bounds__(256, 2)
void k_fitq_p2p_add_bf16_inplace_scalar(uint16_t* __restrict__ dst_inout,
                                        const uint16_t* __restrict__ src_peer,
                                        uint64_t num_elems) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i >= num_elems) return;
    dst_inout[i] = f2bf_rne(bf2f(dst_inout[i]) + bf2f(src_peer[i]));
}

__global__ __launch_bounds__(256, 2)
void k_fitq_p2p_sum_f32_to_bf16_vec4(const float* __restrict__ src0,
                                     const float* __restrict__ src1,
                                     uint16_t* __restrict__ dst_bf16,
                                     uint64_t num_vec4) {
    const uint64_t v = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (v >= num_vec4) return;
    const float4 a = reinterpret_cast<const float4*>(src0)[v];
    const float4 b = reinterpret_cast<const float4*>(src1)[v];
    uint2 out;
    out.x = static_cast<uint32_t>(f2bf_rne(a.x + b.x)) | (static_cast<uint32_t>(f2bf_rne(a.y + b.y)) << 16);
    out.y = static_cast<uint32_t>(f2bf_rne(a.z + b.z)) | (static_cast<uint32_t>(f2bf_rne(a.w + b.w)) << 16);
    reinterpret_cast<uint2*>(dst_bf16)[v] = out;
}

__global__ __launch_bounds__(256, 2)
void k_fitq_p2p_sum_f32_to_bf16_scalar(const float* __restrict__ src0,
                                       const float* __restrict__ src1,
                                       uint16_t* __restrict__ dst_bf16,
                                       uint64_t num_elems) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i >= num_elems) return;
    dst_bf16[i] = f2bf_rne(src0[i] + src1[i]);
}

__global__ __launch_bounds__(32, 1)
void k_fitq_p2p_signal_slot(uint32_t* __restrict__ peer_flags, uint32_t slot) {
    if (threadIdx.x == 0u) {
        __threadfence_system();
        __hip_atomic_store(&peer_flags[slot], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(32, 1)
void k_fitq_p2p_wait_clear_slot(uint32_t* __restrict__ local_flags, uint32_t slot) {
    if (threadIdx.x == 0u) {
        while (__hip_atomic_load(&local_flags[slot], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == 0u) {
            __builtin_amdgcn_s_sleep(1);
        }
        __hip_atomic_store(&local_flags[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

#define FITQ_DISPATCH_CT(code_val, FN, ...)                           \
    switch (code_val) {                                               \
        case FitqCodeType::T2:   FN<0>(__VA_ARGS__); break;           \
        case FitqCodeType::T2P5: FN<1>(__VA_ARGS__); break;           \
        case FitqCodeType::T3:   FN<2>(__VA_ARGS__); break;           \
        case FitqCodeType::T3P5: FN<3>(__VA_ARGS__); break;           \
        case FitqCodeType::T4:   FN<4>(__VA_ARGS__); break;           \
        case FitqCodeType::T5:   FN<5>(__VA_ARGS__); break;           \
        case FitqCodeType::T6:   FN<6>(__VA_ARGS__); break;           \
        default: break;                                               \
    }

static std::atomic<int> g_p8_rot128_sp_override{-1};

// ============================================================================
// 9. P30 (Phase 30 Slice B): Fused Plain8 Shared Expert, t4/t6 Decode p1, Plain8 rot128 Decode Squeeze
// ============================================================================
// Every kernel below: IEEE-strict TU, LDS-only barriers (`lds_barrier`), ZERO global atomics / fences (=> `global_inv = 0`),
// all early exits block-uniform and ahead of every barrier, int32 dot sums (wrapping => associative => any K / lane order is
// bit-identical), FP32 epilogues copied expression-for-expression from the legacy kernels they replace.

static std::atomic<int>      g_shared_p8_fuse_p30_override{-1};
static std::atomic<int>      g_t46_dec_opt_p30_override{-1};
static std::atomic<uint64_t> g_p30_sh_launches{0u};
static std::atomic<uint64_t> g_p30_w13_launches{0u};
static std::atomic<uint64_t> g_p30_w2_launches{0u};
static std::atomic<uint64_t> g_p30_dense_launches{0u};

typedef uint32_t p30_v4u32 __attribute__((ext_vector_type(4)));

// Non-temporal (`th:TH_LOAD_NT`) 16 B weight chunk: single-use decode weights must not evict the activations, A8 rows,
// scale rows and sign tables that ARE re-read. Pure cache-policy hint => identical bytes in identical registers.
__device__ __forceinline__ uint4 p30_ld_u4_nt(const uint4* p) {
    const p30_v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const p30_v4u32*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ int32_t p30_sudot16(uint4 a8, uint4 w8, int32_t acc) {
    acc = fitq_sudot4(a8.x, w8.x, acc);
    acc = fitq_sudot4(a8.y, w8.y, acc);
    acc = fitq_sudot4(a8.z, w8.z, acc);
    acc = fitq_sudot4(a8.w, w8.w, acc);
    return acc;
}

// Plain8 epilogue, expression-for-expression `k_fitq_plain8_coalesced` (== `k_fitq_dense_plain8_m1_2row<true, *>` ==
// `k_fitq_dense_splitk_p2` with `kC256 = 128 * 256`, `eff_unit = 1.0f`, `rot_out <= 1`).
__device__ __forceinline__ float p30_p8_value(int32_t tot, float amax, int32_t suma, float sr) {
    const float tok_s    = (amax / 127.0f) * (1.0f / 256.0f);
    const float centered = 256.0f * static_cast<float>(tot) -
                           static_cast<float>(128 * 256) * static_cast<float>(suma);
    return centered * tok_s * sr;
}

// Row amax / sum_a from the 8 per-wave slots written by `p30_rot128_quant_row` (`kSingle`: slot 0 holds the value as-is).
// fmaxf of finite non-negative values and wrapping int32 sums are order-free => == the legacy reductions bit-for-bit.
template <bool kSingle>
__device__ __forceinline__ float p30_row_amax(const float* rf) {
    if constexpr (kSingle) {
        return rf[0];
    } else {
        float m = rf[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) m = fmaxf(m, rf[w]);
        return m;
    }
}

template <bool kSingle>
__device__ __forceinline__ int32_t p30_row_suma(const int32_t* ri) {
    if constexpr (kSingle) {
        return ri[0];
    } else {
        int32_t s = 0;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) s += ri[w];
        return s;
    }
}

// ONE token row of `k_fitq_rotate_quant_a8_fast128_anyk<NCW, false>` executed by a 256-thread WG, writing the int8 row
// into LDS `s_ar` instead of global memory. Wave `w` owns chunks `ch = w + 8c` (c < NCW, `ch < nch = K / 128`), lane `l`
// owns elements `4l..4l+3` of the chunk: identical loads, sign word, butterfly (stride 1, 2, then shfl_xor 1..16 with
// `hi ? b - v : v + b`), `inv_h`, `1e-8f` lmax seed, `127.0f / amax`, `rintf`, clamp and packing => bit-identical bytes.
// Writes this row's per-wave lmax to `red_f[0..8)` (ONE block barrier, block-uniform call) and per-wave int sums to
// `red_i[0..8)` (visible after the caller's next barrier). Idle waves contribute `1e-8f` / `0` exactly like the legacy kernel.
template <uint32_t NCW>
__device__ __forceinline__ void p30_rot128_quant_row(const uint16_t* __restrict__ xr,
                                                     const uint32_t* __restrict__ sign_in_u32,
                                                     uint32_t nch,
                                                     int8_t* s_ar,
                                                     float* red_f,
                                                     int32_t* red_i,
                                                     uint32_t wave,
                                                     uint32_t lane) {
    uint2    raw_all[NCW];
    uint32_t sw_all[NCW];
    #pragma unroll
    for (uint32_t c = 0u; c < NCW; ++c) {
        const uint32_t ch = wave + c * 8u;
        raw_all[c] = make_uint2(0u, 0u);
        sw_all[c]  = 0u;
        if (ch < nch) {
            raw_all[c] = reinterpret_cast<const uint2*>(xr + ch * 128u)[lane];
            sw_all[c]  = sign_in_u32[ch * 4u + (lane >> 3)] >> ((lane & 7u) << 2);
        }
    }

    const float inv_h = 1.0f / sqrtf(128.0f);
    float y[NCW][4];
    float lmax = 1e-8f;
    #pragma unroll
    for (uint32_t c = 0u; c < NCW; ++c) {
        y[c][0] = 0.0f; y[c][1] = 0.0f; y[c][2] = 0.0f; y[c][3] = 0.0f;
        const uint32_t ch = wave + c * 8u;
        if (ch < nch) { // wave-uniform
            float v0 = bf_lo(raw_all[c].x), v1 = bf_hi(raw_all[c].x);
            float v2 = bf_lo(raw_all[c].y), v3 = bf_hi(raw_all[c].y);
            const uint32_t sw = sw_all[c];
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
                const bool hi = (lane & mask) != 0u;
                const float b0 = __shfl_xor(v0, static_cast<int>(mask));
                const float b1 = __shfl_xor(v1, static_cast<int>(mask));
                const float b2 = __shfl_xor(v2, static_cast<int>(mask));
                const float b3 = __shfl_xor(v3, static_cast<int>(mask));
                v0 = hi ? (b0 - v0) : (v0 + b0);
                v1 = hi ? (b1 - v1) : (v1 + b1);
                v2 = hi ? (b2 - v2) : (v2 + b2);
                v3 = hi ? (b3 - v3) : (v3 + b3);
            }
            v0 *= inv_h; v1 *= inv_h; v2 *= inv_h; v3 *= inv_h;
            y[c][0] = v0; y[c][1] = v1; y[c][2] = v2; y[c][3] = v3;
            lmax = fmaxf(lmax, fabsf(v0));
            lmax = fmaxf(lmax, fabsf(v1));
            lmax = fmaxf(lmax, fabsf(v2));
            lmax = fmaxf(lmax, fabsf(v3));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    if (lane == 0u) red_f[wave] = lmax;
    lds_barrier();

    float amax = red_f[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) amax = fmaxf(amax, red_f[w]);
    const float inv_s = 127.0f / amax;

    int32_t lsum = 0;
    #pragma unroll
    for (uint32_t c = 0u; c < NCW; ++c) {
        const uint32_t ch = wave + c * 8u;
        if (ch < nch) { // wave-uniform
            int32_t q[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int32_t qi = static_cast<int32_t>(rintf(y[c][j] * inv_s));
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                q[j] = qi;
                lsum += qi;
            }
            reinterpret_cast<uint32_t*>(s_ar + ch * 128u)[lane] = pack4_i8(q[0], q[1], q[2], q[3]);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);
    if (lane == 0u) red_i[wave] = lsum;
}

// ---------------------------------------------------------------------------------------------------------------------
// 9a. Fused Plain8 shared expert, launch 1: gate/up GEMV + SiLU*up -> `mid_bf16` (+ sigmoid gate WG -> `sg`).
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kP30ShMaxH = 2048u;

struct P30ShGuDev {
    const uint16_t* x;
    const int8_t*   a_i8;    // kPreQ only
    const float*    amax;    // kPreQ only
    const int32_t*  suma;    // kPreQ only
    const uint32_t* sign_in; // !kPreQ only (gate == up sign_in, rot_in 128)
    const uint8_t*  gw;
    const uint8_t*  uw;
    const uint16_t* gsr;
    const uint16_t* usr;
    const uint16_t* ginp;
    uint16_t*       mid;
    float*          sg;
    uint32_t        T;
    uint32_t        H;
    uint32_t        Is;
};

// Grid `Is / 4 + 1` x 256 threads. WG `b < Is / 4` owns intermediate rows `i0 = 4b .. 4b + 3`: waves 0..3 = gate rows,
// waves 4..7 = up rows (same `i`), one Plain8 row (K = H, <= 4 NT `uint4` per lane, all issued BEFORE the quant prologue)
// x all `T <= kMT` tokens from the LDS A8 rows. Lane-0 epilogue `p30_p8_value` -> `s_gu`, barrier, then thread
// `(t, j)` writes `mid[t, i0 + j] = bf16(silu(g) * u)` (`k_shared_silu_mul` verbatim). WG `Is / 4` computes
// `sg[t] = sigmoid(bf_row_dot(gate_inp, x_t))` (`k_shared_sgate` verbatim: one wave per token, lane-strided `bf_dot8`,
// `wave32_sum`) and never touches a barrier.
template <uint32_t kMT, bool kPreQ>
__global__ __launch_bounds__(256, 2)
void k_fitq_p8_shared_gu_act_p30(P30ShGuDev a) {
    __shared__ int8_t  s_a[kMT * kP30ShMaxH] __attribute__((aligned(16)));
    __shared__ float   s_rf[kMT][8];
    __shared__ int32_t s_ri[kMT][8];
    __shared__ float   s_gu[2][4][kMT];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t T    = a.T;
    const uint32_t H    = a.H;
    const uint32_t n_gu = a.Is >> 2;

    if (blockIdx.x >= n_gu) { // block-uniform
        if (blockIdx.x == n_gu) {
            for (uint32_t t = wave; t < T; t += 8u) { // wave-uniform
                const uint16_t* xr = a.x + static_cast<uint64_t>(t) * H;
                float acc = 0.0f;
                for (uint32_t c = lane * 8u; c < H; c += 256u) {
                    const uint4 wv = *reinterpret_cast<const uint4*>(a.ginp + c);
                    const uint4 xv = *reinterpret_cast<const uint4*>(xr + c);
                    acc += bf_dot8(wv, xv);
                }
                acc = wave32_sum(acc);
                if (lane == 0u) a.sg[t] = 1.0f / (1.0f + expf(-acc));
            }
        }
        return;
    }

    const uint32_t i0  = blockIdx.x * 4u;
    const uint32_t j   = wave & 3u;
    const uint32_t up  = wave >> 2;
    const uint32_t i   = i0 + j;
    const uint32_t n16 = H >> 4;

    // Weights first: their GDDR6 latency overlaps the A8 prologue (H <= 2048 => <= 4 chunks per lane).
    const uint4* w_row = reinterpret_cast<const uint4*>((up != 0u ? a.uw : a.gw) + static_cast<uint64_t>(i) * H);
    uint4 wv[4];
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t c = lane + 32u * k;
        wv[k] = (c < n16) ? p30_ld_u4_nt(w_row + c) : make_uint4(0u, 0u, 0u, 0u);
    }
    const float sr = __half2float(__ushort_as_half((up != 0u ? a.usr : a.gsr)[i]));

    if constexpr (kPreQ) {
        const uint32_t n_u4 = T * n16;
        for (uint32_t idx = tid; idx < n_u4; idx += 256u) {
            const uint32_t t = idx / n16;
            const uint32_t c = idx - t * n16;
            reinterpret_cast<uint4*>(s_a + t * kP30ShMaxH)[c] =
                reinterpret_cast<const uint4*>(a.a_i8 + static_cast<uint64_t>(t) * H)[c];
        }
        if (tid < T) {
            s_rf[tid][0] = a.amax[tid];
            s_ri[tid][0] = a.suma[tid];
        }
    } else {
        const uint32_t nch = H >> 7;
        for (uint32_t t = 0u; t < T; ++t) { // block-uniform trip count (one barrier per row)
            p30_rot128_quant_row<2u>(a.x + static_cast<uint64_t>(t) * H, a.sign_in, nch, s_a + t * kP30ShMaxH,
                                     s_rf[t], s_ri[t], wave, lane);
        }
    }
    lds_barrier();

    int32_t acc[kMT];
    #pragma unroll
    for (uint32_t t = 0u; t < kMT; ++t) acc[t] = 0;
    #pragma unroll
    for (uint32_t t = 0u; t < kMT; ++t) {
        if (t < T) {
            const uint4* ar = reinterpret_cast<const uint4*>(s_a + t * kP30ShMaxH);
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t c = lane + 32u * k;
                if (c < n16) acc[t] = p30_sudot16(ar[c], wv[k], acc[t]);
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < kMT; ++t) {
        if (t < T) { // block-uniform
            int32_t tot = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor(tot, off);
            if (lane == 0u) {
                s_gu[up][j][t] = p30_p8_value(tot, p30_row_amax<kPreQ>(s_rf[t]), p30_row_suma<kPreQ>(s_ri[t]), sr);
            }
        }
    }
    lds_barrier();

    if (tid < 4u * T) {
        const uint32_t t  = tid >> 2;
        const uint32_t jj = tid & 3u;
        const float    g  = s_gu[0][jj][t];
        const float    u  = s_gu[1][jj][t];
        a.mid[static_cast<uint64_t>(t) * a.Is + i0 + jj] = f2bf_rne((g / (1.0f + expf(-g))) * u);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 9b. Fused Plain8 shared expert, launch 2: rot128 A8 of `mid` (per WG, in LDS) + down GEMV + `rt + sg * down`.
// ---------------------------------------------------------------------------------------------------------------------
struct P30ShDownDev {
    const uint16_t* mid;
    const uint32_t* sign_in; // down sign_in [Is / 32] (rot_in 128)
    const uint8_t*  dw;      // [H, Is]
    const uint16_t* dsr;     // [H]
    const float*    sg;      // [T]
    const float*    rt;      // [T, H] or nullptr; MAY alias `out` (no __restrict__: read-then-write by the same thread)
    void*           out;     // [T, H] F32 / BF16
    uint32_t        T;
    uint32_t        H;
};

// Grid `H / 16` x 256 threads; WG owns down rows `n0 .. n0 + 15`, wave `w` rows `n0 + 2w (+1)`. `kIs = 256`: lanes 0..15 /
// 16..31 hold one 16 B chunk of row `2w` / `2w + 1`; `kIs = 512`: every lane one chunk of each of the two rows. Weights are
// issued (NT) first, then the `mid` rows are rot128-quantized into LDS (`launch_fitq_rotate_quant_a8(mid, down.sign_in)`
// bit-for-bit, recomputed per WG: no cross-WG dependency), then the int32 dots, the exact Plain8 epilogue and
// `out = rt + sg * v` (`k_shared_scale_add` verbatim: `r + sgate * shared`, F32 store or `f2bf_rne`).
template <uint32_t kMT, uint32_t kIs, bool kOutF32>
__global__ __launch_bounds__(256, 2)
void k_fitq_p8_shared_down_add_p30(P30ShDownDev a) {
    constexpr uint32_t kNch    = kIs >> 7;                    // 2 / 4 rot128 chunks per mid row
    constexpr uint32_t kCPR    = kIs >> 4;                    // 16 B chunks per down row (16 / 32)
    constexpr uint32_t kLPR    = kCPR;                        // lanes per row
    constexpr uint32_t kRPP    = 32u / kLPR;                  // rows per wave pass (2 / 1)
    constexpr uint32_t kPasses = 2u / kRPP;                   // passes per wave (1 / 2)
    static_assert(kIs == 256u || kIs == 512u, "Is must be 256 or 512");

    __shared__ int8_t  s_a[kMT * kIs] __attribute__((aligned(16)));
    __shared__ float   s_rf[kMT][8];
    __shared__ int32_t s_ri[kMT][8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t T    = a.T;
    const uint32_t H    = a.H;
    const uint32_t n0   = blockIdx.x * 16u;
    if (n0 >= H) return; // block-uniform, before any barrier

    const uint32_t c_l = lane % kLPR;
    uint4    wv[kPasses];
    uint32_t rows[kPasses];
    #pragma unroll
    for (uint32_t p = 0u; p < kPasses; ++p) {
        rows[p] = n0 + wave * 2u + p * kRPP + lane / kLPR;
        wv[p]   = (rows[p] < H)
                    ? p30_ld_u4_nt(reinterpret_cast<const uint4*>(a.dw + static_cast<uint64_t>(rows[p]) * kIs) + c_l)
                    : make_uint4(0u, 0u, 0u, 0u);
    }

    for (uint32_t t = 0u; t < T; ++t) { // block-uniform trip count (one barrier per row)
        p30_rot128_quant_row<1u>(a.mid + static_cast<uint64_t>(t) * kIs, a.sign_in, kNch, s_a + t * kIs,
                                 s_rf[t], s_ri[t], wave, lane);
    }
    lds_barrier();

    int32_t acc[kPasses][kMT];
    #pragma unroll
    for (uint32_t p = 0u; p < kPasses; ++p) {
        #pragma unroll
        for (uint32_t t = 0u; t < kMT; ++t) acc[p][t] = 0;
    }
    #pragma unroll
    for (uint32_t t = 0u; t < kMT; ++t) {
        if (t < T) {
            const uint4 av = reinterpret_cast<const uint4*>(s_a + t * kIs)[c_l];
            #pragma unroll
            for (uint32_t p = 0u; p < kPasses; ++p) acc[p][t] = p30_sudot16(av, wv[p], acc[p][t]);
        }
    }
    #pragma unroll
    for (uint32_t p = 0u; p < kPasses; ++p) {
        #pragma unroll
        for (uint32_t t = 0u; t < kMT; ++t) {
            if (t < T) { // block-uniform
                int32_t tot = acc[p][t];
                #pragma unroll
                for (uint32_t off = kLPR >> 1; off > 0u; off >>= 1) tot += __shfl_xor(tot, static_cast<int>(off));
                acc[p][t] = tot;
            }
        }
    }

    if (c_l == 0u) {
        #pragma unroll
        for (uint32_t p = 0u; p < kPasses; ++p) {
            const uint32_t n = rows[p];
            if (n < H) {
                const float sr = __half2float(__ushort_as_half(a.dsr[n]));
                #pragma unroll
                for (uint32_t t = 0u; t < kMT; ++t) {
                    if (t < T) {
                        const float    v   = p30_p8_value(acc[p][t], p30_row_amax<false>(s_rf[t]),
                                                          p30_row_suma<false>(s_ri[t]), sr);
                        const uint64_t idx = static_cast<uint64_t>(t) * H + n;
                        const float    r   = (a.rt != nullptr) ? a.rt[idx] : 0.0f;
                        const float    o   = r + a.sg[t] * v;
                        if constexpr (kOutF32) static_cast<float*>(a.out)[idx] = o;
                        else                   static_cast<uint16_t*>(a.out)[idx] = f2bf_rne(o);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 9c. Fused Plain8 `rot_in == 128` dense decode squeeze (`rot_out <= 1`, `M <= 8`, `K % 128 == 0`, `K <= 4096`).
// ---------------------------------------------------------------------------------------------------------------------
struct P30DenseDev {
    const uint16_t* x;
    const uint32_t* sign_in;
    const uint8_t*  w;
    const uint16_t* sr;
    void*           y;
    int8_t*         a_out;    // [M, K] A8 scratch (written by WG 0, == launch_fitq_rotate_quant_a8 bytes)
    float*          amax_out; // [M]
    int32_t*        suma_out; // [M]
    uint32_t        M;
    uint32_t        N;
    uint32_t        K;
    uint32_t        ld_out;
    uint32_t        wpr;      // waves per output row: 1 (8 rows / WG) or 2 (4 rows / WG, K halves reduced via LDS)
};

// Every WG: NT weight chunks of its row issued first (`<= 2 * kNCW` 16 B chunks per lane, all in flight across the
// prologue), per-row rot128 A8 quant into LDS (`p30_rot128_quant_row`, == `k_fitq_rotate_quant_a8_fast128_anyk`), int32
// dots from LDS, exact Plain8 epilogue (`p30_p8_value`) -> F32 / BF16 at `m * ld_out + row`.
template <uint32_t kMT, uint32_t kNCW, bool kOutF32>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_p8_r128_dec_p30(P30DenseDev a) {
    constexpr uint32_t kKmax = kNCW * 1024u;
    constexpr uint32_t kHC   = kNCW * 2u; // max 16 B chunks per lane (wpr == 1, K == kKmax)
    __shared__ int8_t  s_a[kMT * kKmax] __attribute__((aligned(16)));
    __shared__ float   s_rf[kMT][8];
    __shared__ int32_t s_ri[kMT][8];
    __shared__ int32_t s_part[4][kMT];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t M    = a.M;
    const uint32_t N    = a.N;
    const uint32_t K    = a.K;
    const uint32_t wpr  = a.wpr;
    const uint32_t rpb  = 8u / wpr;
    const uint32_t row0 = blockIdx.x * rpb;
    if (row0 >= N) return; // 2048-wave-stall padding WGs: block-uniform, before any barrier

    const uint32_t rl      = wave / wpr;
    const uint32_t kpart   = wave - rl * wpr;
    const uint32_t row     = row0 + rl;
    const bool     has_row = row < N;
    const uint32_t n16     = K >> 4;
    const uint32_t cstride = 32u * wpr;

    const uint4* w_row = reinterpret_cast<const uint4*>(a.w + static_cast<uint64_t>(has_row ? row : 0u) * K);
    uint4 wv[kHC];
    #pragma unroll
    for (uint32_t k = 0u; k < kHC; ++k) {
        const uint32_t c = lane + 32u * kpart + cstride * k;
        wv[k] = (has_row && c < n16) ? p30_ld_u4_nt(w_row + c) : make_uint4(0u, 0u, 0u, 0u);
    }

    const uint32_t nch = K >> 7;
    for (uint32_t t = 0u; t < M; ++t) { // block-uniform trip count (one barrier per row)
        p30_rot128_quant_row<kNCW>(a.x + static_cast<uint64_t>(t) * K, a.sign_in, nch, s_a + t * kKmax,
                                   s_rf[t], s_ri[t], wave, lane);
    }
    lds_barrier();

    if (blockIdx.x == 0u) {
        const uint32_t n_u4 = M * n16;
        for (uint32_t idx = tid; idx < n_u4; idx += 256u) {
            const uint32_t t = idx / n16;
            const uint32_t c = idx - t * n16;
            reinterpret_cast<uint4*>(a.a_out + static_cast<uint64_t>(t) * K)[c] =
                reinterpret_cast<const uint4*>(s_a + t * kKmax)[c];
        }
        if (tid < M) {
            a.amax_out[tid] = p30_row_amax<false>(s_rf[tid]);
            a.suma_out[tid] = p30_row_suma<false>(s_ri[tid]);
        }
    }

    int32_t acc[kMT];
    #pragma unroll
    for (uint32_t t = 0u; t < kMT; ++t) acc[t] = 0;
    #pragma unroll
    for (uint32_t t = 0u; t < kMT; ++t) {
        if (t < M) {
            const uint4* ar = reinterpret_cast<const uint4*>(s_a + t * kKmax);
            #pragma unroll
            for (uint32_t k = 0u; k < kHC; ++k) {
                const uint32_t c = lane + 32u * kpart + cstride * k;
                if (has_row && c < n16) acc[t] = p30_sudot16(ar[c], wv[k], acc[t]);
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < kMT; ++t) {
        if (t < M) { // block-uniform
            int32_t tot = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor(tot, off);
            acc[t] = tot;
        }
    }
    if (wpr == 2u) { // block-uniform
        if (lane == 0u && kpart == 1u) {
            #pragma unroll
            for (uint32_t t = 0u; t < kMT; ++t) {
                if (t < M) s_part[rl][t] = acc[t];
            }
        }
        lds_barrier();
        if (kpart == 0u) {
            #pragma unroll
            for (uint32_t t = 0u; t < kMT; ++t) {
                if (t < M) acc[t] += s_part[rl][t];
            }
        }
    }

    if (kpart == 0u && lane == 0u && has_row) {
        const float sr = __half2float(__ushort_as_half(a.sr[row]));
        #pragma unroll
        for (uint32_t t = 0u; t < kMT; ++t) {
            if (t < M) {
                const float    v   = p30_p8_value(acc[t], p30_row_amax<false>(s_rf[t]), p30_row_suma<false>(s_ri[t]), sr);
                const uint64_t idx = static_cast<uint64_t>(t) * a.ld_out + row;
                if constexpr (kOutF32) static_cast<float*>(a.y)[idx] = v;
                else                   static_cast<uint16_t*>(a.y)[idx] = f2bf_rne(v);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 9d. t4/t6 het-MoE decode Split-K p1 (`MAGNETO_FITQ_T46_DEC_OPT_P30`): NT tile streaming + compile-time t4/t6 + kU-deep
//     ROLLING prefetch (each slot is refilled with tile `j + kU` right after it is unpacked => kU tiles always in flight).
//     Partial layouts are identical to the legacy p1 kernels, so the unchanged legacy p2 epilogues consume them.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kP30W13U = 4u;
inline constexpr uint32_t kP30W2U  = 4u;

template <int CT, uint32_t kU>
__device__ __forceinline__ void p30_w13_dot_range(const int8_t* __restrict__ ar,
                                                  const uint32_t* __restrict__ exp_base,
                                                  uint32_t ti_g,
                                                  uint32_t ti_u,
                                                  uint32_t nt_k,
                                                  uint32_t tj_beg,
                                                  uint32_t tj_end,
                                                  uint32_t lane,
                                                  uint32_t k_half,
                                                  int32_t& acc_g,
                                                  int32_t& acc_u,
                                                  uint32_t a_base_tile) {
    if (tj_beg >= tj_end) return;
    constexpr uint64_t kWd = FitqTraits<CT>::kW;
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* g_row = exp_base + static_cast<uint64_t>(ti_g) * nt_k * kWd;
    const uint32_t* u_row = exp_base + static_cast<uint64_t>(ti_u) * nt_k * kWd;
    uint2 rg[kU], ru[kU];
    #pragma unroll
    for (uint32_t u = 0u; u < kU; ++u) {
        const uint32_t jt = tj_beg + u;
        const bool     ok = jt < tj_end;
        rg[u] = ok ? fitq_fetch_w_tile<CT, true>(g_row + static_cast<uint64_t>(jt) * kWd, lane) : make_uint2(0u, 0u);
        ru[u] = ok ? fitq_fetch_w_tile<CT, true>(u_row + static_cast<uint64_t>(jt) * kWd, lane) : make_uint2(0u, 0u);
    }
    for (uint32_t tj = tj_beg; tj < tj_end; tj += kU) {
        #pragma unroll
        for (uint32_t u = 0u; u < kU; ++u) {
            const uint32_t jt = tj + u;
            if (jt < tj_end) { // wave-uniform
                const uint2 a8 = *reinterpret_cast<const uint2*>(ar + ((jt - a_base_tile) << 4) + (k_half << 3));
                const uint2 qg = unpack_tile_16x16_regs<CT>(rg[u], lmap);
                const uint2 qu = unpack_tile_16x16_regs<CT>(ru[u], lmap);
                const uint32_t jn  = jt + kU;
                const bool     okn = jn < tj_end;
                rg[u] = okn ? fitq_fetch_w_tile<CT, true>(g_row + static_cast<uint64_t>(jn) * kWd, lane) : make_uint2(0u, 0u);
                ru[u] = okn ? fitq_fetch_w_tile<CT, true>(u_row + static_cast<uint64_t>(jn) * kWd, lane) : make_uint2(0u, 0u);
                acc_g = fitq_sudot4(a8.x, qg.x, acc_g);
                acc_g = fitq_sudot4(a8.y, qg.y, acc_g);
                acc_u = fitq_sudot4(a8.x, qu.x, acc_u);
                acc_u = fitq_sudot4(a8.y, qu.y, acc_u);
            }
        }
    }
}

template <int CT, uint32_t kU>
__device__ __forceinline__ void p30_w2_dot_range(const int8_t* __restrict__ ar,
                                                 const uint32_t* __restrict__ exp_base,
                                                 uint32_t ti,
                                                 uint32_t nt_k,
                                                 uint32_t tj_beg,
                                                 uint32_t tj_end,
                                                 uint32_t lane,
                                                 uint32_t k_half,
                                                 int32_t& acc) {
    if (tj_beg >= tj_end) return;
    constexpr uint64_t kWd = FitqTraits<CT>::kW;
    const auto lmap = make_fitq_tile_lane_map<CT>(lane);
    const uint32_t* w_row = exp_base + static_cast<uint64_t>(ti) * nt_k * kWd;
    uint2 rw[kU];
    #pragma unroll
    for (uint32_t u = 0u; u < kU; ++u) {
        const uint32_t jt = tj_beg + u;
        rw[u] = (jt < tj_end) ? fitq_fetch_w_tile<CT, true>(w_row + static_cast<uint64_t>(jt) * kWd, lane)
                              : make_uint2(0u, 0u);
    }
    for (uint32_t tj = tj_beg; tj < tj_end; tj += kU) {
        #pragma unroll
        for (uint32_t u = 0u; u < kU; ++u) {
            const uint32_t jt = tj + u;
            if (jt < tj_end) { // wave-uniform
                const uint2 a8 = *reinterpret_cast<const uint2*>(ar + (jt << 4) + (k_half << 3));
                const uint2 q8 = unpack_tile_16x16_regs<CT>(rw[u], lmap);
                const uint32_t jn = jt + kU;
                rw[u] = (jn < tj_end) ? fitq_fetch_w_tile<CT, true>(w_row + static_cast<uint64_t>(jn) * kWd, lane)
                                      : make_uint2(0u, 0u);
                acc = fitq_sudot4(a8.x, q8.x, acc);
                acc = fitq_sudot4(a8.y, q8.y, acc);
            }
        }
    }
}

// `kMode`: 1 = t4 and t6 (block-uniform 2-way, every block owns ONE expert => zero divergence), 2 = t4 only, 3 = t6 only.
template <uint32_t kMode>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w13_t46_p1_p30(const int8_t* __restrict__ a_i8,
                               const int32_t* __restrict__ expert_ids,
                               const uint32_t* __restrict__ w13_slab,
                               const FitqExpertDesc* __restrict__ descs,
                               int32_t* __restrict__ partial_i32,
                               uint32_t R,
                               uint32_t topk,
                               uint32_t H,
                               uint32_t I,
                               uint32_t num_splits) {
    __shared__ int8_t s_a[kFitqW13ALdsBytes] __attribute__((aligned(16)));

    const uint32_t nb    = blockIdx.x;
    const uint32_t pair  = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t total_pairs = R * topk;
    const uint32_t row0  = nb * 128u;
    if (pair >= total_pairs || row0 >= I || split >= num_splits) return;

    const uint32_t e = static_cast<uint32_t>(expert_ids[pair]);
    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return; // block-uniform (one expert per block)

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;

    const uint32_t nt_k   = H >> 4;
    const uint32_t chunk  = (nt_k + num_splits - 1u) / num_splits;
    const uint32_t tj_beg = split * chunk;
    const uint32_t tj_end = min(nt_k, tj_beg + chunk);

    const uint32_t r  = pair / topk;
    const int8_t*  ar = a_i8 + static_cast<uint64_t>(r) * H;

    // Stage this block's activation K-slice into LDS (host guarantees `chunk * 16 <= kFitqW13ALdsBytes`).
    const uint32_t slice_bytes = (tj_end > tj_beg) ? ((tj_end - tj_beg) << 4) : 0u;
    const uint2* src = reinterpret_cast<const uint2*>(ar + (static_cast<uint64_t>(tj_beg) << 4));
    uint2* dst       = reinterpret_cast<uint2*>(s_a);
    for (uint32_t q = tid; q < (slice_bytes >> 3); q += 256u) dst[q] = src[q];
    lds_barrier();
    if (row_w >= I) return; // wave-uniform, after the only barrier

    int32_t acc_g = 0, acc_u = 0;
    const uint32_t ti_g = row_w >> 4;
    const uint32_t ti_u = (I + row_w) >> 4;
    const uint32_t* exp_base = w13_slab + desc.payload_offset_u32;
    if constexpr (kMode == 2u) {
        p30_w13_dot_range<4, kP30W13U>(s_a, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, tj_beg);
    } else if constexpr (kMode == 3u) {
        p30_w13_dot_range<6, kP30W13U>(s_a, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, tj_beg);
    } else {
        if (ct == 4u) {
            p30_w13_dot_range<4, kP30W13U>(s_a, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, tj_beg);
        } else {
            p30_w13_dot_range<6, kP30W13U>(s_a, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, tj_beg);
        }
    }

    const int32_t tot_g = acc_g + __shfl_xor(acc_g, 16);
    const int32_t tot_u = acc_u + __shfl_xor(acc_u, 16);
    if (k_half == 0u && row_g < I) {
        const uint64_t slot_base = (static_cast<uint64_t>(split) * total_pairs + pair) * (2ULL * I);
        partial_i32[slot_base + row_g]     = tot_g;
        partial_i32[slot_base + I + row_g] = tot_u;
    }
}

template <uint32_t kMode>
__global__ __launch_bounds__(256, 2)
void k_fitq_moe_w2_t46_p1_p30(const int8_t* __restrict__ mid_a8,
                              const int32_t* __restrict__ expert_ids,
                              const uint32_t* __restrict__ w2_slab,
                              const FitqExpertDesc* __restrict__ descs,
                              int32_t* __restrict__ partial_i32,
                              uint32_t R,
                              uint32_t topk,
                              uint32_t H,
                              uint32_t I,
                              uint32_t num_splits) {
    const uint32_t nb    = blockIdx.x;
    const uint32_t pair  = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t total_pairs = R * topk;
    const uint32_t row0  = nb * 128u;
    if (pair >= total_pairs || row0 >= H || split >= num_splits) return;

    const uint32_t e = static_cast<uint32_t>(expert_ids[pair]);
    const FitqExpertDesc desc = descs[e];
    const uint32_t ct = desc.code_type;
    if (ct >= 7u) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t row_w  = row0 + wave * 16u;
    const uint32_t row_g  = row_w + n_sub;
    if (row_w >= H) return; // wave-uniform; no barriers in this kernel

    const uint32_t nt_k   = I >> 4;
    const uint32_t chunk  = (nt_k + num_splits - 1u) / num_splits;
    const uint32_t tj_beg = split * chunk;
    const uint32_t tj_end = min(nt_k, tj_beg + chunk);

    const int8_t* ar = mid_a8 + static_cast<uint64_t>(pair) * I;
    int32_t acc = 0;
    const uint32_t ti = row_w >> 4;
    const uint32_t* exp_base = w2_slab + desc.payload_offset_u32;
    if constexpr (kMode == 2u) {
        p30_w2_dot_range<4, kP30W2U>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc);
    } else if constexpr (kMode == 3u) {
        p30_w2_dot_range<6, kP30W2U>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc);
    } else {
        if (ct == 4u) p30_w2_dot_range<4, kP30W2U>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc);
        else          p30_w2_dot_range<6, kP30W2U>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc);
    }

    const int32_t tot = acc + __shfl_xor(acc, 16);
    if (k_half == 0u && row_g < H) {
        partial_i32[(static_cast<uint64_t>(split) * total_pairs + pair) * H + row_g] = tot;
    }
}

// 0 = not a non-empty subset of {t4, t6} (=> legacy), 1 = t4 and t6, 2 = t4 only, 3 = t6 only.
inline uint32_t fitq_p30_t46_mode(uint32_t code_mask) {
    if (code_mask == 0u || (code_mask & ~0x50u) != 0u) return 0u;
    if (code_mask == 0x10u) return 2u;
    if (code_mask == 0x40u) return 3u;
    return 1u;
}

inline bool fitq_p30_a16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }

} // namespace

bool fitq_dense_bm16_p25_enabled() noexcept; // defined in fitq_wmma.hip

// ============================================================================
// Public Host Launchers (Zero HIP Leakage via `fitq_launchers.hpp`)
// ============================================================================

// Test-only toggle (-1 = cached env, 0 = force off, 1 = force on); avoids uncached getenv scans on hot path.
void fitq_set_p8_rot128_sp_override_for_test(int mode) {
    g_p8_rot128_sp_override.store(mode, std::memory_order_relaxed);
}

// P17 test-only toggles (-1 = cached env, 0 = force off, 1 = force on); declared in `fitq_launchers.hpp`.
void fitq_set_dec_nt_p17_override_for_test(int mode) {
    g_dec_nt_p17_override.store(mode, std::memory_order_relaxed);
}
void fitq_set_p8_r128_p17_override_for_test(int mode) {
    g_p8_r128_p17_override.store(mode, std::memory_order_relaxed);
}
void fitq_set_t46_simt_p17_override_for_test(int mode) {
    g_t46_simt_p17_override.store(mode, std::memory_order_relaxed);
}
void fitq_set_p8_fused_sk_p17_override_for_test(int mode) {
    g_p8_fused_sk_p17_override.store(mode, std::memory_order_relaxed);
}
void fitq_set_moe_prep_e256_p17_override_for_test(int mode) {
    g_moe_prep_e256_p17_override.store(mode, std::memory_order_relaxed);
}
void fitq_set_rot256_expert_p17_override_for_test(int mode) {
    g_rot256_expert_p17_override.store(mode, std::memory_order_relaxed);
}
void fitq_set_packed_fused_sk_p17_override_for_test(int mode) {
    g_packed_fused_sk_p17_override.store(mode, std::memory_order_relaxed);
}

void launch_fitq_decode_rings(void* stream,
                              const void* streams_u32,
                              void* q_out_u8,
                              FitqCodeType code,
                              uint32_t nvals,
                              uint32_t num_rings) {
    if (num_rings == 0u || nvals == 0u) return;
    const uint32_t rw = fitq_ring_words(code, nvals);
    hipStream_t s = static_cast<hipStream_t>(stream);
    auto run = [&]<int CT>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_decode_rings<CT>),
                           dim3(num_rings), dim3(64), 0, s,
                           static_cast<const uint32_t*>(streams_u32),
                           static_cast<uint8_t*>(q_out_u8),
                           nvals, rw, num_rings);
    };
    switch (code) {
        case FitqCodeType::T2:   run.template operator()<0>(); break;
        case FitqCodeType::T2P5: run.template operator()<1>(); break;
        case FitqCodeType::T3:   run.template operator()<2>(); break;
        case FitqCodeType::T3P5: run.template operator()<3>(); break;
        case FitqCodeType::T4:   run.template operator()<4>(); break;
        case FitqCodeType::T5:   run.template operator()<5>(); break;
        case FitqCodeType::T6:   run.template operator()<6>(); break;
        default: break;
    }
}

void launch_fitq_rotate_quant_a8(void* stream,
                                 const void* x_bf16,
                                 const void* sign_in_u32,
                                 void* a_i8_out,
                                 void* amax_f32_out,
                                 void* sum_a_i32_out,
                                 uint32_t M,
                                 uint32_t K,
                                 uint32_t rot_in) {
    if (M == 0u || K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (rot_in == 256u && sign_in_u32 != nullptr && (K & 255u) == 0u && K <= 2304u) {
        const uint32_t threads = (K >> 8) * 32u;
        hipLaunchKernelGGL(k_fitq_rotate_quant_a8_fast256,
                           dim3(M), dim3(threads), 0, s,
                           static_cast<const uint16_t*>(x_bf16),
                           static_cast<const uint32_t*>(sign_in_u32),
                           static_cast<int8_t*>(a_i8_out),
                           static_cast<float*>(amax_f32_out),
                           static_cast<int32_t*>(sum_a_i32_out),
                           M, K);
        return;
    }
    if (rot_in == 256u && sign_in_u32 != nullptr && K == 3072u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_rotate_quant_a8_fast256_wide<1u>),
                           dim3(M), dim3(384), 0, s,
                           static_cast<const uint16_t*>(x_bf16),
                           static_cast<const uint32_t*>(sign_in_u32),
                           static_cast<int8_t*>(a_i8_out),
                           static_cast<float*>(amax_f32_out),
                           static_cast<int32_t*>(sum_a_i32_out),
                           M, K);
        return;
    }
    if (rot_in == 256u && sign_in_u32 != nullptr && K == 9216u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_rotate_quant_a8_fast256_wide<3u>),
                           dim3(M), dim3(384), 0, s,
                           static_cast<const uint16_t*>(x_bf16),
                           static_cast<const uint32_t*>(sign_in_u32),
                           static_cast<int8_t*>(a_i8_out),
                           static_cast<float*>(amax_f32_out),
                           static_cast<int32_t*>(sum_a_i32_out),
                           M, K);
        return;
    }
    if (rot_in == 1024u && sign_in_u32 != nullptr && K == 3072u) {
        hipLaunchKernelGGL(k_fitq_rotate_quant_a8_fast1024_k3072,
                           dim3(M), dim3(384), 0, s,
                           static_cast<const uint16_t*>(x_bf16),
                           static_cast<const uint32_t*>(sign_in_u32),
                           static_cast<int8_t*>(a_i8_out),
                           static_cast<float*>(amax_f32_out),
                           static_cast<int32_t*>(sum_a_i32_out),
                           M);
        return;
    }
    if (rot_in == 2048u && sign_in_u32 != nullptr && K == 2048u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_rotate_quant_a8_fast2048<1u>),
                           dim3(M), dim3(256), 0, s,
                           static_cast<const uint16_t*>(x_bf16),
                           static_cast<const uint32_t*>(sign_in_u32),
                           static_cast<int8_t*>(a_i8_out),
                           static_cast<float*>(amax_f32_out),
                           static_cast<int32_t*>(sum_a_i32_out),
                           M);
        return;
    }
    if (rot_in == 2048u && sign_in_u32 != nullptr && K == 4096u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_rotate_quant_a8_fast2048<2u>),
                           dim3(M), dim3(256), 0, s,
                           static_cast<const uint16_t*>(x_bf16),
                           static_cast<const uint32_t*>(sign_in_u32),
                           static_cast<int8_t*>(a_i8_out),
                           static_cast<float*>(amax_f32_out),
                           static_cast<int32_t*>(sum_a_i32_out),
                           M);
        return;
    }
    // P17 dense `rot_in == 128` (Plain8 trunk K = 2048 / 4096, or any `K % 128 == 0 && K <= 4096`): zero-LDS-transform
    // wave-register kernel, 0-bit-diff vs the generic LDS kernel below.
    if (rot_in == 128u && sign_in_u32 != nullptr && (K & 127u) == 0u && K <= 4096u && fitq_p8_r128_p17_enabled()) {
        const uint32_t nch = K >> 7;
        auto run128 = [&]<uint32_t NCW>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_rotate_quant_a8_fast128_anyk<NCW, false>),
                               dim3(M), dim3(256), 0, s,
                               static_cast<const uint16_t*>(x_bf16),
                               static_cast<const uint16_t*>(nullptr),
                               static_cast<const uint32_t*>(sign_in_u32),
                               static_cast<int8_t*>(a_i8_out),
                               static_cast<float*>(amax_f32_out),
                               static_cast<int32_t*>(sum_a_i32_out),
                               M, K);
        };
        if (nch <= 8u)       run128.template operator()<1u>();
        else if (nch <= 16u) run128.template operator()<2u>();
        else                 run128.template operator()<4u>();
        return;
    }
    hipLaunchKernelGGL(k_fitq_rotate_quant_a8,
                       dim3(M), dim3(256), 0, s,
                       static_cast<const uint16_t*>(x_bf16),
                       static_cast<const uint32_t*>(sign_in_u32),
                       static_cast<int8_t*>(a_i8_out),
                       static_cast<float*>(amax_f32_out),
                       static_cast<int32_t*>(sum_a_i32_out),
                       M, K, rot_in);
}

void launch_fitq_rotate_quant_a8_expert(void* stream,
                                        const void* x_bf16,
                                        const void* expert_ids_or_off_i32,
                                        bool is_grouped_off,
                                        uint32_t num_experts,
                                        const void* sign_in_table_u32,
                                        void* a_i8_out,
                                        void* amax_f32_out,
                                        void* sum_a_i32_out,
                                        uint32_t total_pairs,
                                        uint32_t K,
                                        uint32_t rot_in) {
    if (total_pairs == 0u || K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (rot_in == 128u && sign_in_table_u32 != nullptr && (K & 127u) == 0u && K <= 1152u) {
        const uint32_t threads = (K >> 7) * 32u;
        hipLaunchKernelGGL(k_fitq_rotate_quant_a8_expert_fast128,
                           dim3(total_pairs), dim3(threads), 0, s,
                           static_cast<const uint16_t*>(x_bf16),
                           static_cast<const int32_t*>(expert_ids_or_off_i32),
                           is_grouped_off, num_experts,
                           static_cast<const uint32_t*>(sign_in_table_u32),
                           static_cast<int8_t*>(a_i8_out),
                           static_cast<float*>(amax_f32_out),
                           static_cast<int32_t*>(sum_a_i32_out),
                           total_pairs, K);
        return;
    }
    // P17 W4: per-expert `rot_in == 256`, `K in {256, 512}`: zero-LDS-Hadamard wave32 register kernel (8 / 4 pairs per block),
    // 0-bit-diff vs the generic LDS kernel below for `is_grouped_off` false AND true.
    if (rot_in == 256u && sign_in_table_u32 != nullptr && (K == 256u || K == 512u) &&
        fitq_rot256_expert_p17_enabled()) {
        auto run256 = [&]<uint32_t kWpp>() {
            constexpr uint32_t kPairsPerBlock = 8u / kWpp;
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_rotate_quant_a8_expert_fast256<kWpp>),
                               dim3((total_pairs + kPairsPerBlock - 1u) / kPairsPerBlock), dim3(256), 0, s,
                               static_cast<const uint16_t*>(x_bf16),
                               static_cast<const int32_t*>(expert_ids_or_off_i32),
                               is_grouped_off, num_experts,
                               static_cast<const uint32_t*>(sign_in_table_u32),
                               static_cast<int8_t*>(a_i8_out),
                               static_cast<float*>(amax_f32_out),
                               static_cast<int32_t*>(sum_a_i32_out),
                               total_pairs);
        };
        if (K == 256u) run256.template operator()<1u>();
        else           run256.template operator()<2u>();
        return;
    }
    hipLaunchKernelGGL(k_fitq_rotate_quant_a8_expert,
                       dim3(total_pairs), dim3(256), 0, s,
                       static_cast<const uint16_t*>(x_bf16),
                       static_cast<const int32_t*>(expert_ids_or_off_i32),
                       is_grouped_off, num_experts,
                       static_cast<const uint32_t*>(sign_in_table_u32),
                       static_cast<int8_t*>(a_i8_out),
                       static_cast<float*>(amax_f32_out),
                       static_cast<int32_t*>(sum_a_i32_out),
                       total_pairs, K, rot_in);
}

void launch_fitq_dense_a8_simt(void* stream,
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
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t ld_out = (p.out_stride > 0u) ? p.out_stride : p.N;
    // P17 W4 split BF16 output (`k_fitq_dense_a8_wmma_1x8` semantics): columns `< split_n` -> `y_out` (stride `split_n`),
    // columns `>= split_n` -> `p.y_out2` at `col - split_n` (stride `N - split_n`). Honoured by every `rot_out == 128` path that
    // reaches a BN = 128 tile epilogue (`k_fitq_plain8_rot128_m1_reg`, `k_fitq_dense_plain8_fused_sk`,
    // `k_fitq_dense_packed_fused_sk`, `k_fitq_dense_splitk_p2`, single-pass `k_fitq_dense_a8_simt`). Anything else gets
    // `y2 == nullptr` / `sn == 0` => the unchanged unsplit stores.
    const bool split_ok = !p.out_is_f32 && p.rot_out == 128u && p.y_out2 != nullptr && p.split_n > 0u &&
                          p.split_n < p.N && (p.split_n & 127u) == 0u;
    uint16_t* const y2 = split_ok ? static_cast<uint16_t*>(p.y_out2) : nullptr;
    const uint32_t  sn = split_ok ? p.split_n : 0u;
    // `Plain8 M == 1` fast path (`MAGNETO_FITQ_P8_M1_FAST`, default 1): 2 output rows per wave sharing the activation
    // registers. `rot_out <= 1 && N >= 2048` (== `kSplits == 1` or the old no-split case) => fused single pass with the
    // exact IEEE-strict epilogue (no `partial_i32`, no `k_fitq_dense_splitk_p2`); otherwise the 2-row Split-K p1
    // below feeds the unchanged p2. `0` restores the 1-row kernels.
    static const bool kP8M1Fast = fitq_env_flag_default_on("MAGNETO_FITQ_P8_M1_FAST");
    const bool p8_m1_fast = kP8M1Fast && p.kind == FitqStorageKind::Plain8 && p.M == 1u &&
                            (p.K % 16u) == 0u;
    if (p8_m1_fast && p.rot_out <= 1u && p.N >= 2048u) {
        const uint32_t gx = avoid_2048_wave_stall((p.N + 7u) / 8u, 1u, 128u);
        auto launch_fused = [&]<bool OutF32>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_plain8_m1_2row<true, OutF32>),
                               dim3(gx, 1u), dim3(128), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               static_cast<const uint8_t*>(w_payload),
                               static_cast<const uint16_t*>(s_row_f16),
                               static_cast<int32_t*>(nullptr),
                               y_out, p.N, p.K, 1u);
        };
        if (p.out_is_f32) launch_fused.template operator()<true>();
        else              launch_fused.template operator()<false>();
        return;
    }
    if (p.kind == FitqStorageKind::Plain8 && p.rot_out == 1u &&
        p.M <= 16u && (p.K % 16u) == 0u) {
        // Single-pass coalesced Plain8 (no Split-K scratch, no p2 launch) for `N >= 2048 && K <= 4096`, any `M`.
        // Epilogue parity with `k_fitq_dense_splitk_p2` (Plain8 launch: `kC256 = 128*256`, `eff_unit = 1.0f`):
        //   tok_s    = (amax / 127.0f) * [1.0f exact] * (1.0f / 256.0f)    == (amax / 127.0f) * (1.0f / 256.0f)
        //   centered = 256.0f * (float)tot - (float)(128 * 256) * (float)sum_a
        //   v        = centered * tok_s * sr   (left-assoc), BF16-RNE / F32 store at `m * ld_out + row`
        // are the identical expressions in `k_fitq_plain8_coalesced` (neither path reads `p.unit` for Plain8), and the
        // int32 K-sum is wrapping/associative => bit-identical to Split-K for every M, so `rows_exact` is preserved.
        // `MAGNETO_FITQ_PLAIN8_M1_NOSPLITK=0` restores Split-K.
        static const bool kP8NoSplit = fitq_env_flag_default_on("MAGNETO_FITQ_PLAIN8_M1_NOSPLITK");
        const bool p8_nosplit = kP8NoSplit && p.N >= 2048u && p.K <= 4096u;
        const bool use_splitk = !p.out_is_f32 && splitk_f32_scratch != nullptr &&
                                p.N <= 3456u && p.K >= 1024u && !p8_nosplit;
        if (!use_splitk) {
            const uint32_t gx = avoid_2048_wave_stall((p.N + 7u) / 8u, 1u, 256u);
            if (p.out_is_f32) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_coalesced<true>),
                                   dim3(gx), dim3(256), 0, s,
                                   static_cast<const int8_t*>(a_i8),
                                   static_cast<const float*>(amax_f32),
                                   static_cast<const int32_t*>(sum_a_i32),
                                   static_cast<const uint8_t*>(w_payload),
                                   static_cast<const uint16_t*>(s_row_f16),
                                   y_out, p.M, p.N, p.K, ld_out);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_coalesced<false>),
                                   dim3(gx), dim3(256), 0, s,
                                   static_cast<const int8_t*>(a_i8),
                                   static_cast<const float*>(amax_f32),
                                   static_cast<const int32_t*>(sum_a_i32),
                                   static_cast<const uint8_t*>(w_payload),
                                   static_cast<const uint16_t*>(s_row_f16),
                                   y_out, p.M, p.N, p.K, ld_out);
            }
            return;
        }
    }
    const uint32_t nb = (p.N + 127u) / 128u;
    // Register-resident single-pass M == 1 Plain8 GEMV + fused `rot_out == 128` Hadamard
    // (`MAGNETO_FITQ_PLAIN8_M1_FUSED_ROT128`, default ON for `N >= 4096` / `K in {2048, 4096}`).
    static const bool kP8M1Rot128Fused = fitq_env_flag_default_on("MAGNETO_FITQ_PLAIN8_M1_FUSED_ROT128");
    static const uint32_t kP8M1FusedMinNb = []() -> uint32_t {
        const char* v = std::getenv("MAGNETO_FITQ_PLAIN8_M1_FUSED_MIN_NB");
        if (v == nullptr || v[0] == '\0') return 32u;
        const unsigned long x = std::strtoul(v, nullptr, 10);
        return x > 0ul ? static_cast<uint32_t>(x) : 32u;
    }();
    const int         sp_ov_chk        = g_p8_rot128_sp_override.load(std::memory_order_relaxed);
    const bool        use_m1_reg_rot128 = (sp_ov_chk == 1) || (sp_ov_chk < 0 && kP8M1Rot128Fused);
    if (use_m1_reg_rot128 &&
        p.kind == FitqStorageKind::Plain8 && p.rot_out == 128u &&
        p.M == 1u && (p.N & 127u) == 0u && nb >= kP8M1FusedMinNb && (p.K == 2048u || p.K == 4096u) &&
        out_signs_u32 != nullptr) {
        const uint32_t gx_reg = avoid_2048_wave_stall(nb, 1u, 512u);
        auto launch_reg = [&]<bool OutF32, uint32_t kK>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_rot128_m1_reg<OutF32, kK>),
                               dim3(gx_reg), dim3(512), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               static_cast<const uint8_t*>(w_payload),
                               static_cast<const uint16_t*>(s_row_f16),
                               static_cast<const uint32_t*>(out_signs_u32),
                               y_out, p.N, ld_out, y2, sn);
        };
        if (p.K == 2048u) {
            if (p.out_is_f32) launch_reg.template operator()<true, 2048u>();
            else              launch_reg.template operator()<false, 2048u>();
        } else {
            if (p.out_is_f32) launch_reg.template operator()<true, 4096u>();
            else              launch_reg.template operator()<false, 4096u>();
        }
        return;
    }
    // Optional single-pass Plain8 GEMV + fused `rot_out == 128` Hadamard (`MAGNETO_FITQ_P8_ROT128_SP=1`; default
    // off = Split-K, which saturates all 64 CUs better for c=1 +0.6 tok/s). Cached env with relaxed atomic override.
    static const bool kP8Rot128SpEnv = []() {
        const char* v = std::getenv("MAGNETO_FITQ_P8_ROT128_SP");
        return v != nullptr && v[0] == '1';
    }();
    const int         sp_ov          = g_p8_rot128_sp_override.load(std::memory_order_relaxed);
    const bool        p8_rot128_sp   = (sp_ov < 0) ? kP8Rot128SpEnv : (sp_ov != 0);
    if (p8_rot128_sp && !split_ok &&
        p.kind == FitqStorageKind::Plain8 && p.rot_out == 128u &&
        p.M <= 4u && (p.N & 127u) == 0u && (p.K & 63u) == 0u && p.K <= 4096u &&
        out_signs_u32 != nullptr && nb >= 64u) {
        const uint32_t gx_sp = avoid_2048_wave_stall(nb, 1u, 256u);
        auto launch_sp = [&]<bool OutF32, uint32_t kM>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_rot128_singlepass<OutF32, kM>),
                               dim3(gx_sp), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               static_cast<const uint8_t*>(w_payload),
                               static_cast<const uint16_t*>(s_row_f16),
                               static_cast<const uint32_t*>(out_signs_u32),
                               y_out, p.N, p.K, ld_out);
        };
        auto dispatch_m = [&]<bool OutF32>() {
            switch (p.M) {
                case 1u: launch_sp.template operator()<OutF32, 1u>(); break;
                case 2u: launch_sp.template operator()<OutF32, 2u>(); break;
                case 3u: launch_sp.template operator()<OutF32, 3u>(); break;
                default: launch_sp.template operator()<OutF32, 4u>(); break;
            }
        };
        if (p.out_is_f32) dispatch_m.template operator()<true>();
        else              dispatch_m.template operator()<false>();
        return;
    }
    // Plain8 Split-K (BF16 or F32 output; scratch <= max(4*16*1024, 2*16*3456, 1*16*9216) * 4 B = 576 KiB <= 2 MiB).
    if (p.kind == FitqStorageKind::Plain8 &&
        splitk_f32_scratch != nullptr &&
        p.M <= 16u && p.N <= 9216u && p.K >= 1024u && (p.K % 16u) == 0u) {
        const uint32_t kSplits = (p.N <= 1024u) ? 4u : ((p.N <= 3456u) ? 2u : 1u);
        const uint32_t gx_p1   = avoid_2048_wave_stall((p.N + 7u) / 8u, kSplits, 256u);
        const uint32_t gx_p2   = avoid_2048_wave_stall(nb, p.M, 128u);
        // P17 W3 single-launch fused Split-K (+ epilogue): only when the caller guarantees a zero-initialized counter
        // tail in the scratch, the partials (`kSplits * M * N` int32) stay below `kFitqSplitkCounterOffset` and the
        // `nb` tile counters fit in the 2 MiB scratch.
        if (p.splitk_has_counters && fitq_p8_fused_sk_p17_enabled() &&
            static_cast<uint64_t>(kSplits) * p.M * p.N * sizeof(int32_t) <= kFitqSplitkCounterOffset &&
            kFitqSplitkCounterOffset + static_cast<uint64_t>(nb) * sizeof(uint32_t) <= kFitqDenseSplitkScratchBytes) {
            auto launch_fused = [&]<bool kM1, bool kOutF32>() {
                constexpr uint32_t kThr = kM1 ? 128u : 256u;
                const uint32_t gx_f = avoid_2048_wave_stall((p.N + 7u) / 8u, kSplits, kThr);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_plain8_fused_sk<kM1, kOutF32>),
                                   dim3(gx_f, kSplits), dim3(kThr), 0, s,
                                   static_cast<const int8_t*>(a_i8),
                                   static_cast<const float*>(amax_f32),
                                   static_cast<const int32_t*>(sum_a_i32),
                                   static_cast<const uint8_t*>(w_payload),
                                   static_cast<const uint16_t*>(s_row_f16),
                                   static_cast<const uint32_t*>(out_signs_u32),
                                   y_out,
                                   static_cast<int32_t*>(splitk_f32_scratch),
                                   reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(splitk_f32_scratch) +
                                                               kFitqSplitkCounterOffset),
                                   p.M, p.N, p.K, p.rot_out, kSplits, ld_out, y2, sn);
            };
            if (p8_m1_fast) {
                if (p.out_is_f32) launch_fused.template operator()<true, true>();
                else              launch_fused.template operator()<true, false>();
            } else {
                if (p.out_is_f32) launch_fused.template operator()<false, true>();
                else              launch_fused.template operator()<false, false>();
            }
            return;
        }
        if (p8_m1_fast) {
            const uint32_t gx_p1_2r = avoid_2048_wave_stall((p.N + 7u) / 8u, kSplits, 128u);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_plain8_m1_2row<false, false>),
                               dim3(gx_p1_2r, kSplits), dim3(128), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               static_cast<const uint8_t*>(w_payload),
                               static_cast<const uint16_t*>(s_row_f16),
                               static_cast<int32_t*>(splitk_f32_scratch),
                               y_out, p.N, p.K, kSplits);
        } else {
            hipLaunchKernelGGL(k_fitq_dense_plain8_splitk_p1,
                               dim3(gx_p1, kSplits), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const uint8_t*>(w_payload),
                               static_cast<int32_t*>(splitk_f32_scratch),
                               p.M, p.N, p.K, kSplits);
        }
        const int32_t c256_p8 = 128 * 256;
        const float   unit_p8 = 1.0f;
        hipLaunchKernelGGL(k_fitq_dense_splitk_p2,
                           dim3(gx_p2, p.M), dim3(128), 0, s,
                           static_cast<const int32_t*>(splitk_f32_scratch),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           static_cast<const uint16_t*>(s_row_f16),
                           static_cast<const uint32_t*>(out_signs_u32),
                           y_out,
                           p.M, p.N, p.rot_out, kSplits, ld_out,
                           c256_p8, unit_p8, p.out_is_f32, y2, sn);
        return;
    }
    // Packed (t2..t6) Split-K (scratch <= max(4*8*8192, 2*16*8192)*4 B = 1.0 MiB <= 2 MiB).
    if (p.kind == FitqStorageKind::Packed &&
        splitk_f32_scratch != nullptr &&
        p.M <= 16u && p.N <= 8192u && p.K >= 1024u && (p.K % 64u) == 0u) {
        const uint32_t kSplits = (p.N <= 2048u) ? 4u : ((p.N <= 4096u) ? 2u : ((p.M <= 8u) ? 4u : 2u));
        const uint32_t gx_p1   = avoid_2048_wave_stall(nb, kSplits, 256u);
        const uint32_t gx_p2   = avoid_2048_wave_stall(nb, p.M, 128u);
        // LDS-staged activations iff all `M` slices of the largest split fit (`K % 64 == 0`, splits in {2, 4}).
        const uint32_t nt_k_h        = p.K >> 4;
        const uint32_t chunk_h       = nt_k_h / kSplits;
        const uint32_t max_slice_h   = (nt_k_h - (kSplits - 1u) * chunk_h) << 4;
        const bool     dense_use_lds = fitq_dense_lds_a_enabled() &&
                                       static_cast<uint64_t>(p.M) * max_slice_h <= kFitqDenseALdsBytes;
        // P17 W4 single-launch fused Split-K (+ epilogue): only when the caller guarantees a zero-initialized counter tail in
        // the scratch, the partials (`kSplits * M * N` int32) stay below `kFitqSplitkCounterOffset` and the `nb` tile counters
        // fit in the 2 MiB scratch (same predicate as the Plain8 fused path).
        const bool packed_fused = p.splitk_has_counters && fitq_packed_fused_sk_p17_enabled() &&
                                  static_cast<uint64_t>(kSplits) * p.M * p.N * sizeof(int32_t) <= kFitqSplitkCounterOffset &&
                                  kFitqSplitkCounterOffset + static_cast<uint64_t>(nb) * sizeof(uint32_t) <= kFitqDenseSplitkScratchBytes;
        auto run_sk = [&]<int CT>() {
            if (packed_fused) {
                auto launch_pf = [&]<bool kLdsA>() {
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_packed_fused_sk<CT, kLdsA>),
                                       dim3(gx_p1, kSplits), dim3(256), 0, s,
                                       static_cast<const int8_t*>(a_i8),
                                       static_cast<const uint32_t*>(w_payload),
                                       static_cast<const float*>(amax_f32),
                                       static_cast<const int32_t*>(sum_a_i32),
                                       static_cast<const uint16_t*>(s_row_f16),
                                       static_cast<const uint32_t*>(out_signs_u32),
                                       y_out, y2,
                                       static_cast<int32_t*>(splitk_f32_scratch),
                                       reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(splitk_f32_scratch) +
                                                                   kFitqSplitkCounterOffset),
                                       p.M, p.N, p.K, p.rot_out, kSplits, ld_out, p.unit, p.out_is_f32, sn);
                };
                if (dense_use_lds) launch_pf.template operator()<true>();
                else               launch_pf.template operator()<false>();
                return;
            }
            if (dense_use_lds) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_packed_splitk_p1<CT, true>),
                                   dim3(gx_p1, kSplits), dim3(256), 0, s,
                                   static_cast<const int8_t*>(a_i8),
                                   static_cast<const uint32_t*>(w_payload),
                                   static_cast<int32_t*>(splitk_f32_scratch),
                                   p.M, p.N, p.K, kSplits);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_packed_splitk_p1<CT, false>),
                                   dim3(gx_p1, kSplits), dim3(256), 0, s,
                                   static_cast<const int8_t*>(a_i8),
                                   static_cast<const uint32_t*>(w_payload),
                                   static_cast<int32_t*>(splitk_f32_scratch),
                                   p.M, p.N, p.K, kSplits);
            }
            const int32_t c256 = FitqTraits<CT>::kC256;
            const float   eff_unit = p.unit;
            hipLaunchKernelGGL(k_fitq_dense_splitk_p2,
                               dim3(gx_p2, p.M), dim3(128), 0, s,
                               static_cast<const int32_t*>(splitk_f32_scratch),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               static_cast<const uint16_t*>(s_row_f16),
                               static_cast<const uint32_t*>(out_signs_u32),
                               y_out,
                               p.M, p.N, p.rot_out, kSplits, ld_out,
                               c256, eff_unit, p.out_is_f32, y2, sn);
        };
        switch (p.code) {
            case FitqCodeType::T2:   run_sk.template operator()<0>(); break;
            case FitqCodeType::T2P5: run_sk.template operator()<1>(); break;
            case FitqCodeType::T3:   run_sk.template operator()<2>(); break;
            case FitqCodeType::T3P5: run_sk.template operator()<3>(); break;
            case FitqCodeType::T4:   run_sk.template operator()<4>(); break;
            case FitqCodeType::T5:   run_sk.template operator()<5>(); break;
            case FitqCodeType::T6:   run_sk.template operator()<6>(); break;
            default: break; // unknown code: no-op, same as the single-pass dispatch below
        }
        return;
    }
    const uint32_t gx = avoid_2048_wave_stall(nb, 1u, 256u);
    auto run = [&]<int CT, bool IS_P8>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a8_simt<CT, IS_P8>),
                           dim3(gx), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           w_payload,
                           static_cast<const uint16_t*>(s_row_f16),
                           static_cast<const uint32_t*>(out_signs_u32),
                           y_out,
                           p.M, p.N, p.K, p.rot_out, p.unit, p.out_is_f32, ld_out, y2, sn);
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

void launch_fitq_dense_a16_simt(void* stream,
                                const void* x_rot_f32,
                                const void* w_payload,
                                const void* s_row_f16,
                                const void* out_signs_u32,
                                void* y_bf16_out,
                                const FitqDenseParams& p) {
    if (p.M == 0u || p.N == 0u || p.K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = avoid_2048_wave_stall((p.N + 127u) / 128u, 1u, 256u);
    auto run = [&]<int CT, bool IS_P8>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_a16_simt<CT, IS_P8>),
                           dim3(gx), dim3(256), 0, s,
                           static_cast<const float*>(x_rot_f32),
                           w_payload,
                           static_cast<const uint16_t*>(s_row_f16),
                           static_cast<const uint32_t*>(out_signs_u32),
                           static_cast<uint16_t*>(y_bf16_out),
                           p.M, p.N, p.K, p.rot_out, p.unit);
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

void launch_fitq_moe_w13_a8_simt(void* stream,
                                 const void* a_i8,
                                 const void* amax_f32,
                                 const void* sum_a_i32,
                                 const void* expert_ids_i32,
                                 const void* expert_wts_f32,
                                 const void* w13_payload,
                                 const void* w13_srow_f16,
                                 const void* w13_osigns_u32,
                                 const void* w2_sign_in_u32,
                                 uint32_t w2_rot_in,
                                 void* mid_bf16_tmp,
                                 void* mid_a8_out,
                                 void* mid_amax_out,
                                 void* mid_suma_out,
                                 const FitqMoeParams& p) {
    if (p.num_rows == 0u || p.topk == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t total_pairs = p.num_rows * p.topk;
    const uint32_t gx = (p.inter_size + 127u) / 128u;
    auto run = [&]<int CT, bool IS_P8>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_a8_simt<CT, IS_P8>),
                           dim3(gx, total_pairs), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const float*>(expert_wts_f32),
                           w13_payload,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           p.num_rows, p.topk, p.hidden_size, p.inter_size,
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
    launch_fitq_rotate_quant_a8_expert(stream, mid_bf16_tmp, expert_ids_i32,
                                       /*is_grouped_off=*/false, p.num_experts,
                                       w2_sign_in_u32, mid_a8_out, mid_amax_out, mid_suma_out,
                                       total_pairs, p.inter_size, w2_rot_in);
}

void launch_fitq_moe_w2_a8_simt(void* stream,
                                const void* mid_a8,
                                const void* mid_amax,
                                const void* mid_suma,
                                const void* expert_ids_i32,
                                const void* w2_payload,
                                const void* w2_srow_f16,
                                const void* w2_osigns_u32,
                                void* y_pair_bf16_out,
                                const FitqMoeParams& p) {
    if (p.num_rows == 0u || p.topk == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t total_pairs = p.num_rows * p.topk;
    const uint32_t gx = (p.hidden_size + 127u) / 128u;
    auto run = [&]<int CT, bool IS_P8>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_a8_simt<CT, IS_P8>),
                           dim3(gx, total_pairs), dim3(256), 0, s,
                           static_cast<const int8_t*>(mid_a8),
                           static_cast<const float*>(mid_amax),
                           static_cast<const int32_t*>(mid_suma),
                           static_cast<const int32_t*>(expert_ids_i32),
                           w2_payload,
                           static_cast<const uint16_t*>(w2_srow_f16),
                           static_cast<const uint32_t*>(w2_osigns_u32),
                           static_cast<uint16_t*>(y_pair_bf16_out),
                           p.num_rows, p.topk, p.hidden_size, p.inter_size,
                           p.rot_out, p.unit);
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

void launch_fitq_embed_lookup(void* stream,
                              const void* token_ids_i32,
                              const void* table_payload,
                              const void* scale_f16,
                              void* out_ptr,
                              uint32_t num_tokens,
                              uint32_t vocab_rows,
                              uint32_t d,
                              FitqStorageKind kind,
                              FitqCodeType code,
                              float unit,
                              bool out_is_f32) {
    if (num_tokens == 0u || d == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (kind == FitqStorageKind::Int8Row) {
        hipLaunchKernelGGL(k_fitq_embed_int8row,
                           dim3(num_tokens), dim3(256), 0, s,
                           static_cast<const int32_t*>(token_ids_i32),
                           static_cast<const uint8_t*>(table_payload),
                           static_cast<const uint16_t*>(scale_f16),
                           out_ptr, num_tokens, vocab_rows, d, out_is_f32);
        return;
    }
    if (kind == FitqStorageKind::PackedRow) {
        const uint32_t stride = fitq_packedrow_stride_words(code, d);
        auto run = [&]<int CT>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_embed_packedrow<CT>),
                               dim3(num_tokens), dim3(256), 0, s,
                               static_cast<const int32_t*>(token_ids_i32),
                               static_cast<const uint32_t*>(table_payload),
                               static_cast<const uint16_t*>(scale_f16),
                               out_ptr, num_tokens, vocab_rows, d, stride, unit, out_is_f32);
        };
        switch (code) {
            case FitqCodeType::T2:   run.template operator()<0>(); break;
            case FitqCodeType::T2P5: run.template operator()<1>(); break;
            case FitqCodeType::T3:   run.template operator()<2>(); break;
            case FitqCodeType::T3P5: run.template operator()<3>(); break;
            case FitqCodeType::T4:   run.template operator()<4>(); break;
            case FitqCodeType::T5:   run.template operator()<5>(); break;
            case FitqCodeType::T6:   run.template operator()<6>(); break;
            default: break;
        }
    }
}

void launch_fitq_moe_w13_het_a8_simt(void* stream,
                                     const void* a_i8,
                                     const void* amax_f32,
                                     const void* sum_a_i32,
                                     const void* expert_ids_i32,
                                     const void* expert_wts_f32,
                                     const void* w13_slab_u32,
                                     const FitqExpertDesc* w13_descs_dev,
                                     uint32_t w13_code_mask,
                                     const void* w13_srow_f16,
                                     const void* w13_osigns_u32,
                                     const void* w2_sign_in_u32,
                                     uint32_t w2_rot_in,
                                     void* mid_bf16_tmp,
                                     void* mid_a8_out,
                                     void* mid_amax_out,
                                     void* mid_suma_out,
                                     const FitqMoeParams& p,
                                     void* splitk_ws,
                                     const FitqBf16SharedArgs* shared) {
    if (p.num_rows == 0u || p.topk == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t total_pairs = p.num_rows * p.topk;
    const uint32_t gx = (p.inter_size + 127u) / 128u;
    const bool do_shared = fitq_bf16_shared_fuse_eligible(shared, p.num_rows, p.hidden_size);
    auto make_sh_gu = [&](uint32_t z_stride) -> FitqSimtSharedGateUpArgs {
        FitqSimtSharedGateUpArgs a{};
        a.x               = static_cast<const uint16_t*>(shared->x_bf16);
        a.gw              = static_cast<const uint16_t*>(shared->gate_w);
        a.uw              = static_cast<const uint16_t*>(shared->up_w);
        a.ginp            = static_cast<const uint16_t*>(shared->gate_inp);
        a.mid             = static_cast<uint16_t*>(shared->mid_bf16);
        a.sg              = static_cast<float*>(shared->sg_f32);
        a.T               = p.num_rows;
        a.Is              = shared->Is;
        a.routed_gy_limit = total_pairs;
        a.gx_routed       = gx;
        a.z_stride        = z_stride;
        return a;
    };
    if (splitk_ws != nullptr && p.num_rows <= 5u && (p.inter_size == 256u || p.inter_size == 512u) &&
        p.activation == FitqMoeActivation::SiluSwiglu && p.rot_out == 128u && w2_rot_in == 256u &&
        w13_osigns_u32 != nullptr && w2_sign_in_u32 != nullptr && p.topk == 8u) {
        static const uint32_t kQ4R1Splits256 = []() {
            const char* v = std::getenv("MAGNETO_FITQ_MOE_SPLITK_R1_Q4_W13");
            if (v != nullptr && v[0] != '\0') {
                const unsigned long x = std::strtoul(v, nullptr, 10);
                if (x >= 1ul && x <= 16ul) return static_cast<uint32_t>(x);
            }
            return 12u;  // 2*8*12 = 192 blocks = 1536 waves (clear of 2048 stall), 24 waves/CU on R9700
        }();
        // `I == 512` (`c == 1`): `MAGNETO_FITQ_MOE_SPLITK_R1_Q4_W13_512` (1..16, default 6).
        static const uint32_t kQ4R1Splits512 = []() {
            const char* v = std::getenv("MAGNETO_FITQ_MOE_SPLITK_R1_Q4_W13_512");
            if (v != nullptr && v[0] != '\0') {
                const unsigned long x = std::strtoul(v, nullptr, 10);
                if (x >= 1ul && x <= 16ul) return static_cast<uint32_t>(x);
            }
            return 6u;
        }();
        const uint32_t kSplits = (p.inter_size == 256u)
            ? ((p.num_rows == 1u) ? kQ4R1Splits256 : ((p.num_rows == 2u) ? 8u : 4u))
            : ((p.num_rows == 1u) ? kQ4R1Splits512 : ((p.num_rows == 2u) ? 4u : 2u));
        const uint32_t gx_p1 = avoid_2048_wave_stall(gx, total_pairs * kSplits, 256u);
        uint32_t gy_sh = total_pairs;
        FitqSimtSharedGateUpArgs sh_dev{};
        if (do_shared) {
            const uint32_t sh_blocks = (p.num_rows == 1u) ? ((shared->Is + 4u) / 4u) : ((shared->Is + 2u) / 2u);
            const uint32_t per_y     = gx * kSplits;
            const uint32_t sh_gy     = (sh_blocks + per_y - 1u) / per_y;
            gy_sh                    = fitq_avoid_2048_stall_gy(gx, total_pairs + sh_gy, kSplits, 8u);
            sh_dev                   = make_sh_gu(kSplits);
            g_shared_fuse_p24_w13_launches.fetch_add(1u, std::memory_order_relaxed);
        }
        auto launch_p1 = [&]<bool L, bool NT, uint32_t kMode>() {
            if (do_shared) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_simt_splitk_p1_shared<L, NT, kMode>),
                                   dim3(gx, gy_sh, kSplits), dim3(256), 0, s,
                                   static_cast<const int8_t*>(a_i8),
                                   static_cast<const int32_t*>(expert_ids_i32),
                                   static_cast<const uint32_t*>(w13_slab_u32),
                                   w13_descs_dev,
                                   static_cast<int32_t*>(splitk_ws),
                                   p.num_rows, p.topk, p.hidden_size, p.inter_size, kSplits, sh_dev);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_simt_splitk_p1<L, NT, kMode>),
                                   dim3(gx_p1, total_pairs, kSplits), dim3(256), 0, s,
                                   static_cast<const int8_t*>(a_i8),
                                   static_cast<const int32_t*>(expert_ids_i32),
                                   static_cast<const uint32_t*>(w13_slab_u32),
                                   w13_descs_dev,
                                   static_cast<int32_t*>(splitk_ws),
                                   p.num_rows, p.topk, p.hidden_size, p.inter_size, kSplits);
            }
        };
        const bool lds_a_p1 = fitq_w13_lds_a_fits(p.hidden_size, kSplits);
        if (fitq_dec_nt_p17_enabled()) {
            if (lds_a_p1) launch_p1.template operator()<true, true, 0u>();
            else          launch_p1.template operator()<false, true, 0u>();
        } else {
            switch (fitq_t46_simt_mode(w13_code_mask)) {
                case 1u:
                    if (lds_a_p1) launch_p1.template operator()<true, false, 1u>();
                    else          launch_p1.template operator()<false, false, 1u>();
                    break;
                case 2u:
                    if (lds_a_p1) launch_p1.template operator()<true, false, 2u>();
                    else          launch_p1.template operator()<false, false, 2u>();
                    break;
                case 3u:
                    if (lds_a_p1) launch_p1.template operator()<true, false, 3u>();
                    else          launch_p1.template operator()<false, false, 3u>();
                    break;
                default:
                    if (lds_a_p1) launch_p1.template operator()<true, false, 0u>();
                    else          launch_p1.template operator()<false, false, 0u>();
                    break;
            }
        }
        if (p.inter_size == 256u) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_simt_splitk_p2_quant_rot256<1u>),
                               dim3(total_pairs), dim3(32), 0, s,
                               static_cast<const int32_t*>(splitk_ws),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               static_cast<const int32_t*>(expert_ids_i32),
                               static_cast<const float*>(expert_wts_f32),
                               w13_descs_dev,
                               static_cast<const uint16_t*>(w13_srow_f16),
                               static_cast<const uint32_t*>(w13_osigns_u32),
                               static_cast<const uint32_t*>(w2_sign_in_u32),
                               static_cast<int8_t*>(mid_a8_out),
                               static_cast<float*>(mid_amax_out),
                               static_cast<int32_t*>(mid_suma_out),
                               p.num_rows, p.topk, kSplits);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_simt_splitk_p2_quant_rot256<2u>),
                               dim3(total_pairs), dim3(64), 0, s,
                               static_cast<const int32_t*>(splitk_ws),
                               static_cast<const float*>(amax_f32),
                               static_cast<const int32_t*>(sum_a_i32),
                               static_cast<const int32_t*>(expert_ids_i32),
                               static_cast<const float*>(expert_wts_f32),
                               w13_descs_dev,
                               static_cast<const uint16_t*>(w13_srow_f16),
                               static_cast<const uint32_t*>(w13_osigns_u32),
                               static_cast<const uint32_t*>(w2_sign_in_u32),
                               static_cast<int8_t*>(mid_a8_out),
                               static_cast<float*>(mid_amax_out),
                               static_cast<int32_t*>(mid_suma_out),
                               p.num_rows, p.topk, kSplits);
        }
        return;
    }
    if (!do_shared && splitk_ws != nullptr && p.num_rows <= 5u && p.inter_size == 1152u &&
        p.activation == FitqMoeActivation::SituCapped && // p2_quant epilogue is SiTU-only

        p.rot_out == 128u && w2_rot_in == 128u &&
        w13_osigns_u32 != nullptr && w2_sign_in_u32 != nullptr) {
        static const uint32_t kR1Splits = []() {
            const char* v = std::getenv("MAGNETO_FITQ_MOE_SPLITK_R1_W13");
            if (v != nullptr && v[0] != '\0') {
                const unsigned long x = std::strtoul(v, nullptr, 10);
                if (x >= 1ul && x <= 16ul) return static_cast<uint32_t>(x);
            }
            return 8u; // 9*8*8 = 576 blocks = exact 9.000 blocks/CU on 64-CU R9700!
        }();
        const uint32_t kSplits = (p.num_rows == 1u) ? kR1Splits : ((p.num_rows == 2u) ? 4u : 2u);
        const uint32_t gx_p1 = avoid_2048_wave_stall(gx, total_pairs * kSplits, 256u);
        auto launch_p1 = [&]<bool L, bool NT, uint32_t kMode>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_simt_splitk_p1<L, NT, kMode>),
                               dim3(gx_p1, total_pairs, kSplits), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const int32_t*>(expert_ids_i32),
                               static_cast<const uint32_t*>(w13_slab_u32),
                               w13_descs_dev,
                               static_cast<int32_t*>(splitk_ws),
                               p.num_rows, p.topk, p.hidden_size, p.inter_size, kSplits);
        };
        const bool lds_a_p1 = fitq_w13_lds_a_fits(p.hidden_size, kSplits);
        if (fitq_dec_nt_p17_enabled()) {
            if (lds_a_p1) launch_p1.template operator()<true, true, 0u>();
            else          launch_p1.template operator()<false, true, 0u>();
        } else {
            switch (fitq_t46_simt_mode(w13_code_mask)) {
                case 1u:
                    if (lds_a_p1) launch_p1.template operator()<true, false, 1u>();
                    else          launch_p1.template operator()<false, false, 1u>();
                    break;
                case 2u:
                    if (lds_a_p1) launch_p1.template operator()<true, false, 2u>();
                    else          launch_p1.template operator()<false, false, 2u>();
                    break;
                case 3u:
                    if (lds_a_p1) launch_p1.template operator()<true, false, 3u>();
                    else          launch_p1.template operator()<false, false, 3u>();
                    break;
                default:
                    if (lds_a_p1) launch_p1.template operator()<true, false, 0u>();
                    else          launch_p1.template operator()<false, false, 0u>();
                    break;
            }
        }
        hipLaunchKernelGGL(k_fitq_moe_w13_het_simt_splitk_p2_quant,
                           dim3(total_pairs), dim3(288), 0, s,
                           static_cast<const int32_t*>(splitk_ws),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const float*>(expert_wts_f32),
                           w13_descs_dev,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<const uint32_t*>(w2_sign_in_u32),
                           static_cast<int8_t*>(mid_a8_out),
                           static_cast<float*>(mid_amax_out),
                           static_cast<int32_t*>(mid_suma_out),
                           p.num_rows, p.topk, kSplits, p.gate_cap, p.up_cap);
        return;
    }
    if (do_shared) {
        const uint32_t sh_blocks = (p.num_rows == 1u) ? ((shared->Is + 4u) / 4u) : ((shared->Is + 2u) / 2u);
        const uint32_t sh_gy     = (sh_blocks + gx - 1u) / gx;
        const uint32_t gy_sh     = fitq_avoid_2048_stall_gy(gx, total_pairs + sh_gy, 1u, 8u);
        const FitqSimtSharedGateUpArgs sh_dev = make_sh_gu(1u);
        g_shared_fuse_p24_w13_launches.fetch_add(1u, std::memory_order_relaxed);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_a8_simt_all<true>),
                           dim3(gx, gy_sh), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const float*>(expert_wts_f32),
                           static_cast<const uint32_t*>(w13_slab_u32),
                           w13_descs_dev,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           p.num_rows, p.topk, p.hidden_size, p.inter_size,
                           p.rot_out, p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation), sh_dev);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_a8_simt_all<false>),
                           dim3(gx, total_pairs), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const float*>(expert_wts_f32),
                           static_cast<const uint32_t*>(w13_slab_u32),
                           w13_descs_dev,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<uint16_t*>(mid_bf16_tmp),
                           p.num_rows, p.topk, p.hidden_size, p.inter_size,
                           p.rot_out, p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation));
    }

    launch_fitq_rotate_quant_a8_expert(stream, mid_bf16_tmp, expert_ids_i32,
                                       /*is_grouped_off=*/false, p.num_experts,
                                       w2_sign_in_u32, mid_a8_out, mid_amax_out, mid_suma_out,
                                       total_pairs, p.inter_size, w2_rot_in);
}

void launch_fitq_moe_w2_het_a8_simt_combine(void* stream,
                                            const void* mid_a8,
                                            const void* mid_amax,
                                            const void* mid_suma,
                                            const void* expert_ids_i32,
                                            const void* w2_slab_u32,
                                            const FitqExpertDesc* w2_descs_dev,
                                            uint32_t w2_code_mask,
                                            const void* w2_srow_f16,
                                            const void* w2_osigns_u32,
                                            void* splitk_ws,
                                            void* out_ptr,
                                            const FitqMoeParams& p,
                                            bool out_is_f32,
                                            const FitqBf16SharedArgs* shared) {
    if (p.num_rows == 0u || p.topk == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t total_pairs = p.num_rows * p.topk;
    const uint32_t gx = (p.hidden_size + 127u) / 128u;
    const bool do_shared = fitq_bf16_shared_fuse_eligible(shared, p.num_rows, p.hidden_size);
    FitqSimtSharedDownArgs sh_dev{};
    uint32_t sh_nj = 1u;
    if (do_shared) {
        sh_dev.mid           = static_cast<const uint16_t*>(shared->mid_bf16);
        sh_dev.sg            = static_cast<const float*>(shared->sg_f32);
        sh_dev.down_w        = static_cast<const uint16_t*>(shared->down_w);
        sh_dev.sh_out        = shared->sh_out;
        sh_dev.Is            = shared->Is;
        sh_dev.sh_out_is_f32 = shared->sh_out_is_f32 ? 1u : 0u;
        sh_nj                = (shared->Is <= 256u) ? 1u : 2u;
    }
    static const uint32_t kR1Splits = []() {
        const char* v = std::getenv("MAGNETO_FITQ_MOE_SPLITK_R1_W2");
        if (v != nullptr && v[0] != '\0') {
            const unsigned long x = std::strtoul(v, nullptr, 10);
            if (x >= 1ul && x <= 16ul) return static_cast<uint32_t>(x);
        }
        return 4u; // 18*8*4 = 576 blocks = exact 9.000 blocks/CU on 64-CU R9700!
    }();
    // `H == 2048 && I == 512` (`c == 1`): `MAGNETO_FITQ_MOE_SPLITK_R1_W2_512` (1..16, default 3 => 16*8*3 = 384 blocks).
    static const uint32_t kR1Splits2048x512 = []() {
        const char* v = std::getenv("MAGNETO_FITQ_MOE_SPLITK_R1_W2_512");
        if (v != nullptr && v[0] != '\0') {
            const unsigned long x = std::strtoul(v, nullptr, 10);
            if (x >= 1ul && x <= 16ul) return static_cast<uint32_t>(x);
        }
        return 3u;
    }();
    const uint32_t kR1SplitsSel = (p.hidden_size == 2048u && p.inter_size == 512u) ? kR1Splits2048x512 : kR1Splits;
    const uint32_t kSplits = (p.num_rows == 1u) ? kR1SplitsSel : ((p.num_rows == 2u) ? 2u : 1u);
    const uint32_t gx_p1   = avoid_2048_wave_stall(gx, total_pairs * kSplits, 256u);
    // Optional single-pass `w2 + combine` (`MAGNETO_FITQ_W2_SINGLEPASS=1` => R in [1..4]; `0`/unset => default
    // 2-launch Split-K path, which saturates all 64 CUs better for K=512: +6.6 tok/s on 1x c=1).
    static const uint32_t kSpMinR = []() {
        const char* v = std::getenv("MAGNETO_FITQ_W2_SINGLEPASS");
        if (v != nullptr && v[0] != '\0') {
            const unsigned long x = std::strtoul(v, nullptr, 10);
            return static_cast<uint32_t>(x > 8ul ? 8ul : x);
        }
        return 0u;
    }();
    if (kSpMinR >= 1u && p.num_rows >= kSpMinR && p.num_rows <= 4u && p.topk == 8u &&
        p.inter_size != 0u && p.inter_size <= kFitqW2SpMaxI && (p.inter_size & 15u) == 0u) {
        const uint32_t gx_sp = avoid_2048_wave_stall(gx, p.num_rows, 256u); // 8*gx*R waves, far below 2048
        if (do_shared) {
            g_shared_fuse_p24_down_launches.fetch_add(1u, std::memory_order_relaxed);
            if (sh_nj == 1u) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_simt_fused_combine<true, 1u>),
                                   dim3(gx_sp, p.num_rows), dim3(256), 0, s,
                                   static_cast<const int8_t*>(mid_a8),
                                   static_cast<const float*>(mid_amax),
                                   static_cast<const int32_t*>(mid_suma),
                                   static_cast<const int32_t*>(expert_ids_i32),
                                   static_cast<const uint32_t*>(w2_slab_u32),
                                   w2_descs_dev,
                                   static_cast<const uint16_t*>(w2_srow_f16),
                                   static_cast<const uint32_t*>(w2_osigns_u32),
                                   out_ptr,
                                   p.num_rows, p.hidden_size, p.inter_size, out_is_f32, sh_dev);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_simt_fused_combine<true, 2u>),
                                   dim3(gx_sp, p.num_rows), dim3(256), 0, s,
                                   static_cast<const int8_t*>(mid_a8),
                                   static_cast<const float*>(mid_amax),
                                   static_cast<const int32_t*>(mid_suma),
                                   static_cast<const int32_t*>(expert_ids_i32),
                                   static_cast<const uint32_t*>(w2_slab_u32),
                                   w2_descs_dev,
                                   static_cast<const uint16_t*>(w2_srow_f16),
                                   static_cast<const uint32_t*>(w2_osigns_u32),
                                   out_ptr,
                                   p.num_rows, p.hidden_size, p.inter_size, out_is_f32, sh_dev);
            }
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_simt_fused_combine<false, 1u>),
                               dim3(gx_sp, p.num_rows), dim3(256), 0, s,
                               static_cast<const int8_t*>(mid_a8),
                               static_cast<const float*>(mid_amax),
                               static_cast<const int32_t*>(mid_suma),
                               static_cast<const int32_t*>(expert_ids_i32),
                               static_cast<const uint32_t*>(w2_slab_u32),
                               w2_descs_dev,
                               static_cast<const uint16_t*>(w2_srow_f16),
                               static_cast<const uint32_t*>(w2_osigns_u32),
                               out_ptr,
                               p.num_rows, p.hidden_size, p.inter_size, out_is_f32);
        }
        return;
    }
    auto launch_w2_p1 = [&]<bool NT, uint32_t kMode>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_simt_splitk_p1<NT, kMode>),
                           dim3(gx_p1, total_pairs, kSplits), dim3(256), 0, s,
                           static_cast<const int8_t*>(mid_a8),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const uint32_t*>(w2_slab_u32),
                           w2_descs_dev,
                           static_cast<int32_t*>(splitk_ws),
                           p.num_rows, p.topk, p.hidden_size, p.inter_size, kSplits);
    };
    if (fitq_dec_nt_p17_enabled()) {
        launch_w2_p1.template operator()<true, 0u>();
    } else {
        switch (fitq_t46_simt_mode(w2_code_mask)) {
            case 1u: launch_w2_p1.template operator()<false, 1u>(); break;
            case 2u: launch_w2_p1.template operator()<false, 2u>(); break;
            case 3u: launch_w2_p1.template operator()<false, 3u>(); break;
            default: launch_w2_p1.template operator()<false, 0u>(); break;
        }
    }
    if (do_shared) {
        g_shared_fuse_p24_down_launches.fetch_add(1u, std::memory_order_relaxed);
        const uint32_t gx_p2 = avoid_2048_wave_stall(gx, p.num_rows, 256u);
        if (sh_nj == 1u) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_simt_splitk_p2_combine<true, 1u>),
                               dim3(gx_p2, p.num_rows), dim3(256), 0, s,
                               static_cast<const int32_t*>(splitk_ws),
                               static_cast<const float*>(mid_amax),
                               static_cast<const int32_t*>(mid_suma),
                               static_cast<const int32_t*>(expert_ids_i32),
                               w2_descs_dev,
                               static_cast<const uint16_t*>(w2_srow_f16),
                               static_cast<const uint32_t*>(w2_osigns_u32),
                               out_ptr,
                               p.num_rows, p.hidden_size, kSplits, out_is_f32, sh_dev);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_simt_splitk_p2_combine<true, 2u>),
                               dim3(gx_p2, p.num_rows), dim3(256), 0, s,
                               static_cast<const int32_t*>(splitk_ws),
                               static_cast<const float*>(mid_amax),
                               static_cast<const int32_t*>(mid_suma),
                               static_cast<const int32_t*>(expert_ids_i32),
                               w2_descs_dev,
                               static_cast<const uint16_t*>(w2_srow_f16),
                               static_cast<const uint32_t*>(w2_osigns_u32),
                               out_ptr,
                               p.num_rows, p.hidden_size, kSplits, out_is_f32, sh_dev);
        }
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_simt_splitk_p2_combine<false, 1u>),
                           dim3(gx, p.num_rows), dim3(256), 0, s,
                           static_cast<const int32_t*>(splitk_ws),
                           static_cast<const float*>(mid_amax),
                           static_cast<const int32_t*>(mid_suma),
                           static_cast<const int32_t*>(expert_ids_i32),
                           w2_descs_dev,
                           static_cast<const uint16_t*>(w2_srow_f16),
                           static_cast<const uint32_t*>(w2_osigns_u32),
                           out_ptr,
                           p.num_rows, p.hidden_size, kSplits, out_is_f32);
    }
}

void launch_fitq_moe_w2_het_a8_simt(void* stream,
                                    const void* mid_a8,
                                    const void* mid_amax,
                                    const void* mid_suma,
                                    const void* expert_ids_i32,
                                    const void* w2_slab_u32,
                                    const FitqExpertDesc* w2_descs_dev,
                                    uint32_t w2_code_mask,
                                    const void* w2_srow_f16,
                                    const void* w2_osigns_u32,
                                    void* y_pair_bf16_out,
                                    const FitqMoeParams& p) {
    if (p.num_rows == 0u || p.topk == 0u) return;
    (void)w2_code_mask;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t total_pairs = p.num_rows * p.topk;
    const uint32_t gx = (p.hidden_size + 127u) / 128u;
    hipLaunchKernelGGL(k_fitq_moe_w2_het_a8_simt_all,
                       dim3(gx, total_pairs), dim3(256), 0, s,
                       static_cast<const int8_t*>(mid_a8),
                       static_cast<const float*>(mid_amax),
                       static_cast<const int32_t*>(mid_suma),
                       static_cast<const int32_t*>(expert_ids_i32),
                       static_cast<const uint32_t*>(w2_slab_u32),
                       w2_descs_dev,
                       static_cast<const uint16_t*>(w2_srow_f16),
                       static_cast<const uint32_t*>(w2_osigns_u32),
                       static_cast<uint16_t*>(y_pair_bf16_out),
                       p.num_rows, p.topk, p.hidden_size, p.inter_size,
                       p.rot_out);
}

void launch_fitq_moe_combine_bf16(void* stream,
                                  const void* y_pair_bf16,
                                  void* out_bf16,
                                  uint32_t num_rows,
                                  uint32_t topk,
                                  uint32_t hidden_size) {
    if (num_rows == 0u || hidden_size == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if ((hidden_size & 7u) == 0u) {
        const uint32_t h8  = hidden_size >> 3;
        const uint32_t blk = (h8 <= 288u) ? 288u : 256u;
        const uint32_t gx  = (h8 + blk - 1u) / blk;
        hipLaunchKernelGGL(k_fitq_moe_combine_bf16_vec8,
                           dim3(gx, num_rows), dim3(blk), 0, s,
                           static_cast<const uint16_t*>(y_pair_bf16),
                           static_cast<uint16_t*>(out_bf16),
                           num_rows, topk, hidden_size);
        return;
    }
    const uint32_t gx = (hidden_size + 255u) / 256u;
    hipLaunchKernelGGL(k_fitq_moe_combine_bf16,
                       dim3(gx, num_rows), dim3(256), 0, s,
                       static_cast<const uint16_t*>(y_pair_bf16),
                       static_cast<uint16_t*>(out_bf16),
                       num_rows, topk, hidden_size);
}

void launch_fitq_moe_group_prep(void* stream,
                                const void* expert_ids_i32,
                                void* counts_i32,
                                void* off_i32,
                                void* tok_pair_pos_i32,
                                void* sorted_src_pair_i32,
                                uint32_t num_rows,
                                uint32_t num_experts,
                                uint32_t topk,
                                uint32_t ep_lo,
                                uint32_t ep_hi) {
    const uint32_t total_pairs = num_rows * topk;
    if (total_pairs == 0u || num_experts == 0u) return;
    const uint32_t hi = (ep_hi == 0u || ep_hi > num_experts) ? num_experts : ep_hi;
    hipStream_t s = static_cast<hipStream_t>(stream);
    // P17 W4: deterministic atomic-free single-block prep for E == 256 (replaces the 4-launch path below).
    if (num_experts == 256u && total_pairs <= 512u && ep_lo == 0u && hi == 256u &&
        fitq_moe_prep_e256_p17_enabled()) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_group_prep_e256_fused<false>), dim3(1), dim3(256), 0, s,
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<int32_t*>(off_i32),
                           static_cast<int32_t*>(tok_pair_pos_i32),
                           static_cast<int32_t*>(sorted_src_pair_i32),
                           static_cast<uint8_t*>(nullptr), total_pairs, 0u);
        return;
    }
    if (num_experts <= 128u && total_pairs <= 256u) {
        hipLaunchKernelGGL(k_fitq_moe_group_prep_small_fused, dim3(1), dim3(256), 0, s,
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<int32_t*>(off_i32),
                           static_cast<int32_t*>(tok_pair_pos_i32),
                           static_cast<int32_t*>(sorted_src_pair_i32),
                           total_pairs, num_experts, ep_lo, hi);
        return;
    }
    const uint32_t ge = (num_experts + 255u) / 256u;
    const uint32_t gp = (total_pairs + 255u) / 256u;
    hipLaunchKernelGGL(k_fitq_moe_zero_counts, dim3(ge), dim3(256), 0, s,
                       static_cast<int32_t*>(counts_i32), num_experts);
    hipLaunchKernelGGL(k_fitq_moe_count_experts, dim3(gp), dim3(256), 0, s,
                       static_cast<const int32_t*>(expert_ids_i32),
                       static_cast<int32_t*>(counts_i32), total_pairs, num_experts, ep_lo, hi);
    hipLaunchKernelGGL(k_fitq_moe_prefix_sum_off, dim3(1), dim3(256), 0, s,
                       static_cast<int32_t*>(counts_i32),
                       static_cast<int32_t*>(off_i32), num_experts);
    hipLaunchKernelGGL(k_fitq_moe_assign_sorted, dim3(gp), dim3(256), 0, s,
                       static_cast<const int32_t*>(expert_ids_i32),
                       static_cast<int32_t*>(counts_i32),
                       static_cast<int32_t*>(tok_pair_pos_i32),
                       static_cast<int32_t*>(sorted_src_pair_i32),
                       total_pairs, num_experts, ep_lo, hi);
}

// P17 W4: fused group-prep + tile build for `E == 256`, `num_rows * topk <= 512` (`ep_lo = 0`, `ep_hi = 256`). Returns `false`
// WITHOUT launching if disabled / ineligible (`tile_ws == nullptr`, `tile_bm == 0`): the caller then runs the classic
// `launch_fitq_moe_group_prep` + `k_fitq_moe_build_tiles` sequence. `tile_ws`: `num_tiles` u32 at +0, descriptors at +256 B.
bool launch_fitq_moe_group_prep_and_tiles_e256(void* stream,
                                               const void* expert_ids_i32,
                                               void* off_i32,
                                               void* tok_pair_pos_i32,
                                               void* sorted_src_pair_i32,
                                               void* tile_ws,
                                               uint32_t num_rows,
                                               uint32_t num_experts,
                                               uint32_t topk,
                                               uint32_t tile_bm) {
    const uint64_t total_pairs64 = static_cast<uint64_t>(num_rows) * topk;
    if (!fitq_moe_prep_e256_p17_enabled() || num_experts != 256u || total_pairs64 == 0u || total_pairs64 > 512u ||
        tile_ws == nullptr || tile_bm == 0u) {
        return false;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_group_prep_e256_fused<true>), dim3(1), dim3(256), 0, s,
                       static_cast<const int32_t*>(expert_ids_i32),
                       static_cast<int32_t*>(off_i32),
                       static_cast<int32_t*>(tok_pair_pos_i32),
                       static_cast<int32_t*>(sorted_src_pair_i32),
                       static_cast<uint8_t*>(tile_ws), static_cast<uint32_t>(total_pairs64), tile_bm);
    return true;
}

void launch_fitq_moe_gather_a8(void* stream,
                               const void* a_i8,
                               const void* amax_f32,
                               const void* suma_i32,
                               const void* expert_wts_f32,
                               const void* sorted_src_pair_i32,
                               void* a_sorted_i8,
                               void* amax_sorted_f32,
                               void* suma_sorted_i32,
                               void* wts_sorted_f32,
                               uint32_t total_pairs,
                               uint32_t topk,
                               uint32_t hidden_size,
                               const void* active_pairs_i32) {
    if (total_pairs == 0u || hidden_size == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_fitq_moe_gather_a8,
                       dim3(total_pairs), dim3(256), 0, s,
                       static_cast<const int8_t*>(a_i8),
                       static_cast<const float*>(amax_f32),
                       static_cast<const int32_t*>(suma_i32),
                       static_cast<const float*>(expert_wts_f32),
                       static_cast<const int32_t*>(sorted_src_pair_i32),
                       static_cast<int8_t*>(a_sorted_i8),
                       static_cast<float*>(amax_sorted_f32),
                       static_cast<int32_t*>(suma_sorted_i32),
                       static_cast<float*>(wts_sorted_f32),
                       total_pairs, topk, hidden_size,
                       static_cast<const int32_t*>(active_pairs_i32));
}

bool fitq_moe_comb_p33_eligible(const FitqBf16SharedArgs* shared, uint32_t T, uint32_t H, uint32_t topk) noexcept {
    return fitq_p33_moe_comb_enabled() && shared != nullptr && T >= 1u && T <= 16u && H == 2048u && topk == 8u &&
           shared->Is >= 8u && shared->Is <= 256u && (shared->Is & 7u) == 0u &&
           fitq_bf16_shared_fuse_eligible(shared, T, H);
}

void launch_fitq_moe_scatter_combine_bf16(void* stream,
                                          const void* y_pair_bf16,
                                          const void* tok_pair_pos_i32,
                                          void* out_ptr,
                                          uint32_t num_rows,
                                          uint32_t topk,
                                          uint32_t hidden_size,
                                          bool out_is_f32,
                                          const FitqBf16SharedArgs* shared) {
    if (num_rows == 0u || hidden_size == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (fitq_moe_comb_p33_eligible(shared, num_rows, hidden_size, topk) &&
        (reinterpret_cast<uintptr_t>(y_pair_bf16) & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(shared->sh_out) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(shared->mid_bf16) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(shared->down_w) & 15u) == 0u) {
        FitqSimtSharedDownArgs sh_dev{};
        sh_dev.mid           = static_cast<const uint16_t*>(shared->mid_bf16);
        sh_dev.sg            = static_cast<const float*>(shared->sg_f32);
        sh_dev.down_w        = static_cast<const uint16_t*>(shared->down_w);
        sh_dev.sh_out        = shared->sh_out;
        sh_dev.Is            = shared->Is;
        sh_dev.sh_out_is_f32 = shared->sh_out_is_f32 ? 1u : 0u;
        const uint32_t gx_p33 = hidden_size / 16u; // H == 2048 => 128 WGs (block-uniform exit for blk_n0 >= H)
        g_shared_fuse_p24_down_launches.fetch_add(1u, std::memory_order_relaxed);
        detail::fitq_p33_moe_record_comb();
        if (!shared->sh_out_is_f32) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_scatter_combine_shared_bf16_p33<true>),
                               dim3(gx_p33, 1u), dim3(256), 0, s,
                               static_cast<const uint16_t*>(y_pair_bf16),
                               static_cast<const int32_t*>(tok_pair_pos_i32),
                               num_rows, hidden_size, sh_dev);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_scatter_combine_shared_bf16_p33<false>),
                               dim3(gx_p33, 1u), dim3(256), 0, s,
                               static_cast<const uint16_t*>(y_pair_bf16),
                               static_cast<const int32_t*>(tok_pair_pos_i32),
                               num_rows, hidden_size, sh_dev);
        }
        return;
    }
    if (fitq_bf16_shared_fuse_eligible(shared, num_rows, hidden_size)) {
        FitqSimtSharedDownArgs sh_dev{};
        sh_dev.mid           = static_cast<const uint16_t*>(shared->mid_bf16);
        sh_dev.sg            = static_cast<const float*>(shared->sg_f32);
        sh_dev.down_w        = static_cast<const uint16_t*>(shared->down_w);
        sh_dev.sh_out        = shared->sh_out;
        sh_dev.Is            = shared->Is;
        sh_dev.sh_out_is_f32 = shared->sh_out_is_f32 ? 1u : 0u;
        const uint32_t gx_sh = avoid_2048_wave_stall((hidden_size + 15u) / 16u, 1u, 256u);
        g_shared_fuse_p24_down_launches.fetch_add(1u, std::memory_order_relaxed);
        const bool use_p25_combine = fitq_dense_bm16_p25_enabled() && topk <= 16u;
        if (use_p25_combine) {
            g_dense_bm16_p25_down_launches.fetch_add(1u, std::memory_order_relaxed);
            auto launch_p25_c = [&]<bool kBf16, uint32_t kNJ>() {
                if (topk == 8u) {
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_scatter_combine_shared_bf16_p25<kBf16, kNJ, true>),
                                       dim3(gx_sh, 1u), dim3(256), 0, s,
                                       static_cast<const uint16_t*>(y_pair_bf16),
                                       static_cast<const int32_t*>(tok_pair_pos_i32),
                                       num_rows, topk, hidden_size, sh_dev);
                } else {
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_scatter_combine_shared_bf16_p25<kBf16, kNJ, false>),
                                       dim3(gx_sh, 1u), dim3(256), 0, s,
                                       static_cast<const uint16_t*>(y_pair_bf16),
                                       static_cast<const int32_t*>(tok_pair_pos_i32),
                                       num_rows, topk, hidden_size, sh_dev);
                }
            };
            if (!shared->sh_out_is_f32) {
                if (shared->Is <= 256u) launch_p25_c.template operator()<true, 1u>();
                else                    launch_p25_c.template operator()<true, 2u>();
            } else {
                if (shared->Is <= 256u) launch_p25_c.template operator()<false, 1u>();
                else                    launch_p25_c.template operator()<false, 2u>();
            }
            return;
        }
        if (!shared->sh_out_is_f32) {
            if (shared->Is <= 256u) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_scatter_combine_shared_bf16<true, 1u>),
                                   dim3(gx_sh, 1u), dim3(256), 0, s,
                                   static_cast<const uint16_t*>(y_pair_bf16),
                                   static_cast<const int32_t*>(tok_pair_pos_i32),
                                   num_rows, topk, hidden_size, sh_dev);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_scatter_combine_shared_bf16<true, 2u>),
                                   dim3(gx_sh, 1u), dim3(256), 0, s,
                                   static_cast<const uint16_t*>(y_pair_bf16),
                                   static_cast<const int32_t*>(tok_pair_pos_i32),
                                   num_rows, topk, hidden_size, sh_dev);
            }
        } else {
            if (shared->Is <= 256u) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_scatter_combine_shared_bf16<false, 1u>),
                                   dim3(gx_sh, 1u), dim3(256), 0, s,
                                   static_cast<const uint16_t*>(y_pair_bf16),
                                   static_cast<const int32_t*>(tok_pair_pos_i32),
                                   num_rows, topk, hidden_size, sh_dev);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_scatter_combine_shared_bf16<false, 2u>),
                                   dim3(gx_sh, 1u), dim3(256), 0, s,
                                   static_cast<const uint16_t*>(y_pair_bf16),
                                   static_cast<const int32_t*>(tok_pair_pos_i32),
                                   num_rows, topk, hidden_size, sh_dev);
            }
        }
        return;
    }
    if ((hidden_size & 7u) == 0u && topk <= 16u) {
        const uint32_t h8  = hidden_size >> 3;
        const uint32_t blk = (h8 <= 288u) ? 288u : 256u;
        const uint32_t gx  = (h8 + blk - 1u) / blk;
        if (topk == 8u && fitq_pf_p23_enabled()) { // P23: 8 pair loads in flight (bit-identical, host-read gate)
            hipLaunchKernelGGL(k_fitq_moe_scatter_combine_bf16_vec8_k8,
                               dim3(gx, num_rows), dim3(blk), 0, s,
                               static_cast<const uint16_t*>(y_pair_bf16),
                               static_cast<const int32_t*>(tok_pair_pos_i32),
                               out_ptr,
                               num_rows, hidden_size, out_is_f32);
            return;
        }
        hipLaunchKernelGGL(k_fitq_moe_scatter_combine_bf16_vec8,
                           dim3(gx, num_rows), dim3(blk), 0, s,
                           static_cast<const uint16_t*>(y_pair_bf16),
                           static_cast<const int32_t*>(tok_pair_pos_i32),
                           out_ptr,
                           num_rows, topk, hidden_size, out_is_f32);
        return;
    }
    const uint32_t gx = (hidden_size + 255u) / 256u;
    hipLaunchKernelGGL(k_fitq_moe_scatter_combine_bf16,
                       dim3(gx, num_rows), dim3(256), 0, s,
                       static_cast<const uint16_t*>(y_pair_bf16),
                       static_cast<const int32_t*>(tok_pair_pos_i32),
                       out_ptr,
                       num_rows, topk, hidden_size, out_is_f32);
}

void launch_fitq_rotate_quant_a8_quad(void* stream, const FitqInProj4Params& p) {
    if (p.M == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_fitq_rotate_quant_a8_quad,
                       dim3(p.M, 4u), dim3(288), 0, s,
                       static_cast<const uint16_t*>(p.x_q_bf16),
                       static_cast<const uint16_t*>(p.x_k_bf16),
                       static_cast<const uint16_t*>(p.x_v_bf16),
                       static_cast<const uint32_t*>(p.wq_sign_in_u32),
                       static_cast<const uint32_t*>(p.wk_sign_in_u32),
                       static_cast<const uint32_t*>(p.wv_sign_in_u32),
                       static_cast<const uint32_t*>(p.wgr_sign_in_u32),
                       static_cast<int8_t*>(p.a8_quad_scratch),
                       static_cast<float*>(p.amax_quad_scratch),
                       static_cast<int32_t*>(p.suma_quad_scratch),
                       p.M);
}

void launch_fitq_plain8_inproj4_fused(void* stream, const FitqInProj4Params& p) {
    if (p.M == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    launch_fitq_rotate_quant_a8_quad(stream, p);
    hipLaunchKernelGGL(k_fitq_plain8_inproj4_p1,
                       dim3(1072u), dim3(256), 0, s,
                       static_cast<const int8_t*>(p.a8_quad_scratch),
                       static_cast<const uint8_t*>(p.wq_payload),
                       static_cast<const uint8_t*>(p.wk_payload),
                       static_cast<const uint8_t*>(p.wv_payload),
                       static_cast<const uint8_t*>(p.wgr_payload),
                       static_cast<int32_t*>(p.partial_i32_ws),
                       p.M);
    hipLaunchKernelGGL(k_fitq_plain8_inproj4_p2_split,
                       dim3(67u, p.M), dim3(128), 0, s,
                       static_cast<const int32_t*>(p.partial_i32_ws),
                       static_cast<const float*>(p.amax_quad_scratch),
                       static_cast<const int32_t*>(p.suma_quad_scratch),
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

void launch_fitq_plain8_inproj5_fused(void* stream,
                                      const void* a_i8,
                                      const void* amax_f32,
                                      const void* sum_a_i32,
                                      const void* w_payload,
                                      const void* s_row_f16,
                                      const void* out_signs_u32,
                                      void* partial_i32_ws,
                                      void* out_q_bf16,
                                      void* out_gate_bf16,
                                      void* out_k_bf16,
                                      void* out_v_bf16,
                                      void* out_r_bf16,
                                      uint32_t M,
                                      uint32_t K) {
    if (M == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_fitq_dense_plain8_splitk_p1,
                       dim3(1072u, 1u), dim3(256), 0, s,
                       static_cast<const int8_t*>(a_i8),
                       static_cast<const uint8_t*>(w_payload),
                       static_cast<int32_t*>(partial_i32_ws),
                       M, 8576u, K, 1u);
    hipLaunchKernelGGL(k_fitq_plain8_inproj5_p2_split,
                       dim3(67u, M), dim3(128), 0, s,
                       static_cast<const int32_t*>(partial_i32_ws),
                       static_cast<const float*>(amax_f32),
                       static_cast<const int32_t*>(sum_a_i32),
                       static_cast<const uint16_t*>(s_row_f16),
                       static_cast<const uint32_t*>(out_signs_u32),
                       static_cast<uint16_t*>(out_q_bf16),
                       static_cast<uint16_t*>(out_gate_bf16),
                       static_cast<uint16_t*>(out_k_bf16),
                       static_cast<uint16_t*>(out_v_bf16),
                       static_cast<uint16_t*>(out_r_bf16),
                       M);
}

void launch_fitq_aux_bf16_proj_fused(void* stream,
                                     const void* x_q_bf16,
                                     const void* x_k_bf16,
                                     const void* x_v_bf16,
                                     const void* w_sink_bf16,
                                     const void* w_ktaps_bf16,
                                     const void* w_vtaps_bf16,
                                     void* out_sink_bf16,
                                     void* out_ktaps_bf16,
                                     void* out_vtaps_bf16,
                                     uint32_t M,
                                     uint32_t K,
                                     bool has_kv_taps) {
    if (M == 0u || K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t total_n = has_kv_taps ? 88u : 24u;
    const uint32_t gx = (total_n + 7u) / 8u;
    hipLaunchKernelGGL(k_fitq_aux_bf16_proj_fused,
                       dim3(gx, M), dim3(256), 0, s,
                       static_cast<const uint16_t*>(x_q_bf16),
                       static_cast<const uint16_t*>(x_k_bf16),
                       static_cast<const uint16_t*>(x_v_bf16),
                       static_cast<const uint16_t*>(w_sink_bf16),
                       static_cast<const uint16_t*>(w_ktaps_bf16),
                       static_cast<const uint16_t*>(w_vtaps_bf16),
                       static_cast<uint16_t*>(out_sink_bf16),
                       static_cast<uint16_t*>(out_ktaps_bf16),
                       static_cast<uint16_t*>(out_vtaps_bf16),
                       M, K, total_n);
}

void launch_fitq_split_inproj5_bf16(void* stream,
                                    const void* stacked_bf16,
                                    void* out_q,
                                    void* out_gate,
                                    void* out_k,
                                    void* out_v,
                                    void* out_r,
                                    uint32_t M) {
    if (M == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = (1072u + 255u) / 256u; // 5 blocks
    hipLaunchKernelGGL(k_fitq_split_inproj5_bf16,
                       dim3(gx, M), dim3(256), 0, s,
                       static_cast<const uint16_t*>(stacked_bf16),
                       static_cast<uint16_t*>(out_q),
                       static_cast<uint16_t*>(out_gate),
                       static_cast<uint16_t*>(out_k),
                       static_cast<uint16_t*>(out_v),
                       static_cast<uint16_t*>(out_r),
                       M);
}

void launch_fitq_split_inproj2_bf16(void* stream,
                                    const void* stacked_bf16,
                                    void* out_gate,
                                    void* out_r,
                                    uint32_t M) {
    if (M == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = (432u + 255u) / 256u; // 2 blocks
    hipLaunchKernelGGL(k_fitq_split_inproj2_bf16,
                       dim3(gx, M), dim3(256), 0, s,
                       static_cast<const uint16_t*>(stacked_bf16),
                       static_cast<uint16_t*>(out_gate),
                       static_cast<uint16_t*>(out_r),
                       M);
}

void launch_fitq_small_bf16_proj(void* stream,
                                 const void* x_bf16,
                                 const void* w_bf16,
                                 void* out_y0_bf16,
                                 void* out_y1_bf16,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K,
                                 uint32_t split_n) {
    if (M == 0u || N == 0u || K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = (N + 7u) / 8u;
    hipLaunchKernelGGL(k_fitq_small_bf16_proj,
                       dim3(gx, M), dim3(256), 0, s,
                       static_cast<const uint16_t*>(x_bf16),
                       static_cast<const uint16_t*>(w_bf16),
                       static_cast<uint16_t*>(out_y0_bf16),
                       static_cast<uint16_t*>(out_y1_bf16),
                       M, N, K, split_n);
}

void launch_fitq_plain8_unrotate_to_fp8(void* stream,
                                        const void* u8_in,
                                        const void* s_row_f16,
                                        const void* sign_in_u32,
                                        void* fp8_e4m3_out,
                                        void* scale_f32_out,
                                        uint32_t rows,
                                        uint32_t cols,
                                        uint32_t rot_in) {
    if (rows == 0u || cols == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_fitq_plain8_unrotate_to_fp8,
                       dim3(rows), dim3(256), 0, s,
                       static_cast<const uint8_t*>(u8_in),
                       static_cast<const uint16_t*>(s_row_f16),
                       static_cast<const uint32_t*>(sign_in_u32),
                       static_cast<uint8_t*>(fp8_e4m3_out),
                       static_cast<float*>(scale_f32_out),
                       rows, cols, rot_in);
}

void launch_fitq_swiglu_bf16_inplace(void* stream,
                                     void* gate_inout_bf16,
                                     const void* up_bf16,
                                     uint64_t num_elems) {
    if (num_elems == 0ULL) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = static_cast<uint32_t>((num_elems + 255ULL) / 256ULL);
    hipLaunchKernelGGL(k_fitq_swiglu_bf16_inplace,
                       dim3(gx), dim3(256), 0, s,
                       static_cast<uint16_t*>(gate_inout_bf16),
                       static_cast<const uint16_t*>(up_bf16),
                       num_elems);
}

// [P17-W3] Fused BF16 SwiGLU + `R_in` + A8 quantizer. One block per token row, any `M`, no scratch, `gate` / `up` are
// read-only: 0-bit-diff (`a8`, `amax`, `sum_a`) vs `launch_fitq_swiglu_bf16_inplace` -> `launch_fitq_rotate_quant_a8`.
// `rot_in == 128 && sign_in != nullptr && K % 128 == 0 && K <= 4096` => wave-register kernel (zero-LDS transform);
// everything else (`rot_in == 1`, other rotations, `K > 4096`) => LDS kernel (`sign_in` may be null iff `rot_in <= 1`).
void launch_fitq_swiglu_rot_quant_a8(void* stream,
                                     const void* gate_bf16,
                                     const void* up_bf16,
                                     const void* sign_in_u32,
                                     void* a8_out,
                                     void* amax_f32_out,
                                     void* suma_i32_out,
                                     uint32_t M,
                                     uint32_t K,
                                     uint32_t rot_in) {
    if (M == 0u || K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (rot_in == 128u && sign_in_u32 != nullptr && (K & 127u) == 0u && K <= 4096u) {
        const uint32_t nch = K >> 7;
        auto run128 = [&]<uint32_t NCW>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_rotate_quant_a8_fast128_anyk<NCW, true>),
                               dim3(M), dim3(256), 0, s,
                               static_cast<const uint16_t*>(gate_bf16),
                               static_cast<const uint16_t*>(up_bf16),
                               static_cast<const uint32_t*>(sign_in_u32),
                               static_cast<int8_t*>(a8_out),
                               static_cast<float*>(amax_f32_out),
                               static_cast<int32_t*>(suma_i32_out),
                               M, K);
        };
        if (nch <= 8u)       run128.template operator()<1u>();
        else if (nch <= 16u) run128.template operator()<2u>();
        else                 run128.template operator()<4u>();
        return;
    }
    hipLaunchKernelGGL(k_fitq_swiglu_rotate_quant_a8,
                       dim3(M), dim3(256), 0, s,
                       static_cast<const uint16_t*>(gate_bf16),
                       static_cast<const uint16_t*>(up_bf16),
                       static_cast<const uint32_t*>(sign_in_u32),
                       static_cast<int8_t*>(a8_out),
                       static_cast<float*>(amax_f32_out),
                       static_cast<int32_t*>(suma_i32_out),
                       M, K, rot_in);
}

void launch_fitq_p2p_add_bf16_inplace(void* stream,
                                      void* dst_inout_bf16,
                                      const void* src_peer_bf16,
                                      uint64_t num_elems) {
    if (num_elems == 0ULL) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if ((num_elems & 7ULL) == 0ULL) {
        const uint64_t nv = num_elems >> 3;
        const uint32_t gx = static_cast<uint32_t>((nv + 255ULL) / 256ULL);
        hipLaunchKernelGGL(k_fitq_p2p_add_bf16_inplace_vec8,
                           dim3(gx), dim3(256), 0, s,
                           static_cast<uint16_t*>(dst_inout_bf16),
                           static_cast<const uint16_t*>(src_peer_bf16),
                           nv);
        return;
    }
    const uint32_t gx = static_cast<uint32_t>((num_elems + 255ULL) / 256ULL);
    hipLaunchKernelGGL(k_fitq_p2p_add_bf16_inplace_scalar,
                       dim3(gx), dim3(256), 0, s,
                       static_cast<uint16_t*>(dst_inout_bf16),
                       static_cast<const uint16_t*>(src_peer_bf16),
                       num_elems);
}

void launch_fitq_p2p_sum_f32_to_bf16(void* stream,
                                     const void* src0_f32,
                                     const void* src1_f32,
                                     void* dst_bf16,
                                     uint64_t num_elems) {
    if (num_elems == 0ULL) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if ((num_elems & 3ULL) == 0ULL) {
        const uint64_t nv = num_elems >> 2;
        const uint32_t gx = static_cast<uint32_t>((nv + 255ULL) / 256ULL);
        hipLaunchKernelGGL(k_fitq_p2p_sum_f32_to_bf16_vec4,
                           dim3(gx), dim3(256), 0, s,
                           static_cast<const float*>(src0_f32),
                           static_cast<const float*>(src1_f32),
                           static_cast<uint16_t*>(dst_bf16),
                           nv);
        return;
    }
    const uint32_t gx = static_cast<uint32_t>((num_elems + 255ULL) / 256ULL);
    hipLaunchKernelGGL(k_fitq_p2p_sum_f32_to_bf16_scalar,
                       dim3(gx), dim3(256), 0, s,
                       static_cast<const float*>(src0_f32),
                       static_cast<const float*>(src1_f32),
                       static_cast<uint16_t*>(dst_bf16),
                       num_elems);
}

void launch_fitq_p2p_signal_slot(void* stream, void* peer_flags_u32, uint32_t slot) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_fitq_p2p_signal_slot, dim3(1), dim3(32), 0, s,
                       static_cast<uint32_t*>(peer_flags_u32), slot);
}

void launch_fitq_p2p_wait_clear_slot(void* stream, void* local_flags_u32, uint32_t slot) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_fitq_p2p_wait_clear_slot, dim3(1), dim3(32), 0, s,
                       static_cast<uint32_t*>(local_flags_u32), slot);
}

// P24 Lever 4A (`MAGNETO_FITQ_SHARED_FUSE_P24`) host gate, eligibility, override & counters.
bool fitq_shared_fuse_p24_enabled() noexcept {
    const int ov = g_shared_fuse_p24_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_SHARED_FUSE_P24");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on;
}

void fitq_set_shared_fuse_p24_override_for_test(int mode) {
    g_shared_fuse_p24_override.store(mode, std::memory_order_relaxed);
}

bool fitq_bf16_shared_fuse_eligible(const FitqBf16SharedArgs* shared, uint32_t T, uint32_t H) noexcept {
    if (shared == nullptr || !shared->enable || !fitq_shared_fuse_p24_enabled()) return false;
    if (T == 0u || T > 16u) return false;
    if (H == 0u || H > 2048u || (H & 7u) != 0u) return false;
    if (shared->Is == 0u || shared->Is > 512u || (shared->Is & 7u) != 0u) return false;
    if (shared->x_bf16 == nullptr || shared->gate_w == nullptr || shared->up_w == nullptr ||
        shared->down_w == nullptr || shared->gate_inp == nullptr || shared->mid_bf16 == nullptr ||
        shared->sg_f32 == nullptr || shared->sh_out == nullptr) {
        return false;
    }
    auto a16 = [](const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    return a16(shared->x_bf16) && a16(shared->gate_w) && a16(shared->up_w) && a16(shared->down_w) &&
           a16(shared->gate_inp) && a16(shared->mid_bf16);
}

uint64_t fitq_shared_fuse_p24_w13_launches() noexcept {
    return g_shared_fuse_p24_w13_launches.load(std::memory_order_relaxed);
}

uint64_t fitq_shared_fuse_p24_down_launches() noexcept {
    return g_shared_fuse_p24_down_launches.load(std::memory_order_relaxed);
}

uint64_t fitq_dense_bm16_p25_down_launches() noexcept {
    return g_dense_bm16_p25_down_launches.load(std::memory_order_relaxed);
}

namespace detail {
void fitq_record_shared_fuse_p24_w13_launch() noexcept {
    g_shared_fuse_p24_w13_launches.fetch_add(1u, std::memory_order_relaxed);
}
void fitq_reset_shared_fuse_p24_counters() noexcept {
    g_shared_fuse_p24_w13_launches.store(0u, std::memory_order_relaxed);
    g_shared_fuse_p24_down_launches.store(0u, std::memory_order_relaxed);
}
void fitq_reset_dense_bm16_p25_down_counters() noexcept {
    g_dense_bm16_p25_down_launches.store(0u, std::memory_order_relaxed);
}
} // namespace detail

// ============================================================================
// P30 (Phase 30 Slice B) host gates, eligibility, launchers & counters (`fitq_p30_decode.hpp`)
// ============================================================================

bool fitq_shared_p8_fuse_p30_enabled() noexcept {
    const int ov = g_shared_p8_fuse_p30_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = []() {
        const char* e = std::getenv("MAGNETO_FITQ_SHARED_P8_FUSE_P30");
        return e != nullptr && e[0] != '\0' && e[0] != '0';  // [P30] pruned to opt-in default 0
    }();
    return v;
}

void fitq_set_shared_p8_fuse_p30_override_for_test(int mode) {
    g_shared_p8_fuse_p30_override.store(mode, std::memory_order_relaxed);
}

bool fitq_t46_dec_opt_p30_enabled() noexcept {
    const int ov = g_t46_dec_opt_p30_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = []() {
        const char* e = std::getenv("MAGNETO_FITQ_T46_DEC_OPT_P30");
        return e != nullptr && e[0] != '\0' && e[0] != '0';  // [P30] pruned to opt-in default 0
    }();
    return v;
}

void fitq_set_t46_dec_opt_p30_override_for_test(int mode) {
    g_t46_dec_opt_p30_override.store(mode, std::memory_order_relaxed);
}

uint64_t fitq_p30_shared_fused_launches() noexcept { return g_p30_sh_launches.load(std::memory_order_relaxed); }
uint64_t fitq_p30_t46_w13_launches() noexcept { return g_p30_w13_launches.load(std::memory_order_relaxed); }
uint64_t fitq_p30_t46_w2_launches() noexcept { return g_p30_w2_launches.load(std::memory_order_relaxed); }
uint64_t fitq_p30_dense_fused_launches() noexcept { return g_p30_dense_launches.load(std::memory_order_relaxed); }

void fitq_dec_reset_p30_counters_for_test() noexcept {
    g_p30_sh_launches.store(0u, std::memory_order_relaxed);
    g_p30_w13_launches.store(0u, std::memory_order_relaxed);
    g_p30_w2_launches.store(0u, std::memory_order_relaxed);
    g_p30_dense_launches.store(0u, std::memory_order_relaxed);
}

bool fitq_shared_p8_fuse_p30_eligible(const FitqP8SharedP30Args& a, uint32_t T, uint32_t H) noexcept {
    if (!fitq_shared_p8_fuse_p30_enabled()) return false;
    if (T == 0u || T > 16u) return false;
    if (H == 0u || H > kP30ShMaxH || (H & 127u) != 0u) return false;
    if (a.Is != 256u && a.Is != 512u) return false;
    if (a.gate_kind != FitqStorageKind::Plain8 || a.up_kind != FitqStorageKind::Plain8 ||
        a.down_kind != FitqStorageKind::Plain8) {
        return false;
    }
    if (a.gate_rot_out > 1u || a.up_rot_out > 1u || a.down_rot_out > 1u) return false;
    if (a.down_rot_in != 128u || a.down_sign_in == nullptr) return false;
    // gate and up MUST consume the identical A8 activation (graph `reuse_su` contract).
    if (a.up_rot_in != a.gate_rot_in || a.up_sign_in != a.gate_sign_in) return false;
    if (a.a_i8 == nullptr) {
        if (a.gate_rot_in != 128u || a.gate_sign_in == nullptr) return false;
    } else {
        if (a.amax_f32 == nullptr || a.suma_i32 == nullptr || !fitq_p30_a16(a.a_i8)) return false;
    }
    if (a.x_bf16 == nullptr || a.gate_u8 == nullptr || a.gate_srow_f16 == nullptr || a.up_u8 == nullptr ||
        a.up_srow_f16 == nullptr || a.down_u8 == nullptr || a.down_srow_f16 == nullptr ||
        a.gate_inp_bf16 == nullptr || a.mid_bf16 == nullptr || a.sg_f32 == nullptr || a.out == nullptr) {
        return false;
    }
    return fitq_p30_a16(a.x_bf16) && fitq_p30_a16(a.gate_u8) && fitq_p30_a16(a.up_u8) && fitq_p30_a16(a.down_u8) &&
           fitq_p30_a16(a.gate_inp_bf16) && fitq_p30_a16(a.mid_bf16);
}

bool launch_fitq_shared_plain8_mlp_add_p30(void* stream, const FitqP8SharedP30Args& a, uint32_t T, uint32_t H) {
    if (!fitq_shared_p8_fuse_p30_eligible(a, T, H)) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);

    P30ShGuDev g{};
    g.x       = static_cast<const uint16_t*>(a.x_bf16);
    g.a_i8    = static_cast<const int8_t*>(a.a_i8);
    g.amax    = static_cast<const float*>(a.amax_f32);
    g.suma    = static_cast<const int32_t*>(a.suma_i32);
    g.sign_in = static_cast<const uint32_t*>(a.gate_sign_in);
    g.gw      = static_cast<const uint8_t*>(a.gate_u8);
    g.uw      = static_cast<const uint8_t*>(a.up_u8);
    g.gsr     = static_cast<const uint16_t*>(a.gate_srow_f16);
    g.usr     = static_cast<const uint16_t*>(a.up_srow_f16);
    g.ginp    = static_cast<const uint16_t*>(a.gate_inp_bf16);
    g.mid     = static_cast<uint16_t*>(a.mid_bf16);
    g.sg      = static_cast<float*>(a.sg_f32);
    g.T       = T;
    g.H       = H;
    g.Is      = a.Is;
    const bool     preq = a.a_i8 != nullptr;
    const uint32_t gx1  = (a.Is >> 2) + 1u; // 65 (Is 256) / 129 (Is 512) WGs = 520 / 1032 waves
    auto run_gu = [&]<uint32_t kMT>() {
        if (preq) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_p8_shared_gu_act_p30<kMT, true>), dim3(gx1), dim3(256), 0, s, g);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_p8_shared_gu_act_p30<kMT, false>), dim3(gx1), dim3(256), 0, s, g);
        }
    };
    if (T <= 1u)      run_gu.template operator()<1u>();
    else if (T <= 4u) run_gu.template operator()<4u>();
    else if (T <= 8u) run_gu.template operator()<8u>();
    else              run_gu.template operator()<16u>();

    P30ShDownDev d{};
    d.mid     = static_cast<const uint16_t*>(a.mid_bf16);
    d.sign_in = static_cast<const uint32_t*>(a.down_sign_in);
    d.dw      = static_cast<const uint8_t*>(a.down_u8);
    d.dsr     = static_cast<const uint16_t*>(a.down_srow_f16);
    d.sg      = static_cast<const float*>(a.sg_f32);
    d.rt      = static_cast<const float*>(a.rt_f32);
    d.out     = a.out;
    d.T       = T;
    d.H       = H;
    const uint32_t gx2 = H >> 4; // 128 WGs = 1024 waves at H = 2048
    auto run_dn = [&]<uint32_t kMT, uint32_t kIs>() {
        if (a.out_is_f32) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_p8_shared_down_add_p30<kMT, kIs, true>), dim3(gx2), dim3(256), 0, s, d);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_p8_shared_down_add_p30<kMT, kIs, false>), dim3(gx2), dim3(256), 0, s, d);
        }
    };
    auto run_dn_is = [&]<uint32_t kMT>() {
        if (a.Is == 256u) run_dn.template operator()<kMT, 256u>();
        else              run_dn.template operator()<kMT, 512u>();
    };
    if (T <= 1u)      run_dn_is.template operator()<1u>();
    else if (T <= 4u) run_dn_is.template operator()<4u>();
    else if (T <= 8u) run_dn_is.template operator()<8u>();
    else              run_dn_is.template operator()<16u>();

    g_p30_sh_launches.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

void launch_fitq_moe_w13_t46_p30(void* stream,
                                 const void* a_i8,
                                 const void* amax_f32,
                                 const void* sum_a_i32,
                                 const void* expert_ids_i32,
                                 const void* expert_wts_f32,
                                 const void* w13_slab_u32,
                                 const FitqExpertDesc* w13_descs_dev,
                                 uint32_t w13_code_mask,
                                 const void* w13_srow_f16,
                                 const void* w13_osigns_u32,
                                 const void* w2_sign_in_u32,
                                 uint32_t w2_rot_in,
                                 void* mid_bf16_tmp,
                                 void* mid_a8_out,
                                 void* mid_amax_out,
                                 void* mid_suma_out,
                                 const FitqMoeParams& p,
                                 void* splitk_ws,
                                 uint64_t splitk_ws_bytes,
                                 const FitqBf16SharedArgs* shared) {
    if (p.num_rows == 0u || p.topk == 0u) return;
    const uint32_t T    = p.num_rows;
    const uint32_t I    = p.inter_size;
    const uint32_t mode = fitq_p30_t46_mode(w13_code_mask);
    const bool base_ok = fitq_t46_dec_opt_p30_enabled() && mode != 0u && T <= 8u && p.topk == 8u &&
                         (I == 256u || I == 512u) && p.activation == FitqMoeActivation::SiluSwiglu &&
                         p.rot_out == 128u && w2_rot_in == 256u && p.hidden_size != 0u &&
                         // H <= 2048 B => every split's A8 K-slice fits the 2 KiB LDS staging buffer.
                         (p.hidden_size & 15u) == 0u && p.hidden_size <= kFitqW13ALdsBytes &&
                         splitk_ws != nullptr && w13_osigns_u32 != nullptr && w2_sign_in_u32 != nullptr &&
                         !fitq_bf16_shared_fuse_eligible(shared, T, p.hidden_size);
    uint32_t splits = 0u;
    if (base_ok) {
        // Same block counts as the legacy Split-K defaults for T <= 5 (12/8/4 at I = 256, 6/4/2 at I = 512), 2 / 1 for
        // T = 6..8 (192..256 blocks); clamped so the int32 partials fit the caller's scratch.
        uint32_t sp = (I == 256u) ? (T == 1u ? 12u : (T == 2u ? 8u : (T <= 5u ? 4u : 2u)))
                                  : (T == 1u ? 6u : (T == 2u ? 4u : (T <= 5u ? 2u : 1u)));
        const uint64_t per_split = static_cast<uint64_t>(T) * p.topk * 2ULL * I * sizeof(int32_t);
        while (sp > 1u && static_cast<uint64_t>(sp) * per_split > splitk_ws_bytes) --sp;
        if (static_cast<uint64_t>(sp) * per_split <= splitk_ws_bytes) splits = sp;
    }
    if (splits == 0u) {
        launch_fitq_moe_w13_het_a8_simt(stream, a_i8, amax_f32, sum_a_i32, expert_ids_i32, expert_wts_f32,
                                        w13_slab_u32, w13_descs_dev, w13_code_mask, w13_srow_f16, w13_osigns_u32,
                                        w2_sign_in_u32, w2_rot_in, mid_bf16_tmp, mid_a8_out, mid_amax_out,
                                        mid_suma_out, p, splitk_ws, shared);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t total_pairs = T * p.topk;
    const uint32_t gx    = (I + 127u) / 128u;
    const uint32_t gx_p1 = avoid_2048_wave_stall(gx, total_pairs * splits, 256u);
    auto launch_p1 = [&]<uint32_t kMode>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_t46_p1_p30<kMode>),
                           dim3(gx_p1, total_pairs, splits), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const uint32_t*>(w13_slab_u32),
                           w13_descs_dev,
                           static_cast<int32_t*>(splitk_ws),
                           T, p.topk, p.hidden_size, I, splits);
    };
    switch (mode) {
        case 2u: launch_p1.template operator()<2u>(); break;
        case 3u: launch_p1.template operator()<3u>(); break;
        default: launch_p1.template operator()<1u>(); break;
    }
    // Unchanged legacy epilogue (R_out^{-1} + SiluSwiglu * wt + per-expert rot256 A8 of mid).
    auto launch_p2 = [&]<uint32_t kNW>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_simt_splitk_p2_quant_rot256<kNW>),
                           dim3(total_pairs), dim3(kNW * 32u), 0, s,
                           static_cast<const int32_t*>(splitk_ws),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const float*>(expert_wts_f32),
                           w13_descs_dev,
                           static_cast<const uint16_t*>(w13_srow_f16),
                           static_cast<const uint32_t*>(w13_osigns_u32),
                           static_cast<const uint32_t*>(w2_sign_in_u32),
                           static_cast<int8_t*>(mid_a8_out),
                           static_cast<float*>(mid_amax_out),
                           static_cast<int32_t*>(mid_suma_out),
                           T, p.topk, splits);
    };
    if (I == 256u) launch_p2.template operator()<1u>();
    else           launch_p2.template operator()<2u>();
    g_p30_w13_launches.fetch_add(1u, std::memory_order_relaxed);
}

void launch_fitq_moe_w2_t46_combine_p30(void* stream,
                                        const void* mid_a8,
                                        const void* mid_amax,
                                        const void* mid_suma,
                                        const void* expert_ids_i32,
                                        const void* w2_slab_u32,
                                        const FitqExpertDesc* w2_descs_dev,
                                        uint32_t w2_code_mask,
                                        const void* w2_srow_f16,
                                        const void* w2_osigns_u32,
                                        void* splitk_ws,
                                        uint64_t splitk_ws_bytes,
                                        void* out_ptr,
                                        const FitqMoeParams& p,
                                        bool out_is_f32,
                                        const FitqBf16SharedArgs* shared) {
    if (p.num_rows == 0u || p.topk == 0u) return;
    const uint32_t T    = p.num_rows;
    const uint32_t H    = p.hidden_size;
    const uint32_t I    = p.inter_size;
    const uint32_t mode = fitq_p30_t46_mode(w2_code_mask);
    const bool base_ok = fitq_t46_dec_opt_p30_enabled() && mode != 0u && T <= 8u && p.topk == 8u &&
                         p.rot_out == 128u && w2_osigns_u32 != nullptr && splitk_ws != nullptr && H != 0u &&
                         (H & 15u) == 0u && I != 0u && (I & 15u) == 0u &&
                         !fitq_bf16_shared_fuse_eligible(shared, T, H);
    uint32_t splits = 0u;
    if (base_ok) {
        // Legacy Split-K defaults (`MAGNETO_FITQ_MOE_SPLITK_R1_W2{,_512}` unset): 4 (3 for H 2048 x I 512) / 2 / 1.
        uint32_t sp = (T == 1u) ? ((H == 2048u && I == 512u) ? 3u : 4u) : (T == 2u ? 2u : 1u);
        const uint64_t per_split = static_cast<uint64_t>(T) * p.topk * H * sizeof(int32_t);
        while (sp > 1u && static_cast<uint64_t>(sp) * per_split > splitk_ws_bytes) --sp;
        if (static_cast<uint64_t>(sp) * per_split <= splitk_ws_bytes) splits = sp;
    }
    if (splits == 0u) {
        launch_fitq_moe_w2_het_a8_simt_combine(stream, mid_a8, mid_amax, mid_suma, expert_ids_i32, w2_slab_u32,
                                               w2_descs_dev, w2_code_mask, w2_srow_f16, w2_osigns_u32, splitk_ws,
                                               out_ptr, p, out_is_f32, shared);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t total_pairs = T * p.topk;
    const uint32_t gx    = (H + 127u) / 128u;
    const uint32_t gx_p1 = avoid_2048_wave_stall(gx, total_pairs * splits, 256u);
    auto launch_p1 = [&]<uint32_t kMode>() {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_t46_p1_p30<kMode>),
                           dim3(gx_p1, total_pairs, splits), dim3(256), 0, s,
                           static_cast<const int8_t*>(mid_a8),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const uint32_t*>(w2_slab_u32),
                           w2_descs_dev,
                           static_cast<int32_t*>(splitk_ws),
                           T, p.topk, H, I, splits);
    };
    switch (mode) {
        case 2u: launch_p1.template operator()<2u>(); break;
        case 3u: launch_p1.template operator()<3u>(); break;
        default: launch_p1.template operator()<1u>(); break;
    }
    // Unchanged legacy epilogue (R_out^{-1}, BF16 y_pair rounding, FP32 top-8 combine).
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w2_het_simt_splitk_p2_combine<false, 1u>),
                       dim3(gx, T), dim3(256), 0, s,
                       static_cast<const int32_t*>(splitk_ws),
                       static_cast<const float*>(mid_amax),
                       static_cast<const int32_t*>(mid_suma),
                       static_cast<const int32_t*>(expert_ids_i32),
                       w2_descs_dev,
                       static_cast<const uint16_t*>(w2_srow_f16),
                       static_cast<const uint32_t*>(w2_osigns_u32),
                       out_ptr,
                       T, H, splits, out_is_f32);
    g_p30_w2_launches.fetch_add(1u, std::memory_order_relaxed);
}

void launch_fitq_dense_p8_r128_dec_p30(void* stream,
                                       const void* x_bf16,
                                       const void* sign_in_u32,
                                       void* a_i8_ws,
                                       void* amax_ws,
                                       void* suma_ws,
                                       const void* w_payload,
                                       const void* s_row_f16,
                                       const void* out_signs_u32,
                                       void* y_out,
                                       const FitqDenseParams& p,
                                       void* splitk_scratch) {
    if (p.M == 0u || p.N == 0u || p.K == 0u) return;
    const bool split_req = p.y_out2 != nullptr && p.split_n > 0u;
    const bool ok = fitq_t46_dec_opt_p30_enabled() && p.kind == FitqStorageKind::Plain8 && p.rot_in == 128u &&
                    p.rot_out <= 1u && p.M <= 8u && (p.K & 127u) == 0u && p.K <= 4096u && !split_req &&
                    x_bf16 != nullptr && sign_in_u32 != nullptr && a_i8_ws != nullptr && amax_ws != nullptr &&
                    suma_ws != nullptr && w_payload != nullptr && s_row_f16 != nullptr && y_out != nullptr &&
                    fitq_p30_a16(x_bf16) && fitq_p30_a16(w_payload) && fitq_p30_a16(a_i8_ws);
    if (!ok) {
        launch_fitq_rotate_quant_a8(stream, x_bf16, p.rot_in > 1u ? sign_in_u32 : nullptr, a_i8_ws, amax_ws, suma_ws,
                                    p.M, p.K, p.rot_in);
        launch_fitq_dense_a8_simt(stream, a_i8_ws, amax_ws, suma_ws, w_payload, s_row_f16, out_signs_u32, y_out, p,
                                  splitk_scratch);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    P30DenseDev d{};
    d.x        = static_cast<const uint16_t*>(x_bf16);
    d.sign_in  = static_cast<const uint32_t*>(sign_in_u32);
    d.w        = static_cast<const uint8_t*>(w_payload);
    d.sr       = static_cast<const uint16_t*>(s_row_f16);
    d.y        = y_out;
    d.a_out    = static_cast<int8_t*>(a_i8_ws);
    d.amax_out = static_cast<float*>(amax_ws);
    d.suma_out = static_cast<int32_t*>(suma_ws);
    d.M        = p.M;
    d.N        = p.N;
    d.K        = p.K;
    d.ld_out   = (p.out_stride > 0u) ? p.out_stride : p.N;
    // >= 64 WGs: 8 rows / WG when N >= 512, else 4 rows / WG with the K halves split across wave pairs.
    d.wpr              = ((p.N + 7u) / 8u >= 64u) ? 1u : 2u;
    const uint32_t rpb = 8u / d.wpr;
    const uint32_t gx  = avoid_2048_wave_stall((p.N + rpb - 1u) / rpb, 1u, 256u);
    auto run = [&]<uint32_t kMT, uint32_t kNCW>() {
        if (p.out_is_f32) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_p8_r128_dec_p30<kMT, kNCW, true>), dim3(gx), dim3(256), 0, s, d);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_dense_p8_r128_dec_p30<kMT, kNCW, false>), dim3(gx), dim3(256), 0, s, d);
        }
    };
    auto run_k = [&]<uint32_t kMT>() {
        if (p.K <= 1024u)      run.template operator()<kMT, 1u>();
        else if (p.K <= 2048u) run.template operator()<kMT, 2u>();
        else                   run.template operator()<kMT, 4u>();
    };
    if (p.M <= 1u)      run_k.template operator()<1u>();
    else if (p.M <= 4u) run_k.template operator()<4u>();
    else                run_k.template operator()<8u>();
    g_p30_dense_launches.fetch_add(1u, std::memory_order_relaxed);
}

// ============================================================================
// P30W2 (Phase 30 Wave 2) MoE gates, test overrides, launch counters & BF16 shared-down seed (`fitq_p30w2_moe.hpp`)
// ============================================================================
namespace {

constexpr int kP30W2Knobs = 3; // 0 = W2_ATOMIC_SH, 1 = DEC_W13, 2 = PF_UNIFIED
std::atomic<int> g_p30w2_override[kP30W2Knobs] = {{-1}, {-1}, {-1}};

constexpr uint32_t kP30W2Events = 8u; // `detail::FitqP30W2Event` count
std::atomic<uint64_t> g_p30w2_events[kP30W2Events] = {{0u}, {0u}, {0u}, {0u}, {0u}, {0u}, {0u}, {0u}};

// Default ON; exactly `"0"` disables (read ONCE per knob on first use => HipGraph-capture safe).
bool p30w2_env_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

bool p30w2_gate(int which, bool env_on) noexcept {
    const int ov = g_p30w2_override[which].load(std::memory_order_relaxed);
    return (ov >= 0) ? (ov != 0) : env_on;
}

uint64_t p30w2_count(detail::FitqP30W2Event ev) noexcept {
    return g_p30w2_events[static_cast<uint32_t>(ev)].load(std::memory_order_relaxed);
}

} // namespace

bool fitq_moe_w2_atomic_sh_p30w2_enabled() noexcept {
    static const bool env_on = []() {
        const char* s = std::getenv("MAGNETO_FITQ_MOE_W2_ATOMIC_SH_P30W2");
        return s != nullptr && s[0] != '\0' && s[0] != '0';  // [P30W2] pruned to opt-in default 0 (PF regression + non-exact parity)
    }();
    return p30w2_gate(0, env_on);
}

bool fitq_moe_dec_w13_p30w2_enabled() noexcept {
    static const bool env_on = []() {
        const char* s = std::getenv("MAGNETO_FITQ_MOE_DEC_W13_P30W2");
        return s != nullptr && s[0] != '\0' && s[0] != '0';  // [P30W2] pruned to opt-in default 0 (b=16 regression)
    }();
    return p30w2_gate(1, env_on);
}

bool fitq_moe_pf_unified_p30w2_enabled() noexcept {
    static const bool env_on = p30w2_env_on("MAGNETO_FITQ_MOE_PF_UNIFIED_P30W2");
    return p30w2_gate(2, env_on);
}

void fitq_set_moe_w2_atomic_sh_p30w2_override_for_test(int mode) {
    g_p30w2_override[0].store(mode, std::memory_order_relaxed);
}

void fitq_set_moe_dec_w13_p30w2_override_for_test(int mode) {
    g_p30w2_override[1].store(mode, std::memory_order_relaxed);
}

void fitq_set_moe_pf_unified_p30w2_override_for_test(int mode) {
    g_p30w2_override[2].store(mode, std::memory_order_relaxed);
}

FitqP30W2Counters fitq_p30w2_counters() noexcept {
    using detail::FitqP30W2Event;
    FitqP30W2Counters c{};
    c.w2_atomic_bm16 = p30w2_count(FitqP30W2Event::W2AtomicBm16);
    c.w2_atomic_bm64 = p30w2_count(FitqP30W2Event::W2AtomicBm64);
    c.w2_atomic      = c.w2_atomic_bm16 + c.w2_atomic_bm64;
    c.shared_seed    = p30w2_count(FitqP30W2Event::SharedSeed);
    c.dst_memset     = p30w2_count(FitqP30W2Event::DstMemset);
    c.dec_w13        = p30w2_count(FitqP30W2Event::DecW13);
    c.dec_w13_shared = p30w2_count(FitqP30W2Event::DecW13Shared);
    c.pf_w13         = p30w2_count(FitqP30W2Event::PfW13);
    c.pf_w2          = p30w2_count(FitqP30W2Event::PfW2);
    return c;
}

void fitq_reset_p30w2_counters_for_test() noexcept {
    for (auto& e : g_p30w2_events) e.store(0u, std::memory_order_relaxed);
}

namespace detail {

void fitq_p30w2_record(FitqP30W2Event ev) noexcept {
    const uint32_t i = static_cast<uint32_t>(ev);
    if (i < kP30W2Events) g_p30w2_events[i].fetch_add(1u, std::memory_order_relaxed);
}

void fitq_p30w2_launch_shared_seed(void* stream, const FitqBf16SharedArgs& shared, uint32_t T, uint32_t H,
                                   void* dst_f32) {
    if (T == 0u || T > 16u || H == 0u || dst_f32 == nullptr) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    FitqSimtSharedDownArgs sh_dev{};
    sh_dev.mid           = static_cast<const uint16_t*>(shared.mid_bf16);
    sh_dev.sg            = static_cast<const float*>(shared.sg_f32);
    sh_dev.down_w        = static_cast<const uint16_t*>(shared.down_w);
    sh_dev.sh_out        = dst_f32;
    sh_dev.Is            = shared.Is;
    sh_dev.sh_out_is_f32 = 1u;
    const uint32_t gx = avoid_2048_wave_stall((H + 15u) / 16u, 1u, 256u);
    if (shared.Is <= 256u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_shared_down_seed_p30w2<1u>), dim3(gx), dim3(256), 0, s,
                           T, H, sh_dev, static_cast<float*>(dst_f32));
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_shared_down_seed_p30w2<2u>), dim3(gx), dim3(256), 0, s,
                           T, H, sh_dev, static_cast<float*>(dst_f32));
    }
    fitq_p30w2_record(FitqP30W2Event::SharedSeed);
}

} // namespace detail

} // namespace magneto::kernels
