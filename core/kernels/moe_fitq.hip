// kernels/moe_fitq.hip — IEEE-Strict `gfx1201` (RDNA 4, wave32) FITQ v1.0 Decode, Conformance,
// Rotation+A8 Quantizer, Grouped MoE SIMT (`v_dot4_i32_iu8`), and Lookup-Table Kernels.
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`) by `cmake/HipR9700.cmake`.
// Zero register spills (`PRIV=0, VSP=0, SSP=0`), `rows_exact` 0-bit-diff (`R=1..16`), and
// 100% bit-exact conformance with FITQ v1.0 (`FORMAT.md`) across all 7 code types (`t2`..`t6`),
// `plain8`, `int8row`, `packedrow`, and all power-of-2 rotations `rot_in` in [1..4096], `rot_out` in [1..128].

#include "fitq_device.cuh"
#include "fitq_head_screen.hpp"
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
                          uint32_t out_stride) {
    const uint32_t nb   = blockIdx.x; // 128-row output tile
    const uint32_t row0 = nb * 128u;
    if (row0 >= N) return;
    const uint32_t ld_out = (out_stride > 0u) ? out_stride : N;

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
                float* dst = static_cast<float*>(y_out) + static_cast<uint64_t>(m0 + wave) * ld_out + row0 + col4;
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
                uint16_t* dst = static_cast<uint16_t*>(y_out) + static_cast<uint64_t>(m0 + wave) * ld_out + row0 + col4;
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

// 100%-coalesced wave32 `uint4` Split-K Plain8 GEMV for decode (`M <= 16`, `N <= 9216`):
// 1 output row per wave32 (512 contiguous bytes/iter!), ZERO LDS in p1, 0-bit-diff exact int32!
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
inline constexpr uint32_t kFitqDenseALdsBytes = 2048u;

template <int CT, bool UseLdsA>
__global__ __launch_bounds__(256, 2)
void k_fitq_dense_packed_splitk_p1(const int8_t* __restrict__ a_i8,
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
            uint2 cur_regs = fetch_tile_16x16_regs<CT>(
                row_st + static_cast<uint64_t>(tj_beg) * FitqTraits<CT>::kW, lane);
            for (uint32_t tj = tj_beg; tj < tj_end; ++tj) {
                uint2 next_regs = make_uint2(0u, 0u);
                if (tj + 1u < tj_end) {
                    next_regs = fetch_tile_16x16_regs<CT>(
                        row_st + static_cast<uint64_t>(tj + 1u) * FitqTraits<CT>::kW, lane);
                }
                const uint2 q8 = unpack_tile_16x16_regs<CT>(cur_regs, lmap);
                cur_regs = next_regs;
                const uint32_t col_off = ((tj - a_tj0) << 4) + (k_half << 3);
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
            uint2 cur_regs = fetch_tile_16x16_regs<CT>(
                row_st + static_cast<uint64_t>(tj_beg) * FitqTraits<CT>::kW, lane);
            for (uint32_t tj = tj_beg; tj < tj_end; ++tj) {
                uint2 next_regs = make_uint2(0u, 0u);
                if (tj + 1u < tj_end) {
                    next_regs = fetch_tile_16x16_regs<CT>(
                        row_st + static_cast<uint64_t>(tj + 1u) * FitqTraits<CT>::kW, lane);
                }
                const uint2 q8 = unpack_tile_16x16_regs<CT>(cur_regs, lmap);
                cur_regs = next_regs;
                const uint32_t col_off = ((tj - a_tj0) << 4) + (k_half << 3);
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
                            bool out_is_f32) {
    const uint32_t nb   = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t row0 = nb * 128u;
    if (m >= M || row0 >= N) return;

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
        const uint64_t idx = static_cast<uint64_t>(m) * ld_out + row_g;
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
                uint16_t* dst = static_cast<uint16_t*>(y_out) + idx;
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
            float* dst = static_cast<float*>(y_out) + static_cast<uint64_t>(m) * ld_out + row0 + col4;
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
            uint16_t* dst = static_cast<uint16_t*>(y_out) + static_cast<uint64_t>(m) * ld_out + row0 + col4;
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

template <int CT>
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
        rg_cur[u] = ok ? fetch_tile_16x16_regs<CT>(g_row + off, lane) : make_uint2(0u, 0u);
        ru_cur[u] = ok ? fetch_tile_16x16_regs<CT>(u_row + off, lane) : make_uint2(0u, 0u);
    }
    for (uint32_t tj = tj_beg; tj < tj_end; tj += kU) {
        uint2 rg_nxt[kU], ru_nxt[kU];
        #pragma unroll
        for (uint32_t u = 0u; u < kU; ++u) {
            const bool ok = (tj + kU + u) < tj_end;
            const uint64_t noff = static_cast<uint64_t>(tj + kU + u) * kWd;
            rg_nxt[u] = ok ? fetch_tile_16x16_regs<CT>(g_row + noff, lane) : make_uint2(0u, 0u);
            ru_nxt[u] = ok ? fetch_tile_16x16_regs<CT>(u_row + noff, lane) : make_uint2(0u, 0u);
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

template <int CT>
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
            ? fetch_tile_16x16_regs<CT>(w_row + static_cast<uint64_t>(tj_beg + u) * kWd, lane)
            : make_uint2(0u, 0u);
    }
    for (uint32_t tj = tj_beg; tj < tj_end; tj += kU) {
        uint2 next_regs[kU];
        #pragma unroll
        for (uint32_t u = 0u; u < kU; ++u) {
            next_regs[u] = ((tj + kU + u) < tj_end)
                ? fetch_tile_16x16_regs<CT>(w_row + static_cast<uint64_t>(tj + kU + u) * kWd, lane)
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
    switch (ct) {
        case 0u: fitq_moe_w13_dot_ct_range<0>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile); break;
        case 1u: fitq_moe_w13_dot_ct_range<1>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile); break;
        case 2u: fitq_moe_w13_dot_ct_range<2>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile); break;
        case 3u: fitq_moe_w13_dot_ct_range<3>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile); break;
        case 4u: fitq_moe_w13_dot_ct_range<4>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile); break;
        case 5u: fitq_moe_w13_dot_ct_range<5>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile); break;
        case 6u: fitq_moe_w13_dot_ct_range<6>(ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half, acc_g, acc_u, a_base_tile); break;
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

// Split-K Pass 1 for Het MoE `w13` (`R <= 4`, `S = 4` -> 288 blocks at R=1, exact int32!).
// `UseLdsA == false`: ZERO LDS, ZERO barriers (the original kernel). `UseLdsA == true`: the block's
// `a_i8[r, k_slice]` is staged into LDS once (one block-uniform barrier, executed by ALL waves before the wave-level
// `row_w >= I` return) so the redundant per-tile activation loads become `ds_read_b64`; the host only selects this
// instantiation when the largest slice `((ceil(H/16 / splits)) * 16)` is <= `kFitqW13ALdsBytes`.
// The K-reduction order is identical in both instantiations.
template <bool UseLdsA>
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
        __shared__ int8_t s_a[kFitqW13ALdsBytes] __attribute__((aligned(16)));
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
        fitq_moe_w13_dispatch_range(ct, s_a, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half,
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
    fitq_moe_w13_dispatch_range(ct, ar, exp_base, ti_g, ti_u, nt_k, tj_beg, tj_end, lane, k_half,
                                acc_g, acc_u, 0u);

    const int32_t tot_g = acc_g + __shfl_xor(acc_g, 16);
    const int32_t tot_u = acc_u + __shfl_xor(acc_u, 16);
    if (k_half == 0u && row_g < I) {
        const uint64_t slot_base = (static_cast<uint64_t>(split) * total_pairs + pair) * (2ULL * I);
        partial_i32[slot_base + row_g]     = tot_g;
        partial_i32[slot_base + I + row_g] = tot_u;
    }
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

__device__ __forceinline__ float fitq_sign_bit(uint32_t word, uint32_t i) {
    return (((word >> i) & 1u) != 0u) ? -1.0f : 1.0f;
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
    switch (ct) {
        case 0u: fitq_moe_w2_dot_ct_range<0>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc); break;
        case 1u: fitq_moe_w2_dot_ct_range<1>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc); break;
        case 2u: fitq_moe_w2_dot_ct_range<2>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc); break;
        case 3u: fitq_moe_w2_dot_ct_range<3>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc); break;
        case 4u: fitq_moe_w2_dot_ct_range<4>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc); break;
        case 5u: fitq_moe_w2_dot_ct_range<5>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc); break;
        case 6u: fitq_moe_w2_dot_ct_range<6>(ar, exp_base, ti, nt_k, tj_beg, tj_end, lane, k_half, acc); break;
        default: break;
    }

    const int32_t tot = acc + __shfl_xor(acc, 16);
    if (k_half == 0u && row_g < H) {
        partial_i32[(static_cast<uint64_t>(split) * total_pairs + pair) * H + row_g] = tot;
    }
}

// Fused Split-K Pass 2 + top-k expert combine directly to `out_ptr [R, H]` (BF16 or FP32 partial for EP=2).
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
                                              bool out_is_f32) {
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
                                          bool out_is_f32) {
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
                                    uint32_t act) {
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

    __shared__ float s_g[128];
    __shared__ float s_u[128];

    const int32_t tot_g = acc_g + __shfl_xor(acc_g, 16);
    const int32_t tot_u = acc_u + __shfl_xor(acc_u, 16);
    if (k_half == 0u) {
        const float tok_s = (amax_f32[r] / 127.0f) * desc.unit * (1.0f / 256.0f);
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

// ============================================================================
// Plain8 HeadScreen: 4-bit group-32 screening table + certified top-64 exact rescore + exact fallback
// ============================================================================

constexpr uint32_t kHsBlocks     = 120u;  // 120 * 8 * {1,2,3,4} = 960/1920/2880/3840 waves (never in 2048*k +- 64)
constexpr uint32_t kHsBlkTopK    = 16u;   // 120 * 16 = 1920 candidates per token
constexpr uint32_t kHsFbBlocks   = 96u;
constexpr uint32_t kHsMaxGroups  = kFitqPlain8HsMaxK / 32u; // 256
constexpr uint32_t kHsCand       = kHsBlocks * kHsBlkTopK;  // 1920
constexpr uint32_t kArgmaxBlocks = 192u;                    // 192 * 8 = 1536 waves
constexpr float    kHsNegInf     = -__builtin_inff();
constexpr uint32_t kHsNanBits    = 0x7FC00000u;
constexpr uint32_t kHsNoId       = 0xFFFFFFFFu;

struct alignas(256) FitqPlain8HsWorkspace {
    uint4    a_even[kFitqPlain8HsMaxRows][kHsMaxGroups];
    uint4    a_odd[kFitqPlain8HsMaxRows][kHsMaxGroups];
    int32_t  sum_a_grp[kFitqPlain8HsMaxRows][kHsMaxGroups];
    float    norm_a[kFitqPlain8HsMaxRows];
    float    blk_cand_u[kFitqPlain8HsMaxRows][kHsCand];
    int32_t  blk_cand_id[kFitqPlain8HsMaxRows][kHsCand];
    float    blk_rest_max[kFitqPlain8HsMaxRows][kHsBlocks];
    uint32_t blk_bad[kFitqPlain8HsMaxRows][kHsBlocks];
    int32_t  top64_ids[kFitqPlain8HsMaxRows][kFitqPlain8HsTopK];
    float    u_cutoff[kFitqPlain8HsMaxRows];
    uint32_t row_fallback[kFitqPlain8HsMaxRows];
    uint32_t any_fallback;
    uint32_t fb_bits[kFitqPlain8HsMaxRows][kHsFbBlocks];
    uint32_t fb_uid[kFitqPlain8HsMaxRows][kHsFbBlocks];
};
static_assert(sizeof(FitqPlain8HsWorkspace) < 512u * 1024u, "HeadScreen workspace must stay compact");

struct alignas(256) FitqPlain8ArgmaxWorkspace {
    uint32_t blk_bits[kArgmaxBlocks];
    uint32_t blk_uid[kArgmaxBlocks];
};
static_assert(sizeof(FitqPlain8ArgmaxWorkspace) <= sizeof(FitqPlain8HsWorkspace), "argmax ws must fit HS ws");

__device__ __forceinline__ int32_t hs_dot16(int32_t acc, const uint4& a, const uint4& w) {
    acc = fitq_sudot4(a.x, w.x, acc);
    acc = fitq_sudot4(a.y, w.y, acc);
    acc = fitq_sudot4(a.z, w.z, acc);
    acc = fitq_sudot4(a.w, w.w, acc);
    return acc;
}

// Exact wave32 Plain8 int32 dot of one weight row (`k16` uint4 chunks) with the token row; 4x/2x/1x unrolled.
// Wrapping int32 sums are associative => bit-identical to `k_fitq_plain8_coalesced<true>` (`M == 1`). Wave-uniform.
__device__ __forceinline__ int32_t hs_p8_dot_wave(const uint4* __restrict__ w_row,
                                                  const uint4* __restrict__ a_row,
                                                  uint32_t k16,
                                                  uint32_t lane) {
    int32_t acc0 = 0, acc1 = 0;
    uint32_t i = lane;
    for (; i + 96u < k16; i += 128u) {
        const uint4 w0 = w_row[i];
        const uint4 w1 = w_row[i + 32u];
        const uint4 w2 = w_row[i + 64u];
        const uint4 w3 = w_row[i + 96u];
        const uint4 a0 = a_row[i];
        const uint4 a1 = a_row[i + 32u];
        const uint4 a2 = a_row[i + 64u];
        const uint4 a3 = a_row[i + 96u];
        acc0 = hs_dot16(acc0, a0, w0);
        acc1 = hs_dot16(acc1, a1, w1);
        acc0 = hs_dot16(acc0, a2, w2);
        acc1 = hs_dot16(acc1, a3, w3);
    }
    for (; i + 32u < k16; i += 64u) {
        const uint4 w0 = w_row[i];
        const uint4 w1 = w_row[i + 32u];
        const uint4 a0 = a_row[i];
        const uint4 a1 = a_row[i + 32u];
        acc0 = hs_dot16(acc0, a0, w0);
        acc1 = hs_dot16(acc1, a1, w1);
    }
    if (i < k16) {
        const uint4 w0 = w_row[i];
        const uint4 a0 = a_row[i];
        acc0 = hs_dot16(acc0, a0, w0);
    }
    int32_t tot = acc0 + acc1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor(tot, off);
    return tot;
}

__device__ __forceinline__ void hs_argmax_merge(uint32_t& bits, uint32_t& uid, uint32_t ob, uint32_t ou) {
    if (ink_argmax_better(__uint_as_float(ob), ou, __uint_as_float(bits), uid)) {
        bits = ob;
        uid  = ou;
    }
}

// Wave32 `ink_argmax_better` reduction; the result is only guaranteed on lane 0.
__device__ __forceinline__ void hs_wave_argmax(uint32_t& bits, uint32_t& uid) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t ob = __shfl_xor(bits, off);
        const uint32_t ou = __shfl_xor(uid, off);
        hs_argmax_merge(bits, uid, ob, ou);
    }
}

// Block-wide (8 waves) exact Plain8 logit argmax over rows `r = blockIdx.x*8 + wave + k*nblk*8` (`r < V`).
// Result is valid in every thread. Exact `k_fitq_plain8_coalesced<true>` float formula, lowest-id tie-break.
__device__ __forceinline__ void hs_exact_block_argmax(const int8_t* __restrict__ a_row_i8,
                                                      float amax_m,
                                                      int32_t suma_m,
                                                      const uint8_t* __restrict__ p8_u8,
                                                      const uint16_t* __restrict__ s_row_f16,
                                                      uint32_t V,
                                                      uint32_t K,
                                                      uint32_t nblk,
                                                      uint32_t& best_bits,
                                                      uint32_t& best_uid) {
    __shared__ uint32_t s_b[8];
    __shared__ uint32_t s_i[8];
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k16  = K >> 4;
    const uint4* a_row  = reinterpret_cast<const uint4*>(a_row_i8);
    const float tok_s   = (amax_m / 127.0f) * (1.0f / 256.0f);

    uint32_t bb = kHsNanBits;
    uint32_t bi = kHsNoId;
    for (uint32_t base = blockIdx.x * 8u; base < V; base += nblk * 8u) {
        const uint32_t r = base + wave;
        if (r < V) {
            const uint4* w_row = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r) * K);
            const int32_t tot = hs_p8_dot_wave(w_row, a_row, k16, lane);
            const float sr = __half2float(__ushort_as_half(s_row_f16[r]));
            const float centered = 256.0f * static_cast<float>(tot) -
                                   static_cast<float>(128 * 256) * static_cast<float>(suma_m);
            const float val = centered * tok_s * sr;
            hs_argmax_merge(bb, bi, __float_as_uint(val), r);
        }
    }
    if (lane == 0u) {
        s_b[wave] = bb;
        s_i[wave] = bi;
    }
    lds_barrier();
    best_bits = s_b[0];
    best_uid  = s_i[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_uid, s_b[w], s_i[w]);
    lds_barrier();
}

// ---------------------------------------------------------------------------------------------------------------
// Table build: 1 wave32 per row. Per 32-wide group: scale `s_u8 / 12`, 4-bit codes in [-7, 7] (+8 bias), error bound.
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_build(const uint8_t* __restrict__ p8_u8,
                            const uint16_t* __restrict__ s_row_f16,
                            uint8_t* __restrict__ q4_out,
                            uint8_t* __restrict__ gscale_out,
                            float* __restrict__ beta_out,
                            uint32_t V,
                            uint32_t K) {
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 8u + wave;
    if (r >= V) return;

    const uint32_t ng = K >> 5;
    const float sr = __half2float(__ushort_as_half(s_row_f16[r]));
    const uint4* w_row = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r) * K);
    uint4* q4_row = reinterpret_cast<uint4*>(q4_out + static_cast<uint64_t>(r) * (K >> 1));
    uint8_t* gs_row = gscale_out + static_cast<uint64_t>(r) * ng;

    float err2 = 0.0f;
    float w2   = 0.0f;
    for (uint32_t g = lane; g < ng; g += 32u) {
        const uint4 v0 = w_row[2u * g];
        const uint4 v1 = w_row[2u * g + 1u];
        const uint32_t wd[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        int32_t amax_i = 0;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                const int32_t w = static_cast<int32_t>((wd[j] >> (8u * b)) & 0xFFu) - 128;
                const int32_t aw = (w < 0) ? -w : w;
                amax_i = (aw > amax_i) ? aw : amax_i;
            }
        }
        const float scale_g = static_cast<float>(amax_i) / 7.0f;
        int32_t si = static_cast<int32_t>(ceilf(scale_g * 12.0f));
        si = (si > 255) ? 255 : si;
        si = (si < 1) ? 1 : si;
        const uint8_t s_u8 = static_cast<uint8_t>(si);
        const float s_eff = static_cast<float>(s_u8) / 12.0f;

        uint32_t pk[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (uint32_t c = 0u; c < 32u; ++c) {
            const float w = static_cast<float>(static_cast<int32_t>((wd[c >> 2] >> (8u * (c & 3u))) & 0xFFu) - 128);
            int32_t q = static_cast<int32_t>(rintf(w / s_eff));
            q = (q > 7) ? 7 : q;
            q = (q < -7) ? -7 : q;
            const float diff = w - static_cast<float>(q) * s_eff;
            err2 += diff * diff;
            w2 += w * w;
            // Element c lives in byte c / 2 (low nibble for even c, high nibble for odd c) => bit offset 4 * (c & 7).
            pk[c >> 3] |= static_cast<uint32_t>(q + 8) << (4u * (c & 7u));
        }
        q4_row[g] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        gs_row[g] = s_u8;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        err2 += __shfl_xor(err2, off);
        w2   += __shfl_xor(w2, off);
    }
    if (lane == 0u) {
        // Higham FP32 dot/sum rounding slack (gamma_K ~ K * 2^-23), so err2 == 0 rows still get a rigorous bound.
        const float gamma_w = static_cast<float>(K) * 1.2e-7f * sqrtf(w2);
        beta_out[r] = ink_isfinite(sr) ? ((sqrtf(err2) + gamma_w) * fabsf(sr) * 1.001f + 1e-4f)
                                       : __uint_as_float(kHsNanBits);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Stage 0: per token row: exact ||a||, even/odd byte split in 32-groups, per-group sums, clear fallback state.
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_prep_a(const int8_t* __restrict__ a_i8,
                             FitqPlain8HsWorkspace* __restrict__ ws,
                             uint32_t K) {
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t ng   = K >> 5;
    __shared__ int32_t s_sq[8];

    const uint4* a16 = reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(m) * K);
    int32_t sq = 0;
    for (uint32_t c = tid; c < (K >> 4); c += 256u) {
        const uint4 v = a16[c];
        const uint32_t wd[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                const int32_t x = static_cast<int8_t>((wd[j] >> (8u * b)) & 0xFFu);
                sq += x * x;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off);
    if (lane == 0u) s_sq[wave] = sq;

    if (tid < ng) {
        const uint4 v0 = a16[2u * tid];
        const uint4 v1 = a16[2u * tid + 1u];
        const uint32_t sw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        uint32_t ev[4], od[4];
        int32_t sum = 0;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t w0 = sw[2u * j];
            const uint32_t w1 = sw[2u * j + 1u];
            ev[j] = (w0 & 0xFFu) | (((w0 >> 16) & 0xFFu) << 8) | ((w1 & 0xFFu) << 16) | (((w1 >> 16) & 0xFFu) << 24);
            od[j] = ((w0 >> 8) & 0xFFu) | ((w0 >> 24) << 8) | (((w1 >> 8) & 0xFFu) << 16) | ((w1 >> 24) << 24);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                sum += static_cast<int8_t>((sw[j] >> (8u * b)) & 0xFFu);
            }
        }
        ws->a_even[m][tid]    = make_uint4(ev[0], ev[1], ev[2], ev[3]);
        ws->a_odd[m][tid]     = make_uint4(od[0], od[1], od[2], od[3]);
        ws->sum_a_grp[m][tid] = sum;
    }
    lds_barrier();
    if (tid == 0u) {
        int32_t tot = 0;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_sq[w];
        ws->norm_a[m]       = sqrtf(static_cast<float>(tot));
        ws->row_fallback[m] = 0u;
        if (m == 0u) ws->any_fallback = 0u;
    }
}

// Unsupported shape (`K % 32 != 0`, `K > kFitqPlain8HsMaxK`, no table): force the exact fallback for all rows.
__global__ __launch_bounds__(32, 1)
void k_fitq_plain8_hs_force_fallback(FitqPlain8HsWorkspace* __restrict__ ws, uint32_t M) {
    const uint32_t t = threadIdx.x;
    if (t < M) ws->row_fallback[t] = 1u;
    if (t == 0u) ws->any_fallback = 1u;
}

// ---------------------------------------------------------------------------------------------------------------
// Stage 1: 4-bit screen. Up to 4 token rows per block; each wave walks rows cyclically, keeps a sorted top-8 per
// token row in LDS (lane 0), folding every rejected/evicted finite bound into `rest`; the block then reduces its
// 64 wave-top items to a block top-16 + `rest` + `bad` flag (non-finite bound).
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_screen(const uint8_t* __restrict__ q4_data,
                             const uint8_t* __restrict__ gscale_u8,
                             const float* __restrict__ beta_f32,
                             const uint16_t* __restrict__ s_row_f16,
                             FitqPlain8HsWorkspace* __restrict__ ws,
                             uint32_t M,
                             uint32_t V,
                             uint32_t K) {
    const uint32_t m0 = blockIdx.y * 4u;
    if (m0 >= M) return;
    const uint32_t mr   = min(4u, M - m0);
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ng   = K >> 5;
    const uint32_t half = K >> 1;

    __shared__ float    s_wu[4][64];
    __shared__ int32_t  s_wid[4][64];
    __shared__ float    s_wrest[4][8];
    __shared__ uint32_t s_wbad[4][8];

    // Wave-private init of this wave's 8 slots per token row.
    s_wu[lane >> 3][wave * 8u + (lane & 7u)]  = kHsNegInf;
    s_wid[lane >> 3][wave * 8u + (lane & 7u)] = -1;
    if (lane < 4u) {
        s_wrest[lane][wave] = kHsNegInf;
        s_wbad[lane][wave]  = 0u;
    }
    wave_lds_fence();

    for (uint32_t base = blockIdx.x * 8u; base < V; base += kHsBlocks * 8u) {
        const uint32_t r = base + wave;
        if (r < V) {
            const uint4* q4_row = reinterpret_cast<const uint4*>(q4_data + static_cast<uint64_t>(r) * half);
            const uint8_t* gs_row = gscale_u8 + static_cast<uint64_t>(r) * ng;
            float approx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t g = lane; g < ng; g += 32u) {
                const uint4 qw = q4_row[g];
                const float s_eff = static_cast<float>(gs_row[g]) / 12.0f;
                const uint4 lo = make_uint4(qw.x & 0x0F0F0F0Fu, qw.y & 0x0F0F0F0Fu,
                                            qw.z & 0x0F0F0F0Fu, qw.w & 0x0F0F0F0Fu);
                const uint4 hi = make_uint4((qw.x >> 4) & 0x0F0F0F0Fu, (qw.y >> 4) & 0x0F0F0F0Fu,
                                            (qw.z >> 4) & 0x0F0F0F0Fu, (qw.w >> 4) & 0x0F0F0F0Fu);
                #pragma unroll
                for (uint32_t dm = 0u; dm < 4u; ++dm) {
                    if (dm < mr) {
                        const uint4 ae = ws->a_even[m0 + dm][g];
                        const uint4 ao = ws->a_odd[m0 + dm][g];
                        int32_t d = hs_dot16(0, ae, lo);
                        d = hs_dot16(d, ao, hi);
                        const int32_t dot32 = d - ws->sum_a_grp[m0 + dm][g] * 8;
                        approx[dm] += static_cast<float>(dot32) * s_eff;
                    }
                }
            }
            #pragma unroll
            for (uint32_t dm = 0u; dm < 4u; ++dm) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) approx[dm] += __shfl_xor(approx[dm], off);
            }
            if (lane == 0u) {
                const float sr     = __half2float(__ushort_as_half(s_row_f16[r]));
                const float beta_r = beta_f32[r];
                #pragma unroll
                for (uint32_t dm = 0u; dm < 4u; ++dm) {
                    if (dm < mr) {
                        const float u_r = sr * approx[dm] + ws->norm_a[m0 + dm] * beta_r;
                        if (!ink_isfinite(u_r)) {
                            s_wbad[dm][wave] = 1u;
                        } else {
                            float cu = u_r;
                            if (cu > s_wu[dm][wave * 8u + 7u]) {
                                int32_t ci = static_cast<int32_t>(r);
                                #pragma unroll
                                for (uint32_t k = 0u; k < 8u; ++k) {
                                    const float   bu = s_wu[dm][wave * 8u + k];
                                    const int32_t bi = s_wid[dm][wave * 8u + k];
                                    if (cu > bu) {
                                        s_wu[dm][wave * 8u + k]  = cu;
                                        s_wid[dm][wave * 8u + k] = ci;
                                        cu = bu;
                                        ci = bi;
                                    }
                                }
                            }
                            s_wrest[dm][wave] = fmaxf(s_wrest[dm][wave], cu);
                        }
                    }
                }
            }
            wave_lds_fence();
        }
    }
    lds_barrier();

    if (wave < mr) {
        const uint32_t dm = wave;
        const uint32_t m  = m0 + dm;
        const uint32_t b  = blockIdx.x;
        float    rest = kHsNegInf;
        uint32_t bad  = 0u;
        if (lane < 8u) {
            rest = s_wrest[dm][lane];
            bad  = s_wbad[dm][lane];
        }
        for (uint32_t k = 0u; k < kHsBlkTopK; ++k) {
            const float u0 = s_wu[dm][lane];
            const float u1 = s_wu[dm][lane + 32u];
            float    bu = u0;
            uint32_t bp = lane;
            if (u1 > u0) {
                bu = u1;
                bp = lane + 32u;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    ou = __shfl_xor(bu, off);
                const uint32_t op = __shfl_xor(bp, off);
                if (ou > bu || (ou == bu && op < bp)) {
                    bu = ou;
                    bp = op;
                }
            }
            if (lane == 0u) {
                ws->blk_cand_u[m][b * kHsBlkTopK + k]  = bu;
                ws->blk_cand_id[m][b * kHsBlkTopK + k] = s_wid[dm][bp];
                s_wu[dm][bp]  = kHsNegInf;
                s_wid[dm][bp] = -1;
            }
            wave_lds_fence();
        }
        rest = fmaxf(rest, fmaxf(s_wu[dm][lane], s_wu[dm][lane + 32u]));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            rest = fmaxf(rest, __shfl_xor(rest, off));
            bad |= __shfl_xor(bad, off);
        }
        if (lane == 0u) {
            ws->blk_rest_max[m][b] = rest;
            ws->blk_bad[m][b]      = bad;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Stage 2: per token row: global top-64 over the 1920 block candidates + certificate cutoff `u_cutoff`.
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_merge(FitqPlain8HsWorkspace* __restrict__ ws) {
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float    s_u[kHsCand];
    __shared__ int32_t  s_id[kHsCand];
    __shared__ float    w_u[8];
    __shared__ int32_t  w_pos[8];
    __shared__ uint32_t w_bad[8];

    for (uint32_t i = tid; i < kHsCand; i += 256u) {
        s_u[i]  = ws->blk_cand_u[m][i];
        s_id[i] = ws->blk_cand_id[m][i];
    }
    float    rest = kHsNegInf;
    uint32_t bad  = 0u;
    if (tid < kHsBlocks) {
        rest = ws->blk_rest_max[m][tid];
        bad  = ws->blk_bad[m][tid];
    }
    lds_barrier();

    for (uint32_t k = 0u; k < kFitqPlain8HsTopK; ++k) {
        float   bu = kHsNegInf;
        int32_t bp = 0x7FFFFFFF;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t pos = tid + j * 256u;
            if (pos < kHsCand) {
                const float u = s_u[pos];
                if (u > bu || (u == bu && static_cast<int32_t>(pos) < bp)) {
                    bu = u;
                    bp = static_cast<int32_t>(pos);
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ou = __shfl_xor(bu, off);
            const int32_t op = __shfl_xor(bp, off);
            if (ou > bu || (ou == bu && op < bp)) {
                bu = ou;
                bp = op;
            }
        }
        if (lane == 0u) {
            w_u[wave]   = bu;
            w_pos[wave] = bp;
        }
        lds_barrier();
        float   win_u = w_u[0];
        int32_t win   = w_pos[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            const float   ou = w_u[w];
            const int32_t op = w_pos[w];
            if (ou > win_u || (ou == win_u && op < win)) {
                win_u = ou;
                win   = op;
            }
        }
        if (tid == 0u) {
            ws->top64_ids[m][k] = s_id[win];
            s_u[win]  = kHsNegInf;
            s_id[win] = -1;
        }
        lds_barrier();
    }

    // Everything picked is now -inf: the remaining max is the best bound of any non-selected candidate.
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t pos = tid + j * 256u;
        if (pos < kHsCand) rest = fmaxf(rest, s_u[pos]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        rest = fmaxf(rest, __shfl_xor(rest, off));
        bad |= __shfl_xor(bad, off);
    }
    if (lane == 0u) {
        w_u[wave]   = rest;
        w_bad[wave] = bad;
    }
    lds_barrier();
    if (tid == 0u) {
        float    r_all = w_u[0];
        uint32_t b_all = w_bad[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            r_all = fmaxf(r_all, w_u[w]);
            b_all |= w_bad[w];
        }
        ws->u_cutoff[m] = (b_all != 0u) ? __uint_as_float(kHsNanBits) : r_all;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Stage 3: exact rescore of the 64 candidates (bit-identical Plain8 formula) + certificate check.
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_rescore(const int8_t* __restrict__ a_i8,
                              const float* __restrict__ amax_f32,
                              const int32_t* __restrict__ sum_a_i32,
                              const uint8_t* __restrict__ p8_u8,
                              const uint16_t* __restrict__ s_row_f16,
                              FitqPlain8HsWorkspace* __restrict__ ws,
                              int32_t* __restrict__ out_ids,
                              uint32_t* __restrict__ out_vals_u32,
                              uint32_t K) {
    const uint32_t m    = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k16  = K >> 4;

    __shared__ uint32_t s_bits[kFitqPlain8HsTopK];
    __shared__ uint32_t s_uid[kFitqPlain8HsTopK];

    const uint4* a_row   = reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(m) * K);
    const float  amax_m  = amax_f32[m];
    const float  tok_s   = (amax_m / 127.0f) * (1.0f / 256.0f);
    const int32_t suma_m = sum_a_i32[m];

    for (uint32_t c = wave; c < kFitqPlain8HsTopK; c += 8u) {
        const int32_t id = ws->top64_ids[m][c];
        uint32_t bits = kHsNanBits;
        uint32_t uid  = kHsNoId;
        if (id >= 0) {
            const uint32_t r = static_cast<uint32_t>(id);
            const uint4* w_row = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r) * K);
            const int32_t tot = hs_p8_dot_wave(w_row, a_row, k16, lane);
            const float sr = __half2float(__ushort_as_half(s_row_f16[r]));
            const float centered = 256.0f * static_cast<float>(tot) -
                                   static_cast<float>(128 * 256) * static_cast<float>(suma_m);
            bits = __float_as_uint(centered * tok_s * sr);
            uid  = r;
        }
        if (lane == 0u) {
            s_bits[c] = bits;
            s_uid[c]  = uid;
        }
    }
    lds_barrier();

    if (wave == 0u) {
        uint32_t bb = s_bits[lane];
        uint32_t bi = s_uid[lane];
        hs_argmax_merge(bb, bi, s_bits[lane + 32u], s_uid[lane + 32u]);
        hs_wave_argmax(bb, bi);
        if (lane == 0u) {
            const float best_val = __uint_as_float(bb);
            const float u_cut    = ws->u_cutoff[m];
            // Certificate requires a finite cutoff: NaN / +-inf (including the no-non-candidate `-inf` case) falls back.
            const bool ok = (bi != kHsNoId) && ink_isfinite(best_val) && (amax_m > 0.0f) && ink_isfinite(amax_m) &&
                            ink_isfinite(u_cut) &&
                            (best_val >= u_cut * (amax_m / 127.0f) + 1e-3f);
            if (ok) {
                out_ids[m]          = static_cast<int32_t>(bi);
                out_vals_u32[m]     = bb;
                ws->row_fallback[m] = 0u;
            } else {
                ws->row_fallback[m] = 1u;
                atomicOr(&ws->any_fallback, 1u);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Stage 4: exact device-side fallback over the whole vocabulary for uncertified rows (no-op when none).
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_fallback_p1(const int8_t* __restrict__ a_i8,
                                  const float* __restrict__ amax_f32,
                                  const int32_t* __restrict__ sum_a_i32,
                                  const uint8_t* __restrict__ p8_u8,
                                  const uint16_t* __restrict__ s_row_f16,
                                  FitqPlain8HsWorkspace* __restrict__ ws,
                                  uint32_t V,
                                  uint32_t K) {
    if (ws->any_fallback == 0u) return;
    const uint32_t m = blockIdx.y;
    if (ws->row_fallback[m] == 0u) return;
    uint32_t bb, bi;
    hs_exact_block_argmax(a_i8 + static_cast<uint64_t>(m) * K, amax_f32[m], sum_a_i32[m], p8_u8, s_row_f16,
                          V, K, gridDim.x, bb, bi);
    if (threadIdx.x == 0u) {
        ws->fb_bits[m][blockIdx.x] = bb;
        ws->fb_uid[m][blockIdx.x]  = bi;
    }
}

__global__ __launch_bounds__(128, 2)
void k_fitq_plain8_hs_fallback_p2(FitqPlain8HsWorkspace* __restrict__ ws,
                                  int32_t* __restrict__ out_ids,
                                  uint32_t* __restrict__ out_vals_u32) {
    if (ws->any_fallback == 0u) return;
    const uint32_t m = blockIdx.x;
    if (ws->row_fallback[m] == 0u) return;
    // Same block count as `k_fitq_plain8_hs_fallback_p1` for this chunk size (gridDim.x == chunk rows).
    const uint32_t fb_blks = (gridDim.x == 8u || gridDim.x == 16u) ? 92u : kHsFbBlocks;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint32_t s_b[4];
    __shared__ uint32_t s_i[4];

    uint32_t bb = kHsNanBits;
    uint32_t bi = kHsNoId;
    if (tid < fb_blks) {
        bb = ws->fb_bits[m][tid];
        bi = ws->fb_uid[m][tid];
    }
    hs_wave_argmax(bb, bi);
    if (lane == 0u) {
        s_b[wave] = bb;
        s_i[wave] = bi;
    }
    lds_barrier();
    if (tid == 0u) {
        uint32_t fb = s_b[0];
        uint32_t fi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) hs_argmax_merge(fb, fi, s_b[w], s_i[w]);
        out_ids[m]      = (fi == kHsNoId) ? 0 : static_cast<int32_t>(fi);
        out_vals_u32[m] = (fi == kHsNoId) ? kHsNanBits : fb;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Fused exact `M == 1` Plain8 GEMV + argmax (no screen table).
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_argmax_p1(const int8_t* __restrict__ a_i8,
                             const float* __restrict__ amax_f32,
                             const int32_t* __restrict__ sum_a_i32,
                             const uint8_t* __restrict__ p8_u8,
                             const uint16_t* __restrict__ s_row_f16,
                             FitqPlain8ArgmaxWorkspace* __restrict__ ws,
                             uint32_t N,
                             uint32_t K) {
    uint32_t bb, bi;
    hs_exact_block_argmax(a_i8, amax_f32[0], sum_a_i32[0], p8_u8, s_row_f16, N, K, gridDim.x, bb, bi);
    if (threadIdx.x == 0u) {
        ws->blk_bits[blockIdx.x] = bb;
        ws->blk_uid[blockIdx.x]  = bi;
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_argmax_p2(const FitqPlain8ArgmaxWorkspace* __restrict__ ws,
                             int32_t* __restrict__ out_id,
                             float* __restrict__ out_val,
                             uint32_t num_blks) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint32_t s_b[8];
    __shared__ uint32_t s_i[8];

    uint32_t bb = kHsNanBits;
    uint32_t bi = kHsNoId;
    for (uint32_t b = tid; b < num_blks; b += 256u) hs_argmax_merge(bb, bi, ws->blk_bits[b], ws->blk_uid[b]);
    hs_wave_argmax(bb, bi);
    if (lane == 0u) {
        s_b[wave] = bb;
        s_i[wave] = bi;
    }
    lds_barrier();
    if (tid == 0u) {
        uint32_t fb = s_b[0];
        uint32_t fi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(fb, fi, s_b[w], s_i[w]);
        *out_id  = (fi == kHsNoId) ? 0 : static_cast<int32_t>(fi);
        *out_val = __uint_as_float((fi == kHsNoId) ? kHsNanBits : fb);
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

} // namespace

// ============================================================================
// Public Host Launchers (Zero HIP Leakage via `fitq_launchers.hpp`)
// ============================================================================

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
    // Plain8 Split-K (BF16 or F32 output; scratch <= max(4*16*1024, 2*16*3456, 1*16*9216) * 4 B = 576 KiB <= 2 MiB).
    if (p.kind == FitqStorageKind::Plain8 &&
        splitk_f32_scratch != nullptr &&
        p.M <= 16u && p.N <= 9216u && p.K >= 1024u && (p.K % 16u) == 0u) {
        const uint32_t kSplits = (p.N <= 1024u) ? 4u : ((p.N <= 3456u) ? 2u : 1u);
        const uint32_t gx_p1   = avoid_2048_wave_stall((p.N + 7u) / 8u, kSplits, 256u);
        const uint32_t gx_p2   = avoid_2048_wave_stall(nb, p.M, 128u);
        hipLaunchKernelGGL(k_fitq_dense_plain8_splitk_p1,
                           dim3(gx_p1, kSplits), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const uint8_t*>(w_payload),
                           static_cast<int32_t*>(splitk_f32_scratch),
                           p.M, p.N, p.K, kSplits);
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
                           c256_p8, unit_p8, p.out_is_f32);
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
        auto run_sk = [&]<int CT>() {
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
                               c256, eff_unit, p.out_is_f32);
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
                           p.M, p.N, p.K, p.rot_out, p.unit, p.out_is_f32, ld_out);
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
                                     void* splitk_ws) {
    if (p.num_rows == 0u || p.topk == 0u) return;
    (void)w13_code_mask;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t total_pairs = p.num_rows * p.topk;
    const uint32_t gx = (p.inter_size + 127u) / 128u;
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
        const uint32_t kSplits = (p.inter_size == 256u)
            ? ((p.num_rows == 1u) ? kQ4R1Splits256 : ((p.num_rows == 2u) ? 8u : 4u))
            : ((p.num_rows == 1u) ? 6u : ((p.num_rows == 2u) ? 4u : 2u));
        const uint32_t gx_p1 = avoid_2048_wave_stall(gx, total_pairs * kSplits, 256u);
        auto launch_p1 = [&]<bool L>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_simt_splitk_p1<L>),
                               dim3(gx_p1, total_pairs, kSplits), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const int32_t*>(expert_ids_i32),
                               static_cast<const uint32_t*>(w13_slab_u32),
                               w13_descs_dev,
                               static_cast<int32_t*>(splitk_ws),
                               p.num_rows, p.topk, p.hidden_size, p.inter_size, kSplits);
        };
        if (fitq_w13_lds_a_fits(p.hidden_size, kSplits)) launch_p1.template operator()<true>();
        else                                              launch_p1.template operator()<false>();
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
    if (splitk_ws != nullptr && p.num_rows <= 5u && p.inter_size == 1152u &&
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
        auto launch_p1 = [&]<bool L>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_moe_w13_het_simt_splitk_p1<L>),
                               dim3(gx_p1, total_pairs, kSplits), dim3(256), 0, s,
                               static_cast<const int8_t*>(a_i8),
                               static_cast<const int32_t*>(expert_ids_i32),
                               static_cast<const uint32_t*>(w13_slab_u32),
                               w13_descs_dev,
                               static_cast<int32_t*>(splitk_ws),
                               p.num_rows, p.topk, p.hidden_size, p.inter_size, kSplits);
        };
        if (fitq_w13_lds_a_fits(p.hidden_size, kSplits)) launch_p1.template operator()<true>();
        else                                              launch_p1.template operator()<false>();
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
    hipLaunchKernelGGL(k_fitq_moe_w13_het_a8_simt_all,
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
                                            bool out_is_f32) {
    if (p.num_rows == 0u || p.topk == 0u) return;
    (void)w2_code_mask;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t total_pairs = p.num_rows * p.topk;
    const uint32_t gx = (p.hidden_size + 127u) / 128u;
    static const uint32_t kR1Splits = []() {
        const char* v = std::getenv("MAGNETO_FITQ_MOE_SPLITK_R1_W2");
        if (v != nullptr && v[0] != '\0') {
            const unsigned long x = std::strtoul(v, nullptr, 10);
            if (x >= 1ul && x <= 16ul) return static_cast<uint32_t>(x);
        }
        return 4u; // 18*8*4 = 576 blocks = exact 9.000 blocks/CU on 64-CU R9700!
    }();
    const uint32_t kSplits = (p.num_rows == 1u) ? kR1Splits : ((p.num_rows == 2u) ? 2u : 1u);
    const uint32_t gx_p1   = avoid_2048_wave_stall(gx, total_pairs * kSplits, 256u);
    // True single-pass `w2 + combine` (zero scratch, one launch, bit-identical to Split-K p1 + p2_combine).
    // `MAGNETO_FITQ_W2_SINGLEPASS`: unset / `1` => R in [1..4]; `n >= 2` => R in [n..4] (e.g. `2` keeps R=1 on
    // Split-K); `0` => disabled (always the 2-launch Split-K path).
    static const uint32_t kSpMinR = []() {
        const char* v = std::getenv("MAGNETO_FITQ_W2_SINGLEPASS");
        if (v != nullptr && v[0] != '\0') {
            const unsigned long x = std::strtoul(v, nullptr, 10);
            return static_cast<uint32_t>(x > 8ul ? 8ul : x);
        }
        return 1u;
    }();
    if (kSpMinR >= 1u && p.num_rows >= kSpMinR && p.num_rows <= 4u && p.topk == 8u &&
        p.inter_size != 0u && p.inter_size <= kFitqW2SpMaxI && (p.inter_size & 15u) == 0u) {
        const uint32_t gx_sp = avoid_2048_wave_stall(gx, p.num_rows, 256u); // 8*gx*R waves, far below 2048
        hipLaunchKernelGGL(k_fitq_moe_w2_het_simt_fused_combine,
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
        return;
    }
    hipLaunchKernelGGL(k_fitq_moe_w2_het_simt_splitk_p1,
                       dim3(gx_p1, total_pairs, kSplits), dim3(256), 0, s,
                       static_cast<const int8_t*>(mid_a8),
                       static_cast<const int32_t*>(expert_ids_i32),
                       static_cast<const uint32_t*>(w2_slab_u32),
                       w2_descs_dev,
                       static_cast<int32_t*>(splitk_ws),
                       p.num_rows, p.topk, p.hidden_size, p.inter_size, kSplits);
    hipLaunchKernelGGL(k_fitq_moe_w2_het_simt_splitk_p2_combine,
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

void launch_fitq_moe_scatter_combine_bf16(void* stream,
                                          const void* y_pair_bf16,
                                          const void* tok_pair_pos_i32,
                                          void* out_ptr,
                                          uint32_t num_rows,
                                          uint32_t topk,
                                          uint32_t hidden_size,
                                          bool out_is_f32) {
    if (num_rows == 0u || hidden_size == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if ((hidden_size & 7u) == 0u && topk <= 16u) {
        const uint32_t h8  = hidden_size >> 3;
        const uint32_t blk = (h8 <= 288u) ? 288u : 256u;
        const uint32_t gx  = (h8 + blk - 1u) / blk;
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

// ============================================================================
// Plain8 HeadScreen / fused argmax host API (`fitq_head_screen.hpp`)
// ============================================================================

namespace {
constexpr uint64_t hs_align256(uint64_t x) noexcept { return (x + 255ULL) & ~255ULL; }
} // namespace

FitqPlain8HsTableSizes fitq_plain8_hs_table_sizes(uint32_t V, uint32_t K) noexcept {
    FitqPlain8HsTableSizes t;
    if (V == 0u || K == 0u) return t;
    t.q4_bytes     = hs_align256(static_cast<uint64_t>(V) * ((K + 1u) / 2u));
    t.gscale_bytes = hs_align256(static_cast<uint64_t>(V) * ((K + 31u) / 32u));
    t.beta_bytes   = hs_align256(static_cast<uint64_t>(V) * 4ULL);
    t.total_bytes  = t.q4_bytes + t.gscale_bytes + t.beta_bytes;
    return t;
}

uint64_t fitq_plain8_hs_table_bytes(uint32_t V, uint32_t K) noexcept {
    return fitq_plain8_hs_table_sizes(V, K).total_bytes;
}

uint64_t fitq_plain8_hs_workspace_bytes(uint32_t /*M*/, uint32_t /*V*/) noexcept {
    return hs_align256(sizeof(FitqPlain8HsWorkspace));
}

uint64_t fitq_plain8_argmax_workspace_bytes(uint32_t /*N*/) noexcept {
    return hs_align256(sizeof(FitqPlain8ArgmaxWorkspace));
}

void launch_fitq_plain8_hs_build(void* stream,
                                 const void* p8_u8,
                                 const void* s_row_f16,
                                 void* q4_out,
                                 void* gscale_u8_out,
                                 void* beta_f32_out,
                                 uint32_t V,
                                 uint32_t K) {
    if (V == 0u || K == 0u || (K & 31u) != 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = avoid_2048_wave_stall((V + 7u) / 8u, 1u, 256u);
    hipLaunchKernelGGL(k_fitq_plain8_hs_build,
                       dim3(gx), dim3(256), 0, s,
                       static_cast<const uint8_t*>(p8_u8),
                       static_cast<const uint16_t*>(s_row_f16),
                       static_cast<uint8_t*>(q4_out),
                       static_cast<uint8_t*>(gscale_u8_out),
                       static_cast<float*>(beta_f32_out),
                       V, K);
}

void launch_fitq_plain8_hs_pipeline(void* stream,
                                    const void* a_i8,
                                    const void* amax_f32,
                                    const void* sum_a_i32,
                                    const void* p8_u8,
                                    const void* s_row_f16,
                                    const void* q4_data,
                                    const void* gscale_u8,
                                    const void* beta_f32,
                                    void* ws_dev,
                                    void* out_ids_i32,
                                    void* out_vals_f32,
                                    uint32_t M,
                                    uint32_t V,
                                    uint32_t K) {
    if (M == 0u || V == 0u || K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    auto* ws = static_cast<FitqPlain8HsWorkspace*>(ws_dev);
    const bool screen_ok = ((K & 31u) == 0u) && (K <= kFitqPlain8HsMaxK) &&
                           q4_data != nullptr && gscale_u8 != nullptr && beta_f32 != nullptr;

    // Rows are processed in chunks of at most `kFitqPlain8HsMaxRows` (the workspace is sized for one chunk).
    for (uint32_t m0 = 0u; m0 < M; m0 += kFitqPlain8HsMaxRows) {
        const uint32_t mc = ((M - m0) < kFitqPlain8HsMaxRows) ? (M - m0) : kFitqPlain8HsMaxRows;
        const int8_t*  a_c    = static_cast<const int8_t*>(a_i8) + static_cast<uint64_t>(m0) * K;
        const float*   amax_c = static_cast<const float*>(amax_f32) + m0;
        const int32_t* suma_c = static_cast<const int32_t*>(sum_a_i32) + m0;
        int32_t*  ids_c  = static_cast<int32_t*>(out_ids_i32) + m0;
        uint32_t* vals_c = static_cast<uint32_t*>(out_vals_f32) + m0;
        const uint8_t*  p8   = static_cast<const uint8_t*>(p8_u8);
        const uint16_t* srow = static_cast<const uint16_t*>(s_row_f16);

        if (screen_ok) {
            hipLaunchKernelGGL(k_fitq_plain8_hs_prep_a, dim3(mc), dim3(256), 0, s, a_c, ws, K);
            hipLaunchKernelGGL(k_fitq_plain8_hs_screen,
                               dim3(kHsBlocks, (mc + 3u) / 4u), dim3(256), 0, s,
                               static_cast<const uint8_t*>(q4_data),
                               static_cast<const uint8_t*>(gscale_u8),
                               static_cast<const float*>(beta_f32),
                               srow, ws, mc, V, K);
            hipLaunchKernelGGL(k_fitq_plain8_hs_merge, dim3(mc), dim3(256), 0, s, ws);
            hipLaunchKernelGGL(k_fitq_plain8_hs_rescore, dim3(mc), dim3(256), 0, s,
                               a_c, amax_c, suma_c, p8, srow, ws, ids_c, vals_c, K);
        } else {
            hipLaunchKernelGGL(k_fitq_plain8_hs_force_fallback, dim3(1), dim3(32), 0, s, ws, mc);
        }
        // Fallback kernels exit immediately (device-side flag) when every row was certified.
        const uint32_t fb_blks = (mc == 8u || mc == 16u) ? 92u : kHsFbBlocks;
        hipLaunchKernelGGL(k_fitq_plain8_hs_fallback_p1, dim3(fb_blks, mc), dim3(256), 0, s,
                           a_c, amax_c, suma_c, p8, srow, ws, V, K);
        hipLaunchKernelGGL(k_fitq_plain8_hs_fallback_p2, dim3(mc), dim3(128), 0, s, ws, ids_c, vals_c);
    }
}

void launch_fitq_plain8_coalesced_argmax(void* stream,
                                         const void* a_i8,
                                         const void* amax_f32,
                                         const void* sum_a_i32,
                                         const void* p8_u8,
                                         const void* s_row_f16,
                                         void* ws_dev,
                                         void* out_id_i32,
                                         void* out_val_f32,
                                         uint32_t N,
                                         uint32_t K) {
    if (N == 0u || K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    auto* ws = static_cast<FitqPlain8ArgmaxWorkspace*>(ws_dev);
    const uint32_t nb_rows  = (N + 7u) / 8u;
    const uint32_t num_blks = (nb_rows < kArgmaxBlocks) ? nb_rows : kArgmaxBlocks;
    hipLaunchKernelGGL(k_fitq_plain8_argmax_p1, dim3(num_blks), dim3(256), 0, s,
                       static_cast<const int8_t*>(a_i8),
                       static_cast<const float*>(amax_f32),
                       static_cast<const int32_t*>(sum_a_i32),
                       static_cast<const uint8_t*>(p8_u8),
                       static_cast<const uint16_t*>(s_row_f16),
                       ws, N, K);
    hipLaunchKernelGGL(k_fitq_plain8_argmax_p2, dim3(1), dim3(256), 0, s,
                       static_cast<const FitqPlain8ArgmaxWorkspace*>(ws),
                       static_cast<int32_t*>(out_id_i32),
                       static_cast<float*>(out_val_f32),
                       num_blks);
}

} // namespace magneto::kernels
