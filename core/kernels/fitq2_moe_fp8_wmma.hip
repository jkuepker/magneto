// core/kernels/fitq2_moe_fp8_wmma.hip — FITQ 2.0 routed-MoE prefill (fast-math TU): FP8 WMMA (sections 1-4,
// opt-in) and INT8 v2 (section 5).
//
// See `fitq2_moe_fp8_wmma.hpp` for layouts, requirements and the accuracy caveat.
//
// WMMA layout (identical to `fitq2_wmma.hip`): A = activations, B = weights. Lane `l` holds row `l & 15` of each
// operand, 8 K-elements starting at `(l >> 4) * 8`; the FP32 accumulator of lane `l` holds output column `l & 15`
// for token rows `(l >> 4) * 8 + j`, `j = 0..7`.
//
// Occupancy: `w13` / `w2` use `BM = 64`, `__launch_bounds__(256, 2)`, LDS ~17 / ~19 KiB, FP32 accumulators
// 64 VGPRs each (`w13`: gate + up; `w2`: block accumulator + scaled sum). Only LDS barriers are used.

#include "fitq2_moe_fp8_wmma.hpp"

#include "fitq2_device.cuh"

#include <cstdlib>
#include <type_traits>

namespace magneto::kernels {

using namespace fitq2_dev;

namespace {

constexpr uint32_t kFp8BM       = 64u;
constexpr uint32_t kFp8BN       = 128u;
constexpr uint32_t kFp8BK       = 64u;
constexpr uint32_t kFp8BKStride = kFp8BK + 16u;
constexpr uint32_t kFp8MTiles   = kFp8BM / 16u;
constexpr uint32_t kFp8MaxK     = 4096u;
constexpr uint32_t kFp8MaxBlks  = 32u;

typedef float fq2f_v8f32 __attribute__((ext_vector_type(8)));
typedef int   fq2f_v2i32 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ fq2f_v8f32 fq2f_zero8() {
    return fq2f_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}

__device__ __forceinline__ fq2f_v8f32 fq2f_wmma(fq2f_v2i32 a, fq2f_v2i32 b, fq2f_v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

// Four FP32 -> four E4M3 bytes (round-to-nearest-even). Callers keep |x| <= 448.
__device__ __forceinline__ uint32_t fq2f_pack4(float a, float b, float c, float d) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
#else
    (void)a;
    (void)b;
    (void)c;
    (void)d;
    return 0u;
#endif
}

__device__ __forceinline__ uint32_t fq2f_pack4_centred(uint32_t q, float centre) {
    return fq2f_pack4(static_cast<float>(q & 0xFFu) - centre,
                      static_cast<float>((q >> 8) & 0xFFu) - centre,
                      static_cast<float>((q >> 16) & 0xFFu) - centre,
                      static_cast<float>(q >> 24) - centre);
}

// Exponent-bit test: unlike `isfinite`, fast-math cannot fold it away.
__device__ __forceinline__ float fq2f_finite_or_zero(float v) {
    return ((__float_as_uint(v) & 0x7F800000u) != 0x7F800000u) ? v : 0.0f;
}

__device__ __forceinline__ float fq2f_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off));
    return v;
}

// Quantize the 4 values each lane owns of one 128-wide block (`block128[lane * 4 + i]`) to E4M3 with a shared
// wave-wide scale. Writes 4 bytes to `dst4` and returns the scale.
__device__ __forceinline__ float fq2f_quant_block128(const float* block128, uint32_t lane, uint32_t* dst4) {
    const float4 v    = *reinterpret_cast<const float4*>(block128 + lane * 4u);
    float        amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax              = fq2f_wave_max(amax);
    const float inv   = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    *dst4             = fq2f_pack4(fminf(fmaxf(v.x * inv, -448.0f), 448.0f), fminf(fmaxf(v.y * inv, -448.0f), 448.0f),
                                   fminf(fmaxf(v.z * inv, -448.0f), 448.0f), fminf(fmaxf(v.w * inv, -448.0f), 448.0f));
    return amax * (1.0f / 448.0f);
}

// ============================================================================
// 1. Activation producers: one workgroup (8 waves) per token row
// ============================================================================

__global__ __launch_bounds__(256, 2)
void k_fitq2_fp8_rotate_quant(const uint16_t* __restrict__ x,
                              const uint32_t* __restrict__ sign_in,
                              uint8_t* __restrict__ a_fp8,
                              float* __restrict__ row_scale,
                              uint32_t M,
                              uint32_t K,
                              uint32_t rot_in) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    __shared__ __attribute__((aligned(16))) float s_x[kFp8MaxK];
    __shared__ float s_wmax[8];

    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint16_t* xr  = x + static_cast<uint64_t>(row) * K;

    float lmax = 0.0f;
    for (uint32_t blk = wave * 128u; blk < K; blk += 8u * 128u) {
        const uint32_t col = blk + lane * 4u;
        const uint2    u   = *reinterpret_cast<const uint2*>(xr + col);
        float          v[4] = {bf2f(static_cast<uint16_t>(u.x & 0xFFFFu)), bf2f(static_cast<uint16_t>(u.x >> 16)),
                               bf2f(static_cast<uint16_t>(u.y & 0xFFFFu)), bf2f(static_cast<uint16_t>(u.y >> 16))};
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            v[i] = fq2f_finite_or_zero(v[i]);
            if (rot_in > 1u && sign_in != nullptr) v[i] *= fitq_sign_at(sign_in, col + i);
            s_x[col + i] = v[i];
        }
        wave32_hadamard_lds_128_strict(s_x + blk, lane, rot_in);
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) lmax = fmaxf(lmax, fabsf(s_x[col + i]));
    }
    lmax = fq2f_wave_max(lmax);
    if (lane == 0u) s_wmax[wave] = lmax;
    lds_barrier();

    float amax = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) amax = fmaxf(amax, s_wmax[w]);
    const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;

    for (uint32_t blk = wave * 128u; blk < K; blk += 8u * 128u) {
        const uint32_t col = blk + lane * 4u;
        const float4   v   = *reinterpret_cast<const float4*>(s_x + col);
        *reinterpret_cast<uint32_t*>(a_fp8 + static_cast<uint64_t>(row) * K + col) = fq2f_pack4(
            fminf(fmaxf(v.x * inv, -448.0f), 448.0f), fminf(fmaxf(v.y * inv, -448.0f), 448.0f),
            fminf(fmaxf(v.z * inv, -448.0f), 448.0f), fminf(fmaxf(v.w * inv, -448.0f), 448.0f));
    }
    if (threadIdx.x == 0u) row_scale[row] = amax * (1.0f / 448.0f);
}

__global__ __launch_bounds__(256, 2)
void k_fitq2_a8_to_fp8(const int8_t* __restrict__ a_i8,
                       const float* __restrict__ scale_blk,
                       uint8_t* __restrict__ a_fp8,
                       float* __restrict__ row_scale,
                       uint32_t M,
                       uint32_t K) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    __shared__ float s_sc[kFp8MaxK / 128u];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nblk = K >> 7;
    if (tid < nblk) s_sc[tid] = scale_blk[static_cast<uint64_t>(row) * nblk + tid];
    lds_barrier();

    float sc_max = 0.0f;
    for (uint32_t b = 0u; b < nblk; ++b) sc_max = fmaxf(sc_max, s_sc[b]);
    // |i8 * scale_blk| <= 127 * sc_max maps to exactly 448.
    const float rs     = sc_max * (127.0f / 448.0f);
    const float inv_rs = (rs > 0.0f) ? (1.0f / rs) : 0.0f;

    for (uint32_t k = tid * 16u; k < K; k += 256u * 16u) {
        const uint4 u = *reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(row) * K + k);
        const float f = s_sc[k >> 7] * inv_rs;
        auto conv     = [&](uint32_t w) -> uint32_t {
            return fq2f_pack4(static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * f,
                              static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * f,
                              static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * f,
                              static_cast<float>(static_cast<int8_t>(w >> 24)) * f);
        };
        *reinterpret_cast<uint4*>(a_fp8 + static_cast<uint64_t>(row) * K + k) =
            make_uint4(conv(u.x), conv(u.y), conv(u.z), conv(u.w));
    }
    if (tid == 0u) row_scale[row] = rs;
}

// ============================================================================
// 2. `BM = 64` tile list: `(expert << 16) | first_row_within_expert`
// ============================================================================

__global__ __launch_bounds__(256, 1)
void k_fitq2_fp8_build_tiles(const int32_t* __restrict__ off_i32,
                             uint32_t* __restrict__ tile_desc_u32,
                             uint32_t* __restrict__ num_tiles_u32,
                             uint32_t num_experts) {
    __shared__ uint32_t s_wave_sum[8];
    __shared__ uint32_t s_chunk_total;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    uint32_t running_total = 0u;
    for (uint32_t e_base = 0u; e_base < num_experts; e_base += 256u) {
        const uint32_t e  = e_base + tid;
        uint32_t       nt = 0u;
        if (e < num_experts) {
            const uint32_t s0 = static_cast<uint32_t>(off_i32[e]);
            const uint32_t s1 = static_cast<uint32_t>(off_i32[e + 1u]);
            nt                = (s1 > s0) ? ((s1 - s0 + kFp8BM - 1u) / kFp8BM) : 0u;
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
            const uint32_t ws    = (lane < 8u) ? s_wave_sum[lane] : 0u;
            uint32_t       wincl = ws;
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
        for (uint32_t j = 0u; j < nt; ++j) tile_desc_u32[base + j] = (e << 16) | (j * kFp8BM);
        running_total += s_chunk_total;
        lds_barrier();
    }
    if (tid == 0u) *num_tiles_u32 = running_total;
}

// ============================================================================
// 3. `w13`: gate + up mainloop, specialised per FITQ 2.0 code
// ============================================================================

union Fitq2Fp8W13Lds {
    alignas(16) uint8_t x[2][kFp8BM][kFp8BKStride];
    struct {
        alignas(16) float g[16][kFp8BN];
        alignas(16) float u[16][kFp8BN];
    } epi;
};

template <int CT>
__device__ __forceinline__ void fq2f_w13_mainloop(Fitq2Fp8W13Lds& sh,
                                                  const uint8_t* x_row,  // this thread's activation row, or nullptr
                                                  const uint32_t* base_g,
                                                  uint32_t tile_stride,
                                                  uint32_t delta_u,
                                                  uint32_t H,
                                                  fq2f_v8f32 (&ag)[kFp8MTiles],
                                                  fq2f_v8f32 (&au)[kFp8MTiles]) {
    constexpr float centre = Fitq2Traits<CT>::kCentre;
    const uint32_t  tid    = threadIdx.x;
    const uint32_t  lane   = tid & 31u;
    const uint32_t  l_idx  = lane & 15u;
    const uint32_t  k_half = lane >> 4;
    const auto      lmap   = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t  nt_k   = H >> 4;
    const uint32_t  nchunk = H / kFp8BK;

    auto load_x = [&](uint32_t k_off) -> uint4 {
        return (x_row != nullptr) ? *reinterpret_cast<const uint4*>(x_row + k_off) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x = [&](uint32_t buf_idx, uint4 val) {
        *reinterpret_cast<uint4*>(&sh.x[buf_idx][tid >> 2][(tid & 3u) << 4]) = val;
    };

    uint32_t buf = 0u;
    store_x(0u, load_x(0u));
    uint2 wg_carry = fetch_tile2_16x16_regs<CT>(base_g, lane);
    uint2 wu_carry = fetch_tile2_16x16_regs<CT>(base_g + delta_u, lane);
    lds_barrier();

    for (uint32_t kc = 0u; kc < nchunk; ++kc) {
        const bool has_next = (kc + 1u < nchunk);
        uint4      x_next   = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) x_next = load_x((kc + 1u) * kFp8BK);

#pragma unroll 1
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t tj     = kc * 4u + ks;
            uint2          wg_nxt = make_uint2(0u, 0u);
            uint2          wu_nxt = make_uint2(0u, 0u);
            if (tj + 1u < nt_k) {
                const uint32_t* pg = base_g + static_cast<uint64_t>(tj + 1u) * tile_stride;
                wg_nxt             = fetch_tile2_16x16_regs<CT>(pg, lane);
                wu_nxt             = fetch_tile2_16x16_regs<CT>(pg + delta_u, lane);
            }
            const uint2 qg = unpack_tile2_16x16_regs<CT>(wg_carry, lmap);
            const uint2 qu = unpack_tile2_16x16_regs<CT>(wu_carry, lmap);
            wg_carry       = wg_nxt;
            wu_carry       = wu_nxt;
            const fq2f_v2i32 bg = __builtin_bit_cast(
                fq2f_v2i32, make_uint2(fq2f_pack4_centred(qg.x, centre), fq2f_pack4_centred(qg.y, centre)));
            const fq2f_v2i32 bu = __builtin_bit_cast(
                fq2f_v2i32, make_uint2(fq2f_pack4_centred(qu.x, centre), fq2f_pack4_centred(qu.y, centre)));
#pragma unroll
            for (uint32_t ms = 0u; ms < kFp8MTiles; ++ms) {
                const fq2f_v2i32 a =
                    *reinterpret_cast<const fq2f_v2i32*>(&sh.x[buf][ms * 16u + l_idx][ks * 16u + (k_half << 3)]);
                ag[ms] = fq2f_wmma(a, bg, ag[ms]);
                au[ms] = fq2f_wmma(a, bu, au[ms]);
            }
        }
        if (has_next) {
            store_x(buf ^ 1u, x_next);
            lds_barrier();
            buf ^= 1u;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w13_fp8_wmma(const uint8_t* __restrict__ a_fp8,
                              const float* __restrict__ row_scale,
                              const float* __restrict__ wts_f32,
                              const int32_t* __restrict__ src_pair_i32,
                              const int32_t* __restrict__ off_i32,
                              const uint32_t* __restrict__ w13_slab,
                              const Fitq2ExpertDesc* __restrict__ descs,
                              const float* __restrict__ w13_srow,
                              const uint32_t* __restrict__ w13_osigns,
                              const uint32_t* __restrict__ w2_sign_in,
                              uint8_t* __restrict__ mid_fp8,
                              float* __restrict__ mid_scale,
                              const uint32_t* __restrict__ num_tiles_u32,
                              const uint32_t* __restrict__ tile_desc_u32,
                              uint32_t topk,
                              uint32_t H,
                              uint32_t I,
                              uint32_t rot_out,
                              uint32_t w2_rot_in,
                              float gate_cap,
                              float up_cap,
                              uint32_t act) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;
    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;
    const uint32_t n0 = blockIdx.x * kFp8BN;
    if (n0 >= I) return;
    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    const uint32_t rows  = min(kFp8BM, s1 - (s0 + m_off));
    const uint32_t p0    = s0 + m_off;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t l_idx = lane & 15u;

    __shared__ Fitq2Fp8W13Lds sh;
    __shared__ int32_t s_tok[kFp8BM];
    __shared__ float   s_rs[kFp8BM];
    __shared__ float   s_wt[kFp8BM];
    __shared__ uint32_t s_ep[5];

    if (tid == 0u) {
        s_ep[0] = e;
        s_ep[1] = p0;
        s_ep[2] = n0;
        s_ep[3] = __float_as_uint(desc.unit);
        s_ep[4] = rows;
    }
    if (tid < kFp8BM) {
        const int32_t sp = (tid < rows) ? src_pair_i32[p0 + tid] : -1;
        if (sp >= 0) {
            const uint32_t tok = static_cast<uint32_t>(sp) / topk;
            s_tok[tid]         = static_cast<int32_t>(tok);
            s_rs[tid]          = row_scale[tok];
            s_wt[tid]          = wts_f32[sp];
        } else {
            s_tok[tid] = -1;
            s_rs[tid]  = 0.0f;
            s_wt[tid]  = 0.0f;
        }
    }
    lds_barrier();

    // One `uint4` of activations per thread and K-chunk: 256 threads == 64 rows x 64 bytes.
    const int32_t  my_tok = s_tok[tid >> 2];
    const uint8_t* x_row  = (my_tok >= 0)
        ? a_fp8 + static_cast<uint64_t>(static_cast<uint32_t>(my_tok)) * H + ((tid & 3u) << 4)
        : nullptr;

    fq2f_v8f32 ag[kFp8MTiles];
    fq2f_v8f32 au[kFp8MTiles];
#pragma unroll
    for (uint32_t ms = 0u; ms < kFp8MTiles; ++ms) {
        ag[ms] = fq2f_zero8();
        au[ms] = fq2f_zero8();
    }

    {
        const uint32_t        nw = (n0 + wave * 16u) >> 4;
        const uint32_t        N2 = I * 2u;
        // `W` words per tile is a compile-time property of each code.
        auto run = [&](auto ct_tag) {
            constexpr int      CT = decltype(ct_tag)::value;
            constexpr uint32_t W  = Fitq2Traits<CT>::kW;
            fq2f_w13_mainloop<CT>(sh, x_row, w13_slab + desc.payload_offset_u32 + static_cast<uint64_t>(nw) * W,
                                  (N2 >> 4) * W, (I >> 4) * W, H, ag, au);
        };
        switch (ct) {
            case 0u:  run(std::integral_constant<int, 0>{}); break;
            case 1u:  run(std::integral_constant<int, 1>{}); break;
            case 2u:  run(std::integral_constant<int, 2>{}); break;
            case 3u:  run(std::integral_constant<int, 3>{}); break;
            case 4u:  run(std::integral_constant<int, 4>{}); break;
            case 5u:  run(std::integral_constant<int, 5>{}); break;
            case 6u:  run(std::integral_constant<int, 6>{}); break;
            case 7u:  run(std::integral_constant<int, 7>{}); break;
            case 8u:  run(std::integral_constant<int, 8>{}); break;
            case 9u:  run(std::integral_constant<int, 9>{}); break;
            case 10u: run(std::integral_constant<int, 10>{}); break;
            case 11u: run(std::integral_constant<int, 11>{}); break;
            case 12u: run(std::integral_constant<int, 12>{}); break;
            case 13u: run(std::integral_constant<int, 13>{}); break;
            default:  run(std::integral_constant<int, 14>{}); break;
        }
    }

    const uint32_t e_ep    = s_ep[0];
    const uint32_t p0_ep   = s_ep[1];
    const uint32_t n0_ep   = s_ep[2];
    const float    unit_ep = __uint_as_float(s_ep[3]);
    const uint32_t rows_ep = s_ep[4];
    const uint32_t N2_ep   = I * 2u;
    const uint32_t k_half  = lane >> 4;
    const uint32_t c_loc   = wave * 16u + l_idx;
    const uint32_t col_n   = n0_ep + c_loc;
    const float*   sr_e    = w13_srow + static_cast<uint64_t>(e_ep) * N2_ep;
    const float    sg_u    = sr_e[col_n] * unit_ep;
    const float    su_u    = sr_e[I + col_n] * unit_ep;
    const uint32_t* os_e   = (rot_out > 1u && w13_osigns != nullptr)
        ? (w13_osigns + static_cast<uint64_t>(e_ep) * ((N2_ep + 31u) >> 5))
        : nullptr;
    const uint32_t* si_e   = (w2_rot_in > 1u && w2_sign_in != nullptr)
        ? (w2_sign_in + static_cast<uint64_t>(e_ep) * (I >> 5))
        : nullptr;
    const bool     is_silu = (act == static_cast<uint32_t>(FitqMoeActivation::SiluSwiglu));
    const uint32_t nb      = n0_ep >> 7;
    const uint32_t nb_i    = I >> 7;

    lds_barrier();
#pragma unroll
    for (uint32_t strip = 0u; strip < kFp8MTiles; ++strip) {
        if (strip * 16u >= rows_ep) continue;  // workgroup-uniform
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const float    rs    = s_rs[strip * 16u + r_sub];
            sh.epi.g[r_sub][c_loc] = sg_u * rs * ag[strip][j];
            sh.epi.u[r_sub][c_loc] = su_u * rs * au[strip][j];
        }
        lds_barrier();

#pragma unroll 1
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc >= rows_ep) continue;
            wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, rot_out);
            wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, rot_out);
            const float    wt   = s_wt[r_loc];
            const uint32_t col4 = lane * 4u;
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t gc = n0_ep + col4 + i;
                float          vg = sh.epi.g[r_sub][col4 + i];
                float          vu = sh.epi.u[r_sub][col4 + i];
                if (os_e != nullptr) {
                    vg *= fitq_sign_at(os_e, gc);
                    vu *= fitq_sign_at(os_e, I + gc);
                }
                float m = is_silu ? (vg / (1.0f + __expf(-vg))) * vu * wt
                                  : bf2f(fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act));
                m = fq2f_finite_or_zero(m);
                if (si_e != nullptr) m *= fitq_sign_at(si_e, gc);
                sh.epi.g[r_sub][col4 + i] = m;
            }
            wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, w2_rot_in);
            const uint64_t row_p = p0_ep + r_loc;
            const float    sc    = fq2f_quant_block128(
                sh.epi.g[r_sub], lane, reinterpret_cast<uint32_t*>(mid_fp8 + row_p * I + n0_ep + col4));
            if (lane == 0u) mid_scale[row_p * nb_i + nb] = sc;
        }
        lds_barrier();
    }
}

// ============================================================================
// 4. `w2`
// ============================================================================

union Fitq2Fp8W2Lds {
    alignas(16) uint8_t x[2][kFp8BM][kFp8BKStride];
    alignas(16) float   epi[16][kFp8BN];
};

template <int CT>
__device__ __forceinline__ void fq2f_w2_mainloop(Fitq2Fp8W2Lds& sh,
                                                 const float (&s_sc)[kFp8BM][kFp8MaxBlks + 1u],
                                                 const uint8_t* x_row,
                                                 const uint32_t* base_w,
                                                 uint32_t tile_stride,
                                                 uint32_t I,
                                                 float (&acc)[kFp8MTiles][8]) {
    constexpr float centre = Fitq2Traits<CT>::kCentre;
    const uint32_t  tid    = threadIdx.x;
    const uint32_t  lane   = tid & 31u;
    const uint32_t  l_idx  = lane & 15u;
    const uint32_t  k_half = lane >> 4;
    const auto      lmap   = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t  nt_k   = I >> 4;
    const uint32_t  nchunk = I / kFp8BK;  // even: two 64-wide chunks per scale block

    auto load_x = [&](uint32_t k_off) -> uint4 {
        return (x_row != nullptr) ? *reinterpret_cast<const uint4*>(x_row + k_off) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x = [&](uint32_t buf_idx, uint4 val) {
        *reinterpret_cast<uint4*>(&sh.x[buf_idx][tid >> 2][(tid & 3u) << 4]) = val;
    };

    fq2f_v8f32 blk[kFp8MTiles];
#pragma unroll
    for (uint32_t ms = 0u; ms < kFp8MTiles; ++ms) blk[ms] = fq2f_zero8();

    uint32_t buf = 0u;
    store_x(0u, load_x(0u));
    uint2 w_carry = fetch_tile2_16x16_regs<CT>(base_w, lane);
    lds_barrier();

    for (uint32_t kc = 0u; kc < nchunk; ++kc) {
        const bool has_next = (kc + 1u < nchunk);
        uint4      x_next   = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) x_next = load_x((kc + 1u) * kFp8BK);

#pragma unroll 1
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t tj    = kc * 4u + ks;
            uint2          w_nxt = make_uint2(0u, 0u);
            if (tj + 1u < nt_k) {
                w_nxt = fetch_tile2_16x16_regs<CT>(base_w + static_cast<uint64_t>(tj + 1u) * tile_stride, lane);
            }
            const uint2 q = unpack_tile2_16x16_regs<CT>(w_carry, lmap);
            w_carry       = w_nxt;
            const fq2f_v2i32 b = __builtin_bit_cast(
                fq2f_v2i32, make_uint2(fq2f_pack4_centred(q.x, centre), fq2f_pack4_centred(q.y, centre)));
#pragma unroll
            for (uint32_t ms = 0u; ms < kFp8MTiles; ++ms) {
                const fq2f_v2i32 a =
                    *reinterpret_cast<const fq2f_v2i32*>(&sh.x[buf][ms * 16u + l_idx][ks * 16u + (k_half << 3)]);
                blk[ms] = fq2f_wmma(a, b, blk[ms]);
            }
        }
        if ((kc & 1u) != 0u) {
            const float* sc_base = &s_sc[k_half * 8u][kc >> 1];
#pragma unroll
            for (uint32_t ms = 0u; ms < kFp8MTiles; ++ms) {
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[ms][j] += sc_base[(ms * 16u + j) * (kFp8MaxBlks + 1u)] * blk[ms][j];
                }
                blk[ms] = fq2f_zero8();
            }
        }
        if (has_next) {
            store_x(buf ^ 1u, x_next);
            lds_barrier();
            buf ^= 1u;
        }
    }
}

template <bool ATOMIC>
__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w2_fp8_wmma(const uint8_t* __restrict__ mid_fp8,
                             const float* __restrict__ mid_scale,
                             const int32_t* __restrict__ off_i32,
                             const uint32_t* __restrict__ w2_slab,
                             const Fitq2ExpertDesc* __restrict__ descs,
                             const float* __restrict__ w2_srow,
                             const uint32_t* __restrict__ w2_osigns,
                             uint16_t* __restrict__ y_pair,
                             const int32_t* __restrict__ src_pair_i32,
                             float* __restrict__ rt_f32,
                             const uint32_t* __restrict__ num_tiles_u32,
                             const uint32_t* __restrict__ tile_desc_u32,
                             uint32_t topk,
                             uint32_t H,
                             uint32_t I,
                             uint32_t rot_out) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;
    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;
    const uint32_t n0 = blockIdx.x * kFp8BN;
    if (n0 >= H) return;
    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    const uint32_t rows   = min(kFp8BM, s1 - (s0 + m_off));
    const uint32_t p0     = s0 + m_off;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t nb_i   = I >> 7;

    __shared__ Fitq2Fp8W2Lds sh;
    __shared__ float    s_sc[kFp8BM][kFp8MaxBlks + 1u];
    __shared__ int32_t  s_tok[ATOMIC ? kFp8BM : 1u];
    __shared__ uint32_t s_ep[5];

    if (tid == 0u) {
        s_ep[0] = e;
        s_ep[1] = p0;
        s_ep[2] = n0;
        s_ep[3] = __float_as_uint(desc.unit);
        s_ep[4] = rows;
    }
    if constexpr (ATOMIC) {
        if (tid < kFp8BM) {
            const int32_t sp = (tid < rows) ? src_pair_i32[p0 + tid] : -1;
            s_tok[tid]       = (sp >= 0) ? static_cast<int32_t>(static_cast<uint32_t>(sp) / topk) : -1;
        }
    } else {
        (void)s_tok;
    }
    for (uint32_t r = wave; r < kFp8BM; r += 8u) {
        if (lane < nb_i) s_sc[r][lane] = (r < rows) ? mid_scale[static_cast<uint64_t>(p0 + r) * nb_i + lane] : 0.0f;
    }
    lds_barrier();

    const uint32_t r_my  = tid >> 2;
    const uint8_t* x_row = (r_my < rows)
        ? mid_fp8 + static_cast<uint64_t>(p0 + r_my) * I + ((tid & 3u) << 4)
        : nullptr;

    float acc[kFp8MTiles][8];
#pragma unroll
    for (uint32_t ms = 0u; ms < kFp8MTiles; ++ms) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[ms][j] = 0.0f;
    }

    {
        const uint64_t payload = desc.payload_offset_u32;
        const uint32_t nt      = (n0 + wave * 16u) >> 4;
        auto run = [&](auto ct_tag) {
            constexpr int      CT = decltype(ct_tag)::value;
            constexpr uint32_t W  = Fitq2Traits<CT>::kW;
            fq2f_w2_mainloop<CT>(sh, s_sc, x_row, w2_slab + payload + static_cast<uint64_t>(nt) * W, (H >> 4) * W, I,
                                 acc);
        };
        switch (ct) {
            case 0u:  run(std::integral_constant<int, 0>{}); break;
            case 1u:  run(std::integral_constant<int, 1>{}); break;
            case 2u:  run(std::integral_constant<int, 2>{}); break;
            case 3u:  run(std::integral_constant<int, 3>{}); break;
            case 4u:  run(std::integral_constant<int, 4>{}); break;
            case 5u:  run(std::integral_constant<int, 5>{}); break;
            case 6u:  run(std::integral_constant<int, 6>{}); break;
            case 7u:  run(std::integral_constant<int, 7>{}); break;
            case 8u:  run(std::integral_constant<int, 8>{}); break;
            case 9u:  run(std::integral_constant<int, 9>{}); break;
            case 10u: run(std::integral_constant<int, 10>{}); break;
            case 11u: run(std::integral_constant<int, 11>{}); break;
            case 12u: run(std::integral_constant<int, 12>{}); break;
            case 13u: run(std::integral_constant<int, 13>{}); break;
            default:  run(std::integral_constant<int, 14>{}); break;
        }
    }

    const uint32_t e_ep    = s_ep[0];
    const uint32_t p0_ep   = s_ep[1];
    const uint32_t n0_ep   = s_ep[2];
    const float    unit_ep = __uint_as_float(s_ep[3]);
    const uint32_t rows_ep = s_ep[4];
    const uint32_t c_loc   = wave * 16u + l_idx;
    const float    sr_u    = w2_srow[static_cast<uint64_t>(e_ep) * H + n0_ep + c_loc] * unit_ep;
    const uint32_t* os_e   = (rot_out > 1u && w2_osigns != nullptr)
        ? (w2_osigns + static_cast<uint64_t>(e_ep) * ((H + 31u) >> 5))
        : nullptr;

    lds_barrier();
#pragma unroll
    for (uint32_t strip = 0u; strip < kFp8MTiles; ++strip) {
        if (strip * 16u >= rows_ep) continue;  // workgroup-uniform
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) sh.epi[k_half * 8u + j][c_loc] = sr_u * acc[strip][j];
        lds_barrier();

#pragma unroll 1
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc >= rows_ep) continue;
            wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
            const uint32_t col4 = lane * 4u;
            const float4   v4   = *reinterpret_cast<const float4*>(sh.epi[r_sub] + col4);
            float          v[4] = {v4.x, v4.y, v4.z, v4.w};
            if (os_e != nullptr) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] *= fitq_sign_at(os_e, n0_ep + col4 + i);
            }
            if constexpr (ATOMIC) {
                const int32_t tok = s_tok[r_loc];
                if (tok >= 0) {
                    float* dst = rt_f32 + static_cast<uint64_t>(static_cast<uint32_t>(tok)) * H + n0_ep + col4;
                    [[clang::atomic(no_fine_grained_memory, no_remote_memory, ignore_denormal_mode)]] {
#pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            (void)__hip_atomic_fetch_add(dst + i, v[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        }
                    }
                }
            } else {
                uint16_t* dst = y_pair + static_cast<uint64_t>(p0_ep + r_loc) * H + n0_ep + col4;
                *reinterpret_cast<uint2*>(dst) =
                    make_uint2(static_cast<uint32_t>(f2bf_rne(v[0])) | (static_cast<uint32_t>(f2bf_rne(v[1])) << 16),
                               static_cast<uint32_t>(f2bf_rne(v[2])) | (static_cast<uint32_t>(f2bf_rne(v[3])) << 16));
            }
        }
        lds_barrier();
    }
}

// ============================================================================
// 5. INT8 v2: the exact math of `fitq2_wmma.hip` (`v_wmma_i32_16x16x16_iu8`, block-128 scales, factored
//    centre, BF16-rounded activation before the A8 re-quant), restructured for speed:
//      - `__launch_bounds__(256, 2)` for `w13` as well as `w2`;
//      - per-code mainloops (no runtime code dispatch inside the K-loop);
//      - raw weight tiles fetched TWO K-steps ahead (one in `fitq2_wmma.hip`).
// ============================================================================

constexpr uint32_t kI8MaxBlks  = 16u;
constexpr uint32_t kI8ScStride = kI8MaxBlks + 1u;

union Fq2iW13Lds {
    alignas(16) int8_t x[2][kFp8BM][kFp8BKStride];
    struct {
        alignas(16) float g[16][kFp8BN];
        alignas(16) float u[16][kFp8BN];
    } epi;
};

union Fq2iW2Lds {
    alignas(16) int8_t x[2][kFp8BM][kFp8BKStride];
    alignas(16) float  epi[16][kFp8BN];
};

__device__ __forceinline__ v8i32 fq2i_zero8() {
    return v8i32{0, 0, 0, 0, 0, 0, 0, 0};
}

// `GU == true`: two weight streams (gate at `base`, up at `base + delta_u`) accumulate into `fg` / `fu`.
// `GU == false`: one stream accumulates into `fg`; `fu` and `delta_u` are unused.
template <int CT, bool GU, typename Lds>
__device__ __forceinline__ void fq2i_mainloop(Lds& sh,
                                              const float (&s_sc)[kFp8BM][kI8ScStride],
                                              const int8_t* x_row,  // this thread's activation row, or nullptr
                                              const uint32_t* base,
                                              uint32_t tile_stride,
                                              uint32_t delta_u,
                                              uint32_t K,
                                              float (&fg)[kFp8MTiles][8],
                                              float (&fu)[kFp8MTiles][8]) {
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const auto     lmap   = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t nt_k   = K >> 4;
    const uint32_t nchunk = K / kFp8BK;  // even: two 64-wide chunks per scale block

    auto load_x = [&](uint32_t k_off) -> uint4 {
        return (x_row != nullptr) ? *reinterpret_cast<const uint4*>(x_row + k_off) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x = [&](uint32_t buf_idx, uint4 val) {
        *reinterpret_cast<uint4*>(&sh.x[buf_idx][tid >> 2][(tid & 3u) << 4]) = val;
    };
    auto fetch = [&](uint32_t tj, uint32_t delta) -> uint2 {
        return (tj < nt_k) ? fetch_tile2_16x16_regs<CT>(base + static_cast<uint64_t>(tj) * tile_stride + delta, lane)
                           : make_uint2(0u, 0u);
    };

    v8i32 ig[kFp8MTiles];
    v8i32 iu[GU ? kFp8MTiles : 1u];
#pragma unroll
    for (uint32_t ms = 0u; ms < kFp8MTiles; ++ms) {
        ig[ms] = fq2i_zero8();
        if constexpr (GU) iu[ms] = fq2i_zero8();
    }

    uint32_t buf = 0u;
    store_x(0u, load_x(0u));
    uint2 g1 = fetch(0u, 0u);
    uint2 g2 = fetch(1u, 0u);
    uint2 u1 = make_uint2(0u, 0u);
    uint2 u2 = make_uint2(0u, 0u);
    if constexpr (GU) {
        u1 = fetch(0u, delta_u);
        u2 = fetch(1u, delta_u);
    }
    lds_barrier();

    for (uint32_t kc = 0u; kc < nchunk; ++kc) {
        const bool has_next = (kc + 1u < nchunk);
        uint4      x_next   = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) x_next = load_x((kc + 1u) * kFp8BK);

#pragma unroll 1
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t tj = kc * 4u + ks;
            const uint2    g3 = fetch(tj + 2u, 0u);
            uint2          u3 = make_uint2(0u, 0u);
            if constexpr (GU) u3 = fetch(tj + 2u, delta_u);
            const uint2 bg = unpack_tile2_16x16_regs<CT>(g1, lmap);
            uint2       bu = make_uint2(0u, 0u);
            if constexpr (GU) bu = unpack_tile2_16x16_regs<CT>(u1, lmap);
            g1 = g2;
            g2 = g3;
            u1 = u2;
            u2 = u3;
#pragma unroll
            for (uint32_t ms = 0u; ms < kFp8MTiles; ++ms) {
                const uint2 a =
                    *reinterpret_cast<const uint2*>(&sh.x[buf][ms * 16u + l_idx][ks * 16u + (k_half << 3)]);
                ig[ms] = fitq_wmma_i32_iu8(a, bg, ig[ms]);
                if constexpr (GU) iu[ms] = fitq_wmma_i32_iu8(a, bu, iu[ms]);
            }
        }
        if ((kc & 1u) != 0u) {
            const float* sc_base = &s_sc[k_half * 8u][kc >> 1];
#pragma unroll
            for (uint32_t ms = 0u; ms < kFp8MTiles; ++ms) {
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const float sc = sc_base[(ms * 16u + j) * kI8ScStride];
                    fg[ms][j] += sc * static_cast<float>(ig[ms][j]);
                    if constexpr (GU) fu[ms][j] += sc * static_cast<float>(iu[ms][j]);
                }
                ig[ms] = fq2i_zero8();
                if constexpr (GU) iu[ms] = fq2i_zero8();
            }
        }
        if (has_next) {
            store_x(buf ^ 1u, x_next);
            lds_barrier();
            buf ^= 1u;
        }
    }
}

// Same arithmetic as `fitq2_wmma_epilogue_rot128_quant_b128` in `fitq2_wmma.hip`: `sign_in` + WHT-128 +
// block-128 A8 of one 128-column block, 4 BF16 values per lane.
__device__ __forceinline__ void fq2i_rot128_quant_b128(const uint16_t (&bq)[4],
                                                       const uint32_t* __restrict__ si_e,
                                                       int8_t* __restrict__ mid_a8_row,
                                                       float* __restrict__ scale_dst,
                                                       float* __restrict__ wsuma_dst,
                                                       uint32_t nb,
                                                       uint32_t lane) {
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
    amax       = fq2f_wave_max(fmaxf(amax, 1e-8f));
    const float s_inv = 127.0f / amax;
    const float sc    = amax / 127.0f;
    auto quant        = [&](float v) -> int32_t {
        const int32_t q = static_cast<int32_t>(rintf(v * s_inv));
        return (q > 127) ? 127 : ((q < -127) ? -127 : q);
    };
    const int32_t q0 = quant(v0), q1 = quant(v1), q2 = quant(v2), q3 = quant(v3);
    reinterpret_cast<uint32_t*>(mid_a8_row)[lane] = pack4_i8(q0, q1, q2, q3);
    int32_t lsum = q0 + q1 + q2 + q3;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off);
    if (lane == 0u) {
        *scale_dst = sc;
        *wsuma_dst = sc * static_cast<float>(lsum);
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w13_i8_v2(const int8_t* __restrict__ a_i8,
                           const float* __restrict__ scale_blk_f32,
                           const float* __restrict__ wsuma_f32,
                           const float* __restrict__ wts_f32,
                           const int32_t* __restrict__ src_pair_i32,
                           const int32_t* __restrict__ off_i32,
                           const uint32_t* __restrict__ w13_slab,
                           const Fitq2ExpertDesc* __restrict__ descs,
                           const float* __restrict__ w13_srow,
                           const uint32_t* __restrict__ w13_osigns,
                           const uint32_t* __restrict__ w2_sign_in,
                           int8_t* __restrict__ mid_a8,
                           float* __restrict__ mid_scale,
                           float* __restrict__ mid_wsuma_part,  // [P, I / 128]
                           const uint32_t* __restrict__ num_tiles_u32,
                           const uint32_t* __restrict__ tile_desc_u32,
                           uint32_t topk,
                           uint32_t H,
                           uint32_t I,
                           uint32_t rot_out,
                           float gate_cap,
                           float up_cap,
                           uint32_t act) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;
    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;
    const uint32_t n0 = blockIdx.x * kFp8BN;
    if (n0 >= I) return;
    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    const uint32_t rows  = min(kFp8BM, s1 - (s0 + m_off));
    const uint32_t p0    = s0 + m_off;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t l_idx = lane & 15u;
    const uint32_t nb_h  = H >> 7;

    __shared__ Fq2iW13Lds sh;
    __shared__ float    s_sc[kFp8BM][kI8ScStride];
    __shared__ int32_t  s_tok[kFp8BM];
    __shared__ float    s_ws[kFp8BM];
    __shared__ float    s_wt[kFp8BM];
    __shared__ uint32_t s_ep[5];

    if (tid == 0u) {
        s_ep[0] = e;
        s_ep[1] = p0;
        s_ep[2] = n0;
        s_ep[3] = __float_as_uint(desc.unit);
        s_ep[4] = rows;
    }
    if (tid < kFp8BM) {
        const int32_t sp = (tid < rows) ? src_pair_i32[p0 + tid] : -1;
        if (sp >= 0) {
            const uint32_t tok = static_cast<uint32_t>(sp) / topk;
            s_tok[tid]         = static_cast<int32_t>(tok);
            s_ws[tid]          = wsuma_f32[tok];
            s_wt[tid]          = wts_f32[sp];
        } else {
            s_tok[tid] = -1;
            s_ws[tid]  = 0.0f;
            s_wt[tid]  = 0.0f;
        }
    }
    lds_barrier();
    for (uint32_t r = wave; r < kFp8BM; r += 8u) {
        if (lane < nb_h) {
            const int32_t tk = s_tok[r];
            s_sc[r][lane]    = (tk >= 0) ? scale_blk_f32[static_cast<uint64_t>(static_cast<uint32_t>(tk)) * nb_h + lane]
                                         : 0.0f;
        }
    }

    const int32_t my_tok = s_tok[tid >> 2];
    const int8_t* x_row  = (my_tok >= 0)
        ? a_i8 + static_cast<uint64_t>(static_cast<uint32_t>(my_tok)) * H + ((tid & 3u) << 4)
        : nullptr;

    float fg[kFp8MTiles][8];
    float fu[kFp8MTiles][8];
#pragma unroll
    for (uint32_t ms = 0u; ms < kFp8MTiles; ++ms) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            fg[ms][j] = 0.0f;
            fu[ms][j] = 0.0f;
        }
    }

    {
        const uint32_t nw = (n0 + wave * 16u) >> 4;
        const uint32_t N2 = I * 2u;
        auto run = [&](auto ct_tag) {
            constexpr int      CT = decltype(ct_tag)::value;
            constexpr uint32_t W  = Fitq2Traits<CT>::kW;
            fq2i_mainloop<CT, true>(sh, s_sc, x_row,
                                    w13_slab + desc.payload_offset_u32 + static_cast<uint64_t>(nw) * W, (N2 >> 4) * W,
                                    (I >> 4) * W, H, fg, fu);
        };
        switch (ct) {
            case 7u:  run(std::integral_constant<int, 7>{}); break;
            case 8u:  run(std::integral_constant<int, 8>{}); break;
            case 9u:  run(std::integral_constant<int, 9>{}); break;
            case 10u: run(std::integral_constant<int, 10>{}); break;
            case 11u: run(std::integral_constant<int, 11>{}); break;
            case 12u: run(std::integral_constant<int, 12>{}); break;
            case 0u:  run(std::integral_constant<int, 0>{}); break;
            case 1u:  run(std::integral_constant<int, 1>{}); break;
            case 2u:  run(std::integral_constant<int, 2>{}); break;
            case 3u:  run(std::integral_constant<int, 3>{}); break;
            case 4u:  run(std::integral_constant<int, 4>{}); break;
            case 5u:  run(std::integral_constant<int, 5>{}); break;
            case 6u:  run(std::integral_constant<int, 6>{}); break;
            case 13u: run(std::integral_constant<int, 13>{}); break;
            default:  run(std::integral_constant<int, 14>{}); break;
        }
    }

    const uint32_t e_ep    = s_ep[0];
    const uint32_t p0_ep   = s_ep[1];
    const uint32_t n0_ep   = s_ep[2];
    const float    unit_ep = __uint_as_float(s_ep[3]);
    const uint32_t rows_ep = s_ep[4];
    const uint32_t N2_ep   = I * 2u;
    const uint32_t k_half  = lane >> 4;
    const uint32_t c_loc   = wave * 16u + l_idx;
    const uint32_t col_n   = n0_ep + c_loc;
    const float*   sr_e    = w13_srow + static_cast<uint64_t>(e_ep) * N2_ep;
    const float    sg_u    = sr_e[col_n] * unit_ep;
    const float    su_u    = sr_e[I + col_n] * unit_ep;
    const float    centre  = fq2_centre_for_ct(ct);
    const uint32_t* os_e   = (rot_out > 1u && w13_osigns != nullptr)
        ? (w13_osigns + static_cast<uint64_t>(e_ep) * ((N2_ep + 31u) >> 5))
        : nullptr;
    const uint32_t* si_e   = w2_sign_in + static_cast<uint64_t>(e_ep) * (I >> 5);
    const bool     is_silu = (act == static_cast<uint32_t>(FitqMoeActivation::SiluSwiglu));
    const uint32_t nb      = n0_ep >> 7;
    const uint32_t nb_i    = I >> 7;

    lds_barrier();
#pragma unroll
    for (uint32_t strip = 0u; strip < kFp8MTiles; ++strip) {
        if (strip * 16u >= rows_ep) continue;  // workgroup-uniform
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            const float    ws    = s_ws[strip * 16u + r_sub];
            sh.epi.g[r_sub][c_loc] = sg_u * (fg[strip][j] - centre * ws);
            sh.epi.u[r_sub][c_loc] = su_u * (fu[strip][j] - centre * ws);
        }
        lds_barrier();

#pragma unroll 1
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc >= rows_ep) continue;
            wave32_hadamard_lds_128_strict(sh.epi.g[r_sub], lane, rot_out);
            wave32_hadamard_lds_128_strict(sh.epi.u[r_sub], lane, rot_out);
            const float    wt   = s_wt[r_loc];
            const uint32_t col4 = lane * 4u;
            uint16_t       bq[4];
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t gc = n0_ep + col4 + i;
                float          vg = sh.epi.g[r_sub][col4 + i];
                float          vu = sh.epi.u[r_sub][col4 + i];
                if (os_e != nullptr) {
                    vg *= fitq_sign_at(os_e, gc);
                    vu *= fitq_sign_at(os_e, I + gc);
                }
                bq[i] = is_silu ? f2bf_rne((vg / (1.0f + __expf(-vg))) * vu * wt)
                                : fitq_moe_act_bf16(vg, vu, wt, gate_cap, up_cap, act);
            }
            const uint64_t row_p = p0_ep + r_loc;
            fq2i_rot128_quant_b128(bq, si_e, mid_a8 + row_p * I + n0_ep, mid_scale + row_p * nb_i + nb,
                                   mid_wsuma_part + row_p * nb_i + nb, nb, lane);
        }
        lds_barrier();
    }
}

// Ascending-block reduction of the per-block `wsuma` partials (same order as `fitq2_wmma.hip`).
__global__ __launch_bounds__(256, 4)
void k_fitq2_moe_i8_v2_sum_wsuma(const float* __restrict__ ws_part,
                                 const int32_t* __restrict__ off_i32,
                                 float* __restrict__ mid_wsuma_out,
                                 uint32_t P,
                                 uint32_t num_experts,
                                 uint32_t nb_i) {
    const uint32_t p = blockIdx.x * 256u + threadIdx.x;
    if (p >= min(P, static_cast<uint32_t>(off_i32[num_experts]))) return;
    float sum = 0.0f;
    for (uint32_t b = 0u; b < nb_i; ++b) sum += ws_part[static_cast<uint64_t>(p) * nb_i + b];
    mid_wsuma_out[p] = sum;
}

template <bool ATOMIC>
__global__ __launch_bounds__(256, 2)
void k_fitq2_moe_w2_i8_v2(const int8_t* __restrict__ mid_a8,
                          const float* __restrict__ mid_scale,
                          const float* __restrict__ mid_wsuma,
                          const int32_t* __restrict__ off_i32,
                          const uint32_t* __restrict__ w2_slab,
                          const Fitq2ExpertDesc* __restrict__ descs,
                          const float* __restrict__ w2_srow,
                          const uint32_t* __restrict__ w2_osigns,
                          uint16_t* __restrict__ y_pair,
                          const int32_t* __restrict__ src_pair_i32,
                          float* __restrict__ rt_f32,
                          const uint32_t* __restrict__ num_tiles_u32,
                          const uint32_t* __restrict__ tile_desc_u32,
                          uint32_t topk,
                          uint32_t H,
                          uint32_t I,
                          uint32_t rot_out) {
    const uint32_t tidx = blockIdx.y;
    if (tidx >= *num_tiles_u32) return;
    const uint32_t td    = tile_desc_u32[tidx];
    const uint32_t e     = td >> 16;
    const uint32_t m_off = td & 0xFFFFu;
    const uint32_t s0    = static_cast<uint32_t>(off_i32[e]);
    const uint32_t s1    = static_cast<uint32_t>(off_i32[e + 1u]);
    if (s0 + m_off >= s1) return;
    const uint32_t n0 = blockIdx.x * kFp8BN;
    if (n0 >= H) return;
    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    const uint32_t rows   = min(kFp8BM, s1 - (s0 + m_off));
    const uint32_t p0     = s0 + m_off;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t nb_i   = I >> 7;

    __shared__ Fq2iW2Lds sh;
    __shared__ float    s_sc[kFp8BM][kI8ScStride];
    __shared__ float    s_ws[kFp8BM];
    __shared__ int32_t  s_tok[ATOMIC ? kFp8BM : 1u];
    __shared__ uint32_t s_ep[5];

    if (tid == 0u) {
        s_ep[0] = e;
        s_ep[1] = p0;
        s_ep[2] = n0;
        s_ep[3] = __float_as_uint(desc.unit);
        s_ep[4] = rows;
    }
    if (tid < kFp8BM) {
        s_ws[tid] = (tid < rows) ? mid_wsuma[p0 + tid] : 0.0f;
        if constexpr (ATOMIC) {
            const int32_t sp = (tid < rows) ? src_pair_i32[p0 + tid] : -1;
            s_tok[tid]       = (sp >= 0) ? static_cast<int32_t>(static_cast<uint32_t>(sp) / topk) : -1;
        } else {
            (void)s_tok;
        }
    }
    for (uint32_t r = wave; r < kFp8BM; r += 8u) {
        if (lane < nb_i) s_sc[r][lane] = (r < rows) ? mid_scale[static_cast<uint64_t>(p0 + r) * nb_i + lane] : 0.0f;
    }
    lds_barrier();

    const uint32_t r_my  = tid >> 2;
    const int8_t*  x_row = (r_my < rows)
        ? mid_a8 + static_cast<uint64_t>(p0 + r_my) * I + ((tid & 3u) << 4)
        : nullptr;

    float acc[kFp8MTiles][8];
#pragma unroll
    for (uint32_t ms = 0u; ms < kFp8MTiles; ++ms) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[ms][j] = 0.0f;
    }

    {
        const uint32_t nt = (n0 + wave * 16u) >> 4;
        auto run = [&](auto ct_tag) {
            constexpr int      CT = decltype(ct_tag)::value;
            constexpr uint32_t W  = Fitq2Traits<CT>::kW;
            fq2i_mainloop<CT, false>(sh, s_sc, x_row,
                                     w2_slab + desc.payload_offset_u32 + static_cast<uint64_t>(nt) * W, (H >> 4) * W,
                                     0u, I, acc, acc);
        };
        switch (ct) {
            case 7u:  run(std::integral_constant<int, 7>{}); break;
            case 8u:  run(std::integral_constant<int, 8>{}); break;
            case 9u:  run(std::integral_constant<int, 9>{}); break;
            case 10u: run(std::integral_constant<int, 10>{}); break;
            case 11u: run(std::integral_constant<int, 11>{}); break;
            case 12u: run(std::integral_constant<int, 12>{}); break;
            case 0u:  run(std::integral_constant<int, 0>{}); break;
            case 1u:  run(std::integral_constant<int, 1>{}); break;
            case 2u:  run(std::integral_constant<int, 2>{}); break;
            case 3u:  run(std::integral_constant<int, 3>{}); break;
            case 4u:  run(std::integral_constant<int, 4>{}); break;
            case 5u:  run(std::integral_constant<int, 5>{}); break;
            case 6u:  run(std::integral_constant<int, 6>{}); break;
            case 13u: run(std::integral_constant<int, 13>{}); break;
            default:  run(std::integral_constant<int, 14>{}); break;
        }
    }

    const uint32_t e_ep    = s_ep[0];
    const uint32_t p0_ep   = s_ep[1];
    const uint32_t n0_ep   = s_ep[2];
    const float    unit_ep = __uint_as_float(s_ep[3]);
    const uint32_t rows_ep = s_ep[4];
    const uint32_t c_loc   = wave * 16u + l_idx;
    const float    sr_u    = w2_srow[static_cast<uint64_t>(e_ep) * H + n0_ep + c_loc] * unit_ep;
    const float    centre  = fq2_centre_for_ct(ct);
    const uint32_t* os_e   = (rot_out > 1u && w2_osigns != nullptr)
        ? (w2_osigns + static_cast<uint64_t>(e_ep) * ((H + 31u) >> 5))
        : nullptr;

    lds_barrier();
#pragma unroll
    for (uint32_t strip = 0u; strip < kFp8MTiles; ++strip) {
        if (strip * 16u >= rows_ep) continue;  // workgroup-uniform
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            sh.epi[r_sub][c_loc] = sr_u * (acc[strip][j] - centre * s_ws[strip * 16u + r_sub]);
        }
        lds_barrier();

#pragma unroll 1
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc >= rows_ep) continue;
            wave32_hadamard_lds_128_strict(sh.epi[r_sub], lane, rot_out);
            const uint32_t col4 = lane * 4u;
            const float4   v4   = *reinterpret_cast<const float4*>(sh.epi[r_sub] + col4);
            float          v[4] = {v4.x, v4.y, v4.z, v4.w};
            uint16_t       o[4];
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (os_e != nullptr) v[i] *= fitq_sign_at(os_e, n0_ep + col4 + i);
                o[i] = f2bf_rne(v[i]);
            }
            if constexpr (ATOMIC) {
                const int32_t tok = s_tok[r_loc];
                if (tok >= 0) {
                    float* dst = rt_f32 + static_cast<uint64_t>(static_cast<uint32_t>(tok)) * H + n0_ep + col4;
                    // Add the same BF16-rounded addends that `scatter_combine` would sum.
                    [[clang::atomic(no_fine_grained_memory, no_remote_memory, ignore_denormal_mode)]] {
#pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            (void)__hip_atomic_fetch_add(dst + i, bf2f(o[i]), __ATOMIC_RELAXED,
                                                         __HIP_MEMORY_SCOPE_AGENT);
                        }
                    }
                }
            } else {
                uint16_t* dst = y_pair + static_cast<uint64_t>(p0_ep + r_loc) * H + n0_ep + col4;
                *reinterpret_cast<uint2*>(dst) =
                    make_uint2(static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16),
                               static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16));
            }
        }
        lds_barrier();
    }
}

bool fq2i_shape_ok(uint32_t H, uint32_t I, uint32_t a8_block_size) {
    return a8_block_size == 128u && H != 0u && (H & 127u) == 0u && H <= kI8MaxBlks * 128u && I != 0u &&
           (I & 127u) == 0u && I <= kI8MaxBlks * 128u;
}

bool fq2f_rot_ok(uint32_t rot) {
    return rot >= 1u && rot <= 128u && (rot & (rot - 1u)) == 0u;
}

bool fq2f_shape_ok(uint32_t H, uint32_t I) {
    return H != 0u && (H & 127u) == 0u && I != 0u && (I & 127u) == 0u && I <= kFp8MaxK;
}

// Upper-bound tile grid, padded away from multiples of 2048 waves.
dim3 fq2f_tile_grid(uint32_t cols, uint32_t P, uint32_t E) {
    const uint32_t gx        = cols / kFp8BN;
    const uint32_t bound     = P / kFp8BM + E;
    const uint32_t max_tiles = (P < bound) ? P : bound;
    return dim3(gx, avoid_2048_wave_stall(max_tiles, gx, 256u));
}

}  // namespace

bool fitq2_moe_fp8_pf_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("MAGNETO_FITQ2_MOE_FP8_PF");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

bool fitq2_moe_fp8_w2_atomic_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("MAGNETO_FITQ2_MOE_FP8_W2_ATOMIC");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

bool fitq2_moe_fp8_pf_eligible(const Fitq2MoeParams& w13, const Fitq2MoeParams& w2) {
    return fq2f_shape_ok(w13.hidden_size, w13.inter_size) && w2.hidden_size == w13.hidden_size &&
           w2.inter_size == w13.inter_size && w13.num_experts != 0u && w13.topk != 0u && fq2f_rot_ok(w13.rot_out) &&
           fq2f_rot_ok(w2.rot_out) && (w2.rot_in == 1u || w2.rot_in == 128u);
}

bool launch_fitq2_rotate_quant_fp8_b128(void* stream,
                                        const void* x_bf16,
                                        const void* sign_in_u32,
                                        void* a_fp8_out,
                                        void* row_scale_f32_out,
                                        uint32_t M,
                                        uint32_t K,
                                        uint32_t rot_in) {
    if (K == 0u || (K & 127u) != 0u || K > kFp8MaxK || (rot_in != 1u && rot_in != 128u)) return false;
    if (x_bf16 == nullptr || a_fp8_out == nullptr || row_scale_f32_out == nullptr) return false;
    if (rot_in > 1u && sign_in_u32 == nullptr) return false;
    if (M == 0u) return true;
    hipLaunchKernelGGL(k_fitq2_fp8_rotate_quant, dim3(avoid_2048_wave_stall(M, 1u, 256u)), dim3(256), 0,
                       static_cast<hipStream_t>(stream), static_cast<const uint16_t*>(x_bf16),
                       static_cast<const uint32_t*>(sign_in_u32), static_cast<uint8_t*>(a_fp8_out),
                       static_cast<float*>(row_scale_f32_out), M, K, rot_in);
    return true;
}

bool launch_fitq2_a8_to_fp8_b128(void* stream,
                                 const void* a_i8,
                                 const void* scale_blk_f32,
                                 void* a_fp8_out,
                                 void* row_scale_f32_out,
                                 uint32_t M,
                                 uint32_t K) {
    if (K == 0u || (K & 127u) != 0u || K > kFp8MaxK) return false;
    if (a_i8 == nullptr || scale_blk_f32 == nullptr || a_fp8_out == nullptr || row_scale_f32_out == nullptr) return false;
    if (M == 0u) return true;
    hipLaunchKernelGGL(k_fitq2_a8_to_fp8, dim3(avoid_2048_wave_stall(M, 1u, 256u)), dim3(256), 0,
                       static_cast<hipStream_t>(stream), static_cast<const int8_t*>(a_i8),
                       static_cast<const float*>(scale_blk_f32), static_cast<uint8_t*>(a_fp8_out),
                       static_cast<float*>(row_scale_f32_out), M, K);
    return true;
}

bool launch_fitq2_moe_w13_fp8_wmma(void* stream,
                                   const void* a_fp8,
                                   const void* row_scale_f32,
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
                                   void* mid_fp8_out,
                                   void* mid_scale_blk_out,
                                   uint32_t P,
                                   uint32_t T,
                                   const Fitq2MoeParams& p) {
    const uint32_t H = p.hidden_size;
    const uint32_t I = p.inter_size;
    if (!fq2f_shape_ok(H, I) || !fq2f_rot_ok(p.rot_out) || (w2_rot_in != 1u && w2_rot_in != 128u)) return false;
    if (p.num_experts == 0u || p.topk == 0u || tile_ws == nullptr || src_pair_i32 == nullptr) return false;
    if (w2_rot_in > 1u && w2_sign_in_u32 == nullptr) return false;
    if (P == 0u || T == 0u) return true;

    auto        s         = static_cast<hipStream_t>(stream);
    auto*       num_tiles = static_cast<uint32_t*>(tile_ws);
    auto*       tile_desc = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);
    const auto* off       = static_cast<const int32_t*>(exp_off_i32);
    if (!p.reuse_tiles) {
        hipLaunchKernelGGL(k_fitq2_fp8_build_tiles, dim3(1), dim3(256), 0, s, off, tile_desc, num_tiles,
                           p.num_experts);
    }
    hipLaunchKernelGGL(k_fitq2_moe_w13_fp8_wmma, fq2f_tile_grid(I, P, p.num_experts), dim3(256), 0, s,
                       static_cast<const uint8_t*>(a_fp8), static_cast<const float*>(row_scale_f32),
                       static_cast<const float*>(wts_f32), static_cast<const int32_t*>(src_pair_i32), off,
                       static_cast<const uint32_t*>(w13_streams), w13_desc, static_cast<const float*>(w13_srow_f32),
                       static_cast<const uint32_t*>(w13_osigns_u32), static_cast<const uint32_t*>(w2_sign_in_u32),
                       static_cast<uint8_t*>(mid_fp8_out), static_cast<float*>(mid_scale_blk_out), num_tiles, tile_desc,
                       p.topk, H, I, p.rot_out, w2_rot_in, p.gate_cap, p.up_cap, static_cast<uint32_t>(p.activation));
    return true;
}

bool launch_fitq2_moe_w2_fp8_wmma(void* stream,
                                  const void* mid_fp8,
                                  const void* mid_scale_blk_f32,
                                  const void* exp_off_i32,
                                  const void* w2_streams,
                                  const Fitq2ExpertDesc* w2_desc,
                                  const void* w2_srow_f32,
                                  const void* w2_osigns_u32,
                                  void* tile_ws,
                                  void* y_pair_bf16_out,
                                  bool atomic_combine,
                                  const void* src_pair_i32,
                                  void* rt_f32,
                                  bool dst_pre_seeded,
                                  uint32_t P,
                                  uint32_t T,
                                  const Fitq2MoeParams& p) {
    const uint32_t H = p.hidden_size;
    const uint32_t I = p.inter_size;
    if (!fq2f_shape_ok(H, I) || !fq2f_rot_ok(p.rot_out) || p.num_experts == 0u || tile_ws == nullptr) return false;
    if (atomic_combine) {
        if (src_pair_i32 == nullptr || rt_f32 == nullptr || p.topk == 0u) return false;
    } else if (y_pair_bf16_out == nullptr) {
        return false;
    }
    if (P == 0u || T == 0u) return true;

    auto        s         = static_cast<hipStream_t>(stream);
    auto*       num_tiles = static_cast<uint32_t*>(tile_ws);
    auto*       tile_desc = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);
    const auto* off       = static_cast<const int32_t*>(exp_off_i32);
    if (!p.reuse_tiles) {
        hipLaunchKernelGGL(k_fitq2_fp8_build_tiles, dim3(1), dim3(256), 0, s, off, tile_desc, num_tiles,
                           p.num_experts);
    }
    if (atomic_combine && !dst_pre_seeded) {
        if (hipMemsetAsync(rt_f32, 0, static_cast<size_t>(T) * H * sizeof(float), s) != hipSuccess) return false;
    }
    const dim3 grid = fq2f_tile_grid(H, P, p.num_experts);
    auto launch     = [&](auto atomic_tag) {
        constexpr bool kAtomic = decltype(atomic_tag)::value;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_fp8_wmma<kAtomic>), grid, dim3(256), 0, s,
                           static_cast<const uint8_t*>(mid_fp8), static_cast<const float*>(mid_scale_blk_f32), off,
                           static_cast<const uint32_t*>(w2_streams), w2_desc, static_cast<const float*>(w2_srow_f32),
                           static_cast<const uint32_t*>(w2_osigns_u32), static_cast<uint16_t*>(y_pair_bf16_out),
                           static_cast<const int32_t*>(src_pair_i32), static_cast<float*>(rt_f32), num_tiles,
                           tile_desc, p.topk, H, I, p.rot_out);
    };
    if (atomic_combine) launch(std::true_type{});
    else                launch(std::false_type{});
    return true;
}

bool fitq2_moe_i8_pf_v2_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("MAGNETO_FITQ2_MOE_I8_PF_V2");
        return v == nullptr || !(v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

bool fitq2_moe_i8_w2_atomic_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("MAGNETO_FITQ2_MOE_I8_W2_ATOMIC");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

bool fitq2_moe_i8_pf_v2_eligible(const Fitq2MoeParams& w13, const Fitq2MoeParams& w2) {
    return fq2i_shape_ok(w13.hidden_size, w13.inter_size, w13.a8_block_size) && w2.hidden_size == w13.hidden_size &&
           w2.inter_size == w13.inter_size && w2.a8_block_size == w13.a8_block_size && w13.num_experts != 0u &&
           w13.topk != 0u && fq2f_rot_ok(w13.rot_out) && fq2f_rot_ok(w2.rot_out) && w2.rot_in == 128u;
}

bool launch_fitq2_moe_w13_i8_pf_v2(void* stream,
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
    const uint32_t H = p.hidden_size;
    const uint32_t I = p.inter_size;
    if (!fq2i_shape_ok(H, I, p.a8_block_size) || !fq2f_rot_ok(p.rot_out) || w2_rot_in != 128u) return false;
    if (p.num_experts == 0u || p.topk == 0u || tile_ws == nullptr || src_pair_i32 == nullptr) return false;
    if (w2_sign_in_u32 == nullptr || mid_a8_out == nullptr || mid_scale_blk_out == nullptr ||
        mid_wsuma_out == nullptr || (I > 128u && mid_bf16_tmp == nullptr)) {
        return false;
    }
    if (P == 0u || T == 0u) return true;

    auto        s         = static_cast<hipStream_t>(stream);
    auto*       num_tiles = static_cast<uint32_t*>(tile_ws);
    auto*       tile_desc = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);
    const auto* off       = static_cast<const int32_t*>(exp_off_i32);
    if (!p.reuse_tiles) {
        hipLaunchKernelGGL(k_fitq2_fp8_build_tiles, dim3(1), dim3(256), 0, s, off, tile_desc, num_tiles,
                           p.num_experts);
    }
    // One 128-wide block: its `wsuma` partial is the row total. Otherwise sum partials in a second launch.
    const uint32_t nb_i = I >> 7;
    float* part         = static_cast<float*>((nb_i == 1u) ? mid_wsuma_out : mid_bf16_tmp);
    hipLaunchKernelGGL(k_fitq2_moe_w13_i8_v2, fq2f_tile_grid(I, P, p.num_experts), dim3(256), 0, s,
                       static_cast<const int8_t*>(a_i8), static_cast<const float*>(scale_blk_f32),
                       static_cast<const float*>(wsuma_f32), static_cast<const float*>(wts_f32),
                       static_cast<const int32_t*>(src_pair_i32), off, static_cast<const uint32_t*>(w13_streams),
                       w13_desc, static_cast<const float*>(w13_srow_f32),
                       static_cast<const uint32_t*>(w13_osigns_u32), static_cast<const uint32_t*>(w2_sign_in_u32),
                       static_cast<int8_t*>(mid_a8_out), static_cast<float*>(mid_scale_blk_out), part, num_tiles,
                       tile_desc, p.topk, H, I, p.rot_out, p.gate_cap, p.up_cap,
                       static_cast<uint32_t>(p.activation));
    if (nb_i > 1u) {
        hipLaunchKernelGGL(k_fitq2_moe_i8_v2_sum_wsuma, dim3(avoid_2048_wave_stall((P + 255u) / 256u, 1u, 256u)),
                           dim3(256), 0, s, static_cast<const float*>(mid_bf16_tmp), off,
                           static_cast<float*>(mid_wsuma_out), P, p.num_experts, nb_i);
    }
    return true;
}

bool launch_fitq2_moe_w2_i8_pf_v2(void* stream,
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
                                  bool atomic_combine,
                                  const void* src_pair_i32,
                                  void* rt_f32,
                                  bool dst_pre_seeded,
                                  uint32_t P,
                                  uint32_t T,
                                  const Fitq2MoeParams& p) {
    const uint32_t H = p.hidden_size;
    const uint32_t I = p.inter_size;
    if (!fq2i_shape_ok(H, I, p.a8_block_size) || !fq2f_rot_ok(p.rot_out) || p.num_experts == 0u ||
        tile_ws == nullptr) {
        return false;
    }
    if (atomic_combine) {
        if (src_pair_i32 == nullptr || rt_f32 == nullptr || p.topk == 0u) return false;
    } else if (y_pair_bf16_out == nullptr) {
        return false;
    }
    if (P == 0u || T == 0u) return true;

    auto        s         = static_cast<hipStream_t>(stream);
    auto*       num_tiles = static_cast<uint32_t*>(tile_ws);
    auto*       tile_desc = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(tile_ws) + 256u);
    const auto* off       = static_cast<const int32_t*>(exp_off_i32);
    if (!p.reuse_tiles) {
        hipLaunchKernelGGL(k_fitq2_fp8_build_tiles, dim3(1), dim3(256), 0, s, off, tile_desc, num_tiles,
                           p.num_experts);
    }
    if (atomic_combine && !dst_pre_seeded) {
        if (hipMemsetAsync(rt_f32, 0, static_cast<size_t>(T) * H * sizeof(float), s) != hipSuccess) return false;
    }
    const dim3 grid = fq2f_tile_grid(H, P, p.num_experts);
    auto launch     = [&](auto atomic_tag) {
        constexpr bool kAtomic = decltype(atomic_tag)::value;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_moe_w2_i8_v2<kAtomic>), grid, dim3(256), 0, s,
                           static_cast<const int8_t*>(mid_a8), static_cast<const float*>(mid_scale_blk_f32),
                           static_cast<const float*>(mid_wsuma_f32), off, static_cast<const uint32_t*>(w2_streams),
                           w2_desc, static_cast<const float*>(w2_srow_f32),
                           static_cast<const uint32_t*>(w2_osigns_u32), static_cast<uint16_t*>(y_pair_bf16_out),
                           static_cast<const int32_t*>(src_pair_i32), static_cast<float*>(rt_f32), num_tiles,
                           tile_desc, p.topk, H, I, p.rot_out);
    };
    if (atomic_combine) launch(std::true_type{});
    else                launch(std::false_type{});
    return true;
}

}  // namespace magneto::kernels
