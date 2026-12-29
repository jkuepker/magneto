// core/kernels/fitq2_pf_p33_wmma.hip — P33 FITQ 2.0 routed-MoE prefill + combine (fast-math TU, LDS-only barriers).
//
// See `fitq2_pf_p33_wmma.hpp`. WMMA layout as in `fitq2_moe_fp8_wmma.hip`: A = activations, B = weights; the
// accumulator of lane `l` holds output column `l & 15` for token rows `(l >> 4) * 8 + j`, `j = 0..7`.

#include "fitq2_pf_p33_wmma.hpp"

#include "fitq2_device.cuh"

#include <cstdlib>
#include <type_traits>

namespace magneto::kernels {

using namespace fitq2_dev;

namespace {

constexpr uint32_t kP33BM       = 64u;
constexpr uint32_t kP33BN       = 128u;
constexpr uint32_t kP33BK       = 64u;
constexpr uint32_t kP33BKStride = kP33BK + 16u;
constexpr uint32_t kP33MTiles   = kP33BM / 16u;
constexpr uint32_t kP33MaxBlks  = 16u;
constexpr uint32_t kP33ScStride = kP33MaxBlks + 1u;
constexpr uint32_t kP33W13Thr   = 512u;
constexpr uint32_t kP33W2Thr    = 256u;
constexpr uint32_t kP33HotMask  = 0x3Fu << 7;  // fq2p5..fq5

union P33W13Lds {
    alignas(16) int8_t x[2][kP33BM][kP33BKStride];
    struct {
        alignas(16) float g[16][kP33BN];
        alignas(16) float u[16][kP33BN];
    } epi;
};

union P33W2Lds {
    alignas(16) int8_t x[2][kP33BM][kP33BKStride];
    alignas(16) float  epi[16][kP33BN];
};

// ============================================================================
// Helpers
// ============================================================================

__device__ __forceinline__ float p33_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off));
    return v;
}

// Register-only Sylvester WHT of one 128-wide row held as 4 values per lane (same stages as
// `wave32_hadamard_lds_128_strict`, without the LDS write-back).
__device__ __forceinline__ void p33_wht_regs(float& v0, float& v1, float& v2, float& v3, uint32_t lane,
                                             uint32_t block) {
    if (block <= 1u) return;
    {
        const float t0 = v0 + v1, t1 = v0 - v1;
        const float t2 = v2 + v3, t3 = v2 - v3;
        v0 = t0; v1 = t1; v2 = t2; v3 = t3;
    }
    if (block >= 4u) {
        const float t0 = v0 + v2, t2 = v0 - v2;
        const float t1 = v1 + v3, t3 = v1 - v3;
        v0 = t0; v1 = t1; v2 = t2; v3 = t3;
    }
#pragma unroll
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
        if (block >= (mask << 3)) {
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
    }
    const float inv_s = rsqrtf(static_cast<float>(block));
    v0 *= inv_s;
    v1 *= inv_s;
    v2 *= inv_s;
    v3 *= inv_s;
}

// Sign bits of the 4 columns `col0 + 4 * lane + i` (bit `i`), `col0` a multiple of 32. 0 when `bits == nullptr`.
__device__ __forceinline__ uint32_t p33_sign_nibble(const uint32_t* __restrict__ bits, uint32_t col0, uint32_t lane) {
    return (bits != nullptr) ? (bits[(col0 >> 5) + (lane >> 3)] >> ((lane & 7u) << 2)) : 0u;
}

__device__ __forceinline__ float p33_apply_sign(float v, uint32_t nibble, uint32_t i) {
    return __uint_as_float(__float_as_uint(v) ^ (((nibble >> i) & 1u) << 31));
}

// `sign_in` + WHT-128 + block-128 A8 of one 128-column block (arithmetic of `fq2i_rot128_quant_b128`).
__device__ __forceinline__ void p33_rot128_quant(const uint16_t (&bq)[4],
                                                 uint32_t si_nibble,
                                                 int8_t* __restrict__ mid_a8_row,
                                                 float* __restrict__ scale_dst,
                                                 float* __restrict__ wsuma_dst,
                                                 uint32_t lane) {
    float v0 = p33_apply_sign(bf2f(bq[0]), si_nibble, 0u);
    float v1 = p33_apply_sign(bf2f(bq[1]), si_nibble, 1u);
    float v2 = p33_apply_sign(bf2f(bq[2]), si_nibble, 2u);
    float v3 = p33_apply_sign(bf2f(bq[3]), si_nibble, 3u);
    p33_wht_regs(v0, v1, v2, v3, lane, 128u);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax       = p33_wave_max(fmaxf(amax, 1e-8f));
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

// One weight stream, `64 x 16` output tile per wave. `THREADS` = 256 or 512; each thread loads
// `4096 / THREADS` activation bytes per 64-wide K chunk (`x_row` already points at this thread's piece).
template <int CT, uint32_t THREADS, typename Lds>
__device__ __forceinline__ void p33_mainloop(Lds& sh,
                                             const float (&s_sc)[kP33BM][kP33ScStride],
                                             const int8_t* x_row,  // nullptr => zero rows
                                             const uint32_t* base,
                                             uint32_t tile_stride,
                                             uint32_t K,
                                             float (&acc)[kP33MTiles][8]) {
    constexpr uint32_t kPerRow = THREADS / kP33BM;
    constexpr uint32_t kBytes  = kP33BK / kPerRow;
    static_assert(kBytes == 16u || kBytes == 8u, "unsupported thread count");
    using Piece = std::conditional_t<kBytes == 16u, uint4, uint2>;

    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const auto     lmap   = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t nt_k   = K >> 4;
    const uint32_t nchunk = K / kP33BK;  // even: two 64-wide chunks per scale block

    auto load_x = [&](uint32_t k_off) -> Piece {
        return (x_row != nullptr) ? *reinterpret_cast<const Piece*>(x_row + k_off) : Piece{};
    };
    auto store_x = [&](uint32_t buf_idx, Piece val) {
        *reinterpret_cast<Piece*>(&sh.x[buf_idx][tid / kPerRow][(tid % kPerRow) * kBytes]) = val;
    };
    auto fetch = [&](uint32_t tj) -> uint2 {
        return (tj < nt_k)
            ? fetch_tile2_16x16_regs_nt<CT>(base + static_cast<uint64_t>(tj) * tile_stride, lane)
            : make_uint2(0u, 0u);
    };

    v8i32 ig[kP33MTiles];
#pragma unroll
    for (uint32_t ms = 0u; ms < kP33MTiles; ++ms) ig[ms] = v8i32{0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t buf = 0u;
    store_x(0u, load_x(0u));
    uint2 w1 = fetch(0u);
    uint2 w2 = fetch(1u);
    lds_barrier();

    for (uint32_t kc = 0u; kc < nchunk; ++kc) {
        const bool has_next = (kc + 1u < nchunk);
        Piece      x_next{};
        if (has_next) x_next = load_x((kc + 1u) * kP33BK);

#pragma unroll 1
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint2 w3 = fetch(kc * 4u + ks + 2u);
            const uint2 b  = unpack_tile2_16x16_regs<CT>(w1, lmap);
            w1             = w2;
            w2             = w3;
#pragma unroll
            for (uint32_t ms = 0u; ms < kP33MTiles; ++ms) {
                const uint2 a =
                    *reinterpret_cast<const uint2*>(&sh.x[buf][ms * 16u + l_idx][ks * 16u + (k_half << 3)]);
                ig[ms] = fitq_wmma_i32_iu8(a, b, ig[ms]);
            }
        }
        if ((kc & 1u) != 0u) {
            const float* sc_base = &s_sc[k_half * 8u][kc >> 1];
#pragma unroll
            for (uint32_t ms = 0u; ms < kP33MTiles; ++ms) {
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[ms][j] += sc_base[(ms * 16u + j) * kP33ScStride] * static_cast<float>(ig[ms][j]);
                }
                ig[ms] = v8i32{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        if (has_next) {
            store_x(buf ^ 1u, x_next);
            lds_barrier();
            buf ^= 1u;
        }
    }
}

// Calls `f(std::integral_constant<int, CT>{})`. `HOT`: only `fq2p5..fq5` are instantiated (the launcher selects it
// from `code_mask`).
template <bool HOT, typename F>
__device__ __forceinline__ void p33_dispatch(uint32_t ct, F&& f) {
    switch (ct) {
        case 7u:  f(std::integral_constant<int, 7>{}); break;
        case 8u:  f(std::integral_constant<int, 8>{}); break;
        case 9u:  f(std::integral_constant<int, 9>{}); break;
        case 10u: f(std::integral_constant<int, 10>{}); break;
        case 11u: f(std::integral_constant<int, 11>{}); break;
        case 12u: f(std::integral_constant<int, 12>{}); break;
        default:
            if constexpr (!HOT) {
                switch (ct) {
                    case 0u:  f(std::integral_constant<int, 0>{}); break;
                    case 1u:  f(std::integral_constant<int, 1>{}); break;
                    case 2u:  f(std::integral_constant<int, 2>{}); break;
                    case 3u:  f(std::integral_constant<int, 3>{}); break;
                    case 4u:  f(std::integral_constant<int, 4>{}); break;
                    case 5u:  f(std::integral_constant<int, 5>{}); break;
                    case 6u:  f(std::integral_constant<int, 6>{}); break;
                    case 13u: f(std::integral_constant<int, 13>{}); break;
                    default:  f(std::integral_constant<int, 14>{}); break;
                }
            }
            break;
    }
}

// ============================================================================
// `BM = 64` tile list: `(expert << 16) | first_row_within_expert` (format of `k_fitq2_fp8_build_tiles`)
// ============================================================================

__global__ __launch_bounds__(256, 1)
void k_fitq2_p33_build_tiles(const int32_t* __restrict__ off_i32,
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
            nt                = (s1 > s0) ? ((s1 - s0 + kP33BM - 1u) / kP33BM) : 0u;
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
        for (uint32_t j = 0u; j < nt; ++j) tile_desc_u32[base + j] = (e << 16) | (j * kP33BM);
        running_total += s_chunk_total;
        lds_barrier();
    }
    if (tid == 0u) *num_tiles_u32 = running_total;
}

// ============================================================================
// (A) `w13`: 16 waves = {gate, up} x 8 column groups, 64 rows each
// ============================================================================

template <bool HOT>
// `min waves/EU = 12` keeps the allocation at <= 120 VGPRs (`gfx1201` wave32 occupancy step); >= 14 spills.
__global__ __launch_bounds__(512, 12)
void k_fitq2_p33_moe_w13_i8(const int8_t* __restrict__ a_i8,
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
    const uint32_t n0 = blockIdx.x * kP33BN;
    if (n0 >= I) return;
    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    const uint32_t rows  = min(kP33BM, s1 - (s0 + m_off));
    const uint32_t p0    = s0 + m_off;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t nb_h  = H >> 7;

    __shared__ P33W13Lds sh;
    __shared__ float   s_sc[kP33BM][kP33ScStride];
    __shared__ int32_t s_tok[kP33BM];
    __shared__ float   s_ws[kP33BM];
    __shared__ float   s_wt[kP33BM];

    if (tid < kP33BM) {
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
    for (uint32_t r = wave; r < kP33BM; r += 16u) {
        if (lane < nb_h) {
            const int32_t tk = s_tok[r];
            s_sc[r][lane]    = (tk >= 0) ? scale_blk_f32[static_cast<uint64_t>(static_cast<uint32_t>(tk)) * nb_h + lane]
                                         : 0.0f;
        }
    }

    const int32_t my_tok = s_tok[tid >> 3];
    const int8_t* x_row  = (my_tok >= 0)
        ? a_i8 + static_cast<uint64_t>(static_cast<uint32_t>(my_tok)) * H + ((tid & 7u) << 3)
        : nullptr;

    float acc[kP33MTiles][8];
#pragma unroll
    for (uint32_t ms = 0u; ms < kP33MTiles; ++ms) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[ms][j] = 0.0f;
    }

    {
        // Weight matrix `[K = H, N = 2 I]`: gate N-tiles first, then up.
        const uint32_t nt = ((wave >> 3) * I + n0 + (wave & 7u) * 16u) >> 4;
        p33_dispatch<HOT>(ct, [&](auto ct_tag) {
            constexpr int      CT = decltype(ct_tag)::value;
            constexpr uint32_t W  = Fitq2Traits<CT>::kW;
            p33_mainloop<CT, kP33W13Thr>(sh, s_sc, x_row,
                                         w13_slab + desc.payload_offset_u32 + static_cast<uint64_t>(nt) * W,
                                         ((I * 2u) >> 4) * W, H, acc);
        });
    }

    const uint32_t side    = wave >> 3;  // 0 = gate, 1 = up
    const uint32_t c_loc   = (wave & 7u) * 16u + (lane & 15u);
    const uint32_t k_half  = lane >> 4;
    const uint32_t N2      = I * 2u;
    const float    su      = w13_srow[static_cast<uint64_t>(e) * N2 + side * I + n0 + c_loc] * desc.unit;
    const float    centre  = fq2_centre_for_ct(ct);
    const uint32_t* os_e   = (rot_out > 1u && w13_osigns != nullptr)
        ? (w13_osigns + static_cast<uint64_t>(e) * ((N2 + 31u) >> 5))
        : nullptr;
    const uint32_t os_g    = p33_sign_nibble(os_e, n0, lane);
    const uint32_t os_u    = p33_sign_nibble(os_e, I + n0, lane);
    const uint32_t si_nib  = p33_sign_nibble(w2_sign_in + static_cast<uint64_t>(e) * (I >> 5), n0, lane);
    const bool     is_silu = (act == static_cast<uint32_t>(FitqMoeActivation::SiluSwiglu));
    const uint32_t nb      = n0 >> 7;
    const uint32_t nb_i    = I >> 7;

    lds_barrier();
#pragma unroll
    for (uint32_t strip = 0u; strip < kP33MTiles; ++strip) {
        if (strip * 16u >= rows) continue;  // workgroup-uniform
        float(*dst)[kP33BN] = (side == 0u) ? sh.epi.g : sh.epi.u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            dst[r_sub][c_loc]    = su * (acc[strip][j] - centre * s_ws[strip * 16u + r_sub]);
        }
        lds_barrier();

        const uint32_t r_loc = strip * 16u + wave;  // one row per wave
        if (r_loc < rows) {
            const uint32_t col4 = lane * 4u;
            float4         g    = *reinterpret_cast<const float4*>(sh.epi.g[wave] + col4);
            float4         u    = *reinterpret_cast<const float4*>(sh.epi.u[wave] + col4);
            p33_wht_regs(g.x, g.y, g.z, g.w, lane, rot_out);
            p33_wht_regs(u.x, u.y, u.z, u.w, lane, rot_out);
            const float vg[4] = {g.x, g.y, g.z, g.w};
            const float vu[4] = {u.x, u.y, u.z, u.w};
            const float wt    = s_wt[r_loc];
            uint16_t    bq[4];
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float a = p33_apply_sign(vg[i], os_g, i);
                const float b = p33_apply_sign(vu[i], os_u, i);
                bq[i]         = is_silu ? f2bf_rne((a / (1.0f + __expf(-a))) * b * wt)
                                        : fitq_moe_act_bf16(a, b, wt, gate_cap, up_cap, act);
            }
            const uint64_t row_p = p0 + r_loc;
            p33_rot128_quant(bq, si_nib, mid_a8 + row_p * I + n0, mid_scale + row_p * nb_i + nb,
                             mid_wsuma_part + row_p * nb_i + nb, lane);
        }
        lds_barrier();
    }
}

// Ascending-block reduction of the per-block `wsuma` partials.
__global__ __launch_bounds__(256, 4)
void k_fitq2_p33_sum_wsuma(const float* __restrict__ ws_part,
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

// ============================================================================
// (B) `w2`
// ============================================================================

template <bool HOT, bool ATOMIC>
__global__ __launch_bounds__(256, 12)
void k_fitq2_p33_moe_w2_i8(const int8_t* __restrict__ mid_a8,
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
    const uint32_t n0 = blockIdx.x * kP33BN;
    if (n0 >= H) return;
    const Fitq2ExpertDesc desc = descs[e];
    const uint32_t        ct   = desc.code_type;
    if (ct >= kFitq2NumCodeTypes) return;

    const uint32_t rows   = min(kP33BM, s1 - (s0 + m_off));
    const uint32_t p0     = s0 + m_off;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t k_half = lane >> 4;
    const uint32_t nb_i   = I >> 7;

    __shared__ P33W2Lds sh;
    __shared__ float    s_sc[kP33BM][kP33ScStride];
    __shared__ float    s_ws[kP33BM];
    __shared__ int32_t  s_tok[ATOMIC ? kP33BM : 1u];

    if (tid < kP33BM) {
        s_ws[tid] = (tid < rows) ? mid_wsuma[p0 + tid] : 0.0f;
        if constexpr (ATOMIC) {
            const int32_t sp = (tid < rows) ? src_pair_i32[p0 + tid] : -1;
            s_tok[tid]       = (sp >= 0) ? static_cast<int32_t>(static_cast<uint32_t>(sp) / topk) : -1;
        } else {
            (void)s_tok;
        }
    }
    for (uint32_t r = wave; r < kP33BM; r += 8u) {
        if (lane < nb_i) s_sc[r][lane] = (r < rows) ? mid_scale[static_cast<uint64_t>(p0 + r) * nb_i + lane] : 0.0f;
    }
    lds_barrier();

    const uint32_t r_my  = tid >> 2;
    const int8_t*  x_row = (r_my < rows)
        ? mid_a8 + static_cast<uint64_t>(p0 + r_my) * I + ((tid & 3u) << 4)
        : nullptr;

    float acc[kP33MTiles][8];
#pragma unroll
    for (uint32_t ms = 0u; ms < kP33MTiles; ++ms) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[ms][j] = 0.0f;
    }

    {
        const uint32_t nt = (n0 + wave * 16u) >> 4;
        p33_dispatch<HOT>(ct, [&](auto ct_tag) {
            constexpr int      CT = decltype(ct_tag)::value;
            constexpr uint32_t W  = Fitq2Traits<CT>::kW;
            p33_mainloop<CT, kP33W2Thr>(sh, s_sc, x_row,
                                        w2_slab + desc.payload_offset_u32 + static_cast<uint64_t>(nt) * W,
                                        (H >> 4) * W, I, acc);
        });
    }

    const uint32_t c_loc   = wave * 16u + (lane & 15u);
    const float    sr_u    = w2_srow[static_cast<uint64_t>(e) * H + n0 + c_loc] * desc.unit;
    const float    centre  = fq2_centre_for_ct(ct);
    const uint32_t* os_e   = (rot_out > 1u && w2_osigns != nullptr)
        ? (w2_osigns + static_cast<uint64_t>(e) * ((H + 31u) >> 5))
        : nullptr;
    const uint32_t os_nib  = p33_sign_nibble(os_e, n0, lane);

    lds_barrier();
#pragma unroll
    for (uint32_t strip = 0u; strip < kP33MTiles; ++strip) {
        if (strip * 16u >= rows) continue;  // workgroup-uniform
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t r_sub = k_half * 8u + j;
            sh.epi[r_sub][c_loc] = sr_u * (acc[strip][j] - centre * s_ws[strip * 16u + r_sub]);
        }
        lds_barrier();

#pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t r_sub = wave + pass * 8u;
            const uint32_t r_loc = strip * 16u + r_sub;
            if (r_loc >= rows) continue;
            const uint32_t col4 = lane * 4u;
            float4         v    = *reinterpret_cast<const float4*>(sh.epi[r_sub] + col4);
            p33_wht_regs(v.x, v.y, v.z, v.w, lane, rot_out);
            const uint16_t o0 = f2bf_rne(p33_apply_sign(v.x, os_nib, 0u));
            const uint16_t o1 = f2bf_rne(p33_apply_sign(v.y, os_nib, 1u));
            const uint16_t o2 = f2bf_rne(p33_apply_sign(v.z, os_nib, 2u));
            const uint16_t o3 = f2bf_rne(p33_apply_sign(v.w, os_nib, 3u));
            if constexpr (ATOMIC) {
                const int32_t tok = s_tok[r_loc];
                if (tok >= 0) {
                    float* dst = rt_f32 + static_cast<uint64_t>(static_cast<uint32_t>(tok)) * H + n0 + col4;
                    // The same BF16-rounded addends that `scatter_combine` sums.
                    [[clang::atomic(no_fine_grained_memory, no_remote_memory, ignore_denormal_mode)]] {
                        (void)__hip_atomic_fetch_add(dst + 0, bf2f(o0), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        (void)__hip_atomic_fetch_add(dst + 1, bf2f(o1), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        (void)__hip_atomic_fetch_add(dst + 2, bf2f(o2), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        (void)__hip_atomic_fetch_add(dst + 3, bf2f(o3), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
            } else {
                uint16_t* dst = y_pair + static_cast<uint64_t>(p0 + r_loc) * H + n0 + col4;
                *reinterpret_cast<uint2*>(dst) =
                    make_uint2(static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
                               static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16));
            }
        }
        lds_barrier();
    }
}

// ============================================================================
// (C) Fused scatter-combine + shared scale-add. This TU is fast-math: contraction and reassociation are turned
//     off per function body so the sums match the IEEE-strict reference kernels.
// ============================================================================

// Flat grid: block `b` -> row `b / gx`, 8-element groups `(b % gx) * 256 ..`; excess blocks exit.
// `K8`: `topk == 8`, all 8 pair rows loaded before the first add.
template <bool K8, bool OUT_F32>
__global__ __launch_bounds__(256, 2)
void k_fitq2_p33_comb_shared(const uint16_t* __restrict__ y_pair,
                             const int32_t* __restrict__ tok_pair_pos,
                             const float* __restrict__ shared_f32,
                             const float* __restrict__ sg_f32,
                             void* __restrict__ out_ptr,
                             uint32_t T,
                             uint32_t topk,
                             uint32_t H,
                             uint32_t gx) {
#pragma clang fp contract(off) reassociate(off)
    const uint32_t r  = blockIdx.x / gx;
    const uint32_t v  = (blockIdx.x % gx) * 256u + threadIdx.x;
    const uint32_t h8 = H >> 3;
    if (r >= T || v >= h8) return;

    // Opaque +0: fast-math `nsz` must not fold the reference's `0 + first_addend`.
    float zero = 0.0f;
#if defined(__AMDGCN__)
    asm volatile("" : "+v"(zero));
#endif
    float s[8] = {zero, zero, zero, zero, zero, zero, zero, zero};
    auto  add  = [&](uint4 x) {
#pragma clang fp contract(off) reassociate(off)
        s[0] += bf_lo(x.x); s[1] += bf_hi(x.x);
        s[2] += bf_lo(x.y); s[3] += bf_hi(x.y);
        s[4] += bf_lo(x.z); s[5] += bf_hi(x.z);
        s[6] += bf_lo(x.w); s[7] += bf_hi(x.w);
    };
    auto load = [&](uint32_t pos) {
        return reinterpret_cast<const uint4*>(y_pair + static_cast<uint64_t>(pos) * H)[v];
    };
    if constexpr (K8) {
        int32_t pos[8];
        int32_t any = -1;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            pos[k] = tok_pair_pos[static_cast<uint64_t>(r) * 8u + k];
            any    = (any < 0) ? pos[k] : any;
        }
        if (any >= 0) {
            uint4 x[8];
#pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) x[k] = load(static_cast<uint32_t>(pos[k] >= 0 ? pos[k] : any));
#pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                if (pos[k] >= 0) add(x[k]);
            }
        }
    } else {
        for (uint32_t k = 0u; k < topk; ++k) {
            const int32_t pos = tok_pair_pos[static_cast<uint64_t>(r) * topk + k];
            if (pos >= 0) add(load(static_cast<uint32_t>(pos)));
        }
    }

    const float    sg  = sg_f32[r];
    const uint64_t off = static_cast<uint64_t>(r) * H + static_cast<uint64_t>(v) * 8u;
    const float4   d0  = reinterpret_cast<const float4*>(shared_f32 + off)[0];
    const float4   d1  = reinterpret_cast<const float4*>(shared_f32 + off)[1];
    const float    d[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        float prod = sg * d[i];
#if defined(__AMDGCN__)
        asm volatile("" : "+v"(prod));  // `-ffp-contract=fast` would otherwise fuse an FMA in the backend
#endif
        s[i] = s[i] + prod;
    }
    if constexpr (OUT_F32) {
        float4* dst = reinterpret_cast<float4*>(static_cast<float*>(out_ptr) + off);
        dst[0]      = make_float4(s[0], s[1], s[2], s[3]);
        dst[1]      = make_float4(s[4], s[5], s[6], s[7]);
    } else {
        uint4 out;
        out.x = static_cast<uint32_t>(f2bf_rne(s[0])) | (static_cast<uint32_t>(f2bf_rne(s[1])) << 16);
        out.y = static_cast<uint32_t>(f2bf_rne(s[2])) | (static_cast<uint32_t>(f2bf_rne(s[3])) << 16);
        out.z = static_cast<uint32_t>(f2bf_rne(s[4])) | (static_cast<uint32_t>(f2bf_rne(s[5])) << 16);
        out.w = static_cast<uint32_t>(f2bf_rne(s[6])) | (static_cast<uint32_t>(f2bf_rne(s[7])) << 16);
        *reinterpret_cast<uint4*>(static_cast<uint16_t*>(out_ptr) + off) = out;
    }
}

// Upper-bound tile grid, padded away from multiples of 2048 waves.
dim3 p33_tile_grid(uint32_t cols, uint32_t P, uint32_t E, uint32_t threads) {
    const uint32_t gx        = cols / kP33BN;
    const uint32_t bound     = P / kP33BM + E;
    const uint32_t max_tiles = (P < bound) ? P : bound;
    return dim3(gx, avoid_2048_wave_stall(max_tiles, gx, threads));
}

bool p33_hot(uint32_t code_mask) {
    return code_mask != 0u && (code_mask & ~kP33HotMask) == 0u;
}

// Shape requirements of the v2 INT8 launchers.
bool p33_shape_ok(uint32_t H, uint32_t I, uint32_t a8_block_size) {
    return a8_block_size == 128u && H != 0u && (H & 127u) == 0u && H <= kP33MaxBlks * 128u && I != 0u &&
           (I & 127u) == 0u && I <= kP33MaxBlks * 128u;
}

bool p33_rot_ok(uint32_t rot) {
    return rot >= 1u && rot <= 128u && (rot & (rot - 1u)) == 0u;
}

bool p33_env_on(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || !(v[0] == '0' && v[1] == '\0');
}

}  // namespace

bool fitq2_moe_i8_pf_v3_enabled() {
    static const bool on = p33_env_on("MAGNETO_FITQ2_MOE_I8_PF_V3");
    return on;
}

bool fitq2_pf_comb_shared_p33_enabled() {
    static const bool on = p33_env_on("MAGNETO_FITQ2_PF_COMB_SHARED_P33");
    return on;
}

bool launch_fitq2_moe_w13_i8_pf_v3(void* stream,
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
    Fitq2MoeParams w2p = p;
    w2p.rot_in         = w2_rot_in;
    if (!fitq2_moe_i8_pf_v2_eligible(p, w2p)) return false;
    if (tile_ws == nullptr || src_pair_i32 == nullptr) return false;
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
        hipLaunchKernelGGL(k_fitq2_p33_build_tiles, dim3(1), dim3(256), 0, s, off, tile_desc, num_tiles,
                           p.num_experts);
    }
    const uint32_t nb_i = I >> 7;
    float*     part     = static_cast<float*>((nb_i == 1u) ? mid_wsuma_out : mid_bf16_tmp);
    const dim3 grid     = p33_tile_grid(I, P, p.num_experts, kP33W13Thr);
    auto       launch   = [&](auto hot_tag) {
        constexpr bool kHot = decltype(hot_tag)::value;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p33_moe_w13_i8<kHot>), grid, dim3(kP33W13Thr), 0, s,
                           static_cast<const int8_t*>(a_i8), static_cast<const float*>(scale_blk_f32),
                           static_cast<const float*>(wsuma_f32), static_cast<const float*>(wts_f32),
                           static_cast<const int32_t*>(src_pair_i32), off, static_cast<const uint32_t*>(w13_streams),
                           w13_desc, static_cast<const float*>(w13_srow_f32),
                           static_cast<const uint32_t*>(w13_osigns_u32), static_cast<const uint32_t*>(w2_sign_in_u32),
                           static_cast<int8_t*>(mid_a8_out), static_cast<float*>(mid_scale_blk_out), part, num_tiles,
                           tile_desc, p.topk, H, I, p.rot_out, p.gate_cap, p.up_cap,
                           static_cast<uint32_t>(p.activation));
    };
    if (p33_hot(p.code_mask)) launch(std::true_type{});
    else                      launch(std::false_type{});
    if (nb_i > 1u) {
        hipLaunchKernelGGL(k_fitq2_p33_sum_wsuma, dim3(avoid_2048_wave_stall((P + 255u) / 256u, 1u, 256u)),
                           dim3(256), 0, s, static_cast<const float*>(mid_bf16_tmp), off,
                           static_cast<float*>(mid_wsuma_out), P, p.num_experts, nb_i);
    }
    return true;
}

bool launch_fitq2_moe_w2_i8_pf_v3(void* stream,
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
    if (!p33_shape_ok(H, I, p.a8_block_size) || !p33_rot_ok(p.rot_out) || p.num_experts == 0u || tile_ws == nullptr) {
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
        hipLaunchKernelGGL(k_fitq2_p33_build_tiles, dim3(1), dim3(256), 0, s, off, tile_desc, num_tiles,
                           p.num_experts);
    }
    if (atomic_combine && !dst_pre_seeded) {
        if (hipMemsetAsync(rt_f32, 0, static_cast<size_t>(T) * H * sizeof(float), s) != hipSuccess) return false;
    }
    const dim3 grid   = p33_tile_grid(H, P, p.num_experts, kP33W2Thr);
    auto       launch = [&](auto hot_tag, auto atomic_tag) {
        constexpr bool kHot    = decltype(hot_tag)::value;
        constexpr bool kAtomic = decltype(atomic_tag)::value;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p33_moe_w2_i8<kHot, kAtomic>), grid, dim3(kP33W2Thr), 0, s,
                           static_cast<const int8_t*>(mid_a8), static_cast<const float*>(mid_scale_blk_f32),
                           static_cast<const float*>(mid_wsuma_f32), off, static_cast<const uint32_t*>(w2_streams),
                           w2_desc, static_cast<const float*>(w2_srow_f32),
                           static_cast<const uint32_t*>(w2_osigns_u32), static_cast<uint16_t*>(y_pair_bf16_out),
                           static_cast<const int32_t*>(src_pair_i32), static_cast<float*>(rt_f32), num_tiles,
                           tile_desc, p.topk, H, I, p.rot_out);
    };
    const bool hot = p33_hot(p.code_mask);
    if (hot && atomic_combine)  launch(std::true_type{}, std::true_type{});
    else if (hot)               launch(std::true_type{}, std::false_type{});
    else if (atomic_combine)    launch(std::false_type{}, std::true_type{});
    else                        launch(std::false_type{}, std::false_type{});
    return true;
}

bool launch_fitq_moe_scatter_combine_shared_scale_add_p33(void* stream,
                                                          const void* y_pair_bf16,
                                                          const void* tok_pair_pos_i32,
                                                          const void* shared_f32,
                                                          const void* sg_f32,
                                                          void* out,
                                                          uint32_t num_rows,
                                                          uint32_t topk,
                                                          uint32_t hidden_size,
                                                          bool out_is_f32) {
    if (!fitq2_pf_comb_shared_p33_enabled()) return false;
    if (hidden_size == 0u || (hidden_size & 7u) != 0u || topk == 0u || topk > 16u) return false;
    if (y_pair_bf16 == nullptr || tok_pair_pos_i32 == nullptr || shared_f32 == nullptr || sg_f32 == nullptr ||
        out == nullptr) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(y_pair_bf16) | reinterpret_cast<uintptr_t>(shared_f32) |
          reinterpret_cast<uintptr_t>(out)) & 15u) != 0u) {
        return false;
    }
    if (num_rows == 0u) return true;

    auto           s    = static_cast<hipStream_t>(stream);
    const uint32_t gx   = ((hidden_size >> 3) + 255u) / 256u;
    const uint32_t wgs  = avoid_2048_wave_stall(num_rows * gx, 1u, 256u);
    auto           launch = [&](auto k8_tag, auto f32_tag) {
        constexpr bool kK8  = decltype(k8_tag)::value;
        constexpr bool kF32 = decltype(f32_tag)::value;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_p33_comb_shared<kK8, kF32>), dim3(wgs), dim3(256), 0, s,
                           static_cast<const uint16_t*>(y_pair_bf16), static_cast<const int32_t*>(tok_pair_pos_i32),
                           static_cast<const float*>(shared_f32), static_cast<const float*>(sg_f32), out, num_rows,
                           topk, hidden_size, gx);
    };
    if (topk == 8u && out_is_f32) launch(std::true_type{}, std::true_type{});
    else if (topk == 8u)          launch(std::true_type{}, std::false_type{});
    else if (out_is_f32)          launch(std::false_type{}, std::true_type{});
    else                          launch(std::false_type{}, std::false_type{});
    return true;
}

}  // namespace magneto::kernels
