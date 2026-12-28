// core/kernels/fitq2_head_screen_v2.hip — IEEE-Strict `gfx1201` (RDNA 4, wave32) FITQ 2.0 HeadScreen v2.
//
// 1. `k_fitq2_hs_v2_fallback`: every surviving 16-row weight tile is fetched ONCE and scored against all M <= 16 rows
//    with `v_wmma_i32_16x16x16_iu8`. Block dot products are exact int32 and are folded in FP32 in canonical block
//    order, so logits are 0-bit-diff vs `k_fitq2_dense_a8_simt` (`rot_out == 1`, F32, no split-K). The tile fetch is
//    4-deep in registers (v1 is 1-deep and therefore latency-bound).
// 2. `k_fitq2_hs_v2_screen`: consumes 8 groups (128 B = one full cache line per row) per step, so every line of the
//    4-bit table is requested once, and feeds WMMA from registers (no weight LDS).
//
// Compiled IEEE-strict (no `_wmma` in the file name, see `cmake/HipR9700.cmake`). LDS-only barriers, no atomics.

#include "fitq2_head_screen_v2.hpp"
#include "fitq2_device.cuh"

namespace magneto::kernels {

using namespace fitq2_dev;

namespace {

constexpr uint32_t kV2NanBits = 0x7FC00000u;
constexpr uint32_t kV2NoId    = 0xFFFFFFFFu;
constexpr uint32_t kV2GMax    = kFitq2HsV2MaxK / 32u;  // 64 groups
constexpr uint32_t kV2ScMax   = 32u;                   // K / b_a8 <= 2048 / 64
constexpr float    kV2Inv15   = 1.0f / 15.0f;

typedef uint32_t v2_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t v2_u32x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint4 v2_ld_u4_nt(const uint4* p) {
    const v2_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const v2_u32x4*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ uint2 v2_ld_u2_nt(const uint8_t* p) {
    const v2_u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const v2_u32x2*>(p));
    return make_uint2(v.x, v.y);
}

__device__ __forceinline__ void v2_argmax_merge(uint32_t& bits, uint32_t& uid, uint32_t ob, uint32_t ou) {
    if (ink_argmax_better(__uint_as_float(ob), ou, __uint_as_float(bits), uid)) {
        bits = ob;
        uid  = ou;
    }
}

// ============================================================================
// 1. One-pass pruned fallback
// ============================================================================

struct V2FbArgs {
    const int8_t* a_i8;
    const float*  scale_blk;
    const float*  wsuma;
    const void*   w;
    const float*  s_row;
    Fitq2HsV2FallbackWs ws;
    float         eff_unit;
    float         centre;
    uint32_t      M, V_search, Vp, K, num_blks, tiles_per_blk, nt_n, use_thr;
};

// LDS: MT=8 -> ~20 KiB (2 WG/CU at 512T), MT=16 -> ~36 KiB (1 WG/CU).
template <int CT, bool IS_PLAIN8, int MT>
__global__ __launch_bounds__(512, 1)
void k_fitq2_hs_v2_fallback(const V2FbArgs g) {
    // [k tile][token][k_half]: the 32 lanes of one tile read 256 contiguous bytes (conflict-free).
    __shared__ uint2    s_a[kFitq2HsV2MaxK / 16u][MT][2];
    __shared__ float    s_sc[MT][kV2ScMax];
    __shared__ float    s_thr[MT];
    __shared__ float    s_ws[MT];
    __shared__ uint32_t s_active;
    __shared__ uint32_t s_noprune;
    __shared__ uint32_t s_bb[16][MT];
    __shared__ uint32_t s_bi[16][MT];

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n     = lane & 15u;
    const uint32_t kh    = lane >> 4;
    const uint32_t K     = g.K;
    const uint32_t ntile = K >> 4;

    if (tid == 0u) {
        uint32_t act = 0u, np = 0u;
        for (uint32_t m = 0u; m < static_cast<uint32_t>(MT); ++m) {
            s_thr[m] = 0.0f;
            s_ws[m]  = 0.0f;
            if (m >= g.M) continue;
            const bool nfb = (g.ws.need_fb[m] != 0u);
            if (!nfb && g.ws.late_fb[m] == 0u) continue;
            float thr = __uint_as_float(g.ws.seed_bits[m]);
            if (g.use_thr != 0u && !nfb && ink_isfinite(thr)) {
                const float p2p_thr = __uint_as_float(g.ws.seed_bits[kFitq2HsV2MaxRows + m]);
                if (ink_isfinite(p2p_thr) && p2p_thr > thr) thr = p2p_thr;
            }
            s_thr[m] = thr;
            s_ws[m]  = g.wsuma[m];
            act |= (1u << m);
            if (nfb || !ink_isfinite(thr)) np |= (1u << m);
        }
        s_active  = act;
        s_noprune = np;
    }
    lds_barrier();
    const uint32_t active = s_active;
    if (active == 0u) return;  // block-uniform
    const uint32_t noprune = s_noprune;

    for (uint32_t i = tid; i < ntile * MT * 2u; i += 512u) {
        const uint32_t h  = i & 1u;
        const uint32_t m  = (i >> 1) % MT;
        const uint32_t tj = (i >> 1) / MT;
        uint2 v = make_uint2(0u, 0u);
        if (m < g.M) v = *reinterpret_cast<const uint2*>(g.a_i8 + static_cast<uint64_t>(m) * K + tj * 16u + h * 8u);
        s_a[tj][m][h] = v;
    }
    for (uint32_t i = tid; i < static_cast<uint32_t>(MT) * g.num_blks; i += 512u) {
        const uint32_t m = i / g.num_blks;
        const uint32_t b = i % g.num_blks;
        s_sc[m][b] = (m < g.M) ? g.scale_blk[static_cast<uint64_t>(m) * g.num_blks + b] : 0.0f;
    }
    lds_barrier();

    [[maybe_unused]] Fitq2TileLaneMap<CT> lmap{};
    if constexpr (!IS_PLAIN8) lmap = make_fitq2_tile_lane_map<CT>(lane);
    [[maybe_unused]] const uint32_t* streams = static_cast<const uint32_t*>(g.w);
    [[maybe_unused]] const uint8_t*  p8      = static_cast<const uint8_t*>(g.w);

    uint32_t bb[8], bi[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        bb[j] = kV2NanBits;
        bi[j] = kV2NoId;
    }

    const uint32_t nt_search = (g.V_search + 15u) >> 4;
    const uint32_t ti_stride = gridDim.x * 16u;
    for (uint32_t ti = blockIdx.x * 16u + wave; ti < nt_search; ti += ti_stride) {
        const uint32_t r     = (ti << 4) + n;
        const bool     r_ok  = r < g.V_search;
        // Lane (n, kh) owns rows m = kh*8 .. kh*8+7 of weight row r (matches the WMMA C layout).
        uint32_t keep = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t m = kh * 8u + j;
            if (r_ok && ((active >> m) & 1u) != 0u) {
                if (((noprune >> m) & 1u) != 0u ||
                    !(g.ws.u_buf[static_cast<uint64_t>(m) * g.Vp + r] < s_thr[m])) {
                    keep |= (1u << j);
                }
            }
        }
        if (__ballot(keep != 0u ? 1 : 0) == 0ULL) continue;  // wave-uniform: no row of this tile survives

        auto fetch = [&](uint32_t tj) -> uint2 {
            if constexpr (IS_PLAIN8) {
                return r_ok ? v2_ld_u2_nt(p8 + static_cast<uint64_t>(r) * K + tj * 16u + kh * 8u)
                            : make_uint2(0u, 0u);
            } else {
                return fetch_tile2_16x16_regs_nt<CT>(tile2_ptr_input_major<CT>(streams, g.nt_n, ti, tj), lane);
            }
        };

        float acc[8];
        v8i32 sd = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

        uint2 pf[4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) pf[i] = fetch(i);  // ntile >= 4 (K % 64 == 0)

        for (uint32_t t0 = 0u; t0 < ntile; t0 += 4u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t tj  = t0 + i;
                const uint2    cur = pf[i];
                if (tj + 4u < ntile) pf[i] = fetch(tj + 4u);
                uint2 q8;
                if constexpr (IS_PLAIN8) {
                    q8 = cur;
                } else {
                    q8 = unpack_tile2_16x16_regs<CT>(cur, lmap);
                }
                const uint2 a8 = (n < static_cast<uint32_t>(MT)) ? s_a[tj][n][kh] : make_uint2(0u, 0u);
                sd = fitq_wmma_i32_iu8(a8, q8, sd);
                if (((tj + 1u) % g.tiles_per_blk) == 0u) {
                    const uint32_t b = tj / g.tiles_per_blk;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t m = kh * 8u + j;
                        if (m < static_cast<uint32_t>(MT)) acc[j] += s_sc[m][b] * static_cast<float>(sd[j]);
                        sd[j] = 0;
                    }
                }
            }
        }

        if (r_ok) {
            const float sr_u = g.s_row[r] * g.eff_unit;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t m = kh * 8u + j;
                if (((keep >> j) & 1u) != 0u && m < static_cast<uint32_t>(MT)) {
                    const float logit = sr_u * (acc[j] - g.centre * s_ws[m]);
                    v2_argmax_merge(bb[j], bi[j], __float_as_uint(logit), r);
                }
            }
        }
    }

    // Reduce over weight rows (lanes n of the same k_half), then over the 16 waves.
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const uint32_t ob = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bb[j]), off));
            const uint32_t ou = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bi[j]), off));
            v2_argmax_merge(bb[j], bi[j], ob, ou);
        }
        const uint32_t m = kh * 8u + j;
        if (n == 0u && m < static_cast<uint32_t>(MT)) {
            s_bb[wave][m] = bb[j];
            s_bi[wave][m] = bi[j];
        }
    }
    lds_barrier();
    if (tid < static_cast<uint32_t>(MT) && ((active >> tid) & 1u) != 0u) {
        uint32_t best_b = s_bb[0][tid];
        uint32_t best_i = s_bi[0][tid];
        for (uint32_t w = 1u; w < 16u; ++w) v2_argmax_merge(best_b, best_i, s_bb[w][tid], s_bi[w][tid]);
        g.ws.fb_bits[tid * kFitq2HsV2FbStride + blockIdx.x] = best_b;
        g.ws.fb_uid[tid * kFitq2HsV2FbStride + blockIdx.x]  = best_i;
    }
}

template <int CT, bool IS_PLAIN8>
void v2_launch_fb(hipStream_t s, const V2FbArgs& g) {
    const uint32_t nb = fitq2_hs_v2_fallback_blocks(g.M);
    if (g.M <= 8u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_v2_fallback<CT, IS_PLAIN8, 8>), dim3(nb), dim3(512), 0, s, g);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_v2_fallback<CT, IS_PLAIN8, 16>), dim3(nb), dim3(512), 0, s, g);
    }
}

// ============================================================================
// 2. Full-line 4-bit WMMA screen
// ============================================================================

struct V2ScreenArgs {
    const int8_t*   a_i8;
    const float*    scale_blk;
    const uint4*    q4;      // [V][G]
    const uint16_t* gs16;    // [V][G]
    const uint16_t* beta16;  // [V][8]
    const float*    s_row;
    Fitq2HsV2ScreenWs ws;
    float           eff_unit;
    float           centre;
    uint32_t        V, Vp, K, G, Mact, num_blks, gpb;
};

// LDS: MT=8 -> ~26 KiB (2 WG/CU), MT=16 -> ~42 KiB (1 WG/CU).
template <int MT>
__global__ __launch_bounds__(256, 1)
void k_fitq2_hs_v2_screen(const V2ScreenArgs a) {
    __shared__ uint4    s_a[kV2GMax][MT][2];  // [group][token][k_half]
    __shared__ __attribute__((aligned(16))) float s_gsumT[kV2GMax][16];
    __shared__ __attribute__((aligned(16))) float s_gscaleT[kV2GMax][16];
    __shared__ __attribute__((aligned(16))) float s_segT[8][16];
    __shared__ __attribute__((aligned(16))) float s_scal[3][16];
    __shared__ uint32_t s_bb[8][16];
    __shared__ uint32_t s_bi[8][16];

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n     = lane & 15u;
    const uint32_t kh    = lane >> 4;
    const uint32_t V     = a.V;
    const uint32_t G     = a.G;
    const uint32_t Mact  = a.Mact;

    for (uint32_t i = tid; i < G * MT * 2u; i += 256u) {
        const uint32_t h = i & 1u;
        const uint32_t m = (i >> 1) % MT;
        const uint32_t g = (i >> 1) / MT;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (m < Mact) v = *reinterpret_cast<const uint4*>(a.a_i8 + static_cast<uint64_t>(m) * a.K + g * 32u + h * 16u);
        s_a[g][m][h] = v;
    }
    for (uint32_t i = tid; i < G * 16u; i += 256u) {
        const uint32_t g  = i >> 4;
        const uint32_t m  = i & 15u;
        const bool     ok = m < Mact;
        s_gsumT[g][m]   = ok ? a.ws.a_gsum[m * 256u + g] : 0.0f;
        s_gscaleT[g][m] = ok ? (a.scale_blk[m * a.num_blks + (g / a.gpb)] * kV2Inv15) : 0.0f;
    }
    if (tid < 128u) {
        const uint32_t s = tid >> 4;
        const uint32_t m = tid & 15u;
        s_segT[s][m] = (m < Mact) ? a.ws.a_seg[m * 8u + s] : 0.0f;
    }
    if (tid < 48u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? a.ws.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();

    float    bv[8];
    uint32_t bi[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        bv[j] = __uint_as_float(kV2NanBits);
        bi[j] = kV2NoId;
    }

    constexpr uint32_t kM     = 0x0F0F0F0Fu;
    const uint32_t     npairs = G >> 1;
    const uint32_t     tstr   = gridDim.x * 128u;

    // Lane (n, kh) loads group pair {2*gp + kh} of row r0 + n: the two halves cover one full 128 B line per 2 pairs.
    // 2-deep rolling prefetch keeps only 10 VGPRs in flight (vs 40 VGPRs for 4-pair unroll) -> zero spills.
    auto load_pair = [&](uint4& pq, uint32_t& pg, uint32_t r0, uint32_t gp) {
        const uint32_t r  = r0 + n;
        const bool     ok = r < V;
        const uint64_t rr = ok ? static_cast<uint64_t>(r) : 0ULL;
        pq = ok ? v2_ld_u4_nt(a.q4 + rr * G + 2u * gp + kh) : make_uint4(0u, 0u, 0u, 0u);
        pg = ok ? *reinterpret_cast<const uint32_t*>(a.gs16 + rr * G + 2u * gp) : 0u;
    };

    uint32_t r0    = (blockIdx.x * 8u + wave) * 16u;
    uint4    pf_q0 = make_uint4(0u, 0u, 0u, 0u);
    uint4    pf_q1 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t pf_g0 = 0u;
    uint32_t pf_g1 = 0u;
    if (r0 < V) {
        load_pair(pf_q0, pf_g0, r0, 0u);
        if (1u < npairs) load_pair(pf_q1, pf_g1, r0, 1u);
    }

    #pragma unroll 1
    for (; r0 < V; r0 += tstr) {
        const uint32_t r    = r0 + n;
        const bool     r_ok = r < V;
        const uint64_t rr   = r_ok ? static_cast<uint64_t>(r) : 0ULL;

        float acc[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

        #pragma unroll 1
        for (uint32_t gp = 0u; gp < npairs; ++gp) {
            const uint4    U  = pf_q0;
            const uint32_t cg = pf_g0;
            pf_q0 = pf_q1;
            pf_g0 = pf_g1;
            {
                const uint32_t ngp = gp + 2u;
                if (ngp < npairs) {
                    load_pair(pf_q1, pf_g1, r0, ngp);
                } else {
                    const uint32_t nr0 = r0 + tstr;
                    if (nr0 < V) load_pair(pf_q1, pf_g1, nr0, ngp - npairs);
                }
            }

            // Exchange halves with the partner lane so each lane holds bytes [8*kh, 8*kh+8) of BOTH groups.
            const uint32_t sx = kh ? U.x : U.z;
            const uint32_t sy = kh ? U.y : U.w;
            const uint32_t rx = static_cast<uint32_t>(__shfl_xor(static_cast<int>(sx), 16));
            const uint32_t ry = static_cast<uint32_t>(__shfl_xor(static_cast<int>(sy), 16));
            const uint32_t ox = kh ? U.z : U.x;
            const uint32_t oy = kh ? U.w : U.y;

            #pragma unroll 1
            for (uint32_t e = 0u; e < 2u; ++e) {
                const uint32_t g    = 2u * gp + e;
                const bool     mine = (e == kh);
                const uint32_t w0   = mine ? ox : rx;
                const uint32_t w1   = mine ? oy : ry;
                const uint4    a4   = (n < static_cast<uint32_t>(MT)) ? s_a[g][n][kh] : make_uint4(0u, 0u, 0u, 0u);
                v8i32          sd   = {0, 0, 0, 0, 0, 0, 0, 0};
                sd = fitq_wmma_i32_iu8(make_uint2(a4.x, a4.y), make_uint2(w0 & kM, (w0 >> 4) & kM), sd);
                sd = fitq_wmma_i32_iu8(make_uint2(a4.z, a4.w), make_uint2(w1 & kM, (w1 >> 4) & kM), sd);

                const uint32_t gsv = (e == 0u) ? (cg & 0xFFFFu) : (cg >> 16);
                const float    lo  = static_cast<float>(gsv & 0xFFu);
                const float    sp  = static_cast<float>(gsv >> 8);
                const float4   gA  = *reinterpret_cast<const float4*>(&s_gsumT[g][kh * 8u]);
                const float4   sA  = *reinterpret_cast<const float4*>(&s_gscaleT[g][kh * 8u]);
                const float4   gB  = *reinterpret_cast<const float4*>(&s_gsumT[g][kh * 8u + 4u]);
                const float4   sB  = *reinterpret_cast<const float4*>(&s_gscaleT[g][kh * 8u + 4u]);
                acc[0] += (lo * gA.x + (sp * sA.x) * static_cast<float>(sd[0]));
                acc[1] += (lo * gA.y + (sp * sA.y) * static_cast<float>(sd[1]));
                acc[2] += (lo * gA.z + (sp * sA.z) * static_cast<float>(sd[2]));
                acc[3] += (lo * gA.w + (sp * sA.w) * static_cast<float>(sd[3]));
                acc[4] += (lo * gB.x + (sp * sB.x) * static_cast<float>(sd[4]));
                acc[5] += (lo * gB.y + (sp * sB.y) * static_cast<float>(sd[5]));
                acc[6] += (lo * gB.z + (sp * sB.z) * static_cast<float>(sd[6]));
                acc[7] += (lo * gB.w + (sp * sB.w) * static_cast<float>(sd[7]));
            }
        }

        const float  cc = (r_ok ? a.s_row[r] : 0.0f) * a.eff_unit;
        const uint4  b4 = r_ok ? v2_ld_u4_nt(reinterpret_cast<const uint4*>(a.beta16 + rr * 8u))
                               : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t bw[4] = {b4.x, b4.y, b4.z, b4.w};
        float          pb[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) pb[j] = 0.0f;
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t hb    = (s & 1u) ? (bw[s >> 1] >> 16) : (bw[s >> 1] & 0xFFFFu);
            const float    beta  = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
            const float4   sA    = *reinterpret_cast<const float4*>(&s_segT[s][kh * 8u]);
            const float4   sB    = *reinterpret_cast<const float4*>(&s_segT[s][kh * 8u + 4u]);
            const float    sg[8] = {sA.x, sA.y, sA.z, sA.w, sB.x, sB.y, sB.z, sB.w};
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) pb[j] += sg[j] * beta;
        }
        const float4 d0 = *reinterpret_cast<const float4*>(&s_scal[1][kh * 8u]);
        const float4 d1 = *reinterpret_cast<const float4*>(&s_scal[1][kh * 8u + 4u]);
        const float4 e0 = *reinterpret_cast<const float4*>(&s_scal[2][kh * 8u]);
        const float4 e1 = *reinterpret_cast<const float4*>(&s_scal[2][kh * 8u + 4u]);
        const float  wsum[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
        const float  slp[8]  = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t m   = kh * 8u + j;
            const float    D   = acc[j] - a.centre * wsum[j];
            const float    val = cc * D;
            float          u   = val + fabsf(cc) * ((pb[j] + slp[j]) * 1.0002f + 1.0e-5f * fabsf(D)) + 1.0e-20f;
            if (!ink_isfinite(u)) u = __builtin_inff();
            if (m < Mact && r_ok) {
                a.ws.u_buf[static_cast<uint64_t>(m) * a.Vp + r] = u;
                if (ink_argmax_better(val, r, bv[j], bi[j])) {
                    bv[j] = val;
                    bi[j] = r;
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint32_t bits = __float_as_uint(bv[j]);
        uint32_t uid  = bi[j];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const uint32_t ob = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bits), off));
            const uint32_t ou = static_cast<uint32_t>(__shfl_xor(static_cast<int>(uid), off));
            v2_argmax_merge(bits, uid, ob, ou);
        }
        if (n == 0u) {
            s_bb[wave][kh * 8u + j] = bits;
            s_bi[wave][kh * 8u + j] = uid;
        }
    }
    lds_barrier();
    if (tid < Mact) {
        uint32_t best_b = s_bb[0][tid];
        uint32_t best_i = s_bi[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) v2_argmax_merge(best_b, best_i, s_bb[w][tid], s_bi[w][tid]);
        a.ws.seed_ids[tid * kFitq2HsV2SeedCap + blockIdx.x] = best_i;
    }
}

} // namespace

// ============================================================================
// Host launchers
// ============================================================================

uint32_t fitq2_hs_v2_fallback_blocks(uint32_t M) noexcept {
    // 16 waves per block: 1536 / 1024 waves (< 1984). MT=16 holds 1 WG/CU, so use one block per CU.
    return (M <= 8u) ? 96u : 64u;
}

bool fitq2_hs_v2_fallback_supported(uint32_t M, uint32_t V_search, uint32_t V_stride, uint32_t K,
                                    uint32_t a8_block_size, FitqStorageKind kind, Fitq2CodeType code) noexcept {
    if (M == 0u || M > kFitq2HsV2MaxRows || V_search == 0u || V_search > V_stride) return false;
    if (K == 0u || K > kFitq2HsV2MaxK || (K & 63u) != 0u) return false;
    const uint32_t b_a8 = fitq2_eff_a8_block(K, a8_block_size);
    if (b_a8 < 64u || (b_a8 & 63u) != 0u || (K % b_a8) != 0u) return false;
    if (kind == FitqStorageKind::Plain8) return true;
    return kind == FitqStorageKind::Packed && (V_stride & 15u) == 0u && fitq2_code_spec(code) != nullptr;
}

bool launch_fitq2_hs_v2_fallback_p1(void* stream,
                                    const void* a_i8,
                                    const void* scale_blk_f32,
                                    const void* wsuma_f32,
                                    const void* w_payload,
                                    const void* s_row_f32,
                                    FitqStorageKind kind,
                                    Fitq2CodeType code,
                                    float unit,
                                    uint32_t a8_block_size,
                                    const Fitq2HsV2FallbackWs& ws,
                                    uint32_t M,
                                    uint32_t V_search,
                                    uint32_t V_stride,
                                    uint32_t K,
                                    uint32_t Vp,
                                    uint32_t use_thr) {
    if (!fitq2_hs_v2_fallback_supported(M, V_search, V_stride, K, a8_block_size, kind, code)) return false;
    const bool     p8   = (kind == FitqStorageKind::Plain8);
    const uint32_t b_a8 = fitq2_eff_a8_block(K, a8_block_size);

    V2FbArgs g{};
    g.a_i8          = static_cast<const int8_t*>(a_i8);
    g.scale_blk     = static_cast<const float*>(scale_blk_f32);
    g.wsuma         = static_cast<const float*>(wsuma_f32);
    g.w             = w_payload;
    g.s_row         = static_cast<const float*>(s_row_f32);
    g.ws            = ws;
    g.eff_unit      = p8 ? 1.0f : unit;
    g.centre        = p8 ? 128.0f : fitq2_code_spec(code)->centre;
    g.M             = M;
    g.V_search      = V_search;
    g.Vp            = Vp;
    g.K             = K;
    g.num_blks      = K / b_a8;
    g.tiles_per_blk = b_a8 >> 4;
    g.nt_n          = V_stride >> 4;
    g.use_thr       = use_thr;

    auto s = static_cast<hipStream_t>(stream);
    if (p8) {
        v2_launch_fb<0, true>(s, g);
        return true;
    }
    switch (static_cast<uint8_t>(code)) {
        case 0u:  v2_launch_fb<0, false>(s, g); break;
        case 1u:  v2_launch_fb<1, false>(s, g); break;
        case 2u:  v2_launch_fb<2, false>(s, g); break;
        case 3u:  v2_launch_fb<3, false>(s, g); break;
        case 4u:  v2_launch_fb<4, false>(s, g); break;
        case 5u:  v2_launch_fb<5, false>(s, g); break;
        case 6u:  v2_launch_fb<6, false>(s, g); break;
        case 7u:  v2_launch_fb<7, false>(s, g); break;
        case 8u:  v2_launch_fb<8, false>(s, g); break;
        case 9u:  v2_launch_fb<9, false>(s, g); break;
        case 10u: v2_launch_fb<10, false>(s, g); break;
        case 11u: v2_launch_fb<11, false>(s, g); break;
        case 12u: v2_launch_fb<12, false>(s, g); break;
        case 13u: v2_launch_fb<13, false>(s, g); break;
        case 14u: v2_launch_fb<14, false>(s, g); break;
        default: return false;
    }
    return true;
}

uint32_t fitq2_hs_v2_screen_blocks(uint32_t V_search) noexcept {
    // Mirror of `hs2_screen_blocks` in `fitq2_head_screen.hip`.
    const uint32_t     ntiles = (V_search + 127u) / 128u;
    constexpr uint32_t kMax   = 496u;
    if (ntiles <= kMax) {
        const uint32_t nb = avoid_2048_wave_stall((ntiles == 0u) ? 1u : ntiles, 1u, 256u);
        return (nb > kMax) ? kMax : nb;
    }
    const uint32_t passes = (ntiles + kMax - 1u) / kMax;
    uint32_t       nb     = (ntiles + passes - 1u) / passes;
    nb                    = avoid_2048_wave_stall(nb, 1u, 256u);
    return (nb > kMax) ? kMax : nb;
}

bool fitq2_hs_v2_screen_supported(uint32_t M, uint32_t K, uint32_t a8_block_size) noexcept {
    if (M == 0u || M > kFitq2HsV2MaxRows || K == 0u || K > kFitq2HsV2MaxK || (K & 255u) != 0u) return false;
    const uint32_t b_a8 = fitq2_eff_a8_block(K, a8_block_size);
    return b_a8 >= 32u && (b_a8 & 31u) == 0u && (K % b_a8) == 0u;
}

bool launch_fitq2_hs_v2_screen_wmma(void* stream,
                                    const void* a_i8,
                                    const void* scale_blk_f32,
                                    const void* q4_data,
                                    const void* gscale_u8,
                                    const void* beta_f16,
                                    const void* s_row_f32,
                                    const Fitq2HsV2ScreenWs& ws,
                                    FitqStorageKind kind,
                                    Fitq2CodeType code,
                                    float unit,
                                    uint32_t a8_block_size,
                                    uint32_t M,
                                    uint32_t V_search,
                                    uint32_t Vp,
                                    uint32_t K,
                                    uint32_t nb) {
    if (!fitq2_hs_v2_screen_supported(M, K, a8_block_size) || V_search == 0u || nb == 0u ||
        nb > kFitq2HsV2SeedCap || q4_data == nullptr || gscale_u8 == nullptr || beta_f16 == nullptr) {
        return false;
    }
    const bool p8 = (kind == FitqStorageKind::Plain8);
    if (!p8 && fitq2_code_spec(code) == nullptr) return false;
    const uint32_t b_a8 = fitq2_eff_a8_block(K, a8_block_size);

    V2ScreenArgs a{};
    a.a_i8      = static_cast<const int8_t*>(a_i8);
    a.scale_blk = static_cast<const float*>(scale_blk_f32);
    a.q4        = static_cast<const uint4*>(q4_data);
    a.gs16      = static_cast<const uint16_t*>(gscale_u8);
    a.beta16    = static_cast<const uint16_t*>(beta_f16);
    a.s_row     = static_cast<const float*>(s_row_f32);
    a.ws        = ws;
    a.eff_unit  = p8 ? 1.0f : unit;
    a.centre    = p8 ? 128.0f : fitq2_code_spec(code)->centre;
    a.V         = V_search;
    a.Vp        = Vp;
    a.K         = K;
    a.G         = K >> 5;
    a.Mact      = M;
    a.num_blks  = K / b_a8;
    a.gpb       = b_a8 >> 5;

    auto s = static_cast<hipStream_t>(stream);
    if (M <= 8u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_v2_screen<8>), dim3(nb), dim3(256), 0, s, a);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_v2_screen<16>), dim3(nb), dim3(256), 0, s, a);
    }
    return true;
}

} // namespace magneto::kernels
