// core/kernels/fitq2_head_screen_v3.hip — IEEE-Strict `gfx1201` (RDNA 4, wave32) FITQ 2.0 HeadScreen v3.
//
// Stages per chunk of <= 16 token rows:
//   prep -> screen (WMMA, 4- or 2-bit; per-tile upper bound + per-block approximate best) -> seed tile pick
//   -> exact scan of the seed tiles -> threshold [-> TP=2 P2P threshold exchange] -> compact surviving tiles
//   -> exact scan of survivors -> reduce.
//
// Exactness: the screen's per-row bound `u_r >= exact_logit_r` is the v1 bound, byte for byte (proof at the top of
// `fitq2_head_screen.hip`), so `umax[m][t] = max_r u_r >= every exact logit in tile t`. A tile is skipped only when
// `umax[m][t] < thr[m]` for ALL m, where `thr[m]` is an exact logit that is also merged into the result (or, TP = 2,
// the larger exact logit held by the peer rank). The scan kernel computes exact int32 block dots with
// `v_wmma_i32_16x16x16_iu8` and folds them in FP32 in canonical block order (0-bit-diff vs
// `k_fitq2_dense_a8_simt`, `rot_out == 1`).
//
// Compiled IEEE-strict (no `_wmma` in the file name). LDS-only barriers in all compute kernels; only the P2P
// kernel uses system-scope atomics. Fixed grids, zero host syncs (HipGraph-safe).

#include "fitq2_head_screen_v3.hpp"
#include "fitq2_device.cuh"

#include <atomic>
#include <cstdlib>

namespace magneto::kernels {

using namespace fitq2_dev;

namespace {

constexpr uint32_t kV3Rows    = kFitq2HsV3MaxRows;
constexpr uint32_t kV3GMax    = kFitq2HsV3MaxK / 32u;  // 64 groups
constexpr uint32_t kV3ScMax   = 64u;                   // K / b_a8 <= 2048 / 32
constexpr uint32_t kV3NanBits = 0x7FC00000u;
constexpr uint32_t kV3NoId    = 0xFFFFFFFFu;
constexpr uint64_t kV3P2PSpin = 200000000ull;
constexpr float    kV3ScaleMax = 1.0e18f;
constexpr float    kV3WsumaMax = 1.0e28f;

std::atomic<int> g_v3_wmma{-1};
std::atomic<int> g_v3_2bit{-1};
std::atomic<int> g_v3_fb{-1};

// Env values are latched on first use (HipGraph-invariant); the test override wins when >= 0.
bool v3_env(const char* name, bool dflt) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[1] != '\0') return dflt;
    return dflt ? (v[0] != '0') : (v[0] == '1');
}

bool v3_wmma_on() noexcept {
    static const bool env = v3_env("MAGNETO_FITQ2_HS_V3_WMMA", true);
    const int o = g_v3_wmma.load(std::memory_order_relaxed);
    return o >= 0 ? o != 0 : env;
}
bool v3_2bit_on() noexcept {
    static const bool env = v3_env("MAGNETO_FITQ2_HS_V3_2BIT_M1", false);
    const int o = g_v3_2bit.load(std::memory_order_relaxed);
    return o >= 0 ? o != 0 : env;
}
bool v3_fb_on() noexcept {
    static const bool env = v3_env("MAGNETO_FITQ2_HS_V3_FB", true);
    const int o = g_v3_fb.load(std::memory_order_relaxed);
    return o >= 0 ? o != 0 : env;
}

constexpr uint64_t v3_align256(uint64_t x) noexcept { return (x + 255ULL) & ~255ULL; }

__device__ __forceinline__ void v3_wave_fence() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
}

__device__ __forceinline__ void v3_argmax_merge(uint32_t& bits, uint32_t& uid, uint32_t ob, uint32_t ou) {
    if (ink_argmax_better(__uint_as_float(ob), ou, __uint_as_float(bits), uid)) {
        bits = ob;
        uid  = ou;
    }
}

__device__ __forceinline__ void v3_wave_argmax(uint32_t& bits, uint32_t& uid) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t ob = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bits), off));
        const uint32_t ou = static_cast<uint32_t>(__shfl_xor(static_cast<int>(uid), off));
        v3_argmax_merge(bits, uid, ob, ou);
    }
}

typedef uint32_t v3_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t v3_u32x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint4 v3_ld_u4_nt(const uint4* p) {
    const v3_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const v3_u32x4*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}
__device__ __forceinline__ uint2 v3_ld_u2_nt(const uint2* p) {
    const v3_u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const v3_u32x2*>(p));
    return make_uint2(v.x, v.y);
}

// ============================================================================
// 1. Per-token prep (identical math to `k_fitq2_hs_prep_a`)
// ============================================================================

__global__ __launch_bounds__(256, 2)
void k_fitq2_hs_v3_prep(const int8_t* __restrict__ a_i8,
                        const float* __restrict__ scale_blk_f32,
                        const float* __restrict__ wsuma_f32,
                        float* __restrict__ a_gsum,
                        float* __restrict__ a_seg,
                        float* __restrict__ m_scal,
                        uint32_t K,
                        uint32_t num_blks,
                        uint32_t gpb) {
    __shared__ int32_t  s_sq[kV3GMax];
    __shared__ float    s_sc[kV3GMax];
    __shared__ float    s_wl1[8];
    __shared__ uint32_t s_wok[8];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t G    = K >> 5;

    const float* sc_row = scale_blk_f32 + static_cast<uint64_t>(m) * num_blks;

    uint32_t blk_ok = 1u;
    if (tid < num_blks) {
        const float sc = sc_row[tid];
        blk_ok = (ink_isfinite(sc) && (sc >= 0.0f) && (sc <= kV3ScaleMax)) ? 1u : 0u;
    }

    int32_t sq    = 0;
    float   sc_g  = 0.0f;
    float   l1_sc = 0.0f;
    if (tid < G) {
        sc_g = sc_row[tid / gpb];
        const uint4*   a16   = reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(m) * K);
        const uint4    v0    = a16[2u * tid];
        const uint4    v1    = a16[2u * tid + 1u];
        const uint32_t sw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        int32_t gs = 0;
        int32_t l1 = 0;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            #pragma unroll
            for (uint32_t bb = 0u; bb < 4u; ++bb) {
                const int32_t x = static_cast<int8_t>((sw[j] >> (8u * bb)) & 0xFFu);
                gs += x;
                sq += x * x;
                l1 += (x < 0) ? -x : x;
            }
        }
        a_gsum[m * kV3GMax + tid] = sc_g * static_cast<float>(gs);
        l1_sc = sc_g * static_cast<float>(l1);
    }
    if (tid < kV3GMax) {
        s_sq[tid] = sq;
        s_sc[tid] = sc_g;
    }

    float wl1 = l1_sc;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wl1 += __shfl_xor(wl1, off);
    const uint32_t wok = (__ballot(blk_ok == 0u ? 1 : 0) == 0ULL) ? 1u : 0u;
    if (lane == 0u) {
        s_wl1[wave] = wl1;
        s_wok[wave] = wok;
    }
    lds_barrier();

    if (tid < 8u) {
        const uint32_t SG    = G >> 3;
        const uint32_t base  = tid * SG;
        float          smax  = 0.0f;
        float          norm  = 0.0f;
        for (uint32_t k = 0u; k < SG; ++k) {
            const float sc = s_sc[base + k];
            if (sc > smax) smax = sc;
        }
        if (smax > 0.0f) {
            float tot = 0.0f;
            for (uint32_t k = 0u; k < SG; ++k) {
                const float r = s_sc[base + k] / smax;
                tot += (r * r) * static_cast<float>(s_sq[base + k]);
            }
            norm = smax * sqrtf(tot) * 1.0002f;
        }
        a_seg[m * 8u + tid] = norm;
    }
    if (tid == 8u) {
        float    l1_tot = 0.0f;
        uint32_t ok_all = 1u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            l1_tot += s_wl1[w];
            ok_all &= s_wok[w];
        }
        const float wsuma_m = wsuma_f32[m];
        const float slop    = 4.0f * 0x1.0p-23f *
                              (static_cast<float>(G + 16u) * 255.0f * l1_tot + 600.0f * fabsf(wsuma_m));
        const bool  valid   = (ok_all != 0u) && ink_isfinite(wsuma_m) && (fabsf(wsuma_m) <= kV3WsumaMax) &&
                              ink_isfinite(l1_tot) && ink_isfinite(slop);
        m_scal[m]       = valid ? 1.0f : 0.0f;
        m_scal[16u + m] = wsuma_m;
        m_scal[32u + m] = slop;
    }
}

// ============================================================================
// 2. WMMA screen (4-bit or 2-bit), G % 8 == 0
// ============================================================================

struct V3ScreenArgs {
    const int8_t*   a_i8;
    const float*    scale_blk;
    const void*     q;       // [V][G] uint4 (4-bit) or uint2 (2-bit)
    const uint16_t* gs16;    // [V][G]
    const uint16_t* beta16;  // [V][8]
    const float*    s_row;
    const float*    a_gsum;  // [16][64]
    const float*    a_seg;   // [16][8]
    const float*    m_scal;  // [3][16]
    float*          umax;    // [16 * nt]
    uint32_t*       blk_val; // [16][512]
    uint32_t*       blk_id;  // [16][512]
    float           eff_unit;
    float           centre;
    uint32_t        V, nt, K, G, Mact, num_blks, gpb;
};

template <int kBits> struct V3Q;
template <> struct V3Q<4> {
    using T = uint4;
    static constexpr float kInv = 1.0f / 15.0f;
    __device__ static __forceinline__ T zero() { return make_uint4(0u, 0u, 0u, 0u); }
    __device__ static __forceinline__ T load(const T* p) { return v3_ld_u4_nt(p); }
};
template <> struct V3Q<2> {
    using T = uint2;
    static constexpr float kInv = 1.0f / 3.0f;
    __device__ static __forceinline__ T zero() { return make_uint2(0u, 0u); }
    __device__ static __forceinline__ T load(const T* p) { return v3_ld_u2_nt(p); }
};

// LDS ~18 KiB (4-bit) / ~14 KiB (2-bit). LLVM 23 gfx1201: 170 / 162 VGPRs, occupancy 8 / 9 waves per SIMD.
template <int kBits>
__global__ __launch_bounds__(256, 3)
void k_fitq2_hs_v3_screen(const V3ScreenArgs args) {
    using Q  = V3Q<kBits>;
    using QT = typename Q::T;
    __shared__ QT s_q[8][16][4];
    __shared__ __attribute__((aligned(16))) float s_gsumT[kV3GMax][16];
    __shared__ __attribute__((aligned(16))) float s_gscaleT[kV3GMax][16];
    __shared__ __attribute__((aligned(16))) float s_segT[8][16];
    __shared__ __attribute__((aligned(16))) float s_scal[3][16];
    __shared__ uint32_t s_bb[8][16];
    __shared__ uint32_t s_bi[8][16];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t V      = args.V;
    const uint32_t G      = args.G;
    const uint32_t K      = args.K;
    const uint32_t Mact   = args.Mact;
    const uint32_t nt     = args.nt;

    for (uint32_t i = tid; i < G * 16u; i += 256u) {
        const uint32_t g  = i >> 4;
        const uint32_t m  = i & 15u;
        const bool     ok = m < Mact;
        s_gsumT[g][m]   = ok ? args.a_gsum[m * kV3GMax + g] : 0.0f;
        s_gscaleT[g][m] = ok ? (args.scale_blk[m * args.num_blks + (g / args.gpb)] * Q::kInv) : 0.0f;
    }
    if (tid < 128u) {
        const uint32_t s = tid >> 4;
        const uint32_t m = tid & 15u;
        s_segT[s][m] = (m < Mact) ? args.a_seg[m * 8u + s] : 0.0f;
    }
    if (tid < 48u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();

    float    bv[8];
    uint32_t bi[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        bv[j] = __uint_as_float(kV3NanBits);
        bi[j] = kV3NoId;
    }

    const QT* __restrict__    qtab  = static_cast<const QT*>(args.q);
    const bool                a_ok  = l_idx < Mact;
    const uint4* __restrict__ a_row = reinterpret_cast<const uint4*>(
        args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * K);
    const uint32_t            tstr  = gridDim.x * 128u;
    const uint32_t            qsw   = (l_idx >> 1) & 3u;

    auto run_half4 = [&](float (&acc)[8], uint32_t g_base, uint32_t gs_w0, uint32_t gs_w1) {
        const uint32_t gpair[2] = {gs_w0, gs_w1};
        // Not unrolled: unrolling costs ~80 VGPRs (252 vs 170 on LLVM 23 gfx1201), i.e. 5 vs 8 waves/SIMD.
        #pragma unroll 1
        for (uint32_t gp = 0u; gp < 2u; ++gp) {
            const uint32_t g0 = g_base + gp * 2u;
            const uint32_t g1 = g0 + 1u;
            const QT       wA = s_q[wave][l_idx][(gp * 2u) ^ qsw];
            const QT       wB = s_q[wave][l_idx][(gp * 2u + 1u) ^ qsw];
            const uint4    a0 = a_ok ? a_row[g0 * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
            const uint4    a1 = a_ok ? a_row[g1 * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
            v8i32          sd0 = {0, 0, 0, 0, 0, 0, 0, 0};
            v8i32          sd1 = {0, 0, 0, 0, 0, 0, 0, 0};
            if constexpr (kBits == 4) {
                constexpr uint32_t kM  = 0x0F0F0F0Fu;
                const uint32_t     wA0 = k_half ? wA.z : wA.x;
                const uint32_t     wA1 = k_half ? wA.w : wA.y;
                const uint32_t     wB0 = k_half ? wB.z : wB.x;
                const uint32_t     wB1 = k_half ? wB.w : wB.y;
                sd0 = fitq_wmma_i32_iu8(make_uint2(a0.x, a0.y), make_uint2(wA0 & kM, (wA0 >> 4) & kM), sd0);
                sd1 = fitq_wmma_i32_iu8(make_uint2(a1.x, a1.y), make_uint2(wB0 & kM, (wB0 >> 4) & kM), sd1);
                sd0 = fitq_wmma_i32_iu8(make_uint2(a0.z, a0.w), make_uint2(wA1 & kM, (wA1 >> 4) & kM), sd0);
                sd1 = fitq_wmma_i32_iu8(make_uint2(a1.z, a1.w), make_uint2(wB1 & kM, (wB1 >> 4) & kM), sd1);
            } else {
                // 2-bit layout: word h of the pair holds activation words 4h .. 4h+3 (2 bits each).
                constexpr uint32_t kM  = 0x03030303u;
                const uint32_t     wA0 = k_half ? wA.y : wA.x;
                const uint32_t     wB0 = k_half ? wB.y : wB.x;
                sd0 = fitq_wmma_i32_iu8(make_uint2(a0.x, a0.y), make_uint2(wA0 & kM, (wA0 >> 2) & kM), sd0);
                sd1 = fitq_wmma_i32_iu8(make_uint2(a1.x, a1.y), make_uint2(wB0 & kM, (wB0 >> 2) & kM), sd1);
                sd0 = fitq_wmma_i32_iu8(make_uint2(a0.z, a0.w), make_uint2((wA0 >> 4) & kM, (wA0 >> 6) & kM), sd0);
                sd1 = fitq_wmma_i32_iu8(make_uint2(a1.z, a1.w), make_uint2((wB0 >> 4) & kM, (wB0 >> 6) & kM), sd1);
            }
            #pragma unroll
            for (uint32_t e = 0u; e < 2u; ++e) {
                const uint32_t gsv = (e == 0u) ? (gpair[gp] & 0xFFFFu) : (gpair[gp] >> 16);
                const uint32_t g   = (e == 0u) ? g0 : g1;
                const float    lo  = static_cast<float>(gsv & 0xFFu);
                const float    sp  = static_cast<float>(gsv >> 8);
                const float4   gA  = *reinterpret_cast<const float4*>(&s_gsumT[g][k_half * 8u]);
                const float4   sA  = *reinterpret_cast<const float4*>(&s_gscaleT[g][k_half * 8u]);
                const float4   gB  = *reinterpret_cast<const float4*>(&s_gsumT[g][k_half * 8u + 4u]);
                const float4   sB  = *reinterpret_cast<const float4*>(&s_gscaleT[g][k_half * 8u + 4u]);
                const v8i32    sd  = (e == 0u) ? sd0 : sd1;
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
    };

    const uint32_t nch8  = G >> 3;
    const uint32_t ld_r4 = lane >> 3;
    const uint32_t ld_g8 = lane & 7u;

    auto load_q_chunk8 = [&](QT (&pq)[4], uint32_t rt, uint32_t c8) {
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t rr  = rt + it * 4u + ld_r4;
            const bool     ok  = rr < V;
            const uint64_t idx = static_cast<uint64_t>(ok ? rr : 0u) * G + c8 * 8u + ld_g8;
            pq[it] = ok ? Q::load(qtab + idx) : Q::zero();
        }
    };

    uint32_t r0      = (blockIdx.x * 8u + wave) * 16u;
    QT       pf_q[4] = {Q::zero(), Q::zero(), Q::zero(), Q::zero()};
    if (r0 < V) load_q_chunk8(pf_q, r0, 0u);

    for (; r0 < V; r0 += tstr) {
        const uint32_t r    = r0 + l_idx;
        const bool     r_ok = r < V;
        const uint64_t rr   = r_ok ? static_cast<uint64_t>(r) : 0ULL;

        float acc[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

        for (uint32_t c8 = 0u; c8 < nch8; ++c8) {
            if (ld_g8 < 4u) {
                #pragma unroll
                for (uint32_t it = 0u; it < 4u; ++it) {
                    const uint32_t rw = it * 4u + ld_r4;
                    s_q[wave][rw][ld_g8 ^ ((rw >> 1) & 3u)] = pf_q[it];
                }
            }
            v3_wave_fence();

            const uint4 gs8 = r_ok ? *reinterpret_cast<const uint4*>(args.gs16 + rr * G + c8 * 8u)
                                   : make_uint4(0u, 0u, 0u, 0u);
            run_half4(acc, c8 * 8u, gs8.x, gs8.y);

            v3_wave_fence();
            if (ld_g8 >= 4u) {
                const uint32_t lg = ld_g8 - 4u;
                #pragma unroll
                for (uint32_t it = 0u; it < 4u; ++it) {
                    const uint32_t rw = it * 4u + ld_r4;
                    s_q[wave][rw][lg ^ ((rw >> 1) & 3u)] = pf_q[it];
                }
            }
            v3_wave_fence();

            {
                const bool     more = (c8 + 1u) < nch8;
                const uint32_t nr0  = more ? r0 : (r0 + tstr);
                const uint32_t nc8  = more ? (c8 + 1u) : 0u;
                if (nr0 < V) load_q_chunk8(pf_q, nr0, nc8);
            }

            run_half4(acc, c8 * 8u + 4u, gs8.z, gs8.w);
        }

        const float    cc    = (r_ok ? args.s_row[r] : 0.0f) * args.eff_unit;
        const uint4    b4    = r_ok ? *reinterpret_cast<const uint4*>(args.beta16 + rr * 8u)
                                    : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t bw[4] = {b4.x, b4.y, b4.z, b4.w};
        float          pb[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) pb[j] = 0.0f;
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t hb    = (s & 1u) ? (bw[s >> 1] >> 16) : (bw[s >> 1] & 0xFFFFu);
            const float    beta  = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
            const float4   sA    = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u]);
            const float4   sB    = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u + 4u]);
            const float    sg[8] = {sA.x, sA.y, sA.z, sA.w, sB.x, sB.y, sB.z, sB.w};
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) pb[j] += sg[j] * beta;
        }
        const float4 d0 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u]);
        const float4 d1 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u + 4u]);
        const float4 e0 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u]);
        const float4 e1 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u + 4u]);
        const float  wsum[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
        const float  slp[8]  = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
        const uint32_t tile  = r0 >> 4;  // wave-uniform, < nt
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t m   = k_half * 8u + j;
            const float    D   = acc[j] - args.centre * wsum[j];
            const float    val = cc * D;
            float          u   = val + fabsf(cc) * ((pb[j] + slp[j]) * 1.0002f + 1.0e-5f * fabsf(D)) + 1.0e-20f;
            if (!ink_isfinite(u)) u = __builtin_inff();
            if (!r_ok) u = -__builtin_inff();
            if (m < Mact && r_ok && ink_argmax_better(val, r, bv[j], bi[j])) {
                bv[j] = val;
                bi[j] = r;
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) u = fmaxf(u, __shfl_xor(u, off));
            if (l_idx == 0u && m < Mact) args.umax[static_cast<uint64_t>(m) * nt + tile] = u;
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
            v3_argmax_merge(bits, uid, ob, ou);
        }
        if (l_idx == 0u) {
            s_bb[wave][k_half * 8u + j] = bits;
            s_bi[wave][k_half * 8u + j] = uid;
        }
    }
    lds_barrier();
    if (tid < Mact) {
        uint32_t best_b = s_bb[0][tid];
        uint32_t best_i = s_bi[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) v3_argmax_merge(best_b, best_i, s_bb[w][tid], s_bi[w][tid]);
        args.blk_val[tid * kFitq2HsV3SeedCap + blockIdx.x] = best_b;
        args.blk_id[tid * kFitq2HsV3SeedCap + blockIdx.x]  = best_i;
    }
}

// ============================================================================
// 3. Seed tile pick: top-4 block bests per token (nb <= 512: one entry per thread)
// ============================================================================

__global__ __launch_bounds__(512, 1)
void k_fitq2_hs_v3_pick_seeds(const uint32_t* __restrict__ blk_val,
                              const uint32_t* __restrict__ blk_id,
                              uint32_t* __restrict__ seed_list,
                              uint32_t* __restrict__ count,
                              uint32_t nb,
                              uint32_t M) {
    __shared__ uint32_t s_b[16];
    __shared__ uint32_t s_i[16];
    __shared__ uint32_t s_win;
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    uint32_t v  = kV3NanBits;
    uint32_t id = kV3NoId;
    if (tid < nb) {
        v  = blk_val[m * kFitq2HsV3SeedCap + tid];
        id = blk_id[m * kFitq2HsV3SeedCap + tid];
    }
    for (uint32_t k = 0u; k < kFitq2HsV3SeedTiles; ++k) {
        uint32_t bb = v, bi = id;
        v3_wave_argmax(bb, bi);
        if (lane == 0u) {
            s_b[wave] = bb;
            s_i[wave] = bi;
        }
        lds_barrier();
        if (tid == 0u) {
            uint32_t fb = s_b[0], fi = s_i[0];
            for (uint32_t w = 1u; w < 16u; ++w) v3_argmax_merge(fb, fi, s_b[w], s_i[w]);
            s_win = fi;
            seed_list[m * kFitq2HsV3SeedTiles + k] = (fi == kV3NoId) ? kV3NoId : (fi >> 4);
        }
        lds_barrier();
        const uint32_t win = s_win;
        // Knock out every entry in the winning tile so the 4 seeds are 4 different tiles.
        if (win != kV3NoId && id != kV3NoId && (id >> 4) == (win >> 4)) {
            v  = kV3NanBits;
            id = kV3NoId;
        }
        lds_barrier();
    }
    if (m == 0u && tid == 0u) count[0] = M * kFitq2HsV3SeedTiles;
}

// ============================================================================
// 4. Exact tile scan (all M tokens share each tile fetch)
// ============================================================================

struct V3ScanArgs {
    const int8_t*   a_i8;
    const float*    scale_blk;
    const float*    wsuma;
    const void*     w;
    const float*    s_row;
    const uint32_t* list;   // tile ids; nullptr = every tile in [0, ceil(V_search / 16))
    const uint32_t* count;  // list length (unused when list == nullptr)
    uint32_t*       res_bits;
    uint32_t*       res_uid;
    float           eff_unit;
    float           centre;
    uint32_t        M, V_search, K, num_blks, tiles_per_blk, nt_n;
};

// LDS: MT=8 ~20 KiB, MT=16 ~39 KiB.
template <int CT, bool IS_PLAIN8, int MT>
__global__ __launch_bounds__(512, 1)
void k_fitq2_hs_v3_scan(const V3ScanArgs g) {
    __shared__ uint2    s_a[kFitq2HsV3MaxK / 16u][MT][2];
    __shared__ float    s_sc[MT][kV3ScMax];
    __shared__ float    s_ws[MT];
    __shared__ uint32_t s_bb[16][MT];
    __shared__ uint32_t s_bi[16][MT];

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n     = lane & 15u;
    const uint32_t kh    = lane >> 4;
    const uint32_t K     = g.K;
    const uint32_t ntile = K >> 4;

    const uint32_t nitems = (g.list != nullptr) ? g.count[0] : ((g.V_search + 15u) >> 4);
    if (blockIdx.x >= nitems) {  // block-uniform: items are block-interleaved, so this block owns none
        if (tid < g.M) {
            g.res_bits[tid * kFitq2HsV3ResStride + blockIdx.x] = kV3NanBits;
            g.res_uid[tid * kFitq2HsV3ResStride + blockIdx.x]  = kV3NoId;
        }
        return;
    }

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
    if (tid < static_cast<uint32_t>(MT)) s_ws[tid] = (tid < g.M) ? g.wsuma[tid] : 0.0f;
    lds_barrier();

    [[maybe_unused]] Fitq2TileLaneMap<CT> lmap{};
    if constexpr (!IS_PLAIN8) lmap = make_fitq2_tile_lane_map<CT>(lane);
    [[maybe_unused]] const uint32_t* streams = static_cast<const uint32_t*>(g.w);
    [[maybe_unused]] const uint8_t*  p8      = static_cast<const uint8_t*>(g.w);

    uint32_t bb[8], bi[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        bb[j] = kV3NanBits;
        bi[j] = kV3NoId;
    }

    for (uint32_t c = blockIdx.x + wave * gridDim.x; c < nitems; c += gridDim.x * 16u) {
        const uint32_t ti = (g.list != nullptr) ? g.list[c] : c;
        if (ti >= ((g.V_search + 15u) >> 4)) continue;  // empty seed slot
        const uint32_t r    = (ti << 4) + n;
        const bool     r_ok = r < g.V_search;

        auto fetch = [&](uint32_t tj) -> uint2 {
            if constexpr (IS_PLAIN8) {
                return r_ok ? v3_ld_u2_nt(reinterpret_cast<const uint2*>(
                                  p8 + static_cast<uint64_t>(r) * K + tj * 16u + kh * 8u))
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
        for (uint32_t i = 0u; i < 4u; ++i) pf[i] = fetch(i);  // ntile >= 16 (K % 256 == 0)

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
                if (m < static_cast<uint32_t>(MT)) {
                    const float logit = sr_u * (acc[j] - g.centre * s_ws[m]);
                    v3_argmax_merge(bb[j], bi[j], __float_as_uint(logit), r);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const uint32_t ob = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bb[j]), off));
            const uint32_t ou = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bi[j]), off));
            v3_argmax_merge(bb[j], bi[j], ob, ou);
        }
        const uint32_t m = kh * 8u + j;
        if (n == 0u && m < static_cast<uint32_t>(MT)) {
            s_bb[wave][m] = bb[j];
            s_bi[wave][m] = bi[j];
        }
    }
    lds_barrier();
    if (tid < g.M) {
        uint32_t best_b = s_bb[0][tid];
        uint32_t best_i = s_bi[0][tid];
        for (uint32_t w = 1u; w < 16u; ++w) v3_argmax_merge(best_b, best_i, s_bb[w][tid], s_bi[w][tid]);
        g.res_bits[tid * kFitq2HsV3ResStride + blockIdx.x] = best_b;
        g.res_uid[tid * kFitq2HsV3ResStride + blockIdx.x]  = best_i;
    }
}

// ============================================================================
// 5. Reductions, threshold exchange, compaction
// ============================================================================

// Merge the per-block results of one token. 128 threads >= kFitq2HsV3ResStride.
__device__ __forceinline__ void v3_reduce_row(const uint32_t* res_bits, const uint32_t* res_uid, uint32_t m,
                                              uint32_t nblk, uint32_t* s_b, uint32_t* s_i) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    uint32_t bb = kV3NanBits, bi = kV3NoId;
    if (tid < nblk) {
        bb = res_bits[m * kFitq2HsV3ResStride + tid];
        bi = res_uid[m * kFitq2HsV3ResStride + tid];
    }
    v3_wave_argmax(bb, bi);
    if (lane == 0u) {
        s_b[wave] = bb;
        s_i[wave] = bi;
    }
    lds_barrier();
}

__global__ __launch_bounds__(128, 2)
void k_fitq2_hs_v3_seed_reduce(const uint32_t* __restrict__ res_bits,
                               const uint32_t* __restrict__ res_uid,
                               const float* __restrict__ m_scal,
                               uint32_t* __restrict__ seed_bits,
                               uint32_t* __restrict__ seed_uid,
                               uint32_t* __restrict__ thr_bits,
                               uint32_t* __restrict__ count,
                               uint32_t nblk) {
    __shared__ uint32_t s_b[4];
    __shared__ uint32_t s_i[4];
    const uint32_t m = blockIdx.x;
    v3_reduce_row(res_bits, res_uid, m, nblk, s_b, s_i);
    if (threadIdx.x == 0u) {
        uint32_t fb = s_b[0], fi = s_i[0];
        for (uint32_t w = 1u; w < 4u; ++w) v3_argmax_merge(fb, fi, s_b[w], s_i[w]);
        seed_bits[m] = fb;
        seed_uid[m]  = fi;
        const bool usable = (m_scal[m] != 0.0f) && (fi != kV3NoId) && ink_isfinite(__uint_as_float(fb));
        thr_bits[m]  = usable ? fb : kV3NanBits;
        if (m == 0u) count[1] = 0u;
    }
}

__global__ __launch_bounds__(128, 2)
void k_fitq2_hs_v3_final_reduce(const uint32_t* __restrict__ res_bits,
                                const uint32_t* __restrict__ res_uid,
                                const uint32_t* __restrict__ seed_bits,
                                const uint32_t* __restrict__ seed_uid,
                                int32_t* __restrict__ out_ids,
                                uint32_t* __restrict__ out_vals_u32,
                                uint32_t nblk) {
    __shared__ uint32_t s_b[4];
    __shared__ uint32_t s_i[4];
    const uint32_t m = blockIdx.x;
    v3_reduce_row(res_bits, res_uid, m, nblk, s_b, s_i);
    if (threadIdx.x == 0u) {
        uint32_t fb = s_b[0], fi = s_i[0];
        for (uint32_t w = 1u; w < 4u; ++w) v3_argmax_merge(fb, fi, s_b[w], s_i[w]);
        if (seed_bits != nullptr) v3_argmax_merge(fb, fi, seed_bits[m], seed_uid[m]);
        out_ids[m]      = (fi == kV3NoId) ? 0 : static_cast<int32_t>(fi);
        out_vals_u32[m] = (fi == kV3NoId) ? kV3NanBits : fb;
    }
}

struct V3P2PArgs {
    uint32_t* thr_bits;
    uint32_t* local_seed_buf;
    uint32_t* peer_seed_buf;
    uint64_t* local_flag;
    uint64_t* peer_flag;
    uint64_t* seq_dev;
    uint64_t  spin_limit;
    uint32_t  max_rows;
    uint32_t  mc;
};

// Same slot-flag protocol as `k_fitq2_hs_p2p_seed_max` (sends the local seed, raises `thr` to the peer's).
__global__ __launch_bounds__(32)
void k_fitq2_hs_v3_p2p_thr(const V3P2PArgs a) {
    const uint32_t lane = threadIdx.x;
    const uint32_t mc   = a.mc;

    const uint32_t bb        = (lane < mc) ? a.thr_bits[lane] : kV3NanBits;
    const bool     local_ok  = (lane < mc) && ink_isfinite(__uint_as_float(bb));
    const uint32_t send_bits = local_ok ? bb : kV3NanBits;

    uint32_t seq_lo = 0u;
    uint32_t seq_hi = 0u;
    if (lane == 0u) {
        const uint64_t s = *a.seq_dev + 1ull;
        *a.seq_dev       = s;
        seq_lo           = static_cast<uint32_t>(s);
        seq_hi           = static_cast<uint32_t>(s >> 32);
    }
    seq_lo                = static_cast<uint32_t>(__shfl(static_cast<int>(seq_lo), 0));
    seq_hi                = static_cast<uint32_t>(__shfl(static_cast<int>(seq_hi), 0));
    const uint64_t seq    = (static_cast<uint64_t>(seq_hi) << 32) | static_cast<uint64_t>(seq_lo);
    const uint32_t slot   = static_cast<uint32_t>(seq & 1ull);
    const uint64_t s_base = static_cast<uint64_t>(slot) * a.max_rows;

    if (lane < mc) a.peer_seed_buf[s_base + lane] = send_bits;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#else
    __threadfence_system();
#endif
    if (lane == 0u) __hip_atomic_store(a.peer_flag + slot, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

    uint32_t got_peer = 0u;
    if (lane == 0u) {
        const uint64_t limit = (a.spin_limit != 0ull) ? a.spin_limit : kV3P2PSpin;
        uint64_t       spins = 0ull;
        uint64_t       f     = __hip_atomic_load(a.local_flag + slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        got_peer             = 1u;
        while (f < seq) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
            if (spins >= 64ull && (spins & 63ull) == 63ull) __builtin_amdgcn_s_sleep(1);
#endif
            if (++spins >= limit) {
                got_peer = 0u;
                break;
            }
            f = __hip_atomic_load(a.local_flag + slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        if (f != seq) got_peer = 0u;
    }
    got_peer = static_cast<uint32_t>(__shfl(static_cast<int>(got_peer), 0));
    if (got_peer != 0u) {
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#else
        __threadfence_system();
#endif
    }

    if (got_peer != 0u && local_ok) {
        const uint32_t pbits =
            __hip_atomic_load(a.local_seed_buf + s_base + lane, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const float pval = __uint_as_float(pbits);
        if (ink_isfinite(pval) && (pval > __uint_as_float(bb))) a.thr_bits[lane] = pbits;
    }
}

// Append every tile that some token cannot rule out. `!(u < thr)` keeps everything when thr is NaN.
__global__ __launch_bounds__(256, 2)
void k_fitq2_hs_v3_compact(const float* __restrict__ umax,
                           const uint32_t* __restrict__ thr_bits,
                           uint32_t* __restrict__ list,
                           uint32_t* __restrict__ count,
                           uint32_t nt,
                           uint32_t M) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t    = blockIdx.x * 256u + threadIdx.x;
    bool           keep = false;
    if (t < nt) {
        for (uint32_t m = 0u; m < M; ++m) {
            if (!(umax[static_cast<uint64_t>(m) * nt + t] < __uint_as_float(thr_bits[m]))) keep = true;
        }
    }
    const uint32_t mask = static_cast<uint32_t>(__ballot(keep ? 1 : 0));
    if (mask == 0u) return;  // wave-uniform
    uint32_t base = 0u;
    if (lane == 0u) base = atomicAdd(&count[1], static_cast<uint32_t>(__popc(mask)));
    base = static_cast<uint32_t>(__shfl(static_cast<int>(base), 0));
    if (keep) list[base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)))] = t;
}

// ============================================================================
// 6. Host launch helpers
// ============================================================================

constexpr uint32_t v3_scan_blocks(uint32_t M) noexcept { return (M <= 8u) ? 96u : 64u; }  // 1536 / 1024 waves

uint32_t v3_screen_blocks(uint32_t V_search) noexcept {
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

template <int CT, bool P8>
void v3_launch_scan_t(hipStream_t s, const V3ScanArgs& g) {
    const uint32_t nb = v3_scan_blocks(g.M);
    if (g.M <= 8u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_v3_scan<CT, P8, 8>), dim3(nb), dim3(512), 0, s, g);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_v3_scan<CT, P8, 16>), dim3(nb), dim3(512), 0, s, g);
    }
}

void v3_launch_scan(hipStream_t s, FitqStorageKind kind, Fitq2CodeType code, const V3ScanArgs& g) {
    if (kind == FitqStorageKind::Plain8) {
        v3_launch_scan_t<0, true>(s, g);
        return;
    }
    switch (static_cast<uint8_t>(code)) {
        case 0u:  v3_launch_scan_t<0, false>(s, g); break;
        case 1u:  v3_launch_scan_t<1, false>(s, g); break;
        case 2u:  v3_launch_scan_t<2, false>(s, g); break;
        case 3u:  v3_launch_scan_t<3, false>(s, g); break;
        case 4u:  v3_launch_scan_t<4, false>(s, g); break;
        case 5u:  v3_launch_scan_t<5, false>(s, g); break;
        case 6u:  v3_launch_scan_t<6, false>(s, g); break;
        case 7u:  v3_launch_scan_t<7, false>(s, g); break;
        case 8u:  v3_launch_scan_t<8, false>(s, g); break;
        case 9u:  v3_launch_scan_t<9, false>(s, g); break;
        case 10u: v3_launch_scan_t<10, false>(s, g); break;
        case 11u: v3_launch_scan_t<11, false>(s, g); break;
        case 12u: v3_launch_scan_t<12, false>(s, g); break;
        case 13u: v3_launch_scan_t<13, false>(s, g); break;
        default:  v3_launch_scan_t<14, false>(s, g); break;  // fitq2_hs_v3_supported rejects unknown codes
    }
}

// kBits == 4 / 2: screened argmax. kBits == 0: unscreened exact scan (q / gs / beta unused).
template <int kBits>
void v3_run(void* stream, const void* a_i8, const void* scale_blk_f32, const void* wsuma_f32, const void* w_payload,
            const void* s_row_f32, FitqStorageKind kind, Fitq2CodeType code, float unit, uint32_t a8_block_size,
            const void* q, const void* gs, const void* beta, void* ws_dev, void* out_ids_i32, void* out_vals_f32,
            uint32_t M, uint32_t V_search, uint32_t V_stride, uint32_t K, const FitqHsP2PSeed* p2p_seed) {
    const bool        p8       = (kind == FitqStorageKind::Plain8);
    const uint32_t    b_a8     = fitq2_eff_a8_block(K, a8_block_size);
    const uint32_t    num_blks = K / b_a8;
    const uint32_t    nt       = (V_search + 15u) >> 4;
    const auto        L        = fitq2_hs_v3_ws_layout(V_stride);
    auto*             base     = static_cast<uint8_t*>(ws_dev);
    auto              fp       = [base](uint64_t off) { return reinterpret_cast<float*>(base + off); };
    auto              up       = [base](uint64_t off) { return reinterpret_cast<uint32_t*>(base + off); };
    hipStream_t       s        = static_cast<hipStream_t>(stream);

    const bool p2p_on = (p2p_seed != nullptr) && p2p_seed->valid() &&
                        (fitq_hs_p2p_seed_p30_active() || fitq_df_argmax_p31_scope_active());

    for (uint32_t m0 = 0u; m0 < M; m0 += kV3Rows) {
        const uint32_t mc = ((M - m0) < kV3Rows) ? (M - m0) : kV3Rows;

        V3ScanArgs g{};
        g.a_i8          = static_cast<const int8_t*>(a_i8) + static_cast<uint64_t>(m0) * K;
        g.scale_blk     = static_cast<const float*>(scale_blk_f32) + static_cast<uint64_t>(m0) * num_blks;
        g.wsuma         = static_cast<const float*>(wsuma_f32) + m0;
        g.w             = w_payload;
        g.s_row         = static_cast<const float*>(s_row_f32);
        g.res_bits      = up(L.res_bits);
        g.res_uid       = up(L.res_uid);
        g.eff_unit      = p8 ? 1.0f : unit;
        g.centre        = p8 ? 128.0f : fitq2_code_spec(code)->centre;
        g.M             = mc;
        g.V_search      = V_search;
        g.K             = K;
        g.num_blks      = num_blks;
        g.tiles_per_blk = b_a8 >> 4;
        g.nt_n          = V_stride >> 4;

        const uint32_t sblk   = v3_scan_blocks(mc);
        auto*          ids_c  = static_cast<int32_t*>(out_ids_i32) + m0;
        auto*          vals_c = static_cast<uint32_t*>(out_vals_f32) + m0;

        if constexpr (kBits == 0) {
            v3_launch_scan(s, kind, code, g);
            hipLaunchKernelGGL(k_fitq2_hs_v3_final_reduce, dim3(mc), dim3(128), 0, s, g.res_bits, g.res_uid,
                               static_cast<const uint32_t*>(nullptr), static_cast<const uint32_t*>(nullptr), ids_c,
                               vals_c, sblk);
        } else {
            hipLaunchKernelGGL(k_fitq2_hs_v3_prep, dim3(mc), dim3(256), 0, s, g.a_i8, g.scale_blk, g.wsuma,
                               fp(L.a_gsum), fp(L.a_seg), fp(L.m_scal), K, num_blks, b_a8 >> 5);

            const uint32_t nb = v3_screen_blocks(V_search);
            V3ScreenArgs   a{};
            a.a_i8      = g.a_i8;
            a.scale_blk = g.scale_blk;
            a.q         = q;
            a.gs16      = static_cast<const uint16_t*>(gs);
            a.beta16    = static_cast<const uint16_t*>(beta);
            a.s_row     = g.s_row;
            a.a_gsum    = fp(L.a_gsum);
            a.a_seg     = fp(L.a_seg);
            a.m_scal    = fp(L.m_scal);
            a.umax      = fp(L.umax);
            a.blk_val   = up(L.blk_val);
            a.blk_id    = up(L.blk_id);
            a.eff_unit  = g.eff_unit;
            a.centre    = g.centre;
            a.V = V_search; a.nt = nt; a.K = K; a.G = K >> 5; a.Mact = mc; a.num_blks = num_blks; a.gpb = b_a8 >> 5;
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_v3_screen<kBits>), dim3(nb), dim3(256), 0, s, a);

            hipLaunchKernelGGL(k_fitq2_hs_v3_pick_seeds, dim3(mc), dim3(512), 0, s, up(L.blk_val), up(L.blk_id),
                               up(L.seed_list), up(L.count), nb, mc);
            V3ScanArgs seed = g;
            seed.list  = up(L.seed_list);
            seed.count = up(L.count);
            v3_launch_scan(s, kind, code, seed);
            hipLaunchKernelGGL(k_fitq2_hs_v3_seed_reduce, dim3(mc), dim3(128), 0, s, g.res_bits, g.res_uid,
                               fp(L.m_scal), up(L.seed_bits), up(L.seed_uid), up(L.thr_bits), up(L.count), sblk);

            if (p2p_on && mc <= p2p_seed->max_rows) {
                V3P2PArgs pa{};
                pa.thr_bits       = up(L.thr_bits);
                pa.local_seed_buf = p2p_seed->local_seed_buf;
                pa.peer_seed_buf  = p2p_seed->peer_seed_buf;
                pa.local_flag     = p2p_seed->local_flag;
                pa.peer_flag      = p2p_seed->peer_flag;
                pa.seq_dev        = p2p_seed->seq_dev;
                pa.spin_limit     = p2p_seed->spin_limit;
                pa.max_rows       = p2p_seed->max_rows;
                pa.mc             = mc;
                hipLaunchKernelGGL(k_fitq2_hs_v3_p2p_thr, dim3(1), dim3(32), 0, s, pa);
            }

            const uint32_t cx = avoid_2048_wave_stall((nt + 255u) / 256u, 1u, 256u);
            hipLaunchKernelGGL(k_fitq2_hs_v3_compact, dim3(cx), dim3(256), 0, s, fp(L.umax), up(L.thr_bits),
                               up(L.list), up(L.count), nt, mc);
            V3ScanArgs main_scan = g;
            main_scan.list  = up(L.list);
            main_scan.count = up(L.count) + 1;
            v3_launch_scan(s, kind, code, main_scan);
            hipLaunchKernelGGL(k_fitq2_hs_v3_final_reduce, dim3(mc), dim3(128), 0, s, g.res_bits, g.res_uid,
                               up(L.seed_bits), up(L.seed_uid), ids_c, vals_c, sblk);
        }
    }
}

} // namespace

// ============================================================================
// Public host-callable API
// ============================================================================

Fitq2HsV3WsLayout fitq2_hs_v3_ws_layout(uint32_t V_stride) noexcept {
    Fitq2HsV3WsLayout L{};
    const uint64_t nt  = (static_cast<uint64_t>(V_stride) + 15ULL) >> 4;
    uint64_t       off = 0;
    auto take = [&off](uint64_t bytes) {
        const uint64_t o = off;
        off += v3_align256(bytes);
        return o;
    };
    L.a_gsum    = take(uint64_t(kV3Rows) * kV3GMax * 4ULL);
    L.a_seg     = take(uint64_t(kV3Rows) * 8ULL * 4ULL);
    L.m_scal    = take(3ULL * kV3Rows * 4ULL);
    L.umax      = take(uint64_t(kV3Rows) * nt * 4ULL);
    L.blk_val   = take(uint64_t(kV3Rows) * kFitq2HsV3SeedCap * 4ULL);
    L.blk_id    = take(uint64_t(kV3Rows) * kFitq2HsV3SeedCap * 4ULL);
    L.seed_list = take(uint64_t(kV3Rows) * kFitq2HsV3SeedTiles * 4ULL);
    L.list      = take(nt * 4ULL);
    L.count     = take(2ULL * 4ULL);
    L.res_bits  = take(uint64_t(kV3Rows) * kFitq2HsV3ResStride * 4ULL);
    L.res_uid   = take(uint64_t(kV3Rows) * kFitq2HsV3ResStride * 4ULL);
    L.seed_bits = take(uint64_t(kV3Rows) * 4ULL);
    L.seed_uid  = take(uint64_t(kV3Rows) * 4ULL);
    L.thr_bits  = take(uint64_t(kV3Rows) * 4ULL);
    L.total     = off;
    return L;
}

uint64_t fitq2_hs_v3_workspace_bytes(uint32_t V_stride) noexcept { return fitq2_hs_v3_ws_layout(V_stride).total; }

bool fitq2_hs_v3_supported(uint32_t M, uint32_t V_search, uint32_t V_stride, uint32_t K, uint32_t a8_block_size,
                           FitqStorageKind kind, Fitq2CodeType code) noexcept {
    // V_stride >= 4096: below that the v1 slab may be smaller than the v3 layout.
    if (M == 0u || V_search == 0u || V_search > V_stride || V_stride < 4096u) return false;
    if (K == 0u || K > kFitq2HsV3MaxK || (K & 255u) != 0u) return false;
    const uint32_t b_a8 = fitq2_eff_a8_block(K, a8_block_size);
    if (b_a8 < 32u || (b_a8 & 31u) != 0u || (K % b_a8) != 0u) return false;
    if (kind == FitqStorageKind::Plain8) return true;
    return kind == FitqStorageKind::Packed && (V_stride & 15u) == 0u && fitq2_code_spec(code) != nullptr;
}

void fitq2_hs_v3_set_gates_for_test(int wmma, int twobit_m1, int fb) noexcept {
    g_v3_wmma.store(wmma, std::memory_order_relaxed);
    g_v3_2bit.store(twobit_m1, std::memory_order_relaxed);
    g_v3_fb.store(fb, std::memory_order_relaxed);
}

bool launch_fitq2_hs_v3_screen_wmma(void* stream, const void* a_i8, const void* scale_blk_f32, const void* wsuma_f32,
                                    const void* w_payload, const void* s_row_f32, FitqStorageKind kind,
                                    Fitq2CodeType code, float unit, uint32_t a8_block_size, const void* q4_data,
                                    const void* gscale_u8, const void* beta_f16, void* ws_dev, void* out_ids_i32,
                                    void* out_vals_f32, uint32_t M, uint32_t V_search, uint32_t V_stride, uint32_t K,
                                    const FitqHsP2PSeed* p2p_seed) {
    if (V_search > V_stride) V_search = V_stride;
    if (!v3_wmma_on() || !fitq2_hs_v3_supported(M, V_search, V_stride, K, a8_block_size, kind, code) ||
        q4_data == nullptr || gscale_u8 == nullptr || beta_f16 == nullptr || ws_dev == nullptr) {
        return false;
    }
    v3_run<4>(stream, a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, kind, code, unit, a8_block_size, q4_data,
              gscale_u8, beta_f16, ws_dev, out_ids_i32, out_vals_f32, M, V_search, V_stride, K, p2p_seed);
    return true;
}

bool launch_fitq2_hs_v3_screen_2bit_m1(void* stream, const void* a_i8, const void* scale_blk_f32,
                                       const void* wsuma_f32, const void* w_payload, const void* s_row_f32,
                                       FitqStorageKind kind, Fitq2CodeType code, float unit, uint32_t a8_block_size,
                                       const void* q2_data, const void* gscale_u8, const void* beta2_f16, void* ws_dev,
                                       void* out_ids_i32, void* out_vals_f32, uint32_t M, uint32_t V_search,
                                       uint32_t V_stride, uint32_t K, const FitqHsP2PSeed* p2p_seed) {
    if (V_search > V_stride) V_search = V_stride;
    if (!v3_2bit_on() || M != 1u ||
        !fitq2_hs_v3_supported(M, V_search, V_stride, K, a8_block_size, kind, code) ||
        q2_data == nullptr || gscale_u8 == nullptr || beta2_f16 == nullptr || ws_dev == nullptr) {
        return false;
    }
    v3_run<2>(stream, a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, kind, code, unit, a8_block_size, q2_data,
              gscale_u8, beta2_f16, ws_dev, out_ids_i32, out_vals_f32, M, V_search, V_stride, K, p2p_seed);
    return true;
}

bool launch_fitq2_hs_v3_fallback(void* stream, const void* a_i8, const void* scale_blk_f32, const void* wsuma_f32,
                                 const void* w_payload, const void* s_row_f32, FitqStorageKind kind,
                                 Fitq2CodeType code, float unit, uint32_t a8_block_size, void* ws_dev,
                                 void* out_ids_i32, void* out_vals_f32, uint32_t M, uint32_t V_search,
                                 uint32_t V_stride, uint32_t K) {
    if (V_search > V_stride) V_search = V_stride;
    if (!v3_fb_on() || !fitq2_hs_v3_supported(M, V_search, V_stride, K, a8_block_size, kind, code) ||
        ws_dev == nullptr) {
        return false;
    }
    v3_run<0>(stream, a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, kind, code, unit, a8_block_size, nullptr,
              nullptr, nullptr, ws_dev, out_ids_i32, out_vals_f32, M, V_search, V_stride, K, nullptr);
    return true;
}

bool launch_fitq2_hs_v3_pipeline(void* stream, const void* a_i8, const void* scale_blk_f32, const void* wsuma_f32,
                                 const void* w_payload, const void* s_row_f32, FitqStorageKind kind,
                                 Fitq2CodeType code, float unit, uint32_t a8_block_size, const void* q4_data,
                                 const void* gscale_u8, const void* beta_f16, void* ws_dev, void* out_ids_i32,
                                 void* out_vals_f32, uint32_t M, uint32_t V_search, uint32_t V_stride, uint32_t K,
                                 const void* q2_data, const void* beta2_f16, const FitqHsP2PSeed* p2p_seed) {
    if (M == 1u) {
        return launch_fitq2_hs_v3_screen_2bit_m1(stream, a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, kind,
                                                 code, unit, a8_block_size, q2_data, gscale_u8, beta2_f16, ws_dev,
                                                 out_ids_i32, out_vals_f32, M, V_search, V_stride, K, p2p_seed);
    }
    return launch_fitq2_hs_v3_screen_wmma(stream, a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, kind, code,
                                          unit, a8_block_size, q4_data, gscale_u8, beta_f16, ws_dev, out_ids_i32,
                                          out_vals_f32, M, V_search, V_stride, K, p2p_seed);
}

} // namespace magneto::kernels
