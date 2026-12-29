// core/kernels/fitq2_hs_v4.hip — IEEE-Strict `gfx1201` (RDNA 4, wave32) FITQ 2.0 HeadScreen v4 + WMMA lm_head.
//
// HeadScreen stages per chunk of <= 16 token rows:
//   prep -> 4-bit WMMA screen (per-tile upper bound `umax`, per-block approximate best) -> seed tile pick
//   -> exact scan of seeds -> threshold [-> TP=2 P2P max] -> compact surviving tiles -> exact scan -> reduce/top-16.
//
// Screen arithmetic: within one A8 block `15 * sum_g (lo_g*G_g + span_g/15 * sdot_g)` is an EXACT int32
// (|value| <= 15 * 255 * 128 * 2048 < 2^31), so FP32 work is one multiply-add per block, not per group.
// Bound (identical residual / slop terms to `fitq2_head_screen.hip`, whose proof applies unchanged; the screen's own
// rounding here is at most `num_blks + 3` FP32 operations, fewer than v1's):
//   u_r = c * D + |c| * ((pb + slop) * 1.0002f + 1e-5f * |D|) + 1e-20f >= exact_logit_r,   c = s_row[r] * eff_unit.
// A tile is skipped only when `umax[m][t] < thr[m]` for ALL m, where `thr[m]` is an exact logit (argmax) or the exact
// 16th largest logit of >= 16 distinct rows (top-16). Exact scans fold int32 block dots in canonical block order, so
// results are 0-bit-diff vs `k_fitq2_dense_a8_simt`.
//
// LDS-only barriers in all compute kernels; only the P2P kernel uses system-scope atomics. No runtime-indexed local
// arrays. Fixed grids, zero host syncs (HipGraph-safe).

#include "fitq2_hs_v4.hpp"
#include "fitq2_device.cuh"

#include <atomic>
#include <cstdlib>

namespace magneto::kernels {

using namespace fitq2_dev;

namespace {

constexpr uint32_t kV4Rows       = kFitq2HsV4MaxRows;
constexpr uint32_t kV4GMax       = kFitq2HsV4MaxK / 32u;  // 64 groups
constexpr uint32_t kV4NanBits    = 0x7FC00000u;
constexpr uint32_t kV4NoId       = 0xFFFFFFFFu;
constexpr uint32_t kV4SeedStride = kV4Rows * kFitq2HsV4TopSeedTiles * 16u;  // 2048 floats per token
constexpr uint64_t kV4P2PSpin    = 200000000ull;
constexpr float    kV4ScaleMax   = 1.0e18f;
constexpr float    kV4WsumaMax   = 1.0e28f;

std::atomic<int> g_v4_screen{-1};
std::atomic<int> g_v4_top16{-1};
std::atomic<int> g_v4_lmh{-1};

bool v4_env_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}
bool v4_env_default_off(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}
bool v4_screen_on() noexcept {
    static const bool env = v4_env_default_off("MAGNETO_FITQ2_HS_V4_SCREEN");
    const int o = g_v4_screen.load(std::memory_order_relaxed);
    return o >= 0 ? o != 0 : env;
}
bool v4_top16_on() noexcept {
    static const bool env = v4_env_default_off("MAGNETO_FITQ2_HS_V4_TOP16");
    const int o = g_v4_top16.load(std::memory_order_relaxed);
    return o >= 0 ? o != 0 : env;
}
bool v4_lmh_on() noexcept {
    static const bool env = v4_env_default_on("MAGNETO_FITQ2_LM_HEAD_WMMA");
    const int o = g_v4_lmh.load(std::memory_order_relaxed);
    return o >= 0 ? o != 0 : env;
}

constexpr uint64_t v4_align256(uint64_t x) noexcept { return (x + 255ULL) & ~255ULL; }

__device__ __forceinline__ void v4_argmax_merge(uint32_t& bits, uint32_t& uid, uint32_t ob, uint32_t ou) {
    if (ink_argmax_better(__uint_as_float(ob), ou, __uint_as_float(bits), uid)) {
        bits = ob;
        uid  = ou;
    }
}

// Argmax over the low `4` or `5` lane bits (`first` = 8 or 16).
__device__ __forceinline__ void v4_lane_argmax(uint32_t& bits, uint32_t& uid, int first) {
    #pragma unroll
    for (int off = first; off > 0; off >>= 1) {
        const uint32_t ob = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bits), off));
        const uint32_t ou = static_cast<uint32_t>(__shfl_xor(static_cast<int>(uid), off));
        v4_argmax_merge(bits, uid, ob, ou);
    }
}

typedef uint32_t v4_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t v4_u32x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint4 v4_ld_u4_nt(const uint4* p) {
    const v4_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const v4_u32x4*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}
__device__ __forceinline__ uint2 v4_ld_u2_nt(const uint2* p) {
    const v4_u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const v4_u32x2*>(p));
    return make_uint2(v.x, v.y);
}

// Marks a wave-uniform value as uniform for the compiler (`tid >> 5` is otherwise "divergent", which turns every
// loop bounded by it into divergent control flow and duplicates all loop-carried VGPRs).
__device__ __forceinline__ uint32_t v4_uniform(uint32_t x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    return __builtin_amdgcn_readfirstlane(x);
#else
    return x;
#endif
}

__device__ __forceinline__ void v4_compiler_fence() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("" ::: "memory");
#endif
}

// Hides a value from loop-invariant code motion (no instruction emitted).
__device__ __forceinline__ void v4_opaque_v(uint32_t& x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("" : "+v"(x));
#else
    (void)x;
#endif
}

// ============================================================================
// 1. Per-token prep
// ============================================================================

__global__ __launch_bounds__(256, 2)
void k_fitq2_hs_v4_prep(const int8_t* __restrict__ a_i8,
                        const float* __restrict__ scale_blk_f32,
                        const float* __restrict__ wsuma_f32,
                        int32_t* __restrict__ a_gsum,
                        float* __restrict__ a_seg,
                        float* __restrict__ m_scal,
                        uint32_t K,
                        uint32_t num_blks,
                        uint32_t gpb) {
    __shared__ int32_t  s_sq[kV4GMax];
    __shared__ float    s_sc[kV4GMax];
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
        blk_ok = (ink_isfinite(sc) && (sc >= 0.0f) && (sc <= kV4ScaleMax)) ? 1u : 0u;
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
        a_gsum[m * kV4GMax + tid] = gs;
        l1_sc = sc_g * static_cast<float>(l1);
    }
    if (tid < kV4GMax) {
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
        const uint32_t SG   = G >> 3;
        const uint32_t base = tid * SG;
        float          smax = 0.0f;
        float          norm = 0.0f;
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
        const bool  valid   = (ok_all != 0u) && ink_isfinite(wsuma_m) && (fabsf(wsuma_m) <= kV4WsumaMax) &&
                              ink_isfinite(l1_tot) && ink_isfinite(slop);
        m_scal[m]       = valid ? 1.0f : 0.0f;
        m_scal[16u + m] = wsuma_m;
        m_scal[32u + m] = slop;
    }
}

// ============================================================================
// 2. 4-bit WMMA screen. G % 8 == 0, b_a8 % 128 == 0, K / b_a8 <= 16.
// ============================================================================

struct V4ScreenArgs {
    const int8_t*   a_i8;
    const float*    scale_blk;
    const uint4*    q4;      // [V][G]
    const uint16_t* gs16;    // [V][G]  lo | span << 8
    const uint16_t* beta16;  // [V][8]
    const float*    s_row;
    const int32_t*  a_gsum;  // [16][64]
    const float*    a_seg;   // [16][8]
    const float*    m_scal;  // [3][16]
    float*          umax;    // [16 * nt]
    uint32_t*       blk_val; // [16][512]
    uint32_t*       blk_id;  // [16][512]
    float           eff_unit;
    float           centre;
    uint32_t        V, nt, K, G, Mact, num_blks, gpb;
};

// In-flight registers for one 4-group chunk: 2 q4 words-of-4 + 4 gscale halfwords per lane.
struct V4Chunk {
    uint4 q0, q1;
    uint2 gs;
};

// LDS 11.6 KiB: q staging 8 KiB, group sums 2 KiB, block scales 1 KiB, seg norms 512 B, wsuma/slop 128 B.
__global__ __launch_bounds__(256, 4)
void k_fitq2_hs_v4_screen(const V4ScreenArgs args) {
    __shared__ __attribute__((aligned(16))) uint2   s_q[8][16][4][2];  // [wave][row][group][k_half]
    __shared__ __attribute__((aligned(16))) int16_t s_gsum[kV4GMax][16];
    __shared__ __attribute__((aligned(16))) float   s_sc[kFitq2HsV4MaxBlocks][16];
    __shared__ __attribute__((aligned(16))) float   s_seg[8][16];
    __shared__ __attribute__((aligned(16))) float   s_ws[2][16];  // [0] wsuma, [1] slop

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
    const uint32_t gpb    = args.gpb;

    for (uint32_t i = tid; i < G * 16u; i += 256u) {
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsum[g][m]     = static_cast<int16_t>((m < Mact) ? args.a_gsum[m * kV4GMax + g] : 0);
    }
    for (uint32_t i = tid; i < args.num_blks * 16u; i += 256u) {
        const uint32_t b = i >> 4;
        const uint32_t m = i & 15u;
        s_sc[b][m]       = (m < Mact) ? (args.scale_blk[m * args.num_blks + b] / 15.0f) : 0.0f;
    }
    if (tid < 128u) {
        const uint32_t s = tid >> 4;
        const uint32_t m = tid & 15u;
        s_seg[s][m]      = (m < Mact) ? args.a_seg[m * 8u + s] : 0.0f;
    }
    if (tid < 32u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_ws[f][m]       = (m < Mact) ? args.m_scal[(f + 1u) * 16u + m] : 0.0f;
    }
    lds_barrier();

    const bool     a_ok  = l_idx < Mact;
    const uint4*   a_row = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * K);
    const uint32_t tstr  = gridDim.x * 128u;
    const uint32_t nch   = G >> 2;        // even
    const uint32_t r_base = v4_uniform((blockIdx.x * 8u + wave) * 16u);
    const uint32_t ntw    = (r_base < V) ? ((V - r_base + tstr - 1u) / tstr) : 0u;  // tiles owned by this wave
    const uint32_t total  = v4_uniform(ntw * nch);

    // Chunk `c` (linear over this wave's tiles): 16 rows x 4 groups; lane loads group `lane & 3` of rows
    // `lane >> 2` and `8 + (lane >> 2)` (64 contiguous bytes per row per instruction).
    auto load_chunk = [&](V4Chunk& p, uint32_t c) {
        const uint32_t rt  = r_base + (c / nch) * tstr;
        const uint32_t gl  = (c % nch) * 4u + (lane & 3u);
        const uint32_t rr0 = rt + (lane >> 2);
        const uint32_t rr1 = rr0 + 8u;
        p.q0 = (rr0 < V) ? v4_ld_u4_nt(args.q4 + static_cast<uint64_t>(rr0) * G + gl) : make_uint4(0u, 0u, 0u, 0u);
        p.q1 = (rr1 < V) ? v4_ld_u4_nt(args.q4 + static_cast<uint64_t>(rr1) * G + gl) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t rg = rt + l_idx;
        p.gs = (rg < V) ? *reinterpret_cast<const uint2*>(args.gs16 + static_cast<uint64_t>(rg) * G + (c % nch) * 4u)
                        : make_uint2(0u, 0u);
    };

    float    bv[8];
    uint32_t bi[8];
    int32_t  blk[8];
    float    D[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        bv[j]  = __uint_as_float(kV4NanBits);
        bi[j]  = kV4NoId;
        blk[j] = 0;
        D[j]   = 0.0f;
    }

    V4Chunk pa{}, pb{};
    if (total > 0u) {
        load_chunk(pa, 0u);
        load_chunk(pb, 1u);
    }

    // Consume the in-flight chunk `p` (linear index `c`), then refill it with chunk `c + 2`.
    auto step = [&](V4Chunk& p, uint32_t c) {
        const uint32_t cw  = c % nch;
        const uint32_t g0  = cw * 4u;
        const uint2    gsv = p.gs;
        {
            const uint32_t rr = lane >> 2;
            const uint32_t gl = lane & 3u;
            *reinterpret_cast<uint4*>(&s_q[wave][rr][gl][0])      = p.q0;
            *reinterpret_cast<uint4*>(&s_q[wave][8u + rr][gl][0]) = p.q1;
        }
        wave_lds_fence();
        if (c + 2u < total) load_chunk(p, c + 2u);

        // Deliberately not unrolled: one group's A fragment and WMMA accumulator live at a time (VGPR occupancy).
        #pragma unroll 1
        for (uint32_t q = 0u; q < 4u; ++q) {
            constexpr uint32_t kM = 0x0F0F0F0Fu;
            const uint4    av = a_ok ? a_row[(g0 + q) * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t gs = ((q < 2u ? gsv.x : gsv.y) >> ((q & 1u) * 16u)) & 0xFFFFu;
            const uint2    w  = s_q[wave][l_idx][q][k_half];  // words t = 2*k_half, 2*k_half + 1
            v8i32          sd = {0, 0, 0, 0, 0, 0, 0, 0};
            sd = fitq_wmma_i32_iu8(make_uint2(av.x, av.y), make_uint2(w.x & kM, (w.x >> 4) & kM), sd);
            sd = fitq_wmma_i32_iu8(make_uint2(av.z, av.w), make_uint2(w.y & kM, (w.y >> 4) & kM), sd);
            const int32_t lo15 = static_cast<int32_t>((gs & 0xFFu) * 15u);
            const int32_t span = static_cast<int32_t>(gs >> 8);
            const int4    gv   = *reinterpret_cast<const int4*>(&s_gsum[g0 + q][k_half * 8u]);
            const int32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
            #pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                const int32_t ga = static_cast<int16_t>(gw[h] & 0xFFFF);
                const int32_t gb = gw[h] >> 16;
                blk[2u * h]      += __mul24(span, sd[2u * h]) + __mul24(lo15, ga);
                blk[2u * h + 1u] += __mul24(span, sd[2u * h + 1u]) + __mul24(lo15, gb);
            }
        }
        wave_lds_fence();

        if (((g0 + 4u) % gpb) == 0u) {
            const uint32_t b  = g0 / gpb;
            const float4   sA = *reinterpret_cast<const float4*>(&s_sc[b][k_half * 8u]);
            const float4   sB = *reinterpret_cast<const float4*>(&s_sc[b][k_half * 8u + 4u]);
            const float    sc[8] = {sA.x, sA.y, sA.z, sA.w, sB.x, sB.y, sB.z, sB.w};
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                D[j] += sc[j] * static_cast<float>(blk[j]);
                blk[j] = 0;
            }
        }

        if (cw + 1u == nch) {  // tile complete
            const uint32_t r0   = r_base + (c / nch) * tstr;
            const uint32_t r    = r0 + l_idx;
            const bool     r_ok = r < V;
            const float    cc   = (r_ok ? args.s_row[r] : 0.0f) * args.eff_unit;
            const uint4    b4   = r_ok ? *reinterpret_cast<const uint4*>(args.beta16 + static_cast<uint64_t>(r) * 8u)
                                       : make_uint4(0u, 0u, 0u, 0u);
            float          pbnd[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) pbnd[j] = 0.0f;
            // One segment at a time: unrolled, the 8 x 8 `s_seg` loads are clustered into 64 live VGPRs.
            #pragma unroll 1
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint32_t bw    = (s < 4u) ? ((s < 2u) ? b4.x : b4.y) : ((s < 6u) ? b4.z : b4.w);
                const uint32_t hb    = (s & 1u) ? (bw >> 16) : (bw & 0xFFFFu);
                const float    beta  = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
                const float4   sA    = *reinterpret_cast<const float4*>(&s_seg[s][k_half * 8u]);
                const float4   sB    = *reinterpret_cast<const float4*>(&s_seg[s][k_half * 8u + 4u]);
                const float    sg[8] = {sA.x, sA.y, sA.z, sA.w, sB.x, sB.y, sB.z, sB.w};
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) pbnd[j] += sg[j] * beta;
            }
            uint32_t       tile = r0 >> 4;
            v4_opaque_v(tile);  // keep the 8 per-token `umax` addresses from being hoisted into live VGPR pairs
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t m    = k_half * 8u + j;
                const float    dv   = D[j] - args.centre * s_ws[0][m];
                const float    val  = cc * dv;
                float          u    = val + fabsf(cc) * ((pbnd[j] + s_ws[1][m]) * 1.0002f + 1.0e-5f * fabsf(dv))
                                    + 1.0e-20f;
                if (!ink_isfinite(u)) u = __builtin_inff();
                if (!r_ok) u = -__builtin_inff();
                if (m < Mact && r_ok && ink_argmax_better(val, r, bv[j], bi[j])) {
                    bv[j] = val;
                    bi[j] = r;
                }
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) u = fmaxf(u, __shfl_xor(u, off));
                if (l_idx == 0u && m < Mact) args.umax[static_cast<uint64_t>(m) * nt + tile] = u;
                D[j] = 0.0f;
                v4_compiler_fence();  // keep the 8 per-token reductions from being scheduled side by side
            }
        }
    };

    #pragma unroll 1
    for (uint32_t c = 0u; c < total; c += 2u) {  // total is even (nch is even)
        step(pa, c);
        step(pb, c + 1u);
    }

    // Per-block approximate best. The wave's own q staging slot (1 KiB) is free now and is reused for the reduction.
    uint32_t* red = reinterpret_cast<uint32_t*>(&s_q[0][0][0][0]);
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint32_t bits = __float_as_uint(bv[j]);
        uint32_t uid  = bi[j];
        v4_lane_argmax(bits, uid, 8);
        if (l_idx == 0u) {
            red[wave * 256u + k_half * 8u + j]       = bits;
            red[wave * 256u + 16u + k_half * 8u + j] = uid;
        }
    }
    lds_barrier();
    if (tid < Mact) {
        uint32_t best_b = red[tid];
        uint32_t best_i = red[16u + tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) v4_argmax_merge(best_b, best_i, red[w * 256u + tid], red[w * 256u + 16u + tid]);
        args.blk_val[tid * kFitq2HsV4SeedCap + blockIdx.x] = best_b;
        args.blk_id[tid * kFitq2HsV4SeedCap + blockIdx.x]  = best_i;
    }
}

// ============================================================================
// 3. Seed tile pick: top `ns` distinct tiles by block best, per token (nb <= 512)
// ============================================================================

__global__ __launch_bounds__(512, 1)
void k_fitq2_hs_v4_pick_seeds(const uint32_t* __restrict__ blk_val,
                              const uint32_t* __restrict__ blk_id,
                              uint32_t* __restrict__ seed_list,
                              uint32_t* __restrict__ count,
                              uint32_t nb,
                              uint32_t M,
                              uint32_t ns) {
    __shared__ uint32_t s_b[16];
    __shared__ uint32_t s_i[16];
    __shared__ uint32_t s_win;
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    uint32_t v  = kV4NanBits;
    uint32_t id = kV4NoId;
    if (tid < nb) {
        v  = blk_val[m * kFitq2HsV4SeedCap + tid];
        id = blk_id[m * kFitq2HsV4SeedCap + tid];
    }
    for (uint32_t k = 0u; k < ns; ++k) {
        uint32_t bb = v, bi = id;
        v4_lane_argmax(bb, bi, 16);
        if (lane == 0u) {
            s_b[wave] = bb;
            s_i[wave] = bi;
        }
        lds_barrier();
        if (tid == 0u) {
            uint32_t fb = s_b[0], fi = s_i[0];
            for (uint32_t w = 1u; w < 16u; ++w) v4_argmax_merge(fb, fi, s_b[w], s_i[w]);
            s_win = fi;
            seed_list[m * ns + k] = (fi == kV4NoId) ? kV4NoId : (fi >> 4);
        }
        lds_barrier();
        const uint32_t win = s_win;
        if (win != kV4NoId && id != kV4NoId && (id >> 4) == (win >> 4)) {
            v  = kV4NanBits;
            id = kV4NoId;
        }
        lds_barrier();
    }
    if (m == 0u && tid == 0u) count[0] = M * ns;
}

// ============================================================================
// 4. Exact tile scan (all M tokens share each tile fetch)
// ============================================================================

struct V4ScanArgs {
    const int8_t*   a_i8;
    const float*    scale_blk;
    const float*    wsuma;
    const void*     w;
    const float*    s_row;
    const uint32_t* list;   // tile ids
    const uint32_t* count;  // list length
    uint32_t*       res_bits;
    uint32_t*       res_uid;
    float*          all;    // kAll: [m * all_stride + list_pos * 16 + n]
    uint64_t        all_stride;
    float           eff_unit;
    float           centre;
    uint32_t        M, V_search, K, num_blks, tiles_per_blk, nt_n;
};

// LDS: MT=8 ~17 KiB, MT=16 ~34 KiB.
template <int CT, bool IS_PLAIN8, int MT, bool kAll>
__global__ __launch_bounds__(512, 1)
void k_fitq2_hs_v4_scan(const V4ScanArgs g) {
    __shared__ uint2    s_a[kFitq2HsV4MaxK / 16u][MT][2];
    __shared__ float    s_sc[MT][kFitq2HsV4MaxBlocks];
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

    const uint32_t nitems = g.count[0];
    if (blockIdx.x >= nitems) {  // block-uniform
        if (!kAll && tid < g.M) {
            g.res_bits[tid * kFitq2HsV4ResStride + blockIdx.x] = kV4NanBits;
            g.res_uid[tid * kFitq2HsV4ResStride + blockIdx.x]  = kV4NoId;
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
        bb[j] = kV4NanBits;
        bi[j] = kV4NoId;
    }

    for (uint32_t c = v4_uniform(blockIdx.x + wave * gridDim.x); c < nitems; c += gridDim.x * 16u) {
        const uint32_t ti = v4_uniform(g.list[c]);
        if (ti >= ((g.V_search + 15u) >> 4)) continue;  // empty seed slot
        const uint32_t r    = (ti << 4) + n;
        const bool     r_ok = r < g.V_search;

        auto fetch = [&](uint32_t tj) -> uint2 {
            if constexpr (IS_PLAIN8) {
                return r_ok ? v4_ld_u2_nt(reinterpret_cast<const uint2*>(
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

        uint2 pf0 = fetch(0u);
        uint2 pf1 = fetch(1u);
        auto step = [&](uint2& pf, uint32_t tj) {
            const uint2 cur = pf;
            if (tj + 2u < ntile) pf = fetch(tj + 2u);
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
        };
        for (uint32_t tj = 0u; tj < ntile; tj += 2u) {
            step(pf0, tj);
            step(pf1, tj + 1u);
        }

        const float sr_u = r_ok ? (g.s_row[r] * g.eff_unit) : 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t m = kh * 8u + j;
            if (m < static_cast<uint32_t>(MT)) {
                const float logit = sr_u * (acc[j] - g.centre * s_ws[m]);
                if constexpr (kAll) {
                    if (m < g.M) {
                        g.all[static_cast<uint64_t>(m) * g.all_stride + static_cast<uint64_t>(c) * 16u + n] =
                            r_ok ? logit : __uint_as_float(kV4NanBits);
                    }
                } else {
                    if (r_ok) v4_argmax_merge(bb[j], bi[j], __float_as_uint(logit), r);
                }
            }
        }
    }

    if constexpr (!kAll) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            v4_lane_argmax(bb[j], bi[j], 8);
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
            for (uint32_t w = 1u; w < 16u; ++w) v4_argmax_merge(best_b, best_i, s_bb[w][tid], s_bi[w][tid]);
            g.res_bits[tid * kFitq2HsV4ResStride + blockIdx.x] = best_b;
            g.res_uid[tid * kFitq2HsV4ResStride + blockIdx.x]  = best_i;
        }
    }
}

// ============================================================================
// 5. Reductions, threshold exchange, compaction
// ============================================================================

__device__ __forceinline__ void v4_reduce_row(const uint32_t* res_bits, const uint32_t* res_uid, uint32_t m,
                                              uint32_t nblk, uint32_t* s_b, uint32_t* s_i) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    uint32_t bb = kV4NanBits, bi = kV4NoId;
    if (tid < nblk) {
        bb = res_bits[m * kFitq2HsV4ResStride + tid];
        bi = res_uid[m * kFitq2HsV4ResStride + tid];
    }
    v4_lane_argmax(bb, bi, 16);
    if (lane == 0u) {
        s_b[wave] = bb;
        s_i[wave] = bi;
    }
    lds_barrier();
}

__global__ __launch_bounds__(128, 2)
void k_fitq2_hs_v4_seed_reduce(const uint32_t* __restrict__ res_bits,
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
    v4_reduce_row(res_bits, res_uid, m, nblk, s_b, s_i);
    if (threadIdx.x == 0u) {
        uint32_t fb = s_b[0], fi = s_i[0];
        for (uint32_t w = 1u; w < 4u; ++w) v4_argmax_merge(fb, fi, s_b[w], s_i[w]);
        seed_bits[m] = fb;
        seed_uid[m]  = fi;
        const bool usable = (m_scal[m] != 0.0f) && (fi != kV4NoId) && ink_isfinite(__uint_as_float(fb));
        thr_bits[m]  = usable ? fb : kV4NanBits;
        if (m == 0u) count[1] = 0u;
    }
}

__global__ __launch_bounds__(128, 2)
void k_fitq2_hs_v4_final_reduce(const uint32_t* __restrict__ res_bits,
                                const uint32_t* __restrict__ res_uid,
                                const uint32_t* __restrict__ seed_bits,
                                const uint32_t* __restrict__ seed_uid,
                                int32_t* __restrict__ out_ids,
                                uint32_t* __restrict__ out_vals_u32,
                                uint32_t nblk) {
    __shared__ uint32_t s_b[4];
    __shared__ uint32_t s_i[4];
    const uint32_t m = blockIdx.x;
    v4_reduce_row(res_bits, res_uid, m, nblk, s_b, s_i);
    if (threadIdx.x == 0u) {
        uint32_t fb = s_b[0], fi = s_i[0];
        for (uint32_t w = 1u; w < 4u; ++w) v4_argmax_merge(fb, fi, s_b[w], s_i[w]);
        v4_argmax_merge(fb, fi, seed_bits[m], seed_uid[m]);
        out_ids[m]      = (fi == kV4NoId) ? 0 : static_cast<int32_t>(fi);
        out_vals_u32[m] = (fi == kV4NoId) ? kV4NanBits : fb;
    }
}

// --- Exact top-16 ----------------------------------------------------------
// A wave keeps its 16 best (value, id) pairs distributed over lanes (slot = lane & 15, lanes 16..31 mirror 0..15).
// `wv / wi / ws` = the current worst entry (wave-uniform).

__device__ __forceinline__ void v4_top_worst(uint32_t lv, uint32_t li, uint32_t& wv, uint32_t& wi, uint32_t& ws) {
    uint32_t v = lv, i = li, s = threadIdx.x & 15u;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        const uint32_t ov = static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), off));
        const uint32_t oi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(i), off));
        const uint32_t os = static_cast<uint32_t>(__shfl_xor(static_cast<int>(s), off));
        bool other_worse;
        if (oi == kV4NoId || i == kV4NoId) {
            other_worse = (oi == kV4NoId) && (i != kV4NoId || os < s);
        } else {
            other_worse = ink_argmax_better(__uint_as_float(v), i, __uint_as_float(ov), oi);
        }
        if (other_worse) {
            v = ov;
            i = oi;
            s = os;
        }
    }
    wv = v;
    wi = i;
    ws = s;
}

// Wave-collective: offer one candidate per lane (`id == kV4NoId` or NaN = none).
__device__ __forceinline__ void v4_top_insert(uint32_t x, uint32_t xi, uint32_t& lv, uint32_t& li, uint32_t& wv,
                                              uint32_t& wi, uint32_t& ws) {
    uint32_t mask = static_cast<uint32_t>(
        __ballot(ink_argmax_better(__uint_as_float(x), xi, __uint_as_float(wv), wi) ? 1 : 0));
    while (mask != 0u) {
        const int      k  = __ffs(static_cast<int>(mask)) - 1;
        const uint32_t cv = static_cast<uint32_t>(__shfl(static_cast<int>(x), k));
        const uint32_t ci = static_cast<uint32_t>(__shfl(static_cast<int>(xi), k));
        if (ink_argmax_better(__uint_as_float(cv), ci, __uint_as_float(wv), wi)) {
            if ((threadIdx.x & 15u) == ws) {
                lv = cv;
                li = ci;
            }
            v4_top_worst(lv, li, wv, wi, ws);
        }
        mask &= mask - 1u;
    }
}

struct V4TopArgs {
    const float*    vals;      // [m * stride + pos * 16 + n]
    const uint32_t* list;      // tile ids by list position
    const uint32_t* count;     // list length (unused when per_token != 0)
    const float*    m_scal;
    uint32_t*       thr_bits;  // thr mode (out_ids == nullptr)
    uint32_t*       count_rst; // thr mode: zero the survivor counter
    int32_t*        out_ids;
    float*          out_vals;
    uint64_t        stride;
    uint32_t        V_search;
    uint32_t        per_token;  // != 0: token m owns list positions [m * per_token, (m + 1) * per_token)
};

__global__ __launch_bounds__(256, 2)
void k_fitq2_hs_v4_top16(const V4TopArgs a) {
    __shared__ uint32_t s_v[8][16];
    __shared__ uint32_t s_i[8][16];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t pos0 = (a.per_token != 0u) ? m * a.per_token : 0u;
    const uint32_t npos = v4_uniform((a.per_token != 0u) ? a.per_token : a.count[0]);
    const float*   vm   = a.vals + static_cast<uint64_t>(m) * a.stride;

    uint32_t lv = kV4NanBits, li = kV4NoId;
    uint32_t wv = kV4NanBits, wi = kV4NoId, ws = 0u;

    for (uint32_t e = 0u; e < npos * 16u; e += 256u) {
        const uint32_t i = e + tid;
        uint32_t       x = kV4NanBits, xi = kV4NoId;
        if (i < npos * 16u) {
            const uint32_t pos = pos0 + (i >> 4);
            const uint32_t ti  = a.list[pos];
            if (ti < ((a.V_search + 15u) >> 4)) {
                const uint32_t r = (ti << 4) + (i & 15u);
                if (r < a.V_search) {
                    x  = __float_as_uint(vm[static_cast<uint64_t>(pos) * 16u + (i & 15u)]);
                    xi = r;
                }
            }
        }
        v4_top_insert(x, xi, lv, li, wv, wi, ws);
    }

    if (lane < 16u) {
        s_v[wave][lane] = lv;
        s_i[wave][lane] = li;
    }
    lds_barrier();
    if (wave != 0u) return;

    // Wave 0 folds waves 1..7 into its own list.
    for (uint32_t h = 0u; h < 4u; ++h) {
        uint32_t x = kV4NanBits, xi = kV4NoId;
        const uint32_t w = h * 2u + (lane >> 4);
        if (w != 0u) {
            x  = s_v[w][lane & 15u];
            xi = s_i[w][lane & 15u];
        }
        v4_top_insert(x, xi, lv, li, wv, wi, ws);
    }

    if (a.out_ids == nullptr) {
        // 16th best of >= 16 distinct rows is a sound pruning threshold; fewer than 16 -> NaN (keep everything).
        if (lane == 0u) {
            const bool usable = (a.m_scal[m] != 0.0f) && (wi != kV4NoId) && ink_isfinite(__uint_as_float(wv));
            a.thr_bits[m] = usable ? wv : kV4NanBits;
            if (m == 0u) a.count_rst[1] = 0u;
        }
        return;
    }

    uint32_t v = (lane < 16u) ? lv : kV4NanBits;
    uint32_t i = (lane < 16u) ? li : kV4NoId;
    for (uint32_t it = 0u; it < 16u; ++it) {
        uint32_t bb = v, bi = i;
        v4_lane_argmax(bb, bi, 16);
        bb = static_cast<uint32_t>(__shfl(static_cast<int>(bb), 0));
        bi = static_cast<uint32_t>(__shfl(static_cast<int>(bi), 0));
        if (lane == 0u) {
            a.out_ids[m * 16u + it]  = (bi == kV4NoId) ? 0 : static_cast<int32_t>(bi);
            a.out_vals[m * 16u + it] = (bi == kV4NoId) ? -3.0e38f : __uint_as_float(bb);
        }
        if (bi != kV4NoId && i == bi) {
            v = kV4NanBits;
            i = kV4NoId;
        }
    }
}

struct V4P2PArgs {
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
void k_fitq2_hs_v4_p2p_thr(const V4P2PArgs a) {
    const uint32_t lane = threadIdx.x;
    const uint32_t mc   = a.mc;

    const uint32_t bb        = (lane < mc) ? a.thr_bits[lane] : kV4NanBits;
    const bool     local_ok  = (lane < mc) && ink_isfinite(__uint_as_float(bb));
    const uint32_t send_bits = local_ok ? bb : kV4NanBits;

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
        const uint64_t limit = (a.spin_limit != 0ull) ? a.spin_limit : kV4P2PSpin;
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
void k_fitq2_hs_v4_compact(const float* __restrict__ umax,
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
// 6. Single-pass WMMA lm_head (`[M, N]` F32, `rot_out == 1`)
// ============================================================================

struct V4HeadArgs {
    const int8_t* a_i8;
    const float*  scale_blk;
    const float*  wsuma;
    const void*   w;
    const float*  s_row;
    float*        y;
    float         eff_unit;
    float         centre;
    uint32_t      M, N, K, num_blks, tiles_per_blk, ld;
};

// One 16-row vocab tile per wave. LDS: MT=8 ~16.5 KiB (256 threads), MT=16 ~33 KiB (512 threads).
template <int CT, bool IS_PLAIN8, int MT>
__global__ __launch_bounds__(MT == 8 ? 256 : 512)
void k_fitq2_lm_head_f32_wmma(const V4HeadArgs g) {
    __shared__ uint2 s_a[kFitq2HsV4MaxK / 16u][MT][2];
    __shared__ float s_sc[MT][64];
    __shared__ float s_ws[MT];

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t n     = lane & 15u;
    const uint32_t kh    = lane >> 4;
    const uint32_t K     = g.K;
    const uint32_t ntile = K >> 4;  // even

    for (uint32_t i = tid; i < ntile * MT * 2u; i += blockDim.x) {
        const uint32_t h  = i & 1u;
        const uint32_t m  = (i >> 1) % MT;
        const uint32_t tj = (i >> 1) / MT;
        uint2 v = make_uint2(0u, 0u);
        if (m < g.M) v = *reinterpret_cast<const uint2*>(g.a_i8 + static_cast<uint64_t>(m) * K + tj * 16u + h * 8u);
        s_a[tj][m][h] = v;
    }
    for (uint32_t i = tid; i < static_cast<uint32_t>(MT) * g.num_blks; i += blockDim.x) {
        const uint32_t m = i / g.num_blks;
        const uint32_t b = i % g.num_blks;
        s_sc[m][b] = (m < g.M) ? g.scale_blk[static_cast<uint64_t>(m) * g.num_blks + b] : 0.0f;
    }
    if (tid < static_cast<uint32_t>(MT)) s_ws[tid] = (tid < g.M) ? g.wsuma[tid] : 0.0f;
    lds_barrier();

    const uint32_t ti = v4_uniform(blockIdx.x * (blockDim.x >> 5) + (tid >> 5));
    const uint32_t r  = (ti << 4) + n;
    if ((ti << 4) >= g.N) return;  // wave-uniform
    const bool r_ok = r < g.N;

    [[maybe_unused]] Fitq2TileLaneMap<CT> lmap{};
    if constexpr (!IS_PLAIN8) lmap = make_fitq2_tile_lane_map<CT>(lane);
    const uint32_t nt_n = g.N >> 4;

    auto fetch = [&](uint32_t tj) -> uint2 {
        if constexpr (IS_PLAIN8) {
            return r_ok ? v4_ld_u2_nt(reinterpret_cast<const uint2*>(
                              static_cast<const uint8_t*>(g.w) + static_cast<uint64_t>(r) * K + tj * 16u + kh * 8u))
                        : make_uint2(0u, 0u);
        } else {
            return fetch_tile2_16x16_regs_nt<CT>(
                tile2_ptr_input_major<CT>(static_cast<const uint32_t*>(g.w), nt_n, ti, tj), lane);
        }
    };

    float acc[8];
    v8i32 sd = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    uint2 pf0 = fetch(0u);
    uint2 pf1 = fetch(1u);
    auto step = [&](uint2& pf, uint32_t tj) {
        const uint2 cur = pf;
        if (tj + 2u < ntile) pf = fetch(tj + 2u);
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
    };
    for (uint32_t tj = 0u; tj < ntile; tj += 2u) {
        step(pf0, tj);
        step(pf1, tj + 1u);
    }

    if (r_ok) {
        const float sr_u = g.s_row[r] * g.eff_unit;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t m = kh * 8u + j;
            if (m < g.M) g.y[static_cast<uint64_t>(m) * g.ld + r] = sr_u * (acc[j] - g.centre * s_ws[m]);
        }
    }
}

// ============================================================================
// 7. Host launch helpers
// ============================================================================

constexpr uint32_t v4_scan_blocks(uint32_t M) noexcept { return (M <= 8u) ? 96u : 64u; }  // 1536 / 1024 waves

uint32_t v4_screen_blocks(uint32_t V_search) noexcept {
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

// Calls `fn.template operator()<CT, IS_PLAIN8>()` for the runtime storage kind / code.
template <typename Fn>
void v4_dispatch_code(FitqStorageKind kind, Fitq2CodeType code, Fn&& fn) {
    if (kind == FitqStorageKind::Plain8) {
        fn.template operator()<0, true>();
        return;
    }
    switch (static_cast<uint8_t>(code)) {
        case 0u:  fn.template operator()<0, false>(); break;
        case 1u:  fn.template operator()<1, false>(); break;
        case 2u:  fn.template operator()<2, false>(); break;
        case 3u:  fn.template operator()<3, false>(); break;
        case 4u:  fn.template operator()<4, false>(); break;
        case 5u:  fn.template operator()<5, false>(); break;
        case 6u:  fn.template operator()<6, false>(); break;
        case 7u:  fn.template operator()<7, false>(); break;
        case 8u:  fn.template operator()<8, false>(); break;
        case 9u:  fn.template operator()<9, false>(); break;
        case 10u: fn.template operator()<10, false>(); break;
        case 11u: fn.template operator()<11, false>(); break;
        case 12u: fn.template operator()<12, false>(); break;
        case 13u: fn.template operator()<13, false>(); break;
        default:  fn.template operator()<14, false>(); break;  // callers reject unknown codes
    }
}

template <bool kAll>
void v4_launch_scan(hipStream_t s, FitqStorageKind kind, Fitq2CodeType code, const V4ScanArgs& g) {
    v4_dispatch_code(kind, code, [&]<int CT, bool P8>() {
        const uint32_t nb = v4_scan_blocks(g.M);
        if (g.M <= 8u) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_v4_scan<CT, P8, 8, kAll>), dim3(nb), dim3(512), 0, s, g);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_v4_scan<CT, P8, 16, kAll>), dim3(nb), dim3(512), 0, s, g);
        }
    });
}

template <bool kTop16>
void v4_run(void* stream, const void* a_i8, const void* scale_blk_f32, const void* wsuma_f32, const void* w_payload,
            const void* s_row_f32, FitqStorageKind kind, Fitq2CodeType code, float unit, uint32_t a8_block_size,
            const void* q4, const void* gs, const void* beta, void* ws_dev, void* out_ids_i32, void* out_vals_f32,
            uint32_t M, uint32_t V_search, uint32_t V_stride, uint32_t K, const FitqHsP2PSeed* p2p_seed) {
    const bool        p8       = (kind == FitqStorageKind::Plain8);
    const uint32_t    b_a8     = fitq2_eff_a8_block(K, a8_block_size);
    const uint32_t    num_blks = K / b_a8;
    const uint32_t    nt       = (V_search + 15u) >> 4;
    const auto        L        = fitq2_hs_v4_ws_layout(V_stride);
    auto*             base     = static_cast<uint8_t*>(ws_dev);
    auto              fp       = [base](uint64_t off) { return reinterpret_cast<float*>(base + off); };
    auto              up       = [base](uint64_t off) { return reinterpret_cast<uint32_t*>(base + off); };
    auto*             gsum     = reinterpret_cast<int32_t*>(base + L.a_gsum);
    hipStream_t       s        = static_cast<hipStream_t>(stream);

    const bool p2p_on = (p2p_seed != nullptr) && p2p_seed->valid() &&
                        (fitq_hs_p2p_seed_p30_active() || fitq_df_argmax_p31_scope_active());

    for (uint32_t m0 = 0u; m0 < M; m0 += kV4Rows) {
        const uint32_t mc = ((M - m0) < kV4Rows) ? (M - m0) : kV4Rows;

        V4ScanArgs g{};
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

        hipLaunchKernelGGL(k_fitq2_hs_v4_prep, dim3(mc), dim3(256), 0, s, g.a_i8, g.scale_blk, g.wsuma, gsum,
                           fp(L.a_seg), fp(L.m_scal), K, num_blks, b_a8 >> 5);

        const uint32_t nb = v4_screen_blocks(V_search);
        V4ScreenArgs   a{};
        a.a_i8      = g.a_i8;
        a.scale_blk = g.scale_blk;
        a.q4        = static_cast<const uint4*>(q4);
        a.gs16      = static_cast<const uint16_t*>(gs);
        a.beta16    = static_cast<const uint16_t*>(beta);
        a.s_row     = g.s_row;
        a.a_gsum    = gsum;
        a.a_seg     = fp(L.a_seg);
        a.m_scal    = fp(L.m_scal);
        a.umax      = fp(L.umax);
        a.blk_val   = up(L.blk_val);
        a.blk_id    = up(L.blk_id);
        a.eff_unit  = g.eff_unit;
        a.centre    = g.centre;
        a.V = V_search; a.nt = nt; a.K = K; a.G = K >> 5; a.Mact = mc; a.num_blks = num_blks; a.gpb = b_a8 >> 5;
        hipLaunchKernelGGL(k_fitq2_hs_v4_screen, dim3(nb), dim3(256), 0, s, a);

        constexpr uint32_t kNs = kTop16 ? kFitq2HsV4TopSeedTiles : kFitq2HsV4SeedTiles;
        hipLaunchKernelGGL(k_fitq2_hs_v4_pick_seeds, dim3(mc), dim3(512), 0, s, up(L.blk_val), up(L.blk_id),
                           up(L.seed_list), up(L.count), nb, mc, kNs);

        V4ScanArgs seed = g;
        seed.list       = up(L.seed_list);
        seed.count      = up(L.count);
        seed.all        = fp(L.seed_exact);
        seed.all_stride = kV4SeedStride;
        v4_launch_scan<kTop16>(s, kind, code, seed);

        V4TopArgs t{};
        if constexpr (kTop16) {
            t.vals      = fp(L.seed_exact);
            t.list      = up(L.seed_list);
            t.count     = up(L.count);
            t.m_scal    = fp(L.m_scal);
            t.thr_bits  = up(L.thr_bits);
            t.count_rst = up(L.count);
            t.stride    = kV4SeedStride;
            t.V_search  = V_search;
            t.per_token = kNs;
            hipLaunchKernelGGL(k_fitq2_hs_v4_top16, dim3(mc), dim3(256), 0, s, t);
        } else {
            hipLaunchKernelGGL(k_fitq2_hs_v4_seed_reduce, dim3(mc), dim3(128), 0, s, g.res_bits, g.res_uid,
                               fp(L.m_scal), up(L.seed_bits), up(L.seed_uid), up(L.thr_bits), up(L.count),
                               v4_scan_blocks(mc));
            if (p2p_on && mc <= p2p_seed->max_rows) {
                V4P2PArgs pa{};
                pa.thr_bits       = up(L.thr_bits);
                pa.local_seed_buf = p2p_seed->local_seed_buf;
                pa.peer_seed_buf  = p2p_seed->peer_seed_buf;
                pa.local_flag     = p2p_seed->local_flag;
                pa.peer_flag      = p2p_seed->peer_flag;
                pa.seq_dev        = p2p_seed->seq_dev;
                pa.spin_limit     = p2p_seed->spin_limit;
                pa.max_rows       = p2p_seed->max_rows;
                pa.mc             = mc;
                hipLaunchKernelGGL(k_fitq2_hs_v4_p2p_thr, dim3(1), dim3(32), 0, s, pa);
            }
        }

        const uint32_t cx = avoid_2048_wave_stall((nt + 255u) / 256u, 1u, 256u);
        hipLaunchKernelGGL(k_fitq2_hs_v4_compact, dim3(cx), dim3(256), 0, s, fp(L.umax), up(L.thr_bits), up(L.list),
                           up(L.count), nt, mc);

        V4ScanArgs main_scan = g;
        main_scan.list       = up(L.list);
        main_scan.count      = up(L.count) + 1;
        main_scan.all        = fp(L.exact);  // overlays umax / blk_*: all consumed above
        main_scan.all_stride = static_cast<uint64_t>((V_stride + 15u) >> 4) * 16u;
        v4_launch_scan<kTop16>(s, kind, code, main_scan);

        if constexpr (kTop16) {
            t.vals      = fp(L.exact);
            t.list      = up(L.list);
            t.count     = up(L.count) + 1;
            t.thr_bits  = nullptr;
            t.count_rst = nullptr;
            t.out_ids   = static_cast<int32_t*>(out_ids_i32) + static_cast<uint64_t>(m0) * 16u;
            t.out_vals  = static_cast<float*>(out_vals_f32) + static_cast<uint64_t>(m0) * 16u;
            t.stride    = main_scan.all_stride;
            t.per_token = 0u;
            hipLaunchKernelGGL(k_fitq2_hs_v4_top16, dim3(mc), dim3(256), 0, s, t);
        } else {
            hipLaunchKernelGGL(k_fitq2_hs_v4_final_reduce, dim3(mc), dim3(128), 0, s, g.res_bits, g.res_uid,
                               up(L.seed_bits), up(L.seed_uid), static_cast<int32_t*>(out_ids_i32) + m0,
                               static_cast<uint32_t*>(out_vals_f32) + m0, v4_scan_blocks(mc));
        }
    }
}

} // namespace

// ============================================================================
// Public host-callable API
// ============================================================================

Fitq2HsV4WsLayout fitq2_hs_v4_ws_layout(uint32_t V_stride) noexcept {
    Fitq2HsV4WsLayout L{};
    const uint64_t nt  = (static_cast<uint64_t>(V_stride) + 15ULL) >> 4;
    uint64_t       off = 0;
    auto take = [&off](uint64_t bytes) {
        const uint64_t o = off;
        off += v4_align256(bytes);
        return o;
    };
    L.a_gsum     = take(uint64_t(kV4Rows) * kV4GMax * 4ULL);
    L.a_seg      = take(uint64_t(kV4Rows) * 8ULL * 4ULL);
    L.m_scal     = take(3ULL * kV4Rows * 4ULL);
    L.seed_list  = take(uint64_t(kV4Rows) * kFitq2HsV4TopSeedTiles * 4ULL);
    L.count      = take(2ULL * 4ULL);
    L.res_bits   = take(uint64_t(kV4Rows) * kFitq2HsV4ResStride * 4ULL);
    L.res_uid    = take(uint64_t(kV4Rows) * kFitq2HsV4ResStride * 4ULL);
    L.seed_bits  = take(uint64_t(kV4Rows) * 4ULL);
    L.seed_uid   = take(uint64_t(kV4Rows) * 4ULL);
    L.thr_bits   = take(uint64_t(kV4Rows) * 4ULL);
    L.seed_exact = take(uint64_t(kV4Rows) * kV4SeedStride * 4ULL);
    L.list       = take(nt * 4ULL);
    const uint64_t shared = off;
    L.umax    = take(uint64_t(kV4Rows) * nt * 4ULL);
    L.blk_val = take(uint64_t(kV4Rows) * kFitq2HsV4SeedCap * 4ULL);
    L.blk_id  = take(uint64_t(kV4Rows) * kFitq2HsV4SeedCap * 4ULL);
    L.exact   = shared;
    const uint64_t exact_end = shared + v4_align256(uint64_t(kV4Rows) * nt * 16ULL * 4ULL);
    L.total   = (exact_end > off) ? exact_end : off;
    return L;
}

uint64_t fitq2_hs_v4_workspace_bytes(uint32_t V_stride) noexcept { return fitq2_hs_v4_ws_layout(V_stride).total; }

bool fitq2_hs_v4_supported(uint32_t M, uint32_t V_search, uint32_t V_stride, uint32_t K, uint32_t a8_block_size,
                           FitqStorageKind kind, Fitq2CodeType code) noexcept {
    // V_stride >= 4096: below that the v1 slab may be smaller than the v4 layout.
    if (M == 0u || V_search == 0u || V_search > V_stride || V_stride < 4096u) return false;
    if (K == 0u || K > kFitq2HsV4MaxK || (K & 255u) != 0u) return false;
    const uint32_t b_a8 = fitq2_eff_a8_block(K, a8_block_size);
    if (b_a8 < 128u || (b_a8 & 127u) != 0u || (K % b_a8) != 0u || K / b_a8 > kFitq2HsV4MaxBlocks) return false;
    if (kind == FitqStorageKind::Plain8) return true;
    return kind == FitqStorageKind::Packed && (V_stride & 15u) == 0u && fitq2_code_spec(code) != nullptr;
}

void fitq2_hs_v4_set_gates_for_test(int screen, int top16, int lm_head) noexcept {
    g_v4_screen.store(screen, std::memory_order_relaxed);
    g_v4_top16.store(top16, std::memory_order_relaxed);
    g_v4_lmh.store(lm_head, std::memory_order_relaxed);
}

bool launch_fitq2_hs_v4_screen(void* stream, const void* a_i8, const void* scale_blk_f32, const void* wsuma_f32,
                               const void* w_payload, const void* s_row_f32, FitqStorageKind kind,
                               Fitq2CodeType code, float unit, uint32_t a8_block_size, const void* q4_data,
                               const void* gscale_u8, const void* beta_f16, void* ws_dev, void* out_ids_i32,
                               void* out_vals_f32, uint32_t M, uint32_t V_search, uint32_t V_stride, uint32_t K,
                               const FitqHsP2PSeed* p2p_seed) {
    if (V_search > V_stride) V_search = V_stride;
    if (!v4_screen_on() || !fitq2_hs_v4_supported(M, V_search, V_stride, K, a8_block_size, kind, code) ||
        q4_data == nullptr || gscale_u8 == nullptr || beta_f16 == nullptr || ws_dev == nullptr) {
        return false;
    }
    v4_run<false>(stream, a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, kind, code, unit, a8_block_size,
                  q4_data, gscale_u8, beta_f16, ws_dev, out_ids_i32, out_vals_f32, M, V_search, V_stride, K, p2p_seed);
    return true;
}

bool launch_fitq2_hs_v4_pipeline(void* stream, const void* a_i8, const void* scale_blk_f32, const void* wsuma_f32,
                                 const void* w_payload, const void* s_row_f32, FitqStorageKind kind,
                                 Fitq2CodeType code, float unit, uint32_t a8_block_size, const void* q4_data,
                                 const void* gscale_u8, const void* beta_f16, void* ws_dev, void* out_ids_i32,
                                 void* out_vals_f32, uint32_t M, uint32_t V_search, uint32_t V_stride, uint32_t K,
                                 const void* /*q2_data*/, const void* /*beta2_f16*/, const FitqHsP2PSeed* p2p_seed) {
    if (M < 2u) return false;
    return launch_fitq2_hs_v4_screen(stream, a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, kind, code, unit,
                                     a8_block_size, q4_data, gscale_u8, beta_f16, ws_dev, out_ids_i32, out_vals_f32, M,
                                     V_search, V_stride, K, p2p_seed);
}

bool launch_fitq2_hs_v4_top16_pipeline(void* stream, const void* a_i8, const void* scale_blk_f32,
                                       const void* wsuma_f32, const void* w_payload, const void* s_row_f32,
                                       FitqStorageKind kind, Fitq2CodeType code, float unit, uint32_t a8_block_size,
                                       const void* q4_data, const void* gscale_u8, const void* beta_f16, void* ws_dev,
                                       void* out_ids_i32, void* out_vals_f32, uint32_t M, uint32_t V_search,
                                       uint32_t V_stride, uint32_t K) {
    if (V_search > V_stride) V_search = V_stride;
    if (!v4_top16_on() || M > kV4Rows ||
        !fitq2_hs_v4_supported(M, V_search, V_stride, K, a8_block_size, kind, code) || q4_data == nullptr ||
        gscale_u8 == nullptr || beta_f16 == nullptr || ws_dev == nullptr) {
        return false;
    }
    v4_run<true>(stream, a_i8, scale_blk_f32, wsuma_f32, w_payload, s_row_f32, kind, code, unit, a8_block_size,
                 q4_data, gscale_u8, beta_f16, ws_dev, out_ids_i32, out_vals_f32, M, V_search, V_stride, K, nullptr);
    return true;
}

bool launch_fitq2_lm_head_f32_wmma(void* stream, const void* a_i8, const void* scale_blk_f32,
                                   const void* weighted_suma_f32, const void* w_payload, const void* s_row_f32,
                                   void* y_out, const Fitq2DenseParams& p) {
    if (!v4_lmh_on() || !p.out_is_f32 || p.rot_out != 1u || p.y_out2 != nullptr) return false;
    if (p.M == 0u || p.M > kV4Rows || p.N <= 8192u) return false;
    if (p.K == 0u || p.K > kFitq2HsV4MaxK || (p.K & 31u) != 0u) return false;
    const uint32_t b_a8 = fitq2_eff_a8_block(p.K, p.a8_block_size);
    if (b_a8 < 16u || (b_a8 & 15u) != 0u || (p.K % b_a8) != 0u || p.K / b_a8 > 64u) return false;
    const bool p8 = (p.kind == FitqStorageKind::Plain8);
    if (!p8 && (p.kind != FitqStorageKind::Packed || fitq2_code_spec(p.code) == nullptr || (p.N & 15u) != 0u)) {
        return false;
    }

    V4HeadArgs g{};
    g.a_i8          = static_cast<const int8_t*>(a_i8);
    g.scale_blk     = static_cast<const float*>(scale_blk_f32);
    g.wsuma         = static_cast<const float*>(weighted_suma_f32);
    g.w             = w_payload;
    g.s_row         = static_cast<const float*>(s_row_f32);
    g.y             = static_cast<float*>(y_out);
    g.eff_unit      = p8 ? 1.0f : p.unit;
    g.centre        = p8 ? 128.0f : fitq2_code_spec(p.code)->centre;
    g.M             = p.M;
    g.N             = p.N;
    g.K             = p.K;
    g.num_blks      = p.K / b_a8;
    g.tiles_per_blk = b_a8 >> 4;
    g.ld            = (p.out_stride > 0u) ? p.out_stride : p.N;

    hipStream_t    s      = static_cast<hipStream_t>(stream);
    const uint32_t ntiles = (p.N + 15u) >> 4;
    v4_dispatch_code(p.kind, p.code, [&]<int CT, bool P8>() {
        if (g.M <= 8u) {
            const uint32_t nb = avoid_2048_wave_stall((ntiles + 7u) / 8u, 1u, 256u);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_lm_head_f32_wmma<CT, P8, 8>), dim3(nb), dim3(256), 0, s, g);
        } else {
            const uint32_t nb = avoid_2048_wave_stall((ntiles + 15u) / 16u, 1u, 512u);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_lm_head_f32_wmma<CT, P8, 16>), dim3(nb), dim3(512), 0, s, g);
        }
    });
    return true;
}

} // namespace magneto::kernels
