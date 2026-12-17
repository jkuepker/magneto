// models/qwen4/kernels/qwen4_dflash_q8.hip — [P21-W4] fused DFlash2 conv kernel projection + dyn_conv -> Q8_0
// (MAGNETO_Q4_DFLASH_FUSE_P21). See `qwen4_dflash_q8.hpp` for the contract and the decomposition.
// [P22] + fused q|k|v projection + q/k RMSNorm + NeoX RoPE + ring KV write (MAGNETO_Q4_DFLASH_FUSE_P22), see
// `qwen4_dflash.hpp` (THIS directory's header, not models/qwen4/src/qwen4_dflash.hpp) and the P22 section at the end of this file.
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`: the file name carries no `_wmma` / `attn_prefill` marker, see
// `cmake/HipR9700.cmake`), exactly like `qwen4_dflash.hip` whose kernels it reproduces bit for bit:
//   * the linear tile = TEXTUAL copy of `k_q4_linear<kW>` (Q4_0) / `k_q8_linear` (Q8_0): same per-lane fragment mapping, same
//     ascending group order per wave (split-K slice `wave * G / kW`), same explicit `fmaf` chain, same wave-ordered LDS sum
//     (`v = red[0]; v += red[w]` for w = 1 .., == ((r0 + r1) + r2) + r3 for 4 waves), same RNE BF16 store (`f32_to_bf16_rne`);
//     the `k_q4_linear_w13` (MAGNETO_Q4_DFLASH_W13) variant has the identical per-output FMA order, so it is matched too;
//   * the conv = TEXTUAL copy of `k_w15_dyn_conv_q8` (branch 0): `b * v + dk * v` (two products + add, no contraction), tap 1
//     only for K_conv >= 2 && t % seq_len > 0, `w15_f32_to_bf16` (core attn_common rounding), amax of the BF16-rounded values
//     (0-seeded fmaxf butterfly over the 4 lanes of a 32-value group), d = amax / 127, inv = d > 0 ? 1 / d : 0, rint + clamp
//     to [-127, 127]; padded rows [T, Mpad) get int8 0 / scale 0.0f;
//   * the dyn values the conv consumes are the BF16 bits the tile just produced (LDS), i.e. exactly what the unfused conv
//     reads back from `dyn` in global memory.
// 100% discrete VRAM, ZERO runtime allocations, LDS-only barriers (`s_wait_dscnt 0; s_barrier`, g_inv = 0), no runtime-indexed
// private arrays (every register array index is a compile-time constant after `#pragma unroll`).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

#include "qwen4_dflash.hpp"  // [P22] models/qwen4/kernels/qwen4_dflash.hpp (same directory; NOT the src/ drafter header)
#include "qwen4_dflash_q8.hpp"

namespace magneto::qwen4 {

namespace {
std::atomic<int>      g_dflash_fuse_p21_override{-1};
std::atomic<uint64_t> g_dflash_fuse_p21_launches{0};
} // namespace

void qwen4_dflash_set_fuse_p21_override_for_test(int mode) {
    g_dflash_fuse_p21_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_dflash_fuse_p21_enabled() noexcept {
    const int ov = g_dflash_fuse_p21_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_DFLASH_FUSE_P21");
        return !(e != nullptr && e[0] == '0');
    }();
    return enabled;
}

uint64_t q4_dflash_fuse_p21_launches_for_test() noexcept {
    return g_dflash_fuse_p21_launches.load(std::memory_order_relaxed);
}

void q4_dflash_reset_fuse_p21_launches_for_test() noexcept { g_dflash_fuse_p21_launches.store(0u, std::memory_order_relaxed); }

// [P25] MAGNETO_Q4_DF_KERN_P25 knob + launch counter (defined in qwen4_dflash.hip, same device library).
bool q4_dflash_kern_p25_enabled() noexcept;
void q4_dflash_kern_p25_bump_launch_for_internal() noexcept;

} // namespace magneto::qwen4

namespace magneto::qwen4::k_dflash_p21 {

namespace {

typedef int32_t v2i32 __attribute__((ext_vector_type(2)));
typedef int32_t v8i32 __attribute__((ext_vector_type(8)));

constexpr uint32_t kGroup  = 32u;
constexpr uint32_t kMTile  = 16u;
constexpr uint32_t kQ8Wave = 4u;  // k_q8_linear: waves per block == K slices (kWavesK)
constexpr uint32_t kUgLin  = 4u;  // k_q8_linear: groups in flight per wave iteration
constexpr uint32_t kSlots  = 2u;  // linear tiles per fused block (tap 0 / tap 1, or two side-1 tiles)

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; }

// gfx1201 2048-wave dispatch stall avoidance (`ROCm/TheRock#8634`), same rule as qwen4_dflash.hip; padding blocks early-exit
// before any barrier.
inline uint32_t pad_gx_avoid_2048_stall(uint32_t gx, uint32_t gy, uint32_t waves_per_wg) noexcept {
    for (;;) {
        const uint32_t waves = gx * gy * waves_per_wg;
        if (waves < 1984u) return gx;
        const uint32_t rem = waves & 2047u;
        if (!(rem <= 64u || rem >= 1984u)) return gx;
        ++gx;
    }
}

inline bool aligned(const void* p, uintptr_t a) noexcept { return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u; }
inline bool overlap(const void* a, uint64_t na, const void* b, uint64_t nb) noexcept {
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
    return pa < pb + nb && pb < pa + na;
}

// LDS-only workgroup barrier (`s_wait_dscnt 0; s_barrier`, g_inv = 0: never flushes the global L0 / L1).
__device__ __forceinline__ void lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Exact int32 `v_wmma_i32_16x16x16_iu8` (both operands SIGNED): c += A[16x16] * B[16x16].
__device__ __forceinline__ v8i32 wmma_i8(uint2 a8, uint2 b8, v8i32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const v2i32 av = {static_cast<int32_t>(a8.x), static_cast<int32_t>(a8.y)};
    const v2i32 bv = {static_cast<int32_t>(b8.x), static_cast<int32_t>(b8.y)};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, c, false);
#else
    (void)a8;
    (void)b8;
    return c;
#endif
}

__device__ __forceinline__ float bf_lo_f(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi_f(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }

// Exact RNE FP32 -> BF16 bits (the unfused linears' output rounding).
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint4 ld_u4(const void* p) { return *reinterpret_cast<const uint4*>(p); }

// ---- Q8_0 linear tile (k_q8_linear) ----------------------------------------------------------------------------------------
__device__ __forceinline__ void accumulate_group(float (&acc)[8], const uint4& av, const uint4& wv, float w_scale,
                                                 const float4& s_lo, const float4& s_hi) {
    v8i32 t = {0, 0, 0, 0, 0, 0, 0, 0};
    t       = wmma_i8(make_uint2(av.x, av.y), make_uint2(wv.x, wv.y), t);
    t       = wmma_i8(make_uint2(av.z, av.w), make_uint2(wv.z, wv.w), t);
    acc[0]  = fmaf(static_cast<float>(t[0]), w_scale * s_lo.x, acc[0]);
    acc[1]  = fmaf(static_cast<float>(t[1]), w_scale * s_lo.y, acc[1]);
    acc[2]  = fmaf(static_cast<float>(t[2]), w_scale * s_lo.z, acc[2]);
    acc[3]  = fmaf(static_cast<float>(t[3]), w_scale * s_lo.w, acc[3]);
    acc[4]  = fmaf(static_cast<float>(t[4]), w_scale * s_hi.x, acc[4]);
    acc[5]  = fmaf(static_cast<float>(t[5]), w_scale * s_hi.y, acc[5]);
    acc[6]  = fmaf(static_cast<float>(t[6]), w_scale * s_hi.z, acc[6]);
    acc[7]  = fmaf(static_cast<float>(t[7]), w_scale * s_hi.w, acc[7]);
}

__device__ __forceinline__ float ld_w_scale(const uint16_t* p) { return __half2float(__ushort_as_half(*p)); }

// Wave `wl` (of 4) of output tile (nt, mt): its partial sums into `red_w` ([m_local * 16 + n_local], like k_q8_linear).
__device__ __forceinline__ void q8_tile_partial(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                const int8_t* __restrict__ w8, const uint16_t* __restrict__ ws, uint32_t nt,
                                                uint32_t mt, uint32_t wl, uint32_t lane, uint32_t K, float* red_w) {
    const uint32_t fr = lane & 15u;
    const uint32_t h  = lane >> 4u;
    const uint32_t G  = K / kGroup;
    const uint32_t GW = G / kQ8Wave;
    const uint32_t g0 = wl * GW;

    const int8_t*   wrow = w8 + (static_cast<uint64_t>(nt) * 16u + fr) * K + h * 16u;
    const int8_t*   arow = a8 + (static_cast<uint64_t>(mt) * 16u + fr) * K + h * 16u;
    const uint16_t* wsr  = ws + (static_cast<uint64_t>(nt) * 16u + fr) * G;
    const float*    asb  = as_t + static_cast<uint64_t>(mt) * G * kMTile + h * 8u;

    float acc[8];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) acc[j] = 0.0f;

    for (uint32_t g = g0; g < g0 + GW; g += kUgLin) {
        uint4  wv[kUgLin], av[kUgLin];
        float4 sl[kUgLin], sh[kUgLin];
        float  sw[kUgLin];
#pragma unroll
        for (uint32_t u = 0; u < kUgLin; ++u) {
            const uint64_t off = static_cast<uint64_t>(g + u) * kGroup;
            wv[u]              = ld_u4(wrow + off);
            av[u]              = ld_u4(arow + off);
            const float4* sp   = reinterpret_cast<const float4*>(asb + static_cast<uint64_t>(g + u) * kMTile);
            sl[u]              = sp[0];
            sh[u]              = sp[1];
            sw[u]              = ld_w_scale(wsr + g + u);
        }
#pragma unroll
        for (uint32_t u = 0; u < kUgLin; ++u) accumulate_group(acc, av[u], wv[u], sw[u], sl[u], sh[u]);
    }
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) red_w[(h * 8u + j) * 16u + fr] = acc[j];
}

// ---- Q4_0 linear tile (k_q4_linear<kW>) -------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t q4_nib_to_s8(uint32_t u) { return (u + 0x78787878u) ^ 0x80808080u; }

struct Q4Tile {
    const uint4* w;  // uint4 index 4 sb + 2 p + h
    const uint4* s;  // uint4 index 2 g + h  (scales of rows 8 h .. 8 h + 7 of group g)
};
__device__ __forceinline__ Q4Tile q4_tile(const uint8_t* w4, const uint16_t* ws, uint64_t tile_row0, uint32_t fr,
                                          uint32_t h, uint32_t K, uint32_t G) {
    Q4Tile t;
    t.w = reinterpret_cast<const uint4*>(w4 + (tile_row0 + fr) * (K / 2u)) + h;
    t.s = reinterpret_cast<const uint4*>(ws + tile_row0 * G) + h;
    return t;
}

struct Q4Stage {
    uint4 w[2];
    uint4 s[4];
};
__device__ __forceinline__ void q4_load_stage(Q4Stage& st, const Q4Tile& t, uint32_t sb) {
    st.w[0] = t.w[sb * 4u];
    st.w[1] = t.w[sb * 4u + 2u];
#pragma unroll
    for (uint32_t gl = 0; gl < 4u; ++gl) st.s[gl] = t.s[(sb * 4u + gl) * 2u];
}

__device__ __forceinline__ void q4_group_fma(float (&acc)[8], uint32_t wx, uint32_t wy, const uint4& av, const uint4& sc,
                                             float sa) {
    constexpr uint32_t kM  = 0x0F0F0F0Fu;
    const uint2        blo = make_uint2(q4_nib_to_s8(wx & kM), q4_nib_to_s8(wy & kM));                // k 16h + 0..7
    const uint2        bhi = make_uint2(q4_nib_to_s8((wx >> 4) & kM), q4_nib_to_s8((wy >> 4) & kM));  // k 16h + 8..15
    v8i32 t = {0, 0, 0, 0, 0, 0, 0, 0};
    t       = wmma_i8(blo, make_uint2(av.x, av.y), t);
    t       = wmma_i8(bhi, make_uint2(av.z, av.w), t);
    const uint32_t sw[4] = {sc.x, sc.y, sc.z, sc.w};
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t hb = (j & 1u) ? (sw[j >> 1] >> 16) : (sw[j >> 1] & 0xFFFFu);
        const float    w  = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
        acc[j]            = fmaf(static_cast<float>(t[j]), w * sa, acc[j]);
    }
}

__device__ __forceinline__ void q4_superblock_fma(float (&acc)[8], const Q4Stage& st, const uint4 (&av)[4],
                                                  const float (&sa)[4]) {
    q4_group_fma(acc, st.w[0].x, st.w[0].y, av[0], st.s[0], sa[0]);
    q4_group_fma(acc, st.w[0].z, st.w[0].w, av[1], st.s[1], sa[1]);
    q4_group_fma(acc, st.w[1].x, st.w[1].y, av[2], st.s[2], sa[2]);
    q4_group_fma(acc, st.w[1].z, st.w[1].w, av[3], st.s[3], sa[3]);
}

__device__ __forceinline__ void q4_load_act(uint4 (&av)[4], float (&sa)[4], const uint4* aq, const float* asr, bool a_ok,
                                            uint32_t sb) {
#pragma unroll
    for (uint32_t gl = 0; gl < 4u; ++gl) {
        const uint32_t g = sb * 4u + gl;
        av[gl] = a_ok ? aq[g * 2u] : make_uint4(0u, 0u, 0u, 0u);
        sa[gl] = a_ok ? asr[g * kMTile] : 0.0f;
    }
}

// Wave `wl` (of kW) of output tile (nt, mt): its partial sums into `red_w` ([n_local * 16 + m_local], like k_q4_linear).
template <uint32_t kW>
__device__ __forceinline__ void q4_tile_partial(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws, uint32_t nt,
                                                uint32_t mt, uint32_t wl, uint32_t lane, uint32_t M, uint32_t K,
                                                float* red_w) {
    const uint32_t fr   = lane & 15u;
    const uint32_t h    = lane >> 4u;
    const uint32_t G    = K / kGroup;
    const uint32_t nsb  = (G / kW) >> 2;  // superblocks per wave
    const uint32_t sb0  = wl * nsb;
    const bool     a_ok = (mt * 16u + fr) < M;

    const Q4Tile tw  = q4_tile(w4, ws, static_cast<uint64_t>(nt) * 16u, fr, h, K, G);
    const uint4* aq  = reinterpret_cast<const uint4*>(a8 + (static_cast<uint64_t>(mt) * 16u + fr) * K) + h;
    const float* asr = as_t + static_cast<uint64_t>(mt) * G * kMTile + fr;

    float acc[8];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) acc[j] = 0.0f;

    Q4Stage cur{};
    if (nsb != 0u) q4_load_stage(cur, tw, sb0);
    for (uint32_t i = 0; i < nsb; ++i) {
        Q4Stage nxt{};
        if (i + 1u < nsb) q4_load_stage(nxt, tw, sb0 + i + 1u);
        uint4 av[4];
        float sa[4];
        q4_load_act(av, sa, aq, asr, a_ok, sb0 + i);
        q4_superblock_fma(acc, cur, av, sa);
        cur = nxt;
    }
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) red_w[(h * 8u + j) * 16u + fr] = acc[j];
}

// [P25] 2-group-pair software-pipelined Q4_0 tile (weights + scales + activations prefetched one pair ahead;
// exact same ascending group FMA order as q4_tile_partial<kW> -> 0-bit-diff).
struct Q4PairStageP25 {
    uint4 w;
    uint4 s[2];
    uint4 a[2];
    float sa[2];
};

__device__ __forceinline__ void q4_load_pair_p25(Q4PairStageP25& st, const Q4Tile& tw, const uint4* aq, const float* asr,
                                                 bool a_ok, uint32_t p) {
    st.w     = tw.w[p * 2u];
    st.s[0]  = tw.s[p * 4u];
    st.s[1]  = tw.s[p * 4u + 2u];
    st.a[0]  = a_ok ? aq[p * 4u] : make_uint4(0u, 0u, 0u, 0u);
    st.a[1]  = a_ok ? aq[p * 4u + 2u] : make_uint4(0u, 0u, 0u, 0u);
    st.sa[0] = a_ok ? asr[(p * 2u) * kMTile] : 0.0f;
    st.sa[1] = a_ok ? asr[(p * 2u + 1u) * kMTile] : 0.0f;
}

template <uint32_t kW>
__device__ __forceinline__ void q4_tile_partial_p25(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                    const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws,
                                                    uint32_t nt, uint32_t mt, uint32_t wl, uint32_t lane, uint32_t M,
                                                    uint32_t K, float* red_w) {
    const uint32_t fr    = lane & 15u;
    const uint32_t h     = lane >> 4u;
    const uint32_t G     = K / kGroup;
    const uint32_t npair = (G / kW) >> 1;
    const uint32_t p0    = wl * npair;
    const bool     a_ok  = (mt * 16u + fr) < M;

    const Q4Tile tw  = q4_tile(w4, ws, static_cast<uint64_t>(nt) * 16u, fr, h, K, G);
    const uint4* aq  = reinterpret_cast<const uint4*>(a8 + (static_cast<uint64_t>(mt) * 16u + fr) * K) + h;
    const float* asr = as_t + static_cast<uint64_t>(mt) * G * kMTile + fr;

    float acc[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    Q4PairStageP25 cur{};
    if (npair != 0u) q4_load_pair_p25(cur, tw, aq, asr, a_ok, p0);
    for (uint32_t i = 0u; i < npair; ++i) {
        const uint32_t p = p0 + i;
        Q4PairStageP25 nxt{};
        if (i + 1u < npair) q4_load_pair_p25(nxt, tw, aq, asr, a_ok, p + 1u);
        q4_group_fma(acc, cur.w.x, cur.w.y, cur.a[0], cur.s[0], cur.sa[0]);
        q4_group_fma(acc, cur.w.z, cur.w.w, cur.a[1], cur.s[1], cur.sa[1]);
        cur = nxt;
    }
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) red_w[(h * 8u + j) * 16u + fr] = acc[j];
}

// ---- W15 dyn_conv helpers (k_w15_dyn_conv_q8) -------------------------------------------------------------------------------
__device__ __forceinline__ float w15_bf16_to_f32(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

// core `f32_to_bf16` (attn_common.cuh) verbatim.
__device__ __forceinline__ uint16_t w15_f32_to_bf16(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        if ((bits & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
        return static_cast<uint16_t>(bits >> 16);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x00007FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ uint32_t w15_pack_bf16x2(float lo, float hi) {
    return static_cast<uint32_t>(w15_f32_to_bf16(lo)) | (static_cast<uint32_t>(w15_f32_to_bf16(hi)) << 16);
}

__device__ __forceinline__ uint32_t w15_q8_byte(float f, float inv) {
    int q = __float2int_rn(f * inv);
    q     = q > 127 ? 127 : (q < -127 ? -127 : q);
    return static_cast<uint32_t>(q) & 0xFFu;
}

// =============================================================================================================================
// Fused kernel. grid = (n_conv + n_side1 (+ stall padding), Mpad / 16), block = kSlots * kW waves.
//   block x <  n_conv : slot s computes side-0 tile (tap s) s * G / 16 + x (s < K_conv), then the conv of channels [256 x, +256)
//   block x >= n_conv : slot s computes side-1 tile K_conv * G / 16 + 2 (x - n_conv) + s (when < N / 16)
// kQ8: the k_q8_linear flavour (kW must be 4); else the k_q4_linear<kW> flavour.
// =============================================================================================================================
template <uint32_t kW, bool kQ8, bool kP25 = false>
__global__ __launch_bounds__(kSlots * kW * 32u) void k_p21_kp_dyn_conv_q8(
    const int8_t* __restrict__ a8, const float* __restrict__ as_t, const uint8_t* __restrict__ w, const uint16_t* __restrict__ ws,
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ base_k, uint16_t* __restrict__ dyn_out,
    uint16_t* __restrict__ c_out, int8_t* __restrict__ a8_out, float* __restrict__ as_out, uint32_t T, uint32_t H, uint32_t G,
    uint32_t K_conv, uint32_t seq_len, uint32_t n_conv, uint32_t n_blocks) {
    constexpr uint32_t kThreads = kSlots * kW * 32u;
    const uint32_t     bx       = blockIdx.x;
    if (bx >= n_blocks) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t mt   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t slot = wave / kW;
    const uint32_t wl   = wave - slot * kW;
    const uint32_t K    = H;
    const uint32_t N    = 2u * K_conv * G;
    const uint32_t NT   = N / 16u;
    const bool     conv = bx < n_conv;

    __shared__ float    red[kSlots][kW][256];
    __shared__ uint16_t s_dk[kSlots][16][16];  // conv blocks: BF16 dyn of tap s, [m_local][group_local]

    // Output tile of slot `s` of this block (block-uniform); kNoTile when the slot has none (K_conv == 1 / odd side-1 count).
    constexpr uint32_t kNoTile = 0xFFFFFFFFu;
    const uint32_t     nt_s0   = conv ? bx : ((K_conv * G) / 16u + 2u * (bx - n_conv));
    const uint32_t     nt_s1   = conv ? ((K_conv >= 2u) ? (G / 16u + bx) : kNoTile)
                                      : ((nt_s0 + 1u < NT) ? nt_s0 + 1u : kNoTile);

    const uint32_t my_nt = slot == 0u ? nt_s0 : nt_s1;
    if (my_nt != kNoTile) {  // wave-uniform
        if constexpr (kQ8) {
            q8_tile_partial(a8, as_t, reinterpret_cast<const int8_t*>(w), ws, my_nt, mt, wl, lane, K, &red[slot][wl][0]);
        } else if constexpr (kP25) {
            q4_tile_partial_p25<kW>(a8, as_t, w, ws, my_nt, mt, wl, lane, T, K, &red[slot][wl][0]);
        } else {
            q4_tile_partial<kW>(a8, as_t, w, ws, my_nt, mt, wl, lane, T, K, &red[slot][wl][0]);
        }
    }
    lds_barrier();

    // wave-ordered reduction of both slots' 16 x 16 tiles (consecutive threads -> consecutive output columns)
    for (uint32_t idx = tid; idx < kSlots * 256u; idx += kThreads) {
        const uint32_t s  = idx >> 8u;
        const uint32_t i  = idx & 255u;
        const uint32_t nt = s == 0u ? nt_s0 : nt_s1;
        if (nt == kNoTile) continue;
        const uint32_t m_l = i >> 4u, n_l = i & 15u;
        const uint32_t row = mt * 16u + m_l;
        if constexpr (kP25) {
            if (row >= T) continue;  // padded rows are never written to dyn_out and never read from s_dk
        }
        const uint32_t ri  = kQ8 ? (m_l * 16u + n_l) : (n_l * 16u + m_l);
        float          v   = red[s][0][ri];
#pragma unroll
        for (uint32_t wv = 1; wv < kW; ++wv) v += red[s][wv][ri];
        const uint16_t bf  = f32_to_bf16_rne(v);
        if (row < T) dyn_out[static_cast<uint64_t>(row) * N + static_cast<uint64_t>(nt) * 16u + n_l] = bf;
        if (conv) s_dk[s][m_l][n_l] = bf;
    }
    if (!conv) return;  // block-uniform: side-1 blocks are done
    lds_barrier();

    // ---- dyn_conv (branch 0) -> c_out + Q8_0, channels [256 bx, +256) of rows [16 mt, +16): 512 items of 8 channels ----
    // One wave = 32 consecutive items = one row (32 | kThreads), so `t >= T` is wave-uniform and the 4-lane quantization group
    // (32 channels) is 4 consecutive lanes, exactly like k_w15_dyn_conv_q8's 64-thread blocks.
    const uint32_t G32 = H / kGroup;
    for (uint32_t it = tid; it < 16u * 32u; it += kThreads) {
        const uint32_t m_l = it >> 5u;
        const uint32_t q   = it & 31u;
        const uint32_t t   = mt * 16u + m_l;
        const uint32_t c8  = bx * 256u + q * 8u;
        if (t >= T) {  // padded activation row (rows [T, Mpad))
            *reinterpret_cast<uint2*>(a8_out + static_cast<uint64_t>(t) * H + c8) = make_uint2(0u, 0u);
            if ((q & 3u) == 0u) as_out[(static_cast<uint64_t>(t >> 4) * G32 + (c8 >> 5)) * kMTile + (t & 15u)] = 0.0f;
            continue;
        }
        const uint64_t row_off = static_cast<uint64_t>(t) * H + c8;

        const uint4 v0u = *reinterpret_cast<const uint4*>(x + row_off);
        const uint4 b0u = *reinterpret_cast<const uint4*>(base_k + c8);  // branch 0: base_off == 0
        const float dk0 = w15_bf16_to_f32(s_dk[0][m_l][q >> 1u]);        // == dyn[t, g], g = c8 >> 4 = 16 bx + (q >> 1)

        const float4 v0a = make_float4(bf_lo_f(v0u.x), bf_hi_f(v0u.x), bf_lo_f(v0u.y), bf_hi_f(v0u.y));
        const float4 v0b = make_float4(bf_lo_f(v0u.z), bf_hi_f(v0u.z), bf_lo_f(v0u.w), bf_hi_f(v0u.w));
        const float4 b0a = make_float4(bf_lo_f(b0u.x), bf_hi_f(b0u.x), bf_lo_f(b0u.y), bf_hi_f(b0u.y));
        const float4 b0b = make_float4(bf_lo_f(b0u.z), bf_hi_f(b0u.z), bf_lo_f(b0u.w), bf_hi_f(b0u.w));

        float4 acc0 = make_float4(b0a.x * v0a.x + dk0 * v0a.x, b0a.y * v0a.y + dk0 * v0a.y, b0a.z * v0a.z + dk0 * v0a.z,
                                  b0a.w * v0a.w + dk0 * v0a.w);
        float4 acc1 = make_float4(b0b.x * v0b.x + dk0 * v0b.x, b0b.y * v0b.y + dk0 * v0b.y, b0b.z * v0b.z + dk0 * v0b.z,
                                  b0b.w * v0b.w + dk0 * v0b.w);

        const uint32_t t_local = (seq_len > 0u) ? (t % seq_len) : t;
        if (K_conv >= 2u && t_local > 0u) {
            const uint4  v1u = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(t - 1u) * H + c8);
            const uint4  b1u = *reinterpret_cast<const uint4*>(base_k + H + c8);
            const float  dk1 = w15_bf16_to_f32(s_dk[1][m_l][q >> 1u]);  // == dyn[t, G + g]
            const float4 v1a = make_float4(bf_lo_f(v1u.x), bf_hi_f(v1u.x), bf_lo_f(v1u.y), bf_hi_f(v1u.y));
            const float4 v1b = make_float4(bf_lo_f(v1u.z), bf_hi_f(v1u.z), bf_lo_f(v1u.w), bf_hi_f(v1u.w));
            const float4 b1a = make_float4(bf_lo_f(b1u.x), bf_hi_f(b1u.x), bf_lo_f(b1u.y), bf_hi_f(b1u.y));
            const float4 b1b = make_float4(bf_lo_f(b1u.z), bf_hi_f(b1u.z), bf_lo_f(b1u.w), bf_hi_f(b1u.w));
            acc0.x += b1a.x * v1a.x + dk1 * v1a.x; acc0.y += b1a.y * v1a.y + dk1 * v1a.y;
            acc0.z += b1a.z * v1a.z + dk1 * v1a.z; acc0.w += b1a.w * v1a.w + dk1 * v1a.w;
            acc1.x += b1b.x * v1b.x + dk1 * v1b.x; acc1.y += b1b.y * v1b.y + dk1 * v1b.y;
            acc1.z += b1b.z * v1b.z + dk1 * v1b.z; acc1.w += b1b.w * v1b.w + dk1 * v1b.w;
        }

        const uint32_t p0 = w15_pack_bf16x2(acc0.x, acc0.y), p1 = w15_pack_bf16x2(acc0.z, acc0.w);
        const uint32_t p2 = w15_pack_bf16x2(acc1.x, acc1.y), p3 = w15_pack_bf16x2(acc1.z, acc1.w);
        *reinterpret_cast<uint4*>(c_out + row_off) = make_uint4(p0, p1, p2, p3);

        const float r0 = bf_lo_f(p0), r1 = bf_hi_f(p0), r2 = bf_lo_f(p1), r3 = bf_hi_f(p1);
        const float r4 = bf_lo_f(p2), r5 = bf_hi_f(p2), r6 = bf_lo_f(p3), r7 = bf_hi_f(p3);
        float amax = fmaxf(0.0f, fmaxf(fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))),
                                       fmaxf(fmaxf(fabsf(r4), fabsf(r5)), fmaxf(fabsf(r6), fabsf(r7)))));  // 0-seeded
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        const float    d   = amax / 127.0f;
        const float    inv = d > 0.0f ? 1.0f / d : 0.0f;
        const uint32_t q0  = w15_q8_byte(r0, inv) | (w15_q8_byte(r1, inv) << 8) | (w15_q8_byte(r2, inv) << 16) |
                            (w15_q8_byte(r3, inv) << 24);
        const uint32_t q1 = w15_q8_byte(r4, inv) | (w15_q8_byte(r5, inv) << 8) | (w15_q8_byte(r6, inv) << 16) |
                            (w15_q8_byte(r7, inv) << 24);
        *reinterpret_cast<uint2*>(a8_out + static_cast<uint64_t>(t) * H + c8) = make_uint2(q0, q1);
        if ((q & 3u) == 0u) as_out[(static_cast<uint64_t>(t >> 4) * G32 + (c8 >> 5)) * kMTile + (t & 15u)] = d;
    }
}

template <uint32_t kW, bool kQ8, bool kP25 = false>
void launch_fused(hipStream_t s, uint32_t gx, uint32_t gy, const void* a8, const void* as, const void* w, const void* ws,
                  const void* x, const void* base_k, void* dyn_out, void* c_out, void* a8_out, void* as_out, uint32_t T,
                  uint32_t H, uint32_t G, uint32_t K_conv, uint32_t seq_len, uint32_t n_conv, uint32_t n_blocks) {
    hipLaunchKernelGGL((k_p21_kp_dyn_conv_q8<kW, kQ8, kP25>), dim3(gx, gy, 1u), dim3(kSlots * kW * 32u, 1u, 1u), 0, s,
                       static_cast<const int8_t*>(a8), static_cast<const float*>(as), static_cast<const uint8_t*>(w),
                       static_cast<const uint16_t*>(ws), static_cast<const uint16_t*>(x),
                       static_cast<const uint16_t*>(base_k), static_cast<uint16_t*>(dyn_out), static_cast<uint16_t*>(c_out),
                       static_cast<int8_t*>(a8_out), static_cast<float*>(as_out), T, H, G, K_conv, seq_len, n_conv,
                       n_blocks);
}

} // namespace

int32_t launch_dflash_kp_dyn_conv_q8_p21(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w_kp,
                                         const void* w_kp_scales_f16, uint32_t w_bits, const void* x_bf16,
                                         const void* base_k_bf16, void* dyn_out_bf16, void* c_out_bf16, void* a8_out,
                                         void* a_scales_out_f32, uint32_t T, uint32_t H, uint32_t G, uint32_t K_conv,
                                         uint32_t seq_len) {
    if (T == 0u) return 0;
    if (!p21_kp_dyn_conv_supported(T, H, G, K_conv, w_bits) || a8 == nullptr || a_scales_f32 == nullptr || w_kp == nullptr ||
        w_kp_scales_f16 == nullptr || x_bf16 == nullptr || base_k_bf16 == nullptr || dyn_out_bf16 == nullptr ||
        c_out_bf16 == nullptr || a8_out == nullptr || a_scales_out_f32 == nullptr || !aligned(a8, 16u) ||
        !aligned(a8_out, 16u) || !aligned(x_bf16, 16u) || !aligned(base_k_bf16, 16u) || !aligned(c_out_bf16, 16u) ||
        !aligned(w_kp, 16u) || !aligned(w_kp_scales_f16, 16u) || !aligned(a_scales_f32, 16u) ||
        !aligned(a_scales_out_f32, 4u) || !aligned(dyn_out_bf16, 2u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint64_t act = p21_act_bytes(T, H), act_s = p21_act_scale_bytes(T, H);
    const uint32_t N   = p21_kp_rows(G, K_conv);
    // the conv's activation must not overwrite the linear's input activation (other blocks may still read it)
    if (overlap(a8, act, a8_out, act) || overlap(a_scales_f32, act_s, a_scales_out_f32, act_s) ||
        overlap(a8_out, act, x_bf16, uint64_t(T) * H * 2u) || overlap(c_out_bf16, uint64_t(T) * H * 2u, x_bf16, uint64_t(T) * H * 2u) ||
        overlap(dyn_out_bf16, uint64_t(T) * N * 2u, a8, act)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint32_t n_conv   = G / 16u;
    const uint32_t n_side1  = ceil_div_u32((K_conv * G) / 16u, kSlots);
    const uint32_t n_blocks = n_conv + n_side1;
    const uint32_t gy       = ceil_div_u32(T, kMTile);
    const bool     use_p25  = q4_dflash_kern_p25_enabled();
    hipStream_t    s        = static_cast<hipStream_t>(hip_stream);
    if (w_bits == 8u) {
        const uint32_t gx = pad_gx_avoid_2048_stall(n_blocks, gy, kSlots * kQ8Wave);
        if (use_p25) {
            launch_fused<kQ8Wave, true, true>(s, gx, gy, a8, a_scales_f32, w_kp, w_kp_scales_f16, x_bf16, base_k_bf16,
                                              dyn_out_bf16, c_out_bf16, a8_out, a_scales_out_f32, T, H, G, K_conv, seq_len,
                                              n_conv, n_blocks);
        } else {
            launch_fused<kQ8Wave, true, false>(s, gx, gy, a8, a_scales_f32, w_kp, w_kp_scales_f16, x_bf16, base_k_bf16,
                                               dyn_out_bf16, c_out_bf16, a8_out, a_scales_out_f32, T, H, G, K_conv, seq_len,
                                               n_conv, n_blocks);
        }
    } else if (p21_q4_waves(N, H) == 8u) {
        const uint32_t gx = pad_gx_avoid_2048_stall(n_blocks, gy, kSlots * 8u);
        if (use_p25) {
            launch_fused<8u, false, true>(s, gx, gy, a8, a_scales_f32, w_kp, w_kp_scales_f16, x_bf16, base_k_bf16,
                                          dyn_out_bf16, c_out_bf16, a8_out, a_scales_out_f32, T, H, G, K_conv, seq_len,
                                          n_conv, n_blocks);
        } else {
            launch_fused<8u, false, false>(s, gx, gy, a8, a_scales_f32, w_kp, w_kp_scales_f16, x_bf16, base_k_bf16,
                                           dyn_out_bf16, c_out_bf16, a8_out, a_scales_out_f32, T, H, G, K_conv, seq_len,
                                           n_conv, n_blocks);
        }
    } else {
        const uint32_t gx = pad_gx_avoid_2048_stall(n_blocks, gy, kSlots * 4u);
        if (use_p25) {
            launch_fused<4u, false, true>(s, gx, gy, a8, a_scales_f32, w_kp, w_kp_scales_f16, x_bf16, base_k_bf16,
                                          dyn_out_bf16, c_out_bf16, a8_out, a_scales_out_f32, T, H, G, K_conv, seq_len,
                                          n_conv, n_blocks);
        } else {
            launch_fused<4u, false, false>(s, gx, gy, a8, a_scales_f32, w_kp, w_kp_scales_f16, x_bf16, base_k_bf16,
                                           dyn_out_bf16, c_out_bf16, a8_out, a_scales_out_f32, T, H, G, K_conv, seq_len,
                                           n_conv, n_blocks);
        }
    }
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        g_dflash_fuse_p21_launches.fetch_add(1u, std::memory_order_relaxed);
        if (use_p25) q4_dflash_kern_p25_bump_launch_for_internal();
    }
    return static_cast<int32_t>(err);
}

} // namespace magneto::qwen4::k_dflash_p21

// =================================================================================================================================
// [P22] MAGNETO_Q4_DFLASH_FUSE_P22: fused q|k|v projection + q/k RMSNorm + NeoX RoPE + ring KV write (see qwen4_dflash.hpp).
// =================================================================================================================================
namespace magneto::qwen4 {

namespace {
std::atomic<int>      g_dflash_fuse_p22_override{-1};
std::atomic<uint64_t> g_dflash_fuse_p22_launches{0};
} // namespace

void qwen4_dflash_set_fuse_p22_override_for_test(int mode) {
    g_dflash_fuse_p22_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int qwen4_dflash_get_fuse_p22_override_for_test() noexcept { return g_dflash_fuse_p22_override.load(std::memory_order_relaxed); }

bool q4_dflash_fuse_p22_enabled() noexcept {
    const int ov = g_dflash_fuse_p22_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_DFLASH_FUSE_P22");
        return !(e != nullptr && e[0] == '0');
    }();
    return enabled;
}

uint64_t q4_dflash_fuse_p22_launches_for_test() noexcept { return g_dflash_fuse_p22_launches.load(std::memory_order_relaxed); }

void q4_dflash_reset_fuse_p22_launches_for_test() noexcept { g_dflash_fuse_p22_launches.store(0u, std::memory_order_relaxed); }

} // namespace magneto::qwen4

namespace magneto::qwen4::k_dflash_p22 {

namespace {

namespace p21 = ::magneto::qwen4::k_dflash_p21;  // the shared linear-tile copies (q4_tile_partial / q8_tile_partial) + helpers

constexpr uint32_t kHd       = kP22HeadDim;               // 128
constexpr uint32_t kHeadTile = kHd / 16u;                 // 8 16-column tiles per head
constexpr uint32_t kThreads  = kP22Threads;               // 512
constexpr uint32_t kBlkWaves = kThreads / 32u;            // 16
constexpr uint32_t kItems    = (kP22MTile * kHd) / kThreads;  // 4 (row, dim) items per thread in the rope phase
static_assert(kItems * kThreads == kP22MTile * kHd, "rope phase covers the 16 x 128 head tile exactly");
static_assert(kThreads % kHd == 0u && kHd % 32u == 0u, "a wave covers 32 consecutive dims of one row (lane = dim & 31)");
// Phase-1 split-K partials and the phase-2 rope scratch are never live together (the pass loop ends with an LDS-only barrier):
// one union. s_x (the head's BF16 projection tile) is read across the phase boundary, so it stays outside.
template <uint32_t kSlots, uint32_t kW>
union P22Lds {
    float red[kSlots][kW][256];  // 16 KiB (kSlots * kW == 16 waves)
    struct {
        float vec[kP22MTile][kHd];  // xn (the rotation partner operand), 8 KiB
        float ss[kP22MTile][4];     // per-(row, 32-dim wave group) sum of squares
        float inv[kP22MTile];       // per-row rsqrt
    } rope;
};
static_assert(sizeof(P22Lds<2u, 8u>) == 16384u && sizeof(P22Lds<4u, 4u>) == 16384u, "red dominates the union");
constexpr uint32_t kLdsBytes = 16384u + kP22MTile * kHd * 2u;  // union + s_x = 20 KiB
static_assert(kLdsBytes <= 20u * 1024u, "P22 workgroup LDS <= 20 KiB (3 WGs per 64 KiB)");

// Device view of one layer (pointers already offset to the first projection row of the fused head range).
struct P22LayerDev {
    const uint8_t*  w;       // Q4_0 packed / Q8_0 int8 rows
    const uint16_t* ws;      // fp16 group scales of those rows
    const uint16_t* k_norm;  // BF16 [head_dim]
    uint16_t*       kv_k;    // BF16 [ring_cap, nkv * head_dim]
    uint16_t*       kv_v;
    uint16_t*       out;     // nullable: the unfused linear's [M, (nqe + 2 nkv) head_dim] BF16 output
};

// Kernel arguments (by value, kernarg segment). layer[] is only ever indexed with compile-time constants in the kernel.
struct P22Args {
    const int8_t*   a8;
    const float*    as_t;
    const uint16_t* q_norm;  // nqe > 0 only
    uint16_t*       q_out;   // nqe > 0 only: [M, nqe * head_dim]
    const uint32_t* d_step;  // nullable: DFlashStepParamsDev (anchor_pos at offset 0)
    P22LayerDev     layer[kP22MaxLayers];
    uint32_t        M, K, nqe, nkv, head_dim, ring_cap, pos0, units, n_blocks;
    float           eps, theta;
};

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; }
inline bool     al(const void* p, uintptr_t a) noexcept { return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u; }
inline bool     ovl(const void* a, uint64_t na, const void* b, uint64_t nb) noexcept {
    if (a == nullptr || b == nullptr) return false;
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
    return pa < pb + nb && pb < pa + na;
}

// core `wave_sum_f32` (attn_common.cuh) verbatim: the q / k RMSNorm partial of the unfused rope kernel.
__device__ __forceinline__ float p22_wave_sum_f32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// grid (num_layers * units' [stall-padded], Mpad / 16), block 512 = kSlots x kW waves; units per layer = nqe + nkv q / k HEAD
// workgroups + nkv * kVpw V workgroups (kVpw = kHeadTile / kSlots: V has no norm / rotation, so each V workgroup runs ONE pass of
// kSlots tiles and writes the ring straight from the reduction). Phase 1 (q / k: kVpw passes): slot s of pass p computes the
// head's tile p * kSlots + s with the unfused linear's per-tile arithmetic (kW split-K waves -> red, wave-ordered sum, RNE BF16)
// into s_x (+ out). Phase 2 (q / k only): k_dflash_qk_rope_write_ring for the 16 rows of the tile, textual copy (qwen4_dflash.hpp).
// The rope head index space is the unfused kernel's: [0, nqe) q, [nqe, nqe + nkv) k, [nqe + nkv, nqe + 2 nkv) v.
template <uint32_t kW, bool kQ8>
__global__ __launch_bounds__(kThreads) void k_p22_qkv_rope_ring(const P22Args args) {
    constexpr uint32_t kSlots = kBlkWaves / kW;  // 2 (kW = 8) / 4 (kW = 4)
    constexpr uint32_t kVpw   = kHeadTile / kSlots;  // passes per q / k head == V workgroups per V head
    static_assert(kSlots * kW == kBlkWaves && (kHeadTile % kSlots) == 0u, "whole passes of whole tiles");

    __shared__ uint16_t               s_x[kP22MTile][kHd];  // BF16 bits of the head's 16 x 128 projection tile (q / k heads)
    __shared__ P22Lds<kSlots, kW>     sh;

    const uint32_t bx = blockIdx.x;
    if (bx >= args.n_blocks) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t l = bx / args.units;
    const uint32_t u = bx - l * args.units;
    P22LayerDev    L = args.layer[0];
#pragma unroll
    for (uint32_t i = 1u; i < kP22MaxLayers; ++i) {
        if (i == l) L = args.layer[i];  // constant indices only (block-uniform select, no private copy)
    }
    const uint32_t M      = args.M;
    const uint32_t nqk    = args.nqe + args.nkv;
    const bool     is_v   = u >= nqk;  // block-uniform
    const uint32_t hs     = is_v ? nqk + (u - nqk) / kVpw : u;
    const uint32_t p0     = is_v ? (u - nqk) % kVpw : 0u;
    const uint32_t np     = is_v ? 1u : kVpw;
    const uint32_t mt     = blockIdx.y;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t slot   = wave / kW;
    const uint32_t wl     = wave - slot * kW;
    const uint32_t N      = (nqk + args.nkv) * kHd;
    const uint32_t kv_dim = args.nkv * kHd;
    const uint32_t eff_pos0 = (args.d_step != nullptr) ? args.d_step[0] : args.pos0;  // DFlashStepParamsDev::anchor_pos

    // ---- phase 1: np passes of kSlots projection tiles (block-uniform loop, two LDS-only barriers per pass) ----
#pragma unroll 1
    for (uint32_t p = 0u; p < np; ++p) {
        const uint32_t tp = (p0 + p) * kSlots;                // first head-local tile of this pass
        const uint32_t nt = hs * kHeadTile + tp + slot;       // 16-column tile of this slot (relative to L.w row 0)
        if constexpr (kQ8) {
            p21::q8_tile_partial(args.a8, args.as_t, reinterpret_cast<const int8_t*>(L.w), L.ws, nt, mt, wl, lane, args.K,
                                 &sh.red[slot][wl][0]);
        } else {
            p21::q4_tile_partial<kW>(args.a8, args.as_t, L.w, L.ws, nt, mt, wl, lane, M, args.K, &sh.red[slot][wl][0]);
        }
        p21::lds_barrier();
        for (uint32_t idx = tid; idx < kSlots * 256u; idx += kThreads) {
            const uint32_t s   = idx >> 8u;
            const uint32_t i   = idx & 255u;
            const uint32_t m_l = i >> 4u, n_l = i & 15u;
            const uint32_t ri  = kQ8 ? (m_l * 16u + n_l) : (n_l * 16u + m_l);
            float          v   = sh.red[s][0][ri];
#pragma unroll
            for (uint32_t wv = 1; wv < kW; ++wv) v += sh.red[s][wv][ri];
            const uint16_t bf  = p21::f32_to_bf16_rne(v);
            const uint32_t col = (tp + s) * 16u + n_l;  // column inside the head
            const uint32_t row = mt * kP22MTile + m_l;
            if (row < M) {
                if (L.out != nullptr) L.out[static_cast<uint64_t>(row) * N + static_cast<uint64_t>(hs) * kHd + col] = bf;
                if (is_v) {  // unfused: kv_v[(pos0 + m) % cap][hk][d] = qkv_in[m][hs][d] (BF16 bits)
                    const uint32_t rs = (eff_pos0 + row) % args.ring_cap;
                    L.kv_v[static_cast<uint64_t>(rs) * kv_dim + static_cast<uint64_t>(hs - nqk) * kHd + col] = bf;
                }
            }
            if (!is_v) s_x[m_l][col] = bf;
        }
        p21::lds_barrier();  // red is reused by the next pass / the rope union; after the last pass this publishes s_x
    }
    if (is_v) return;  // block-uniform, no barrier follows

    // ---- q / k heads: k_dflash_qk_rope_write_ring verbatim per (row m, dim d) ----
    // item = tid + 512 k -> row m_l = (tid >> 7) + 4 k, dim d = tid & 127 = 32 (wave & 3) + lane: every wave holds 32 consecutive
    // dims of ONE row with lane = d & 31, exactly the unfused block's (wave d >> 5, lane d & 31) shuffle groups.
    const uint32_t  head_dim = args.head_dim;
    const bool      is_q     = hs < args.nqe;
    const uint16_t* norm_w   = is_q ? args.q_norm : L.k_norm;
    float           x[kItems];
#pragma unroll
    for (uint32_t k = 0u; k < kItems; ++k) {
        const uint32_t item = tid + k * kThreads;
        const uint32_t m_l  = item / kHd;
        const uint32_t d    = item % kHd;
        x[k]                = p21::w15_bf16_to_f32(s_x[m_l][d]);
        const float ss      = p22_wave_sum_f32(x[k] * x[k]);
        if (lane == 0u) sh.rope.ss[m_l][d >> 5u] = ss;
    }
    p21::lds_barrier();
    if (tid < kP22MTile) {
        const uint32_t n_waves = (head_dim + 31u) >> 5u;
        float          tot     = 0.0f;
        for (uint32_t wv = 0u; wv < n_waves; ++wv) tot += sh.rope.ss[tid][wv];
        sh.rope.inv[tid] = rsqrtf(tot / static_cast<float>(head_dim) + args.eps);
    }
    p21::lds_barrier();
    float xn[kItems];
#pragma unroll
    for (uint32_t k = 0u; k < kItems; ++k) {
        const uint32_t item = tid + k * kThreads;
        const uint32_t m_l  = item / kHd;
        const uint32_t d    = item % kHd;
        xn[k]               = x[k] * sh.rope.inv[m_l] * p21::w15_bf16_to_f32(norm_w[d]);
        sh.rope.vec[m_l][d] = xn[k];
    }
    p21::lds_barrier();

    // NeoX half-split RoPE: pair (d, d + head_dim / 2)
    const float    rope_theta = args.theta;
    const uint32_t half_hd    = head_dim >> 1u;
    const uint32_t hk         = hs - args.nqe;  // k heads only
#pragma unroll
    for (uint32_t k = 0u; k < kItems; ++k) {
        const uint32_t item     = tid + k * kThreads;
        const uint32_t m_l      = item / kHd;
        const uint32_t d        = item % kHd;
        const uint32_t m        = mt * kP22MTile + m_l;
        const uint32_t pair_idx = d % half_hd;
        const uint32_t partner  = (d < half_hd) ? (d + half_hd) : (d - half_hd);
        const float    sign     = (d < half_hd) ? -1.0f : 1.0f;
        const float    inv_freq = expf(-logf(rope_theta) * static_cast<float>(2u * pair_idx) / static_cast<float>(head_dim));
        const float    angle    = static_cast<float>(eff_pos0 + m) * inv_freq;
        const float    rotated  = xn[k] * cosf(angle) + sign * sh.rope.vec[m_l][partner] * sinf(angle);
        if (m < M) {
            if (is_q) {
                args.q_out[static_cast<uint64_t>(m) * (args.nqe * head_dim) + static_cast<uint64_t>(hs) * head_dim + d] =
                    p21::w15_f32_to_bf16(rotated);
            } else {
                const uint32_t rs = (eff_pos0 + m) % args.ring_cap;
                L.kv_k[static_cast<uint64_t>(rs) * kv_dim + static_cast<uint64_t>(hk) * head_dim + d] =
                    p21::w15_f32_to_bf16(rotated);
            }
        }
    }
}

// [P25] Faster twin of k_p22_qkv_rope_ring (MAGNETO_Q4_DF_KERN_P25):
//   * Uses q4_tile_partial_p25<kW> (2-group-pair software-pipelined Q4_0 with prefetched scales & activations);
//   * Skips padded rows (row >= M) in phase-1 reduction and phase-2 RMSNorm / RoPE (halves work for B = 8);
//   * Hoists d = tid & 127, norm_w[d], pair_idx, partner, sign, and inv_freq (expf/logf) OUT of the k = 0..3 loop
//     (4x fewer expf/logf calls and norm_w loads) and eliminates the redundant sh.rope.inv barrier -> 0-bit-diff.
template <uint32_t kW, bool kQ8>
__global__ __launch_bounds__(kThreads) void k_p25_qkv_rope_ring(const P22Args args) {
    constexpr uint32_t kSlots = kBlkWaves / kW;
    constexpr uint32_t kVpw   = kHeadTile / kSlots;
    static_assert(kSlots * kW == kBlkWaves && (kHeadTile % kSlots) == 0u, "whole passes of whole tiles");

    __shared__ uint16_t           s_x[kP22MTile][kHd];
    __shared__ P22Lds<kSlots, kW> sh;

    const uint32_t bx = blockIdx.x;
    if (bx >= args.n_blocks) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t l = bx / args.units;
    const uint32_t u = bx - l * args.units;
    P22LayerDev    L = args.layer[0];
#pragma unroll
    for (uint32_t i = 1u; i < kP22MaxLayers; ++i) {
        if (i == l) L = args.layer[i];
    }
    const uint32_t M        = args.M;
    const uint32_t nqk      = args.nqe + args.nkv;
    const bool     is_v     = u >= nqk;
    const uint32_t hs       = is_v ? nqk + (u - nqk) / kVpw : u;
    const uint32_t p0       = is_v ? (u - nqk) % kVpw : 0u;
    const uint32_t np       = is_v ? 1u : kVpw;
    const uint32_t mt       = blockIdx.y;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t slot     = wave / kW;
    const uint32_t wl       = wave - slot * kW;
    const uint32_t N        = (nqk + args.nkv) * kHd;
    const uint32_t kv_dim   = args.nkv * kHd;
    const uint32_t eff_pos0 = (args.d_step != nullptr) ? args.d_step[0] : args.pos0;

#pragma unroll 1
    for (uint32_t p = 0u; p < np; ++p) {
        const uint32_t tp = (p0 + p) * kSlots;
        const uint32_t nt = hs * kHeadTile + tp + slot;
        if constexpr (kQ8) {
            p21::q8_tile_partial(args.a8, args.as_t, reinterpret_cast<const int8_t*>(L.w), L.ws, nt, mt, wl, lane, args.K,
                                 &sh.red[slot][wl][0]);
        } else {
            p21::q4_tile_partial_p25<kW>(args.a8, args.as_t, L.w, L.ws, nt, mt, wl, lane, M, args.K, &sh.red[slot][wl][0]);
        }
        p21::lds_barrier();
        for (uint32_t idx = tid; idx < kSlots * 256u; idx += kThreads) {
            const uint32_t s   = idx >> 8u;
            const uint32_t i   = idx & 255u;
            const uint32_t m_l = i >> 4u, n_l = i & 15u;
            const uint32_t row = mt * kP22MTile + m_l;
            if (row < M) {
                const uint32_t ri  = kQ8 ? (m_l * 16u + n_l) : (n_l * 16u + m_l);
                float          v   = sh.red[s][0][ri];
#pragma unroll
                for (uint32_t wv = 1u; wv < kW; ++wv) v += sh.red[s][wv][ri];
                const uint16_t bf  = p21::f32_to_bf16_rne(v);
                const uint32_t col = (tp + s) * 16u + n_l;
                if (L.out != nullptr) L.out[static_cast<uint64_t>(row) * N + static_cast<uint64_t>(hs) * kHd + col] = bf;
                if (is_v) {
                    const uint32_t rs = (eff_pos0 + row) % args.ring_cap;
                    L.kv_v[static_cast<uint64_t>(rs) * kv_dim + static_cast<uint64_t>(hs - nqk) * kHd + col] = bf;
                } else {
                    s_x[m_l][col] = bf;
                }
            }
        }
        p21::lds_barrier();
    }
    if (is_v) return;

    // Phase 2: q / k RMSNorm + NeoX RoPE + ring write (d = tid & 127 is identical for all k = 0..3!).
    const uint32_t  head_dim = args.head_dim;
    const bool      is_q     = hs < args.nqe;
    const uint16_t* norm_w   = is_q ? args.q_norm : L.k_norm;
    const uint32_t  d        = tid & (kHd - 1u);
    const uint32_t  m_base   = tid >> 7u;  // 0..3
    const float     nw_d     = p21::w15_bf16_to_f32(norm_w[d]);
    const uint32_t  half_hd  = head_dim >> 1u;
    const uint32_t  pair_idx = d % half_hd;
    const uint32_t  partner  = (d < half_hd) ? (d + half_hd) : (d - half_hd);
    const float     sign     = (d < half_hd) ? -1.0f : 1.0f;
    const float     inv_freq = expf(-logf(args.theta) * static_cast<float>(2u * pair_idx) / static_cast<float>(head_dim));
    const uint32_t  hk       = hs - args.nqe;

    float x[kItems];
#pragma unroll
    for (uint32_t k = 0u; k < kItems; ++k) {
        const uint32_t m_l = m_base + 4u * k;
        const uint32_t m   = mt * kP22MTile + m_l;
        x[k]               = 0.0f;
        if (m < M) {  // wave-uniform (a wave owns 32 dims of ONE row m_l)
            x[k]           = p21::w15_bf16_to_f32(s_x[m_l][d]);
            const float ss = p22_wave_sum_f32(x[k] * x[k]);
            if (lane == 0u) sh.rope.ss[m_l][d >> 5u] = ss;
        }
    }
    p21::lds_barrier();

    float xn[kItems];
#pragma unroll
    for (uint32_t k = 0u; k < kItems; ++k) {
        const uint32_t m_l = m_base + 4u * k;
        const uint32_t m   = mt * kP22MTile + m_l;
        xn[k]              = 0.0f;
        if (m < M) {
            float tot = 0.0f;
#pragma unroll
            for (uint32_t wv = 0u; wv < 4u; ++wv) tot += sh.rope.ss[m_l][wv];
            const float inv     = rsqrtf(tot / static_cast<float>(head_dim) + args.eps);
            xn[k]               = x[k] * inv * nw_d;
            sh.rope.vec[m_l][d] = xn[k];
        }
    }
    p21::lds_barrier();

#pragma unroll
    for (uint32_t k = 0u; k < kItems; ++k) {
        const uint32_t m_l = m_base + 4u * k;
        const uint32_t m   = mt * kP22MTile + m_l;
        if (m < M) {
            const float angle   = static_cast<float>(eff_pos0 + m) * inv_freq;
            const float rotated = xn[k] * cosf(angle) + sign * sh.rope.vec[m_l][partner] * sinf(angle);
            if (is_q) {
                args.q_out[static_cast<uint64_t>(m) * (args.nqe * head_dim) + static_cast<uint64_t>(hs) * head_dim + d] =
                    p21::w15_f32_to_bf16(rotated);
            } else {
                const uint32_t rs = (eff_pos0 + m) % args.ring_cap;
                L.kv_k[static_cast<uint64_t>(rs) * kv_dim + static_cast<uint64_t>(hk) * head_dim + d] =
                    p21::w15_f32_to_bf16(rotated);
            }
        }
    }
}

// Picks kW exactly like the unfused launcher for an [n_lin, K] linear (Q8_0: k_q8_linear's 4 waves; Q4_0: q4_waves), sizes the
// unit grid, pads it away from the 2048-wave stall and launches. Returns hipGetLastError(); bumps the P22 counter on success.
int32_t launch_p22(void* hip_stream, uint32_t w_bits, uint32_t n_lin, uint32_t num_layers, P22Args& a) {
    const uint32_t kw      = (w_bits == 8u) ? 4u : p22_q4_waves(n_lin, a.K);
    const uint32_t slots   = kBlkWaves / kw;
    a.units                = a.nqe + a.nkv + a.nkv * (kHeadTile / slots);
    a.n_blocks             = num_layers * a.units;
    const uint32_t gy      = ceil_div(a.M, kP22MTile);
    const uint32_t gx      = p21::pad_gx_avoid_2048_stall(a.n_blocks, gy, kBlkWaves);
    const bool     use_p25 = q4_dflash_kern_p25_enabled();
    hipStream_t    s       = static_cast<hipStream_t>(hip_stream);
    const dim3     grid(gx, gy, 1u), block(kThreads, 1u, 1u);
    if (use_p25) {
        if (w_bits == 8u) {
            hipLaunchKernelGGL((k_p25_qkv_rope_ring<4u, true>), grid, block, 0, s, a);
        } else if (kw == 8u) {
            hipLaunchKernelGGL((k_p25_qkv_rope_ring<8u, false>), grid, block, 0, s, a);
        } else {
            hipLaunchKernelGGL((k_p25_qkv_rope_ring<4u, false>), grid, block, 0, s, a);
        }
    } else if (w_bits == 8u) {
        hipLaunchKernelGGL((k_p22_qkv_rope_ring<4u, true>), grid, block, 0, s, a);
    } else if (kw == 8u) {
        hipLaunchKernelGGL((k_p22_qkv_rope_ring<8u, false>), grid, block, 0, s, a);
    } else {
        hipLaunchKernelGGL((k_p22_qkv_rope_ring<4u, false>), grid, block, 0, s, a);
    }
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        g_dflash_fuse_p22_launches.fetch_add(1u, std::memory_order_relaxed);
        if (use_p25) q4_dflash_kern_p25_bump_launch_for_internal();
    }
    return static_cast<int32_t>(err);
}

} // namespace

int32_t launch_dflash_qkv_rope_ring_q8_p22(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w_qkv,
                                           const void* w_qkv_scales_f16, uint32_t w_bits, const void* q_norm_w_bf16,
                                           const void* k_norm_w_bf16, void* qkv_out_bf16, void* q_out_bf16, void* kv_k_ring,
                                           void* kv_v_ring, uint32_t M, uint32_t K, uint32_t num_q_heads,
                                           uint32_t num_kv_heads, uint32_t head_dim, uint32_t ring_cap, uint32_t pos0, float eps,
                                           float rope_theta, const void* d_step_params) {
    if (M == 0u) return 0;
    if (!p22_qkv_rope_supported(M, K, num_q_heads, num_kv_heads, head_dim, ring_cap, w_bits) || a8 == nullptr ||
        a_scales_f32 == nullptr || w_qkv == nullptr || w_qkv_scales_f16 == nullptr || q_norm_w_bf16 == nullptr ||
        k_norm_w_bf16 == nullptr || q_out_bf16 == nullptr || kv_k_ring == nullptr || kv_v_ring == nullptr || !al(a8, 16u) ||
        !al(a_scales_f32, 16u) || !al(w_qkv, 16u) || !al(w_qkv_scales_f16, 16u) || !al(q_norm_w_bf16, 2u) ||
        !al(k_norm_w_bf16, 2u) || !al(q_out_bf16, 2u) || !al(kv_k_ring, 2u) || !al(kv_v_ring, 2u) ||
        (qkv_out_bf16 != nullptr && !al(qkv_out_bf16, 2u)) || (d_step_params != nullptr && !al(d_step_params, 4u))) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint32_t N    = p22_qkv_rows(num_q_heads, num_kv_heads, head_dim);
    const uint32_t Mpad = p22_pad_rows(M);
    // Other workgroups may still read the activation / its scales while one writes its outputs: no output may alias them.
    const uint64_t act = uint64_t(Mpad) * K, act_s = uint64_t(Mpad) * (K / kP22Group) * 4u;
    const uint64_t qb = uint64_t(M) * num_q_heads * head_dim * 2u, rb = uint64_t(ring_cap) * num_kv_heads * head_dim * 2u;
    const uint64_t ob = uint64_t(M) * N * 2u;
    const auto hits_act = [&](const void* p, uint64_t n) { return ovl(p, n, a8, act) || ovl(p, n, a_scales_f32, act_s); };
    if (hits_act(q_out_bf16, qb) || hits_act(kv_k_ring, rb) || hits_act(kv_v_ring, rb) || hits_act(qkv_out_bf16, ob)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    P22Args a{};
    a.a8       = static_cast<const int8_t*>(a8);
    a.as_t     = static_cast<const float*>(a_scales_f32);
    a.q_norm   = static_cast<const uint16_t*>(q_norm_w_bf16);
    a.q_out    = static_cast<uint16_t*>(q_out_bf16);
    a.d_step   = static_cast<const uint32_t*>(d_step_params);
    a.layer[0] = P22LayerDev{static_cast<const uint8_t*>(w_qkv), static_cast<const uint16_t*>(w_qkv_scales_f16),
                             static_cast<const uint16_t*>(k_norm_w_bf16), static_cast<uint16_t*>(kv_k_ring),
                             static_cast<uint16_t*>(kv_v_ring), static_cast<uint16_t*>(qkv_out_bf16)};
    a.M        = M;
    a.K        = K;
    a.nqe      = num_q_heads;
    a.nkv      = num_kv_heads;
    a.head_dim = head_dim;
    a.ring_cap = ring_cap;
    a.pos0     = pos0;
    a.eps      = eps;
    a.theta    = rope_theta;
    return launch_p22(hip_stream, w_bits, N, 1u, a);
}

int32_t launch_dflash_ingest_kv_rope_ring_layers_q8_p22(void* hip_stream, const void* a8, const void* a_scales_f32,
                                                        uint32_t w_bits, const IngestKvLayersP22& layers, uint32_t num_layers,
                                                        uint32_t M, uint32_t K, uint32_t num_q_heads, uint32_t num_kv_heads,
                                                        uint32_t head_dim, uint32_t ring_cap, uint32_t pos0, float eps,
                                                        float rope_theta, const void* d_step_params) {
    if (M == 0u) return 0;
    if (!p22_qkv_rope_supported(M, K, num_q_heads, num_kv_heads, head_dim, ring_cap, w_bits) || num_layers == 0u ||
        num_layers > kP22MaxLayers || a8 == nullptr || a_scales_f32 == nullptr || !al(a8, 16u) || !al(a_scales_f32, 16u) ||
        (d_step_params != nullptr && !al(d_step_params, 4u))) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint32_t kvd  = num_kv_heads * head_dim;
    const uint32_t Mpad = p22_pad_rows(M);
    const uint64_t act = uint64_t(Mpad) * K, act_s = uint64_t(Mpad) * (K / kP22Group) * 4u;
    const uint64_t rb = uint64_t(ring_cap) * kvd * 2u, ob = uint64_t(M) * 2u * kvd * 2u;
    const auto hits_act = [&](const void* p, uint64_t n) { return ovl(p, n, a8, act) || ovl(p, n, a_scales_f32, act_s); };
    // == Qwen4DFlashDrafter::linear_q8(L.qkv8, row0 = q_dim, rows = 2 kvd, ..): w + row0 * row_bytes, s + row0 * (K / 32) * 2.
    const uint64_t row0      = uint64_t(num_q_heads) * head_dim;
    const uint64_t row_bytes = (w_bits == 4u) ? uint64_t(K) / 2u : uint64_t(K);
    const uint64_t s_bytes   = uint64_t(K / kP22Group) * 2u;
    P22Args        a{};
    for (uint32_t l = 0u; l < num_layers; ++l) {
        const void* w  = layers.w_qkv[l];
        const void* ws = layers.w_qkv_scales_f16[l];
        if (w == nullptr || ws == nullptr || layers.k_norm_w_bf16[l] == nullptr || layers.kv_k_ring[l] == nullptr ||
            layers.kv_v_ring[l] == nullptr || !al(w, 16u) || !al(ws, 16u) || !al(layers.k_norm_w_bf16[l], 2u) ||
            !al(layers.kv_k_ring[l], 2u) || !al(layers.kv_v_ring[l], 2u) ||
            (layers.kv_out_bf16[l] != nullptr && !al(layers.kv_out_bf16[l], 2u)) || hits_act(layers.kv_k_ring[l], rb) ||
            hits_act(layers.kv_v_ring[l], rb) || hits_act(layers.kv_out_bf16[l], ob)) {
            return static_cast<int32_t>(hipErrorInvalidValue);
        }
        a.layer[l] = P22LayerDev{static_cast<const uint8_t*>(w) + row0 * row_bytes,
                                 reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(ws) + row0 * s_bytes),
                                 static_cast<const uint16_t*>(layers.k_norm_w_bf16[l]),
                                 static_cast<uint16_t*>(layers.kv_k_ring[l]), static_cast<uint16_t*>(layers.kv_v_ring[l]),
                                 static_cast<uint16_t*>(layers.kv_out_bf16[l])};
    }
    a.a8       = static_cast<const int8_t*>(a8);
    a.as_t     = static_cast<const float*>(a_scales_f32);
    a.q_norm   = nullptr;  // has_q = false
    a.q_out    = nullptr;
    a.d_step   = static_cast<const uint32_t*>(d_step_params);
    a.M        = M;
    a.K        = K;
    a.nqe      = 0u;
    a.nkv      = num_kv_heads;
    a.head_dim = head_dim;
    a.ring_cap = ring_cap;
    a.pos0     = pos0;
    a.eps      = eps;
    a.theta    = rope_theta;
    return launch_p22(hip_stream, w_bits, 2u * kvd, num_layers, a);
}

} // namespace magneto::qwen4::k_dflash_p22

// =================================================================================================================================
// [P23-W3] MAGNETO_Q4_DFLASH_MEGA_P23: residual + RMSNorm producer recomputed inside its P21 consumer (see qwen4_dflash_q8.hpp (3)).
// =================================================================================================================================
namespace magneto::qwen4 {

namespace {
std::atomic<int>      g_dflash_mega_p23_override{-1};
std::atomic<uint64_t> g_dflash_mega_p23_launches{0};
} // namespace

void qwen4_dflash_set_mega_p23_override_for_test(int mode) {
    g_dflash_mega_p23_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int qwen4_dflash_get_mega_p23_override_for_test() noexcept { return g_dflash_mega_p23_override.load(std::memory_order_relaxed); }

bool q4_dflash_mega_p23_enabled() noexcept {
    const int ov = g_dflash_mega_p23_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_DFLASH_MEGA_P23");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return enabled;
}

uint64_t q4_dflash_mega_p23_launches_for_test() noexcept { return g_dflash_mega_p23_launches.load(std::memory_order_relaxed); }

void q4_dflash_reset_mega_p23_launches_for_test() noexcept { g_dflash_mega_p23_launches.store(0u, std::memory_order_relaxed); }

} // namespace magneto::qwen4

namespace magneto::qwen4::k_dflash_p23 {

namespace {

namespace p21 = ::magneto::qwen4::k_dflash_p21;  // linear-tile copies, BF16 / Q8 helpers, lds_barrier, stall padding

constexpr uint32_t kGroup      = 32u;
constexpr uint32_t kMTile      = 16u;
constexpr uint32_t kSlots      = 2u;    // == the P21 kernel's slots per block
constexpr uint32_t kRefThreads = 256u;  // k_w15_dyn_conv_res_norm_q8's block
constexpr uint32_t kRefWaves   = kRefThreads / 32u;
constexpr uint32_t kRefRi      = kP23MaxH / kRefThreads;  // 8 channels per reference thread (H <= 2048)
static_assert(kP23MaxRows == kMTile, "one M tile of recomputed rows");

struct P23Args {
    // producer (k_w15_dyn_conv_res_norm_q8, branch_idx = 1)
    const uint16_t* rn_x;
    const uint16_t* rn_dyn;
    const uint16_t* rn_base;
    const uint16_t* rn_res;
    const uint16_t* rn_w;
    uint16_t*       rn_out_res;
    uint16_t*       rn_out_norm;
    // consumer (k_p21_kp_dyn_conv_q8)
    const uint8_t*  w;
    const uint16_t* ws;
    const uint16_t* base_k;
    uint16_t*       dyn_out;
    uint16_t*       c_out;
    int8_t*         a8_out;
    float*          as_out;
    uint32_t        T, H, G, K_conv, seq_len, n_conv, n_blocks;
    float           eps;
};

// w15_wave_sum (qwen4_dflash.hip) verbatim: xor 16, 8, 4, 2, 1.
__device__ __forceinline__ float p23_wave_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// grid = (n_conv + n_side1 (+ stall padding), 1), block = kSlots * kW waves (256 / 512 threads). Phase 0: the producer rows into
// LDS (all blocks; workgroup 0 also writes the BF16 x / n rows to global). Phases 1-2: the P21 kernel body on the LDS activation.
template <uint32_t kW, bool kQ8>
__global__ __launch_bounds__(kSlots * kW * 32u) void k_p23_res_norm_kp_dyn_conv_q8(const P23Args a) {
    constexpr uint32_t kThreads     = kSlots * kW * 32u;
    constexpr uint32_t kRowsPerPass = kThreads / kRefThreads;  // 1 (kW = 4) / 2 (kW = 8)
    static_assert(kRowsPerPass >= 1u && kRowsPerPass * kRefThreads == kThreads, "whole reference blocks per pass");
    static_assert(kMTile % kRowsPerPass == 0u, "whole passes over the M tile");
    const uint32_t bx = blockIdx.x;
    if (bx >= a.n_blocks) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t slot = wave / kW;
    const uint32_t wl   = wave - slot * kW;
    const uint32_t T    = a.T;
    const uint32_t H    = a.H;
    const uint32_t G    = a.G;
    const uint32_t Kc   = a.K_conv;
    const uint32_t K    = H;
    const uint32_t N    = 2u * Kc * G;
    const uint32_t NT   = N / 16u;
    const uint32_t G32  = H / kGroup;
    const bool     conv   = bx < a.n_conv;
    const bool     writer = bx == 0u;

    __shared__ __attribute__((aligned(16))) int8_t   s_a8[kMTile * kP23MaxH];             // producer Q8_0 activation [16][H]
    __shared__ __attribute__((aligned(16))) float    s_as[(kP23MaxH / kGroup) * kMTile];  // its scales [G32][16] (== as_t, mt 0)
    __shared__ __attribute__((aligned(16))) uint16_t s_nc[kMTile][256];                    // BF16 n of this block's conv channels
    __shared__ float                                 red[kSlots][kW][256];
    __shared__ uint16_t                              s_dk[kSlots][16][16];
    __shared__ float                                 s_ss[kRowsPerPass][kRefWaves];
    __shared__ float                                 s_inv[kRowsPerPass];

    // ---- phase 0: producer (textual copy of k_w15_dyn_conv_res_norm_q8, branch 1) for rows [0, 16) ----
    const uint32_t v         = tid & (kRefThreads - 1u);  // reference thread
    const uint32_t sub       = tid / kRefThreads;         // reference block of this pass
    const uint32_t vw        = v >> 5u;                   // reference wave (lane == v & 31)
    const uint64_t base_off  = static_cast<uint64_t>(Kc) * H;  // branch_idx == 1
    // Only the passes that hold a real row (r0 < T, uniform); an odd tail half (t == T) zero-fills inside the pass, every row
    // past the last pass is zero-filled in ONE barrier-free sweep below.
    const uint32_t r_end = (T + kRowsPerPass - 1u) / kRowsPerPass * kRowsPerPass;  // <= kMTile (T <= 16, kMTile % rows == 0)
    for (uint32_t r0 = 0u; r0 < T; r0 += kRowsPerPass) {
        const uint32_t t      = r0 + sub;
        const bool     active = t < T;  // uniform over the 8 waves of this reference block
        float          yv[kRefRi];
        float          ss = 0.0f;
        if (active) {
            const uint64_t dyn_off = static_cast<uint64_t>(t) * N + static_cast<uint64_t>(Kc) * G;
            const uint32_t t_local = (a.seq_len > 0u) ? (t % a.seq_len) : t;
#pragma unroll
            for (uint32_t ri = 0u; ri < kRefRi; ++ri) {
                const uint32_t c = v + ri * kRefThreads;
                yv[ri]           = 0.0f;
                if (c < H) {  // H % 256 == 0: uniform over the reference block
                    const uint32_t g   = c >> 4u;
                    const float    v0  = p21::w15_bf16_to_f32(a.rn_x[static_cast<uint64_t>(t) * H + c]);
                    const float    bk0 = p21::w15_bf16_to_f32(a.rn_base[base_off + c]);
                    const float    dk0 = p21::w15_bf16_to_f32(a.rn_dyn[dyn_off + g]);
                    float          acc = bk0 * v0 + dk0 * v0;
                    if (Kc >= 2u && t_local > 0u) {
                        const float v1  = p21::w15_bf16_to_f32(a.rn_x[static_cast<uint64_t>(t - 1u) * H + c]);
                        const float bk1 = p21::w15_bf16_to_f32(a.rn_base[base_off + H + c]);
                        const float dk1 = p21::w15_bf16_to_f32(a.rn_dyn[dyn_off + G + g]);
                        acc += bk1 * v1 + dk1 * v1;
                    }
                    acc += p21::w15_bf16_to_f32(a.rn_res[static_cast<uint64_t>(t) * H + c]);
                    if (writer) a.rn_out_res[static_cast<uint64_t>(t) * H + c] = p21::w15_f32_to_bf16(acc);
                    yv[ri] = acc;
                    ss     = fmaf(acc, acc, ss);
                }
            }
        } else {
            // padded activation row: int8 0 / scale 0.0f (== w15_zero_pad_row's global writes)
#pragma unroll
            for (uint32_t ri = 0u; ri < kRefRi; ++ri) yv[ri] = 0.0f;
            for (uint32_t i = v * 4u; i < H; i += kRefThreads * 4u) {
                *reinterpret_cast<uint32_t*>(s_a8 + static_cast<uint32_t>(t) * H + i) = 0u;
            }
            for (uint32_t g = v; g < G32; g += kRefThreads) s_as[g * kMTile + t] = 0.0f;
        }
        ss = p23_wave_sum(ss);  // every lane of every wave (inactive rows sum zeros)
        if (lane == 0u) s_ss[sub][vw] = ss;
        p21::lds_barrier();
        if (v == 0u && active) {
            float tot = 0.0f;
            for (uint32_t w_i = 0u; w_i < kRefWaves; ++w_i) tot += s_ss[sub][w_i];
            s_inv[sub] = rsqrtf(tot / static_cast<float>(H) + a.eps);
        }
        p21::lds_barrier();
        if (active) {
            const float inv_rms = s_inv[sub];
#pragma unroll
            for (uint32_t ri = 0u; ri < kRefRi; ++ri) {
                const uint32_t c = v + ri * kRefThreads;
                if (c < H) {  // reference-block-uniform: the wave shuffles below are convergent
                    const uint16_t nb = p21::w15_f32_to_bf16(yv[ri] * inv_rms * p21::w15_bf16_to_f32(a.rn_w[c]));
                    if (writer) a.rn_out_norm[static_cast<uint64_t>(t) * H + c] = nb;
                    if (conv && ri == bx) s_nc[t][v] = nb;  // conv block bx owns channels [256 bx, +256) == ri == bx
                    const float fq   = p21::w15_bf16_to_f32(nb);
                    float       amax = fmaxf(0.0f, fabsf(fq));  // 0-seeded (see k_w15_rmsnorm_q8)
                    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
                    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
                    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
                    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
                    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
                    const float d   = amax / 127.0f;
                    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
                    s_a8[t * H + c] = static_cast<int8_t>(p21::w15_q8_byte(fq, inv));
                    if (lane == 0u) s_as[(c >> 5u) * kMTile + t] = d;
                }
            }
        }
    }
    // padded rows [r_end, 16): int8 0 / scale 0.0f (only read by the Q8_0 tile, for output rows >= T that are never stored)
    for (uint32_t i = r_end * H + tid * 4u; i < kMTile * H; i += kThreads * 4u) *reinterpret_cast<uint32_t*>(s_a8 + i) = 0u;
    for (uint32_t i = tid; i < G32 * kMTile; i += kThreads) {
        if ((i % kMTile) >= r_end) s_as[i] = 0.0f;
    }
    p21::lds_barrier();

    // ---- phase 1: the P21 linear tiles on the LDS activation (mt == 0) ----
    constexpr uint32_t kNoTile = 0xFFFFFFFFu;
    const uint32_t     nt_s0   = conv ? bx : ((Kc * G) / 16u + 2u * (bx - a.n_conv));
    const uint32_t     nt_s1   = conv ? ((Kc >= 2u) ? (G / 16u + bx) : kNoTile) : ((nt_s0 + 1u < NT) ? nt_s0 + 1u : kNoTile);
    const uint32_t     my_nt   = slot == 0u ? nt_s0 : nt_s1;
    if (my_nt != kNoTile) {  // wave-uniform
        if constexpr (kQ8) {
            p21::q8_tile_partial(s_a8, s_as, reinterpret_cast<const int8_t*>(a.w), a.ws, my_nt, 0u, wl, lane, K, &red[slot][wl][0]);
        } else {
            p21::q4_tile_partial<kW>(s_a8, s_as, a.w, a.ws, my_nt, 0u, wl, lane, T, K, &red[slot][wl][0]);
        }
    }
    p21::lds_barrier();

    for (uint32_t idx = tid; idx < kSlots * 256u; idx += kThreads) {
        const uint32_t s  = idx >> 8u;
        const uint32_t i  = idx & 255u;
        const uint32_t nt = s == 0u ? nt_s0 : nt_s1;
        if (nt == kNoTile) continue;
        const uint32_t m_l = i >> 4u, n_l = i & 15u;
        const uint32_t ri  = kQ8 ? (m_l * 16u + n_l) : (n_l * 16u + m_l);
        float          vv  = red[s][0][ri];
#pragma unroll
        for (uint32_t wv = 1; wv < kW; ++wv) vv += red[s][wv][ri];
        const uint16_t bf = p21::f32_to_bf16_rne(vv);
        if (m_l < T) a.dyn_out[static_cast<uint64_t>(m_l) * N + static_cast<uint64_t>(nt) * 16u + n_l] = bf;
        if (conv) s_dk[s][m_l][n_l] = bf;
    }
    if (!conv) return;  // block-uniform: side-1 blocks are done
    p21::lds_barrier();

    // ---- phase 2: dyn_conv (branch 0) of n (LDS) -> c_out + Q8_0 (the P21 conv, textual copy) ----
    for (uint32_t it = tid; it < 16u * 32u; it += kThreads) {
        const uint32_t t  = it >> 5u;  // m_l (mt == 0)
        const uint32_t q  = it & 31u;
        const uint32_t c8 = bx * 256u + q * 8u;
        if (t >= T) {  // padded activation row
            *reinterpret_cast<uint2*>(a.a8_out + static_cast<uint64_t>(t) * H + c8) = make_uint2(0u, 0u);
            if ((q & 3u) == 0u) a.as_out[(static_cast<uint64_t>(t >> 4) * G32 + (c8 >> 5)) * kMTile + (t & 15u)] = 0.0f;
            continue;
        }
        const uint64_t row_off = static_cast<uint64_t>(t) * H + c8;

        const uint4 v0u = *reinterpret_cast<const uint4*>(&s_nc[t][q * 8u]);  // == n[t, c8 .. c8 + 8)
        const uint4 b0u = *reinterpret_cast<const uint4*>(a.base_k + c8);   // branch 0: base_off == 0
        const float dk0 = p21::w15_bf16_to_f32(s_dk[0][t][q >> 1u]);

        const float4 v0a = make_float4(p21::bf_lo_f(v0u.x), p21::bf_hi_f(v0u.x), p21::bf_lo_f(v0u.y), p21::bf_hi_f(v0u.y));
        const float4 v0b = make_float4(p21::bf_lo_f(v0u.z), p21::bf_hi_f(v0u.z), p21::bf_lo_f(v0u.w), p21::bf_hi_f(v0u.w));
        const float4 b0a = make_float4(p21::bf_lo_f(b0u.x), p21::bf_hi_f(b0u.x), p21::bf_lo_f(b0u.y), p21::bf_hi_f(b0u.y));
        const float4 b0b = make_float4(p21::bf_lo_f(b0u.z), p21::bf_hi_f(b0u.z), p21::bf_lo_f(b0u.w), p21::bf_hi_f(b0u.w));

        float4 acc0 = make_float4(b0a.x * v0a.x + dk0 * v0a.x, b0a.y * v0a.y + dk0 * v0a.y, b0a.z * v0a.z + dk0 * v0a.z,
                                  b0a.w * v0a.w + dk0 * v0a.w);
        float4 acc1 = make_float4(b0b.x * v0b.x + dk0 * v0b.x, b0b.y * v0b.y + dk0 * v0b.y, b0b.z * v0b.z + dk0 * v0b.z,
                                  b0b.w * v0b.w + dk0 * v0b.w);

        const uint32_t t_local = (a.seq_len > 0u) ? (t % a.seq_len) : t;
        if (Kc >= 2u && t_local > 0u) {
            const uint4  v1u = *reinterpret_cast<const uint4*>(&s_nc[t - 1u][q * 8u]);
            const uint4  b1u = *reinterpret_cast<const uint4*>(a.base_k + H + c8);
            const float  dk1 = p21::w15_bf16_to_f32(s_dk[1][t][q >> 1u]);
            const float4 v1a = make_float4(p21::bf_lo_f(v1u.x), p21::bf_hi_f(v1u.x), p21::bf_lo_f(v1u.y), p21::bf_hi_f(v1u.y));
            const float4 v1b = make_float4(p21::bf_lo_f(v1u.z), p21::bf_hi_f(v1u.z), p21::bf_lo_f(v1u.w), p21::bf_hi_f(v1u.w));
            const float4 b1a = make_float4(p21::bf_lo_f(b1u.x), p21::bf_hi_f(b1u.x), p21::bf_lo_f(b1u.y), p21::bf_hi_f(b1u.y));
            const float4 b1b = make_float4(p21::bf_lo_f(b1u.z), p21::bf_hi_f(b1u.z), p21::bf_lo_f(b1u.w), p21::bf_hi_f(b1u.w));
            acc0.x += b1a.x * v1a.x + dk1 * v1a.x; acc0.y += b1a.y * v1a.y + dk1 * v1a.y;
            acc0.z += b1a.z * v1a.z + dk1 * v1a.z; acc0.w += b1a.w * v1a.w + dk1 * v1a.w;
            acc1.x += b1b.x * v1b.x + dk1 * v1b.x; acc1.y += b1b.y * v1b.y + dk1 * v1b.y;
            acc1.z += b1b.z * v1b.z + dk1 * v1b.z; acc1.w += b1b.w * v1b.w + dk1 * v1b.w;
        }

        const uint32_t p0 = p21::w15_pack_bf16x2(acc0.x, acc0.y), p1 = p21::w15_pack_bf16x2(acc0.z, acc0.w);
        const uint32_t p2 = p21::w15_pack_bf16x2(acc1.x, acc1.y), p3 = p21::w15_pack_bf16x2(acc1.z, acc1.w);
        *reinterpret_cast<uint4*>(a.c_out + row_off) = make_uint4(p0, p1, p2, p3);

        const float r0 = p21::bf_lo_f(p0), r1 = p21::bf_hi_f(p0), r2 = p21::bf_lo_f(p1), r3 = p21::bf_hi_f(p1);
        const float r4 = p21::bf_lo_f(p2), r5 = p21::bf_hi_f(p2), r6 = p21::bf_lo_f(p3), r7 = p21::bf_hi_f(p3);
        float amax = fmaxf(0.0f, fmaxf(fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))),
                                       fmaxf(fmaxf(fabsf(r4), fabsf(r5)), fmaxf(fabsf(r6), fabsf(r7)))));  // 0-seeded
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        const float    d   = amax / 127.0f;
        const float    inv = d > 0.0f ? 1.0f / d : 0.0f;
        const uint32_t q0  = p21::w15_q8_byte(r0, inv) | (p21::w15_q8_byte(r1, inv) << 8) | (p21::w15_q8_byte(r2, inv) << 16) |
                            (p21::w15_q8_byte(r3, inv) << 24);
        const uint32_t q1 = p21::w15_q8_byte(r4, inv) | (p21::w15_q8_byte(r5, inv) << 8) | (p21::w15_q8_byte(r6, inv) << 16) |
                            (p21::w15_q8_byte(r7, inv) << 24);
        *reinterpret_cast<uint2*>(a.a8_out + row_off) = make_uint2(q0, q1);
        if ((q & 3u) == 0u) a.as_out[(static_cast<uint64_t>(t >> 4) * G32 + (c8 >> 5)) * kMTile + (t & 15u)] = d;
    }
}

template <uint32_t kW, bool kQ8>
void launch_p23_kernel(hipStream_t s, uint32_t gx, const P23Args& a) {
    hipLaunchKernelGGL((k_p23_res_norm_kp_dyn_conv_q8<kW, kQ8>), dim3(gx, 1u, 1u), dim3(kSlots * kW * 32u, 1u, 1u), 0, s, a);
}

} // namespace

int32_t launch_dflash_res_norm_kp_dyn_conv_q8_p23(void* hip_stream, const void* rn_x_bf16, const void* rn_dyn_bf16,
                                                  const void* rn_base_k_bf16, const void* rn_residual_bf16,
                                                  const void* rn_norm_w_bf16, void* rn_out_res_bf16, void* rn_out_norm_bf16,
                                                  float eps, const void* w_kp, const void* w_kp_scales_f16, uint32_t w_bits,
                                                  const void* base_k_bf16, void* dyn_out_bf16, void* c_out_bf16, void* a8_out,
                                                  void* a_scales_out_f32, uint32_t T, uint32_t H, uint32_t G, uint32_t K_conv,
                                                  uint32_t seq_len) {
    if (T == 0u) return 0;
    if (!p23_res_norm_kp_supported(T, H, G, K_conv, w_bits) || rn_x_bf16 == nullptr || rn_dyn_bf16 == nullptr ||
        rn_base_k_bf16 == nullptr || rn_residual_bf16 == nullptr || rn_norm_w_bf16 == nullptr || rn_out_res_bf16 == nullptr ||
        rn_out_norm_bf16 == nullptr || w_kp == nullptr || w_kp_scales_f16 == nullptr || base_k_bf16 == nullptr ||
        dyn_out_bf16 == nullptr || c_out_bf16 == nullptr || a8_out == nullptr || a_scales_out_f32 == nullptr ||
        !p21::aligned(w_kp, 16u) || !p21::aligned(w_kp_scales_f16, 16u) || !p21::aligned(base_k_bf16, 16u) ||
        !p21::aligned(c_out_bf16, 16u) || !p21::aligned(a8_out, 16u) || !p21::aligned(a_scales_out_f32, 4u) ||
        !p21::aligned(dyn_out_bf16, 2u) || !p21::aligned(rn_x_bf16, 2u) || !p21::aligned(rn_dyn_bf16, 2u) ||
        !p21::aligned(rn_base_k_bf16, 2u) || !p21::aligned(rn_residual_bf16, 2u) || !p21::aligned(rn_norm_w_bf16, 2u) ||
        !p21::aligned(rn_out_res_bf16, 2u) || !p21::aligned(rn_out_norm_bf16, 2u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint32_t N   = k_dflash_p21::p21_kp_rows(G, K_conv);
    const uint64_t rb  = uint64_t(T) * H * 2u;  // one [T, H] BF16 block
    const uint64_t db  = uint64_t(T) * N * 2u;  // one [T, N] BF16 conv-kernel block
    const uint64_t act = k_dflash_p21::p21_act_bytes(T, H), act_s = k_dflash_p21::p21_act_scale_bytes(T, H);
    // Other workgroups may still read every producer input while one writes an output: no output may alias an input.
    const void*    in_p[3] = {rn_x_bf16, rn_residual_bf16, rn_dyn_bf16};
    const uint64_t in_n[3] = {rb, rb, db};
    void* const    out_p[6] = {rn_out_res_bf16, rn_out_norm_bf16, dyn_out_bf16, c_out_bf16, a8_out, a_scales_out_f32};
    const uint64_t out_n[6] = {rb, rb, db, rb, act, act_s};
    for (uint32_t o = 0u; o < 6u; ++o) {
        for (uint32_t i = 0u; i < 3u; ++i) {
            if (p21::overlap(out_p[o], out_n[o], in_p[i], in_n[i])) return static_cast<int32_t>(hipErrorInvalidValue);
        }
    }
    P23Args a{};
    a.rn_x        = static_cast<const uint16_t*>(rn_x_bf16);
    a.rn_dyn      = static_cast<const uint16_t*>(rn_dyn_bf16);
    a.rn_base     = static_cast<const uint16_t*>(rn_base_k_bf16);
    a.rn_res      = static_cast<const uint16_t*>(rn_residual_bf16);
    a.rn_w        = static_cast<const uint16_t*>(rn_norm_w_bf16);
    a.rn_out_res  = static_cast<uint16_t*>(rn_out_res_bf16);
    a.rn_out_norm = static_cast<uint16_t*>(rn_out_norm_bf16);
    a.w           = static_cast<const uint8_t*>(w_kp);
    a.ws          = static_cast<const uint16_t*>(w_kp_scales_f16);
    a.base_k      = static_cast<const uint16_t*>(base_k_bf16);
    a.dyn_out     = static_cast<uint16_t*>(dyn_out_bf16);
    a.c_out       = static_cast<uint16_t*>(c_out_bf16);
    a.a8_out      = static_cast<int8_t*>(a8_out);
    a.as_out      = static_cast<float*>(a_scales_out_f32);
    a.T           = T;
    a.H           = H;
    a.G           = G;
    a.K_conv      = K_conv;
    a.seq_len     = seq_len;
    a.n_conv      = G / 16u;
    a.n_blocks    = a.n_conv + p21::ceil_div_u32((K_conv * G) / 16u, kSlots);
    a.eps         = eps;
    hipStream_t s = static_cast<hipStream_t>(hip_stream);
    if (w_bits == 8u) {
        launch_p23_kernel<4u, true>(s, p21::pad_gx_avoid_2048_stall(a.n_blocks, 1u, kSlots * 4u), a);
    } else if (k_dflash_p21::p21_q4_waves(N, H) == 8u) {
        launch_p23_kernel<8u, false>(s, p21::pad_gx_avoid_2048_stall(a.n_blocks, 1u, kSlots * 8u), a);
    } else {
        launch_p23_kernel<4u, false>(s, p21::pad_gx_avoid_2048_stall(a.n_blocks, 1u, kSlots * 4u), a);
    }
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) g_dflash_mega_p23_launches.fetch_add(1u, std::memory_order_relaxed);
    return static_cast<int32_t>(err);
}

} // namespace magneto::qwen4::k_dflash_p23
