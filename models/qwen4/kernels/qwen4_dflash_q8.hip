// models/qwen4/kernels/qwen4_dflash_q8.hip — [P21-W4] fused DFlash2 conv kernel projection + dyn_conv -> Q8_0
// (MAGNETO_Q4_DFLASH_FUSE_P21). See `qwen4_dflash_q8.hpp` for the contract and the decomposition.
// [P22] + fused q|k|v projection + q/k RMSNorm + NeoX RoPE + ring KV write (MAGNETO_Q4_DFLASH_FUSE_P22), see
// `qwen4_dflash.hpp` (THIS directory's header, not models/qwen4/src/qwen4_dflash.hpp) and the P22 section at the end of this file.
// [P27] MAGNETO_Q4_DF_FUSE_P27 (qwen4_dflash.hpp): q4_tile_partial_p27 (P21 kernel, kP27) + k_p27_qkv_rope_ring (two tiles per wave
// per q / k head pass), Q4_0 only, 0-bit-diff vs the kP25 = false kernels.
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

// [P29W5] Part 1 (qwen4_dflash_q8.hpp): MAGNETO_Q4_DF_ATTN_1PASS_P29W4 becomes opt-in. Runs during this TU's dynamic initialization,
// i.e. before main() and before any (lazy, first-call) read of the knob in qwen4_dflash.hip. Only an unset / empty variable is
// rewritten (to "0"); an explicit value wins.
bool p29w5_apply_attn_1pass_default() noexcept {
    const char* e = std::getenv("MAGNETO_Q4_DF_ATTN_1PASS_P29W4");
    if (e == nullptr || e[0] == '\0') (void)::setenv("MAGNETO_Q4_DF_ATTN_1PASS_P29W4", "0", 1);
    return true;
}
const bool g_p29w5_attn_1pass_default = p29w5_apply_attn_1pass_default();
} // namespace

bool qwen4_df_attn_1pass_p29w5_default_applied() noexcept { return g_p29w5_attn_1pass_default; }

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
// [P16-W13] MAGNETO_Q4_DFLASH_W13 (defined in qwen4_dflash.hip; declared in models/qwen4/src/qwen4_dflash.hpp, which this device TU
// cannot include). A signature mismatch is a LINK error, never a silent ABI break.
bool q4_dflash_w13_enabled() noexcept;

// ---- [P29] MAGNETO_Q4_DF_Q4_OPT_P29 (qwen4_dflash_q8.hpp (4)) ----
namespace {
std::atomic<int>      g_dflash_q4_opt_p29_override{-1};
std::atomic<uint64_t> g_dflash_q4_opt_p29_launches{0};
} // namespace

void qwen4_dflash_set_q4_opt_p29_override_for_test(int mode) {
    g_dflash_q4_opt_p29_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int qwen4_dflash_get_q4_opt_p29_override_for_test() noexcept {
    return g_dflash_q4_opt_p29_override.load(std::memory_order_relaxed);
}

bool q4_dflash_q4_opt_p29_enabled() noexcept {
    const int ov = g_dflash_q4_opt_p29_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_DF_Q4_OPT_P29");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');  // default ON; exactly "0" disables
    }();
    return enabled;
}

uint64_t q4_dflash_q4_opt_p29_launches_for_test() noexcept {
    return g_dflash_q4_opt_p29_launches.load(std::memory_order_relaxed);
}

void q4_dflash_reset_q4_opt_p29_launches_for_test() noexcept {
    g_dflash_q4_opt_p29_launches.store(0u, std::memory_order_relaxed);
}

// Device-library internal: one successful P29 kernel launch (the launchers below, in other namespaces of this TU).
void q4_dflash_q4_opt_p29_bump_launch_for_internal() noexcept {
    g_dflash_q4_opt_p29_launches.fetch_add(1u, std::memory_order_relaxed);
}

// ---- [P29W4] (1B) MAGNETO_Q4_DF_SEL_FAST_P29W4 / (1C) MAGNETO_Q4_DF_SWIGLU_W8_P29W4 (qwen4_dflash_q8.hpp (6)) ----
namespace {
std::atomic<int>      g_df_sel_fast_p29w4_override{-1};
std::atomic<uint64_t> g_df_sel_fast_p29w4_launches{0};
std::atomic<int>      g_df_swiglu_w8_p29w4_override{-1};
std::atomic<uint64_t> g_df_swiglu_w8_p29w4_launches{0};
} // namespace

void qwen4_set_df_sel_fast_p29w4_override_for_test(int mode) noexcept {
    g_df_sel_fast_p29w4_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool qwen4_df_sel_fast_p29w4_enabled() noexcept {
    const int ov = g_df_sel_fast_p29w4_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = qwen4_p29w4_knob_parse(std::getenv("MAGNETO_Q4_DF_SEL_FAST_P29W4")) != 0;
    return enabled;
}

uint64_t qwen4_df_sel_fast_p29w4_launches_for_test() noexcept {
    return g_df_sel_fast_p29w4_launches.load(std::memory_order_relaxed);
}

void qwen4_reset_df_sel_fast_p29w4_launches_for_test() noexcept {
    g_df_sel_fast_p29w4_launches.store(0u, std::memory_order_relaxed);
}

void qwen4_set_df_swiglu_w8_p29w4_override_for_test(int mode) noexcept {
    g_df_swiglu_w8_p29w4_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool qwen4_df_swiglu_w8_p29w4_enabled() noexcept {
    const int ov = g_df_swiglu_w8_p29w4_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    // Pruned to opt-in default 0 after A/B (#19860: 177 VGPR regressed -2.1 tok/s on df:lru).
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_DF_SWIGLU_W8_P29W4");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return enabled;
}

uint64_t qwen4_df_swiglu_w8_p29w4_launches_for_test() noexcept {
    return g_df_swiglu_w8_p29w4_launches.load(std::memory_order_relaxed);
}

void qwen4_reset_df_swiglu_w8_p29w4_launches_for_test() noexcept {
    g_df_swiglu_w8_p29w4_launches.store(0u, std::memory_order_relaxed);
}

// Device-library internal (the P29 swiglu launcher lives in another namespace of this TU).
void q4_df_swiglu_w8_p29w4_bump_launch_for_internal() noexcept {
    g_df_swiglu_w8_p29w4_launches.fetch_add(1u, std::memory_order_relaxed);
}

// ---- [P29W6] (8a) MAGNETO_Q4_DF_SWIGLU_TP2_P29W6 (default 1) / (8b) MAGNETO_Q4_DF_TP2_FUSE_AR_P29W6 (opt-in, default 0)
//      (qwen4_dflash_q8.hpp (8)) ----
namespace {
std::atomic<int>      g_df_swiglu_tp2_p29w6_override{-1};
std::atomic<uint64_t> g_df_swiglu_tp2_p29w6_launches{0};
std::atomic<int>      g_df_tp2_fuse_ar_p29w6_override{-1};
std::atomic<uint64_t> g_df_tp2_fuse_ar_p29w6_launches{0};
} // namespace

void qwen4_set_df_swiglu_tp2_p29w6_override_for_test(int mode) noexcept {
    g_df_swiglu_tp2_p29w6_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int qwen4_get_df_swiglu_tp2_p29w6_override_for_test() noexcept {
    return g_df_swiglu_tp2_p29w6_override.load(std::memory_order_relaxed);
}

bool qwen4_df_swiglu_tp2_p29w6_enabled() noexcept {
    const int ov = g_df_swiglu_tp2_p29w6_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = qwen4_p29w6_knob_parse(std::getenv("MAGNETO_Q4_DF_SWIGLU_TP2_P29W6"));
    return enabled;
}

uint64_t qwen4_df_swiglu_tp2_p29w6_launches_for_test() noexcept {
    return g_df_swiglu_tp2_p29w6_launches.load(std::memory_order_relaxed);
}

void qwen4_reset_df_swiglu_tp2_p29w6_launches_for_test() noexcept {
    g_df_swiglu_tp2_p29w6_launches.store(0u, std::memory_order_relaxed);
}

// Device-library internal (the P29 swiglu launcher lives in another namespace of this TU).
void q4_df_swiglu_tp2_p29w6_bump_launch_for_internal() noexcept {
    g_df_swiglu_tp2_p29w6_launches.fetch_add(1u, std::memory_order_relaxed);
}

void qwen4_set_df_tp2_fuse_ar_p29w6_override_for_test(int mode) noexcept {
    g_df_tp2_fuse_ar_p29w6_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int qwen4_get_df_tp2_fuse_ar_p29w6_override_for_test() noexcept {
    return g_df_tp2_fuse_ar_p29w6_override.load(std::memory_order_relaxed);
}

bool qwen4_df_tp2_fuse_ar_p29w6_enabled() noexcept {
    const int ov = g_df_tp2_fuse_ar_p29w6_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_DF_TP2_FUSE_AR_P29W6");
        // [P29-W6 pruned to opt-in 0 after A/B (#19894): single-block 33KB LDS AR+conv regressed -15.3 tok/s sum]
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return enabled;
}

uint64_t qwen4_df_tp2_fuse_ar_p29w6_launches_for_test() noexcept {
    return g_df_tp2_fuse_ar_p29w6_launches.load(std::memory_order_relaxed);
}

void qwen4_reset_df_tp2_fuse_ar_p29w6_launches_for_test() noexcept {
    g_df_tp2_fuse_ar_p29w6_launches.store(0u, std::memory_order_relaxed);
}

void q4_df_tp2_fuse_ar_p29w6_bump_launch_for_internal() noexcept {
    g_df_tp2_fuse_ar_p29w6_launches.fetch_add(1u, std::memory_order_relaxed);
}

// ---- [P32] MAGNETO_Q4_DF_TP2_F32_AR_P32 (opt-in default 0; only the exact "1" enables; qwen4_dflash_q8.hpp (9)) ----
namespace {
std::atomic<int>      g_df_tp2_f32_ar_p32_override{-1};
std::atomic<uint64_t> g_df_tp2_f32_ar_p32_launches{0};
} // namespace

void qwen4_set_df_tp2_f32_ar_p32_override_for_test(int mode) noexcept {
    g_df_tp2_f32_ar_p32_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int qwen4_get_df_tp2_f32_ar_p32_override_for_test() noexcept {
    return g_df_tp2_f32_ar_p32_override.load(std::memory_order_relaxed);
}

bool qwen4_df_tp2_f32_ar_p32_enabled() noexcept {
    const int ov = g_df_tp2_f32_ar_p32_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = qwen4_p32_knob_parse(std::getenv("MAGNETO_Q4_DF_TP2_F32_AR_P32"));
    return enabled;
}

uint64_t qwen4_df_tp2_f32_ar_p32_launches_for_test() noexcept {
    return g_df_tp2_f32_ar_p32_launches.load(std::memory_order_relaxed);
}

void qwen4_reset_df_tp2_f32_ar_p32_launches_for_test() noexcept {
    g_df_tp2_f32_ar_p32_launches.store(0u, std::memory_order_relaxed);
}

void q4_df_tp2_f32_ar_p32_bump_launch_for_internal() noexcept {
    g_df_tp2_f32_ar_p32_launches.fetch_add(1u, std::memory_order_relaxed);
}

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

// [P27] MAGNETO_Q4_DF_FUSE_P27 (see qwen4_dflash.hpp): the q4_tile_partial<kW> superblock (4-group) register double buffer with the
// activation fragments + scales of superblock i + 1 issued together with its weights / weight scales, BEFORE the FMAs of superblock
// i (q4_tile_partial loads them inside the iteration after the prefetch; in-order load retirement then drains the prefetch too).
// Same q4_superblock_fma calls on the same values in the same ascending order => red_w is bit-identical.
struct Q4ActStageP27 {
    uint4 a[4];
    float sa[4];
};

template <uint32_t kW>
__device__ __forceinline__ void q4_tile_partial_p27(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                    const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws,
                                                    uint32_t nt, uint32_t mt, uint32_t wl, uint32_t lane, uint32_t M,
                                                    uint32_t K, float* red_w) {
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
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    Q4Stage       cw{};
    Q4ActStageP27 ca{};
    if (nsb != 0u) {
        q4_load_stage(cw, tw, sb0);
        q4_load_act(ca.a, ca.sa, aq, asr, a_ok, sb0);
    }
    for (uint32_t i = 0u; i < nsb; ++i) {
        Q4Stage       nw{};
        Q4ActStageP27 na{};
        if (i + 1u < nsb) {
            q4_load_stage(nw, tw, sb0 + i + 1u);
            q4_load_act(na.a, na.sa, aq, asr, a_ok, sb0 + i + 1u);
        }
        q4_superblock_fma(acc, cw, ca.a, ca.sa);
        cw = nw;
        ca = na;
    }
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) red_w[(h * 8u + j) * 16u + fr] = acc[j];
}

// [P27] TWO output tiles (nt_a, nt_b) of ONE wave over the SAME split-K slice (k_p27_qkv_rope_ring's q / k head passes): a
// 2-group-pair software pipeline (weights + weight scales of both tiles + the shared activation fragments / scales of pair p + 1
// issued before the FMAs of pair p). Per tile the q4_group_fma sequence is EXACTLY q4_tile_partial<kW>'s (group 2p: .x / .y half of
// w[2p'] with scale row 2 g, group 2p + 1: .z / .w with scale row 2 g + 2, ascending p over [wl G / kW, (wl + 1) G / kW)); the two
// accumulator chains never mix => red_a / red_b are bit-identical to two q4_tile_partial<kW> calls (requires G / kW even: K % 512).
struct Q4PairDualStageP27 {
    uint4 wa, wb;      // half h of groups 2p (.x / .y) and 2p + 1 (.z / .w), tile a / tile b
    uint4 sca[2];      // tile a weight scales of groups 2p, 2p + 1
    uint4 scb[2];      // tile b weight scales of groups 2p, 2p + 1
    uint4 a[2];        // activation fragments of groups 2p, 2p + 1
    float as[2];       // activation scales of groups 2p, 2p + 1
};

__device__ __forceinline__ void q4_load_pair_dual_p27(Q4PairDualStageP27& st, const Q4Tile& ta, const Q4Tile& tb, const uint4* aq,
                                                      const float* asr, bool a_ok, uint32_t p) {
    st.wa     = ta.w[p * 2u];
    st.wb     = tb.w[p * 2u];
    st.sca[0] = ta.s[p * 4u];
    st.sca[1] = ta.s[p * 4u + 2u];
    st.scb[0] = tb.s[p * 4u];
    st.scb[1] = tb.s[p * 4u + 2u];
    st.a[0]   = a_ok ? aq[p * 4u] : make_uint4(0u, 0u, 0u, 0u);
    st.a[1]   = a_ok ? aq[p * 4u + 2u] : make_uint4(0u, 0u, 0u, 0u);
    st.as[0]  = a_ok ? asr[(p * 2u) * kMTile] : 0.0f;
    st.as[1]  = a_ok ? asr[(p * 2u + 1u) * kMTile] : 0.0f;
}

template <uint32_t kW>
__device__ __forceinline__ void q4_tile2_partial_p27(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                     const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws,
                                                     uint32_t nt_a, uint32_t nt_b, uint32_t mt, uint32_t wl, uint32_t lane,
                                                     uint32_t M, uint32_t K, float* red_a, float* red_b) {
    const uint32_t fr    = lane & 15u;
    const uint32_t h     = lane >> 4u;
    const uint32_t G     = K / kGroup;
    const uint32_t npair = (G / kW) >> 1;
    const uint32_t p0    = wl * npair;
    const bool     a_ok  = (mt * 16u + fr) < M;

    const Q4Tile ta  = q4_tile(w4, ws, static_cast<uint64_t>(nt_a) * 16u, fr, h, K, G);
    const Q4Tile tb  = q4_tile(w4, ws, static_cast<uint64_t>(nt_b) * 16u, fr, h, K, G);
    const uint4* aq  = reinterpret_cast<const uint4*>(a8 + (static_cast<uint64_t>(mt) * 16u + fr) * K) + h;
    const float* asr = as_t + static_cast<uint64_t>(mt) * G * kMTile + fr;

    float acc_a[8], acc_b[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        acc_a[j] = 0.0f;
        acc_b[j] = 0.0f;
    }

    Q4PairDualStageP27 cur{};
    if (npair != 0u) q4_load_pair_dual_p27(cur, ta, tb, aq, asr, a_ok, p0);
    for (uint32_t i = 0u; i < npair; ++i) {
        Q4PairDualStageP27 nxt{};
        if (i + 1u < npair) q4_load_pair_dual_p27(nxt, ta, tb, aq, asr, a_ok, p0 + i + 1u);
        q4_group_fma(acc_a, cur.wa.x, cur.wa.y, cur.a[0], cur.sca[0], cur.as[0]);
        q4_group_fma(acc_b, cur.wb.x, cur.wb.y, cur.a[0], cur.scb[0], cur.as[0]);
        q4_group_fma(acc_a, cur.wa.z, cur.wa.w, cur.a[1], cur.sca[1], cur.as[1]);
        q4_group_fma(acc_b, cur.wb.z, cur.wb.w, cur.a[1], cur.scb[1], cur.as[1]);
        cur = nxt;
    }
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        red_a[(h * 8u + j) * 16u + fr] = acc_a[j];
        red_b[(h * 8u + j) * 16u + fr] = acc_b[j];
    }
}

// =============================================================================================================================
// [P29] MAGNETO_Q4_DF_Q4_OPT_P29 (qwen4_dflash_q8.hpp (4)): M <= 8 Q4_0 tile chains (one M tile: mt == 0, rows 0..7 real or padded).
// =============================================================================================================================
constexpr uint32_t kP29Rows = 8u;  // rows of the trimmed split-K partials: red_w[n_local * kP29Rows + m_local], m_local < 8

// ONE 16 x 16 Q4_0 tile chain of one wave over its split-K slice [sb0, sb0 + nsb) superblocks: the q4_superblock_fma calls of
// q4_tile_partial<kW> / q4_tile_partial_p27 on the same values in the same ascending superblock order (=> acc bit-identical), with a
// two-buffer PING-PONG pipeline: superblocks sb0 and sb0 + 1 are issued up front and superblock i + 2 is issued into buffer
// (i & 1) right after the FMAs of superblock i consumed it. There is no register rotation copy (P27's `cur = nxt` copy has to wait
// for the loads it just issued), so two superblocks stay in flight across every wait; the register footprint is P27's (2 buffers).
__device__ __forceinline__ void p29_q4_tile_acc(float (&acc)[8], const Q4Tile& tw, const uint4* aq, const float* asr, bool a_ok,
                                                uint32_t sb0, uint32_t nsb) {
    Q4Stage       wa{}, wb{};
    Q4ActStageP27 aa{}, ab{};
    if (nsb != 0u) {
        q4_load_stage(wa, tw, sb0);
        q4_load_act(aa.a, aa.sa, aq, asr, a_ok, sb0);
    }
    if (nsb > 1u) {
        q4_load_stage(wb, tw, sb0 + 1u);
        q4_load_act(ab.a, ab.sa, aq, asr, a_ok, sb0 + 1u);
    }
    for (uint32_t i = 0u; i < nsb; i += 2u) {
        q4_superblock_fma(acc, wa, aa.a, aa.sa);  // superblock sb0 + i
        if (i + 2u < nsb) {
            q4_load_stage(wa, tw, sb0 + i + 2u);
            q4_load_act(aa.a, aa.sa, aq, asr, a_ok, sb0 + i + 2u);
        }
        if (i + 1u < nsb) {
            q4_superblock_fma(acc, wb, ab.a, ab.sa);  // superblock sb0 + i + 1
            if (i + 3u < nsb) {
                q4_load_stage(wb, tw, sb0 + i + 3u);
                q4_load_act(ab.a, ab.sa, aq, asr, a_ok, sb0 + i + 3u);
            }
        }
    }
}

// Trimmed split-K partial store (rows m_local < 8 only; rows 8..15 of an M <= 8 launch are padding that is never stored):
// red_w[n_local * kP29Rows + m_local], n_local = 8 h + j (the acc[j] column), m_local = fr (the lane's activation row).
__device__ __forceinline__ void p29_store_partial(float* red_w, const float (&acc)[8], uint32_t lane) {
    const uint32_t fr = lane & 15u;
    const uint32_t h  = lane >> 4u;
    if (fr < kP29Rows) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) red_w[(h * 8u + j) * kP29Rows + fr] = acc[j];
    }
}

// == q4_tile_partial<kW>(.., mt = 0, ..) with the P29 chain and the trimmed partial store (M <= 8).
template <uint32_t kW>
__device__ __forceinline__ void q4_tile_partial_p29(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                    const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws,
                                                    uint32_t nt, uint32_t wl, uint32_t lane, uint32_t M, uint32_t K,
                                                    float* red_w) {
    const uint32_t fr   = lane & 15u;
    const uint32_t h    = lane >> 4u;
    const uint32_t G    = K / kGroup;
    const uint32_t nsb  = (G / kW) >> 2;  // superblocks per wave
    const uint32_t sb0  = wl * nsb;
    const bool     a_ok = fr < M;

    const Q4Tile tw  = q4_tile(w4, ws, static_cast<uint64_t>(nt) * 16u, fr, h, K, G);
    const uint4* aq  = reinterpret_cast<const uint4*>(a8 + static_cast<uint64_t>(fr) * K) + h;
    const float* asr = as_t + fr;

    float acc[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;
    p29_q4_tile_acc(acc, tw, aq, asr, a_ok, sb0, nsb);
    p29_store_partial(red_w, acc, lane);
}

// [P29W4] (1C) == q4_tile_partial_p29<kW> WITHOUT the LDS store: the same split-K slice wl (of kW), the same zero-seeded
// p29_q4_tile_acc chain => acc bit-identical to the partial q4_tile_partial_p29 stores for (nt, wl), left in registers.
template <uint32_t kW>
__device__ __forceinline__ void q4_tile_acc_p29w4(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                  const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws, uint32_t nt,
                                                  uint32_t wl, uint32_t lane, uint32_t M, uint32_t K, float (&acc)[8]) {
    const uint32_t fr   = lane & 15u;
    const uint32_t h    = lane >> 4u;
    const uint32_t G    = K / kGroup;
    const uint32_t nsb  = (G / kW) >> 2;  // superblocks per wave slice
    const uint32_t sb0  = wl * nsb;
    const bool     a_ok = fr < M;

    const Q4Tile tw  = q4_tile(w4, ws, static_cast<uint64_t>(nt) * 16u, fr, h, K, G);
    const uint4* aq  = reinterpret_cast<const uint4*>(a8 + static_cast<uint64_t>(fr) * K) + h;
    const float* asr = as_t + fr;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;
    p29_q4_tile_acc(acc, tw, aq, asr, a_ok, sb0, nsb);
}

// [P29] k_p29_qkv_rope_ring's tile partials: TEXTUAL copies of q4_tile_partial_p27<kW> (V workgroups) and q4_tile2_partial_p27<kW>
// (q / k head passes) -- same register double buffer (cur / nxt scoped inside the function, like P27), same q4_group_fma sequence,
// so the same register footprint as the P27 kernel -- with the trimmed (rows 0..7, M <= 8, mt == 0) partial store. A cross-pass
// prefetch that kept two dual stages live across the pass epilogue spilled at 512 threads and was dropped.
template <uint32_t kW>
__device__ __forceinline__ void q4_tile_partial_p27_trim(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                         const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws,
                                                         uint32_t nt, uint32_t wl, uint32_t lane, uint32_t M, uint32_t K,
                                                         float* red_w) {
    const uint32_t fr   = lane & 15u;
    const uint32_t h    = lane >> 4u;
    const uint32_t G    = K / kGroup;
    const uint32_t nsb  = (G / kW) >> 2;  // superblocks per wave
    const uint32_t sb0  = wl * nsb;
    const bool     a_ok = fr < M;

    const Q4Tile tw  = q4_tile(w4, ws, static_cast<uint64_t>(nt) * 16u, fr, h, K, G);
    const uint4* aq  = reinterpret_cast<const uint4*>(a8 + static_cast<uint64_t>(fr) * K) + h;
    const float* asr = as_t + fr;

    float acc[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    Q4Stage       cw{};
    Q4ActStageP27 ca{};
    if (nsb != 0u) {
        q4_load_stage(cw, tw, sb0);
        q4_load_act(ca.a, ca.sa, aq, asr, a_ok, sb0);
    }
    for (uint32_t i = 0u; i < nsb; ++i) {
        Q4Stage       nw{};
        Q4ActStageP27 na{};
        if (i + 1u < nsb) {
            q4_load_stage(nw, tw, sb0 + i + 1u);
            q4_load_act(na.a, na.sa, aq, asr, a_ok, sb0 + i + 1u);
        }
        q4_superblock_fma(acc, cw, ca.a, ca.sa);
        cw = nw;
        ca = na;
    }
    p29_store_partial(red_w, acc, lane);
}

template <uint32_t kW>
__device__ __forceinline__ void q4_tile2_partial_p27_trim(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                          const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws,
                                                          uint32_t nt_a, uint32_t nt_b, uint32_t wl, uint32_t lane, uint32_t M,
                                                          uint32_t K, float* red_a, float* red_b) {
    const uint32_t fr    = lane & 15u;
    const uint32_t h     = lane >> 4u;
    const uint32_t G     = K / kGroup;
    const uint32_t npair = (G / kW) >> 1;
    const uint32_t p0    = wl * npair;
    const bool     a_ok  = fr < M;

    const Q4Tile ta  = q4_tile(w4, ws, static_cast<uint64_t>(nt_a) * 16u, fr, h, K, G);
    const Q4Tile tb  = q4_tile(w4, ws, static_cast<uint64_t>(nt_b) * 16u, fr, h, K, G);
    const uint4* aq  = reinterpret_cast<const uint4*>(a8 + static_cast<uint64_t>(fr) * K) + h;
    const float* asr = as_t + fr;

    float acc_a[8], acc_b[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        acc_a[j] = 0.0f;
        acc_b[j] = 0.0f;
    }

    Q4PairDualStageP27 cur{};
    if (npair != 0u) q4_load_pair_dual_p27(cur, ta, tb, aq, asr, a_ok, p0);
    for (uint32_t i = 0u; i < npair; ++i) {
        Q4PairDualStageP27 nxt{};
        if (i + 1u < npair) q4_load_pair_dual_p27(nxt, ta, tb, aq, asr, a_ok, p0 + i + 1u);
        q4_group_fma(acc_a, cur.wa.x, cur.wa.y, cur.a[0], cur.sca[0], cur.as[0]);
        q4_group_fma(acc_b, cur.wb.x, cur.wb.y, cur.a[0], cur.scb[0], cur.as[0]);
        q4_group_fma(acc_a, cur.wa.z, cur.wa.w, cur.a[1], cur.sca[1], cur.as[1]);
        q4_group_fma(acc_b, cur.wb.z, cur.wb.w, cur.a[1], cur.scb[1], cur.as[1]);
        cur = nxt;
    }
    p29_store_partial(red_a, acc_a, lane);
    p29_store_partial(red_b, acc_b, lane);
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
template <uint32_t kW, bool kQ8, bool kP25 = false, bool kP27 = false>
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
        } else if constexpr (kP27) {
            q4_tile_partial_p27<kW>(a8, as_t, w, ws, my_nt, mt, wl, lane, T, K, &red[slot][wl][0]);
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

template <uint32_t kW, bool kQ8, bool kP25 = false, bool kP27 = false>
void launch_fused(hipStream_t s, uint32_t gx, uint32_t gy, const void* a8, const void* as, const void* w, const void* ws,
                  const void* x, const void* base_k, void* dyn_out, void* c_out, void* a8_out, void* as_out, uint32_t T,
                  uint32_t H, uint32_t G, uint32_t K_conv, uint32_t seq_len, uint32_t n_conv, uint32_t n_blocks) {
    hipLaunchKernelGGL((k_p21_kp_dyn_conv_q8<kW, kQ8, kP25, kP27>), dim3(gx, gy, 1u), dim3(kSlots * kW * 32u, 1u, 1u), 0, s,
                       static_cast<const int8_t*>(a8), static_cast<const float*>(as), static_cast<const uint8_t*>(w),
                       static_cast<const uint16_t*>(ws), static_cast<const uint16_t*>(x),
                       static_cast<const uint16_t*>(base_k), static_cast<uint16_t*>(dyn_out), static_cast<uint16_t*>(c_out),
                       static_cast<int8_t*>(a8_out), static_cast<float*>(as_out), T, H, G, K_conv, seq_len, n_conv,
                       n_blocks);
}

// =============================================================================================================================
// [P29] k_p21_kp_dyn_conv_q8<kW, Q4, P27> for T <= 8 (one M tile, gy == 1, mt == 0): same grid / block / slots / tiles / conv.
//   * tile chains: q4_tile_partial_p29 (the P27 FMA sequence, ping-pong pipeline) with trimmed partials (rows 0..7);
//   * the conv-phase inputs of the thread's ONLY possibly-real conv item (it == tid: every item it >= kThreads has m_local >= 8 >= T,
//     i.e. is a padded activation row) -- x[t, c8 ..], base_k tap 0 and (K_conv >= 2, t % seq_len > 0) x[t - 1, c8 ..], base_k tap 1
//     -- are loaded BEFORE the tile chain, so the conv phase after the dyn reduction does not start a second dependent global
//     round trip;
//   * the dyn reduction (wave-ordered sum, RNE BF16, dyn_out / s_dk) and the whole conv / Q8_0 phase (incl. the padded rows
//     [T, 16) zero writes) are the P21 kernel's expressions verbatim => dyn_out, c_out, a8_out, as_out 0-bit-diff.
// =============================================================================================================================
template <uint32_t kW>
__global__ __launch_bounds__(kSlots * kW * 32u) void k_p29_kp_dyn_conv_q8(
    const int8_t* __restrict__ a8, const float* __restrict__ as_t, const uint8_t* __restrict__ w, const uint16_t* __restrict__ ws,
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ base_k, uint16_t* __restrict__ dyn_out,
    uint16_t* __restrict__ c_out, int8_t* __restrict__ a8_out, float* __restrict__ as_out, uint32_t T, uint32_t H, uint32_t G,
    uint32_t K_conv, uint32_t seq_len, uint32_t n_conv, uint32_t n_blocks) {
    constexpr uint32_t kThreads = kSlots * kW * 32u;
    static_assert(kThreads >= kMTile * 32u / 2u && (kMTile * 32u) % kThreads == 0u,
                  "conv items it >= kThreads are rows >= 8 (padding for T <= 8)");
    const uint32_t bx = blockIdx.x;
    if (bx >= n_blocks) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t slot = wave / kW;
    const uint32_t wl   = wave - slot * kW;
    const uint32_t K    = H;
    const uint32_t N    = 2u * K_conv * G;
    const uint32_t NT   = N / 16u;
    const bool     conv = bx < n_conv;

    __shared__ float    red[kSlots][kW][kP29Rows * 16u];
    __shared__ uint16_t s_dk[kSlots][kP29Rows][16];  // conv blocks: BF16 dyn of tap s, [m_local][group_local], rows 0..7

    constexpr uint32_t kNoTile = 0xFFFFFFFFu;
    const uint32_t     nt_s0   = conv ? bx : ((K_conv * G) / 16u + 2u * (bx - n_conv));
    const uint32_t     nt_s1   = conv ? ((K_conv >= 2u) ? (G / 16u + bx) : kNoTile)
                                      : ((nt_s0 + 1u < NT) ? nt_s0 + 1u : kNoTile);
    const uint32_t     my_nt   = slot == 0u ? nt_s0 : nt_s1;

    // ---- conv-phase inputs of item it == tid (row pm = tid >> 5, 8 channels at pc8), issued before the tile chain ----
    const uint32_t pm   = tid >> 5u;
    const uint32_t pc8  = bx * 256u + (tid & 31u) * 8u;
    const bool     pre  = conv && pm < T;  // wave-uniform
    const bool     tap1 = pre && K_conv >= 2u && ((seq_len > 0u) ? (pm % seq_len) : pm) > 0u;
    uint4          v0u  = make_uint4(0u, 0u, 0u, 0u);
    uint4          b0u  = make_uint4(0u, 0u, 0u, 0u);
    uint4          v1u  = make_uint4(0u, 0u, 0u, 0u);
    uint4          b1u  = make_uint4(0u, 0u, 0u, 0u);
    if (pre) {
        v0u = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(pm) * H + pc8);
        b0u = *reinterpret_cast<const uint4*>(base_k + pc8);  // branch 0: base_off == 0
    }
    if (tap1) {
        v1u = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(pm - 1u) * H + pc8);
        b1u = *reinterpret_cast<const uint4*>(base_k + H + pc8);
    }

    if (my_nt != kNoTile) {  // wave-uniform
        q4_tile_partial_p29<kW>(a8, as_t, w, ws, my_nt, wl, lane, T, K, &red[slot][wl][0]);
    }
    lds_barrier();

    // wave-ordered reduction of both slots' 16 x 8 (rows 0..7) tiles (consecutive threads -> consecutive output columns)
    for (uint32_t idx = tid; idx < kSlots * (kP29Rows * 16u); idx += kThreads) {
        const uint32_t s  = idx / (kP29Rows * 16u);
        const uint32_t i  = idx % (kP29Rows * 16u);
        const uint32_t nt = s == 0u ? nt_s0 : nt_s1;
        if (nt == kNoTile) continue;
        const uint32_t m_l = i >> 4u, n_l = i & 15u;
        const uint32_t ri  = n_l * kP29Rows + m_l;
        float          v   = red[s][0][ri];
#pragma unroll
        for (uint32_t wv = 1; wv < kW; ++wv) v += red[s][wv][ri];
        const uint16_t bf = f32_to_bf16_rne(v);
        if (m_l < T) dyn_out[static_cast<uint64_t>(m_l) * N + static_cast<uint64_t>(nt) * 16u + n_l] = bf;
        if (conv) s_dk[s][m_l][n_l] = bf;
    }
    if (!conv) return;  // block-uniform: side-1 blocks are done
    lds_barrier();

    // ---- dyn_conv (branch 0) -> c_out + Q8_0, channels [256 bx, +256) of rows [0, 16): the P21 conv phase verbatim ----
    const uint32_t G32 = H / kGroup;
    for (uint32_t it = tid; it < 16u * 32u; it += kThreads) {
        const uint32_t m_l = it >> 5u;
        const uint32_t q   = it & 31u;
        const uint32_t t   = m_l;  // mt == 0
        const uint32_t c8  = bx * 256u + q * 8u;
        if (t >= T) {  // padded activation row (rows [T, 16))
            *reinterpret_cast<uint2*>(a8_out + static_cast<uint64_t>(t) * H + c8) = make_uint2(0u, 0u);
            if ((q & 3u) == 0u) as_out[(static_cast<uint64_t>(t >> 4) * G32 + (c8 >> 5)) * kMTile + (t & 15u)] = 0.0f;
            continue;
        }
        // t < T <= 8 => it == tid (pm == t, pc8 == c8): the prefetched vectors are this item's x / base_k.
        const uint64_t row_off = static_cast<uint64_t>(t) * H + c8;
        const float    dk0     = w15_bf16_to_f32(s_dk[0][m_l][q >> 1u]);  // == dyn[t, g], g = c8 >> 4 = 16 bx + (q >> 1)

        const float4 v0a = make_float4(bf_lo_f(v0u.x), bf_hi_f(v0u.x), bf_lo_f(v0u.y), bf_hi_f(v0u.y));
        const float4 v0b = make_float4(bf_lo_f(v0u.z), bf_hi_f(v0u.z), bf_lo_f(v0u.w), bf_hi_f(v0u.w));
        const float4 b0a = make_float4(bf_lo_f(b0u.x), bf_hi_f(b0u.x), bf_lo_f(b0u.y), bf_hi_f(b0u.y));
        const float4 b0b = make_float4(bf_lo_f(b0u.z), bf_hi_f(b0u.z), bf_lo_f(b0u.w), bf_hi_f(b0u.w));

        float4 acc0 = make_float4(b0a.x * v0a.x + dk0 * v0a.x, b0a.y * v0a.y + dk0 * v0a.y, b0a.z * v0a.z + dk0 * v0a.z,
                                  b0a.w * v0a.w + dk0 * v0a.w);
        float4 acc1 = make_float4(b0b.x * v0b.x + dk0 * v0b.x, b0b.y * v0b.y + dk0 * v0b.y, b0b.z * v0b.z + dk0 * v0b.z,
                                  b0b.w * v0b.w + dk0 * v0b.w);

        if (tap1) {  // == K_conv >= 2u && t_local > 0u for this item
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
        *reinterpret_cast<uint2*>(a8_out + row_off) = make_uint2(q0, q1);
        if ((q & 3u) == 0u) as_out[(static_cast<uint64_t>(t >> 4) * G32 + (c8 >> 5)) * kMTile + (t & 15u)] = d;
    }
}

template <uint32_t kW>
void launch_fused_p29(hipStream_t s, uint32_t gx, const void* a8, const void* as, const void* w, const void* ws, const void* x,
                      const void* base_k, void* dyn_out, void* c_out, void* a8_out, void* as_out, uint32_t T, uint32_t H,
                      uint32_t G, uint32_t K_conv, uint32_t seq_len, uint32_t n_conv, uint32_t n_blocks) {
    hipLaunchKernelGGL((k_p29_kp_dyn_conv_q8<kW>), dim3(gx, 1u, 1u), dim3(kSlots * kW * 32u, 1u, 1u), 0, s,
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
    // [P27] Q4_0 Profile A tile only (P25 / Q8_0 keep theirs).
    const bool     use_p27  = !use_p25 && w_bits == 4u && (q4_dflash_fuse_p27_mask() & k_dflash_p27::kP27Conv) != 0u;
    // [P29] nested inside the P27 decision (same counters + the P29 one): T <= 8 (one M tile) runs k_p29_kp_dyn_conv_q8.
    const bool     use_p29  = use_p27 && T <= k_dflash_p29::kP29MaxM && q4_dflash_q4_opt_p29_enabled();
    hipStream_t    s        = static_cast<hipStream_t>(hip_stream);
    if (use_p29) {
        const bool     w8 = p21_q4_waves(N, H) == 8u;
        const uint32_t gx = pad_gx_avoid_2048_stall(n_blocks, 1u, kSlots * (w8 ? 8u : 4u));
        if (w8) {
            launch_fused_p29<8u>(s, gx, a8, a_scales_f32, w_kp, w_kp_scales_f16, x_bf16, base_k_bf16, dyn_out_bf16, c_out_bf16,
                                 a8_out, a_scales_out_f32, T, H, G, K_conv, seq_len, n_conv, n_blocks);
        } else {
            launch_fused_p29<4u>(s, gx, a8, a_scales_f32, w_kp, w_kp_scales_f16, x_bf16, base_k_bf16, dyn_out_bf16, c_out_bf16,
                                 a8_out, a_scales_out_f32, T, H, G, K_conv, seq_len, n_conv, n_blocks);
        }
    } else if (use_p27) {
        const bool     w8 = p21_q4_waves(N, H) == 8u;
        const uint32_t gx = pad_gx_avoid_2048_stall(n_blocks, gy, kSlots * (w8 ? 8u : 4u));
        if (w8) {
            launch_fused<8u, false, false, true>(s, gx, gy, a8, a_scales_f32, w_kp, w_kp_scales_f16, x_bf16, base_k_bf16,
                                                 dyn_out_bf16, c_out_bf16, a8_out, a_scales_out_f32, T, H, G, K_conv, seq_len,
                                                 n_conv, n_blocks);
        } else {
            launch_fused<4u, false, false, true>(s, gx, gy, a8, a_scales_f32, w_kp, w_kp_scales_f16, x_bf16, base_k_bf16,
                                                 dyn_out_bf16, c_out_bf16, a8_out, a_scales_out_f32, T, H, G, K_conv, seq_len,
                                                 n_conv, n_blocks);
        }
    } else if (w_bits == 8u) {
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
        if (use_p27) q4_dflash_fuse_p27_bump_launch_for_internal();
        if (use_p29) q4_dflash_q4_opt_p29_bump_launch_for_internal();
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

// [P27] MAGNETO_Q4_DF_FUSE_P27 bit 16: k_p22_qkv_rope_ring<kW, Q4_0> with TWO tiles per wave per phase-1 pass on q / k heads.
// The P22 q / k head workgroup is the critical path (kVpw = kHeadTile / kSlots SERIAL passes of one tile per slot, 2 LDS-only
// barriers each, header note in qwen4_dflash.hpp). Here pass p (p < kVpw / 2) gives slot s the head-local tiles
// (2 p) kSlots + s ("half" 0) and (2 p + 1) kSlots + s (half 1) over the SAME split-K slice (q4_tile2_partial_p27: shared activation
// fragments, the two FMA chains are each exactly q4_tile_partial<kW>'s) => half the passes / barriers. Every tile's wave-ordered
// LDS sum, RNE BF16, s_x / qkv_out / V-ring writes and the whole rope phase are k_p22_qkv_rope_ring's verbatim; V workgroups keep
// their single one-tile pass (q4_tile_partial_p27); grid / units / padding are P22's (same launch_p22 sizing).
template <uint32_t kSlots, uint32_t kW>
union P27Lds {
    float red[2][kSlots][kW][256];  // 32 KiB (kSlots * kW == 16 waves, two tiles each)
    struct {
        float vec[kP22MTile][kHd];
        float ss[kP22MTile][4];
        float inv[kP22MTile];
    } rope;
};
static_assert(sizeof(P27Lds<2u, 8u>) == 32768u && sizeof(P27Lds<4u, 4u>) == 32768u, "red dominates the P27 union");
static_assert(sizeof(P27Lds<2u, 8u>) + kP22MTile * kHd * 2u <= 36u * 1024u, "P27 workgroup LDS <= 36 KiB");

template <uint32_t kW>
__global__ __launch_bounds__(kThreads) void k_p27_qkv_rope_ring(const P22Args args) {
    constexpr uint32_t kSlots = kBlkWaves / kW;      // 2 (kW = 8) / 4 (kW = 4)
    constexpr uint32_t kVpw   = kHeadTile / kSlots;  // P22 passes per q / k head == V workgroups per V head
    static_assert(kSlots * kW == kBlkWaves && (kHeadTile % kSlots) == 0u, "whole passes of whole tiles");
    static_assert((kVpw % 2u) == 0u, "q / k heads run kVpw / 2 dual-tile passes");

    __shared__ uint16_t           s_x[kP22MTile][kHd];  // BF16 bits of the head's 16 x 128 projection tile (q / k heads)
    __shared__ P27Lds<kSlots, kW> sh;

    const uint32_t bx = blockIdx.x;
    if (bx >= args.n_blocks) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t l = bx / args.units;
    const uint32_t u = bx - l * args.units;
    P22LayerDev    L = args.layer[0];
#pragma unroll
    for (uint32_t i = 1u; i < kP22MaxLayers; ++i) {
        if (i == l) L = args.layer[i];  // constant indices only (block-uniform select, no private copy)
    }
    const uint32_t M        = args.M;
    const uint32_t nqk      = args.nqe + args.nkv;
    const bool     is_v     = u >= nqk;  // block-uniform
    const uint32_t hs       = is_v ? nqk + (u - nqk) / kVpw : u;
    const uint32_t p0       = is_v ? (u - nqk) % kVpw : 0u;
    const uint32_t np       = is_v ? 1u : kVpw / 2u;
    const uint32_t ntl      = is_v ? kSlots : 2u * kSlots;  // tiles per pass
    const uint32_t mt       = blockIdx.y;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t slot     = wave / kW;
    const uint32_t wl       = wave - slot * kW;
    const uint32_t N        = (nqk + args.nkv) * kHd;
    const uint32_t kv_dim   = args.nkv * kHd;
    const uint32_t eff_pos0 = (args.d_step != nullptr) ? args.d_step[0] : args.pos0;  // DFlashStepParamsDev::anchor_pos

    // ---- phase 1: np passes (block-uniform loop, two LDS-only barriers per pass) ----
#pragma unroll 1
    for (uint32_t p = 0u; p < np; ++p) {
        if (is_v) {  // block-uniform: P22's single one-tile pass
            const uint32_t nt = hs * kHeadTile + p0 * kSlots + slot;
            p21::q4_tile_partial_p27<kW>(args.a8, args.as_t, L.w, L.ws, nt, mt, wl, lane, M, args.K, &sh.red[0][slot][wl][0]);
        } else {
            const uint32_t nt_a = hs * kHeadTile + (2u * p) * kSlots + slot;
            const uint32_t nt_b = hs * kHeadTile + (2u * p + 1u) * kSlots + slot;
            p21::q4_tile2_partial_p27<kW>(args.a8, args.as_t, L.w, L.ws, nt_a, nt_b, mt, wl, lane, M, args.K,
                                          &sh.red[0][slot][wl][0], &sh.red[1][slot][wl][0]);
        }
        p21::lds_barrier();
        for (uint32_t idx = tid; idx < ntl * 256u; idx += kThreads) {
            const uint32_t hb  = idx / (kSlots * 256u);  // half (0 for V)
            const uint32_t s   = (idx >> 8u) % kSlots;
            const uint32_t i   = idx & 255u;
            const uint32_t m_l = i >> 4u, n_l = i & 15u;
            const uint32_t ri  = n_l * 16u + m_l;
            float          v   = sh.red[hb][s][0][ri];
#pragma unroll
            for (uint32_t wv = 1; wv < kW; ++wv) v += sh.red[hb][s][wv][ri];
            const uint16_t bf  = p21::f32_to_bf16_rne(v);
            const uint32_t tl  = is_v ? (p0 * kSlots + s) : ((2u * p + hb) * kSlots + s);  // head-local tile
            const uint32_t col = tl * 16u + n_l;                                             // column inside the head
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

    // ---- q / k heads: k_p22_qkv_rope_ring's rope phase verbatim ----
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

// [P29] MAGNETO_Q4_DF_Q4_OPT_P29 (qwen4_dflash_q8.hpp (4)): k_p27_qkv_rope_ring<kW> for M <= 8 (one M tile, mt == 0), same grid /
// units / passes / tiles. Differences (values unchanged, 0-bit-diff):
//   * tile chains: q4_tile_partial_p27_trim / q4_tile2_partial_p27_trim = the P27 tile functions verbatim (same per-call register
//     double buffer => the P27 kernel's register footprint) with trimmed partials (rows 0..7): half the LDS stores / reduction items;
//     no state crosses a pass boundary (an earlier cross-pass prefetch of two dual stages spilled at 512 threads: removed);
//   * the RoPE phase covers rows 0..7 (2 items per thread), hoists d / norm_w[d] / pair / partner / sign / inv_freq (pure functions
//     of d) and lets every thread re-add its row's 4 wave partials (0-seeded ascending, == the legacy tid < 16 loop) instead of the
//     inv[] LDS round trip => one LDS-only barrier fewer ([P25]'s change). LDS 16 KiB union + 2 KiB s_x (P27: 32 + 4 KiB).
template <uint32_t kSlots, uint32_t kW>
union P29Lds {
    float red[2][kSlots][kW][p21::kP29Rows * 16u];  // 16 KiB (kSlots * kW == 16 waves, two tiles each, rows 0..7)
    struct {
        float vec[p21::kP29Rows][kHd];  // xn (the rotation partner operand), 4 KiB
        float ss[p21::kP29Rows][4];     // per-(row, 32-dim wave group) sum of squares
    } rope;
};
static_assert(sizeof(P29Lds<2u, 8u>) == 16384u && sizeof(P29Lds<4u, 4u>) == 16384u, "red dominates the P29 union");

template <uint32_t kW>
__global__ __launch_bounds__(kThreads) void k_p29_qkv_rope_ring(const P22Args args) {
    constexpr uint32_t kSlots  = kBlkWaves / kW;      // 2 (kW = 8) / 4 (kW = 4)
    constexpr uint32_t kVpw    = kHeadTile / kSlots;  // P22 passes per q / k head == V workgroups per V head
    constexpr uint32_t kRows   = p21::kP29Rows;       // 8
    constexpr uint32_t kTileN  = kRows * 16u;         // 128 partials per tile (rows 0..7)
    constexpr uint32_t kItems8 = (kRows * kHd) / kThreads;  // 2 rope items per thread (rows 0..7)
    static_assert(kSlots * kW == kBlkWaves && (kHeadTile % kSlots) == 0u, "whole passes of whole tiles");
    static_assert((kVpw % 2u) == 0u, "q / k heads run kVpw / 2 dual-tile passes");
    static_assert(kItems8 * kThreads == kRows * kHd, "rope phase covers the 8 x 128 head tile exactly");

    __shared__ uint16_t           s_x[kRows][kHd];  // BF16 bits of the head's 8 x 128 projection tile (q / k heads)
    __shared__ P29Lds<kSlots, kW> sh;

    const uint32_t bx = blockIdx.x;
    if (bx >= args.n_blocks) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t l = bx / args.units;
    const uint32_t u = bx - l * args.units;
    P22LayerDev    L = args.layer[0];
#pragma unroll
    for (uint32_t i = 1u; i < kP22MaxLayers; ++i) {
        if (i == l) L = args.layer[i];  // constant indices only (block-uniform select, no private copy)
    }
    const uint32_t M        = args.M;
    const uint32_t nqk      = args.nqe + args.nkv;
    const bool     is_v     = u >= nqk;  // block-uniform
    const uint32_t hs       = is_v ? nqk + (u - nqk) / kVpw : u;
    const uint32_t p0       = is_v ? (u - nqk) % kVpw : 0u;
    const uint32_t np       = is_v ? 1u : kVpw / 2u;
    const uint32_t ntl      = is_v ? kSlots : 2u * kSlots;  // tiles per pass
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t slot     = wave / kW;
    const uint32_t wl       = wave - slot * kW;
    const uint32_t N        = (nqk + args.nkv) * kHd;
    const uint32_t kv_dim   = args.nkv * kHd;
    const uint32_t eff_pos0 = (args.d_step != nullptr) ? args.d_step[0] : args.pos0;  // DFlashStepParamsDev::anchor_pos

    // ---- phase 1: np passes (block-uniform loop, two LDS-only barriers per pass) -- k_p27_qkv_rope_ring's structure verbatim: every
    //      stage / pointer / accumulator lives inside the per-pass tile call (no cross-pass state), trimmed partial store ----
#pragma unroll 1
    for (uint32_t p = 0u; p < np; ++p) {
        if (is_v) {  // block-uniform: P22's single one-tile pass
            const uint32_t nt = hs * kHeadTile + p0 * kSlots + slot;
            p21::q4_tile_partial_p27_trim<kW>(args.a8, args.as_t, L.w, L.ws, nt, wl, lane, M, args.K, &sh.red[0][slot][wl][0]);
        } else {
            const uint32_t nt_a = hs * kHeadTile + (2u * p) * kSlots + slot;
            const uint32_t nt_b = hs * kHeadTile + (2u * p + 1u) * kSlots + slot;
            p21::q4_tile2_partial_p27_trim<kW>(args.a8, args.as_t, L.w, L.ws, nt_a, nt_b, wl, lane, M, args.K,
                                               &sh.red[0][slot][wl][0], &sh.red[1][slot][wl][0]);
        }
        p21::lds_barrier();
        for (uint32_t idx = tid; idx < ntl * kTileN; idx += kThreads) {
            const uint32_t hb  = idx / (kSlots * kTileN);  // half (0 for V)
            const uint32_t s   = (idx / kTileN) % kSlots;
            const uint32_t i   = idx % kTileN;
            const uint32_t m_l = i >> 4u, n_l = i & 15u;
            const uint32_t ri  = n_l * kRows + m_l;
            float          v   = sh.red[hb][s][0][ri];
#pragma unroll
            for (uint32_t wv = 1; wv < kW; ++wv) v += sh.red[hb][s][wv][ri];
            const uint16_t bf  = p21::f32_to_bf16_rne(v);
            const uint32_t tl  = is_v ? (p0 * kSlots + s) : ((2u * p + hb) * kSlots + s);  // head-local tile
            const uint32_t col = tl * 16u + n_l;                                             // column inside the head
            const uint32_t row = m_l;                                                        // mt == 0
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

    // ---- q / k heads: k_p22_qkv_rope_ring's rope phase for rows 0..7 (item = tid + 512 k: row (tid >> 7) + 4 k, dim tid & 127) ----
    const uint32_t  head_dim = args.head_dim;
    const bool      is_q     = hs < args.nqe;
    const uint16_t* norm_w   = is_q ? args.q_norm : L.k_norm;
    const uint32_t  d        = tid & (kHd - 1u);
    const uint32_t  m_base   = tid / kHd;  // 0..3
    const float     nw_d     = p21::w15_bf16_to_f32(norm_w[d]);
    const uint32_t  n_waves  = (head_dim + 31u) >> 5u;
    const float     rope_theta = args.theta;
    const uint32_t  half_hd  = head_dim >> 1u;
    const uint32_t  pair_idx = d % half_hd;
    const uint32_t  partner  = (d < half_hd) ? (d + half_hd) : (d - half_hd);
    const float     sign     = (d < half_hd) ? -1.0f : 1.0f;
    const float     inv_freq = expf(-logf(rope_theta) * static_cast<float>(2u * pair_idx) / static_cast<float>(head_dim));
    const uint32_t  hk       = hs - args.nqe;  // k heads only

    float x[kItems8];
#pragma unroll
    for (uint32_t k = 0u; k < kItems8; ++k) {
        const uint32_t m_l = m_base + 4u * k;
        x[k]               = p21::w15_bf16_to_f32(s_x[m_l][d]);
        const float ss     = p22_wave_sum_f32(x[k] * x[k]);
        if (lane == 0u) sh.rope.ss[m_l][d >> 5u] = ss;
    }
    p21::lds_barrier();
    float xn[kItems8];
#pragma unroll
    for (uint32_t k = 0u; k < kItems8; ++k) {
        const uint32_t m_l = m_base + 4u * k;
        float          tot = 0.0f;
        for (uint32_t wv = 0u; wv < n_waves; ++wv) tot += sh.rope.ss[m_l][wv];
        const float inv     = rsqrtf(tot / static_cast<float>(head_dim) + args.eps);
        xn[k]               = x[k] * inv * nw_d;
        sh.rope.vec[m_l][d] = xn[k];
    }
    p21::lds_barrier();

    // NeoX half-split RoPE: pair (d, d + head_dim / 2)
#pragma unroll
    for (uint32_t k = 0u; k < kItems8; ++k) {
        const uint32_t m_l = m_base + 4u * k;
        const uint32_t m   = m_l;  // mt == 0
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
    // [P27] Q4_0 Profile A kernel only (P25 / Q8_0 keep theirs); same grid / block / units. One M tile only (gy == 1, M <= 16:
    // the draft block + decode-step ingest): a long prompt ingest (gy > 1, 100+ WGs) keeps P22's 20 KiB kernel (3 WGs / CU vs
    // 1 at 36 KiB). M is fixed per launch => HipGraph-invariant.
    const bool     use_p27 = !use_p25 && w_bits == 4u && gy == 1u &&
                         (q4_dflash_fuse_p27_mask() & k_dflash_p27::kP27Qkv) != 0u;
    // [P29] nested inside the P27 decision (same counters + the P29 one): M <= 8 runs k_p29_qkv_rope_ring (same grid / block).
    const bool     use_p29 = use_p27 && a.M <= k_dflash_p29::kP29MaxM && q4_dflash_q4_opt_p29_enabled();
    hipStream_t    s       = static_cast<hipStream_t>(hip_stream);
    const dim3     grid(gx, gy, 1u), block(kThreads, 1u, 1u);
    if (use_p29) {
        if (kw == 8u) {
            hipLaunchKernelGGL((k_p29_qkv_rope_ring<8u>), grid, block, 0, s, a);
        } else {
            hipLaunchKernelGGL((k_p29_qkv_rope_ring<4u>), grid, block, 0, s, a);
        }
    } else if (use_p27) {
        if (kw == 8u) {
            hipLaunchKernelGGL((k_p27_qkv_rope_ring<8u>), grid, block, 0, s, a);
        } else {
            hipLaunchKernelGGL((k_p27_qkv_rope_ring<4u>), grid, block, 0, s, a);
        }
    } else if (use_p25) {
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
        if (use_p27) q4_dflash_fuse_p27_bump_launch_for_internal();
        if (use_p29) q4_dflash_q4_opt_p29_bump_launch_for_internal();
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

// =================================================================================================================================
// [P29] MAGNETO_Q4_DF_Q4_OPT_P29: M <= 8 Q4_0 linear + gate|up|SwiGLU -> Q8_0 entry points (see qwen4_dflash_q8.hpp (4)).
// =================================================================================================================================
namespace magneto::qwen4::k_dflash_q8 {
// The legacy launchers (defined in qwen4_dflash.hip, same device library). Prototypes of models/qwen4/src/qwen4_dflash.hpp, which this
// device TU cannot include (it drags in the host graph): a signature mismatch is a LINK error (C++ mangling), never a silent ABI break.
int32_t launch_linear_q4_0(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4,
                           const void* w_scales_f16, void* out_bf16, uint32_t M, uint32_t N, uint32_t K);
int32_t launch_swiglu_gu_q4_0_to_q8(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4_gu,
                                    const void* w_scales_gu_f16, void* out_mid_q8, void* out_mid_q8_scales,
                                    uint32_t M, uint32_t I, uint32_t K);
} // namespace magneto::qwen4::k_dflash_q8

namespace magneto::qwen4::k_dflash_p29 {

namespace {

namespace p21 = ::magneto::qwen4::k_dflash_p21;  // tile chains, LDS barrier, BF16 helpers, stall padding

// == k_p27_q4_linear<kW> / k_q4_linear<kW> for M <= 8 (gy == 1, mt == 0): same grid (N / 16 tiles, stall-padded), same block (kW
// split-K waves), same per-wave chain values / order (q4_tile_partial_p29: the ping-pong P27 sequence), same wave-ordered LDS sum and
// RNE BF16 store; only the trimmed rows 0..7 of the partials go through LDS (rows >= M are never stored).
// [P32] kF32: store the raw wave-ordered F32 sum (out is a float[M, N]) instead of its RNE BF16 (MAGNETO_Q4_DF_TP2_F32_AR_P32).
template <uint32_t kW, bool kF32 = false>
__global__ __launch_bounds__(kW * 32u) void k_p29_q4_linear(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                            const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws,
                                                            void* __restrict__ out_v, uint32_t M, uint32_t N, uint32_t K) {
    constexpr uint32_t kRows  = p21::kP29Rows;
    constexpr uint32_t kTileN = kRows * 16u;  // partials per wave (n_local-major, rows 0..7)
    const uint32_t     nt     = blockIdx.x;
    if (nt * 16u >= N) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;

    __shared__ float red[kW][kTileN];  // [wave][n_local * 8 + m_local]
    p21::q4_tile_partial_p29<kW>(a8, as_t, w4, ws, nt, wave, lane, M, K, &red[wave][0]);
    p21::lds_barrier();
    for (uint32_t idx = threadIdx.x; idx < kTileN; idx += kW * 32u) {
        const uint32_t m_l = idx >> 4u, n_l = idx & 15u;  // consecutive threads -> consecutive output columns
        if (m_l < M) {  // padded rows are never stored (their sums are never read)
            const uint32_t ri = n_l * kRows + m_l;
            float          v  = red[0][ri];
#pragma unroll
            for (uint32_t w = 1u; w < kW; ++w) v += red[w][ri];
            const uint64_t o = static_cast<uint64_t>(m_l) * N + static_cast<uint64_t>(nt) * 16u + n_l;
            if constexpr (kF32) {
                static_cast<float*>(out_v)[o] = v;
            } else {
                static_cast<uint16_t*>(out_v)[o] = p21::f32_to_bf16_rne(v);
            }
        }
    }
}

// == k_p27_swiglu_gu_q8<kW> / k_q4_swiglu_gu_q8_w14<kW> for M <= 8 (gy == 1, mt == 0): same grid (one block per 32-column Q8_0 group,
// stall-padded), same block (4 units x kW waves; unit u -> tile u >> 1 of the group, matrix u & 1: 0 = gate rows [0, I), 1 = up rows
// [I, 2I)), same per-(tile, gate | up) chains (q4_tile_partial_p29). The epilogue is FUSED with the Q8_0 quantization: wave r (16
// waves = the 16 padded rows) holds row r with lane c = the column of the 32-column group (tile c >> 4, n_local = c & 15), i.e. the
// exact lane W14's quantizer reads s_mid[r][c] from; the lane computes that s_mid value itself (wave-ordered sums of gate and up,
// bf16 round, g / (1 + expf(-g)) * u, RNE) and the W14 quantizer runs on it unchanged (rows >= M: f = 0 => int8 0 / scale 0.0f).
// => out_q8 / out_as_t 0-bit-diff, ONE LDS-only barrier (W14 / P27: two), no s_mid.
template <uint32_t kW>
__global__ __launch_bounds__(4u * kW * 32u) void k_p29_swiglu_gu_q8(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                                    const uint8_t* __restrict__ w4,
                                                                    const uint16_t* __restrict__ ws, int8_t* __restrict__ out_q8,
                                                                    float* __restrict__ out_as_t, uint32_t M, uint32_t I,
                                                                    uint32_t K) {
    constexpr uint32_t kUnits = 4u;
    constexpr uint32_t kWaves = kUnits * kW;
    constexpr uint32_t kRows  = p21::kP29Rows;
    constexpr uint32_t kTileN = kRows * 16u;
    static_assert(kWaves == p21::kMTile, "one wave per padded M-tile row in the fused Q8_0 epilogue");
    const uint32_t g_out = blockIdx.x;
    if (g_out * 32u >= I) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t unit = wave / kW;          // 0 .. 3
    const uint32_t wl   = wave - unit * kW;  // split-K wave 0 .. kW - 1
    const uint32_t tile = unit >> 1u;        // 0: tile 2 g_out, 1: tile 2 g_out + 1
    const uint32_t nt   = ((unit & 1u) != 0u ? I / 16u : 0u) + 2u * g_out + tile;  // 16-row tile of the [2I, K] matrix

    __shared__ float red[kUnits][kW][kTileN];  // [unit][wave][n_local * 8 + m_local]: 8 KiB at kW = 4
    p21::q4_tile_partial_p29<kW>(a8, as_t, w4, ws, nt, wl, lane, M, K, &red[unit][wl][0]);
    p21::lds_barrier();

    // fused SwiGLU + W14 Q8_0 quantization: wave r = padded row r, lane = column of the 32-column group.
    const uint32_t r   = wave;
    const uint32_t s   = lane >> 4u;
    const uint32_t n_l = lane & 15u;
    float          f   = 0.0f;
    if (r < M) {  // wave-uniform; M <= 8 => r < 8: inside the trimmed partials
        const uint32_t ri = n_l * kRows + r;
        float          vg = red[2u * s][0][ri];
        float          vu = red[2u * s + 1u][0][ri];
#pragma unroll
        for (uint32_t w = 1u; w < kW; ++w) {
            vg += red[2u * s][w][ri];
            vu += red[2u * s + 1u][w][ri];
        }
        const float g  = p21::bf_lo_f(p21::f32_to_bf16_rne(vg));  // == bf16_round(vg)
        const float u  = p21::bf_lo_f(p21::f32_to_bf16_rne(vu));
        const float sv = g / (1.0f + expf(-g));
        f              = p21::bf_lo_f(p21::f32_to_bf16_rne(sv * u));  // == the s_mid BF16 the W14 quantizer reads back
    }
    float amax = fabsf(f);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float d   = amax / 127.0f;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    int         q   = __float2int_rn(f * inv);
    q               = q > 127 ? 127 : (q < -127 ? -127 : q);
    out_q8[static_cast<uint64_t>(r) * I + static_cast<uint64_t>(g_out) * p21::kGroup + lane] = static_cast<int8_t>(q);
    if (lane == 0u) out_as_t[static_cast<uint64_t>(g_out) * p21::kMTile + r] = d;  // mt == 0
}

// [P29W4] (1C) MAGNETO_Q4_DF_SWIGLU_W8_P29W4: == k_p29_swiglu_gu_q8<4u> bit for bit with 8 waves (256 threads) and 4 KiB LDS
// (vs 16 waves / 8 KiB). Same grid (one block per 32-column Q8_0 group, stall-padded at 8 waves), same 4 units (unit u -> tile
// u >> 1, matrix u & 1), same 4 split-K slices per unit, each computed by q4_tile_acc_p29w4 == the legacy wave's chain. Wave
// (unit, half): half 0 runs slices 0 then 1 and stores r0 + r1 (== `v = red[0]; v += red[1]`); half 1 runs slices 2 and 3, keeps
// both in registers and, after one LDS barrier, forms v = s01; v += r2; v += r3 (== the legacy ((r0 + r1) + r2) + r3 left fold,
// IEEE-strict TU, contraction off) into `fin`. After a second barrier the legacy fused SwiGLU + Q8_0 epilogue runs verbatim on
// fin, wave w handling padded rows w and w + 8 (rows >= M, i.e. all of 8..15: f = 0 => int8 0 / scale 0.0f).
__global__ __launch_bounds__(256) void k_p29w4_swiglu_gu_q8_w8(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                              const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws,
                                                              int8_t* __restrict__ out_q8, float* __restrict__ out_as_t,
                                                              uint32_t M, uint32_t I, uint32_t K) {
    constexpr uint32_t kW     = 4u;  // split-K slices of the replaced k_p29_swiglu_gu_q8<4u> (p29_swiglu_applies: kW == 4)
    constexpr uint32_t kUnits = 4u;
    constexpr uint32_t kRows  = p21::kP29Rows;
    constexpr uint32_t kTileN = kRows * 16u;
    const uint32_t     g_out  = blockIdx.x;
    if (g_out * 32u >= I) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t wave = threadIdx.x >> 5u;  // 0 .. 7
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t unit = wave >> 1u;       // 0 .. 3
    const uint32_t half = wave & 1u;        // 0: slices 0, 1; 1: slices 2, 3
    const uint32_t tile = unit >> 1u;       // 0: tile 2 g_out, 1: tile 2 g_out + 1
    const uint32_t nt   = ((unit & 1u) != 0u ? I / 16u : 0u) + 2u * g_out + tile;  // 16-row tile of the [2I, K] matrix
    const uint32_t fr   = lane & 15u;
    const uint32_t hh   = lane >> 4u;

    __shared__ float s01[kUnits][kTileN];  // 2 KiB: r0 + r1 per unit, [n_local * 8 + m_local]
    __shared__ float fin[kUnits][kTileN];  // 2 KiB: ((r0 + r1) + r2) + r3 per unit

    float acc_a[8], acc_b[8];
    p21::q4_tile_acc_p29w4<kW>(a8, as_t, w4, ws, nt, 2u * half, lane, M, K, acc_a);
    p21::q4_tile_acc_p29w4<kW>(a8, as_t, w4, ws, nt, 2u * half + 1u, lane, M, K, acc_b);
    if (half == 0u && fr < kRows) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            float v = acc_a[j];
            v += acc_b[j];
            s01[unit][(hh * 8u + j) * kRows + fr] = v;
        }
    }
    p21::lds_barrier();
    if (half == 1u && fr < kRows) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t ri = (hh * 8u + j) * kRows + fr;
            float          v  = s01[unit][ri];
            v += acc_a[j];
            v += acc_b[j];
            fin[unit][ri] = v;
        }
    }
    p21::lds_barrier();

    // fused SwiGLU + W14 Q8_0 quantization (k_p29_swiglu_gu_q8's epilogue verbatim): row r, lane = column of the 32-column group.
    const uint32_t s   = lane >> 4u;
    const uint32_t n_l = lane & 15u;
#pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t r = wave + pass * 8u;
        float          f = 0.0f;
        if (r < M) {  // wave-uniform; M <= 8 => r < 8
            const uint32_t ri = n_l * kRows + r;
            const float    vg = fin[2u * s][ri];
            const float    vu = fin[2u * s + 1u][ri];
            const float    g  = p21::bf_lo_f(p21::f32_to_bf16_rne(vg));
            const float    u  = p21::bf_lo_f(p21::f32_to_bf16_rne(vu));
            const float    sv = g / (1.0f + expf(-g));
            f                 = p21::bf_lo_f(p21::f32_to_bf16_rne(sv * u));
        }
        float amax = fabsf(f);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float d   = amax / 127.0f;
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        int         q   = __float2int_rn(f * inv);
        q               = q > 127 ? 127 : (q < -127 ? -127 : q);
        out_q8[static_cast<uint64_t>(r) * I + static_cast<uint64_t>(g_out) * p21::kGroup + lane] = static_cast<int8_t>(q);
        if (lane == 0u) out_as_t[static_cast<uint64_t>(g_out) * p21::kMTile + r] = d;  // mt == 0
    }
}

// [P29W6] (8a) MAGNETO_Q4_DF_SWIGLU_TP2_P29W6: == k_q4_swiglu_gu_q8_w14<8u> for M <= 8 (gy == 1, mt == 0) bit for bit, i.e. the
// k_p29_swiglu_gu_q8 design at kW = 8 (which cannot be instantiated directly: 4 units x 8 waves != 16 epilogue rows). Same grid (one
// block per 32-column Q8_0 group, stall-padded at 16 waves), same 4 units (unit u -> tile u >> 1, matrix u & 1: 0 = gate rows
// [0, I), 1 = up rows [I, 2I)). The 8 split-K slices of a unit are run by its 4 waves, wave wl doing slices wl and wl + 4 ONE
// AFTER THE OTHER through the unchanged q4_tile_partial_p29<8u> chain (each slice's zero-seeded acc is stored to its own LDS
// partial before the next slice starts: the P29 <4u> per-wave register footprint), so red[u][s] holds exactly W14<8u>'s wave-s
// partial of that (tile, matrix). The 8-way wave-ordered left fold (v = red[0]; v += red[1..7]) and the fused SwiGLU + Q8_0
// epilogue (wave r = padded row r, lane = column of the 32-column group) are k_p29_swiglu_gu_q8's verbatim. 16 KiB LDS, ONE
// LDS-only barrier (W14<8u>: four).
__global__ __launch_bounds__(512) void k_p29w6_swiglu_gu_q8_w8(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                               const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws,
                                                               int8_t* __restrict__ out_q8, float* __restrict__ out_as_t,
                                                               uint32_t M, uint32_t I, uint32_t K) {
    constexpr uint32_t kW            = 8u;  // split-K slices (== q4_waves(I, K) of the replaced W14<8u>)
    constexpr uint32_t kUnits        = 4u;
    constexpr uint32_t kWavesPerUnit = 4u;
    constexpr uint32_t kSlicesPerWave = kW / kWavesPerUnit;  // 2
    constexpr uint32_t kRows         = p21::kP29Rows;
    constexpr uint32_t kTileN        = kRows * 16u;
    static_assert(kUnits * kWavesPerUnit == p21::kMTile, "one wave per padded M-tile row in the fused Q8_0 epilogue");
    static_assert(kSlicesPerWave * kWavesPerUnit == kW, "every split-K slice is run by exactly one wave");
    const uint32_t g_out = blockIdx.x;
    if (g_out * 32u >= I) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t unit = wave / kWavesPerUnit;        // 0 .. 3
    const uint32_t wl   = wave - unit * kWavesPerUnit;  // 0 .. 3
    const uint32_t tile = unit >> 1u;                   // 0: tile 2 g_out, 1: tile 2 g_out + 1
    const uint32_t nt   = ((unit & 1u) != 0u ? I / 16u : 0u) + 2u * g_out + tile;  // 16-row tile of the [2I, K] matrix

    __shared__ float red[kUnits][kW][kTileN];  // [unit][slice][n_local * 8 + m_local]: 16 KiB
#pragma unroll 1
    for (uint32_t i = 0u; i < kSlicesPerWave; ++i) {  // sequential: one accumulator set live at a time
        const uint32_t sl = wl + i * kWavesPerUnit;
        p21::q4_tile_partial_p29<kW>(a8, as_t, w4, ws, nt, sl, lane, M, K, &red[unit][sl][0]);
    }
    p21::lds_barrier();

    // fused SwiGLU + W14 Q8_0 quantization (k_p29_swiglu_gu_q8's epilogue verbatim): wave r = padded row r, lane = column.
    const uint32_t r   = wave;
    const uint32_t s   = lane >> 4u;
    const uint32_t n_l = lane & 15u;
    float          f   = 0.0f;
    if (r < M) {  // wave-uniform; M <= 8 => r < 8: inside the trimmed partials
        const uint32_t ri = n_l * kRows + r;
        float          vg = red[2u * s][0][ri];
        float          vu = red[2u * s + 1u][0][ri];
#pragma unroll
        for (uint32_t w = 1u; w < kW; ++w) {
            vg += red[2u * s][w][ri];
            vu += red[2u * s + 1u][w][ri];
        }
        const float g  = p21::bf_lo_f(p21::f32_to_bf16_rne(vg));  // == bf16_round(vg)
        const float u  = p21::bf_lo_f(p21::f32_to_bf16_rne(vu));
        const float sv = g / (1.0f + expf(-g));
        f              = p21::bf_lo_f(p21::f32_to_bf16_rne(sv * u));  // == the s_mid BF16 the W14 quantizer reads back
    }
    float amax = fabsf(f);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float d   = amax / 127.0f;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    int         q   = __float2int_rn(f * inv);
    q               = q > 127 ? 127 : (q < -127 ? -127 : q);
    out_q8[static_cast<uint64_t>(r) * I + static_cast<uint64_t>(g_out) * p21::kGroup + lane] = static_cast<int8_t>(q);
    if (lane == 0u) out_as_t[static_cast<uint64_t>(g_out) * p21::kMTile + r] = d;  // mt == 0
}

} // namespace

int32_t launch_linear_q4_0_p29(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4,
                               const void* w_scales_f16, void* out_bf16, uint32_t M, uint32_t N, uint32_t K) {
    // P29 only where the legacy launcher would run its P27 kernel (P27 linear bit, W13 off, DF_KERN_P25 off) and M <= 8.
    const bool p29 = q4_dflash_q4_opt_p29_enabled() && p29_linear_applies(M, N, K) &&
                     (q4_dflash_fuse_p27_mask() & k_dflash_p27::kP27Linear) != 0u && !q4_dflash_w13_enabled() &&
                     !q4_dflash_kern_p25_enabled();
    if (!p29) {
        return k_dflash_q8::launch_linear_q4_0(hip_stream, a8, a_scales_f32, w4, w_scales_f16, out_bf16, M, N, K);
    }
    const uint32_t kw = p29_q4_waves(N, K);
    const uint32_t gx = p21::pad_gx_avoid_2048_stall(N / 16u, 1u, kw);
    hipStream_t    s  = static_cast<hipStream_t>(hip_stream);
    if (kw == 8u) {
        hipLaunchKernelGGL((k_p29_q4_linear<8u, false>), dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, s, static_cast<const int8_t*>(a8),
                           static_cast<const float*>(a_scales_f32), static_cast<const uint8_t*>(w4),
                           static_cast<const uint16_t*>(w_scales_f16), out_bf16, M, N, K);
    } else {
        hipLaunchKernelGGL((k_p29_q4_linear<4u, false>), dim3(gx, 1u, 1u), dim3(128u, 1u, 1u), 0, s, static_cast<const int8_t*>(a8),
                           static_cast<const float*>(a_scales_f32), static_cast<const uint8_t*>(w4),
                           static_cast<const uint16_t*>(w_scales_f16), out_bf16, M, N, K);
    }
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        q4_dflash_q4_opt_p29_bump_launch_for_internal();
        q4_dflash_fuse_p27_bump_launch_for_internal();  // it replaces the P27 linear launch
    }
    return static_cast<int32_t>(err);
}

// [P32] F32-output twin of the P29 linear (see qwen4_dflash_q8.hpp (9)). The P29 chain is bit-identical to every legacy Q4_0 chain, so
// it is used whatever the P27 / W13 / P25 knobs say; only the P29 knob + the shape gate guard it (no BF16 fallback kernel exists).
int32_t launch_linear_q4_0_f32_p32(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4,
                                   const void* w_scales_f16, void* out_f32, uint32_t M, uint32_t N, uint32_t K) {
    if (!q4_dflash_q4_opt_p29_enabled() || !p29_linear_applies(M, N, K) || out_f32 == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint32_t kw = p29_q4_waves(N, K);
    const uint32_t gx = p21::pad_gx_avoid_2048_stall(N / 16u, 1u, kw);
    hipStream_t    s  = static_cast<hipStream_t>(hip_stream);
    if (kw == 8u) {
        hipLaunchKernelGGL((k_p29_q4_linear<8u, true>), dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, s, static_cast<const int8_t*>(a8),
                           static_cast<const float*>(a_scales_f32), static_cast<const uint8_t*>(w4),
                           static_cast<const uint16_t*>(w_scales_f16), out_f32, M, N, K);
    } else {
        hipLaunchKernelGGL((k_p29_q4_linear<4u, true>), dim3(gx, 1u, 1u), dim3(128u, 1u, 1u), 0, s, static_cast<const int8_t*>(a8),
                           static_cast<const float*>(a_scales_f32), static_cast<const uint8_t*>(w4),
                           static_cast<const uint16_t*>(w_scales_f16), out_f32, M, N, K);
    }
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) q4_df_tp2_f32_ar_p32_bump_launch_for_internal();
    return static_cast<int32_t>(err);
}

int32_t launch_swiglu_gu_q4_0_to_q8_p29(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4_gu,
                                        const void* w_scales_gu_f16, void* out_mid_q8, void* out_mid_q8_scales, uint32_t M,
                                        uint32_t I, uint32_t K) {
    // [P29W6] (8a) kW == 8 shapes (the TP == 2 shard I = 3072): exactly where the legacy launcher runs k_q4_swiglu_gu_q8_w14<8u>
    // (DF_KERN_P25 off; kW == 8 never takes the P27 kernel) and M <= 8.
    if (q4_dflash_q4_opt_p29_enabled() && !q4_dflash_kern_p25_enabled() && qwen4_df_swiglu_tp2_p29w6_enabled() &&
        p29w6_swiglu_w8_applies(M, I, K)) {
        const uint32_t gx6 = p21::pad_gx_avoid_2048_stall(I / 32u, 1u, 16u);  // 16 waves per block
        hipLaunchKernelGGL((k_p29w6_swiglu_gu_q8_w8), dim3(gx6, 1u, 1u), dim3(512u, 1u, 1u), 0,
                           static_cast<hipStream_t>(hip_stream), static_cast<const int8_t*>(a8),
                           static_cast<const float*>(a_scales_f32), static_cast<const uint8_t*>(w4_gu),
                           static_cast<const uint16_t*>(w_scales_gu_f16), static_cast<int8_t*>(out_mid_q8),
                           static_cast<float*>(out_mid_q8_scales), M, I, K);
        // Only the P29W6 counter: the P29 counter keeps meaning "p29_swiglu_applies (kW == 4) launches" (test_p29_dflash_p2p.inc /
        // test_p29w4_dflash.inc assert on.p29 == p29_swiglu_applies(..) for the kW == 8 shape I = K = 2048).
        const hipError_t err6 = hipGetLastError();
        if (err6 == hipSuccess) q4_df_swiglu_tp2_p29w6_bump_launch_for_internal();
        return static_cast<int32_t>(err6);
    }
    // P29 only where the legacy launcher would run its P27 kernel (DF_KERN_P25 off, kW == 4, P27 swiglu bit) and M <= 8.
    const bool p29 =q4_dflash_q4_opt_p29_enabled() && p29_swiglu_applies(M, I, K) && !q4_dflash_kern_p25_enabled() &&
                     (q4_dflash_fuse_p27_mask() & k_dflash_p27::kP27Swiglu) != 0u;
    if (!p29) {
        return k_dflash_q8::launch_swiglu_gu_q4_0_to_q8(hip_stream, a8, a_scales_f32, w4_gu, w_scales_gu_f16, out_mid_q8,
                                                         out_mid_q8_scales, M, I, K);
    }
    if (qwen4_df_swiglu_w8_p29w4_enabled()) {  // [P29W4] (1C): same bytes, 8 waves / 4 KiB LDS
        const uint32_t gx8 = p21::pad_gx_avoid_2048_stall(I / 32u, 1u, 8u);
        hipLaunchKernelGGL((k_p29w4_swiglu_gu_q8_w8), dim3(gx8, 1u, 1u), dim3(256u, 1u, 1u), 0,
                           static_cast<hipStream_t>(hip_stream), static_cast<const int8_t*>(a8),
                           static_cast<const float*>(a_scales_f32), static_cast<const uint8_t*>(w4_gu),
                           static_cast<const uint16_t*>(w_scales_gu_f16), static_cast<int8_t*>(out_mid_q8),
                           static_cast<float*>(out_mid_q8_scales), M, I, K);
        const hipError_t err8 = hipGetLastError();
        if (err8 == hipSuccess) {
            q4_dflash_q4_opt_p29_bump_launch_for_internal();
            q4_dflash_fuse_p27_bump_launch_for_internal();
            q4_df_swiglu_w8_p29w4_bump_launch_for_internal();
        }
        return static_cast<int32_t>(err8);
    }
    const uint32_t gx = p21::pad_gx_avoid_2048_stall(I / 32u, 1u, 16u);  // 4 units x kW (4) waves per block
    hipLaunchKernelGGL((k_p29_swiglu_gu_q8<4u>), dim3(gx, 1u, 1u), dim3(512u, 1u, 1u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                       static_cast<const uint8_t*>(w4_gu), static_cast<const uint16_t*>(w_scales_gu_f16),
                       static_cast<int8_t*>(out_mid_q8), static_cast<float*>(out_mid_q8_scales), M, I, K);
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        q4_dflash_q4_opt_p29_bump_launch_for_internal();
        q4_dflash_fuse_p27_bump_launch_for_internal();  // it replaces the P27 swiglu launch (the W14 counter is qwen4_dflash.hip's)
    }
    return static_cast<int32_t>(err);
}

} // namespace magneto::qwen4::k_dflash_p29

// =================================================================================================================================
// [P29W2] MAGNETO_Q4_DF_HEAD_GREEDY_P29W2: greedy argmax head output kernels + the fused TP == 2 wait + merge_top16
// (see qwen4_dflash_q8.hpp (5)). Every kernel is ONE wave (32 threads): no workgroup barrier, no LDS, no private arrays.
// The SYSTEM-scope fences live ONLY in the P2P kernels (push: release before the flag store; merge / wait: one acquire after the
// spin), exactly the `k_dflash_p2p` protocol of qwen4_dflash.hip; the TP == 1 finalize has no fence at all.
// =================================================================================================================================
namespace magneto::qwen4 {

namespace {
std::atomic<int>      g_df_head_greedy_p29w2_override{-1};
std::atomic<uint64_t> g_df_head_greedy_p29w2_launches{0};
std::atomic<uint64_t> g_df_p2p_wait_merge_p29w2_launches{0};
} // namespace

void qwen4_set_df_head_greedy_p29w2_override_for_test(int mode) noexcept {
    g_df_head_greedy_p29w2_override.store((mode < 0 || mode > 2) ? -1 : mode, std::memory_order_relaxed);
}

int qwen4_df_head_greedy_p29w2_mode() noexcept {
    const int ov = g_df_head_greedy_p29w2_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int v = qwen4_df_head_greedy_p29w2_parse(std::getenv("MAGNETO_Q4_DF_HEAD_GREEDY_P29W2"));
    return v;
}

bool qwen4_df_head_greedy_p29w2_enabled() noexcept { return qwen4_df_head_greedy_p29w2_mode() > 0; }

uint64_t qwen4_df_head_greedy_p29w2_launches_for_test() noexcept {
    return g_df_head_greedy_p29w2_launches.load(std::memory_order_relaxed);
}

uint64_t qwen4_df_p2p_wait_merge_p29w2_launches_for_test() noexcept {
    return g_df_p2p_wait_merge_p29w2_launches.load(std::memory_order_relaxed);
}

void qwen4_reset_df_head_greedy_p29w2_launches_for_test() noexcept {
    g_df_head_greedy_p29w2_launches.store(0u, std::memory_order_relaxed);
    g_df_p2p_wait_merge_p29w2_launches.store(0u, std::memory_order_relaxed);
}

} // namespace magneto::qwen4

namespace magneto::qwen4::k_dflash_p29w2 {

namespace {

constexpr float    kMergeFloor = -3.0e38f;  // == k_dflash_p2p's merge floor (non-finite after the multiplier)
constexpr uint64_t kErrSpin    = 1u;        // == k_dflash_p2p's ctrl[2] spin-timeout bit
constexpr uint64_t kAmValsOff  = 64u;       // vals inside a parity slot: [i32 ids[16] @ 0 | f32 vals[16] @ 64]
static_assert(kAmValsOff == uint64_t(kAmMaxRows) * 4u && kAmSlotBytes == 2u * kAmValsOff, "parity slot = [ids[16] | vals[16]]");

// == k_dflash_p2p release_system / acquire_system (qwen4_dflash.hip).
__device__ __forceinline__ void release_system() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");  // "" = system scope: s_wait_storecnt 0 + global_wb SYS
#else
    __threadfence_system();
#endif
}

__device__ __forceinline__ void acquire_system() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");  // system scope: invalidate so later loads see the peer's writes
#else
    __threadfence_system();
#endif
}

// == k_dflash_p2p::p2p_spin_until (bounded spin: ctrl[2] |= 1 and stop; the caller still advances ctrl[1]).
template <int kPollOrder>
__device__ __forceinline__ void spin_until(uint64_t* local_flag, uint64_t* ctrl, uint64_t expect, uint64_t spin_limit) {
    uint64_t spins = 0u;
    while (__hip_atomic_load(local_flag, kPollOrder, __HIP_MEMORY_SCOPE_SYSTEM) < expect) {
        __builtin_amdgcn_s_sleep(1);
        if (spin_limit != 0u && ++spins >= spin_limit) {
            ctrl[2] |= kErrSpin;
            break;
        }
    }
}

// The wait half of k_dflash_p2p_wait_flag, called by the WHOLE wave: lane 0 spins (relaxed or acquire polling), then every lane
// issues the SYSTEM acquire after reconvergence and lane 0 advances ctrl[1]. `expect` (= ctrl[1] + 1) was read by every lane
// before this call, so the store cannot race any lane's read.
__device__ __forceinline__ void wait_epoch(uint64_t* local_flag, uint64_t* ctrl, uint64_t expect, uint64_t spin_limit,
                                           uint32_t relax) {
    if (threadIdx.x == 0u) {
        if (relax != 0u) {
            spin_until<__ATOMIC_RELAXED>(local_flag, ctrl, expect, spin_limit);
        } else {
            spin_until<__ATOMIC_ACQUIRE>(local_flag, ctrl, expect, spin_limit);
        }
    }
    acquire_system();
    if (threadIdx.x == 0u) ctrl[1] = expect;
}

// One candidate of k_dflash_cand_select(temp 0, rank 0) built from a per-rank (id, raw) pair (see qwen4_dflash_q8.hpp (5)):
// v = raw * mult (TP == 2: non-finite -> -3.0e38f, == merge_sanitize), l = softcap_f32(v), gid = id + off. Returns validity
// (cand_select: vid >= 0, vid < vocab_cb when vocab_cb != 0, finite logit).
__device__ __forceinline__ bool greedy_cand(int32_t id, float raw, int32_t off, float mult, float softcap, uint32_t vocab,
                                            bool floor_nonfinite, float& l, int32_t& gid) {
    float v = raw * mult;
    if (floor_nonfinite && !__builtin_isfinite(v)) v = kMergeFloor;
    l   = (softcap > 0.0f) ? softcap * tanhf(v / softcap) : v;  // == softcap_f32 (cap * tanhf(x / cap)), contraction off
    gid = id + off;
    return gid >= 0 && (vocab == 0u || static_cast<uint32_t>(gid) < vocab) && __builtin_isfinite(l);
}

// df_cand_better for finite logits: larger logit, ties -> lower global id.
__device__ __forceinline__ bool greedy_better(float la, int32_t ga, float lb, int32_t gb) {
    if (la != lb) return la > lb;
    return ga < gb;
}

// Emission of cand_select's greedy loop for rows [0, M) (lane = row; `best` = that row's selected id): stop right after the first
// row whose id is eos_token_id (unless ignore_eos), ids / probs (1.0f) for rows < out_k, out_k. Rows >= out_k are not written.
// Called by the whole wave (ballot).
__device__ __forceinline__ void greedy_emit(bool row, int32_t best, int32_t eos, uint32_t ignore_eos, uint32_t M,
                                            uint32_t* __restrict__ out_k, int32_t* __restrict__ out_ids,
                                            float* __restrict__ out_probs) {
    const uint32_t lane = threadIdx.x;
    const bool     stop = row && ignore_eos == 0u && best == eos;
    const uint64_t m    = static_cast<uint64_t>(__ballot(stop ? 1 : 0));
    const uint32_t nk   = (m != 0u) ? static_cast<uint32_t>(__builtin_ctzll(m)) + 1u : M;
    if (lane < nk) {
        out_ids[lane]   = best;
        out_probs[lane] = 1.0f;
    }
    if (lane == 0u) *out_k = nk;
}

// TP == 1: rank 0's argmax pairs -> packed selector output.
__global__ __launch_bounds__(32) void k_dflash_greedy_finalize_p29w2(const int32_t* __restrict__ ids0, const float* __restrict__ vals0,
                                                                     int32_t off0, float mult, float softcap, uint32_t vocab,
                                                                     int32_t eos, uint32_t ignore_eos, uint32_t M,
                                                                     uint32_t* __restrict__ out_k, int32_t* __restrict__ out_ids,
                                                                     float* __restrict__ out_probs) {
    const uint32_t lane = threadIdx.x;
    const bool     row  = lane < M;
    int32_t        best = 0;  // cand_select's initial best_vid (no valid candidate => id 0)
    if (row) {
        float     l   = 0.0f;
        int32_t   gid = 0;
        const bool ok = greedy_cand(ids0[lane], vals0[lane], off0, mult, softcap, vocab, false, l, gid);
        if (ok) best = gid;
    }
    greedy_emit(row, best, eos, ignore_eos, M, out_k, out_ids, out_probs);
}

// TP == 2, rank 1: argmax pairs -> rank 0's parity slot, then the epoch (== k_dflash_p2p_push_top16 + signal_peer).
__global__ __launch_bounds__(32) void k_dflash_p2p_push_argmax_p29w2(const int32_t* __restrict__ ids, const float* __restrict__ vals,
                                                                     uint32_t M, uint8_t* peer_recv, uint64_t* ctrl) {
    const uint32_t lane  = threadIdx.x;
    const uint64_t epoch = ctrl[0] + 1u;  // every lane reads it before lane 0 advances it below
    uint8_t* const slot  = peer_recv + kAmFlagBytes + (epoch & 1u) * kAmSlotBytes;
    if (lane < M) {
        reinterpret_cast<int32_t*>(slot)[lane]            = ids[lane];
        reinterpret_cast<float*>(slot + kAmValsOff)[lane] = vals[lane];
    }
    release_system();  // this wave's posted payload writes are complete and visible system-wide
    if (lane == 0u) {
        __hip_atomic_store(reinterpret_cast<uint64_t*>(peer_recv), epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        ctrl[0] = epoch;
    }
}

// TP == 2, rank 0: wait for rank 1's epoch, then merge both ranks' argmax per row -> packed selector output.
__global__ __launch_bounds__(32) void k_dflash_p2p_merge_argmax_p29w2(
    const int32_t* __restrict__ ids0, const float* __restrict__ vals0, int32_t off0, uint8_t* recv, int32_t off1, uint64_t* ctrl,
    uint64_t spin_limit, uint32_t relax, float mult, float softcap, uint32_t vocab, int32_t eos, uint32_t ignore_eos, uint32_t M,
    uint32_t* __restrict__ out_k, int32_t* __restrict__ out_ids, float* __restrict__ out_probs) {
    const uint32_t lane   = threadIdx.x;
    const bool     row    = lane < M;
    const uint64_t expect = ctrl[1] + 1u;
    // rank 0's own pairs (written by earlier launches of this stream) are read before the spin
    int32_t id0 = 0;
    float   v0  = 0.0f;
    if (row) {
        id0 = ids0[lane];
        v0  = vals0[lane];
    }
    wait_epoch(reinterpret_cast<uint64_t*>(recv), ctrl, expect, spin_limit, relax);
    const uint8_t* const slot = recv + kAmFlagBytes + (expect & 1u) * kAmSlotBytes;
    int32_t              best = 0;  // cand_select's initial best_vid
    if (row) {
        const int32_t id1 = reinterpret_cast<const int32_t*>(slot)[lane];
        const float   v1  = reinterpret_cast<const float*>(slot + kAmValsOff)[lane];
        float         l0 = 0.0f, l1 = 0.0f;
        int32_t       g0 = 0, g1 = 0;
        const bool    ok0 = greedy_cand(id0, v0, off0, mult, softcap, vocab, true, l0, g0);
        const bool    ok1 = greedy_cand(id1, v1, off1, mult, softcap, vocab, true, l1, g1);
        if (ok0) best = g0;
        if (ok1 && (!ok0 || greedy_better(l1, g1, l0, g0))) best = g1;
    }
    greedy_emit(row, best, eos, ignore_eos, M, out_k, out_ids, out_probs);
}

// == k_dflash_p2p merge_sanitize / merge_before (qwen4_dflash.hip), verbatim.
__device__ __forceinline__ float merge_sanitize(float v, float mult) {
    const float x = v * mult;
    return __builtin_isfinite(x) ? x : kMergeFloor;
}

__device__ __forceinline__ bool merge_before(float va, int32_t ia, uint32_t sa, float vb, int32_t ib, uint32_t sb) {
    if (va > vb) return true;
    if (vb > va) return false;
    if (ia != ib) return ia < ib;
    return sa < sb;
}

// == k_dflash_p2p_wait_flag + k_dflash_p2p_merge_top16 (grid k -> rows looped by the one wave; per-row body verbatim).
__global__ __launch_bounds__(32) void k_dflash_p2p_wait_merge_top16_p29w2(
    uint64_t* local_flag, uint64_t* ctrl, uint64_t spin_limit, uint32_t relax, const int32_t* __restrict__ ids0,
    const float* __restrict__ vals0, int32_t base0, const int32_t* __restrict__ ids1, const float* __restrict__ vals1, int32_t base1,
    uint32_t n_remote, float mult, int32_t* __restrict__ out_ids, float* __restrict__ out_vals, uint32_t k) {
    const uint64_t expect = ctrl[1] + 1u;
    wait_epoch(local_flag, ctrl, expect, spin_limit, relax);

    const uint32_t lane   = threadIdx.x;
    const bool     remote = lane >= kTop16;
    const uint32_t j      = lane & (kTop16 - 1u);
    const bool     valid  = !remote || n_remote == kTop16;
    for (uint32_t row = 0u; row < k; ++row) {
        const uint64_t o  = static_cast<uint64_t>(row) * kTop16 + j;
        float          v  = kMergeFloor;
        int32_t        id = 0;
        if (valid) {
            v  = merge_sanitize(remote ? vals1[o] : vals0[o], mult);
            id = (remote ? ids1[o] : ids0[o]) + (remote ? base1 : base0);
        }
        uint32_t rank = 0u;
#pragma unroll
        for (uint32_t s = 0u; s < 32u; ++s) {
            const float   vs = __shfl(v, static_cast<int>(s));
            const int32_t is = __shfl(id, static_cast<int>(s));
            const bool    vd = (s < kTop16) || n_remote == kTop16;
            if (vd && s != lane && merge_before(vs, is, s, v, id, lane)) ++rank;
        }
        if (valid && rank < kTop16) {
            out_ids[static_cast<uint64_t>(row) * kTop16 + rank]  = id;
            out_vals[static_cast<uint64_t>(row) * kTop16 + rank] = v;
        }
    }
}

} // namespace

int32_t launch_dflash_greedy_finalize_p29w2(void* hip_stream, const void* ids0_i32, const void* vals0_f32, int32_t id_offset0,
                                            float output_multiplier, float softcap, uint32_t vocab, int32_t eos_token_id,
                                            uint32_t ignore_eos, uint32_t M, void* out_k_u32, void* out_ids_i32,
                                            void* out_probs_f32) {
    if (M == 0u || M > kAmMaxRows || ids0_i32 == nullptr || vals0_f32 == nullptr || out_k_u32 == nullptr ||
        out_ids_i32 == nullptr || out_probs_f32 == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL((k_dflash_greedy_finalize_p29w2), dim3(1u), dim3(32u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<const int32_t*>(ids0_i32), static_cast<const float*>(vals0_f32), id_offset0, output_multiplier,
                       softcap, vocab, eos_token_id, ignore_eos, M, static_cast<uint32_t*>(out_k_u32),
                       static_cast<int32_t*>(out_ids_i32), static_cast<float*>(out_probs_f32));
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) g_df_head_greedy_p29w2_launches.fetch_add(1u, std::memory_order_relaxed);
    return static_cast<int32_t>(err);
}

int32_t launch_dflash_p2p_push_argmax_p29w2(void* hip_stream, const void* ids_i32, const void* vals_f32, uint32_t M,
                                            void* peer_recv, void* ctrl_u64) {
    if (M == 0u || M > kAmMaxRows || ids_i32 == nullptr || vals_f32 == nullptr || peer_recv == nullptr || ctrl_u64 == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL((k_dflash_p2p_push_argmax_p29w2), dim3(1u), dim3(32u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<const int32_t*>(ids_i32), static_cast<const float*>(vals_f32), M,
                       static_cast<uint8_t*>(peer_recv), static_cast<uint64_t*>(ctrl_u64));
    return static_cast<int32_t>(hipGetLastError());
}

int32_t launch_dflash_p2p_merge_argmax_p29w2(void* hip_stream, const void* ids0_i32, const void* vals0_f32, int32_t id_offset0,
                                             const void* local_recv, int32_t id_offset1, void* ctrl_u64, uint64_t spin_limit,
                                             uint32_t relax, float output_multiplier, float softcap, uint32_t vocab,
                                             int32_t eos_token_id, uint32_t ignore_eos, uint32_t M, void* out_k_u32,
                                             void* out_ids_i32, void* out_probs_f32) {
    if (M == 0u || M > kAmMaxRows || ids0_i32 == nullptr || vals0_f32 == nullptr || local_recv == nullptr ||
        ctrl_u64 == nullptr || out_k_u32 == nullptr || out_ids_i32 == nullptr || out_probs_f32 == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL((k_dflash_p2p_merge_argmax_p29w2), dim3(1u), dim3(32u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<const int32_t*>(ids0_i32), static_cast<const float*>(vals0_f32), id_offset0,
                       static_cast<uint8_t*>(const_cast<void*>(local_recv)), id_offset1, static_cast<uint64_t*>(ctrl_u64),
                       spin_limit, relax, output_multiplier, softcap, vocab, eos_token_id, ignore_eos, M,
                       static_cast<uint32_t*>(out_k_u32), static_cast<int32_t*>(out_ids_i32), static_cast<float*>(out_probs_f32));
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) g_df_head_greedy_p29w2_launches.fetch_add(1u, std::memory_order_relaxed);
    return static_cast<int32_t>(err);
}

int32_t launch_dflash_p2p_wait_merge_top16_p29w2(void* hip_stream, const void* local_flag_u64, void* ctrl_u64, uint64_t spin_limit,
                                                 uint32_t relax, const void* ids0_i32, const void* vals0_f32, int32_t base0,
                                                 const void* ids1_i32, const void* vals1_f32, int32_t base1, uint32_t n_remote,
                                                 float output_multiplier, void* out_ids_i32, void* out_vals_f32, uint32_t k) {
    if ((n_remote != 0u && n_remote != kTop16) || k > kAmMaxRows || local_flag_u64 == nullptr || ctrl_u64 == nullptr ||
        (k > 0u && (ids0_i32 == nullptr || vals0_f32 == nullptr || out_ids_i32 == nullptr || out_vals_f32 == nullptr ||
                    (n_remote == kTop16 && (ids1_i32 == nullptr || vals1_f32 == nullptr))))) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL((k_dflash_p2p_wait_merge_top16_p29w2), dim3(1u), dim3(32u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<uint64_t*>(const_cast<void*>(local_flag_u64)), static_cast<uint64_t*>(ctrl_u64), spin_limit,
                       relax, static_cast<const int32_t*>(ids0_i32), static_cast<const float*>(vals0_f32), base0,
                       static_cast<const int32_t*>(ids1_i32), static_cast<const float*>(vals1_f32), base1, n_remote,
                       output_multiplier, static_cast<int32_t*>(out_ids_i32), static_cast<float*>(out_vals_f32), k);
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) g_df_p2p_wait_merge_p29w2_launches.fetch_add(1u, std::memory_order_relaxed);
    return static_cast<int32_t>(err);
}

} // namespace magneto::qwen4::k_dflash_p29w2

// =================================================================================================================================
// [P29W4] (1B) MAGNETO_Q4_DF_SEL_FAST_P29W4: k_dflash_p2p_wait_merge_top16_p29w2 + k_dflash_cand_select (greedy, batch 1, top_k 16,
// K_draft <= 8) in ONE 256-thread launch (see qwen4_dflash_q8.hpp (6)).
// =================================================================================================================================
namespace magneto::qwen4::k_dflash_p29w4 {

namespace {

namespace w2  = ::magneto::qwen4::k_dflash_p29w2;  // merge_sanitize / merge_before / spin_until / acquire_system (verbatim)
namespace p21 = ::magneto::qwen4::k_dflash_p21;    // lds_barrier (LDS-only, g_inv = 0)

// == core attn_common.cuh is_finite_f32 / bf16_to_f32 / ld_bf4 (bf_lo / bf_hi) / dot4_f32 (IEEE-strict TU, contraction off).
__device__ __forceinline__ bool  sel_finite(float x) { return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u; }
__device__ __forceinline__ float sel_bf16(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

__device__ __forceinline__ float4 sel_ld_bf4(const uint16_t* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        const uint2 p = *reinterpret_cast<const uint2*>(ptr);
        return make_float4(__uint_as_float(p.x << 16), __uint_as_float(p.x & 0xFFFF0000u), __uint_as_float(p.y << 16),
                           __uint_as_float(p.y & 0xFFFF0000u));
    }
    return make_float4(sel_bf16(ptr[0]), sel_bf16(ptr[1]), sel_bf16(ptr[2]), sel_bf16(ptr[3]));
}

__device__ __forceinline__ float sel_dot4(float4 a, float4 b) {
    float s = a.x * b.x;
    s       = fmaf(a.y, b.y, s);
    s       = fmaf(a.z, b.z, s);
    s       = fmaf(a.w, b.w, s);
    return s;
}

// cand_select's greedy best-candidate order over (valid, logit, id, slot): valid first, larger logit, lower id (df_cand_better on
// finite logits), lower slot (the sequential scan keeps the FIRST slot among exact (logit, id) ties). A strict total order on
// distinct valid slots => an xor butterfly with it leaves every lane holding the scan's winner.
__device__ __forceinline__ bool sel_better(bool oa, float la, int32_t va, uint32_t ja, bool ob, float lb, int32_t vb, uint32_t jb) {
    if (oa != ob) return oa;
    if (!oa) return ja < jb;  // both invalid: any fixed order (the caller overrides when no slot is valid)
    if (la != lb) return la > lb;
    if (va != vb) return va < vb;
    return ja < jb;
}

// Block 256 = 8 waves, grid 1. Phases:
//   wait   : wave 0 reads ctrl[1]; lane 0 spins (relaxed / acquire polling, bounded => ctrl[2] |= 1); LDS barrier; EVERY thread
//            issues the SYSTEM acquire (all waves read the peer's top-16); thread 0 stores ctrl[1] = expect.
//   merge  : wave w < k merges row w exactly like k_dflash_p2p_wait_merge_top16_p29w2 (per-lane rank by 32 shuffles) and writes the
//            merged row to out_cids / out_cvals (cand_ids_dev_ / cand_base_dev_: the P25 tree table and the P23 probe re-read them)
//            AND to LDS (the selector below reads the LDS copy: same bits, no cross-wave global read-after-write).
//   select : k_dflash_cand_select's step loop for b = 0 (3 LDS barriers per step, like the reference): s_ph = pred_cb[prev] *
//            hidden_proj[s] per thread; per (candidate j = tid >> 4, lane16) the same strided dot4 chain + 16-lane xor butterfly;
//            softcap; then wave 0 replaces the reference's serial thread-0 loops: fmaxf butterfly (max_l), argmax butterfly
//            (sel_better), expf per lane + the 16-term left fold sum_e in slot order (shuffles), prob_conf, the eff_tau / cum_cut
//            stop rule, out_ids / out_probs / out_k / s_prev written by lane 0.
__global__ __launch_bounds__(256) void k_dflash_p2p_wait_merge_select_p29w4(
    uint64_t* local_flag, uint64_t* ctrl, uint64_t spin_limit, uint32_t relax, const int32_t* __restrict__ ids0,
    const float* __restrict__ vals0, int32_t base0, const int32_t* __restrict__ ids1, const float* __restrict__ vals1, int32_t base1,
    uint32_t n_remote, float mult, int32_t* __restrict__ out_cids, float* __restrict__ out_cvals, uint32_t k, DfSelArgsP29W4 a) {
    constexpr uint32_t kT   = w2::kTop16;
    const uint32_t     tid  = threadIdx.x;
    const uint32_t     wave = tid >> 5u;
    const uint32_t     lane = tid & 31u;

    __shared__ int32_t  s_cid[kSelMaxRowsP29W4][kT];  // merged top-16 ids  (== out_cids rows)
    __shared__ float    s_cv[kSelMaxRowsP29W4][kT];   // merged top-16 vals (== out_cvals rows)
    __shared__ __attribute__((aligned(16))) float s_ph[kSelMaxRankP29W4];  // read as float4
    __shared__ float    s_lg[kT];
    __shared__ int32_t  s_vid[kT];
    __shared__ int32_t  s_prev;
    __shared__ uint32_t s_stop;

    // ---- wait (== w2::wait_epoch, extended to the whole workgroup)
    uint64_t expect = 0u;
    if (wave == 0u) {
        expect = ctrl[1] + 1u;  // every lane of wave 0 reads it before thread 0 advances it (after the barrier)
        if (lane == 0u) {
            if (relax != 0u) {
                w2::spin_until<__ATOMIC_RELAXED>(local_flag, ctrl, expect, spin_limit);
            } else {
                w2::spin_until<__ATOMIC_ACQUIRE>(local_flag, ctrl, expect, spin_limit);
            }
        }
    }
    p21::lds_barrier();
    w2::acquire_system();
    if (tid == 0u) ctrl[1] = expect;

    // ---- merge_top16: wave w = row w (the P29W2 per-row body verbatim)
    if (wave < k) {
        const uint32_t row    = wave;
        const bool     remote = lane >= kT;
        const uint32_t j      = lane & (kT - 1u);
        const bool     valid  = !remote || n_remote == kT;
        const uint64_t o      = static_cast<uint64_t>(row) * kT + j;
        float          v      = w2::kMergeFloor;
        int32_t        id     = 0;
        if (valid) {
            v  = w2::merge_sanitize(remote ? vals1[o] : vals0[o], mult);
            id = (remote ? ids1[o] : ids0[o]) + (remote ? base1 : base0);
        }
        uint32_t pos = 0u;
#pragma unroll
        for (uint32_t s = 0u; s < 32u; ++s) {
            const float   vs = __shfl(v, static_cast<int>(s));
            const int32_t is = __shfl(id, static_cast<int>(s));
            const bool    vd = (s < kT) || n_remote == kT;
            if (vd && s != lane && w2::merge_before(vs, is, s, v, id, lane)) ++pos;
        }
        if (valid && pos < kT) {
            out_cids[static_cast<uint64_t>(row) * kT + pos]  = id;
            out_cvals[static_cast<uint64_t>(row) * kT + pos] = v;
            s_cid[row][pos]                                   = id;
            s_cv[row][pos]                                    = v;
        }
    }

    // ---- cand_select (b = 0, d_step_params == nullptr, not sampled, top_k == 16, out_cand_probs == nullptr)
    const int32_t*  anchor  = static_cast<const int32_t*>(a.anchor_ids);
    const float*    hproj   = static_cast<const float*>(a.hidden_proj);
    const uint16_t* pred_cb = static_cast<const uint16_t*>(a.pred_cb);
    const uint16_t* succ_cb = static_cast<const uint16_t*>(a.succ_cb);
    int32_t*        out_ids = static_cast<int32_t*>(a.out_ids);
    float*          out_pr  = static_cast<float*>(a.out_probs);
    uint32_t*       out_k   = static_cast<uint32_t*>(a.out_k);
    const uint32_t  rank    = a.rank;
    const bool      ig_eos  = (a.ignore_eos_mask & 1u) != 0u;
    const bool      need_cf = (a.step_tau > 0.0f) || (a.cum_cut > 0.0f);  // need_full / sampled are false here
    const uint32_t  cand_j  = tid >> 4u;
    const uint32_t  lane16  = tid & 15u;
    if (tid == 0u) {
        s_prev   = (anchor != nullptr) ? anchor[0] : 0;
        s_stop   = 0u;
        out_k[0] = 0u;
    }
    p21::lds_barrier();  // also publishes the merged rows (s_cid / s_cv)

    float running_cum = 1.0f;  // used by wave 0 only (uniform across its lanes)
    for (uint32_t s = 0u; s < k; ++s) {
        const int32_t prev_id = s_prev;
        const bool    prev_ok = (prev_id >= 0) && (a.vocab_cb == 0u || static_cast<uint32_t>(prev_id) < a.vocab_cb);
        const float   pv = (tid < rank && prev_ok) ? sel_bf16(pred_cb[static_cast<uint64_t>(prev_id) * rank + tid]) : 0.0f;
        const float   hv = (tid < rank) ? hproj[static_cast<uint64_t>(s) * rank + tid] : 0.0f;
        s_ph[tid]        = pv * hv;
        p21::lds_barrier();

        const int32_t vid    = s_cid[s][cand_j];
        const bool    vid_ok = (vid >= 0) && (a.vocab_cb == 0u || static_cast<uint32_t>(vid) < a.vocab_cb);
        float         dt     = 0.0f;
        if (vid_ok && rank != 0u) {
            const uint16_t* srow = succ_cb + static_cast<uint64_t>(vid) * rank;
            for (uint32_t off = lane16 * 4u; off < rank; off += 64u) {
                dt += sel_dot4(sel_ld_bf4(srow + off), *reinterpret_cast<const float4*>(s_ph + off));
            }
        }
        dt += __shfl_xor(dt, 1, 32);
        dt += __shfl_xor(dt, 2, 32);
        dt += __shfl_xor(dt, 4, 32);
        dt += __shfl_xor(dt, 8, 32);
        if (lane16 == 0u) {
            s_vid[cand_j] = vid_ok ? vid : -1;
            if (!vid_ok) {
                s_lg[cand_j] = -INFINITY;
            } else {
                const float raw = s_cv[s][cand_j] + dt;
                s_lg[cand_j]    = (a.softcap > 0.0f) ? a.softcap * tanhf(raw / a.softcap) : raw;  // == softcap_f32
            }
        }
        p21::lds_barrier();

        if (wave == 0u) {  // lane j < 16 = candidate slot j; lanes 16..31 carry invalid duplicates
            const uint32_t j  = lane & (kT - 1u);
            const int32_t  v  = s_vid[j];
            const float    l  = s_lg[j];
            const bool     ok = (lane < kT) && v >= 0 && sel_finite(l);
            // max_l: fmaxf over the valid finite logits (order independent up to the sign of a zero max, which only ever enters
            // expf(x - max_l) and a finiteness test => no effect on any output bit).
            float mx = ok ? l : -INFINITY;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
            bool     bo = ok;
            float    bl = l;
            int32_t  bv = v;
            uint32_t bj = j;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const bool     oo = __shfl_xor(bo ? 1 : 0, off, 32) != 0;
                const float    ol = __shfl_xor(bl, off, 32);
                const int32_t  ov = __shfl_xor(bv, off, 32);
                const uint32_t oj = static_cast<uint32_t>(__shfl_xor(static_cast<int32_t>(bj), off, 32));
                if (sel_better(oo, ol, ov, oj, bo, bl, bv, bj)) {
                    bo = oo;
                    bl = ol;
                    bv = ov;
                    bj = oj;
                }
            }
            const int32_t  best_vid = bo ? bv : 0;  // cand_select's initial best (no valid slot => id 0, slot 0)
            const uint32_t best_j   = bo ? bj : 0u;
            const float    max_l    = mx;
            // sum_e: the reference's left fold over slots 0 .. 15 in index order (an invalid slot adds +0.0f, which leaves the
            // running sum (>= +0) bit-identical to skipping it).
            const bool use_e = need_cf && sel_finite(max_l);  // wave-uniform
            const float e     = (use_e && ok) ? expf(l - max_l) : 0.0f;
            float       sum_e = 0.0f;
            if (use_e) {
#pragma unroll
                for (uint32_t jj = 0u; jj < kT; ++jj) sum_e += __shfl(e, static_cast<int>(jj), 32);
            }
            float       prob_conf = 1.0f;
            const float sel_l     = __shfl(l, static_cast<int>(best_j), 32);  // == s_logits[best_j]
            if (use_e && sum_e > 0.0f) prob_conf = sel_finite(sel_l) ? (expf(sel_l - max_l) / sum_e) : 0.0f;
            const float stop_conf = prob_conf;  // not sampled
            const float next_cum  = running_cum * stop_conf;
            const float eff_tau   = (s == 0u && a.min_draft_k == 0u) ? fminf(a.step_tau, 0.35f) : a.step_tau;
            const bool  cut       = s >= a.min_draft_k &&
                             ((eff_tau > 0.0f && stop_conf < eff_tau) || (a.cum_cut > 0.0f && next_cum < a.cum_cut));
            if (!cut) running_cum = next_cum;
            if (lane == 0u) {
                if (cut) {
                    s_stop = 1u;
                } else {
                    out_ids[s] = best_vid;  // b == 0: b * out_stride + s == s
                    out_pr[s]  = 1.0f;
                    s_prev     = best_vid;
                    out_k[0]   = s + 1u;
                    if (!ig_eos && best_vid == a.eos_token_id) s_stop = 1u;
                }
            }
        }
        p21::lds_barrier();
        if (s_stop != 0u) break;
    }
}

} // namespace

int32_t launch_dflash_p2p_wait_merge_select_p29w4(void* hip_stream, const void* local_flag_u64, void* ctrl_u64, uint64_t spin_limit,
                                                  uint32_t relax, const void* ids0_i32, const void* vals0_f32, int32_t base0,
                                                  const void* ids1_i32, const void* vals1_f32, int32_t base1, uint32_t n_remote,
                                                  float output_multiplier, void* out_ids_i32, void* out_vals_f32, uint32_t k,
                                                  const DfSelArgsP29W4& sel) {
    if (!p29w4_sel_fast_supported(sel, k, n_remote) || local_flag_u64 == nullptr || ctrl_u64 == nullptr || ids0_i32 == nullptr ||
        vals0_f32 == nullptr || out_ids_i32 == nullptr || out_vals_f32 == nullptr ||
        (n_remote == w2::kTop16 && (ids1_i32 == nullptr || vals1_f32 == nullptr))) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL((k_dflash_p2p_wait_merge_select_p29w4), dim3(1u), dim3(256u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<uint64_t*>(const_cast<void*>(local_flag_u64)), static_cast<uint64_t*>(ctrl_u64), spin_limit,
                       relax, static_cast<const int32_t*>(ids0_i32), static_cast<const float*>(vals0_f32), base0,
                       static_cast<const int32_t*>(ids1_i32), static_cast<const float*>(vals1_f32), base1, n_remote,
                       output_multiplier, static_cast<int32_t*>(out_ids_i32), static_cast<float*>(out_vals_f32), k, sel);
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        g_df_sel_fast_p29w4_launches.fetch_add(1u, std::memory_order_relaxed);
        g_df_p2p_wait_merge_p29w2_launches.fetch_add(1u, std::memory_order_relaxed);  // it replaces the P29W2 wait + merge launch
    }
    return static_cast<int32_t>(err);
}

} // namespace magneto::qwen4::k_dflash_p29w4

// =====================================================================================================================
// [P29W5] (7a) TP == 2 sharded DFlash2 body: strided row / plane copy (qwen4_dflash_q8.hpp (7)). Pure data movement: no LDS, no
// barrier, no atomics, no fences (g_inv = 0), no private arrays (PRIV / VSP / SSP = 0).
// =====================================================================================================================
namespace magneto::qwen4 {
namespace {
std::atomic<uint64_t> g_df_tp2_copy_p29w5_launches{0};
} // namespace

uint64_t qwen4_df_tp2_copy_p29w5_launches_for_test() noexcept {
    return g_df_tp2_copy_p29w5_launches.load(std::memory_order_relaxed);
}

void qwen4_reset_df_tp2_copy_p29w5_launches_for_test() noexcept {
    g_df_tp2_copy_p29w5_launches.store(0u, std::memory_order_relaxed);
}
} // namespace magneto::qwen4

namespace magneto::qwen4::k_dflash_p29w5 {

namespace {

constexpr uint32_t kTp2CopyThreads = 256u;

// One workgroup per (row, plane); the 256 threads stride over the row's kVec-byte vectors.
template <uint32_t kVec>
__global__ __launch_bounds__(256) void k_tp2_copy_rows_p29w5(Tp2CopyRowsP29W5 a) {
    const uint32_t i = blockIdx.x;
    const uint32_t p = blockIdx.y;
    if (i >= a.rows || p >= a.planes) return;
    const uint32_t sr = a.src_ring != 0u ? (a.src_row0 + i) % a.src_ring : a.src_row0 + i;
    const uint32_t dr = a.dst_ring != 0u ? (a.dst_row0 + i) % a.dst_ring : a.dst_row0 + i;
    const uint8_t* s  = static_cast<const uint8_t*>(a.src) + uint64_t(p) * a.src_plane_stride + uint64_t(sr) * a.src_row_pitch +
                       a.src_col_off;
    uint8_t* d = static_cast<uint8_t*>(a.dst) + uint64_t(p) * a.dst_plane_stride + uint64_t(dr) * a.dst_row_pitch + a.dst_col_off;
    const uint64_t nv = a.row_bytes / kVec;
    for (uint64_t v = threadIdx.x; v < nv; v += kTp2CopyThreads) {
        if constexpr (kVec == 16u) {
            reinterpret_cast<uint4*>(d)[v] = reinterpret_cast<const uint4*>(s)[v];
        } else if constexpr (kVec == 4u) {
            reinterpret_cast<uint32_t*>(d)[v] = reinterpret_cast<const uint32_t*>(s)[v];
        } else {
            d[v] = s[v];
        }
    }
}

constexpr bool tp2_aligned(uint64_t v, uint64_t a) noexcept { return (v % a) == 0u; }

bool tp2_copy_vec_ok(const Tp2CopyRowsP29W5& a, uint64_t vec) noexcept {
    return tp2_aligned(reinterpret_cast<uintptr_t>(a.src), vec) && tp2_aligned(reinterpret_cast<uintptr_t>(a.dst), vec) &&
           tp2_aligned(a.src_plane_stride, vec) && tp2_aligned(a.dst_plane_stride, vec) && tp2_aligned(a.src_row_pitch, vec) &&
           tp2_aligned(a.dst_row_pitch, vec) && tp2_aligned(a.src_col_off, vec) && tp2_aligned(a.dst_col_off, vec) &&
           tp2_aligned(a.row_bytes, vec);
}

} // namespace

int32_t launch_dflash_tp2_copy_rows_p29w5(void* hip_stream, const Tp2CopyRowsP29W5& a) {
    if (a.rows == 0u || a.planes == 0u || a.row_bytes == 0u) return 0;
    if (a.src == nullptr || a.dst == nullptr || a.planes > 65535u) return static_cast<int32_t>(hipErrorInvalidValue);
    const dim3        grid(a.rows, a.planes, 1u);
    const dim3        block(kTp2CopyThreads, 1u, 1u);
    const hipStream_t st = static_cast<hipStream_t>(hip_stream);
    if (tp2_copy_vec_ok(a, 16u)) {
        hipLaunchKernelGGL((k_tp2_copy_rows_p29w5<16u>), grid, block, 0, st, a);
    } else if (tp2_copy_vec_ok(a, 4u)) {
        hipLaunchKernelGGL((k_tp2_copy_rows_p29w5<4u>), grid, block, 0, st, a);
    } else {
        hipLaunchKernelGGL((k_tp2_copy_rows_p29w5<1u>), grid, block, 0, st, a);
    }
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) g_df_tp2_copy_p29w5_launches.fetch_add(1u, std::memory_order_relaxed);
    return static_cast<int32_t>(err);
}

} // namespace magneto::qwen4::k_dflash_p29w5

// =====================================================================================================================
// [P29W6] (8b) MAGNETO_Q4_DF_TP2_FUSE_AR_P29W6: fused P2P AllReduce + dyn_conv (branch 1) + residual + RMSNorm -> Q8_0
// (qwen4_dflash_q8.hpp (8b)). ONE workgroup of 512 threads (16 waves) == the num_blocks == 1 main-channel block of
// k_p2p_allreduce_2rank. The SYSTEM-scope release / acquire fences and the flag spin are the P2P handshake (the consumer-side SYSTEM
// acquire is inherent to a communication kernel, exactly like k_p2p_allreduce_2rank); every workgroup barrier is LDS-only. No
// runtime-indexed private arrays (every register array index is a compile-time constant after `#pragma unroll`).
// =====================================================================================================================
namespace magneto::qwen4::k_dflash_p29w6 {

namespace {

namespace p21 = ::magneto::qwen4::k_dflash_p21;  // lds_barrier, overlap / aligned, W15 BF16 / Q8 helpers (verbatim copies)

constexpr uint32_t kThreads    = kArThreadsP29W6;     // 512
constexpr uint32_t kRefThreads = 256u;                // k_w15_dyn_conv_res_norm_q8's block
constexpr uint32_t kRefWaves   = kRefThreads / 32u;   // 8
constexpr uint32_t kEmuWaves   = kRefWaves / 2u;      // reference waves emulated per wave (two waves per row)
constexpr uint32_t kRi         = kArMaxHP29W6 / kRefThreads;  // 8 channels per reference thread (H <= 2048)
constexpr uint32_t kMTileRows  = 16u;                 // Mpad of the reference grid (rows >= T zero-padded)
constexpr uint32_t kVec8       = kArMaxRowsP29W6 * kArMaxHP29W6 / 8u;  // uint4 (8 x BF16) vectors of the largest block
constexpr uint32_t kVecPerThread = kVec8 / kThreads;                     // 4
static_assert(kVecPerThread * kThreads == kVec8, "whole vectors per thread");
static_assert(kThreads / 32u == 2u * kArMaxRowsP29W6, "two waves per row: 16 waves cover the 8 rows of the block");
static_assert(kEmuWaves * 2u == kRefWaves, "the two waves of a row emulate the 8 reference waves");

// == k_p2p release_system_then_lds_barrier (core/kernels/p2p_allreduce.hip): per-wave SYSTEM release (this wave's P2P posted
// writes are complete and visible system-wide), then an LDS-only workgroup barrier (no global_inv).
__device__ __forceinline__ void w6_release_system_then_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");  // "" = system scope: s_wait_storecnt 0 + global_wb SYS
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// == k_p2p p2p_acquire_system: SYSTEM acquire fence paired with a preceding relaxed read of the peer's RELEASE flag store.
__device__ __forceinline__ void w6_acquire_system() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");  // "" = system scope
#else
    __threadfence_system();
#endif
}

// == k_p2p f32_to_bf16_bits_rne (RNE, NaN -> quiet NaN with the sign kept) / bf16_bits_to_f32.
__device__ __forceinline__ uint32_t w6_f32_to_bf16_bits_rne(float f) {
    const uint32_t u    = __float_as_uint(f);
    const uint32_t qnan = (u >> 16) | 0x0040u;
    const uint32_t rne  = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    return (((u & 0x7FFFFFFFu) > 0x7F800000u) ? qnan : rne) & 0xFFFFu;
}
__device__ __forceinline__ float w6_bf16_bits_to_f32(uint32_t h) { return __uint_as_float((h & 0xFFFFu) << 16); }

// Two BF16 lanes of one 32-bit word: out = bf16(x_rank0 + x_rank1) per lane (k_p2p_allreduce_2rank step 5, kRes = false).
__device__ __forceinline__ uint32_t w6_reduce2(bool r0, uint32_t lw, uint32_t pw) {
    const float l0 = w6_bf16_bits_to_f32(lw), l1 = w6_bf16_bits_to_f32(lw >> 16);
    const float p0 = w6_bf16_bits_to_f32(pw), p1 = w6_bf16_bits_to_f32(pw >> 16);
    const float s0 = (r0 ? l0 : p0) + (r0 ? p0 : l0);
    const float s1 = (r0 ? l1 : p1) + (r0 ? p1 : l1);
    return w6_f32_to_bf16_bits_rne(s0) | (w6_f32_to_bf16_bits_rne(s1) << 16);
}

// w15_wave_sum (qwen4_dflash.hip) verbatim: xor 16, 8, 4, 2, 1.
__device__ __forceinline__ float w6_wave_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__global__ __launch_bounds__(512) void k_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6(const DfArP29W6 ar, const DfArResNormP29W6 a) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t T    = a.T;
    const uint32_t H    = a.H;

    uint64_t* const seq    = static_cast<uint64_t*>(ar.seq);
    const uint64_t  epoch  = seq[0] + 1u;  // block 0 of the main channel; read by every wave BEFORE the barrier below
    const uint64_t  parity = epoch & 1u;
    const uint32_t  n_vec  = (T * H) >> 3u;  // 8 BF16 per 16 B vector (T * H % 8 == 0: no tail)
    const uint4*    src    = static_cast<const uint4*>(a.in_bf16);

    __shared__ uint4    s_o[kVec8];                       // the reduced rows [T][H] BF16 (32 KiB at T = 8, H = 2048)
    __shared__ float    s_ss[kArMaxRowsP29W6][kRefWaves];  // per-row reference wave sums of squares
    __shared__ uint32_t s_ok;

    // ---- 1. push the local partial -> peer.recv[parity] (16 B coalesced posted writes) ----
    // All loads first (no store in between, so they are all in flight together), kept in registers for the reduction (step 5
    // reads the same bytes the unfused kernel re-reads from `in`: nothing writes `in` inside this launch before step 5).
    uint4 lv[kVecPerThread];
#pragma unroll
    for (uint32_t k = 0u; k < kVecPerThread; ++k) {
        const uint32_t v = tid + k * kThreads;
        lv[k]            = v < n_vec ? src[v] : make_uint4(0u, 0u, 0u, 0u);
    }
    {
        uint4* const dst = reinterpret_cast<uint4*>(static_cast<uint8_t*>(ar.peer_recv) + parity * ar.slot_bytes);
#pragma unroll
        for (uint32_t k = 0u; k < kVecPerThread; ++k) {
            const uint32_t v = tid + k * kThreads;
            if (v < n_vec) dst[v] = lv[k];
        }
    }
    // ---- 2. release (per wave, system scope) + LDS-only barrier ----
    w6_release_system_then_lds_barrier();
    // ---- 3. signal the peer + advance the local epoch ----
    uint64_t* const lflag = static_cast<uint64_t*>(ar.local_flags) + parity * ar.flag_parity_stride_u64;
    if (tid == 0u) {
        uint64_t* const pflag = static_cast<uint64_t*>(ar.peer_flags) + parity * ar.flag_parity_stride_u64;
        __hip_atomic_store(pflag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        seq[0] = epoch;  // every wave already read seq[0] before the barrier
    }
    // ---- 4. wait: wave 0 spins (bounded), the verdict goes through LDS; then every wave acquires for itself ----
    if (wave == 0u) {
        uint64_t spins = 0u;
        bool     ok    = true;
        while (__hip_atomic_load(lflag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
            if (ar.spin_sleep != 0u) __builtin_amdgcn_s_sleep(1);
#endif
            ++spins;
            if (ar.spin_limit != 0u && spins >= ar.spin_limit) {
                ok = false;
                break;
            }
        }
        if (lane == 0u) {
            if (!ok) __hip_atomic_fetch_or(static_cast<uint32_t*>(ar.err), ar.err_bit, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_ok = ok ? 1u : 0u;
        }
    }
    p21::lds_barrier();
    if (s_ok == 0u) return;  // block-uniform: protocol broken, skip every output (no barrier is reached by any wave)
    if (wave != 0u) {
        // monotone flag, already >= epoch (wave 0 observed it): exits on the first poll; the fence below then synchronizes-with
        // the peer's RELEASE store for THIS wave (== p2p_acquire_observed_flag).
        while (__hip_atomic_load(lflag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
        }
    }
    w6_acquire_system();

    // ---- 5. fixed-order FP32 reduction (x_rank0 + x_rank1), one RNE -> LDS (+ optional global copy) ----
    {
        const bool         r0   = ar.rank == 0u;
        const uint4* const recv = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(ar.local_recv) + parity * ar.slot_bytes);
        uint4* const       xo   = static_cast<uint4*>(a.x_out_bf16);
        uint4              pv[kVecPerThread];
#pragma unroll
        for (uint32_t k = 0u; k < kVecPerThread; ++k) {
            const uint32_t v = tid + k * kThreads;
            pv[k]            = v < n_vec ? recv[v] : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (uint32_t k = 0u; k < kVecPerThread; ++k) {
            const uint32_t v = tid + k * kThreads;
            if (v < n_vec) {  // the same thread read in[v] (lv) and writes x_out[v]: in place is safe
                const uint4 l = lv[k];
                const uint4 p = pv[k];
                const uint4 o = make_uint4(w6_reduce2(r0, l.x, p.x), w6_reduce2(r0, l.y, p.y), w6_reduce2(r0, l.z, p.z),
                                           w6_reduce2(r0, l.w, p.w));
                s_o[v] = o;
                if (xo != nullptr) xo[v] = o;
            }
        }
    }
    p21::lds_barrier();

    int8_t* const   a8  = static_cast<int8_t*>(a.a8);
    float* const    as  = static_cast<float*>(a.a_scales_f32);
    const uint32_t  G32 = H / 32u;

    // ---- 6. dyn_conv (branch 1) + residual + RMSNorm -> Q8_0 (k_w15_dyn_conv_res_norm_q8 bit for bit) ----
    // Wave w: row t = w >> 1, reference waves [kEmuWaves hf, + kEmuWaves) of the row's 256-thread reference block; this lane plays
    // reference lane `lane` of each, i.e. reference thread v = 32 (kEmuWaves hf + j) + lane owns channels v + 256 ri.
    const uint32_t        t      = wave >> 1u;
    const uint32_t        hf     = wave & 1u;
    const bool            active = t < T;  // wave-uniform
    const uint16_t* const so16   = reinterpret_cast<const uint16_t*>(s_o);
    const uint16_t* const dyn    = static_cast<const uint16_t*>(a.dyn_kp_bf16);
    const uint16_t* const base_k = static_cast<const uint16_t*>(a.base_k_bf16);
    const uint16_t* const resid  = static_cast<const uint16_t*>(a.residual_bf16);
    const uint16_t* const norm_w = static_cast<const uint16_t*>(a.norm_w_bf16);
    uint16_t* const       o_res  = static_cast<uint16_t*>(a.out_res_bf16);
    uint16_t* const       o_norm = static_cast<uint16_t*>(a.out_norm_bf16);
    const uint32_t        G      = a.G;
    const uint32_t        Kc     = a.K_conv;
    const uint64_t        base_off  = static_cast<uint64_t>(Kc) * H;  // branch_idx == 1
    const uint64_t        dyn_off   = static_cast<uint64_t>(t) * (2u * Kc * G) + static_cast<uint64_t>(Kc) * G;
    const uint32_t        t_local   = (a.seq_len > 0u) ? (t % a.seq_len) : t;
    const bool            tap1      = Kc >= 2u && t_local > 0u;
    const uint64_t        row_off   = static_cast<uint64_t>(t) * H;

    // Pass A: loads + math only (no global store in between, so every load of the row can be in flight at once). The reference
    // stores out_res right here; pass B stores the identical bits (w15_f32_to_bf16 of the same acc) after the barrier.
    float yv[kEmuWaves][kRi];
    float nw[kEmuWaves][kRi];  // norm_w[c] (F32), loaded with the conv inputs
    float ssj[kEmuWaves];
#pragma unroll
    for (uint32_t j = 0u; j < kEmuWaves; ++j) {
        ssj[j] = 0.0f;
#pragma unroll
        for (uint32_t ri = 0u; ri < kRi; ++ri) {
            yv[j][ri] = 0.0f;
            nw[j][ri] = 0.0f;
        }
    }
    if (active) {
#pragma unroll
        for (uint32_t j = 0u; j < kEmuWaves; ++j) {
            const uint32_t v  = (kEmuWaves * hf + j) * 32u + lane;  // reference thread
            float          ss = 0.0f;
#pragma unroll
            for (uint32_t ri = 0u; ri < kRi; ++ri) {
                const uint32_t c = v + ri * kRefThreads;
                if (c < H) {  // H % 256 == 0: uniform over the wave
                    const uint32_t g   = c >> 4u;
                    const float    v0  = p21::w15_bf16_to_f32(so16[row_off + c]);
                    const float    bk0 = p21::w15_bf16_to_f32(base_k[base_off + c]);
                    const float    dk0 = p21::w15_bf16_to_f32(dyn[dyn_off + g]);
                    float          acc = bk0 * v0 + dk0 * v0;
                    if (tap1) {
                        const float v1  = p21::w15_bf16_to_f32(so16[row_off - H + c]);
                        const float bk1 = p21::w15_bf16_to_f32(base_k[base_off + H + c]);
                        const float dk1 = p21::w15_bf16_to_f32(dyn[dyn_off + G + g]);
                        acc += bk1 * v1 + dk1 * v1;
                    }
                    acc += p21::w15_bf16_to_f32(resid[row_off + c]);
                    yv[j][ri] = acc;
                    nw[j][ri] = p21::w15_bf16_to_f32(norm_w[c]);
                    ss        = fmaf(acc, acc, ss);
                }
            }
            ssj[j] = ss;
        }
    }
#pragma unroll
    for (uint32_t j = 0u; j < kEmuWaves; ++j) ssj[j] = w6_wave_sum(ssj[j]);  // every lane (inactive rows sum zeros)
    if (active && lane == 0u) {
#pragma unroll
        for (uint32_t j = 0u; j < kEmuWaves; ++j) s_ss[t][kEmuWaves * hf + j] = ssj[j];
    }
    p21::lds_barrier();

    // ---- 7. padded activation rows [T, 16): int8 0 / scale 0.0f (== w15_zero_pad_row), disjoint from the real rows (all threads,
    //         after pass A's loads were issued) ----
    for (uint32_t i = T * H + tid * 16u; i < kMTileRows * H; i += kThreads * 16u) {
        *reinterpret_cast<uint4*>(a8 + i) = make_uint4(0u, 0u, 0u, 0u);
    }
    for (uint32_t i = tid; i < G32 * kMTileRows; i += kThreads) {
        if ((i & (kMTileRows - 1u)) >= T) as[i] = 0.0f;
    }
    if (!active) return;  // wave-uniform, after the last barrier

    // ---- 8. pass B: out_res, RMSNorm -> out_norm, Q8_0 quantization ----

    // reference thread 0's 0-seeded sequential total over the 8 reference waves, evaluated by every thread (the P25 twin's rule)
    float tot = 0.0f;
#pragma unroll
    for (uint32_t w_i = 0u; w_i < kRefWaves; ++w_i) tot += s_ss[t][w_i];
    const float inv_rms = rsqrtf(tot / static_cast<float>(H) + a.eps);

#pragma unroll
    for (uint32_t j = 0u; j < kEmuWaves; ++j) {
        const uint32_t v = (kEmuWaves * hf + j) * 32u + lane;
#pragma unroll
        for (uint32_t ri = 0u; ri < kRi; ++ri) {
            const uint32_t c = v + ri * kRefThreads;
            if (c < H) {  // wave-uniform: the shuffles below are convergent; one 32-channel group == this wave at (j, ri)
                o_res[row_off + c]  = p21::w15_f32_to_bf16(yv[j][ri]);
                const uint16_t nb   = p21::w15_f32_to_bf16(yv[j][ri] * inv_rms * nw[j][ri]);
                o_norm[row_off + c] = nb;
                const float fq      = p21::w15_bf16_to_f32(nb);
                float       amax    = fmaxf(0.0f, fabsf(fq));  // 0-seeded (see k_w15_rmsnorm_q8)
                amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
                const float d   = amax / 127.0f;
                const float inv = d > 0.0f ? 1.0f / d : 0.0f;
                a8[row_off + c] = static_cast<int8_t>(p21::w15_q8_byte(fq, inv));
                if (lane == 0u) as[(c >> 5u) * kMTileRows + t] = d;  // ((t >> 4) G32 + (c >> 5)) 16 + (t & 15), t < 16
            }
        }
    }
}

bool w6_aligned(const void* p, uintptr_t al) noexcept { return (reinterpret_cast<uintptr_t>(p) & (al - 1u)) == 0u; }

} // namespace

int32_t launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6(void* hip_stream, const DfArP29W6& ar, const DfArResNormP29W6& a) {
    const bool shape = p29w6_ar_res_norm_supported(a.T, a.H, a.G, a.K_conv);
    if (!shape) return static_cast<int32_t>(hipErrorInvalidValue);
    const uint64_t xb  = uint64_t(a.T) * a.H * 2u;  // the AllReduce payload / every [T, H] BF16 tensor
    const uint64_t a8b = uint64_t(kMTileRows) * a.H;
    const uint64_t asb = uint64_t(a.H / 32u) * kMTileRows * 4u;
    const bool     ar_ok = ar.peer_recv != nullptr && ar.local_recv != nullptr && ar.peer_flags != nullptr &&
                       ar.local_flags != nullptr && ar.seq != nullptr && ar.err != nullptr && ar.num_blocks == 1u &&
                       ar.rank <= 1u && ar.flag_parity_stride_u64 != 0u && ar.slot_bytes >= xb && (ar.slot_bytes % 16u) == 0u &&
                       w6_aligned(ar.peer_recv, 16u) && w6_aligned(ar.local_recv, 16u) && w6_aligned(ar.peer_flags, 8u) &&
                       w6_aligned(ar.local_flags, 8u) && w6_aligned(ar.seq, 8u) && w6_aligned(ar.err, 4u);
    const bool ptr_ok = a.in_bf16 != nullptr && a.dyn_kp_bf16 != nullptr && a.base_k_bf16 != nullptr && a.residual_bf16 != nullptr &&
                        a.norm_w_bf16 != nullptr && a.out_res_bf16 != nullptr && a.out_norm_bf16 != nullptr && a.a8 != nullptr &&
                        a.a_scales_f32 != nullptr && w6_aligned(a.in_bf16, 16u) &&
                        (a.x_out_bf16 == nullptr || w6_aligned(a.x_out_bf16, 16u)) && w6_aligned(a.a8, 16u) &&
                        w6_aligned(a.a_scales_f32, 4u) && w6_aligned(a.dyn_kp_bf16, 2u) && w6_aligned(a.base_k_bf16, 2u) &&
                        w6_aligned(a.residual_bf16, 2u) && w6_aligned(a.norm_w_bf16, 2u) && w6_aligned(a.out_res_bf16, 2u) &&
                        w6_aligned(a.out_norm_bf16, 2u);
    if (!ar_ok || !ptr_ok) return static_cast<int32_t>(hipErrorInvalidValue);
    // x_out may alias `in` only exactly; the outputs are pairwise disjoint and never overlap `in` (other than that exact alias).
    const void* const outs[4]  = {a.out_res_bf16, a.out_norm_bf16, a.a8, a.a_scales_f32};
    const uint64_t    sizes[4] = {xb, xb, a8b, asb};
    if (a.x_out_bf16 != nullptr && a.x_out_bf16 != a.in_bf16 && p21::overlap(a.x_out_bf16, xb, a.in_bf16, xb)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (p21::overlap(outs[i], sizes[i], a.in_bf16, xb)) return static_cast<int32_t>(hipErrorInvalidValue);
        if (a.x_out_bf16 != nullptr && p21::overlap(outs[i], sizes[i], a.x_out_bf16, xb)) {
            return static_cast<int32_t>(hipErrorInvalidValue);
        }
        for (uint32_t k = i + 1u; k < 4u; ++k) {
            if (p21::overlap(outs[i], sizes[i], outs[k], sizes[k])) return static_cast<int32_t>(hipErrorInvalidValue);
        }
    }
    hipLaunchKernelGGL((k_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6), dim3(1u, 1u, 1u), dim3(kThreads, 1u, 1u), 0,
                       static_cast<hipStream_t>(hip_stream), ar, a);
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) q4_df_tp2_fuse_ar_p29w6_bump_launch_for_internal();
    return static_cast<int32_t>(err);
}

} // namespace magneto::qwen4::k_dflash_p29w6
