// models/qwen4/kernels/qwen4_dflash.hip — Qwen4 DFlash2 drafter Q8_0 / Q4_0 (group-32, symmetric) kernels and the
// TP = 2 P2P head exchange ([P14-W3], `k_dflash_p2p` at the end of the file) for gfx1201.
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`; the file name carries no `_wmma` / `attn_prefill`
// marker, see `cmake/HipR9700.cmake`). 100% discrete VRAM, ZERO runtime allocations, LDS-only barriers (g_inv = 0).
//
// Weight format (made at load time from the BF16 safetensors checkpoint, `launch_quantize_weight_q8_0`):
//   int8  q[N, K]          symmetric, |q| <= 127
//   fp16  s[N, K / 32]     one scale per 32 consecutive k:  w ~= q * s,   s = fp16(amax / 127)
// Activation format (made per linear, `launch_quantize_act_q8_0`): rows padded to a multiple of 16, then
//   int8  a[Mpad, K]       (padded rows are all zero)
//   f32   as[Mpad / 16][K / 32][16]   per-(m-tile, group) scales, the 16 rows of a tile contiguous
//
// Linear (`launch_linear_q8_0`) / fused gate + up + SwiGLU (`launch_swiglu_gu_q8_0`): one wave owns a 16-output tile
// (N tile) x 16 activation rows (M tile) and walks ONE QUARTER of K; the four waves of the block reduce through LDS in
// a fixed order (deterministic). Every group of 32 k is two exact `v_wmma_i32_16x16x16_iu8` (int32 accumulate, signed x
// signed), then one FP32 FMA per output with the product of the weight and activation group scales:
//   y[m, n] = sum_g  float(sum_{k in g} a[m, k] * w[n, k])  *  s_w[n, g]  *  s_a[m, g]
// A fragment (activations): lane l = row (l & 15), 8 bytes at k = 8 * (l >> 4);  B fragment (weights, stored [N, K]):
// lane l = column n (l & 15), the same 8 bytes of k.  C: acc[j] = (row m = 8 * (l >> 4) + j, col n = l & 15).
// A lane covers bytes [16 * (l >> 4), +16) of every 32-byte group (one 16 B load each for A and B, split into the
// two WMMAs); the SAME byte -> k-slot map is used for A and B, so the dot product is exact (order independent).
//
// Requirements (checked by the host, `q8_shape_supported`): N % 16 == 0, K % 512 == 0.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

#include "qwen4_dflash.hpp"  // [P27] models/qwen4/kernels/qwen4_dflash.hpp (same directory; NOT the src/ drafter header)

namespace magneto::qwen4 {

namespace {
std::atomic<int>      g_dflash_fuse_p27_override{-1};
std::atomic<uint64_t> g_dflash_fuse_p27_launches{0};
std::atomic<int>      g_dflash_w13_override{-1};
std::atomic<int>      g_dflash_fuse_q8_w14_override{-1};
std::atomic<uint64_t> g_dflash_fuse_q8_w14_launches{0};
std::atomic<int>      g_dflash_fuse_actq8_w15_override{-1};
std::atomic<uint64_t> g_dflash_fuse_actq8_w15_launches{0};
std::atomic<int>      g_dflash_fuse_w16_override{-1};
std::atomic<uint64_t> g_dflash_fuse_w16_launches{0};
std::atomic<int>      g_dflash_fuse_p19_override{-1};
std::atomic<uint64_t> g_dflash_fuse_p19_launches{0};
std::atomic<int>      g_dflash_kern_p25_override{-1};
std::atomic<uint64_t> g_dflash_kern_p25_launches{0};
std::atomic<int>      g_df_attn_1pass_p29w4_override{-1};
std::atomic<uint64_t> g_df_attn_1pass_p29w4_launches{0};
} // namespace

// [P29W4] MAGNETO_Q4_DF_ATTN_1PASS_P29W4 (default 1; a value starting with '0' disables). Read ONCE per process
// (HipGraph-invariant); host test override wins. See models/qwen4/kernels/qwen4_dflash.hpp [P29W4] (1A).
void qwen4_set_df_attn_1pass_p29w4_override_for_test(int mode) noexcept {
    g_df_attn_1pass_p29w4_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool qwen4_df_attn_1pass_p29w4_enabled() noexcept {
    const int ov = g_df_attn_1pass_p29w4_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = qwen4_p29w4_knob_parse(std::getenv("MAGNETO_Q4_DF_ATTN_1PASS_P29W4")) != 0;
    return enabled;
}

uint64_t qwen4_df_attn_1pass_p29w4_launches_for_test() noexcept {
    return g_df_attn_1pass_p29w4_launches.load(std::memory_order_relaxed);
}

void qwen4_reset_df_attn_1pass_p29w4_launches_for_test() noexcept {
    g_df_attn_1pass_p29w4_launches.store(0u, std::memory_order_relaxed);
}

// [P25] `MAGNETO_Q4_DF_KERN_P25` (default 1; "0" disables): faster 0-bit-diff DFlash2 5-layer block kernels
// (software-pipelined Q4_0 linears with prefetched scales & activations, 2-slot parallel SwiGLU->Q8_0, single-barrier
// rmsnorm/dyn_conv_res_norm, double-buffered block-attention stage 1 + 1-wave coalesced combine, hoisted RoPE).
// Read ONCE per process (HipGraph-invariant); host test override wins.
void qwen4_dflash_set_kern_p25_override_for_test(int mode) {
    g_dflash_kern_p25_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int qwen4_dflash_get_kern_p25_override_for_test() noexcept {
    return g_dflash_kern_p25_override.load(std::memory_order_relaxed);
}

bool q4_dflash_kern_p25_enabled() noexcept {
    const int ov = g_dflash_kern_p25_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_DF_KERN_P25");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return enabled;
}

uint64_t q4_dflash_kern_p25_launches_for_test() noexcept {
    return g_dflash_kern_p25_launches.load(std::memory_order_relaxed);
}

void q4_dflash_reset_kern_p25_launches_for_test() noexcept {
    g_dflash_kern_p25_launches.store(0u, std::memory_order_relaxed);
}

void q4_dflash_kern_p25_bump_launch_for_internal() noexcept {
    g_dflash_kern_p25_launches.fetch_add(1u, std::memory_order_relaxed);
}

// [P27] `MAGNETO_Q4_DF_FUSE_P27` (default 1 = all P27 kernels; "0" disables; else a k_dflash_p27::kP27* mask, see
// models/qwen4/kernels/qwen4_dflash.hpp). Read ONCE per process (HipGraph-invariant); host test override wins.
void qwen4_dflash_set_fuse_p27_override_for_test(int mode) {
    g_dflash_fuse_p27_override.store(mode < 0 ? -1 : mode, std::memory_order_relaxed);
}

int qwen4_dflash_get_fuse_p27_override_for_test() noexcept {
    return g_dflash_fuse_p27_override.load(std::memory_order_relaxed);
}

uint32_t q4_dflash_fuse_p27_mask() noexcept {
    const int ov = g_dflash_fuse_p27_override.load(std::memory_order_relaxed);
    if (ov >= 0) return k_dflash_p27::p27_mask_from_value(static_cast<long>(ov));
    static const uint32_t mask = k_dflash_p27::p27_mask_from_env(std::getenv("MAGNETO_Q4_DF_FUSE_P27"));
    return mask;
}

bool q4_dflash_fuse_p27_enabled() noexcept { return q4_dflash_fuse_p27_mask() != 0u; }

uint64_t q4_dflash_fuse_p27_launches_for_test() noexcept {
    return g_dflash_fuse_p27_launches.load(std::memory_order_relaxed);
}

void q4_dflash_reset_fuse_p27_launches_for_test() noexcept {
    g_dflash_fuse_p27_launches.store(0u, std::memory_order_relaxed);
}

void q4_dflash_fuse_p27_bump_launch_for_internal() noexcept {
    g_dflash_fuse_p27_launches.fetch_add(1u, std::memory_order_relaxed);
}

// [P19-W3] `MAGNETO_Q4_DF_FUSE_P19` (default 1; "0" disables): the draft-KV ingest's 5 per-layer K-norm + RoPE + ring-write
// launches become ONE launch (`k_dflash_p19::launch_dflash_kv_rope_ring_layers_p19`, bit-identical). Read ONCE per process
// (HipGraph-invariant); the test override is host-side only (-1 = env / default, 0 = off, else on).
void qwen4_dflash_set_fuse_p19_override_for_test(int mode) {
    g_dflash_fuse_p19_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_dflash_fuse_p19_enabled() noexcept {
    const int ov = g_dflash_fuse_p19_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_DF_FUSE_P19");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return enabled;
}

uint64_t q4_dflash_fuse_p19_launches_for_test() noexcept {
    return g_dflash_fuse_p19_launches.load(std::memory_order_relaxed);
}

// [P16-W16] `MAGNETO_Q4_DFLASH_FUSE_W16` (default 1; "0" disables): the DFlash2 block attention (stage 1 + split combine) writes the
// Q8_0 activation (a8 / a8s) `L.o8` reads, so the separate `quant_act_q8` launch before o_proj disappears (5 launches / draft
// step at 5 layers, at every splits value), and `ingest_body`'s rmsnorm + quant_act_q8 pair becomes one launch (1 / ingest).
// Read ONCE per process (HipGraph-invariant); the test override is host-side only (-1 = env / default, 0 = off, else on).
void qwen4_dflash_set_fuse_w16_override_for_test(int mode) {
    g_dflash_fuse_w16_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_dflash_fuse_w16_enabled() noexcept {
    const int ov = g_dflash_fuse_w16_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_DFLASH_FUSE_W16");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

uint64_t q4_dflash_fuse_w16_launches_for_test() noexcept {
    return g_dflash_fuse_w16_launches.load(std::memory_order_relaxed);
}

void q4_dflash_reset_fuse_w16_launches_for_test() noexcept {
    g_dflash_fuse_w16_launches.store(0u, std::memory_order_relaxed);
}

// [P16-W15] `MAGNETO_Q4_DFLASH_FUSE_ACTQ8_W15` (default 1; "0" disables): the DFlash2 rmsnorm / dyn_conv / dyn_conv_res_norm
// producers of `Qwen4DFlashDrafter::block_body` also write the Q8_0 activation (a8 / a8s) their consumer linear reads, so the
// separate `quant_act_q8` launch disappears (20 launches / draft step at 5 layers). Read ONCE per process (HipGraph-invariant).
void qwen4_dflash_set_fuse_actq8_w15_override_for_test(int mode) {
    g_dflash_fuse_actq8_w15_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_dflash_fuse_actq8_w15_enabled() noexcept {
    const int ov = g_dflash_fuse_actq8_w15_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_DFLASH_FUSE_ACTQ8_W15");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

uint64_t q4_dflash_fuse_actq8_w15_launches_for_test() noexcept {
    return g_dflash_fuse_actq8_w15_launches.load(std::memory_order_relaxed);
}

// [P16-W13] `MAGNETO_Q4_DFLASH_W13` (default 1; "0" = legacy `k_q4_linear` / `k_q4_swiglu_gu`). Read ONCE per process
// MAGNETO_Q4_DFLASH_W13 (default 0, opt-in "1"; "0" = W12b k_q4_linear / k_q4_swiglu_gu). Read once per process
// (HipGraph-capture invariant); test override is host-side only (-1 = env/default, 0 = off, 1 = on).
void qwen4_dflash_set_w13_override_for_test(int mode) {
    g_dflash_w13_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_dflash_w13_enabled() noexcept {
    const int ov = g_dflash_w13_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_DFLASH_W13");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return enabled;
}

// [P16-W14] `MAGNETO_Q4_DFLASH_FUSE_Q8_W14` (default 1; "0" disables). Read once per process (HipGraph-invariant).
void qwen4_dflash_set_fuse_q8_w14_override_for_test(int mode) {
    g_dflash_fuse_q8_w14_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_dflash_fuse_q8_w14_enabled() noexcept {
    const int ov = g_dflash_fuse_q8_w14_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_DFLASH_FUSE_Q8_W14");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

uint64_t q4_dflash_fuse_q8_w14_launches_for_test() noexcept {
    return g_dflash_fuse_q8_w14_launches.load(std::memory_order_relaxed);
}

// [P32] counter of the F32-output linears (defined in qwen4_dflash_q8.hip, same device library; declared in qwen4_dflash_q8.hpp).
void q4_df_tp2_f32_ar_p32_bump_launch_for_internal() noexcept;

} // namespace magneto::qwen4

namespace magneto::qwen4::k_dflash_q8 {

namespace {

typedef int32_t v2i32 __attribute__((ext_vector_type(2)));
typedef int32_t v8i32 __attribute__((ext_vector_type(8)));

constexpr uint32_t kGroup   = 32u;
constexpr uint32_t kMTile   = 16u;
constexpr uint32_t kWavesK  = 4u;    // waves per block == K slices

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; }

// Avoid the gfx1201 2048-wave dispatch stall (`ROCm/TheRock#8634`): total waves outside `2048*k +- 64`. Padding blocks
// early-exit before any barrier.
inline uint32_t pad_gx_avoid_2048_stall(uint32_t gx, uint32_t gy, uint32_t waves_per_wg) noexcept {
    for (;;) {
        const uint32_t waves = gx * gy * waves_per_wg;
        if (waves < 1984u) return gx;
        const uint32_t rem = waves & 2047u;
        if (!(rem <= 64u || rem >= 1984u)) return gx;
        ++gx;
    }
}

// LDS-only workgroup barrier (`g_inv = 0`: never flushes the global L0 / L1).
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

// Exact RNE FP32 -> BF16 bits.
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
__device__ __forceinline__ float bf16_round(float v) { return __uint_as_float(static_cast<uint32_t>(f32_to_bf16_rne(v)) << 16); }

__device__ __forceinline__ uint4 ld_u4(const void* p) { return *reinterpret_cast<const uint4*>(p); }

// 32 BF16 (4 x uint4) -> 32 floats; returns max |x|.
__device__ __forceinline__ float unpack_group_bf16(const uint4 (&v)[4], float (&f)[32]) {
    float amax = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        f[i * 8u + 0u] = bf_lo_f(v[i].x);
        f[i * 8u + 1u] = bf_hi_f(v[i].x);
        f[i * 8u + 2u] = bf_lo_f(v[i].y);
        f[i * 8u + 3u] = bf_hi_f(v[i].y);
        f[i * 8u + 4u] = bf_lo_f(v[i].z);
        f[i * 8u + 5u] = bf_hi_f(v[i].z);
        f[i * 8u + 6u] = bf_lo_f(v[i].w);
        f[i * 8u + 7u] = bf_hi_f(v[i].w);
    }
#pragma unroll
    for (uint32_t i = 0; i < 32u; ++i) amax = fmaxf(amax, fabsf(f[i]));
    return amax;
}

// q = clamp(rint(f * inv), -127, 127) for 32 values, packed 4 int8 per uint32 into two uint4 stores.
__device__ __forceinline__ void quant_store_group(const float (&f)[32], float inv, int8_t* dst) {
    uint32_t pk[8];
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        uint32_t w = 0u;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            int q = __float2int_rn(f[i * 4u + j] * inv);
            q     = q > 127 ? 127 : (q < -127 ? -127 : q);
            w |= (static_cast<uint32_t>(q) & 0xFFu) << (8u * j);
        }
        pk[i] = w;
    }
    uint4* d = reinterpret_cast<uint4*>(dst);
    d[0]     = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    d[1]     = make_uint4(pk[4], pk[5], pk[6], pk[7]);
}

// ---------------------------------------------------------------------------------------------------------------------
// Weight quantization: BF16 [rows, K] -> int8 [rows, K] + fp16 [rows, K / 32]. One thread per (row, group).
// ---------------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_q8_quant_weight(const uint16_t* __restrict__ src, int8_t* __restrict__ dst,
                                                         uint16_t* __restrict__ scales, uint32_t rows, uint32_t K) {
    const uint32_t G     = K / kGroup;
    const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * G;
    if (gid >= total) return;
    const uint64_t row = gid / G;
    const uint32_t g   = static_cast<uint32_t>(gid - row * G);

    const uint16_t* sp = src + row * K + static_cast<uint64_t>(g) * kGroup;
    uint4           v[4];
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) v[i] = ld_u4(sp + i * 8u);
    float f[32];
    const float amax = unpack_group_bf16(v, f);

    const __half   h    = __float2half_rn(fminf(amax / 127.0f, 65504.0f));
    const float    dh   = __half2float(h);              // the scale actually stored: quantize against IT
    const float    inv  = dh > 0.0f ? 1.0f / dh : 0.0f;
    quant_store_group(f, inv, dst + row * K + static_cast<uint64_t>(g) * kGroup);
    scales[row * G + g] = __builtin_bit_cast(uint16_t, h);
}

// ---------------------------------------------------------------------------------------------------------------------
// Activation quantization: BF16 [M, K] -> int8 [Mpad, K] (+ zero rows) and f32 scales [Mpad/16][G][16].
// ---------------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_q8_quant_act(const uint16_t* __restrict__ x, int8_t* __restrict__ a8,
                                                      float* __restrict__ as_t, uint32_t M, uint32_t Mpad, uint32_t K) {
    const uint32_t G     = K / kGroup;
    const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(Mpad) * G;
    if (gid >= total) return;
    const uint32_t row = static_cast<uint32_t>(gid / G);
    const uint32_t g   = static_cast<uint32_t>(gid - static_cast<uint64_t>(row) * G);

    float f[32];
    float d = 0.0f, inv = 0.0f;
    if (row < M) {
        const uint16_t* sp = x + static_cast<uint64_t>(row) * K + static_cast<uint64_t>(g) * kGroup;
        uint4           v[4];
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) v[i] = ld_u4(sp + i * 8u);
        const float amax = unpack_group_bf16(v, f);
        d                = amax / 127.0f;
        inv              = d > 0.0f ? 1.0f / d : 0.0f;
    } else {
#pragma unroll
        for (uint32_t i = 0; i < 32u; ++i) f[i] = 0.0f;
    }
    quant_store_group(f, inv, a8 + static_cast<uint64_t>(row) * K + static_cast<uint64_t>(g) * kGroup);
    as_t[(static_cast<uint64_t>(row >> 4) * G + g) * kMTile + (row & 15u)] = d;
}

// One group (32 k) for this lane: exact int32 dot of the lane's 16 bytes (two WMMAs), scaled into acc[0..8).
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

// ---------------------------------------------------------------------------------------------------------------------
// y[M, N] (BF16) = x[M, K] @ W[N, K]^T.   grid = (N/16 (+ stall padding), ceil(M/16)), block = 128 (4 waves = 4 K slices).
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t kUgLin = 4u;  // groups in flight per wave iteration

// [P32] kF32: the raw split-K sum is stored as F32 (`out` is a float[M, N]) instead of its BF16 RNE (MAGNETO_Q4_DF_TP2_F32_AR_P32);
// kF32 == false is the unchanged BF16 kernel (the accumulation / reduction order is shared).
template <bool kF32>
__global__ __launch_bounds__(128) void k_q8_linear(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                   const int8_t* __restrict__ w8, const uint16_t* __restrict__ ws,
                                                   void* __restrict__ out_v, uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t nt = blockIdx.x;
    if (nt * 16u >= N) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t mt   = blockIdx.y;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t fr   = lane & 15u;
    const uint32_t h    = lane >> 4u;
    const uint32_t G    = K / kGroup;
    const uint32_t GW   = G / kWavesK;  // groups per wave (multiple of kUgLin: K % 512 == 0)
    const uint32_t g0   = wave * GW;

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

    __shared__ float red[kWavesK][256];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) red[wave][(h * 8u + j) * 16u + fr] = acc[j];
    lds_barrier();
    for (uint32_t idx = threadIdx.x; idx < 256u; idx += 128u) {
        const float    v   = ((red[0][idx] + red[1][idx]) + red[2][idx]) + red[3][idx];
        const uint32_t row = mt * 16u + (idx >> 4u);
        if (row < M) {
            const uint64_t o = static_cast<uint64_t>(row) * N + static_cast<uint64_t>(nt) * 16u + (idx & 15u);
            if constexpr (kF32) {
                static_cast<float*>(out_v)[o] = v;
            } else {
                static_cast<uint16_t*>(out_v)[o] = f32_to_bf16_rne(v);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// mid[M, I] (BF16) = silu(bf16(x @ Wg^T)) * bf16(x @ Wu^T), Wg = rows [0, I) and Wu = rows [I, 2I) of one [2I, K] matrix.
// The two projections are rounded to BF16 first, exactly like the unfused path (linear -> BF16 -> SwiGLU).
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t kUgGu = 2u;

__global__ __launch_bounds__(128) void k_q8_swiglu_gu(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                      const int8_t* __restrict__ w8, const uint16_t* __restrict__ ws,
                                                      uint16_t* __restrict__ out, uint32_t M, uint32_t I, uint32_t K) {
    const uint32_t nt = blockIdx.x;
    if (nt * 16u >= I) return;
    const uint32_t mt   = blockIdx.y;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t fr   = lane & 15u;
    const uint32_t h    = lane >> 4u;
    const uint32_t G    = K / kGroup;
    const uint32_t GW   = G / kWavesK;
    const uint32_t g0   = wave * GW;

    const uint64_t  rg   = static_cast<uint64_t>(nt) * 16u + fr;  // gate row; the up row is I + rg
    const int8_t*   wgr  = w8 + rg * K + h * 16u;
    const int8_t*   wur  = w8 + (static_cast<uint64_t>(I) + rg) * K + h * 16u;
    const int8_t*   arow = a8 + (static_cast<uint64_t>(mt) * 16u + fr) * K + h * 16u;
    const uint16_t* wsg  = ws + rg * G;
    const uint16_t* wsu  = ws + (static_cast<uint64_t>(I) + rg) * G;
    const float*    asb  = as_t + static_cast<uint64_t>(mt) * G * kMTile + h * 8u;

    float accg[8], accu[8];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        accg[j] = 0.0f;
        accu[j] = 0.0f;
    }

    for (uint32_t g = g0; g < g0 + GW; g += kUgGu) {
        uint4  wg[kUgGu], wu[kUgGu], av[kUgGu];
        float4 sl[kUgGu], sh[kUgGu];
        float  sg[kUgGu], su[kUgGu];
#pragma unroll
        for (uint32_t u = 0; u < kUgGu; ++u) {
            const uint64_t off = static_cast<uint64_t>(g + u) * kGroup;
            wg[u]              = ld_u4(wgr + off);
            wu[u]              = ld_u4(wur + off);
            av[u]              = ld_u4(arow + off);
            const float4* sp   = reinterpret_cast<const float4*>(asb + static_cast<uint64_t>(g + u) * kMTile);
            sl[u]              = sp[0];
            sh[u]              = sp[1];
            sg[u]              = ld_w_scale(wsg + g + u);
            su[u]              = ld_w_scale(wsu + g + u);
        }
#pragma unroll
        for (uint32_t u = 0; u < kUgGu; ++u) {
            accumulate_group(accg, av[u], wg[u], sg[u], sl[u], sh[u]);
            accumulate_group(accu, av[u], wu[u], su[u], sl[u], sh[u]);
        }
    }

    __shared__ float red_g[kWavesK][256];
    __shared__ float red_u[kWavesK][256];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        red_g[wave][(h * 8u + j) * 16u + fr] = accg[j];
        red_u[wave][(h * 8u + j) * 16u + fr] = accu[j];
    }
    lds_barrier();
    for (uint32_t idx = threadIdx.x; idx < 256u; idx += 128u) {
        const float    g   = bf16_round(((red_g[0][idx] + red_g[1][idx]) + red_g[2][idx]) + red_g[3][idx]);
        const float    u   = bf16_round(((red_u[0][idx] + red_u[1][idx]) + red_u[2][idx]) + red_u[3][idx]);
        const float    s   = g / (1.0f + expf(-g));
        const uint32_t row = mt * 16u + (idx >> 4u);
        if (row < M) out[static_cast<uint64_t>(row) * I + static_cast<uint64_t>(nt) * 16u + (idx & 15u)] = f32_to_bf16_rne(s * u);
    }
}

// =====================================================================================================================
// [P14-W3] Q4_0 (symmetric 4-bit, group 32) weights; activations are the SAME Q8_0 block (`k_q8_quant_act`).
// [P14-W3b] layout (superblock = 4 groups = 64 bytes per row, so a lane streams 16-byte loads):
//   uint8 q[N, K / 2]   row n, group g, half h in {0, 1}, j in 0..7: byte
//                         64 (g >> 2) + 32 ((g & 3) >> 1) + 16 h + 8 (g & 1) + j
//                       holds low nibble = u[16 h + j], high nibble = u[16 h + 8 + j] of group g (k = 32 g + ..),
//                       u = l + 8 in 0..15, l in [-8, 7]. So the 16 bytes at 64 sb + 32 p + 16 h are half h of groups
//                       4 sb + 2 p (.x / .y) and 4 sb + 2 p + 1 (.z / .w).
//   fp16 s              TILED [N / 16][K / 32][16]: scale of (row n, group g) at ((n / 16) * G + g) * 16 + n % 16
//                       (same total size and the same byte offset row0 * G * 2 for any 16-aligned row0 as [N, G]).
//                       w ~= l * s (s may be negative: least-squares scale, see k_q4_quant_weight).
// Kernels (`k_q4_linear` / `k_q4_swiglu_gu`): the WEIGHTS are the WMMA A operand (lane l: output column n = l & 15,
// k half l >> 4) and the activations the B operand (lane l: token row m = l & 15), so C lane l holds 8 outputs of ONE
// token row m and 8 output columns n = 8 h + j: one activation scale per lane and group, the 8 weight scales of rows
// 8 h .. 8 h + 7 are ONE 16-byte load from the tiled scale table. Per group: two exact signed x signed
// `v_wmma_i32_16x16x16_iu8`, then acc[j] = fmaf(float(t[j]), s_w[n][g] * s_a[m][g], acc[j]) (the Q8_0 product order).
// Unpack: 4 nibbles u (one per byte, masked) -> 4 signed bytes l = u - 8 via `(u + 0x78) ^ 0x80` per byte (never
// carries: 0x78 .. 0x87). Split-K over `q4_waves(N, K)` waves (8 when the tile grid is small and G % 32 == 0, else 4),
// wave w owns groups [w G / W, (w + 1) G / W) in ascending order; the LDS reduction adds the W partials in wave order.
// =====================================================================================================================
constexpr float kQ4Nmax = 8.0f;

__device__ __forceinline__ uint32_t q4_nib_to_s8(uint32_t u) { return (u + 0x78787878u) ^ 0x80808080u; }

__device__ __forceinline__ int32_t q4_level(float x, float inv) {
    int32_t l = __float2int_rn(x * inv);
    return l > 7 ? 7 : (l < -8 ? -8 : l);
}

// BF16 [rows, K] -> Q4_0 [rows, K / 2] + fp16 scales [rows, K / 32]. One thread per (row, group). The scale is the
// least-squares optimum over 19 candidate grids (`iscale = -(8 + 0.1 t) / x_max`, t in -9..9, x_max = the signed element
// of largest magnitude; the ggml `make_qx_quants` search, unweighted): for each grid the levels are fixed and the scale
// that minimises ||x - d l||^2 is d = <x, l> / <l, l>; the grid with the largest <x, l>^2 / <l, l> wins, followed by two
// Lloyd refinements. The levels are then re-derived against the fp16 scale actually stored (nearest, clamp [-8, 7]).
__global__ __launch_bounds__(256) void k_q4_quant_weight(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst,
                                                         uint16_t* __restrict__ scales, uint32_t rows, uint32_t K) {
    const uint32_t G     = K / kGroup;
    const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * G;
    if (gid >= total) return;
    const uint64_t row = gid / G;
    const uint32_t g   = static_cast<uint32_t>(gid - row * G);

    const uint16_t* sp = src + row * K + static_cast<uint64_t>(g) * kGroup;
    uint4           v[4];
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) v[i] = ld_u4(sp + i * 8u);
    float f[32];
    const float amax = unpack_group_bf16(v, f);

    float xmax = 0.0f, best_abs = -1.0f;
#pragma unroll
    for (uint32_t i = 0; i < 32u; ++i) {
        const float a = fabsf(f[i]);
        if (a > best_abs) {
            best_abs = a;
            xmax     = f[i];
        }
    }
    float d = 0.0f;
    if (amax > 0.0f && xmax != 0.0f) {
        float best_score = -1.0f;
        d                = xmax / -kQ4Nmax;
        for (int32_t t = -9; t <= 9; ++t) {
            const float iscale = -(kQ4Nmax + 0.1f * static_cast<float>(t)) / xmax;
            float       sumlx = 0.0f, suml2 = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < 32u; ++i) {
                const float l = static_cast<float>(q4_level(f[i], iscale));
                sumlx += f[i] * l;
                suml2 += l * l;
            }
            if (suml2 > 0.0f) {
                const float score = sumlx * sumlx / suml2;
                if (score > best_score) {
                    best_score = score;
                    d          = sumlx / suml2;
                }
            }
        }
        // Two Lloyd refinements (nearest-level assignment for d, then the least-squares d for those levels): each step
        // can only lower the squared error.
        for (int32_t it = 0; it < 2; ++it) {
            const float inv_d = d != 0.0f ? 1.0f / d : 0.0f;
            float       sumlx = 0.0f, suml2 = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < 32u; ++i) {
                const float l = static_cast<float>(q4_level(f[i], inv_d));
                sumlx += f[i] * l;
                suml2 += l * l;
            }
            if (suml2 > 0.0f) d = sumlx / suml2;
        }
    }
    const __half h   = __float2half_rn(fminf(fmaxf(d, -65504.0f), 65504.0f));
    const float  dh  = __half2float(h);  // the scale actually stored: quantize against IT
    const float  inv = dh != 0.0f ? 1.0f / dh : 0.0f;

    uint32_t pk[4];
#pragma unroll
    for (uint32_t w = 0; w < 4u; ++w) {  // word w = bytes 4 w .. 4 w + 3 -> half hh = w >> 1, j = 4 (w & 1) + jj
        const uint32_t hh = w >> 1;
        uint32_t       word = 0u;
#pragma unroll
        for (uint32_t jj = 0; jj < 4u; ++jj) {
            const uint32_t j  = 4u * (w & 1u) + jj;
            const uint32_t lo = static_cast<uint32_t>(q4_level(f[16u * hh + j], inv) + 8);
            const uint32_t hi = static_cast<uint32_t>(q4_level(f[16u * hh + 8u + j], inv) + 8);
            word |= (lo | (hi << 4)) << (8u * jj);
        }
        pk[w] = word;
    }
    // [P14-W3b] superblock layout: half 0 (pk[0], pk[1]) at +0, half 1 (pk[2], pk[3]) at +16 of this group's slot.
    uint8_t* const gp = dst + row * (K / 2u) + static_cast<uint64_t>(g >> 2) * 64u + ((g & 3u) >> 1) * 32u + (g & 1u) * 8u;
    *reinterpret_cast<uint2*>(gp)       = make_uint2(pk[0], pk[1]);
    *reinterpret_cast<uint2*>(gp + 16u) = make_uint2(pk[2], pk[3]);
    scales[((row >> 4) * G + g) * 16u + (row & 15u)] = __builtin_bit_cast(uint16_t, h);  // tiled [N / 16][G][16]
}

// Split-K wave count (repeated as `k_dflash_q8::q4_split_waves` in qwen4_dflash.hpp; the GPU tests pin the resulting
// FMA order bit for bit): 8 waves when the 16-column tile grid alone would leave the GPU under-occupied (< 1024 waves)
// and G % 32 == 0 (8 waves x whole 4-group superblocks), else 4.
constexpr uint32_t q4_waves(uint32_t N, uint32_t K) {
    return ((K / kGroup) % 32u == 0u && (N / 16u) * 4u < 1024u) ? 8u : 4u;
}

// Per-lane pointers of one 16-row weight tile (row = tile row + (lane & 15)), see the layout above.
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

// One in-flight superblock (4 groups) of one tile for this lane: 2 x 16 B weights + 4 x 16 B weight scales.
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

// One group: weights (A, lane = output column) x activations (B, lane = token row), exact int32, then the scale FMAs.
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

// The 4 groups of one superblock (`av` / `sa` = this lane's activation fragments / scales of those groups).
__device__ __forceinline__ void q4_superblock_fma(float (&acc)[8], const Q4Stage& st, const uint4 (&av)[4],
                                                  const float (&sa)[4]) {
    q4_group_fma(acc, st.w[0].x, st.w[0].y, av[0], st.s[0], sa[0]);
    q4_group_fma(acc, st.w[0].z, st.w[0].w, av[1], st.s[1], sa[1]);
    q4_group_fma(acc, st.w[1].x, st.w[1].y, av[2], st.s[2], sa[2]);
    q4_group_fma(acc, st.w[1].z, st.w[1].w, av[3], st.s[3], sa[3]);
}

// Activation fragments + scales of superblock `sb` for token row `mt * 16 + fr` (zeros for padded rows: those outputs
// are never stored, so skipping their loads changes nothing that is written).
__device__ __forceinline__ void q4_load_act(uint4 (&av)[4], float (&sa)[4], const uint4* aq, const float* asr, bool a_ok,
                                            uint32_t sb) {
#pragma unroll
    for (uint32_t gl = 0; gl < 4u; ++gl) {
        const uint32_t g = sb * 4u + gl;
        av[gl] = a_ok ? aq[g * 2u] : make_uint4(0u, 0u, 0u, 0u);
        sa[gl] = a_ok ? asr[g * kMTile] : 0.0f;
    }
}

// y[M, N] (BF16) = x[M, K] @ W4[N, K]^T. grid = (N / 16 (+ stall padding), ceil(M / 16)), block = kW waves (split-K).
// Weights + weight scales are prefetched one superblock ahead (register double buffer); no barrier in the main loop.
template <uint32_t kW>
__global__ __launch_bounds__(kW * 32u) void k_q4_linear(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                        const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws,
                                                        uint16_t* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t nt = blockIdx.x;
    if (nt * 16u >= N) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t mt   = blockIdx.y;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t fr   = lane & 15u;
    const uint32_t h    = lane >> 4u;
    const uint32_t G    = K / kGroup;
    const uint32_t nsb  = (G / kW) >> 2;  // superblocks per wave
    const uint32_t sb0  = wave * nsb;
    const bool     a_ok = (mt * 16u + fr) < M;

    const Q4Tile   tw  = q4_tile(w4, ws, static_cast<uint64_t>(nt) * 16u, fr, h, K, G);
    const uint4*   aq  = reinterpret_cast<const uint4*>(a8 + (static_cast<uint64_t>(mt) * 16u + fr) * K) + h;
    const float*   asr = as_t + static_cast<uint64_t>(mt) * G * kMTile + fr;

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

    __shared__ float red[kW][256];  // [wave][n_local * 16 + m_local]
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) red[wave][(h * 8u + j) * 16u + fr] = acc[j];
    lds_barrier();
    for (uint32_t idx = threadIdx.x; idx < 256u; idx += kW * 32u) {
        const uint32_t m_l = idx >> 4u, n_l = idx & 15u;  // consecutive threads -> consecutive output columns
        const uint32_t ri  = n_l * 16u + m_l;
        float          v   = red[0][ri];
#pragma unroll
        for (uint32_t w = 1; w < kW; ++w) v += red[w][ri];
        const uint32_t row = mt * 16u + m_l;
        if (row < M) out[static_cast<uint64_t>(row) * N + static_cast<uint64_t>(nt) * 16u + n_l] = f32_to_bf16_rne(v);
    }
}

// mid[M, I] (BF16) = silu(bf16(x @ Wg^T)) * bf16(x @ Wu^T) over ONE Q4_0 [2I, K] matrix (gate rows, then up rows).
// Gate and up use the exact `k_q4_linear` math (same group order, same split, same reduction order), so their
// pre-activations are bit-identical to `launch_linear_q4_0` on rows [0, I) / [I, 2I) with the same wave count.
template <uint32_t kW>
__global__ __launch_bounds__(kW * 32u) void k_q4_swiglu_gu(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                           const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws,
                                                           uint16_t* __restrict__ out, uint32_t M, uint32_t I, uint32_t K) {
    const uint32_t nt = blockIdx.x;
    if (nt * 16u >= I) return;
    const uint32_t mt   = blockIdx.y;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t fr   = lane & 15u;
    const uint32_t h    = lane >> 4u;
    const uint32_t G    = K / kGroup;
    const uint32_t nsb  = (G / kW) >> 2;
    const uint32_t sb0  = wave * nsb;
    const bool     a_ok = (mt * 16u + fr) < M;

    const Q4Tile tg  = q4_tile(w4, ws, static_cast<uint64_t>(nt) * 16u, fr, h, K, G);
    const Q4Tile tu  = q4_tile(w4, ws, static_cast<uint64_t>(I) + static_cast<uint64_t>(nt) * 16u, fr, h, K, G);
    const uint4* aq  = reinterpret_cast<const uint4*>(a8 + (static_cast<uint64_t>(mt) * 16u + fr) * K) + h;
    const float* asr = as_t + static_cast<uint64_t>(mt) * G * kMTile + fr;

    float accg[8], accu[8];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        accg[j] = 0.0f;
        accu[j] = 0.0f;
    }

    Q4Stage cg{}, cu{};
    if (nsb != 0u) {
        q4_load_stage(cg, tg, sb0);
        q4_load_stage(cu, tu, sb0);
    }
    for (uint32_t i = 0; i < nsb; ++i) {
        Q4Stage ng{}, nu{};
        if (i + 1u < nsb) {
            q4_load_stage(ng, tg, sb0 + i + 1u);
            q4_load_stage(nu, tu, sb0 + i + 1u);
        }
        uint4 av[4];
        float sa[4];
        q4_load_act(av, sa, aq, asr, a_ok, sb0 + i);
        q4_superblock_fma(accg, cg, av, sa);
        q4_superblock_fma(accu, cu, av, sa);
        cg = ng;
        cu = nu;
    }

    __shared__ float red_g[kW][256];
    __shared__ float red_u[kW][256];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        red_g[wave][(h * 8u + j) * 16u + fr] = accg[j];
        red_u[wave][(h * 8u + j) * 16u + fr] = accu[j];
    }
    lds_barrier();
    for (uint32_t idx = threadIdx.x; idx < 256u; idx += kW * 32u) {
        const uint32_t m_l = idx >> 4u, n_l = idx & 15u;
        const uint32_t ri  = n_l * 16u + m_l;
        float          vg  = red_g[0][ri];
        float          vu  = red_u[0][ri];
#pragma unroll
        for (uint32_t w = 1; w < kW; ++w) {
            vg += red_g[w][ri];
            vu += red_u[w][ri];
        }
        const float    g   = bf16_round(vg);
        const float    u   = bf16_round(vu);
        const float    s   = g / (1.0f + expf(-g));
        const uint32_t row = mt * 16u + m_l;
        if (row < M) out[static_cast<uint64_t>(row) * I + static_cast<uint64_t>(nt) * 16u + n_l] = f32_to_bf16_rne(s * u);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [P16-W13] `MAGNETO_Q4_DFLASH_W13`: 2-group-pair software-pipelined Q4_0 GEMM & fused SwiGLU (`k_q4_linear_w13` /
// `k_q4_swiglu_gu_w13`). Prefetches 2 groups of weights (`uint4`) + activations (`2 x uint4` + `2 x float` scales) one
// pair ahead while streaming per-group `uint4` weight scales right ahead of `wmma_i8` (`__launch_bounds__(kW*32,
// kW==8?2:4)`: measured ISA `vgpr_count=79` for `k_q4_linear_w13` down from `109`, `vgpr_count=95` for
// `k_q4_swiglu_gu_w13` down from `171`, `PRIV=0, VSP=0, SSP=0`) with zero new barriers and exact ascending-group FMA
// + wave reduction order -> 0-bit-diff vs legacy.
// ---------------------------------------------------------------------------------------------------------------------
struct Q4PairLinStage {
    uint4 w;     // half h of groups 2p (.x/.y) and 2p+1 (.z/.w)
    uint4 a[2];  // activations of groups 2p, 2p+1
    float sa[2]; // activation scales of groups 2p, 2p+1
};

__device__ __forceinline__ void q4_load_pair_lin(Q4PairLinStage& st, const Q4Tile& tw, const uint4* aq,
                                                 const float* asr, bool a_ok, uint32_t p) {
    st.w     = tw.w[p * 2u];
    st.a[0]  = a_ok ? aq[p * 4u] : make_uint4(0u, 0u, 0u, 0u);
    st.a[1]  = a_ok ? aq[p * 4u + 2u] : make_uint4(0u, 0u, 0u, 0u);
    st.sa[0] = a_ok ? asr[(p * 2u) * kMTile] : 0.0f;
    st.sa[1] = a_ok ? asr[(p * 2u + 1u) * kMTile] : 0.0f;
}

template <uint32_t kW>
__global__ __launch_bounds__(kW * 32u, (kW == 8u ? 2 : 4))
void k_q4_linear_w13(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                     const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws,
                     uint16_t* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t nt = blockIdx.x;
    if (nt * 16u >= N) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t mt    = blockIdx.y;
    const uint32_t wave  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t fr    = lane & 15u;
    const uint32_t h     = lane >> 4u;
    const uint32_t G     = K / kGroup;
    const uint32_t npair = (G / kW) >> 1;  // 2-group pairs per wave
    const uint32_t p0    = wave * npair;
    const bool     a_ok  = (mt * 16u + fr) < M;

    const Q4Tile tw  = q4_tile(w4, ws, static_cast<uint64_t>(nt) * 16u, fr, h, K, G);
    const uint4* aq  = reinterpret_cast<const uint4*>(a8 + (static_cast<uint64_t>(mt) * 16u + fr) * K) + h;
    const float* asr = as_t + static_cast<uint64_t>(mt) * G * kMTile + fr;

    float acc[8];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) acc[j] = 0.0f;

    Q4PairLinStage cur{};
    if (npair != 0u) q4_load_pair_lin(cur, tw, aq, asr, a_ok, p0);
    for (uint32_t i = 0; i < npair; ++i) {
        const uint32_t p = p0 + i;
        Q4PairLinStage nxt{};
        if (i + 1u < npair) q4_load_pair_lin(nxt, tw, aq, asr, a_ok, p + 1u);
        const uint4 s0 = tw.s[p * 4u];
        q4_group_fma(acc, cur.w.x, cur.w.y, cur.a[0], s0, cur.sa[0]);
        const uint4 s1 = tw.s[p * 4u + 2u];
        q4_group_fma(acc, cur.w.z, cur.w.w, cur.a[1], s1, cur.sa[1]);
        cur = nxt;
    }

    __shared__ float red[kW][256];  // [wave][n_local * 16 + m_local]
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) red[wave][(h * 8u + j) * 16u + fr] = acc[j];
    lds_barrier();
    for (uint32_t idx = threadIdx.x; idx < 256u; idx += kW * 32u) {
        const uint32_t m_l = idx >> 4u, n_l = idx & 15u;  // consecutive threads -> consecutive output columns
        const uint32_t ri  = n_l * 16u + m_l;
        float          v   = red[0][ri];
#pragma unroll
        for (uint32_t w = 1; w < kW; ++w) v += red[w][ri];
        const uint32_t row = mt * 16u + m_l;
        if (row < M) out[static_cast<uint64_t>(row) * N + static_cast<uint64_t>(nt) * 16u + n_l] = f32_to_bf16_rne(v);
    }
}

struct Q4PairGuStage {
    uint4 wg, wu;
    uint4 a[2];
    float sa[2];
};

__device__ __forceinline__ void q4_load_pair_gu(Q4PairGuStage& st, const Q4Tile& tg, const Q4Tile& tu,
                                                const uint4* aq, const float* asr, bool a_ok, uint32_t p) {
    st.wg    = tg.w[p * 2u];
    st.wu    = tu.w[p * 2u];
    st.a[0]  = a_ok ? aq[p * 4u] : make_uint4(0u, 0u, 0u, 0u);
    st.a[1]  = a_ok ? aq[p * 4u + 2u] : make_uint4(0u, 0u, 0u, 0u);
    st.sa[0] = a_ok ? asr[(p * 2u) * kMTile] : 0.0f;
    st.sa[1] = a_ok ? asr[(p * 2u + 1u) * kMTile] : 0.0f;
}

template <uint32_t kW, bool kToLds>
__device__ __forceinline__ void q4_swiglu_gu_tile_w13(
    const int8_t* __restrict__ a8, const float* __restrict__ as_t, const uint8_t* __restrict__ w4,
    const uint16_t* __restrict__ ws, float (*red_g)[256], float (*red_u)[256], uint16_t* out, uint32_t mt,
    uint32_t nt, uint32_t col_off, uint32_t M, uint32_t I, uint32_t K) {
    const uint32_t wave  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t fr    = lane & 15u;
    const uint32_t h     = lane >> 4u;
    const uint32_t G     = K / kGroup;
    const uint32_t npair = (G / kW) >> 1;
    const uint32_t p0    = wave * npair;
    const bool     a_ok  = (mt * 16u + fr) < M;

    const Q4Tile tg  = q4_tile(w4, ws, static_cast<uint64_t>(nt) * 16u, fr, h, K, G);
    const Q4Tile tu  = q4_tile(w4, ws, static_cast<uint64_t>(I) + static_cast<uint64_t>(nt) * 16u, fr, h, K, G);
    const uint4* aq  = reinterpret_cast<const uint4*>(a8 + (static_cast<uint64_t>(mt) * 16u + fr) * K) + h;
    const float* asr = as_t + static_cast<uint64_t>(mt) * G * kMTile + fr;

    float accg[8], accu[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        accg[j] = 0.0f;
        accu[j] = 0.0f;
    }

    Q4PairGuStage cur{};
    if (npair != 0u) q4_load_pair_gu(cur, tg, tu, aq, asr, a_ok, p0);
    for (uint32_t i = 0u; i < npair; ++i) {
        const uint32_t p = p0 + i;
        Q4PairGuStage nxt{};
        if (i + 1u < npair) q4_load_pair_gu(nxt, tg, tu, aq, asr, a_ok, p + 1u);
        const uint4 sg0 = tg.s[p * 4u];
        const uint4 su0 = tu.s[p * 4u];
        q4_group_fma(accg, cur.wg.x, cur.wg.y, cur.a[0], sg0, cur.sa[0]);
        q4_group_fma(accu, cur.wu.x, cur.wu.y, cur.a[0], su0, cur.sa[0]);
        const uint4 sg1 = tg.s[p * 4u + 2u];
        const uint4 su1 = tu.s[p * 4u + 2u];
        q4_group_fma(accg, cur.wg.z, cur.wg.w, cur.a[1], sg1, cur.sa[1]);
        q4_group_fma(accu, cur.wu.z, cur.wu.w, cur.a[1], su1, cur.sa[1]);
        cur = nxt;
    }

#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        red_g[wave][(h * 8u + j) * 16u + fr] = accg[j];
        red_u[wave][(h * 8u + j) * 16u + fr] = accu[j];
    }
    lds_barrier();
    for (uint32_t idx = threadIdx.x; idx < 256u; idx += kW * 32u) {
        const uint32_t m_l = idx >> 4u, n_l = idx & 15u;
        const uint32_t ri  = n_l * 16u + m_l;
        float          vg  = red_g[0][ri];
        float          vu  = red_u[0][ri];
#pragma unroll
        for (uint32_t w = 1u; w < kW; ++w) {
            vg += red_g[w][ri];
            vu += red_u[w][ri];
        }
        const float    g   = bf16_round(vg);
        const float    u   = bf16_round(vu);
        const float    s   = g / (1.0f + expf(-g));
        const uint32_t row = mt * 16u + m_l;
        if (row < M) {
            const uint16_t bf = f32_to_bf16_rne(s * u);
            if constexpr (kToLds) {
                out[m_l * 32u + col_off + n_l] = bf;
            } else {
                out[static_cast<uint64_t>(row) * I + static_cast<uint64_t>(nt) * 16u + n_l] = bf;
            }
        }
    }
}

template <uint32_t kW>
__global__ __launch_bounds__(kW * 32u, (kW == 8u ? 2 : 4))
void k_q4_swiglu_gu_w13(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                        const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws,
                        uint16_t* __restrict__ out, uint32_t M, uint32_t I, uint32_t K) {
    const uint32_t nt = blockIdx.x;
    if (nt * 16u >= I) return;
    __shared__ float red_g[kW][256];
    __shared__ float red_u[kW][256];
    q4_swiglu_gu_tile_w13<kW, false>(a8, as_t, w4, ws, red_g, red_u, out, blockIdx.y, nt, 0u, M, I, K);
}

// ---------------------------------------------------------------------------------------------------------------------
// [P16-W14] Fused Q4_0 gate+up+SwiGLU + Q8_0 activation quantization (`k_q4_swiglu_gu_q8_w14`).
// One block computes 32 consecutive `I` columns (`nt0 = 2 * g_out`, `nt1 = 2 * g_out + 1`) using the exact `w13`
// 2-group-pair loop and `kW = q4_waves(I, K)` reduction order into `s_mid[16][32]`, then quantizes each 32-element row
// across wave32 directly into `out_q8` + `out_as_t` (0-bit-diff vs `launch_swiglu_gu_q4_0` + `launch_quantize_act_q8_0`,
// including padded rows `M .. Mpad - 1`). LDS-only barriers (`g_inv = 0`), `PRIV = 0`.
// ---------------------------------------------------------------------------------------------------------------------
template <uint32_t kW>
__global__ __launch_bounds__(kW * 32u, (kW == 8u ? 2 : 4))
void k_q4_swiglu_gu_q8_w14(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                           const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws,
                           int8_t* __restrict__ out_q8, float* __restrict__ out_as_t, uint32_t M, uint32_t I,
                           uint32_t K) {
    const uint32_t g_out = blockIdx.x;
    if (g_out * 32u >= I) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t mt = blockIdx.y;

    __shared__ float    red_g[kW][256];
    __shared__ float    red_u[kW][256];
    __shared__ uint16_t s_mid[16][32];

    q4_swiglu_gu_tile_w13<kW, true>(a8, as_t, w4, ws, red_g, red_u, &s_mid[0][0], mt, 2u * g_out, 0u, M, I, K);
    lds_barrier();
    q4_swiglu_gu_tile_w13<kW, true>(a8, as_t, w4, ws, red_g, red_u, &s_mid[0][0], mt, 2u * g_out + 1u, 16u, M, I, K);
    lds_barrier();

    const uint32_t wave  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t G_out = I / kGroup;
    for (uint32_t r = wave; r < 16u; r += kW) {
        const uint32_t row  = mt * 16u + r;
        const float    f    = (row < M) ? bf_lo_f(static_cast<uint32_t>(s_mid[r][lane])) : 0.0f;
        float          amax = fabsf(f);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float d   = amax / 127.0f;
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        int         q   = __float2int_rn(f * inv);
        q               = q > 127 ? 127 : (q < -127 ? -127 : q);
        out_q8[static_cast<uint64_t>(row) * I + static_cast<uint64_t>(g_out) * kGroup + lane] =
            static_cast<int8_t>(q);
        if (lane == 0u) out_as_t[(static_cast<uint64_t>(mt) * G_out + g_out) * kMTile + r] = d;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [P25] `MAGNETO_Q4_DF_KERN_P25`:
//   1. `k_q4_linear_p25<kW>`: 2-group-pair software-pipelined Q4_0 linear prefetching weights + weight scales + activations
//      one pair ahead (zero exposed scale/activation load stalls), skipping padded rows in epilogue -> 0-bit-diff.
//   2. `k_q4_swiglu_gu_q8_p25<kW>`: 2-slot concurrent gate|up|SwiGLU->Q8_0 (both 16-col tiles of a 32-col Q8_0 group run in
//      parallel across 2 * kW waves -> half the K-loop latency and 2 LDS barriers instead of 4), batch-issued scale loads,
//      fast padded-row zeroing -> 0-bit-diff vs `k_q4_swiglu_gu_q8_w14`.
// ---------------------------------------------------------------------------------------------------------------------
struct Q4PairLinStageP25 {
    uint4 w;
    uint4 s[2];
    uint4 a[2];
    float sa[2];
};

__device__ __forceinline__ void q4_load_pair_lin_p25(Q4PairLinStageP25& st, const Q4Tile& tw, const uint4* aq,
                                                     const float* asr, bool a_ok, uint32_t p) {
    st.w     = tw.w[p * 2u];
    st.s[0]  = tw.s[p * 4u];
    st.s[1]  = tw.s[p * 4u + 2u];
    st.a[0]  = a_ok ? aq[p * 4u] : make_uint4(0u, 0u, 0u, 0u);
    st.a[1]  = a_ok ? aq[p * 4u + 2u] : make_uint4(0u, 0u, 0u, 0u);
    st.sa[0] = a_ok ? asr[(p * 2u) * kMTile] : 0.0f;
    st.sa[1] = a_ok ? asr[(p * 2u + 1u) * kMTile] : 0.0f;
}

template <uint32_t kW>
__global__ __launch_bounds__(kW * 32u, (kW == 8u ? 2 : 4)) void k_q4_linear_p25(
    const int8_t* __restrict__ a8, const float* __restrict__ as_t, const uint8_t* __restrict__ w4,
    const uint16_t* __restrict__ ws, uint16_t* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t nt = blockIdx.x;
    if (nt * 16u >= N) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t mt    = blockIdx.y;
    const uint32_t wave  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t fr    = lane & 15u;
    const uint32_t h     = lane >> 4u;
    const uint32_t G     = K / kGroup;
    const uint32_t npair = (G / kW) >> 1;
    const uint32_t p0    = wave * npair;
    const bool     a_ok  = (mt * 16u + fr) < M;

    const Q4Tile tw  = q4_tile(w4, ws, static_cast<uint64_t>(nt) * 16u, fr, h, K, G);
    const uint4* aq  = reinterpret_cast<const uint4*>(a8 + (static_cast<uint64_t>(mt) * 16u + fr) * K) + h;
    const float* asr = as_t + static_cast<uint64_t>(mt) * G * kMTile + fr;

    float acc[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

    Q4PairLinStageP25 cur{};
    if (npair != 0u) q4_load_pair_lin_p25(cur, tw, aq, asr, a_ok, p0);
    for (uint32_t i = 0u; i < npair; ++i) {
        const uint32_t    p = p0 + i;
        Q4PairLinStageP25 nxt{};
        if (i + 1u < npair) q4_load_pair_lin_p25(nxt, tw, aq, asr, a_ok, p + 1u);
        q4_group_fma(acc, cur.w.x, cur.w.y, cur.a[0], cur.s[0], cur.sa[0]);
        q4_group_fma(acc, cur.w.z, cur.w.w, cur.a[1], cur.s[1], cur.sa[1]);
        cur = nxt;
    }

    __shared__ float red[kW][256];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) red[wave][(h * 8u + j) * 16u + fr] = acc[j];
    lds_barrier();
    for (uint32_t idx = threadIdx.x; idx < 256u; idx += kW * 32u) {
        const uint32_t m_l = idx >> 4u, n_l = idx & 15u;
        const uint32_t row = mt * 16u + m_l;
        if (row < M) {
            const uint32_t ri = n_l * 16u + m_l;
            float          v  = red[0][ri];
#pragma unroll
            for (uint32_t w = 1u; w < kW; ++w) v += red[w][ri];
            out[static_cast<uint64_t>(row) * N + static_cast<uint64_t>(nt) * 16u + n_l] = f32_to_bf16_rne(v);
        }
    }
}

template <uint32_t kW>
__global__ __launch_bounds__(2u * kW * 32u, (kW == 8u ? 1 : 2)) void k_q4_swiglu_gu_q8_p25(
    const int8_t* __restrict__ a8, const float* __restrict__ as_t, const uint8_t* __restrict__ w4,
    const uint16_t* __restrict__ ws, int8_t* __restrict__ out_q8, float* __restrict__ out_as_t, uint32_t M, uint32_t I,
    uint32_t K) {
    constexpr uint32_t kThreads = 2u * kW * 32u;
    const uint32_t     g_out    = blockIdx.x;
    if (g_out * 32u >= I) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t mt   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t slot = wave / kW;           // 0 = tile 2*g_out, 1 = tile 2*g_out + 1
    const uint32_t wl   = wave - slot * kW;    // split-K wave 0 .. kW - 1
    const uint32_t fr   = lane & 15u;
    const uint32_t h    = lane >> 4u;
    const uint32_t G    = K / kGroup;
    const uint32_t npair = (G / kW) >> 1;
    const uint32_t p0   = wl * npair;
    const bool     a_ok = (mt * 16u + fr) < M;
    const uint32_t nt   = 2u * g_out + slot;

    const Q4Tile tg  = q4_tile(w4, ws, static_cast<uint64_t>(nt) * 16u, fr, h, K, G);
    const Q4Tile tu  = q4_tile(w4, ws, static_cast<uint64_t>(I) + static_cast<uint64_t>(nt) * 16u, fr, h, K, G);
    const uint4* aq  = reinterpret_cast<const uint4*>(a8 + (static_cast<uint64_t>(mt) * 16u + fr) * K) + h;
    const float* asr = as_t + static_cast<uint64_t>(mt) * G * kMTile + fr;

    float accg[8], accu[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        accg[j] = 0.0f;
        accu[j] = 0.0f;
    }

    Q4PairGuStage cur{};
    if (npair != 0u) q4_load_pair_gu(cur, tg, tu, aq, asr, a_ok, p0);
    for (uint32_t i = 0u; i < npair; ++i) {
        const uint32_t p = p0 + i;
        Q4PairGuStage  nxt{};
        if (i + 1u < npair) q4_load_pair_gu(nxt, tg, tu, aq, asr, a_ok, p + 1u);
        const uint4 sg0 = tg.s[p * 4u];
        const uint4 su0 = tu.s[p * 4u];
        const uint4 sg1 = tg.s[p * 4u + 2u];
        const uint4 su1 = tu.s[p * 4u + 2u];
        q4_group_fma(accg, cur.wg.x, cur.wg.y, cur.a[0], sg0, cur.sa[0]);
        q4_group_fma(accu, cur.wu.x, cur.wu.y, cur.a[0], su0, cur.sa[0]);
        q4_group_fma(accg, cur.wg.z, cur.wg.w, cur.a[1], sg1, cur.sa[1]);
        q4_group_fma(accu, cur.wu.z, cur.wu.w, cur.a[1], su1, cur.sa[1]);
        cur = nxt;
    }

    __shared__ float    red_g[2][kW][256];
    __shared__ float    red_u[2][kW][256];
    __shared__ uint16_t s_mid[16][32];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        red_g[slot][wl][(h * 8u + j) * 16u + fr] = accg[j];
        red_u[slot][wl][(h * 8u + j) * 16u + fr] = accu[j];
    }
    lds_barrier();

    for (uint32_t idx = tid; idx < 512u; idx += kThreads) {
        const uint32_t s   = idx >> 8u;
        const uint32_t i   = idx & 255u;
        const uint32_t m_l = i >> 4u;
        const uint32_t n_l = i & 15u;
        const uint32_t row = mt * 16u + m_l;
        if (row < M) {
            const uint32_t ri = n_l * 16u + m_l;
            float          vg = red_g[s][0][ri];
            float          vu = red_u[s][0][ri];
#pragma unroll
            for (uint32_t w = 1u; w < kW; ++w) {
                vg += red_g[s][w][ri];
                vu += red_u[s][w][ri];
            }
            const float g            = bf16_round(vg);
            const float u            = bf16_round(vu);
            const float sv           = g / (1.0f + expf(-g));
            s_mid[m_l][s * 16u + n_l] = f32_to_bf16_rne(sv * u);
        }
    }
    lds_barrier();

    const uint32_t G_out = I / kGroup;
    for (uint32_t r = wave; r < 16u; r += 2u * kW) {
        const uint32_t row = mt * 16u + r;
        if (row >= M) {  // wave-uniform padded activation row
            out_q8[static_cast<uint64_t>(row) * I + static_cast<uint64_t>(g_out) * kGroup + lane] = 0;
            if (lane == 0u) out_as_t[(static_cast<uint64_t>(mt) * G_out + g_out) * kMTile + r] = 0.0f;
            continue;
        }
        const float f    = bf_lo_f(static_cast<uint32_t>(s_mid[r][lane]));
        float       amax = fabsf(f);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float d   = amax / 127.0f;
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        int         q   = __float2int_rn(f * inv);
        q               = q > 127 ? 127 : (q < -127 ? -127 : q);
        out_q8[static_cast<uint64_t>(row) * I + static_cast<uint64_t>(g_out) * kGroup + lane] =
            static_cast<int8_t>(q);
        if (lane == 0u) out_as_t[(static_cast<uint64_t>(mt) * G_out + g_out) * kMTile + r] = d;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [P27] `MAGNETO_Q4_DF_FUSE_P27` (see models/qwen4/kernels/qwen4_dflash.hpp for the design notes).
//   p27_q4_tile_acc: ONE 16 x 16 Q4_0 tile chain of one wave over its split-K slice [sb0, sb0 + nsb) superblocks, with the
//   weights, weight scales, activation fragments and activation scales of superblock i + 1 all issued before the FMAs of
//   superblock i (the legacy k_q4_linear loaded the activations of superblock i AFTER issuing superblock i + 1; gfx12 retires
//   loads in order, so its wait on them also drained the prefetch). The arithmetic is q4_superblock_fma on the same values in
//   the same ascending group order => acc is bit-identical to k_q4_linear<kW> / the w13 / p25 pair variants.
// ---------------------------------------------------------------------------------------------------------------------
struct Q4ActStageP27 {
    uint4 a[4];   // activation fragments of the 4 groups of one superblock
    float sa[4];  // their activation scales
};

__device__ __forceinline__ void p27_q4_tile_acc(float (&acc)[8], const Q4Tile& tw, const uint4* aq, const float* asr, bool a_ok,
                                                uint32_t sb0, uint32_t nsb) {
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
}

// == k_q4_linear<kW> (same grid / block / split / LDS reduction / epilogue), main loop = p27_q4_tile_acc.
template <uint32_t kW>
__global__ __launch_bounds__(kW * 32u) void k_p27_q4_linear(const int8_t* __restrict__ a8, const float* __restrict__ as_t,
                                                            const uint8_t* __restrict__ w4, const uint16_t* __restrict__ ws,
                                                            uint16_t* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t nt = blockIdx.x;
    if (nt * 16u >= N) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t mt   = blockIdx.y;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t fr   = lane & 15u;
    const uint32_t h    = lane >> 4u;
    const uint32_t G    = K / kGroup;
    const uint32_t nsb  = (G / kW) >> 2;  // superblocks per wave
    const uint32_t sb0  = wave * nsb;
    const bool     a_ok = (mt * 16u + fr) < M;

    const Q4Tile tw  = q4_tile(w4, ws, static_cast<uint64_t>(nt) * 16u, fr, h, K, G);
    const uint4* aq  = reinterpret_cast<const uint4*>(a8 + (static_cast<uint64_t>(mt) * 16u + fr) * K) + h;
    const float* asr = as_t + static_cast<uint64_t>(mt) * G * kMTile + fr;

    float acc[8];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) acc[j] = 0.0f;
    p27_q4_tile_acc(acc, tw, aq, asr, a_ok, sb0, nsb);

    __shared__ float red[kW][256];  // [wave][n_local * 16 + m_local]
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) red[wave][(h * 8u + j) * 16u + fr] = acc[j];
    lds_barrier();
    for (uint32_t idx = threadIdx.x; idx < 256u; idx += kW * 32u) {
        const uint32_t m_l = idx >> 4u, n_l = idx & 15u;  // consecutive threads -> consecutive output columns
        const uint32_t row = mt * 16u + m_l;
        if (row < M) {  // padded rows are never stored (their sums are never read)
            const uint32_t ri = n_l * 16u + m_l;
            float          v  = red[0][ri];
#pragma unroll
            for (uint32_t w = 1; w < kW; ++w) v += red[w][ri];
            out[static_cast<uint64_t>(row) * N + static_cast<uint64_t>(nt) * 16u + n_l] = f32_to_bf16_rne(v);
        }
    }
}

// == k_q4_swiglu_gu_q8_w14<kW> (same grid: one block per 32-column Q8_0 group x M tile; same kW split; same reduction order and
// epilogue), block = 4 units x kW waves: unit u -> tile (u >> 1) of the group (columns [32 g_out + 16 (u >> 1), +16)), matrix
// (u & 1) (0 = gate rows [0, I), 1 = up rows [I, 2I)). Every (tile, gate | up) partial is the W14 chain of that tile / matrix
// (W14's w13 pair loop and p27_q4_tile_acc perform the identical q4_group_fma sequence over the identical slice).
template <uint32_t kW>
__global__ __launch_bounds__(4u * kW * 32u) void k_p27_swiglu_gu_q8(const int8_t* __restrict__ a8,
                                                                    const float* __restrict__ as_t,
                                                                    const uint8_t* __restrict__ w4,
                                                                    const uint16_t* __restrict__ ws,
                                                                    int8_t* __restrict__ out_q8,
                                                                    float* __restrict__ out_as_t, uint32_t M, uint32_t I,
                                                                    uint32_t K) {
    constexpr uint32_t kUnits   = 4u;
    constexpr uint32_t kThreads = kUnits * kW * 32u;
    constexpr uint32_t kWaves   = kUnits * kW;
    static_assert(kWaves >= 16u, "one wave per padded M-tile row in the Q8_0 epilogue");
    const uint32_t g_out = blockIdx.x;
    if (g_out * 32u >= I) return;  // 2048-wave-stall padding block (uniform, before any barrier)
    const uint32_t mt   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t unit = wave / kW;          // 0 .. 3
    const uint32_t wl   = wave - unit * kW;  // split-K wave 0 .. kW - 1
    const uint32_t tile = unit >> 1u;        // 0: tile 2 g_out, 1: tile 2 g_out + 1
    const uint32_t fr   = lane & 15u;
    const uint32_t h    = lane >> 4u;
    const uint32_t G    = K / kGroup;
    const uint32_t nsb  = (G / kW) >> 2;  // == 2 * W14's pairs per wave (K % 512 == 0)
    const uint32_t sb0  = wl * nsb;
    const bool     a_ok = (mt * 16u + fr) < M;

    const uint64_t row0 = ((unit & 1u) != 0u ? static_cast<uint64_t>(I) : 0u) + (2u * static_cast<uint64_t>(g_out) + tile) * 16u;
    const Q4Tile   tw   = q4_tile(w4, ws, row0, fr, h, K, G);
    const uint4*   aq   = reinterpret_cast<const uint4*>(a8 + (static_cast<uint64_t>(mt) * 16u + fr) * K) + h;
    const float*   asr  = as_t + static_cast<uint64_t>(mt) * G * kMTile + fr;

    float acc[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;
    p27_q4_tile_acc(acc, tw, aq, asr, a_ok, sb0, nsb);

    __shared__ float    red[kUnits][kW][256];  // [unit][wave][n_local * 16 + m_local]: 16 KiB at kW = 4
    __shared__ uint16_t s_mid[16][32];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) red[unit][wl][(h * 8u + j) * 16u + fr] = acc[j];
    lds_barrier();

    // W14 epilogue (q4_swiglu_gu_tile_w13<kW, true>) for both tiles: idx = tile * 256 + m_l * 16 + n_l.
    for (uint32_t idx = tid; idx < 2u * 256u; idx += kThreads) {
        const uint32_t s   = idx >> 8u;
        const uint32_t i   = idx & 255u;
        const uint32_t m_l = i >> 4u, n_l = i & 15u;
        const uint32_t ri  = n_l * 16u + m_l;
        float          vg  = red[2u * s][0][ri];
        float          vu  = red[2u * s + 1u][0][ri];
#pragma unroll
        for (uint32_t w = 1u; w < kW; ++w) {
            vg += red[2u * s][w][ri];
            vu += red[2u * s + 1u][w][ri];
        }
        const float    g   = bf16_round(vg);
        const float    u   = bf16_round(vu);
        const float    sv  = g / (1.0f + expf(-g));
        const uint32_t row = mt * 16u + m_l;
        if (row < M) s_mid[m_l][s * 16u + n_l] = f32_to_bf16_rne(sv * u);
    }
    lds_barrier();

    // W14 Q8_0 quantization verbatim (rows >= M: f = 0 => int8 0 / scale 0.0f); one wave per row (kWaves >= 16).
    const uint32_t G_out = I / kGroup;
    for (uint32_t r = wave; r < 16u; r += kWaves) {
        const uint32_t row  = mt * 16u + r;
        const float    f    = (row < M) ? bf_lo_f(static_cast<uint32_t>(s_mid[r][lane])) : 0.0f;
        float          amax = fabsf(f);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float d   = amax / 127.0f;
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        int         q   = __float2int_rn(f * inv);
        q               = q > 127 ? 127 : (q < -127 ? -127 : q);
        out_q8[static_cast<uint64_t>(row) * I + static_cast<uint64_t>(g_out) * kGroup + lane] =
            static_cast<int8_t>(q);
        if (lane == 0u) out_as_t[(static_cast<uint64_t>(mt) * G_out + g_out) * kMTile + r] = d;
    }
}

// =====================================================================================================================
// [P16-W15] Fused DFlash2 producer + Q8_0 activation quantization (MAGNETO_Q4_DFLASH_FUSE_ACTQ8_W15).
//
// Qwen4-local copies of core/kernels/dflash_ops.hip `k_dflash_rmsnorm` / `k_dflash_dyn_conv_vec8` /
// `k_dflash_dyn_conv_res_norm` (the GENERIC hidden-size paths: Qwen4 H != 2304, so the 288-thread fast_d2304 path never
// runs; `H % 512 == 0` is required by the Q8_0 linears anyway). The arithmetic expressions and reduction orders are
// copied TEXTUALLY (this TU is IEEE-strict, -ffp-contract=off), so the BF16 outputs are bit-identical to the core
// kernels. On top, the BF16-ROUNDED outputs are quantized exactly like `k_q8_quant_act`:
//   d = amax(32 values) / 127.0f (f32, no half rounding), inv = d > 0 ? 1 / d : 0, q = clamp(rint(f * inv), -127, 127),
//   a8[row, k] = q, as_t[((row >> 4) * G + g) * 16 + (row & 15)] = d, G = K / 32,
// and the padded rows [T, Mpad) get int8 0 / scale 0.0f (what `launch_quantize_act_q8_0` writes), so a stale a8 scratch
// never leaks into a 16-row M tile. amax is an fmaxf butterfly over the lanes of one 32-value group (order independent).
// =====================================================================================================================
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

__device__ __forceinline__ float4 w15_ld_bf4(const uint16_t* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        const uint2 p = *reinterpret_cast<const uint2*>(ptr);
        return make_float4(bf_lo_f(p.x), bf_hi_f(p.x), bf_lo_f(p.y), bf_hi_f(p.y));
    }
    return make_float4(w15_bf16_to_f32(ptr[0]), w15_bf16_to_f32(ptr[1]), w15_bf16_to_f32(ptr[2]),
                       w15_bf16_to_f32(ptr[3]));
}

__device__ __forceinline__ void w15_st_bf4(uint16_t* ptr, float4 v) {
    const uint32_t p0 = w15_pack_bf16x2(v.x, v.y);
    const uint32_t p1 = w15_pack_bf16x2(v.z, v.w);
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        *reinterpret_cast<uint2*>(ptr) = make_uint2(p0, p1);
    } else {
        ptr[0] = static_cast<uint16_t>(p0 & 0xFFFFu);
        ptr[1] = static_cast<uint16_t>(p0 >> 16);
        ptr[2] = static_cast<uint16_t>(p1 & 0xFFFFu);
        ptr[3] = static_cast<uint16_t>(p1 >> 16);
    }
}

__device__ __forceinline__ float w15_dot4(float4 a, float4 b) {
    float s = a.x * b.x;
    s       = fmaf(a.y, b.y, s);
    s       = fmaf(a.z, b.z, s);
    s       = fmaf(a.w, b.w, s);
    return s;
}

__device__ __forceinline__ float w15_wave_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// q = clamp(rint(f * inv), -127, 127) as the low byte of a uint32 (== quant_store_group's per-element step).
__device__ __forceinline__ uint32_t w15_q8_byte(float f, float inv) {
    int q = __float2int_rn(f * inv);
    q     = q > 127 ? 127 : (q < -127 ? -127 : q);
    return static_cast<uint32_t>(q) & 0xFFu;
}

// Padded activation rows [T, Mpad): int8 0 and scale 0.0f (== k_q8_quant_act's zero rows). `nthr` threads of one block.
__device__ __forceinline__ void w15_zero_pad_row(int8_t* a8, float* as_t, uint32_t row, uint32_t K, uint32_t tid,
                                                 uint32_t nthr) {
    const uint32_t G = K / kGroup;
    for (uint32_t i = tid * 4u; i < K; i += nthr * 4u) {
        *reinterpret_cast<uint32_t*>(a8 + static_cast<uint64_t>(row) * K + i) = 0u;
    }
    for (uint32_t g = tid; g < G; g += nthr) {
        as_t[(static_cast<uint64_t>(row >> 4) * G + g) * kMTile + (row & 15u)] = 0.0f;
    }
}

// ---- rmsnorm -> q8 (core k_dflash_rmsnorm, src_row_offset == 0, seq_stride == 0, pack_k == 0, generic path, 256 thr) ----
__global__ __launch_bounds__(256) void k_w15_rmsnorm_q8(const uint16_t* src /* may alias dst, like the core kernel */,
                                                        const uint16_t* __restrict__ w, uint16_t* dst,
                                                        int8_t* __restrict__ a8,
                                                        float* __restrict__ as_t, uint32_t T, uint32_t dim, float eps) {
    const uint32_t r   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (r >= T) {  // block-uniform padded activation row (grid.x == Mpad)
        w15_zero_pad_row(a8, as_t, r, dim, tid, 256u);
        return;
    }
    const uint32_t wave   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t nwaves = blockDim.x >> 5u;
    const uint32_t G      = dim / kGroup;

    const uint16_t* x_row = src + static_cast<uint64_t>(r) * dim;
    uint16_t*       y_row = dst + static_cast<uint64_t>(r) * dim;

    float ss = 0.0f;
    for (uint32_t i = tid * 4u; i < dim; i += blockDim.x * 4u) {
        const float4 xf = w15_ld_bf4(x_row + i);
        ss += w15_dot4(xf, xf);
    }
    ss = w15_wave_sum(ss);

    __shared__ float s_ss[9];
    __shared__ float s_inv;
    if (lane == 0u) s_ss[wave] = ss;
    lds_barrier();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w_i = 0u; w_i < nwaves; ++w_i) tot += s_ss[w_i];
        s_inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    lds_barrier();
    const float inv_rms = s_inv;

    // One iteration = 1024 elements; a 32-value quantization group = 8 consecutive threads (4 contiguous elements each).
    // dim % 32 == 0, so the 8-lane groups are all-active or all-inactive; every lane runs the shuffles.
    for (uint32_t i0 = 0u; i0 < dim; i0 += blockDim.x * 4u) {
        const uint32_t i      = i0 + tid * 4u;
        const bool     active = i < dim;
        float4         xf     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4         wf     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            xf = w15_ld_bf4(x_row + i);
            wf = w15_ld_bf4(w + i);
        }
        const float4 o = make_float4(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y, xf.z * inv_rms * wf.z,
                                     xf.w * inv_rms * wf.w);
        const uint32_t p0 = w15_pack_bf16x2(o.x, o.y);
        const uint32_t p1 = w15_pack_bf16x2(o.z, o.w);
        if (active) w15_st_bf4(y_row + i, o);
        const float r0 = bf_lo_f(p0), r1 = bf_hi_f(p0), r2 = bf_lo_f(p1), r3 = bf_hi_f(p1);
        // seeded with 0 like k_q8_quant_act (fmaxf ignores a NaN operand): an all-NaN group gives d == 0, not NaN
        float amax = active ? fmaxf(0.0f, fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)))) : 0.0f;
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        const float d   = amax / 127.0f;
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        if (active) {
            const uint32_t pk = w15_q8_byte(r0, inv) | (w15_q8_byte(r1, inv) << 8) | (w15_q8_byte(r2, inv) << 16) |
                                (w15_q8_byte(r3, inv) << 24);
            *reinterpret_cast<uint32_t*>(a8 + static_cast<uint64_t>(r) * dim + i) = pk;
            if ((tid & 7u) == 0u) as_t[(static_cast<uint64_t>(r >> 4) * G + (i >> 5)) * kMTile + (r & 15u)] = d;
        }
    }
}

// ---- dyn_conv -> q8 (core k_dflash_dyn_conv_vec8; H % 512 == 0 => no partial blocks; 64 thr, 8 elements per thread) ----
__global__ __launch_bounds__(64) void k_w15_dyn_conv_q8(const uint16_t* __restrict__ x, const uint16_t* __restrict__ dyn_kp,
                                                        const uint16_t* __restrict__ base_k, uint16_t* __restrict__ out,
                                                        int8_t* __restrict__ a8, float* __restrict__ as_t, uint32_t T,
                                                        uint32_t H, uint32_t G, uint32_t K_conv, uint32_t branch_idx,
                                                        uint32_t seq_len) {
    const uint32_t c8_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t      = blockIdx.y;
    const uint32_t n8     = H >> 3u;
    const uint32_t G32    = H / kGroup;
    if (c8_idx >= n8) return;  // block-uniform (n8 % 64 == 0): never taken, kept for safety

    const uint32_t c8 = c8_idx * 8u;
    if (t >= T) {  // padded activation row (grid.y == Mpad)
        *reinterpret_cast<uint2*>(a8 + static_cast<uint64_t>(t) * H + c8) = make_uint2(0u, 0u);
        if ((threadIdx.x & 3u) == 0u) as_t[(static_cast<uint64_t>(t >> 4) * G32 + (c8 >> 5)) * kMTile + (t & 15u)] = 0.0f;
        return;
    }
    const uint32_t g         = c8 >> 4u;  // group_size = 16
    const uint32_t kp_stride = 2u * K_conv * G;
    const uint64_t base_off  = static_cast<uint64_t>(branch_idx) * (static_cast<uint64_t>(K_conv) * H);
    const uint64_t dyn_off   = static_cast<uint64_t>(t) * kp_stride +
                               static_cast<uint64_t>(branch_idx) * (static_cast<uint64_t>(K_conv) * G);
    const uint64_t row_off   = static_cast<uint64_t>(t) * H + c8;

    const uint4 v0u = *reinterpret_cast<const uint4*>(x + row_off);
    const uint4 b0u = *reinterpret_cast<const uint4*>(base_k + base_off + c8);
    const float dk0 = w15_bf16_to_f32(dyn_kp[dyn_off + g]);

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
        const uint4  b1u = *reinterpret_cast<const uint4*>(base_k + base_off + H + c8);
        const float  dk1 = w15_bf16_to_f32(dyn_kp[dyn_off + G + g]);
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
    *reinterpret_cast<uint4*>(out + row_off) = make_uint4(p0, p1, p2, p3);

    // 32-value group = 4 consecutive threads (8 elements each); quantize the BF16-rounded outputs.
    const float r0 = bf_lo_f(p0), r1 = bf_hi_f(p0), r2 = bf_lo_f(p1), r3 = bf_hi_f(p1);
    const float r4 = bf_lo_f(p2), r5 = bf_hi_f(p2), r6 = bf_lo_f(p3), r7 = bf_hi_f(p3);
    float amax = fmaxf(0.0f, fmaxf(fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))),
                                   fmaxf(fmaxf(fabsf(r4), fabsf(r5)), fmaxf(fabsf(r6), fabsf(r7)))));  // 0-seeded (see rmsnorm)
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    const float d   = amax / 127.0f;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    const uint32_t q0 = w15_q8_byte(r0, inv) | (w15_q8_byte(r1, inv) << 8) | (w15_q8_byte(r2, inv) << 16) |
                        (w15_q8_byte(r3, inv) << 24);
    const uint32_t q1 = w15_q8_byte(r4, inv) | (w15_q8_byte(r5, inv) << 8) | (w15_q8_byte(r6, inv) << 16) |
                        (w15_q8_byte(r7, inv) << 24);
    *reinterpret_cast<uint2*>(a8 + static_cast<uint64_t>(t) * H + c8) = make_uint2(q0, q1);
    if ((threadIdx.x & 3u) == 0u) as_t[(static_cast<uint64_t>(t >> 4) * G32 + (c8 >> 5)) * kMTile + (t & 15u)] = d;
}

// ---- dyn_conv (branch 1) + residual + RMSNorm -> q8 (core k_dflash_dyn_conv_res_norm generic path, pack_k == 0, 256 thr).
// Element c = tid + 256 ri (ri < 8 => H <= 2048): a 32-value quantization group is one full wave of one ri iteration.
__global__ __launch_bounds__(256) void k_w15_dyn_conv_res_norm_q8(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ dyn_kp, const uint16_t* __restrict__ base_k,
    const uint16_t* __restrict__ residual, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ out_res,
    uint16_t* __restrict__ out_norm, int8_t* __restrict__ a8, float* __restrict__ as_t, uint32_t T, uint32_t H,
    uint32_t G, uint32_t K_conv, uint32_t branch_idx, uint32_t seq_len, float eps) {
    const uint32_t t   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (t >= T) {  // block-uniform padded activation row (grid.x == Mpad)
        w15_zero_pad_row(a8, as_t, t, H, tid, 256u);
        return;
    }
    const uint32_t wave   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t nwaves = blockDim.x >> 5u;
    const uint32_t G32    = H / kGroup;

    const uint32_t kp_stride = 2u * K_conv * G;
    const uint64_t base_off  = static_cast<uint64_t>(branch_idx) * (static_cast<uint64_t>(K_conv) * H);
    const uint64_t dyn_off   = static_cast<uint64_t>(t) * kp_stride +
                               static_cast<uint64_t>(branch_idx) * (static_cast<uint64_t>(K_conv) * G);
    const uint32_t t_local   = (seq_len > 0u) ? (t % seq_len) : t;

    float yv[8];
    float ss = 0.0f;
#pragma unroll
    for (uint32_t ri = 0u; ri < 8u; ++ri) {
        const uint32_t c = tid + ri * 256u;
        yv[ri]           = 0.0f;
        if (c < H) {  // H % 256 == 0: uniform over the block
            const uint32_t g   = c >> 4u;
            const float    v0  = w15_bf16_to_f32(x[static_cast<uint64_t>(t) * H + c]);
            const float    bk0 = w15_bf16_to_f32(base_k[base_off + c]);
            const float    dk0 = w15_bf16_to_f32(dyn_kp[dyn_off + g]);
            float          acc = bk0 * v0 + dk0 * v0;
            if (K_conv >= 2u && t_local > 0u) {
                const float v1  = w15_bf16_to_f32(x[static_cast<uint64_t>(t - 1u) * H + c]);
                const float bk1 = w15_bf16_to_f32(base_k[base_off + H + c]);
                const float dk1 = w15_bf16_to_f32(dyn_kp[dyn_off + G + g]);
                acc += bk1 * v1 + dk1 * v1;
            }
            acc += w15_bf16_to_f32(residual[static_cast<uint64_t>(t) * H + c]);
            out_res[static_cast<uint64_t>(t) * H + c] = w15_f32_to_bf16(acc);
            yv[ri]                                    = acc;
            ss                                        = fmaf(acc, acc, ss);
        }
    }
    ss = w15_wave_sum(ss);

    __shared__ float s_ss[9];
    __shared__ float s_inv;
    if (lane == 0u) s_ss[wave] = ss;
    lds_barrier();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w_i = 0u; w_i < nwaves; ++w_i) tot += s_ss[w_i];
        s_inv = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    lds_barrier();
    const float inv_rms = s_inv;

#pragma unroll
    for (uint32_t ri = 0u; ri < 8u; ++ri) {
        const uint32_t c = tid + ri * 256u;
        if (c < H) {  // block-uniform: the wave shuffles below are convergent
            const uint16_t nb = w15_f32_to_bf16(yv[ri] * inv_rms * w15_bf16_to_f32(norm_w[c]));
            out_norm[static_cast<uint64_t>(t) * H + c] = nb;
            const float fq = w15_bf16_to_f32(nb);
            float       amax = fmaxf(0.0f, fabsf(fq));  // 0-seeded (see rmsnorm)
            amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            const float d   = amax / 127.0f;
            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
            a8[static_cast<uint64_t>(t) * H + c] = static_cast<int8_t>(w15_q8_byte(fq, inv));
            if (lane == 0u) as_t[(static_cast<uint64_t>(t >> 4) * G32 + (c >> 5)) * kMTile + (t & 15u)] = d;
        }
    }
}

// [P25] Single-barrier twins of k_w15_rmsnorm_q8 and k_w15_dyn_conv_res_norm_q8 (every thread evaluates the ascending 8-wave
// total + rsqrtf directly from s_ss[0..7], eliminating the redundant 2nd lds_barrier() for s_inv -> 0-bit-diff).
__global__ __launch_bounds__(256) void k_p25_rmsnorm_q8(const uint16_t* src, const uint16_t* __restrict__ w, uint16_t* dst,
                                                        int8_t* __restrict__ a8, float* __restrict__ as_t, uint32_t T,
                                                        uint32_t dim, float eps) {
    const uint32_t r   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (r >= T) {
        w15_zero_pad_row(a8, as_t, r, dim, tid, 256u);
        return;
    }
    const uint32_t  wave  = tid >> 5u;
    const uint32_t  lane  = tid & 31u;
    const uint32_t  G     = dim / kGroup;
    const uint16_t* x_row = src + static_cast<uint64_t>(r) * dim;
    uint16_t*       y_row = dst + static_cast<uint64_t>(r) * dim;

    float ss = 0.0f;
    for (uint32_t i = tid * 4u; i < dim; i += 256u * 4u) {
        const float4 xf = w15_ld_bf4(x_row + i);
        ss += w15_dot4(xf, xf);
    }
    ss = w15_wave_sum(ss);

    __shared__ float s_ss[8];
    if (lane == 0u) s_ss[wave] = ss;
    lds_barrier();
    float tot = 0.0f;
#pragma unroll
    for (uint32_t w_i = 0u; w_i < 8u; ++w_i) tot += s_ss[w_i];
    const float inv_rms = rsqrtf(tot / static_cast<float>(dim) + eps);

    for (uint32_t i0 = 0u; i0 < dim; i0 += 256u * 4u) {
        const uint32_t i      = i0 + tid * 4u;
        const bool     active = i < dim;
        float4         xf     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4         wf     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            xf = w15_ld_bf4(x_row + i);
            wf = w15_ld_bf4(w + i);
        }
        const float4   o  = make_float4(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y, xf.z * inv_rms * wf.z,
                                        xf.w * inv_rms * wf.w);
        const uint32_t p0 = w15_pack_bf16x2(o.x, o.y);
        const uint32_t p1 = w15_pack_bf16x2(o.z, o.w);
        if (active) w15_st_bf4(y_row + i, o);
        const float r0 = bf_lo_f(p0), r1 = bf_hi_f(p0), r2 = bf_lo_f(p1), r3 = bf_hi_f(p1);
        float       amax = active ? fmaxf(0.0f, fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)))) : 0.0f;
        amax             = fmaxf(amax, __shfl_xor(amax, 1, 32));
        amax             = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax             = fmaxf(amax, __shfl_xor(amax, 4, 32));
        const float d    = amax / 127.0f;
        const float inv  = d > 0.0f ? 1.0f / d : 0.0f;
        if (active) {
            const uint32_t pk = w15_q8_byte(r0, inv) | (w15_q8_byte(r1, inv) << 8) | (w15_q8_byte(r2, inv) << 16) |
                                (w15_q8_byte(r3, inv) << 24);
            *reinterpret_cast<uint32_t*>(a8 + static_cast<uint64_t>(r) * dim + i) = pk;
            if ((tid & 7u) == 0u) as_t[(static_cast<uint64_t>(r >> 4) * G + (i >> 5)) * kMTile + (r & 15u)] = d;
        }
    }
}

__global__ __launch_bounds__(256) void k_p25_dyn_conv_res_norm_q8(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ dyn_kp, const uint16_t* __restrict__ base_k,
    const uint16_t* __restrict__ residual, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ out_res,
    uint16_t* __restrict__ out_norm, int8_t* __restrict__ a8, float* __restrict__ as_t, uint32_t T, uint32_t H,
    uint32_t G, uint32_t K_conv, uint32_t branch_idx, uint32_t seq_len, float eps) {
    const uint32_t t   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (t >= T) {
        w15_zero_pad_row(a8, as_t, t, H, tid, 256u);
        return;
    }
    const uint32_t wave      = tid >> 5u;
    const uint32_t lane      = tid & 31u;
    const uint32_t G32       = H / kGroup;
    const uint32_t kp_stride = 2u * K_conv * G;
    const uint64_t base_off  = static_cast<uint64_t>(branch_idx) * (static_cast<uint64_t>(K_conv) * H);
    const uint64_t dyn_off   = static_cast<uint64_t>(t) * kp_stride +
                               static_cast<uint64_t>(branch_idx) * (static_cast<uint64_t>(K_conv) * G);
    const uint32_t t_local   = (seq_len > 0u) ? (t % seq_len) : t;
    const bool     has_tap1  = (K_conv >= 2u && t_local > 0u);

    float yv[8];
    float ss = 0.0f;
#pragma unroll
    for (uint32_t ri = 0u; ri < 8u; ++ri) {
        const uint32_t c = tid + ri * 256u;
        yv[ri]           = 0.0f;
        if (c < H) {
            const uint32_t g   = c >> 4u;
            const float    v0  = w15_bf16_to_f32(x[static_cast<uint64_t>(t) * H + c]);
            const float    bk0 = w15_bf16_to_f32(base_k[base_off + c]);
            const float    dk0 = w15_bf16_to_f32(dyn_kp[dyn_off + g]);
            float          acc = bk0 * v0 + dk0 * v0;
            if (has_tap1) {
                const float v1  = w15_bf16_to_f32(x[static_cast<uint64_t>(t - 1u) * H + c]);
                const float bk1 = w15_bf16_to_f32(base_k[base_off + H + c]);
                const float dk1 = w15_bf16_to_f32(dyn_kp[dyn_off + G + g]);
                acc += bk1 * v1 + dk1 * v1;
            }
            acc += w15_bf16_to_f32(residual[static_cast<uint64_t>(t) * H + c]);
            out_res[static_cast<uint64_t>(t) * H + c] = w15_f32_to_bf16(acc);
            yv[ri]                                    = acc;
            ss                                        = fmaf(acc, acc, ss);
        }
    }
    ss = w15_wave_sum(ss);

    __shared__ float s_ss[8];
    if (lane == 0u) s_ss[wave] = ss;
    lds_barrier();
    float tot = 0.0f;
#pragma unroll
    for (uint32_t w_i = 0u; w_i < 8u; ++w_i) tot += s_ss[w_i];
    const float inv_rms = rsqrtf(tot / static_cast<float>(H) + eps);

#pragma unroll
    for (uint32_t ri = 0u; ri < 8u; ++ri) {
        const uint32_t c = tid + ri * 256u;
        if (c < H) {
            const uint16_t nb                        = w15_f32_to_bf16(yv[ri] * inv_rms * w15_bf16_to_f32(norm_w[c]));
            out_norm[static_cast<uint64_t>(t) * H + c] = nb;
            const float fq                           = w15_bf16_to_f32(nb);
            float       amax                         = fmaxf(0.0f, fabsf(fq));
            amax                                     = fmaxf(amax, __shfl_xor(amax, 16, 32));
            amax                                     = fmaxf(amax, __shfl_xor(amax, 8, 32));
            amax                                     = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax                                     = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax                                     = fmaxf(amax, __shfl_xor(amax, 1, 32));
            const float d                            = amax / 127.0f;
            const float inv                          = d > 0.0f ? 1.0f / d : 0.0f;
            a8[static_cast<uint64_t>(t) * H + c]     = static_cast<int8_t>(w15_q8_byte(fq, inv));
            if (lane == 0u) as_t[(static_cast<uint64_t>(t >> 4) * G32 + (c >> 5)) * kMTile + (t & 15u)] = d;
        }
    }
}

// =====================================================================================================================
// [P16-W16] DFlash2 block attention -> Q8_0 activation (MAGNETO_Q4_DFLASH_FUSE_W16). Qwen4-local TEXTUAL copies of
// core/kernels/dflash_ops.hip `k_dflash_block_attn_s1` (the generic non-WMMA path; causal Qwen4 never takes the WMMA one),
// `df_online_softmax_update`, `df_merge_wave_half` and `k_dflash_block_attn_comb` (all IEEE-strict, -ffp-contract=off, same as
// this TU). The BF16 attention output of every (row, Q head) is rounded exactly like the core kernels (`w15_f32_to_bf16` ==
// `f32_to_bf16`), then quantized like `k_q8_quant_act` (amax of the BF16-rounded 32 values, d = amax / 127, inv = d > 0 ? 1 / d
// : 0, q = clamp(rint(f * inv), -127, 127), as_t[((row >> 4) * G + g) * 16 + (row & 15)] = d, G = q_dim / 32). A Q8_0 group
// never crosses a Q head (head_dim == 128 == 4 groups). Padded rows [T, Mpad) get int8 0 / scale 0.0f. `out_attn` (BF16) is
// OPTIONAL (nullptr == not written). Barriers: lds_barrier() only (g_inv = 0). PRIV = 0.
// =====================================================================================================================
struct W16StepParams {  // first 8 bytes of core DFlashStepParamsDev { anchor_pos, valid_pos_lo, ... } (64 B POD)
    uint32_t anchor_pos;
    uint32_t valid_pos_lo;
};

__device__ __forceinline__ bool w16_finite(float x) { return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u; }

__device__ __forceinline__ void w16_online_softmax_update(float qk, float4 v4, float& m_acc, float& l_acc, float4& o_acc) {
    if (qk > m_acc) {
        const float alpha = w16_finite(m_acc) ? exp2f(m_acc - qk) : 0.0f;
        l_acc             = l_acc * alpha + 1.0f;
        o_acc.x           = fmaf(alpha, o_acc.x, v4.x);
        o_acc.y           = fmaf(alpha, o_acc.y, v4.y);
        o_acc.z           = fmaf(alpha, o_acc.z, v4.z);
        o_acc.w           = fmaf(alpha, o_acc.w, v4.w);
        m_acc             = qk;
    } else {
        const float p_wt = exp2f(qk - m_acc);
        l_acc += p_wt;
        o_acc.x = fmaf(p_wt, v4.x, o_acc.x);
        o_acc.y = fmaf(p_wt, v4.y, o_acc.y);
        o_acc.z = fmaf(p_wt, v4.z, o_acc.z);
        o_acc.w = fmaf(p_wt, v4.w, o_acc.w);
    }
}

__device__ __forceinline__ void w16_merge_wave_half(float2 ml1, float4 o1, float& m0, float& l0, float4& o0) {
    if (!w16_finite(ml1.x) || ml1.y <= 0.0f) return;
    if (!w16_finite(m0) || l0 <= 0.0f) {
        m0 = ml1.x;
        l0 = ml1.y;
        o0 = o1;
        return;
    }
    const float m_new = fmaxf(m0, ml1.x);
    const float a0    = exp2f(m0 - m_new);
    const float a1    = exp2f(ml1.x - m_new);
    l0                = l0 * a0 + ml1.y * a1;
    o0.x              = o0.x * a0 + o1.x * a1;
    o0.y              = o0.y * a0 + o1.y * a1;
    o0.z              = o0.z * a0 + o1.z * a1;
    o0.w              = o0.w * a0 + o1.w * a1;
    m0                = m_new;
}

// [P29W4] agent-scope release fence of the one-pass split combine (kOnePass below): this thread's partial (m, l, acc) global
// stores are complete at device (L2) scope before the workgroup's ticket. There is deliberately NO acquire counterpart: an
// agent-scope acquire fence lowers to `global_inv` on gfx1201; the last arrival instead reads the partials with
// `__hip_atomic_load(RELAXED, AGENT)` (device-coherent, bypasses the non-coherent L0) -- same scheme as
// k_fitq_dense_packed_fused_sk (core/kernels/moe_fitq.hip).
__device__ __forceinline__ void w16_release_agent() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#else
    __threadfence();
#endif
}

// Stage 1 (splits > 1: partial (m, l, acc) per split) or the whole attention (splits == 1: BF16 -> Q8_0 epilogue).
// grid (num_kv_heads * gqa_chunks, splits, ceil(T / 8)), block 256. Block (blockIdx.z == 0, split 0) also zeroes the padded
// rows [T, Mpad) of its (up to 4) Q heads when splits == 1 (comb_q8 does it for splits > 1).
// [P29W4] kOnePass (MAGNETO_Q4_DF_ATTN_1PASS_P29W4, launched only for splits > 1): the split combine moves into THIS launch.
// Every workgroup writes its partials exactly like the two-kernel path, then (agent release fence in every thread, LDS barrier)
// thread 0 bumps the workgroup group's self-resetting counter `counters[blockIdx.x * gridDim.z + blockIdx.z]` (agent-scope
// RELAXED fetch_add). The workgroup that observes num_splits - 1 is the last split of its (heads, row block): it resets the
// counter to 0 (relaxed agent store; the next launch on the stream starts from 0, so graph replays need no reset node) and runs
// -- with NO acquire fence (it would lower to `global_inv` on gfx1201 => this kernel emits zero global_inv) -- reading every
// split's out_ml (8 B) / out_acc (16 B as 2 x 8 B) via __hip_atomic_load(RELAXED, AGENT) (device-coherent, bypasses the
// non-coherent L0; the release fences drained them to L2 before the tickets; bit patterns reinterpreted unchanged) --
// k_p25_block_attn_comb_q8's per-(head, row) combine (== k_w16_block_attn_comb_q8 bit for bit: same ascending split loop, same
// skip test, o * a + acc * b, o / l, core f32_to_bf16, amax of the BF16 group, d = amax / 127, rint + clamp) for its up to 4 heads x
// up to 8 rows, one wave per (head, row). The padded rows [T, Mpad) are zeroed by the (split 0, row block 0) workgroup at entry
// (== the splits == 1 rule; nothing else writes them). No spin anywhere: never deadlocks whatever the workgroup schedule.
template <bool kOnePass>
__global__ __launch_bounds__(256, 4) void k_w16_block_attn_s1_q8(
    const uint16_t* __restrict__ q_rot, const uint16_t* __restrict__ kv_k, const uint16_t* __restrict__ kv_v,
    float2* __restrict__ out_ml, float* __restrict__ out_acc, uint16_t* __restrict__ out_attn, int8_t* __restrict__ a8,
    float* __restrict__ as_t, uint32_t T, uint32_t Mpad, uint32_t pos0_arg, uint32_t valid_pos_lo_arg,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim, uint32_t ring_cap, uint32_t window,
    uint32_t num_splits, float attn_scale_log2, const W16StepParams* d_step_params, bool is_causal,
    uint32_t* __restrict__ counters) {
    (void)counters;
    if (num_kv_heads == 0u) return;
    const uint32_t gqa = num_q_heads / num_kv_heads;
    if (gqa == 0u) return;
    const uint32_t gqa_chunks = (gqa + 3u) >> 2u;
    const uint32_t hk         = blockIdx.x / gqa_chunks;
    const uint32_t g_base     = (blockIdx.x - hk * gqa_chunks) * 4u;
    const uint32_t sp         = blockIdx.y;
    const uint32_t r_blk      = blockIdx.z * 8u;
    const uint32_t tid        = threadIdx.x;
    const uint32_t wave       = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    if (hk >= num_kv_heads || sp >= num_splits || T == 0u || T > 16u || r_blk >= T) return;

    const uint32_t pos0         = (d_step_params != nullptr) ? d_step_params->anchor_pos : pos0_arg;
    const uint32_t valid_pos_lo = (d_step_params != nullptr) ? d_step_params->valid_pos_lo : valid_pos_lo_arg;

    const uint32_t kv_dim = num_kv_heads * head_dim;
    const uint32_t q_dim  = num_q_heads * head_dim;
    const uint32_t G32    = q_dim / kGroup;

    if ((num_splits == 1u || kOnePass) && sp == 0u && blockIdx.z == 0u) {  // block-uniform padded-row zeroing
        const uint32_t nh     = (gqa - g_base) < 4u ? (gqa - g_base) : 4u;
        const uint32_t c0     = (hk * gqa + g_base) * head_dim;
        const uint32_t ncol   = nh * head_dim;
        for (uint32_t row = T; row < Mpad; ++row) {
            for (uint32_t i = tid * 4u; i < ncol; i += 256u * 4u) {
                *reinterpret_cast<uint32_t*>(a8 + static_cast<uint64_t>(row) * q_dim + c0 + i) = 0u;
            }
            for (uint32_t g = tid; g < (ncol >> 5u); g += 256u) {
                as_t[(static_cast<uint64_t>(row >> 4) * G32 + (c0 >> 5u) + g) * kMTile + (row & 15u)] = 0.0f;
            }
        }
    }

    const uint32_t g_loc     = wave & 3u;
    const uint32_t g_idx     = g_base + g_loc;
    const uint32_t r_half    = wave >> 2u;
    const bool     k_split_2 = (T <= 4u) && (gqa <= 4u);
    const uint32_t r_base    = k_split_2 ? 0u : (r_blk + r_half * 4u);
    const uint32_t d4        = lane * 4u;
    const bool     w_live    = (g_idx < gqa) && (r_base < T);

    const uint32_t win_lo  = (pos0 > (window - 1u)) ? (pos0 - (window - 1u)) : 0u;
    const uint32_t ctx_lo  = (win_lo > valid_pos_lo) ? win_lo : valid_pos_lo;
    const uint32_t tot_k   = ((pos0 + T) > ctx_lo) ? ((pos0 + T) - ctx_lo) : 0u;
    const uint32_t k_split = (tot_k + num_splits - 1u) / num_splits;
    const uint32_t k_lo    = ctx_lo + sp * k_split;
    const uint32_t k_hi    = min(k_lo + k_split, pos0 + T);

    float4 q_reg[4];
    float  m_acc[4];
    float  l_acc[4];
    float4 o_acc[4];
    const uint32_t hq = hk * gqa + g_idx;
#pragma unroll
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
        const uint32_t r = r_base + qi;
        if (w_live && r < T) {
            const uint2 qp = *reinterpret_cast<const uint2*>(q_rot + static_cast<uint64_t>(r) * q_dim +
                                                             static_cast<uint64_t>(hq) * head_dim + d4);
            q_reg[qi] = make_float4(bf_lo_f(qp.x) * attn_scale_log2, bf_hi_f(qp.x) * attn_scale_log2,
                                    bf_lo_f(qp.y) * attn_scale_log2, bf_hi_f(qp.y) * attn_scale_log2);
        } else {
            q_reg[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        m_acc[qi] = -INFINITY;
        l_acc[qi] = 0.0f;
        o_acc[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __shared__ union {
        struct {
            uint2 kb[16][32];
            uint2 vb[16][32];
        } kv;
        struct {
            float4 o[4][4][32];
            float2 ml[4][4];
        } red;
    } s_mem;

    const uint64_t hk_off    = static_cast<uint64_t>(hk) * head_dim + d4;
    const uint32_t fast_edge = win_lo + T;
    const bool     fast_ring = (ring_cap >= 16u);
    uint32_t       base_slot = (k_lo < k_hi) ? (k_lo % ring_cap) : 0u;

    for (uint32_t base_k = k_lo; base_k < k_hi; base_k += 16u) {
#pragma unroll
        for (uint32_t kl = 0u; kl < 2u; ++kl) {
            const uint32_t k_idx = wave + kl * 8u;
            const uint32_t k_pos = base_k + k_idx;
            if (k_pos < k_hi) {
                uint32_t slot = fast_ring ? (base_slot + k_idx) : (k_pos % ring_cap);
                if (fast_ring && slot >= ring_cap) slot -= ring_cap;
                const uint64_t kv_off = static_cast<uint64_t>(slot) * kv_dim + hk_off;
                s_mem.kv.kb[k_idx][lane] = *reinterpret_cast<const uint2*>(kv_k + kv_off);
                s_mem.kv.vb[k_idx][lane] = *reinterpret_cast<const uint2*>(kv_v + kv_off);
            }
        }
        lds_barrier();

        const uint32_t n_valid = min(16u, k_hi - base_k);
        const uint32_t kk_lo   = k_split_2 ? (r_half * 8u) : 0u;
        const uint32_t kk_hi   = k_split_2 ? min(kk_lo + 8u, n_valid) : n_valid;
        if (w_live && kk_lo < kk_hi) {
            const bool all_vis = (base_k >= fast_edge) && (base_k >= valid_pos_lo) &&
                                 (!is_causal || ((base_k + 16u) <= pos0));
            if (all_vis) {
                for (uint32_t kk = kk_lo; kk < kk_hi; ++kk) {
                    const uint2  ku = s_mem.kv.kb[kk][lane];
                    const uint2  vu = s_mem.kv.vb[kk][lane];
                    const float4 k4 = make_float4(bf_lo_f(ku.x), bf_hi_f(ku.x), bf_lo_f(ku.y), bf_hi_f(ku.y));
                    const float4 v4 = make_float4(bf_lo_f(vu.x), bf_hi_f(vu.x), bf_lo_f(vu.y), bf_hi_f(vu.y));
#pragma unroll
                    for (uint32_t qi = 0u; qi < 4u; ++qi) {
                        if (r_base + qi < T) {
                            const float qk = w15_wave_sum(w15_dot4(q_reg[qi], k4));
                            w16_online_softmax_update(qk, v4, m_acc[qi], l_acc[qi], o_acc[qi]);
                        }
                    }
                }
            } else {
                for (uint32_t kk = kk_lo; kk < kk_hi; ++kk) {
                    const uint32_t kp = base_k + kk;
                    const uint2    ku = s_mem.kv.kb[kk][lane];
                    const uint2    vu = s_mem.kv.vb[kk][lane];
                    const float4   k4 = make_float4(bf_lo_f(ku.x), bf_hi_f(ku.x), bf_lo_f(ku.y), bf_hi_f(ku.y));
                    const float4   v4 = make_float4(bf_lo_f(vu.x), bf_hi_f(vu.x), bf_lo_f(vu.y), bf_hi_f(vu.y));
#pragma unroll
                    for (uint32_t qi = 0u; qi < 4u; ++qi) {
                        const uint32_t r = r_base + qi;
                        if (r < T) {
                            const uint32_t q_pos = pos0 + r;
                            const bool     vis   = (kp >= valid_pos_lo) &&
                                             (is_causal ? ((kp <= q_pos) && ((kp + window) > q_pos))
                                                        : ((kp >= pos0) || ((kp + window) > q_pos)));
                            if (vis) {
                                const float qk = w15_wave_sum(w15_dot4(q_reg[qi], k4));
                                w16_online_softmax_update(qk, v4, m_acc[qi], l_acc[qi], o_acc[qi]);
                            }
                        }
                    }
                }
            }
        }
        lds_barrier();

        if (fast_ring) {
            base_slot += 16u;
            if (base_slot >= ring_cap) base_slot -= ring_cap;
        }
    }

    if (k_split_2) {
        if (w_live && r_half == 1u) {
#pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                if (qi < T) {
                    s_mem.red.o[g_loc][qi][lane] = o_acc[qi];
                    if (lane == 0u) s_mem.red.ml[g_loc][qi] = make_float2(m_acc[qi], l_acc[qi]);
                }
            }
        }
        lds_barrier();
        if (w_live && r_half == 0u) {
#pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                if (qi < T) {
                    w16_merge_wave_half(s_mem.red.ml[g_loc][qi], s_mem.red.o[g_loc][qi][lane], m_acc[qi], l_acc[qi],
                                        o_acc[qi]);
                }
            }
        }
    }

    if (w_live && (!k_split_2 || r_half == 0u)) {
        if (num_splits == 1u) {
#pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                const uint32_t r = r_base + qi;
                if (r < T) {  // wave-uniform: the butterfly below needs the whole wave
                    const float  inv = (l_acc[qi] > 0.0f) ? (1.0f / l_acc[qi]) : 0.0f;
                    const float4 res = make_float4(o_acc[qi].x * inv, o_acc[qi].y * inv, o_acc[qi].z * inv,
                                                   o_acc[qi].w * inv);
                    const uint32_t p0 = w15_pack_bf16x2(res.x, res.y);
                    const uint32_t p1 = w15_pack_bf16x2(res.z, res.w);
                    if (out_attn != nullptr) {
                        *reinterpret_cast<uint2*>(out_attn + static_cast<uint64_t>(r) * q_dim +
                                                  static_cast<uint64_t>(hq) * head_dim + d4) = make_uint2(p0, p1);
                    }
                    const float f0 = bf_lo_f(p0), f1 = bf_hi_f(p0), f2 = bf_lo_f(p1), f3 = bf_hi_f(p1);
                    float       amax = fmaxf(0.0f, fabsf(f0));
                    amax             = fmaxf(amax, fabsf(f1));
                    amax             = fmaxf(amax, fabsf(f2));
                    amax             = fmaxf(amax, fabsf(f3));
                    amax             = fmaxf(amax, __shfl_xor(amax, 4, 32));
                    amax             = fmaxf(amax, __shfl_xor(amax, 2, 32));
                    amax             = fmaxf(amax, __shfl_xor(amax, 1, 32));
                    const float    d   = amax / 127.0f;
                    const float    iv  = d > 0.0f ? 1.0f / d : 0.0f;
                    const uint32_t pk  = w15_q8_byte(f0, iv) | (w15_q8_byte(f1, iv) << 8) | (w15_q8_byte(f2, iv) << 16) |
                                        (w15_q8_byte(f3, iv) << 24);
                    const uint64_t col = static_cast<uint64_t>(hq) * head_dim + d4;
                    *reinterpret_cast<uint32_t*>(a8 + static_cast<uint64_t>(r) * q_dim + col) = pk;
                    if ((lane & 7u) == 0u) {
                        as_t[(static_cast<uint64_t>(r >> 4) * G32 + (col >> 5u)) * kMTile + (r & 15u)] = d;
                    }
                }
            }
        } else {
#pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                const uint32_t r = r_base + qi;
                if (r < T) {
                    const uint64_t ml_idx = (static_cast<uint64_t>(hq) * num_splits + sp) * T + r;
                    if (lane == 0u) out_ml[ml_idx] = make_float2(m_acc[qi], l_acc[qi]);
                    *reinterpret_cast<float4*>(out_acc + ml_idx * head_dim + d4) = o_acc[qi];
                }
            }
        }
    }

    if constexpr (kOnePass) {
        if (num_splits > 1u) {  // grid-uniform
            __shared__ uint32_t s_last;
            w16_release_agent();  // every thread: its partial stores above are visible at agent scope
            lds_barrier();        // ... before thread 0's counter bump below
            if (tid == 0u) {
                uint32_t* const ctr  = counters + (static_cast<uint64_t>(blockIdx.x) * gridDim.z + blockIdx.z);
                const uint32_t  old  = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const bool      last = (old == num_splits - 1u);
                if (last) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);  // self-reset
                s_last = last ? 1u : 0u;
            }
            lds_barrier();
            // block-uniform: another split finishes this (heads, row block). NO acquire fence on purpose (global_inv on
            // gfx1201): the partials below are read with agent-scope relaxed atomic loads (L0 bypass).
            if (s_last == 0u) return;

            // == k_p25_block_attn_comb_q8 (== k_w16_block_attn_comb_q8) for (hq, r) in heads [g_base, g_base + nh) x rows
            // [r_blk, r_hi); one wave per (head, row) pair, wave-uniform loop (the amax butterfly needs the whole wave).
            const uint32_t nh    = (gqa - g_base) < 4u ? (gqa - g_base) : 4u;
            const uint32_t r_hi  = min(r_blk + 8u, T);
            const uint32_t nr    = r_hi - r_blk;
            const uint32_t npair = nh * nr;
            for (uint32_t p = wave; p < npair; p += 8u) {
                const uint32_t h_loc = p / nr;
                const uint32_t r     = r_blk + (p - h_loc * nr);
                const uint32_t hq_c  = hk * gqa + g_base + h_loc;
                const uint64_t col   = static_cast<uint64_t>(hq_c) * 128u + d4;
                float          m     = -INFINITY;
                float          l     = 0.0f;
                float4         o     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (uint32_t s = 0u; s < num_splits; ++s) {
                    const uint64_t ml_idx = (static_cast<uint64_t>(hq_c) * num_splits + s) * T + r;
                    // Device-coherent (L0-bypassing) loads of the other splits' partials; raw bits -> identical floats.
                    const uint64_t ml_b   = __hip_atomic_load(reinterpret_cast<uint64_t*>(out_ml + ml_idx), __ATOMIC_RELAXED,
                                                              __HIP_MEMORY_SCOPE_AGENT);
                    const float2   ml     = make_float2(__uint_as_float(static_cast<uint32_t>(ml_b)),
                                                        __uint_as_float(static_cast<uint32_t>(ml_b >> 32)));
                    if (!w16_finite(ml.x) || ml.y <= 0.0f) continue;
                    const float     m_new = fmaxf(m, ml.x);
                    const float     a     = w16_finite(m) ? exp2f(m - m_new) : 0.0f;
                    const float     b     = exp2f(ml.x - m_new);
                    uint64_t* const acc_p = reinterpret_cast<uint64_t*>(out_acc + ml_idx * 128u + d4);  // 16 B aligned
                    const uint64_t  v01   = __hip_atomic_load(acc_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    const uint64_t  v23   = __hip_atomic_load(acc_p + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    const float4    acc   = make_float4(__uint_as_float(static_cast<uint32_t>(v01)),
                                                        __uint_as_float(static_cast<uint32_t>(v01 >> 32)),
                                                        __uint_as_float(static_cast<uint32_t>(v23)),
                                                        __uint_as_float(static_cast<uint32_t>(v23 >> 32)));
                    o.x                = o.x * a + acc.x * b;
                    o.y                = o.y * a + acc.y * b;
                    o.z                = o.z * a + acc.z * b;
                    o.w                = o.w * a + acc.w * b;
                    l                  = l * a + ml.y * b;
                    m                  = m_new;
                }
                const float    r0 = (l > 0.0f) ? (o.x / l) : 0.0f;
                const float    r1 = (l > 0.0f) ? (o.y / l) : 0.0f;
                const float    r2 = (l > 0.0f) ? (o.z / l) : 0.0f;
                const float    r3 = (l > 0.0f) ? (o.w / l) : 0.0f;
                const uint32_t p0 = w15_pack_bf16x2(r0, r1);
                const uint32_t p1 = w15_pack_bf16x2(r2, r3);
                if (out_attn != nullptr) {
                    *reinterpret_cast<uint2*>(out_attn + static_cast<uint64_t>(r) * q_dim + col) = make_uint2(p0, p1);
                }
                const float f0 = bf_lo_f(p0), f1 = bf_hi_f(p0), f2 = bf_lo_f(p1), f3 = bf_hi_f(p1);
                float       amax = fmaxf(0.0f, fabsf(f0));
                amax             = fmaxf(amax, fabsf(f1));
                amax             = fmaxf(amax, fabsf(f2));
                amax             = fmaxf(amax, fabsf(f3));
                amax             = fmaxf(amax, __shfl_xor(amax, 4, 32));
                amax             = fmaxf(amax, __shfl_xor(amax, 2, 32));
                amax             = fmaxf(amax, __shfl_xor(amax, 1, 32));
                const float    d   = amax / 127.0f;
                const float    inv = d > 0.0f ? 1.0f / d : 0.0f;
                const uint32_t pk  = w15_q8_byte(f0, inv) | (w15_q8_byte(f1, inv) << 8) | (w15_q8_byte(f2, inv) << 16) |
                                    (w15_q8_byte(f3, inv) << 24);
                *reinterpret_cast<uint32_t*>(a8 + static_cast<uint64_t>(r) * q_dim + col) = pk;
                if ((lane & 7u) == 0u) {
                    as_t[(static_cast<uint64_t>(r >> 4) * G32 + (col >> 5u)) * kMTile + (r & 15u)] = d;
                }
            }
        }
    }
}

// Split combine (core k_dflash_block_attn_comb, head_dim == 128) + Q8_0 epilogue. grid (num_q_heads, Mpad), block 128:
// thread = channel, one wave32 = one Q8 group. Rows >= T only write zeros (no barrier anywhere).
__global__ __launch_bounds__(128) void k_w16_block_attn_comb_q8(
    const float2* __restrict__ in_ml, const float* __restrict__ in_acc, uint16_t* __restrict__ out_attn,
    int8_t* __restrict__ a8, float* __restrict__ as_t, uint32_t T, uint32_t num_q_heads, uint32_t num_splits) {
    const uint32_t hq  = blockIdx.x;
    const uint32_t r   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t q_dim = num_q_heads * 128u;
    const uint32_t G32   = q_dim / kGroup;
    const uint64_t col   = static_cast<uint64_t>(hq) * 128u + tid;
    if (r >= T) {
        a8[static_cast<uint64_t>(r) * q_dim + col] = 0;
        if (lane == 0u) as_t[(static_cast<uint64_t>(r >> 4) * G32 + (col >> 5u)) * kMTile + (r & 15u)] = 0.0f;
        return;
    }
    float m = -INFINITY;
    float l = 0.0f;
    float o = 0.0f;
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        const uint64_t ml_idx = (static_cast<uint64_t>(hq) * num_splits + sp) * T + r;
        const float2   ml     = in_ml[ml_idx];
        if (!w16_finite(ml.x) || ml.y <= 0.0f) continue;
        const float m_new = fmaxf(m, ml.x);
        const float a     = w16_finite(m) ? exp2f(m - m_new) : 0.0f;
        const float b     = exp2f(ml.x - m_new);
        o                 = o * a + in_acc[ml_idx * 128u + tid] * b;
        l                 = l * a + ml.y * b;
        m                 = m_new;
    }
    const float    res = (l > 0.0f) ? (o / l) : 0.0f;
    const uint16_t bf  = w15_f32_to_bf16(res);
    if (out_attn != nullptr) out_attn[static_cast<uint64_t>(r) * q_dim + col] = bf;
    const float fq = w15_bf16_to_f32(bf);
    float       amax = fmaxf(0.0f, fabsf(fq));
    amax             = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax             = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax             = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax             = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax             = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float d    = amax / 127.0f;
    const float inv  = d > 0.0f ? 1.0f / d : 0.0f;
    a8[static_cast<uint64_t>(r) * q_dim + col] = static_cast<int8_t>(w15_q8_byte(fq, inv));
    if (lane == 0u) as_t[(static_cast<uint64_t>(r >> 4) * G32 + (col >> 5u)) * kMTile + (r & 15u)] = d;
}

// [P25] Helpers for double-buffered software-pipelined DFlash2 block attention stage 1.
__device__ __forceinline__ void p25_attn_load_kv_regs(const uint16_t* __restrict__ kv_k, const uint16_t* __restrict__ kv_v,
                                                      uint32_t bk, uint32_t bslot, uint32_t k_hi, uint32_t ring_cap,
                                                      bool fast_ring, uint32_t kv_dim, uint64_t hk_off, uint32_t wave,
                                                      uint2 (&rk)[2], uint2 (&rv)[2]) {
#pragma unroll
    for (uint32_t kl = 0u; kl < 2u; ++kl) {
        const uint32_t k_idx = wave + kl * 8u;
        const uint32_t k_pos = bk + k_idx;
        if (k_pos < k_hi) {
            uint32_t slot = fast_ring ? (bslot + k_idx) : (k_pos % ring_cap);
            if (fast_ring && slot >= ring_cap) slot -= ring_cap;
            const uint64_t kv_off = static_cast<uint64_t>(slot) * kv_dim + hk_off;
            rk[kl]                = *reinterpret_cast<const uint2*>(kv_k + kv_off);
            rv[kl]                = *reinterpret_cast<const uint2*>(kv_v + kv_off);
        }
    }
}

__device__ __forceinline__ void p25_attn_store_kv_lds(uint2 (&kb)[2][16][32], uint2 (&vb)[2][16][32], uint32_t buf,
                                                      uint32_t wave, uint32_t lane, const uint2 (&rk)[2],
                                                      const uint2 (&rv)[2]) {
#pragma unroll
    for (uint32_t kl = 0u; kl < 2u; ++kl) {
        const uint32_t k_idx = wave + kl * 8u;
        kb[buf][k_idx][lane] = rk[kl];
        vb[buf][k_idx][lane] = rv[kl];
    }
}

// [P25] Double-buffered software-pipelined DFlash2 block attention stage 1 (16 KiB LDS, ONE lds_barrier() per 16 K/V
// tokens instead of two, next tile K/V prefetched into registers during current tile compute, branchless full-4-row fast
// path -> 0-bit-diff vs k_w16_block_attn_s1_q8).
__global__ __launch_bounds__(256, 3) void k_p25_block_attn_s1_q8(
    const uint16_t* __restrict__ q_rot, const uint16_t* __restrict__ kv_k, const uint16_t* __restrict__ kv_v,
    float2* __restrict__ out_ml, float* __restrict__ out_acc, uint16_t* __restrict__ out_attn, int8_t* __restrict__ a8,
    float* __restrict__ as_t, uint32_t T, uint32_t Mpad, uint32_t pos0_arg, uint32_t valid_pos_lo_arg,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim, uint32_t ring_cap, uint32_t window,
    uint32_t num_splits, float attn_scale_log2, const W16StepParams* d_step_params, bool is_causal) {
    if (num_kv_heads == 0u) return;
    const uint32_t gqa = num_q_heads / num_kv_heads;
    if (gqa == 0u) return;
    const uint32_t gqa_chunks = (gqa + 3u) >> 2u;
    const uint32_t hk         = blockIdx.x / gqa_chunks;
    const uint32_t g_base     = (blockIdx.x - hk * gqa_chunks) * 4u;
    const uint32_t sp         = blockIdx.y;
    const uint32_t r_blk      = blockIdx.z * 8u;
    const uint32_t tid        = threadIdx.x;
    const uint32_t wave       = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    if (hk >= num_kv_heads || sp >= num_splits || T == 0u || T > 16u || r_blk >= T) return;

    const uint32_t pos0         = (d_step_params != nullptr) ? d_step_params->anchor_pos : pos0_arg;
    const uint32_t valid_pos_lo = (d_step_params != nullptr) ? d_step_params->valid_pos_lo : valid_pos_lo_arg;
    const uint32_t kv_dim       = num_kv_heads * head_dim;
    const uint32_t q_dim        = num_q_heads * head_dim;
    const uint32_t G32          = q_dim / kGroup;

    if (num_splits == 1u && sp == 0u && blockIdx.z == 0u) {
        const uint32_t nh   = (gqa - g_base) < 4u ? (gqa - g_base) : 4u;
        const uint32_t c0   = (hk * gqa + g_base) * head_dim;
        const uint32_t ncol = nh * head_dim;
        for (uint32_t row = T; row < Mpad; ++row) {
            for (uint32_t i = tid * 4u; i < ncol; i += 256u * 4u) {
                *reinterpret_cast<uint32_t*>(a8 + static_cast<uint64_t>(row) * q_dim + c0 + i) = 0u;
            }
            for (uint32_t g = tid; g < (ncol >> 5u); g += 256u) {
                as_t[(static_cast<uint64_t>(row >> 4) * G32 + (c0 >> 5u) + g) * kMTile + (row & 15u)] = 0.0f;
            }
        }
    }

    const uint32_t g_loc     = wave & 3u;
    const uint32_t g_idx     = g_base + g_loc;
    const uint32_t r_half    = wave >> 2u;
    const bool     k_split_2 = (T <= 4u) && (gqa <= 4u);
    const uint32_t r_base    = k_split_2 ? 0u : (r_blk + r_half * 4u);
    const uint32_t d4        = lane * 4u;
    const bool     w_live    = (g_idx < gqa) && (r_base < T);
    const bool     full4     = (r_base + 3u) < T;

    const uint32_t win_lo  = (pos0 > (window - 1u)) ? (pos0 - (window - 1u)) : 0u;
    const uint32_t ctx_lo  = (win_lo > valid_pos_lo) ? win_lo : valid_pos_lo;
    const uint32_t tot_k   = ((pos0 + T) > ctx_lo) ? ((pos0 + T) - ctx_lo) : 0u;
    const uint32_t k_split = (tot_k + num_splits - 1u) / num_splits;
    const uint32_t k_lo    = ctx_lo + sp * k_split;
    const uint32_t k_hi    = min(k_lo + k_split, pos0 + T);

    float4         q_reg[4];
    float          m_acc[4];
    float          l_acc[4];
    float4         o_acc[4];
    const uint32_t hq = hk * gqa + g_idx;
#pragma unroll
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
        const uint32_t r = r_base + qi;
        if (w_live && r < T) {
            const uint2 qp = *reinterpret_cast<const uint2*>(q_rot + static_cast<uint64_t>(r) * q_dim +
                                                             static_cast<uint64_t>(hq) * head_dim + d4);
            q_reg[qi] = make_float4(bf_lo_f(qp.x) * attn_scale_log2, bf_hi_f(qp.x) * attn_scale_log2,
                                    bf_lo_f(qp.y) * attn_scale_log2, bf_hi_f(qp.y) * attn_scale_log2);
        } else {
            q_reg[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        m_acc[qi] = -INFINITY;
        l_acc[qi] = 0.0f;
        o_acc[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __shared__ union {
        struct {
            uint2 kb[2][16][32];
            uint2 vb[2][16][32];
        } kv;
        struct {
            float4 o[4][4][32];
            float2 ml[4][4];
        } red;
    } s_mem;

    const uint64_t hk_off    = static_cast<uint64_t>(hk) * head_dim + d4;
    const uint32_t fast_edge = win_lo + T;
    const bool     fast_ring = (ring_cap >= 16u);
    uint32_t       base_slot = (k_lo < k_hi) ? (k_lo % ring_cap) : 0u;

    if (k_lo < k_hi) {  // block-uniform
        uint2 rk[2] = {make_uint2(0u, 0u), make_uint2(0u, 0u)};
        uint2 rv[2] = {make_uint2(0u, 0u), make_uint2(0u, 0u)};
        p25_attn_load_kv_regs(kv_k, kv_v, k_lo, base_slot, k_hi, ring_cap, fast_ring, kv_dim, hk_off, wave, rk, rv);
        p25_attn_store_kv_lds(s_mem.kv.kb, s_mem.kv.vb, 0u, wave, lane, rk, rv);
        lds_barrier();

        uint32_t cur = 0u;
        for (uint32_t base_k = k_lo; base_k < k_hi; base_k += 16u) {
            const uint32_t next_k    = base_k + 16u;
            const bool     has_next  = next_k < k_hi;  // block-uniform
            uint32_t       next_slot = base_slot;
            if (fast_ring) {
                next_slot += 16u;
                if (next_slot >= ring_cap) next_slot -= ring_cap;
            }
            if (has_next) {
                p25_attn_load_kv_regs(kv_k, kv_v, next_k, next_slot, k_hi, ring_cap, fast_ring, kv_dim, hk_off, wave, rk,
                                      rv);
            }

            const uint32_t n_valid = min(16u, k_hi - base_k);
            const uint32_t kk_lo   = k_split_2 ? (r_half * 8u) : 0u;
            const uint32_t kk_hi   = k_split_2 ? min(kk_lo + 8u, n_valid) : n_valid;
            if (w_live && kk_lo < kk_hi) {
                const bool all_vis = (base_k >= fast_edge) && (base_k >= valid_pos_lo) &&
                                     (!is_causal || ((base_k + 16u) <= pos0));
                if (all_vis) {
                    if (full4) {
                        for (uint32_t kk = kk_lo; kk < kk_hi; ++kk) {
                            const uint2  ku = s_mem.kv.kb[cur][kk][lane];
                            const uint2  vu = s_mem.kv.vb[cur][kk][lane];
                            const float4 k4 = make_float4(bf_lo_f(ku.x), bf_hi_f(ku.x), bf_lo_f(ku.y), bf_hi_f(ku.y));
                            const float4 v4 = make_float4(bf_lo_f(vu.x), bf_hi_f(vu.x), bf_lo_f(vu.y), bf_hi_f(vu.y));
#pragma unroll
                            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                const float qk = w15_wave_sum(w15_dot4(q_reg[qi], k4));
                                w16_online_softmax_update(qk, v4, m_acc[qi], l_acc[qi], o_acc[qi]);
                            }
                        }
                    } else {
                        for (uint32_t kk = kk_lo; kk < kk_hi; ++kk) {
                            const uint2  ku = s_mem.kv.kb[cur][kk][lane];
                            const uint2  vu = s_mem.kv.vb[cur][kk][lane];
                            const float4 k4 = make_float4(bf_lo_f(ku.x), bf_hi_f(ku.x), bf_lo_f(ku.y), bf_hi_f(ku.y));
                            const float4 v4 = make_float4(bf_lo_f(vu.x), bf_hi_f(vu.x), bf_lo_f(vu.y), bf_hi_f(vu.y));
#pragma unroll
                            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                if (r_base + qi < T) {
                                    const float qk = w15_wave_sum(w15_dot4(q_reg[qi], k4));
                                    w16_online_softmax_update(qk, v4, m_acc[qi], l_acc[qi], o_acc[qi]);
                                }
                            }
                        }
                    }
                } else {
                    for (uint32_t kk = kk_lo; kk < kk_hi; ++kk) {
                        const uint32_t kp = base_k + kk;
                        const uint2    ku = s_mem.kv.kb[cur][kk][lane];
                        const uint2    vu = s_mem.kv.vb[cur][kk][lane];
                        const float4   k4 = make_float4(bf_lo_f(ku.x), bf_hi_f(ku.x), bf_lo_f(ku.y), bf_hi_f(ku.y));
                        const float4   v4 = make_float4(bf_lo_f(vu.x), bf_hi_f(vu.x), bf_lo_f(vu.y), bf_hi_f(vu.y));
#pragma unroll
                        for (uint32_t qi = 0u; qi < 4u; ++qi) {
                            const uint32_t r = r_base + qi;
                            if (r < T) {
                                const uint32_t q_pos = pos0 + r;
                                const bool     vis   = (kp >= valid_pos_lo) &&
                                                 (is_causal ? ((kp <= q_pos) && ((kp + window) > q_pos))
                                                            : ((kp >= pos0) || ((kp + window) > q_pos)));
                                if (vis) {
                                    const float qk = w15_wave_sum(w15_dot4(q_reg[qi], k4));
                                    w16_online_softmax_update(qk, v4, m_acc[qi], l_acc[qi], o_acc[qi]);
                                }
                            }
                        }
                    }
                }
            }

            if (has_next) {
                p25_attn_store_kv_lds(s_mem.kv.kb, s_mem.kv.vb, cur ^ 1u, wave, lane, rk, rv);
                lds_barrier();
                cur ^= 1u;
                base_slot = next_slot;
            }
        }
        if (k_split_2) lds_barrier();
    }

    if (k_split_2) {
        if (w_live && r_half == 1u) {
#pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                if (qi < T) {
                    s_mem.red.o[g_loc][qi][lane] = o_acc[qi];
                    if (lane == 0u) s_mem.red.ml[g_loc][qi] = make_float2(m_acc[qi], l_acc[qi]);
                }
            }
        }
        lds_barrier();
        if (w_live && r_half == 0u) {
#pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                if (qi < T) {
                    w16_merge_wave_half(s_mem.red.ml[g_loc][qi], s_mem.red.o[g_loc][qi][lane], m_acc[qi], l_acc[qi],
                                        o_acc[qi]);
                }
            }
        }
    }

    if (w_live && (!k_split_2 || r_half == 0u)) {
        if (num_splits == 1u) {
#pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                const uint32_t r = r_base + qi;
                if (r < T) {
                    const float    inv = (l_acc[qi] > 0.0f) ? (1.0f / l_acc[qi]) : 0.0f;
                    const float4   res = make_float4(o_acc[qi].x * inv, o_acc[qi].y * inv, o_acc[qi].z * inv,
                                                     o_acc[qi].w * inv);
                    const uint32_t p0  = w15_pack_bf16x2(res.x, res.y);
                    const uint32_t p1  = w15_pack_bf16x2(res.z, res.w);
                    if (out_attn != nullptr) {
                        *reinterpret_cast<uint2*>(out_attn + static_cast<uint64_t>(r) * q_dim +
                                                  static_cast<uint64_t>(hq) * head_dim + d4) = make_uint2(p0, p1);
                    }
                    const float f0 = bf_lo_f(p0), f1 = bf_hi_f(p0), f2 = bf_lo_f(p1), f3 = bf_hi_f(p1);
                    float       amax = fmaxf(0.0f, fabsf(f0));
                    amax             = fmaxf(amax, fabsf(f1));
                    amax             = fmaxf(amax, fabsf(f2));
                    amax             = fmaxf(amax, fabsf(f3));
                    amax             = fmaxf(amax, __shfl_xor(amax, 4, 32));
                    amax             = fmaxf(amax, __shfl_xor(amax, 2, 32));
                    amax             = fmaxf(amax, __shfl_xor(amax, 1, 32));
                    const float    d   = amax / 127.0f;
                    const float    iv  = d > 0.0f ? 1.0f / d : 0.0f;
                    const uint32_t pk  = w15_q8_byte(f0, iv) | (w15_q8_byte(f1, iv) << 8) | (w15_q8_byte(f2, iv) << 16) |
                                        (w15_q8_byte(f3, iv) << 24);
                    const uint64_t col = static_cast<uint64_t>(hq) * head_dim + d4;
                    *reinterpret_cast<uint32_t*>(a8 + static_cast<uint64_t>(r) * q_dim + col) = pk;
                    if ((lane & 7u) == 0u) {
                        as_t[(static_cast<uint64_t>(r >> 4) * G32 + (col >> 5u)) * kMTile + (r & 15u)] = d;
                    }
                }
            }
        } else {
#pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                const uint32_t r = r_base + qi;
                if (r < T) {
                    const uint64_t ml_idx = (static_cast<uint64_t>(hq) * num_splits + sp) * T + r;
                    if (lane == 0u) out_ml[ml_idx] = make_float2(m_acc[qi], l_acc[qi]);
                    *reinterpret_cast<float4*>(out_acc + ml_idx * head_dim + d4) = o_acc[qi];
                }
            }
        }
    }
}

// [P25] 1-wave-per-(head, row) coalesced split combine + Q8_0 epilogue (32 threads, float4 in_acc loads, uint32_t a8 stores,
// uint2 out_attn stores, 3-step amax shuffle -> 4x fewer waves & in_ml loads, 0-bit-diff vs k_w16_block_attn_comb_q8).
__global__ __launch_bounds__(32) void k_p25_block_attn_comb_q8(
    const float2* __restrict__ in_ml, const float* __restrict__ in_acc, uint16_t* __restrict__ out_attn,
    int8_t* __restrict__ a8, float* __restrict__ as_t, uint32_t T, uint32_t num_q_heads, uint32_t num_splits) {
    const uint32_t hq    = blockIdx.x;
    const uint32_t r     = blockIdx.y;
    const uint32_t lane  = threadIdx.x;
    const uint32_t d4    = lane * 4u;
    const uint32_t q_dim = num_q_heads * 128u;
    const uint32_t G32   = q_dim / kGroup;
    const uint64_t col   = static_cast<uint64_t>(hq) * 128u + d4;
    if (r >= T) {
        *reinterpret_cast<uint32_t*>(a8 + static_cast<uint64_t>(r) * q_dim + col) = 0u;
        if ((lane & 7u) == 0u) {
            as_t[(static_cast<uint64_t>(r >> 4) * G32 + (col >> 5u)) * kMTile + (r & 15u)] = 0.0f;
        }
        return;
    }
    float  m = -INFINITY;
    float  l = 0.0f;
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        const uint64_t ml_idx = (static_cast<uint64_t>(hq) * num_splits + sp) * T + r;
        const float2   ml     = in_ml[ml_idx];
        if (!w16_finite(ml.x) || ml.y <= 0.0f) continue;
        const float  m_new = fmaxf(m, ml.x);
        const float  a     = w16_finite(m) ? exp2f(m - m_new) : 0.0f;
        const float  b     = exp2f(ml.x - m_new);
        const float4 acc   = *reinterpret_cast<const float4*>(in_acc + ml_idx * 128u + d4);
        o.x                = o.x * a + acc.x * b;
        o.y                = o.y * a + acc.y * b;
        o.z                = o.z * a + acc.z * b;
        o.w                = o.w * a + acc.w * b;
        l                  = l * a + ml.y * b;
        m                  = m_new;
    }
    const float    r0 = (l > 0.0f) ? (o.x / l) : 0.0f;
    const float    r1 = (l > 0.0f) ? (o.y / l) : 0.0f;
    const float    r2 = (l > 0.0f) ? (o.z / l) : 0.0f;
    const float    r3 = (l > 0.0f) ? (o.w / l) : 0.0f;
    const uint32_t p0 = w15_pack_bf16x2(r0, r1);
    const uint32_t p1 = w15_pack_bf16x2(r2, r3);
    if (out_attn != nullptr) {
        *reinterpret_cast<uint2*>(out_attn + static_cast<uint64_t>(r) * q_dim + col) = make_uint2(p0, p1);
    }
    const float f0 = bf_lo_f(p0), f1 = bf_hi_f(p0), f2 = bf_lo_f(p1), f3 = bf_hi_f(p1);
    float       amax = fmaxf(0.0f, fabsf(f0));
    amax             = fmaxf(amax, fabsf(f1));
    amax             = fmaxf(amax, fabsf(f2));
    amax             = fmaxf(amax, fabsf(f3));
    amax             = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax             = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax             = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float    d   = amax / 127.0f;
    const float    inv = d > 0.0f ? 1.0f / d : 0.0f;
    const uint32_t pk  = w15_q8_byte(f0, inv) | (w15_q8_byte(f1, inv) << 8) | (w15_q8_byte(f2, inv) << 16) |
                        (w15_q8_byte(f3, inv) << 24);
    *reinterpret_cast<uint32_t*>(a8 + static_cast<uint64_t>(r) * q_dim + col) = pk;
    if ((lane & 7u) == 0u) {
        as_t[(static_cast<uint64_t>(r >> 4) * G32 + (col >> 5u)) * kMTile + (r & 15u)] = d;
    }
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Host launchers. The prototypes are repeated in `models/qwen4/src/qwen4_dflash.hpp` (this device TU's include path
// cannot reach `src/`, and that header drags in the whole host graph); a signature mismatch is a LINK error (C++ name
// mangling), never a silent ABI break. Each returns hipGetLastError() right after the launch (0 == hipSuccess).
// ---------------------------------------------------------------------------------------------------------------------
int32_t launch_quantize_weight_q8_0(void* hip_stream, const void* bf16, void* q8, void* scales_f16, uint32_t rows,
                                    uint32_t K) {
    if (rows == 0u || K == 0u) return 0;
    const uint64_t total = static_cast<uint64_t>(rows) * (K / kGroup);
    const uint32_t blocks = static_cast<uint32_t>((total + 255u) / 256u);
    hipLaunchKernelGGL((k_q8_quant_weight), dim3(blocks, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(hip_stream), static_cast<const uint16_t*>(bf16),
                       static_cast<int8_t*>(q8), static_cast<uint16_t*>(scales_f16), rows, K);
    return static_cast<int32_t>(hipGetLastError());
}

int32_t launch_quantize_act_q8_0(void* hip_stream, const void* x_bf16, void* a8, void* a_scales_f32, uint32_t M,
                                 uint32_t K) {
    if (M == 0u || K == 0u) return 0;
    const uint32_t mpad   = ceil_div_u32(M, kMTile) * kMTile;
    const uint64_t total  = static_cast<uint64_t>(mpad) * (K / kGroup);
    const uint32_t blocks = static_cast<uint32_t>((total + 255u) / 256u);
    hipLaunchKernelGGL((k_q8_quant_act), dim3(blocks, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(hip_stream), static_cast<const uint16_t*>(x_bf16),
                       static_cast<int8_t*>(a8), static_cast<float*>(a_scales_f32), M, mpad, K);
    return static_cast<int32_t>(hipGetLastError());
}

int32_t launch_linear_q8_0(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w8,
                           const void* w_scales_f16, void* out_bf16, uint32_t M, uint32_t N, uint32_t K) {
    if (M == 0u || N == 0u || K == 0u) return 0;
    const uint32_t gy = ceil_div_u32(M, kMTile);
    const uint32_t gx = pad_gx_avoid_2048_stall(N / 16u, gy, kWavesK);
    hipLaunchKernelGGL((k_q8_linear<false>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                       static_cast<const int8_t*>(w8), static_cast<const uint16_t*>(w_scales_f16), out_bf16, M, N, K);
    return static_cast<int32_t>(hipGetLastError());
}

// [P32] F32-output twin of launch_linear_q8_0 (TP == 2 sharded o_proj / down partials, MAGNETO_Q4_DF_TP2_F32_AR_P32): same grid /
// block / chain, the raw split-K sum is stored. M <= 8 only (the DFlash2 draft block).
int32_t launch_linear_q8_0_f32_p32(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w8,
                                   const void* w_scales_f16, void* out_f32, uint32_t M, uint32_t N, uint32_t K) {
    if (M == 0u || M > 8u || N == 0u || (N % 16u) != 0u || K == 0u || (K % 512u) != 0u || out_f32 == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint32_t gy = ceil_div_u32(M, kMTile);
    const uint32_t gx = pad_gx_avoid_2048_stall(N / 16u, gy, kWavesK);
    hipLaunchKernelGGL((k_q8_linear<true>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                       static_cast<const int8_t*>(w8), static_cast<const uint16_t*>(w_scales_f16), out_f32, M, N, K);
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) q4_df_tp2_f32_ar_p32_bump_launch_for_internal();
    return static_cast<int32_t>(err);
}

int32_t launch_swiglu_gu_q8_0(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w8_gu,
                              const void* w_scales_gu_f16, void* out_mid_bf16, uint32_t M, uint32_t I, uint32_t K) {
    if (M == 0u || I == 0u || K == 0u) return 0;
    const uint32_t gy = ceil_div_u32(M, kMTile);
    const uint32_t gx = pad_gx_avoid_2048_stall(I / 16u, gy, kWavesK);
    hipLaunchKernelGGL((k_q8_swiglu_gu), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                       static_cast<const int8_t*>(w8_gu), static_cast<const uint16_t*>(w_scales_gu_f16),
                       static_cast<uint16_t*>(out_mid_bf16), M, I, K);
    return static_cast<int32_t>(hipGetLastError());
}

// [P14-W3] Q4_0 g32 launchers (same activation block, grid, block and reduction as the Q8_0 ones above).
int32_t launch_quantize_weight_q4_0(void* hip_stream, const void* bf16, void* q4, void* scales_f16, uint32_t rows,
                                    uint32_t K) {
    if (rows == 0u || K == 0u) return 0;
    const uint64_t total  = static_cast<uint64_t>(rows) * (K / kGroup);
    const uint32_t blocks = static_cast<uint32_t>((total + 255u) / 256u);
    hipLaunchKernelGGL((k_q4_quant_weight), dim3(blocks, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(hip_stream), static_cast<const uint16_t*>(bf16),
                       static_cast<uint8_t*>(q4), static_cast<uint16_t*>(scales_f16), rows, K);
    return static_cast<int32_t>(hipGetLastError());
}

int32_t launch_linear_q4_0(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4,
                           const void* w_scales_f16, void* out_bf16, uint32_t M, uint32_t N, uint32_t K) {
    if (M == 0u || N == 0u || K == 0u) return 0;
    const uint32_t gy  = ceil_div_u32(M, kMTile);
    const uint32_t kw  = q4_waves(N, K);
    const uint32_t gx  = pad_gx_avoid_2048_stall(N / 16u, gy, kw);
    const bool     w13 = q4_dflash_w13_enabled();
    const int      ov25 = g_dflash_kern_p25_override.load(std::memory_order_relaxed);
    const bool     p25  = (ov25 > 0) || (ov25 < 0 && q4_dflash_kern_p25_enabled() && !w13 &&
                                         g_dflash_w13_override.load(std::memory_order_relaxed) < 0);
    hipStream_t    s   = static_cast<hipStream_t>(hip_stream);
    if (p25) {
        if (kw == 8u) {
            hipLaunchKernelGGL((k_q4_linear_p25<8u>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, s,
                               static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                               static_cast<const uint8_t*>(w4), static_cast<const uint16_t*>(w_scales_f16),
                               static_cast<uint16_t*>(out_bf16), M, N, K);
        } else {
            hipLaunchKernelGGL((k_q4_linear_p25<4u>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, s,
                               static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                               static_cast<const uint8_t*>(w4), static_cast<const uint16_t*>(w_scales_f16),
                               static_cast<uint16_t*>(out_bf16), M, N, K);
        }
        const hipError_t err = hipGetLastError();
        if (err == hipSuccess) g_dflash_kern_p25_launches.fetch_add(1u, std::memory_order_relaxed);
        return static_cast<int32_t>(err);
    }
    // [P27] replaces ONLY the Profile A baseline (k_q4_linear<kW>); W13 / P25 keep their kernels.
    if (!w13 && (q4_dflash_fuse_p27_mask() & k_dflash_p27::kP27Linear) != 0u) {
        if (kw == 8u) {
            hipLaunchKernelGGL((k_p27_q4_linear<8u>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, s,
                               static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                               static_cast<const uint8_t*>(w4), static_cast<const uint16_t*>(w_scales_f16),
                               static_cast<uint16_t*>(out_bf16), M, N, K);
        } else {
            hipLaunchKernelGGL((k_p27_q4_linear<4u>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, s,
                               static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                               static_cast<const uint8_t*>(w4), static_cast<const uint16_t*>(w_scales_f16),
                               static_cast<uint16_t*>(out_bf16), M, N, K);
        }
        const hipError_t err = hipGetLastError();
        if (err == hipSuccess) q4_dflash_fuse_p27_bump_launch_for_internal();
        return static_cast<int32_t>(err);
    }
    if (kw == 8u) {
        if (w13) {
            hipLaunchKernelGGL((k_q4_linear_w13<8u>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, s,
                               static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                               static_cast<const uint8_t*>(w4), static_cast<const uint16_t*>(w_scales_f16),
                               static_cast<uint16_t*>(out_bf16), M, N, K);
        } else {
            hipLaunchKernelGGL((k_q4_linear<8u>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, s,
                               static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                               static_cast<const uint8_t*>(w4), static_cast<const uint16_t*>(w_scales_f16),
                               static_cast<uint16_t*>(out_bf16), M, N, K);
        }
    } else {
        if (w13) {
            hipLaunchKernelGGL((k_q4_linear_w13<4u>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, s,
                               static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                               static_cast<const uint8_t*>(w4), static_cast<const uint16_t*>(w_scales_f16),
                               static_cast<uint16_t*>(out_bf16), M, N, K);
        } else {
            hipLaunchKernelGGL((k_q4_linear<4u>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, s,
                               static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                               static_cast<const uint8_t*>(w4), static_cast<const uint16_t*>(w_scales_f16),
                               static_cast<uint16_t*>(out_bf16), M, N, K);
        }
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t launch_swiglu_gu_q4_0(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4_gu,
                              const void* w_scales_gu_f16, void* out_mid_bf16, uint32_t M, uint32_t I, uint32_t K) {
    if (M == 0u || I == 0u || K == 0u) return 0;
    const uint32_t gy  = ceil_div_u32(M, kMTile);
    const uint32_t kw  = q4_waves(I, K);
    const uint32_t gx  = pad_gx_avoid_2048_stall(I / 16u, gy, kw);
    const bool     w13 = q4_dflash_w13_enabled();
    hipStream_t    s   = static_cast<hipStream_t>(hip_stream);
    if (kw == 8u) {
        if (w13) {
            hipLaunchKernelGGL((k_q4_swiglu_gu_w13<8u>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, s,
                               static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                               static_cast<const uint8_t*>(w4_gu), static_cast<const uint16_t*>(w_scales_gu_f16),
                               static_cast<uint16_t*>(out_mid_bf16), M, I, K);
        } else {
            hipLaunchKernelGGL((k_q4_swiglu_gu<8u>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, s,
                               static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                               static_cast<const uint8_t*>(w4_gu), static_cast<const uint16_t*>(w_scales_gu_f16),
                               static_cast<uint16_t*>(out_mid_bf16), M, I, K);
        }
    } else {
        if (w13) {
            hipLaunchKernelGGL((k_q4_swiglu_gu_w13<4u>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, s,
                               static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                               static_cast<const uint8_t*>(w4_gu), static_cast<const uint16_t*>(w_scales_gu_f16),
                               static_cast<uint16_t*>(out_mid_bf16), M, I, K);
        } else {
            hipLaunchKernelGGL((k_q4_swiglu_gu<4u>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, s,
                               static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                               static_cast<const uint8_t*>(w4_gu), static_cast<const uint16_t*>(w_scales_gu_f16),
                               static_cast<uint16_t*>(out_mid_bf16), M, I, K);
        }
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t launch_swiglu_gu_q4_0_to_q8(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4_gu,
                                     const void* w_scales_gu_f16, void* out_mid_q8, void* out_mid_q8_scales, uint32_t M,
                                     uint32_t I, uint32_t K) {
    if (M == 0u || I == 0u || K == 0u) return 0;
    if ((I & 31u) != 0u || (K & 511u) != 0u) return static_cast<int32_t>(hipErrorInvalidValue);
    const uint32_t gy  = ceil_div_u32(M, kMTile);
    const uint32_t kw  = q4_waves(I, K);
    hipStream_t    s   = static_cast<hipStream_t>(hip_stream);
    if (q4_dflash_kern_p25_enabled()) {
        const uint32_t gx = pad_gx_avoid_2048_stall(I / 32u, gy, 2u * kw);
        if (kw == 8u) {
            hipLaunchKernelGGL((k_q4_swiglu_gu_q8_p25<8u>), dim3(gx, gy, 1u), dim3(512u, 1u, 1u), 0, s,
                               static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                               static_cast<const uint8_t*>(w4_gu), static_cast<const uint16_t*>(w_scales_gu_f16),
                               static_cast<int8_t*>(out_mid_q8), static_cast<float*>(out_mid_q8_scales), M, I, K);
        } else {
            hipLaunchKernelGGL((k_q4_swiglu_gu_q8_p25<4u>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, s,
                               static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                               static_cast<const uint8_t*>(w4_gu), static_cast<const uint16_t*>(w_scales_gu_f16),
                               static_cast<int8_t*>(out_mid_q8), static_cast<float*>(out_mid_q8_scales), M, I, K);
        }
        const hipError_t err = hipGetLastError();
        if (err == hipSuccess) {
            g_dflash_fuse_q8_w14_launches.fetch_add(1u, std::memory_order_relaxed);
            g_dflash_kern_p25_launches.fetch_add(1u, std::memory_order_relaxed);
        }
        return static_cast<int32_t>(err);
    }
    // [P27] kW = 4 (the Profile A k_q4_swiglu_gu_q8_w14<4u>): 4 units x 4 waves, one P27 chain per wave. kW = 8 keeps W14.
    if (kw == 4u && (q4_dflash_fuse_p27_mask() & k_dflash_p27::kP27Swiglu) != 0u) {
        const uint32_t gx = pad_gx_avoid_2048_stall(I / 32u, gy, 4u * kw);
        hipLaunchKernelGGL((k_p27_swiglu_gu_q8<4u>), dim3(gx, gy, 1u), dim3(512u, 1u, 1u), 0, s,
                           static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                           static_cast<const uint8_t*>(w4_gu), static_cast<const uint16_t*>(w_scales_gu_f16),
                           static_cast<int8_t*>(out_mid_q8), static_cast<float*>(out_mid_q8_scales), M, I, K);
        const hipError_t err = hipGetLastError();
        if (err == hipSuccess) {
            g_dflash_fuse_q8_w14_launches.fetch_add(1u, std::memory_order_relaxed);
            q4_dflash_fuse_p27_bump_launch_for_internal();
        }
        return static_cast<int32_t>(err);
    }
    const uint32_t gx = pad_gx_avoid_2048_stall(I / 32u, gy, kw);
    if (kw == 8u) {
        hipLaunchKernelGGL((k_q4_swiglu_gu_q8_w14<8u>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, s,
                           static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                           static_cast<const uint8_t*>(w4_gu), static_cast<const uint16_t*>(w_scales_gu_f16),
                           static_cast<int8_t*>(out_mid_q8), static_cast<float*>(out_mid_q8_scales), M, I, K);
    } else {
        hipLaunchKernelGGL((k_q4_swiglu_gu_q8_w14<4u>), dim3(gx, gy, 1u), dim3(128u, 1u, 1u), 0, s,
                           static_cast<const int8_t*>(a8), static_cast<const float*>(a_scales_f32),
                           static_cast<const uint8_t*>(w4_gu), static_cast<const uint16_t*>(w_scales_gu_f16),
                           static_cast<int8_t*>(out_mid_q8), static_cast<float*>(out_mid_q8_scales), M, I, K);
    }
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) g_dflash_fuse_q8_w14_launches.fetch_add(1u, std::memory_order_relaxed);
    return static_cast<int32_t>(err);
}

// ---- [P16-W15] fused producer + Q8_0 activation quantization ---------------------------------------------------------
// Shared contract: T >= 1 rows (the grid is padded to Mpad = 16 * ceil(T / 16) rows that write the zero activation rows),
// K == dim == H with H % 512 == 0 (and H <= 2048 for res_norm), a8 [Mpad, H] int8 and a8s [Mpad / 16][H / 32][16] f32 sized
// by q8_act_bytes / q8_act_scale_bytes (checked by the caller), a8 16 B aligned. Returns hipGetLastError(); invalid shapes /
// alignment return hipErrorInvalidValue WITHOUT launching (the caller then keeps the unfused launcher + quant_act_q8).
// Bumps the W15 launch counter once per successful launch.
namespace {
inline bool w15_aligned(const void* p, uintptr_t a) noexcept { return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u; }
inline int32_t w15_done(hipError_t e) noexcept {
    if (e == hipSuccess) g_dflash_fuse_actq8_w15_launches.fetch_add(1u, std::memory_order_relaxed);
    return static_cast<int32_t>(e);
}
} // namespace

int32_t launch_dflash_rmsnorm_q8(void* hip_stream, const void* src_bf16, const void* norm_w, void* dst_bf16, void* a8,
                                 void* a_scales_f32, uint32_t T, uint32_t dim, float eps) {
    if (T == 0u || dim == 0u) return 0;
    if ((dim % 512u) != 0u || src_bf16 == nullptr || norm_w == nullptr || dst_bf16 == nullptr || a8 == nullptr ||
        a_scales_f32 == nullptr || !w15_aligned(a8, 16u) || !w15_aligned(a_scales_f32, 4u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint32_t mpad = ceil_div_u32(T, kMTile) * kMTile;
    if (q4_dflash_kern_p25_enabled()) {
        hipLaunchKernelGGL((k_p25_rmsnorm_q8), dim3(mpad, 1u, 1u), dim3(256u, 1u, 1u), 0, static_cast<hipStream_t>(hip_stream),
                           static_cast<const uint16_t*>(src_bf16), static_cast<const uint16_t*>(norm_w),
                           static_cast<uint16_t*>(dst_bf16), static_cast<int8_t*>(a8), static_cast<float*>(a_scales_f32), T,
                           dim, eps);
        const hipError_t err = hipGetLastError();
        if (err == hipSuccess) g_dflash_kern_p25_launches.fetch_add(1u, std::memory_order_relaxed);
        return w15_done(err);
    }
    hipLaunchKernelGGL((k_w15_rmsnorm_q8), dim3(mpad, 1u, 1u), dim3(256u, 1u, 1u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<const uint16_t*>(src_bf16), static_cast<const uint16_t*>(norm_w),
                       static_cast<uint16_t*>(dst_bf16), static_cast<int8_t*>(a8), static_cast<float*>(a_scales_f32), T,
                       dim, eps);
    return w15_done(hipGetLastError());
}

int32_t launch_dflash_dyn_conv_q8(void* hip_stream, const void* x_bf16, const void* dyn_kp_bf16, const void* base_k_bf16,
                                  void* out_bf16, void* a8, void* a_scales_f32, uint32_t T, uint32_t H, uint32_t G,
                                  uint32_t K_conv, uint32_t branch_idx, uint32_t seq_len) {
    if (T == 0u || H == 0u) return 0;
    if ((H % 512u) != 0u || K_conv == 0u || x_bf16 == nullptr || dyn_kp_bf16 == nullptr || base_k_bf16 == nullptr ||
        out_bf16 == nullptr || a8 == nullptr || a_scales_f32 == nullptr || !w15_aligned(x_bf16, 16u) ||
        !w15_aligned(base_k_bf16, 16u) || !w15_aligned(out_bf16, 16u) || !w15_aligned(a8, 16u) ||
        !w15_aligned(a_scales_f32, 4u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint32_t mpad = ceil_div_u32(T, kMTile) * kMTile;
    hipLaunchKernelGGL((k_w15_dyn_conv_q8), dim3(ceil_div_u32(H >> 3u, 64u), mpad, 1u), dim3(64u, 1u, 1u), 0,
                       static_cast<hipStream_t>(hip_stream), static_cast<const uint16_t*>(x_bf16),
                       static_cast<const uint16_t*>(dyn_kp_bf16), static_cast<const uint16_t*>(base_k_bf16),
                       static_cast<uint16_t*>(out_bf16), static_cast<int8_t*>(a8), static_cast<float*>(a_scales_f32), T, H,
                       G, K_conv, branch_idx, seq_len);
    return w15_done(hipGetLastError());
}

int32_t launch_dflash_dyn_conv_res_norm_q8(void* hip_stream, const void* x_bf16, const void* dyn_kp_bf16,
                                           const void* base_k_bf16, const void* residual_bf16, const void* norm_w_bf16,
                                           void* out_res_bf16, void* out_norm_bf16, void* a8, void* a_scales_f32,
                                           uint32_t T, uint32_t H, uint32_t G, uint32_t K_conv, uint32_t branch_idx,
                                           uint32_t seq_len, float eps) {
    if (T == 0u || H == 0u) return 0;
    if ((H % 512u) != 0u || H > 2048u || K_conv == 0u || x_bf16 == nullptr || dyn_kp_bf16 == nullptr ||
        base_k_bf16 == nullptr || residual_bf16 == nullptr || norm_w_bf16 == nullptr || out_res_bf16 == nullptr ||
        out_norm_bf16 == nullptr || a8 == nullptr || a_scales_f32 == nullptr || !w15_aligned(a8, 16u) ||
        !w15_aligned(a_scales_f32, 4u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const uint32_t mpad = ceil_div_u32(T, kMTile) * kMTile;
    if (q4_dflash_kern_p25_enabled()) {
        hipLaunchKernelGGL((k_p25_dyn_conv_res_norm_q8), dim3(mpad, 1u, 1u), dim3(256u, 1u, 1u), 0,
                           static_cast<hipStream_t>(hip_stream), static_cast<const uint16_t*>(x_bf16),
                           static_cast<const uint16_t*>(dyn_kp_bf16), static_cast<const uint16_t*>(base_k_bf16),
                           static_cast<const uint16_t*>(residual_bf16), static_cast<const uint16_t*>(norm_w_bf16),
                           static_cast<uint16_t*>(out_res_bf16), static_cast<uint16_t*>(out_norm_bf16),
                           static_cast<int8_t*>(a8), static_cast<float*>(a_scales_f32), T, H, G, K_conv, branch_idx, seq_len,
                           eps);
        const hipError_t err = hipGetLastError();
        if (err == hipSuccess) g_dflash_kern_p25_launches.fetch_add(1u, std::memory_order_relaxed);
        return w15_done(err);
    }
    hipLaunchKernelGGL((k_w15_dyn_conv_res_norm_q8), dim3(mpad, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(hip_stream), static_cast<const uint16_t*>(x_bf16),
                       static_cast<const uint16_t*>(dyn_kp_bf16), static_cast<const uint16_t*>(base_k_bf16),
                       static_cast<const uint16_t*>(residual_bf16), static_cast<const uint16_t*>(norm_w_bf16),
                       static_cast<uint16_t*>(out_res_bf16), static_cast<uint16_t*>(out_norm_bf16),
                       static_cast<int8_t*>(a8), static_cast<float*>(a_scales_f32), T, H, G, K_conv, branch_idx, seq_len,
                       eps);
    return w15_done(hipGetLastError());
}

// [P16-W16] Block attention + Q8_0 activation. Same arguments / semantics as k_dflash::hip_launch_dflash_block_attn (incl. the
// device-params rule: with d_step_params == nullptr `num_splits` is IGNORED and re-chosen from the context, with it
// `num_splits` is used verbatim) plus a8 [Mpad, q_dim] / a_scales_f32 [Mpad / 16][q_dim / 32][16] (padded rows zeroed) and an
// OPTIONAL BF16 out_attn (nullptr: not written). `d_step_params` is a core DFlashStepParamsDev* (only its first two u32s are
// read). Contract: head_dim == 128, 1 <= T <= 16, q_dim % 512 == 0, gqa <= 8, a8 16 B / scales 4 B aligned, and NOT the core
// WMMA configuration (!is_causal && gqa <= 4 && gqa * T == 32, whose stage 1 is a different kernel). Violations return
// hipErrorInvalidValue WITHOUT launching (the caller keeps hip_launch_dflash_block_attn + quant_act_q8). Bumps the W16
// launch counter once per successful call (1 call == 2 kernels for splits > 1, 1 for splits == 1).
namespace {
inline uint32_t w16_choose_splits(uint32_t tot_k, uint32_t T, uint32_t num_kv_heads) noexcept {  // dflash_choose_attn_splits
    if (T == 0u || num_kv_heads == 0u) return 1u;
    uint32_t       eff_splits = (tot_k <= 256u) ? 8u : ((tot_k <= 1024u) ? 12u : 16u);
    const uint32_t r_tiles    = (T + 7u) / 8u;
    const auto     hits_stall = [](uint32_t waves) noexcept -> bool {
        if (waves < 1984u) return false;
        const uint32_t rem = waves & 2047u;
        return (rem <= 64u) || (rem >= 1984u);
    };
    while (eff_splits > 1u && hits_stall(num_kv_heads * eff_splits * r_tiles * 8u)) --eff_splits;
    return eff_splits;
}
} // namespace

int32_t launch_dflash_block_attn_q8(void* hip_stream, const void* q_rot_bf16, const void* kv_k_ring, const void* kv_v_ring,
                                    void* scratch_ml, void* scratch_acc, void* out_attn_bf16_or_null, void* a8,
                                    void* a_scales_f32, uint32_t T, uint32_t pos0, uint32_t valid_pos_lo,
                                    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim, uint32_t ring_cap,
                                    uint32_t window, uint32_t num_splits, const void* d_step_params, bool is_causal) {
    if (T == 0u || num_splits == 0u) return 0;
    const uint32_t gqa = (num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 0u;
    if (head_dim != 128u || T > 16u || gqa == 0u || gqa > 8u || (num_q_heads % num_kv_heads) != 0u ||
        ((num_q_heads * head_dim) % 512u) != 0u || window == 0u || ring_cap == 0u || q_rot_bf16 == nullptr ||
        kv_k_ring == nullptr || kv_v_ring == nullptr || scratch_ml == nullptr || scratch_acc == nullptr || a8 == nullptr ||
        a_scales_f32 == nullptr || !w15_aligned(a8, 16u) || !w15_aligned(a_scales_f32, 4u) ||
        (!is_causal && gqa <= 4u && gqa * T == 32u)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipStream_t    st         = static_cast<hipStream_t>(hip_stream);
    const uint32_t mpad       = ceil_div_u32(T, kMTile) * kMTile;
    const uint32_t r_tiles    = ceil_div_u32(T, 8u);
    const uint32_t gqa_chunks = (gqa + 3u) >> 2u;
    uint32_t       eff_splits = num_splits;
    if (d_step_params == nullptr) {
        const uint32_t win_lo = (pos0 > (window - 1u)) ? (pos0 - (window - 1u)) : 0u;
        const uint32_t ctx_lo = (win_lo > valid_pos_lo) ? win_lo : valid_pos_lo;
        const uint32_t tot_k  = ((pos0 + T) > ctx_lo) ? ((pos0 + T) - ctx_lo) : 0u;
        eff_splits            = w16_choose_splits(tot_k, T, num_kv_heads * gqa_chunks);
    }
    const float attn_scale_log2 = (1.0f / sqrtf(static_cast<float>(head_dim))) * 1.4426950408889634f;  // attn_common kLog2E
    const bool  p25_attn        = q4_dflash_kern_p25_enabled();
    if (p25_attn) {
        hipLaunchKernelGGL((k_p25_block_attn_s1_q8), dim3(num_kv_heads * gqa_chunks, eff_splits, r_tiles), dim3(256u, 1u, 1u),
                           0, st, static_cast<const uint16_t*>(q_rot_bf16), static_cast<const uint16_t*>(kv_k_ring),
                           static_cast<const uint16_t*>(kv_v_ring), static_cast<float2*>(scratch_ml),
                           static_cast<float*>(scratch_acc), static_cast<uint16_t*>(out_attn_bf16_or_null),
                           static_cast<int8_t*>(a8), static_cast<float*>(a_scales_f32), T, mpad, pos0, valid_pos_lo,
                           num_q_heads, num_kv_heads, head_dim, ring_cap, window, eff_splits, attn_scale_log2,
                           static_cast<const W16StepParams*>(d_step_params), is_causal);
    } else {
        hipLaunchKernelGGL((k_w16_block_attn_s1_q8<false>), dim3(num_kv_heads * gqa_chunks, eff_splits, r_tiles),
                           dim3(256u, 1u, 1u), 0, st, static_cast<const uint16_t*>(q_rot_bf16),
                           static_cast<const uint16_t*>(kv_k_ring), static_cast<const uint16_t*>(kv_v_ring),
                           static_cast<float2*>(scratch_ml), static_cast<float*>(scratch_acc),
                           static_cast<uint16_t*>(out_attn_bf16_or_null), static_cast<int8_t*>(a8),
                           static_cast<float*>(a_scales_f32), T, mpad, pos0, valid_pos_lo, num_q_heads, num_kv_heads,
                           head_dim, ring_cap, window, eff_splits, attn_scale_log2,
                           static_cast<const W16StepParams*>(d_step_params), is_causal, static_cast<uint32_t*>(nullptr));
    }
    hipError_t err = hipGetLastError();
    if (err == hipSuccess && eff_splits > 1u) {
        if (p25_attn) {
            hipLaunchKernelGGL((k_p25_block_attn_comb_q8), dim3(num_q_heads, mpad, 1u), dim3(32u, 1u, 1u), 0, st,
                               static_cast<const float2*>(scratch_ml), static_cast<const float*>(scratch_acc),
                               static_cast<uint16_t*>(out_attn_bf16_or_null), static_cast<int8_t*>(a8),
                               static_cast<float*>(a_scales_f32), T, num_q_heads, eff_splits);
        } else {
            hipLaunchKernelGGL((k_w16_block_attn_comb_q8), dim3(num_q_heads, mpad, 1u), dim3(128u, 1u, 1u), 0, st,
                               static_cast<const float2*>(scratch_ml), static_cast<const float*>(scratch_acc),
                               static_cast<uint16_t*>(out_attn_bf16_or_null), static_cast<int8_t*>(a8),
                               static_cast<float*>(a_scales_f32), T, num_q_heads, eff_splits);
        }
        err = hipGetLastError();
    }
    if (err == hipSuccess) {
        g_dflash_fuse_w16_launches.fetch_add(1u, std::memory_order_relaxed);
        if (p25_attn) g_dflash_kern_p25_launches.fetch_add(1u, std::memory_order_relaxed);
    }
    return static_cast<int32_t>(err);
}

// [P29W4] (1A) == launch_dflash_block_attn_q8 (same arguments, same outputs bit for bit) + `counters_u32` (u32
// [counters_cap], ALL ZERO before the first call, self-resetting: every completed launch leaves them zero). One launch
// (k_w16_block_attn_s1_q8<true>) instead of s1 + comb when MAGNETO_Q4_DF_ATTN_1PASS_P29W4 is on, MAGNETO_Q4_DF_KERN_P25 is off,
// the effective split count is > 1, counters_u32 != nullptr and counters_cap >= num_kv_heads * ceil(gqa / 4) * ceil(T / 8)
// (k_dflash_p29w4::p29w4_attn_counters_needed); otherwise it CALLS the legacy launcher (same bytes, same counters, same
// error codes). A one-pass launch bumps the W16 counter (it replaces that launcher's call) and the P29W4 attention counter.
int32_t launch_dflash_block_attn_q8_p29w4(void* hip_stream, const void* q_rot_bf16, const void* kv_k_ring,
                                          const void* kv_v_ring, void* scratch_ml, void* scratch_acc,
                                          void* out_attn_bf16_or_null, void* a8, void* a_scales_f32, uint32_t T,
                                          uint32_t pos0, uint32_t valid_pos_lo, uint32_t num_q_heads, uint32_t num_kv_heads,
                                          uint32_t head_dim, uint32_t ring_cap, uint32_t window, uint32_t num_splits,
                                          const void* d_step_params, bool is_causal, void* counters_u32,
                                          uint32_t counters_cap) {
    const auto legacy = [&]() {
        return launch_dflash_block_attn_q8(hip_stream, q_rot_bf16, kv_k_ring, kv_v_ring, scratch_ml, scratch_acc,
                                           out_attn_bf16_or_null, a8, a_scales_f32, T, pos0, valid_pos_lo, num_q_heads,
                                           num_kv_heads, head_dim, ring_cap, window, num_splits, d_step_params, is_causal);
    };
    if (T == 0u || num_splits == 0u || counters_u32 == nullptr || !qwen4_df_attn_1pass_p29w4_enabled() ||
        q4_dflash_kern_p25_enabled()) {
        return legacy();
    }
    const uint32_t gqa = (num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 0u;
    // the legacy launcher's contract verbatim (a violation => legacy() returns hipErrorInvalidValue without launching)
    if (head_dim != 128u || T > 16u || gqa == 0u || gqa > 8u || (num_q_heads % num_kv_heads) != 0u ||
        ((num_q_heads * head_dim) % 512u) != 0u || window == 0u || ring_cap == 0u || q_rot_bf16 == nullptr ||
        kv_k_ring == nullptr || kv_v_ring == nullptr || scratch_ml == nullptr || scratch_acc == nullptr || a8 == nullptr ||
        a_scales_f32 == nullptr || !w15_aligned(a8, 16u) || !w15_aligned(a_scales_f32, 4u) ||
        (!is_causal && gqa <= 4u && gqa * T == 32u)) {
        return legacy();
    }
    const uint32_t mpad       = ceil_div_u32(T, kMTile) * kMTile;
    const uint32_t r_tiles    = ceil_div_u32(T, 8u);
    const uint32_t gqa_chunks = (gqa + 3u) >> 2u;
    uint32_t       eff_splits = num_splits;
    if (d_step_params == nullptr) {
        const uint32_t win_lo = (pos0 > (window - 1u)) ? (pos0 - (window - 1u)) : 0u;
        const uint32_t ctx_lo = (win_lo > valid_pos_lo) ? win_lo : valid_pos_lo;
        const uint32_t tot_k  = ((pos0 + T) > ctx_lo) ? ((pos0 + T) - ctx_lo) : 0u;
        eff_splits            = w16_choose_splits(tot_k, T, num_kv_heads * gqa_chunks);
    }
    const uint64_t groups = uint64_t(num_kv_heads) * gqa_chunks * r_tiles;
    if (eff_splits <= 1u || groups > counters_cap || !w15_aligned(counters_u32, 4u)) return legacy();

    const float attn_scale_log2 = (1.0f / sqrtf(static_cast<float>(head_dim))) * 1.4426950408889634f;  // == legacy
    hipLaunchKernelGGL((k_w16_block_attn_s1_q8<true>), dim3(num_kv_heads * gqa_chunks, eff_splits, r_tiles), dim3(256u, 1u, 1u),
                       0, static_cast<hipStream_t>(hip_stream), static_cast<const uint16_t*>(q_rot_bf16),
                       static_cast<const uint16_t*>(kv_k_ring), static_cast<const uint16_t*>(kv_v_ring),
                       static_cast<float2*>(scratch_ml), static_cast<float*>(scratch_acc),
                       static_cast<uint16_t*>(out_attn_bf16_or_null), static_cast<int8_t*>(a8),
                       static_cast<float*>(a_scales_f32), T, mpad, pos0, valid_pos_lo, num_q_heads, num_kv_heads, head_dim,
                       ring_cap, window, eff_splits, attn_scale_log2, static_cast<const W16StepParams*>(d_step_params),
                       is_causal, static_cast<uint32_t*>(counters_u32));
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        g_dflash_fuse_w16_launches.fetch_add(1u, std::memory_order_relaxed);
        g_df_attn_1pass_p29w4_launches.fetch_add(1u, std::memory_order_relaxed);
    }
    return static_cast<int32_t>(err);
}

// [P16-W16] rmsnorm + Q8_0 activation for the ingest path: the in-place `hidden_norm_` rmsnorm of `h_ctx_` (src == dst, row
// offset 0) followed by `quant_act_q8(h_ctx_)` == launch_dflash_rmsnorm_q8 (aliasing is supported). Counted on the W16 counter
// (the W15 counter is restored so the two knobs' tests stay independent).
int32_t launch_dflash_rmsnorm_q8_w16(void* hip_stream, const void* src_bf16, const void* norm_w, void* dst_bf16, void* a8,
                                     void* a_scales_f32, uint32_t T, uint32_t dim, float eps) {
    const int32_t rc = launch_dflash_rmsnorm_q8(hip_stream, src_bf16, norm_w, dst_bf16, a8, a_scales_f32, T, dim, eps);
    if (rc == 0 && T != 0u && dim != 0u) {  // a real launch happened: move its count from the W15 to the W16 counter
        g_dflash_fuse_actq8_w15_launches.fetch_sub(1u, std::memory_order_relaxed);
        g_dflash_fuse_w16_launches.fetch_add(1u, std::memory_order_relaxed);
    }
    return rc;
}

} // namespace magneto::qwen4::k_dflash_q8

// =====================================================================================================================
// [P14-W3] TP = 2 DFlash2 head exchange over PCIe P2P (paired single-device HipGraphs, NO cross-device hipEvent).
//
// Same protocol family as `core/kernels/p2p_allreduce.hip`: the producer writes the payload with plain posted stores into
// the CONSUMER's fine-grained VRAM, issues a SYSTEM-scope release fence, then posts `epoch` into the consumer's flag word
// (`__hip_atomic_store(.., RELEASE, SYSTEM)`); the consumer spins on its LOCAL flag (`__hip_atomic_load(.., ACQUIRE,
// SYSTEM)` + `s_sleep`) until it reaches its own expected epoch. Every dynamic value (epochs) lives in device memory
// (`ctrl` words in plain local VRAM), so captured graphs replay forever with fixed kernel arguments.
//   ctrl layout (u64 words, local plain VRAM): [0] = epochs pushed by this rank, [1] = epochs consumed by this rank,
//                                               [2] = error word (bit 0 = spin timeout).
// Every kernel is ONE wave (32 threads): no workgroup barrier at all (no __syncthreads, no s_barrier). Each direction's
// payload buffer is single-buffered: the producer of call e + 1 is stream-ordered after the consumer side of call e
// (rank 0 pushes hidden e + 1 only after its merge e, which waited for rank 1's top-16 e, which rank 1 pushed after its
// lm_head e finished reading hidden e).
// =====================================================================================================================
namespace magneto::qwen4::k_dflash_p2p {

namespace {

constexpr uint32_t kTopK       = 16u;
constexpr float    kMergeFloor = -3.0e38f;  // == the host merge: non-finite (after the multiplier) -> -3.0e38f
constexpr uint64_t kErrSpin    = 1u;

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

// Posts the next epoch of `ctrl[0]` into the peer's flag (lane 0). Called by the whole wave after its payload stores.
__device__ __forceinline__ void signal_peer(uint64_t* peer_flag, uint64_t* ctrl) {
    release_system();  // this wave's posted payload writes are complete and visible system-wide
    if (threadIdx.x == 0u) {
        const uint64_t epoch = ctrl[0] + 1u;
        __hip_atomic_store(peer_flag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        ctrl[0] = epoch;
    }
}

// Payload push: `bytes` (multiple of 16) from local `src` into the peer's fine-grained `dst`, then signal.
__global__ __launch_bounds__(32) void k_dflash_p2p_push_bf16(const uint4* __restrict__ src, uint4* __restrict__ dst,
                                                             uint32_t n_vec, uint64_t* peer_flag, uint64_t* ctrl) {
    for (uint32_t i = threadIdx.x; i < n_vec; i += 32u) dst[i] = src[i];
    signal_peer(peer_flag, ctrl);
}

// Spin until the local flag reaches this rank's next expected epoch (`ctrl[1] + 1`), then acquire. A bounded spin
// (`spin_limit != 0`) that runs out sets the error bit and still advances `ctrl[1]` (the epoch counters stay in lockstep;
// the consumer then reads a stale payload, which the host detects through the error word).
//
// [P18-W3] `relax` (host: MAGNETO_Q4_DF_P2P_RELAX_P18, default 1, a plain kernel argument: no device globals, so it is part of
// the captured graph node like every other argument): the spin polls with a RELAXED SYSTEM-scope load and the single
// SYSTEM-scope acquire fence after the loop (`acquire_system()` below, unchanged) provides the acquire ordering -- the same
// fence-atomic pairing as `p2p_spin_flag` + `p2p_acquire_system` in core/kernels/p2p_allreduce.hip. With `relax == 0` every poll is
// itself an acquire load (pre-P18 behavior); the extra per-poll cache maintenance is what the relaxed polling drops.
template <int kPollOrder>
__device__ __forceinline__ void p2p_spin_until(uint64_t* local_flag, uint64_t* ctrl, uint64_t expect, uint64_t spin_limit) {
    uint64_t spins = 0u;
    while (__hip_atomic_load(local_flag, kPollOrder, __HIP_MEMORY_SCOPE_SYSTEM) < expect) {
        __builtin_amdgcn_s_sleep(1);
        if (spin_limit != 0u && ++spins >= spin_limit) {
            ctrl[2] |= kErrSpin;
            break;
        }
    }
}

__global__ __launch_bounds__(32) void k_dflash_p2p_wait_flag(uint64_t* local_flag, uint64_t* ctrl, uint64_t spin_limit,
                                                             uint32_t relax) {
    if (threadIdx.x == 0u) {
        const uint64_t expect = ctrl[1] + 1u;
        if (relax != 0u) {
            p2p_spin_until<__ATOMIC_RELAXED>(local_flag, ctrl, expect, spin_limit);
        } else {
            p2p_spin_until<__ATOMIC_ACQUIRE>(local_flag, ctrl, expect, spin_limit);
        }
        acquire_system();
        ctrl[1] = expect;
    }
}

// Top-16 push: k rows of 16 (I32 ids, F32 vals) into the peer's fine-grained [ids k x 16 | vals k x 16], then signal.
__global__ __launch_bounds__(32) void k_dflash_p2p_push_top16(const int32_t* __restrict__ ids, const float* __restrict__ vals,
                                                              int32_t* __restrict__ dst_ids, float* __restrict__ dst_vals,
                                                              uint32_t n, uint64_t* peer_flag, uint64_t* ctrl) {
    for (uint32_t i = threadIdx.x; i < n; i += 32u) {
        dst_ids[i]  = ids[i];
        dst_vals[i] = vals[i];
    }
    signal_peer(peer_flag, ctrl);
}

__device__ __forceinline__ float merge_sanitize(float v, float mult) {
    const float x = v * mult;
    return __builtin_isfinite(x) ? x : kMergeFloor;
}

// a strictly before b: logit descending, then global id ascending, then candidate slot ascending (a total order, so
// the ranks below are a permutation even for duplicate (value, id) pairs).
__device__ __forceinline__ bool merge_before(float va, int32_t ia, uint32_t sa, float vb, int32_t ib, uint32_t sb) {
    if (va > vb) return true;
    if (vb > va) return false;
    if (ia != ib) return ia < ib;
    return sa < sb;
}

// One wave per draft row i (grid = k): lane j < 16 = local candidate j (global id = id + base0), lane 16 + j = remote
// candidate j (global id = id + base1; only when n_remote == 16). Each lane counts the candidates ordered before it
// (31 shuffles) and the lane of rank < 16 writes output slot `rank`. Exactly the host merge (`std::sort` with
// `a.first != b.first ? a.first > b.first : a.second < b.second`, NaN / +-Inf -> -3.0e38f after the multiplier).
__global__ __launch_bounds__(32) void k_dflash_p2p_merge_top16(const int32_t* __restrict__ ids0, const float* __restrict__ vals0,
                                                               int32_t base0, const int32_t* __restrict__ ids1,
                                                               const float* __restrict__ vals1, int32_t base1,
                                                               uint32_t n_remote, float mult, int32_t* __restrict__ out_ids,
                                                               float* __restrict__ out_vals) {
    const uint32_t row    = blockIdx.x;
    const uint32_t lane   = threadIdx.x;
    const bool     remote = lane >= kTopK;
    const uint32_t j      = lane & (kTopK - 1u);
    const bool     valid  = !remote || n_remote == kTopK;
    const uint64_t o      = static_cast<uint64_t>(row) * kTopK + j;
    float          v      = kMergeFloor;
    int32_t        id     = 0;
    if (valid) {
        v  = merge_sanitize(remote ? vals1[o] : vals0[o], mult);
        id = (remote ? ids1[o] : ids0[o]) + (remote ? base1 : base0);
    }
    uint32_t rank = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < 32u; ++s) {
        const float    vs = __shfl(v, static_cast<int>(s));
        const int32_t  is = __shfl(id, static_cast<int>(s));
        const bool     vd = (s < kTopK) || n_remote == kTopK;
        if (vd && s != lane && merge_before(vs, is, s, v, id, lane)) ++rank;
    }
    if (valid && rank < kTopK) {
        out_ids[static_cast<uint64_t>(row) * kTopK + rank]  = id;
        out_vals[static_cast<uint64_t>(row) * kTopK + rank] = v;
    }
}

} // namespace

int32_t launch_dflash_p2p_push_bf16(void* hip_stream, const void* src, void* peer_dst, uint64_t bytes, void* peer_flag_u64,
                                    void* ctrl_u64) {
    if (bytes == 0u || (bytes & 15u) != 0u) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL((k_dflash_p2p_push_bf16), dim3(1u), dim3(32u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<const uint4*>(src), static_cast<uint4*>(peer_dst), static_cast<uint32_t>(bytes / 16u),
                       static_cast<uint64_t*>(peer_flag_u64), static_cast<uint64_t*>(ctrl_u64));
    return static_cast<int32_t>(hipGetLastError());
}

int32_t launch_dflash_p2p_wait_flag(void* hip_stream, const void* local_flag_u64, void* ctrl_u64, uint64_t spin_limit,
                                    uint32_t relax) {
    hipLaunchKernelGGL((k_dflash_p2p_wait_flag), dim3(1u), dim3(32u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<uint64_t*>(const_cast<void*>(local_flag_u64)), static_cast<uint64_t*>(ctrl_u64),
                       spin_limit, relax);
    return static_cast<int32_t>(hipGetLastError());
}

int32_t launch_dflash_p2p_push_top16(void* hip_stream, const void* ids_i32, const void* vals_f32, void* peer_ids_i32,
                                     void* peer_vals_f32, uint32_t k, void* peer_flag_u64, void* ctrl_u64) {
    hipLaunchKernelGGL((k_dflash_p2p_push_top16), dim3(1u), dim3(32u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<const int32_t*>(ids_i32), static_cast<const float*>(vals_f32),
                       static_cast<int32_t*>(peer_ids_i32), static_cast<float*>(peer_vals_f32), k * kTopK,
                       static_cast<uint64_t*>(peer_flag_u64), static_cast<uint64_t*>(ctrl_u64));
    return static_cast<int32_t>(hipGetLastError());
}

int32_t launch_dflash_p2p_merge_top16(void* hip_stream, const void* ids0_i32, const void* vals0_f32, int32_t base0,
                                      const void* ids1_i32, const void* vals1_f32, int32_t base1, uint32_t n_remote,
                                      float output_multiplier, void* out_ids_i32, void* out_vals_f32, uint32_t k) {
    if (k == 0u) return 0;
    if (n_remote != 0u && n_remote != kTopK) return static_cast<int32_t>(hipErrorInvalidValue);
    hipLaunchKernelGGL((k_dflash_p2p_merge_top16), dim3(k), dim3(32u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<const int32_t*>(ids0_i32), static_cast<const float*>(vals0_f32), base0,
                       static_cast<const int32_t*>(ids1_i32), static_cast<const float*>(vals1_f32), base1, n_remote,
                       output_multiplier, static_cast<int32_t*>(out_ids_i32), static_cast<float*>(out_vals_f32));
    return static_cast<int32_t>(hipGetLastError());
}

} // namespace magneto::qwen4::k_dflash_p2p

// =====================================================================================================================
// [P19-W3] Chained DFlash2 glue (MAGNETO_Q4_DF_CHAIN2_P19) + fused ingest RoPE / ring write (MAGNETO_Q4_DF_FUSE_P19).
//
// Layouts (repeated from qwen4_dflash.hpp `k_dflash_p19`, static_assert'ed against the drafter's in qwen4_dflash.cpp):
//   step block  : [0, 64) DFlashStepParamsDev (u32 anchor_pos @ 0, u32 valid_pos_lo @ 4, i32 anchor_tok @ 8, ...) |
//                 [64, 128) I32 block ids [anchor, mask x (B - 1), 0 ..]; Round-2 buffer: + u32 run_r2 @ 128.
//   packed out  : [u32 nk | i32 ids[16] @ 4 | f32 probs[16] @ 68].
// Both glue kernels are ONE wave with NO cross-lane communication and NO barrier (every lane recomputes the tiny decision
// itself), so they carry no LDS, no global atomics and no fences (g_inv = 0). The decision mirrors the pure host reference
// `qwen4_dflash_chain2_prep_ref` / `qwen4_dflash_chain2_merge_ref` term by term (the GPU test byte-compares them).
// =====================================================================================================================
namespace magneto::qwen4::k_dflash_p19 {

// Token-identical to the declarations in models/qwen4/src/qwen4_dflash.hpp (this TU cannot include that header).
inline constexpr uint32_t kMaxLayersP19 = 8;

// Per-layer pointers of the fused ingest RoPE / ring write (by value in kernargs).
struct KvRopeLayersP19 {
    const void* k_norm[kMaxLayersP19] = {};  // BF16 [head_dim]
    void*       k_ring[kMaxLayersP19] = {};  // BF16 [ring_cap, kv_dim]
    void*       v_ring[kMaxLayersP19] = {};
};

namespace {
constexpr uint32_t kIdsOff   = 64u;
constexpr uint32_t kFlagOff  = 128u;
constexpr uint32_t kOutIds   = 4u;
constexpr uint32_t kOutProbs = 4u + 16u * 4u;
constexpr uint32_t kMaxL     = kMaxLayersP19;

__global__ __launch_bounds__(32) void k_dflash_chain2_prep_p19(const uint32_t* __restrict__ step_r1,
                                                               const uint8_t* __restrict__ out_pack,
                                                               uint8_t* __restrict__ step_r2, uint32_t B, int32_t mask_id,
                                                               uint32_t vocab, uint32_t ignore_eos, int32_t s0, int32_t s1,
                                                               int32_t s2) {
    const uint32_t lane = threadIdx.x;
    const uint32_t k1   = B - 1u;
    const uint32_t nk1  = *reinterpret_cast<const uint32_t*>(out_pack);
    const int32_t* ids1 = reinterpret_cast<const int32_t*>(out_pack + kOutIds);
    bool           ok   = nk1 == k1;
    for (uint32_t i = 0u; ok && i < k1; ++i) {
        const int32_t t = ids1[i];
        if (t < 0 || static_cast<uint32_t>(t) >= vocab) {
            ok = false;
        } else if (ignore_eos == 0u && (t == s0 || t == s1 || t == s2)) {
            ok = false;
        }
    }
    const int32_t anchor2 = ok ? ids1[k1 - 1u] : mask_id;
    if (lane < 16u) {  // the 64 B DFlashStepParamsDev, copied word by word with anchor_pos / anchor_tok replaced
        uint32_t w = step_r1[lane];
        if (lane == 0u) w += k1;                              // anchor_pos2 = anchor_pos + (B - 1)
        if (lane == 2u) w = static_cast<uint32_t>(anchor2);  // anchor_tok
        reinterpret_cast<uint32_t*>(step_r2)[lane] = w;
    } else {  // block ids [anchor2, mask x (B - 1), 0 ..] (the same zero tail as the host `fill_step_block`)
        const uint32_t i = lane - 16u;
        reinterpret_cast<int32_t*>(step_r2 + kIdsOff)[i] = i == 0u ? anchor2 : (i < B ? mask_id : 0);
    }
    if (lane == 0u) *reinterpret_cast<uint32_t*>(step_r2 + kFlagOff) = ok ? 1u : 0u;
}

__global__ __launch_bounds__(32) void k_dflash_chain2_merge_p19(const uint8_t* __restrict__ step_r2,
                                                                uint8_t* __restrict__ out_pack,
                                                                const uint8_t* __restrict__ out_r2, uint32_t k1,
                                                                uint32_t k_total) {
    if (*reinterpret_cast<const uint32_t*>(step_r2 + kFlagOff) == 0u) return;  // Round 1 alone stays bit for bit
    const uint32_t lane = threadIdx.x;
    const uint32_t k2   = k_total - k1;
    const uint32_t nk2  = *reinterpret_cast<const uint32_t*>(out_r2);
    const uint32_t n2   = nk2 < k2 ? nk2 : k2;
    if (lane < n2) {
        reinterpret_cast<int32_t*>(out_pack + kOutIds)[k1 + lane] = reinterpret_cast<const int32_t*>(out_r2 + kOutIds)[lane];
        reinterpret_cast<float*>(out_pack + kOutProbs)[k1 + lane] =
            reinterpret_cast<const float*>(out_r2 + kOutProbs)[lane];
    }
    if (lane == 0u) *reinterpret_cast<uint32_t*>(out_pack) = k1 + n2;
}

// TEXTUAL copy of core/kernels/dflash_ops.hip `k_dflash_qk_rope_write_ring` for has_q == false (q_heads = 0), with one extra
// grid dimension over layers. Same expressions, same evaluation order, same wave_sum / rsqrtf / expf / logf / cosf / sinf
// calls, both TUs IEEE-strict (-fno-fast-math -ffp-contract=off) => bit-identical ring bytes. Grid (2 * kv_heads, M, layers),
// block (head_dim <= 128) -- 4 waves max, like the core kernel's s_ss[4]. LDS-only barriers (g_inv = 0).
__global__ __launch_bounds__(128) void k_dflash_kv_rope_ring_layers_p19(const uint16_t* __restrict__ kv_in,
                                                                        uint64_t layer_stride, KvRopeLayersP19 L,
                                                                        uint32_t M, uint32_t pos0, uint32_t num_kv_heads,
                                                                        uint32_t head_dim, uint32_t ring_cap, float eps,
                                                                        float rope_theta,
                                                                        const uint32_t* __restrict__ d_step_params) {
    const uint32_t hs      = blockIdx.x;
    const uint32_t m       = blockIdx.y;
    const uint32_t l       = blockIdx.z;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t total_h = 2u * num_kv_heads;
    if (m >= M || hs >= total_h || tid >= head_dim || l >= kMaxL) return;

    const uint16_t* qkv_in     = kv_in + static_cast<uint64_t>(l) * layer_stride;
    const uint16_t* norm_w     = static_cast<const uint16_t*>(L.k_norm[l]);
    uint16_t*       kv_k       = static_cast<uint16_t*>(L.k_ring[l]);
    uint16_t*       kv_v       = static_cast<uint16_t*>(L.v_ring[l]);
    const uint32_t  eff_pos0   = (d_step_params != nullptr) ? d_step_params[0] : pos0;  // DFlashStepParamsDev::anchor_pos
    const uint32_t  row_stride = total_h * head_dim;
    const uint32_t  kv_dim     = num_kv_heads * head_dim;

    if (hs >= num_kv_heads) {
        const uint32_t hk   = hs - num_kv_heads;
        const uint32_t slot = (eff_pos0 + m) % ring_cap;
        kv_v[static_cast<uint64_t>(slot) * kv_dim + static_cast<uint64_t>(hk) * head_dim + tid] =
            qkv_in[static_cast<uint64_t>(m) * row_stride + static_cast<uint64_t>(hs) * head_dim + tid];
        return;
    }

    const float x  = k_dflash_q8::w15_bf16_to_f32(qkv_in[static_cast<uint64_t>(m) * row_stride +
                                                         static_cast<uint64_t>(hs) * head_dim + tid]);
    const float ss = k_dflash_q8::w15_wave_sum(x * x);

    __shared__ float s_ss[4];
    __shared__ float s_inv;
    __shared__ float s_vec[128];
    if (lane == 0u) s_ss[wave] = ss;
    k_dflash_q8::lds_barrier();
    if (tid == 0u) {
        const uint32_t n_waves = (head_dim + 31u) >> 5u;
        float tot = 0.0f;
        for (uint32_t w = 0u; w < n_waves; ++w) tot += s_ss[w];
        s_inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    k_dflash_q8::lds_barrier();

    const float xn = x * s_inv * k_dflash_q8::w15_bf16_to_f32(norm_w[tid]);
    s_vec[tid] = xn;
    k_dflash_q8::lds_barrier();

    // NeoX half-split RoPE: pair (d, d + head_dim/2)
    const uint32_t half_hd  = head_dim >> 1u;
    const uint32_t pair_idx = tid % half_hd;
    const uint32_t partner  = (tid < half_hd) ? (tid + half_hd) : (tid - half_hd);
    const float    sign     = (tid < half_hd) ? -1.0f : 1.0f;
    const float    inv_freq = expf(-logf(rope_theta) * static_cast<float>(2u * pair_idx) / static_cast<float>(head_dim));
    const float    angle    = static_cast<float>(eff_pos0 + m) * inv_freq;
    const float    rotated  = xn * cosf(angle) + sign * s_vec[partner] * sinf(angle);

    const uint32_t slot = (eff_pos0 + m) % ring_cap;
    kv_k[static_cast<uint64_t>(slot) * kv_dim + static_cast<uint64_t>(hs) * head_dim + tid] =
        k_dflash_q8::w15_f32_to_bf16(rotated);
}

} // namespace

int32_t launch_dflash_chain2_prep_p19(void* hip_stream, const void* step_r1, const void* out_pack, void* step_r2,
                                      uint32_t block_size, int32_t mask_id, uint32_t vocab, uint32_t ignore_eos,
                                      int32_t stop0, int32_t stop1, int32_t stop2) {
    if (step_r1 == nullptr || out_pack == nullptr || step_r2 == nullptr || block_size < 2u || block_size > 16u ||
        mask_id < 0 || static_cast<uint32_t>(mask_id) >= vocab) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL((k_dflash_chain2_prep_p19), dim3(1u), dim3(32u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<const uint32_t*>(step_r1), static_cast<const uint8_t*>(out_pack),
                       static_cast<uint8_t*>(step_r2), block_size, mask_id, vocab, ignore_eos, stop0, stop1, stop2);
    return static_cast<int32_t>(hipGetLastError());
}

int32_t launch_dflash_chain2_merge_p19(void* hip_stream, const void* step_r2, void* out_pack, const void* out_r2,
                                       uint32_t k1, uint32_t k_total) {
    if (step_r2 == nullptr || out_pack == nullptr || out_r2 == nullptr || k1 == 0u || k_total <= k1 || k_total > 16u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL((k_dflash_chain2_merge_p19), dim3(1u), dim3(32u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<const uint8_t*>(step_r2), static_cast<uint8_t*>(out_pack),
                       static_cast<const uint8_t*>(out_r2), k1, k_total);
    return static_cast<int32_t>(hipGetLastError());
}

int32_t launch_dflash_kv_rope_ring_layers_p19(void* hip_stream, const void* kv_in_bf16, uint64_t layer_stride_elems,
                                              const KvRopeLayersP19& layers, uint32_t num_layers, uint32_t M, uint32_t pos0,
                                              uint32_t num_kv_heads, uint32_t head_dim, uint32_t ring_cap, float eps,
                                              float rope_theta, const void* d_step_params) {
    if (M == 0u || num_layers == 0u) return 0;
    if (kv_in_bf16 == nullptr || num_layers > kMaxL || num_kv_heads == 0u || head_dim == 0u || head_dim > 128u ||
        (head_dim % 32u) != 0u || ring_cap == 0u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    KvRopeLayersP19 L{};  // only the first num_layers entries are copied (the rest stay nullptr and are never indexed)
    for (uint32_t l = 0u; l < num_layers; ++l) {
        if (layers.k_norm[l] == nullptr || layers.k_ring[l] == nullptr || layers.v_ring[l] == nullptr) {
            return static_cast<int32_t>(hipErrorInvalidValue);
        }
        L.k_norm[l] = layers.k_norm[l];
        L.k_ring[l] = layers.k_ring[l];
        L.v_ring[l] = layers.v_ring[l];
    }
    hipLaunchKernelGGL((k_dflash_kv_rope_ring_layers_p19), dim3(2u * num_kv_heads, M, num_layers), dim3(head_dim, 1u, 1u), 0,
                       static_cast<hipStream_t>(hip_stream), static_cast<const uint16_t*>(kv_in_bf16), layer_stride_elems, L,
                       M, pos0, num_kv_heads, head_dim, ring_cap, eps, rope_theta,
                       static_cast<const uint32_t*>(d_step_params));
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) g_dflash_fuse_p19_launches.fetch_add(1u, std::memory_order_relaxed);
    return static_cast<int32_t>(err);
}

} // namespace magneto::qwen4::k_dflash_p19

namespace magneto::qwen4::k_dflash_short {
namespace {

constexpr float kShortU8ToNorm = 2.0f / 255.0f;
constexpr float kShortStep     = 2.0f / (255.0f * 15.0f);

template <uint32_t kM>
__global__ __launch_bounds__(256) void k_exl3_q4_short_logits_f32(const uint16_t* __restrict__ x_rot_f16,
                                                                  const uint32_t* __restrict__ q4_u32,
                                                                  const uint16_t* __restrict__ gscale_u16,
                                                                  const float* __restrict__ srow_f32,
                                                                  float* __restrict__ out_logits_f32,
                                                                  uint32_t V_short, uint32_t K) {
    static_assert(kM >= 1u && kM <= 8u, "kM in [1, 8]");
    __shared__ uint16_t s_x[kM][256];

    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t rbase = blockIdx.x * 8u;
    if (rbase >= V_short) return;  // block-uniform early exit (stall-padding blocks)

    const uint32_t r      = rbase + wid;
    const bool     r_ok   = r < V_short;
    const uint32_t G      = K >> 5;
    const uint32_t g_loc  = lane >> 2;
    const uint32_t w_idx  = lane & 3u;
    const uint32_t x_loc  = (g_loc << 5) + (w_idx << 3);

    float acc[kM];
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) acc[m] = 0.0f;

    const uint64_t q4_row_off = static_cast<uint64_t>(r) * (static_cast<uint64_t>(G) * 4u);
    const uint64_t gs_row_off = static_cast<uint64_t>(r) * static_cast<uint64_t>(G);

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            s_x[m][tid] = x_rot_f16[static_cast<uint64_t>(m) * K + k0 + tid];
        }
        k_dflash_q8::lds_barrier();

        if (r_ok) {
            const uint32_t g    = (k0 >> 5) + g_loc;
            const uint32_t wpk  = q4_u32[q4_row_off + static_cast<uint64_t>(g) * 4u + w_idx];
            const uint32_t gs   = static_cast<uint32_t>(gscale_u16[gs_row_off + g]);
            const float    lo_r = static_cast<float>(gs & 0xFFu) * kShortU8ToNorm - 1.0f;
            const float    step = static_cast<float>(gs >> 8) * kShortStep;

            const float w0 = fmaf(static_cast<float>(wpk & 0xFu), step, lo_r);
            const float w4 = fmaf(static_cast<float>((wpk >> 4) & 0xFu), step, lo_r);
            const float w1 = fmaf(static_cast<float>((wpk >> 8) & 0xFu), step, lo_r);
            const float w5 = fmaf(static_cast<float>((wpk >> 12) & 0xFu), step, lo_r);
            const float w2 = fmaf(static_cast<float>((wpk >> 16) & 0xFu), step, lo_r);
            const float w6 = fmaf(static_cast<float>((wpk >> 20) & 0xFu), step, lo_r);
            const float w3 = fmaf(static_cast<float>((wpk >> 24) & 0xFu), step, lo_r);
            const float w7 = fmaf(static_cast<float>((wpk >> 28) & 0xFu), step, lo_r);

#pragma unroll
            for (uint32_t m = 0u; m < kM; ++m) {
                float s = acc[m];
                s = fmaf(__half2float(__ushort_as_half(s_x[m][x_loc + 0u])), w0, s);
                s = fmaf(__half2float(__ushort_as_half(s_x[m][x_loc + 1u])), w1, s);
                s = fmaf(__half2float(__ushort_as_half(s_x[m][x_loc + 2u])), w2, s);
                s = fmaf(__half2float(__ushort_as_half(s_x[m][x_loc + 3u])), w3, s);
                s = fmaf(__half2float(__ushort_as_half(s_x[m][x_loc + 4u])), w4, s);
                s = fmaf(__half2float(__ushort_as_half(s_x[m][x_loc + 5u])), w5, s);
                s = fmaf(__half2float(__ushort_as_half(s_x[m][x_loc + 6u])), w6, s);
                s = fmaf(__half2float(__ushort_as_half(s_x[m][x_loc + 7u])), w7, s);
                acc[m] = s;
            }
        }
        k_dflash_q8::lds_barrier();
    }

    if (r_ok) {
        const float sr = srow_f32[r];
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            float sum = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
            if (lane == 0u) out_logits_f32[static_cast<uint64_t>(m) * V_short + r] = sum * sr;
        }
    }
}

uint32_t short_grid_avoid_stall(uint32_t gx) noexcept {
    // 8 waves/block: avoid 2048*k +- 64 waves (256*k +- 8 blocks).
    const uint32_t rem = gx & 255u;
    if (gx >= 248u && (rem <= 8u || rem >= 248u)) return ((gx + 255u) & ~255u) + 12u;
    return gx;
}

template <uint32_t kM>
hipError_t launch_m(hipStream_t st, const uint16_t* x, const uint32_t* q4, const uint16_t* gs, const float* sr,
                    float* out, uint32_t V_short, uint32_t K) {
    const uint32_t gx = short_grid_avoid_stall((V_short + 7u) / 8u);
    hipLaunchKernelGGL((k_exl3_q4_short_logits_f32<kM>), dim3(gx), dim3(256u), 0, st, x, q4, gs, sr, out, V_short, K);
    return hipGetLastError();
}

} // namespace

int32_t launch_exl3_q4_short_logits_f32(void* hip_stream, const void* x_rot_f16, const void* q4_data,
                                        const void* gscale_u16, const void* srow_f32, void* out_logits_f32,
                                        uint32_t M, uint32_t V_short, uint32_t K) {
    if (M == 0u || V_short == 0u) return 0;
    if (x_rot_f16 == nullptr || q4_data == nullptr || gscale_u16 == nullptr || srow_f32 == nullptr ||
        out_logits_f32 == nullptr || M > 16u || K == 0u || (K & 255u) != 0u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipStream_t     st = static_cast<hipStream_t>(hip_stream);
    const uint16_t* x  = static_cast<const uint16_t*>(x_rot_f16);
    const uint32_t* q4 = static_cast<const uint32_t*>(q4_data);
    const uint16_t* gs = static_cast<const uint16_t*>(gscale_u16);
    const float*    sr = static_cast<const float*>(srow_f32);
    float*          y  = static_cast<float*>(out_logits_f32);

    uint32_t off = 0u;
    while (off < M) {
        const uint32_t mc = (M - off >= 8u) ? 8u : (M - off);
        hipError_t     e  = hipSuccess;
        const uint16_t* xm = x + static_cast<uint64_t>(off) * K;
        float*          ym = y + static_cast<uint64_t>(off) * V_short;
        switch (mc) {
            case 1u: e = launch_m<1u>(st, xm, q4, gs, sr, ym, V_short, K); break;
            case 2u: e = launch_m<2u>(st, xm, q4, gs, sr, ym, V_short, K); break;
            case 3u: e = launch_m<3u>(st, xm, q4, gs, sr, ym, V_short, K); break;
            case 4u: e = launch_m<4u>(st, xm, q4, gs, sr, ym, V_short, K); break;
            case 5u: e = launch_m<5u>(st, xm, q4, gs, sr, ym, V_short, K); break;
            case 6u: e = launch_m<6u>(st, xm, q4, gs, sr, ym, V_short, K); break;
            case 7u: e = launch_m<7u>(st, xm, q4, gs, sr, ym, V_short, K); break;
            default: e = launch_m<8u>(st, xm, q4, gs, sr, ym, V_short, K); break;
        }
        if (e != hipSuccess) return static_cast<int32_t>(e);
        off += mc;
    }
    return 0;
}

} // namespace magneto::qwen4::k_dflash_short

// =================================================================================================================================
// SubFrame-Inspired DFlash-2 Kernels (gfx1201 wave32, LDS-only barriers g_inv=0, PRIV=0 / VSP=0 / SSP=0)
// =================================================================================================================================
namespace magneto::qwen4::k_dflash_subframe {
namespace {

__device__ __forceinline__ void sf_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float sf_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t sf_f32_to_bf16(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

__device__ __forceinline__ bool sf_is_nan(float x) {
    return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool sf_wave2_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    const bool na = sf_is_nan(va);
    const bool nb = sf_is_nan(vb);
    if (na != nb) return !na;
    if (!na && va != vb) return va > vb;
    return ia < ib;
}

__device__ __forceinline__ uint64_t sf_splitmix64_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t sf_gumbel_pos_key(uint64_t seed, uint64_t pos) {
    return sf_splitmix64_mix(sf_splitmix64_mix(seed + 0x9E3779B97F4A7C15ULL) ^
                             (pos * 0xD1B54A32D192ED03ULL));
}

__device__ __forceinline__ float sf_gumbel_keyed_f32(uint64_t pos_key, uint32_t tok) {
    const uint64_t h = sf_splitmix64_mix(pos_key ^ static_cast<uint64_t>(tok));
    const float    u = (static_cast<float>(h >> 41) + 0.5f) * (1.0f / 8388608.0f);
    return -logf(-logf(u));
}

__device__ __forceinline__ float sf_wave_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. Slotless Ingest Tap Gather: copies rows `[args->tap_row, args->tap_row + rows)` into fixed-address `out_taps`.
//    Grid: (ceil((tap_row_u16 / 8) / 256), rows), Block: (256)
// ---------------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_df_slotless_gather_taps_vec8(const DFlashSlotlessIngestArgsDev* __restrict__ args,
                                                                      uint16_t* __restrict__ out_taps,
                                                                      uint32_t rows, uint32_t tap_row_u16) {
    const uint32_t r = blockIdx.y;
    if (r >= rows) return;
    const uint32_t vec_cols = tap_row_u16 >> 3u;
    const uint32_t idx8     = blockIdx.x * 256u + threadIdx.x;
    if (idx8 >= vec_cols) return;

    const uint16_t* src_base = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(args->tap_base_ptr));
    const uint64_t  src_row  = static_cast<uint64_t>(args->tap_row + r);
    const uint4*    src_v    = reinterpret_cast<const uint4*>(src_base + src_row * tap_row_u16);
    uint4*          dst_v    = reinterpret_cast<uint4*>(out_taps + static_cast<uint64_t>(r) * tap_row_u16);
    dst_v[idx8]              = src_v[idx8];
}

__global__ __launch_bounds__(256) void k_df_slotless_gather_taps_scalar(const DFlashSlotlessIngestArgsDev* __restrict__ args,
                                                                        uint16_t* __restrict__ out_taps,
                                                                        uint32_t rows, uint32_t tap_row_u16) {
    const uint32_t r = blockIdx.y;
    if (r >= rows) return;
    const uint32_t col = blockIdx.x * 256u + threadIdx.x;
    if (col >= tap_row_u16) return;

    const uint16_t* src_base = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(args->tap_base_ptr));
    const uint64_t  src_row  = static_cast<uint64_t>(args->tap_row + r);
    out_taps[static_cast<uint64_t>(r) * tap_row_u16 + col] = src_base[src_row * tap_row_u16 + col];
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Slotless All-Layer Ingest K-Norm + NeoX RoPE + Ring Write:
//    Reads `slot`, `pos0`, `kv_slab_base`, `slot_bytes`, `plane_bytes` dynamically from `d_args`!
//    Grid: (2 * num_kv_heads, rows, num_layers), Block: (head_dim)
// ---------------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(128) void k_df_slotless_kv_rope_ring_layers(
    const uint16_t* __restrict__ kv_in, uint64_t layer_stride_elems, DFlashSlotlessKNormPtrs k_norms,
    uint32_t rows, uint32_t num_kv_heads, uint32_t head_dim, uint32_t ring_cap, float eps, float rope_theta,
    const DFlashSlotlessIngestArgsDev* __restrict__ args) {
    const uint32_t h_idx = blockIdx.x;
    const uint32_t m     = blockIdx.y;
    const uint32_t l     = blockIdx.z;
    const uint32_t tid   = threadIdx.x;
    if (m >= rows || tid >= head_dim || l >= args->num_layers) return;

    const uint32_t kv_dim  = num_kv_heads * head_dim;
    const uint32_t pos0    = args->pos0;
    const uint32_t ring_sl = (pos0 + m) % ring_cap;
    uint8_t* const slab    = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(args->kv_slab_base)) +
                             static_cast<uint64_t>(args->slot) * args->slot_bytes +
                             static_cast<uint64_t>(l) * 2u * args->plane_bytes;
    uint16_t* const kv_k   = reinterpret_cast<uint16_t*>(slab);
    uint16_t* const kv_v   = reinterpret_cast<uint16_t*>(slab + args->plane_bytes);
    const uint16_t* row_in = kv_in + static_cast<uint64_t>(l) * layer_stride_elems +
                             static_cast<uint64_t>(m) * (2u * kv_dim);

    if (h_idx >= num_kv_heads) {
        const uint32_t hv = h_idx - num_kv_heads;
        kv_v[static_cast<uint64_t>(ring_sl) * kv_dim + static_cast<uint64_t>(hv) * head_dim + tid] =
            row_in[kv_dim + static_cast<uint64_t>(hv) * head_dim + tid];
        return;
    }

    const uint32_t  hk    = h_idx;
    const float     x     = sf_bf16_to_f32(row_in[static_cast<uint64_t>(hk) * head_dim + tid]);
    const float     w_sum = sf_wave_sum_f32(x * x);
    __shared__ float s_wsum[4];
    __shared__ float s_vec[128];
    const uint32_t  lane  = tid & 31u;
    const uint32_t  wave  = tid >> 5u;
    if (lane == 0u) s_wsum[wave] = w_sum;
    sf_lds_barrier();

    float tot = 0.0f;
    const uint32_t nw = head_dim >> 5u;
    for (uint32_t w = 0u; w < nw; ++w) tot += s_wsum[w];
    const float     inv    = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    const uint16_t* kn_w   = static_cast<const uint16_t*>(k_norms.k_norm[l]);
    const float     xn     = x * inv * sf_bf16_to_f32(kn_w[tid]);
    s_vec[tid]             = xn;
    sf_lds_barrier();

    const uint32_t half_d   = head_dim >> 1u;
    const uint32_t pair_idx = (tid < half_d) ? tid : (tid - half_d);
    const uint32_t partner  = (tid < half_d) ? (tid + half_d) : (tid - half_d);
    const float    sign     = (tid < half_d) ? -1.0f : 1.0f;
    const float    inv_freq = expf(-logf(rope_theta) * (static_cast<float>(2u * pair_idx) / static_cast<float>(head_dim)));
    const float    angle    = static_cast<float>(pos0 + m) * inv_freq;
    const float    rotated  = xn * cosf(angle) + sign * s_vec[partner] * sinf(angle);

    kv_k[static_cast<uint64_t>(ring_sl) * kv_dim + static_cast<uint64_t>(hk) * head_dim + tid] = sf_f32_to_bf16(rotated);
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Keyed Gumbel-Max DFlash-2 Bigram Candidate Selector:
//    Scores each top-K candidate with `raw * inv_temp + gumbel_scale * g(key(seq_seed, pos0 + d), tok)` (default 0.7f),
//    writing [out_k | out_ids | out_probs (post-Gumbel margin confidence)].
//    Grid: (1), Block: (256)
// ---------------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_df_cand_select_gumbel_keyed(DFlashKeyedGumbelSelectArgs a) {
    __shared__ float    s_wp[256];
    __shared__ float    s_scores[32];
    __shared__ int32_t  s_ids[32];
    __shared__ int32_t  s_parent;
    __shared__ uint32_t s_stop;

    const uint32_t tid      = threadIdx.x;
    const uint32_t lane     = tid & 31u;
    const uint32_t wave     = tid >> 5u;
    const uint32_t K        = (a.top_k <= 32u) ? a.top_k : 32u;
    const bool     has_bg   = (a.pred_cb != nullptr && a.succ_cb != nullptr && a.hidden_proj != nullptr && a.rank == 256u);
    const bool     sampled  = (a.temperature > 0.0f);
    const float    inv_temp = sampled ? (1.0f / fmaxf(a.temperature, 1.0e-6f)) : 1.0f;

    const int32_t*  cand_ids    = static_cast<const int32_t*>(a.cand_ids);
    const float*    cand_base   = static_cast<const float*>(a.cand_base);
    const float*    hidden_proj = static_cast<const float*>(a.hidden_proj);
    const uint16_t* pred_cb     = static_cast<const uint16_t*>(a.pred_cb);
    const uint16_t* succ_cb     = static_cast<const uint16_t*>(a.succ_cb);
    uint32_t*       out_k       = static_cast<uint32_t*>(a.out_k);
    int32_t*        out_ids     = static_cast<int32_t*>(a.out_ids);
    float*          out_probs   = static_cast<float*>(a.out_probs);

    if (tid == 0u) {
        s_parent = (a.anchor_id_dev != nullptr) ? *static_cast<const int32_t*>(a.anchor_id_dev) : 0;
        s_stop   = 0u;
        *out_k   = 0u;
    }
    sf_lds_barrier();

    for (uint32_t d = 0u; d < a.K_draft; ++d) {
        if (s_stop != 0u) break;
        const int32_t  parent  = s_parent;
        const uint64_t pos_key = sampled ? sf_gumbel_pos_key(a.seq_seed, a.pos0 + static_cast<uint64_t>(d)) : 0ULL;

        if (has_bg) {
            const bool p_ok = (parent >= 0 && (a.vocab_cb == 0u || static_cast<uint32_t>(parent) < a.vocab_cb));
            s_wp[tid]       = p_ok ? (sf_bf16_to_f32(pred_cb[static_cast<uint64_t>(parent) * 256u + tid]) *
                                      hidden_proj[static_cast<uint64_t>(d) * 256u + tid])
                                   : 0.0f;
            sf_lds_barrier();
        }

        for (uint32_t k = wave; k < K; k += 8u) {
            const uint64_t c_off = static_cast<uint64_t>(d) * a.top_k + k;
            const int32_t  tok   = cand_ids[c_off];
            const bool     t_ok  = (tok >= 0 && (a.vocab_cb == 0u || static_cast<uint32_t>(tok) < a.vocab_cb));
            float          edge  = 0.0f;
            if (has_bg && t_ok) {
                const uint16_t* sc   = succ_cb + static_cast<uint64_t>(tok) * 256u;
                float           prod = 0.0f;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t idx = lane + j * 32u;
                    prod               = fmaf(s_wp[idx], sf_bf16_to_f32(sc[idx]), prod);
                }
                edge = sf_wave_sum_f32(prod);
            }
            if (lane == 0u) {
                float raw = cand_base[c_off] + edge;
                if (a.softcap > 0.0f && !sf_is_nan(raw)) {
                    raw = a.softcap * tanhf(raw / a.softcap);
                }
                if (a.ignore_eos != 0u && a.eos_token_id >= 0 && tok == a.eos_token_id) {
                    raw = -INFINITY;
                }
                const float sc = (t_ok && !sf_is_nan(raw))
                                     ? (sampled ? (raw * inv_temp + a.gumbel_scale * sf_gumbel_keyed_f32(pos_key, static_cast<uint32_t>(tok)))
                                                : raw)
                                     : -INFINITY;
                s_scores[k] = sc;
                s_ids[k]    = t_ok ? tok : -1;
            }
        }
        sf_lds_barrier();

        if (tid == 0u) {
            float   best_sc  = -INFINITY;
            int32_t best_tok = -1;
            for (uint32_t k = 0u; k < K; ++k) {
                if (sf_wave2_better(s_scores[k], s_ids[k], best_sc, best_tok)) {
                    best_sc  = s_scores[k];
                    best_tok = s_ids[k];
                }
            }
            if (best_tok < 0) {
                s_stop = 1u;
            } else {
                float sum_exp = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) {
                    if (s_ids[k] >= 0 && !sf_is_nan(s_scores[k])) {
                        sum_exp += expf(s_scores[k] - best_sc);
                    }
                }
                out_ids[d]   = best_tok;
                out_probs[d] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
                *out_k       = d + 1u;
                s_parent     = best_tok;
                if (a.ignore_eos == 0u && a.eos_token_id >= 0 && best_tok == a.eos_token_id) {
                    s_stop = 1u;
                }
            }
        }
        sf_lds_barrier();
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. 1-Barrier 2-Stage Wave32 Top-K Block Selector (standalone kernel for EXL3 2-bit HeadScreen block-max selection)
//    Compile-time unrolled register arrays (designed for PRIV=0, VSP=0, SSP=0; verify via `magneto_isa_audit`);
//    EXACTLY ONE `sf_lds_barrier()`!
//    Grid: (rows), Block: (256)
// ---------------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_df_wave2_block_topk(const float* __restrict__ bmax,
                                                             int32_t* __restrict__ out_list,
                                                             float* __restrict__ out_vals,
                                                             uint32_t nb, uint32_t hot) {
    __shared__ float   s_wv[8][kWave2MaxHot];
    __shared__ int32_t s_wi[8][kWave2MaxHot];

    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    const float*  brow    = bmax + static_cast<uint64_t>(row) * nb;
    int32_t*      oi      = out_list + static_cast<uint64_t>(row) * hot;
    float*        ov      = (out_vals != nullptr) ? (out_vals + static_cast<uint64_t>(row) * hot) : nullptr;
    const uint32_t eff_nb = (nb <= kWave2MaxBlocks) ? nb : kWave2MaxBlocks;

    float   vals[8];
    int32_t ids[8];
    float   bv = -INFINITY;
    int32_t bi = -1;

#pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        const uint32_t idx = tid + c * 256u;
        if (idx < eff_nb) {
            const float   v  = brow[idx];
            const int32_t id = static_cast<int32_t>(idx);
            vals[c]          = v;
            ids[c]           = id;
            if (sf_wave2_better(v, id, bv, bi)) {
                bv = v;
                bi = id;
            }
        } else {
            vals[c] = -INFINITY;
            ids[c]  = -1;
        }
    }

    // Stage 1: per-wave top-`hot` via wave32 shuffles (0 barriers).
    for (uint32_t k = 0u; k < hot; ++k) {
        float   wv = bv;
        int32_t wi = bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float   pv = __shfl_xor(wv, o, 32);
            const int32_t pi = __shfl_xor(wi, o, 32);
            if (sf_wave2_better(pv, pi, wv, wi)) {
                wv = pv;
                wi = pi;
            }
        }
        if (lane == 0u) {
            s_wv[wave][k] = wv;
            s_wi[wave][k] = wi;
        }
        if (bi == wi && wi >= 0) {
            bv = -INFINITY;
            bi = -1;
#pragma unroll
            for (uint32_t c = 0u; c < 8u; ++c) {
                if (ids[c] == wi) {
                    ids[c]  = -1;
                    vals[c] = -INFINITY;
                } else if (sf_wave2_better(vals[c], ids[c], bv, bi)) {
                    bv = vals[c];
                    bi = ids[c];
                }
            }
        }
    }

    // Single LDS barrier across the entire kernel (`g_inv = 0`).
    sf_lds_barrier();

    // Stage 2: Wave 0 reduces all `8 * hot <= 256` candidates across 32 lanes (<= 8 per lane).
    if (wave == 0u) {
        const uint32_t n_cand = 8u * hot;
        float          lv[8];
        int32_t        li[8];
        float          mbv = -INFINITY;
        int32_t        mbi = -1;
#pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
            const uint32_t idx = lane + c * 32u;
            if (idx < n_cand) {
                const uint32_t w  = idx / hot;
                const uint32_t p  = idx - w * hot;
                const float    v  = s_wv[w][p];
                const int32_t  id = s_wi[w][p];
                lv[c]             = v;
                li[c]             = id;
                if (sf_wave2_better(v, id, mbv, mbi)) {
                    mbv = v;
                    mbi = id;
                }
            } else {
                lv[c] = -INFINITY;
                li[c] = -1;
            }
        }
        for (uint32_t k = 0u; k < hot; ++k) {
            float   wv = mbv;
            int32_t wi = mbi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float   pv = __shfl_xor(wv, o, 32);
                const int32_t pi = __shfl_xor(wi, o, 32);
                if (sf_wave2_better(pv, pi, wv, wi)) {
                    wv = pv;
                    wi = pi;
                }
            }
            if (lane == 0u) {
                oi[k] = wi;
                if (ov != nullptr) ov[k] = (wi >= 0) ? wv : -INFINITY;
            }
            if (mbi == wi && wi >= 0) {
                mbv = -INFINITY;
                mbi = -1;
#pragma unroll
                for (uint32_t c = 0u; c < 8u; ++c) {
                    if (li[c] == wi) {
                        li[c] = -1;
                        lv[c] = -INFINITY;
                    } else if (sf_wave2_better(lv[c], li[c], mbv, mbi)) {
                        mbv = lv[c];
                        mbi = li[c];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 5. Chunked 64-Row Draft Head Top-K (`MAGNETO_Q4_DFLASH_TOPK_W2=1`, wired into `Qwen4DFlashDrafter::head_and_top16`):
//    1-barrier wave32 top-K (K <= 16) over arbitrary `vocab_local` using LDS per-wave top-K + convergent `__ballot` skip.
//    Compile-time unrolled Stage-2 registers (designed for PRIV=0, VSP=0, SSP=0; verify via `magneto_isa_audit`);
//    EXACTLY ONE `sf_lds_barrier()`!
//    Grid: (chunk_rows <= 64), Block: (256)
// ---------------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_df_head_topk_w2(const float* __restrict__ logits,
                                                         int32_t* __restrict__ out_ids,
                                                         float* __restrict__ out_vals,
                                                         uint32_t vocab_local, uint32_t top_k,
                                                         int32_t vocab_offset) {
    __shared__ float   s_wv[8][kDraftHeadMaxTopK];
    __shared__ int32_t s_wi[8][kDraftHeadMaxTopK];

    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t K    = (top_k <= kDraftHeadMaxTopK) ? top_k : kDraftHeadMaxTopK;

    if (lane < K) {
        s_wv[wave][lane] = -INFINITY;
        s_wi[wave][lane] = -1;
    }

    const float* lrow = logits + static_cast<uint64_t>(row) * vocab_local;

    auto wave_insert = [&](float v, int32_t id) {
        const bool beats = (id >= 0) && sf_wave2_better(v, id, s_wv[wave][K - 1u], s_wi[wave][K - 1u]);
        uint32_t   mask  = static_cast<uint32_t>(__ballot(beats));
        while (mask != 0u) {
            const uint32_t src = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
            mask &= (mask - 1u);
            const float   cv = __shfl(v, static_cast<int>(src), 32);
            const int32_t ci = __shfl(id, static_cast<int>(src), 32);
            if (lane == 0u && sf_wave2_better(cv, ci, s_wv[wave][K - 1u], s_wi[wave][K - 1u])) {
                uint32_t pos = K - 1u;
                while (pos > 0u && sf_wave2_better(cv, ci, s_wv[wave][pos - 1u], s_wi[wave][pos - 1u])) {
                    s_wv[wave][pos] = s_wv[wave][pos - 1u];
                    s_wi[wave][pos] = s_wi[wave][pos - 1u];
                    --pos;
                }
                s_wv[wave][pos] = cv;
                s_wi[wave][pos] = ci;
            }
        }
    };

    // Vectorized float4 stride across vocab_local with wave-uniform loop bound (all 32 lanes stay convergent).
    const uint32_t n4    = vocab_local >> 2u;
    const float4*  lrow4 = reinterpret_cast<const float4*>(lrow);
    for (uint32_t base4 = wave * 32u; base4 < n4; base4 += 256u) {
        const uint32_t i4  = base4 + lane;
        const bool     ok4 = (i4 < n4);
        const float4   v4  = ok4 ? lrow4[i4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        const int32_t  id0 = ok4 ? static_cast<int32_t>(i4 << 2u) : -1;
        const float    tv  = s_wv[wave][K - 1u];
        const int32_t  ti  = s_wi[wave][K - 1u];
        const bool     any = ok4 && (sf_wave2_better(v4.x, id0 + 0, tv, ti) || sf_wave2_better(v4.y, id0 + 1, tv, ti) ||
                                     sf_wave2_better(v4.z, id0 + 2, tv, ti) || sf_wave2_better(v4.w, id0 + 3, tv, ti));
        if (static_cast<uint32_t>(__ballot(any)) == 0u) continue;
        wave_insert(v4.x, ok4 ? (id0 + 0) : -1);
        wave_insert(v4.y, ok4 ? (id0 + 1) : -1);
        wave_insert(v4.z, ok4 ? (id0 + 2) : -1);
        wave_insert(v4.w, ok4 ? (id0 + 3) : -1);
    }
    if (wave == 0u) {
        const uint32_t tail_idx = (n4 << 2u) + lane;
        const bool     ok       = (tail_idx < vocab_local);
        wave_insert(ok ? lrow[tail_idx] : -INFINITY, ok ? static_cast<int32_t>(tail_idx) : -1);
    }

    // Single LDS barrier across the entire kernel (`g_inv = 0`).
    sf_lds_barrier();

    // Stage 2: Wave 0 reduces `8 * K <= 128` candidates (<= 4 per lane in scalar unrolled registers -> PRIV=0!).
    if (wave == 0u) {
        const uint32_t n_cand = 8u * K;
        float          lv[4];
        int32_t        li[4];
        float          mbv = -INFINITY;
        int32_t        mbi = -1;
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t idx = lane + c * 32u;
            if (idx < n_cand) {
                const uint32_t w  = idx / K;
                const uint32_t p  = idx - w * K;
                const float    v  = s_wv[w][p];
                const int32_t  id = s_wi[w][p];
                lv[c]             = v;
                li[c]             = id;
                if (sf_wave2_better(v, id, mbv, mbi)) {
                    mbv = v;
                    mbi = id;
                }
            } else {
                lv[c] = -INFINITY;
                li[c] = -1;
            }
        }
        int32_t* oi = out_ids + static_cast<uint64_t>(row) * top_k;
        float*   ov = out_vals + static_cast<uint64_t>(row) * top_k;
        for (uint32_t k = 0u; k < K; ++k) {
            float   wv = mbv;
            int32_t wi = mbi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float   pv = __shfl_xor(wv, o, 32);
                const int32_t pi = __shfl_xor(wi, o, 32);
                if (sf_wave2_better(pv, pi, wv, wi)) {
                    wv = pv;
                    wi = pi;
                }
            }
            if (lane == 0u) {
                oi[k] = (wi >= 0) ? (wi + vocab_offset) : -1;
                ov[k] = (wi >= 0) ? wv : -INFINITY;
            }
            if (mbi == wi && wi >= 0) {
                mbv = -INFINITY;
                mbi = -1;
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    if (li[c] == wi) {
                        li[c] = -1;
                        lv[c] = -INFINITY;
                    } else if (sf_wave2_better(lv[c], li[c], mbv, mbi)) {
                        mbv = lv[c];
                        mbi = li[c];
                    }
                }
            }
        }
    }
}

} // namespace

int32_t launch_dflash_slotless_gather_taps(void* hip_stream, const void* d_args, void* out_taps_bf16,
                                           uint32_t rows, uint32_t tap_row_u16) {
    if (rows == 0u || tap_row_u16 == 0u) return 0;
    if (d_args == nullptr || out_taps_bf16 == nullptr || rows > kSlotlessIngestMaxRows) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    const auto* da = static_cast<const DFlashSlotlessIngestArgsDev*>(d_args);
    auto*       ot = static_cast<uint16_t*>(out_taps_bf16);
    if ((tap_row_u16 & 7u) == 0u && (reinterpret_cast<uintptr_t>(out_taps_bf16) & 15u) == 0u) {
        const uint32_t gx = ((tap_row_u16 >> 3u) + 255u) / 256u;
        hipLaunchKernelGGL((k_df_slotless_gather_taps_vec8), dim3(gx, rows, 1u), dim3(256u, 1u, 1u), 0, st,
                           da, ot, rows, tap_row_u16);
    } else {
        const uint32_t gx = (tap_row_u16 + 255u) / 256u;
        hipLaunchKernelGGL((k_df_slotless_gather_taps_scalar), dim3(gx, rows, 1u), dim3(256u, 1u, 1u), 0, st,
                           da, ot, rows, tap_row_u16);
    }
    return static_cast<int32_t>(hipGetLastError());
}

int32_t launch_dflash_slotless_kv_rope_ring_layers(void* hip_stream, const void* kv_in_bf16, uint64_t layer_stride_elems,
                                                   const DFlashSlotlessKNormPtrs& k_norms, uint32_t num_layers,
                                                   uint32_t rows, uint32_t num_kv_heads, uint32_t head_dim,
                                                   uint32_t ring_cap, float eps, float rope_theta, const void* d_args) {
    if (rows == 0u || num_layers == 0u) return 0;
    if (kv_in_bf16 == nullptr || d_args == nullptr || num_layers > kSlotlessIngestMaxLayers ||
        rows > kSlotlessIngestMaxRows || num_kv_heads == 0u || head_dim == 0u || head_dim > 128u ||
        (head_dim % 32u) != 0u || ring_cap == 0u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    DFlashSlotlessKNormPtrs kn{};
    for (uint32_t l = 0u; l < num_layers; ++l) {
        if (k_norms.k_norm[l] == nullptr) return static_cast<int32_t>(hipErrorInvalidValue);
        kn.k_norm[l] = k_norms.k_norm[l];
    }
    hipLaunchKernelGGL((k_df_slotless_kv_rope_ring_layers), dim3(2u * num_kv_heads, rows, num_layers),
                       dim3(head_dim, 1u, 1u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<const uint16_t*>(kv_in_bf16), layer_stride_elems, kn, rows, num_kv_heads,
                       head_dim, ring_cap, eps, rope_theta, static_cast<const DFlashSlotlessIngestArgsDev*>(d_args));
    return static_cast<int32_t>(hipGetLastError());
}

int32_t launch_dflash_cand_select_gumbel_keyed(void* hip_stream, const DFlashKeyedGumbelSelectArgs& a) {
    if (a.K_draft == 0u) return 0;
    if (a.cand_ids == nullptr || a.cand_base == nullptr || a.out_k == nullptr || a.out_ids == nullptr ||
        a.out_probs == nullptr || a.top_k == 0u || a.top_k > 32u) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL((k_df_cand_select_gumbel_keyed), dim3(1u), dim3(256u), 0,
                       static_cast<hipStream_t>(hip_stream), a);
    return static_cast<int32_t>(hipGetLastError());
}

int32_t launch_dflash_wave2_block_topk(void* hip_stream, const void* bmax_f32, void* out_list_i32,
                                       void* out_vals_f32_or_null, uint32_t rows, uint32_t nb, uint32_t hot) {
    if (rows == 0u || hot == 0u) return 0;
    if (bmax_f32 == nullptr || out_list_i32 == nullptr || nb == 0u || nb > kWave2MaxBlocks || hot > kWave2MaxHot) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL((k_df_wave2_block_topk), dim3(rows), dim3(256u), 0, static_cast<hipStream_t>(hip_stream),
                       static_cast<const float*>(bmax_f32), static_cast<int32_t*>(out_list_i32),
                       static_cast<float*>(out_vals_f32_or_null), nb, hot);
    return static_cast<int32_t>(hipGetLastError());
}

int32_t launch_dflash_head_topk_chunked(void* hip_stream, const void* logits_f32, void* out_ids_i32,
                                        void* out_vals_f32, uint32_t rows, uint32_t vocab_local,
                                        uint32_t top_k, int32_t vocab_offset) {
    if (rows == 0u || vocab_local == 0u || top_k == 0u) return 0;
    if (logits_f32 == nullptr || out_ids_i32 == nullptr || out_vals_f32 == nullptr || top_k > kDraftHeadMaxTopK) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    hipStream_t  st = static_cast<hipStream_t>(hip_stream);
    const float* lg = static_cast<const float*>(logits_f32);
    int32_t*     oi = static_cast<int32_t*>(out_ids_i32);
    float*       ov = static_cast<float*>(out_vals_f32);
    for (uint32_t r0 = 0u; r0 < rows; r0 += kDraftHeadChunkRows) {
        const uint32_t cnt = (rows - r0 < kDraftHeadChunkRows) ? (rows - r0) : kDraftHeadChunkRows;
        hipLaunchKernelGGL((k_df_head_topk_w2), dim3(cnt), dim3(256u), 0, st,
                           lg + static_cast<uint64_t>(r0) * vocab_local,
                           oi + static_cast<uint64_t>(r0) * top_k,
                           ov + static_cast<uint64_t>(r0) * top_k,
                           vocab_local, top_k, vocab_offset);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) return static_cast<int32_t>(err);
    }
    return 0;
}

} // namespace magneto::qwen4::k_dflash_subframe
