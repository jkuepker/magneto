// models/nemochonk/kernels/nemochonk_trunk_wmma.hip -- [NC-W5] native FP8 WMMA trunk prefill GEMM (fast-math TU:
// `*_wmma*.hip`, cmake/HipR9700.cmake). Contract: nemochonk_trunk_wmma.hpp.
//
// Block = BM 64 x BN 128, 8 waves. Wave w: n-tile (w & 3) of 32 output columns x m-tile (w >> 2) of 32 activation rows
// = 2 x 2 WMMA subtiles (4 v8f32 accumulators, 2 A + 2 B fragments reused). A = weights, B = activations, so with
// lane l (row r = l & 15, half h = l >> 4):
//   A fragment: w[n_sub + r][16 s + 8 h .. + 8]   B fragment: x[m_sub + r][16 s + 8 h .. + 8]
//   acc[v] = D[n = n_sub + 8 h + v][m = m_sub + r]
// Each lane therefore ends with 8 consecutive n of one row m: one uint4 BF16 store.
//
// K order: every accumulator chains its WMMAs over 16-element K steps s = 0, 1, ... ascending across the whole K.
// x_scale / w_scale are per row, so there is no per-slice rescale: one FP32 chain, scales applied once at the end.
//
// LDS (30 KiB): both operands double-buffered, W [2][128][80 B] + X [2][64][80 B]. The row stride 80 B = 20 dwords is
// 16 B aligned (uint4 staging) and spreads the 32 lanes' 8 B fragment reads evenly (2 per bank). The next slice is
// loaded into registers before the current slice's WMMAs, written to the other stage after them, then ONE barrier.
//
// Masking: rows m >= M, rows n >= N and elements k >= K (K % 64 == 32 tail) are staged as 0x00 (= +0.0 in E4M3FN,
// contributes exactly 0); every lane runs every WMMA, only the stores are masked.

#include "nemochonk_trunk_wmma.hpp"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace magneto::nemochonk {
namespace {

typedef float v8f32 __attribute__((ext_vector_type(8)));
typedef int   v2i32 __attribute__((ext_vector_type(2)));

constexpr uint32_t kBM      = kNcTrunkFp8BlockM;
constexpr uint32_t kBN      = kNcTrunkFp8BlockN;
constexpr uint32_t kBK      = kNcTrunkFp8BlockK;
constexpr uint32_t kThreads = 256u;
constexpr uint32_t kWaves   = kThreads / 32u;
constexpr uint32_t kStride  = kBK + 16u;  // LDS row stride (bytes)
constexpr uint32_t kSteps   = kBK / 16u;  // WMMA K steps per slice

// The fixed 3-loads-per-thread staging map below: threads = 4 chunks x 64 rows.
static_assert(kBM * (kBK / 16u) == kThreads && kBN == 2u * kBM);
static_assert(2u * (kBN + kBM) * kStride <= 32u * 1024u);

__device__ __forceinline__ void nc_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ v8f32 wmma_fp8(v2i32 a, v2i32 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ v2i32 ncw5_frag(const uint8_t* p) {
    return __builtin_bit_cast(v2i32, *reinterpret_cast<const uint2*>(p));
}

// BF16 RNE (NaN -> quiet NaN by an integer test: fast-math TU).
__device__ __forceinline__ uint32_t ncw5_f2bf16(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x0040u;
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

// 16 E4M3FN bytes [k0, k0 + 16) of row `row`; zeros outside [rows, K]. K % 32 == 0, so a chunk is all in or all out.
__device__ __forceinline__ uint4 ncw5_ld_chunk(const uint8_t* __restrict__ base, uint32_t row, uint32_t rows,
                                                uint32_t k0, uint32_t K) {
    if (row < rows && k0 < K) return *reinterpret_cast<const uint4*>(base + uint64_t(row) * K + k0);
    return make_uint4(0u, 0u, 0u, 0u);
}

// out[m][n .. n + 8) = bf16((acc * x_scale[m]) * w_scale[n .. n + 8)) as one uint4; nothing outside [M, N].
__device__ __forceinline__ void ncw5_store8(uint16_t* __restrict__ out, const v8f32 acc, uint32_t m, uint32_t M,
                                            uint32_t n, uint32_t N, float x_scale,
                                            const float* __restrict__ w_scale) {
    if (m >= M || n >= N) return;
    uint32_t h16[8];
#pragma unroll
    for (uint32_t v = 0u; v < 8u; ++v) h16[v] = ncw5_f2bf16((acc[v] * x_scale) * w_scale[n + v]);
    *reinterpret_cast<uint4*>(out + uint64_t(m) * N + n) = make_uint4(
        h16[0] | (h16[1] << 16), h16[2] | (h16[3] << 16), h16[4] | (h16[5] << 16), h16[6] | (h16[7] << 16));
}

__global__ __launch_bounds__(kThreads) void k_nc_trunk_fp8(const uint8_t* __restrict__ x, const float* __restrict__ xs,
                                                           const uint8_t* __restrict__ w, const float* __restrict__ ws,
                                                           uint16_t* __restrict__ out, uint32_t M, uint32_t N,
                                                           uint32_t K, uint32_t m_tiles, uint32_t blocks) {
    __shared__ __attribute__((aligned(16))) uint8_t s_w[2u][kBN * kStride];
    __shared__ __attribute__((aligned(16))) uint8_t s_x[2u][kBM * kStride];

    const uint32_t b = blockIdx.x;
    if (b >= blocks) return;  // padded grid (2048-wave stall avoidance); block-uniform, before any load / barrier

    const uint32_t m0   = (b % m_tiles) * kBM;
    const uint32_t n0   = (b / m_tiles) * kBN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16  = lane & 15u;
    const uint32_t h    = lane >> 4;

    // Staging: thread -> chunk (tid & 3) of weight rows (tid >> 2) and 64 + (tid >> 2), and of activation row (tid >> 2).
    const uint32_t sr  = tid >> 2;
    const uint32_t kc  = 16u * (tid & 3u);
    const uint32_t so0 = sr * kStride + kc;
    const uint32_t so1 = (sr + kBM) * kStride + kc;
    const uint32_t ns  = (K + kBK - 1u) / kBK;

    {
        const uint4 w0 = ncw5_ld_chunk(w, n0 + sr, N, kc, K);
        const uint4 w1 = ncw5_ld_chunk(w, n0 + kBM + sr, N, kc, K);
        const uint4 x0 = ncw5_ld_chunk(x, m0 + sr, M, kc, K);
        *reinterpret_cast<uint4*>(&s_w[0][so0]) = w0;
        *reinterpret_cast<uint4*>(&s_w[0][so1]) = w1;
        *reinterpret_cast<uint4*>(&s_x[0][so0]) = x0;
    }
    nc_lds_barrier();

    // This wave's tile and this lane's fragment rows inside the LDS stages.
    const uint32_t nw  = (wave & 3u) * 32u;  // block-local first column
    const uint32_t mw  = (wave >> 2) * 32u;  // block-local first activation row
    const uint32_t a0o = (nw + l16) * kStride + 8u * h;
    const uint32_t a1o = (nw + 16u + l16) * kStride + 8u * h;
    const uint32_t b0o = (mw + l16) * kStride + 8u * h;
    const uint32_t b1o = (mw + 16u + l16) * kStride + 8u * h;

    const v8f32 z = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32       acc00 = z, acc01 = z, acc10 = z, acc11 = z;  // acc[n subtile][m subtile]

    for (uint32_t sl = 0u; sl < ns; ++sl) {
        const bool     more = (sl + 1u) < ns;  // block-uniform
        const uint32_t kn   = (sl + 1u) * kBK + kc;
        uint4          w0 = make_uint4(0u, 0u, 0u, 0u), w1 = w0, x0 = w0;
        if (more) {  // issue the next slice's global loads ahead of this slice's WMMAs
            w0 = ncw5_ld_chunk(w, n0 + sr, N, kn, K);
            w1 = ncw5_ld_chunk(w, n0 + kBM + sr, N, kn, K);
            x0 = ncw5_ld_chunk(x, m0 + sr, M, kn, K);
        }

        const uint8_t* sw = s_w[sl & 1u];
        const uint8_t* sx = s_x[sl & 1u];
#pragma unroll
        for (uint32_t s = 0u; s < kSteps; ++s) {
            const v2i32 a0 = ncw5_frag(sw + a0o + 16u * s);
            const v2i32 a1 = ncw5_frag(sw + a1o + 16u * s);
            const v2i32 b0 = ncw5_frag(sx + b0o + 16u * s);
            const v2i32 b1 = ncw5_frag(sx + b1o + 16u * s);
            acc00          = wmma_fp8(a0, b0, acc00);
            acc01          = wmma_fp8(a0, b1, acc01);
            acc10          = wmma_fp8(a1, b0, acc10);
            acc11          = wmma_fp8(a1, b1, acc11);
        }

        if (more) {
            const uint32_t st = (sl & 1u) ^ 1u;  // last read in slice sl - 1, i.e. before the previous barrier
            *reinterpret_cast<uint4*>(&s_w[st][so0]) = w0;
            *reinterpret_cast<uint4*>(&s_w[st][so1]) = w1;
            *reinterpret_cast<uint4*>(&s_x[st][so0]) = x0;
            nc_lds_barrier();
        }
    }

    // acc{i}{j}[v] = D[n = n0 + nw + 16 i + 8 h + v][m = m0 + mw + 16 j + l16]. N % 16 == 0: an 8-column group is
    // entirely inside or outside N.
    const uint32_t m_a = m0 + mw + l16, m_b = m_a + 16u;
    const uint32_t c0 = n0 + nw + 8u * h, c1 = c0 + 16u;
    const float    xa = m_a < M ? xs[m_a] : 0.0f;
    const float    xb = m_b < M ? xs[m_b] : 0.0f;

    ncw5_store8(out, acc00, m_a, M, c0, N, xa, ws);
    ncw5_store8(out, acc01, m_b, M, c0, N, xb, ws);
    ncw5_store8(out, acc10, m_a, M, c1, N, xa, ws);
    ncw5_store8(out, acc11, m_b, M, c1, N, xb, ws);
}

// ---------------------------------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------------------------------
Status ncw5_hip(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

Status ncw5_bad(const char* fn, const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + msg);
}

bool ncw5_aligned(const DeviceView& v, uintptr_t a) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & (a - 1u)) == 0u; }

bool ncw5_holds(const DeviceView& v, uint64_t bytes) { return v.valid() && v.size >= bytes; }

// gfx1201 2048-wave dispatch stall (ROCm/TheRock#8634): bump the 1-D grid out of `2048 k +- 64` total waves (surplus
// blocks early-exit). With 8 waves per block the window is at most 17 blocks wide.
uint32_t ncw5_avoid_2048(uint32_t gx) {
    for (;;) {
        const uint64_t total = uint64_t(gx) * kWaves;
        if (total < 1984u) return gx;
        const uint64_t rem = total & 2047u;
        if (rem > 64u && rem < 1984u) return gx;
        ++gx;
    }
}

constexpr uint64_t kMaxBlocks = 0x7FFFFFFFull - 4096u;
constexpr uint32_t kMaxDim    = 1u << 30;  // keeps the kernel's 32-bit row / column / k arithmetic exact

std::atomic<int> g_nc_trunk_fp8_w5_override{-1};

} // namespace

bool nc_trunk_fp8_w5_enabled() noexcept {
    const int ov = g_nc_trunk_fp8_w5_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_NC_TRUNK_FP8_W5");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return on;
}

void nc_set_trunk_fp8_w5_override_for_test(int mode) noexcept {
    g_nc_trunk_fp8_w5_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

Status launch_nc_trunk_fp8_wmma(HipStream& stream, DeviceView x_fp8, DeviceView x_scale_f32, DeviceView w_fp8,
                                DeviceView w_scale_f32, DeviceView out_bf16, uint32_t M, uint32_t N, uint32_t K) {
    constexpr const char* fn = "launch_nc_trunk_fp8_wmma";
    if (M == 0u || N == 0u || K == 0u) return Status::Ok();
    if (!nc_trunk_fp8_wmma_supported(M, N, K)) return ncw5_bad(fn, "N % 16 == 0 and K % 32 == 0 required");
    if (M > kMaxDim || N > kMaxDim || K > kMaxDim) return ncw5_bad(fn, "dimension too large");
    const uint64_t m = M, n = N, k = K;
    if (!ncw5_holds(x_fp8, m * k) || !ncw5_holds(x_scale_f32, m * 4u) || !ncw5_holds(w_fp8, n * k) ||
        !ncw5_holds(w_scale_f32, n * 4u) || !ncw5_holds(out_bf16, m * n * 2u)) {
        return ncw5_bad(fn, "views too small");
    }
    if (!ncw5_aligned(x_fp8, 16u) || !ncw5_aligned(w_fp8, 16u) || !ncw5_aligned(out_bf16, 16u) ||
        !ncw5_aligned(x_scale_f32, 4u) || !ncw5_aligned(w_scale_f32, 4u)) {
        return ncw5_bad(fn, "alignment (x / w / out 16 B, scales 4 B) required");
    }
    const uint32_t m_tiles = (M + kBM - 1u) / kBM;
    const uint32_t n_tiles = (N + kBN - 1u) / kBN;
    const uint64_t blocks  = uint64_t(m_tiles) * n_tiles;
    if (blocks > kMaxBlocks) return ncw5_bad(fn, "grid too large");

    const uint32_t gx = ncw5_avoid_2048(static_cast<uint32_t>(blocks));
    hipLaunchKernelGGL(k_nc_trunk_fp8, dim3(gx), dim3(kThreads), 0,
                       static_cast<hipStream_t>(stream.native_handle()), static_cast<const uint8_t*>(x_fp8.dev_ptr),
                       static_cast<const float*>(x_scale_f32.dev_ptr), static_cast<const uint8_t*>(w_fp8.dev_ptr),
                       static_cast<const float*>(w_scale_f32.dev_ptr), static_cast<uint16_t*>(out_bf16.dev_ptr), M, N,
                       K, m_tiles, static_cast<uint32_t>(blocks));
    return ncw5_hip(hipGetLastError(), fn);
}

} // namespace magneto::nemochonk
