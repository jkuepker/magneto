// models/nemochonk/kernels/nemochonk_trunk_w6_wmma.hip -- [NC-W6] native FP8 WMMA trunk prefill GEMM (fast-math TU:
// `*_wmma*.hip`, cmake/HipR9700.cmake). Contract: nemochonk_trunk_w6_wmma.hpp.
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
// LDS (24 KiB): both operands double-buffered, W [2][128][64 B] + X [2][64][64 B]. Inside a 64 B row the four 16 B
// chunks are stored XOR-swizzled: logical chunk c of row r sits at slot c ^ ((r >> 1) & 3). With a 16-dword row stride
// an unswizzled layout would put all 16 fragment rows of one K step into the same 4 of 32 banks per row parity; the
// swizzle spreads the 32 lanes' 8 B reads to 2 per bank (the minimum for 256 B per instruction). Every swizzle uses
// only (r >> 1) & 3, and all block-local tile origins are multiples of 32, so a lane applies ONE swizzle value to all
// of its A and B rows.
//
// The next slice is loaded into registers before the current slice's WMMAs, written to the other stage after them, then
// ONE barrier.
//
// Masking: rows m >= M, rows n >= N and elements k >= K (K % 64 == 32 tail) are staged as 0x00 (= +0.0 in E4M3FN,
// contributes exactly 0); every lane runs every WMMA, only the stores are masked.

#include "nemochonk_trunk_w6_wmma.hpp"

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

constexpr uint32_t kBM      = kNcTrunkFp8W6BlockM;
constexpr uint32_t kBN      = kNcTrunkFp8W6BlockN;
constexpr uint32_t kBK      = kNcTrunkFp8W6BlockK;
constexpr uint32_t kSM      = kNcTrunkFp8W6SuperM;
constexpr uint32_t kSN      = kNcTrunkFp8W6SuperN;
constexpr uint32_t kThreads = 256u;
constexpr uint32_t kWaves   = kThreads / 32u;
constexpr uint32_t kStride  = kBK;         // LDS row stride (bytes)
constexpr uint32_t kSteps   = kBK / 16u;   // WMMA K steps per slice (= 16 B chunks per row)

// The fixed 3-loads-per-thread staging map below: threads = 4 chunks x 64 rows.
static_assert(kBM * kSteps == kThreads && kBN == 2u * kBM && kSteps == 4u);
static_assert(2u * (kBN + kBM) * kStride == 24u * 1024u);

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

__device__ __forceinline__ v2i32 ncw6_frag(const uint8_t* p) {
    return __builtin_bit_cast(v2i32, *reinterpret_cast<const uint2*>(p));
}

// Swizzle value of an LDS row (see the header comment).
__device__ __forceinline__ uint32_t ncw6_swz(uint32_t row) { return (row >> 1) & 3u; }

// BF16 RNE (NaN -> quiet NaN by an integer test: fast-math TU).
__device__ __forceinline__ uint32_t ncw6_f2bf16(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x0040u;
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

// 16 E4M3FN bytes [k0, k0 + 16) of row `row`; zeros outside [rows, K]. K % 32 == 0, so a chunk is all in or all out.
__device__ __forceinline__ uint4 ncw6_ld_chunk(const uint8_t* __restrict__ base, uint32_t row, uint32_t rows,
                                               uint32_t k0, uint32_t K) {
    if (row < rows && k0 < K) return *reinterpret_cast<const uint4*>(base + uint64_t(row) * K + k0);
    return make_uint4(0u, 0u, 0u, 0u);
}

// out[m][n .. n + 8) = bf16((acc * x_scale[m]) * w_scale[n .. n + 8)) as one uint4; nothing outside [M, N].
__device__ __forceinline__ void ncw6_store8(uint16_t* __restrict__ out, const v8f32 acc, uint32_t m, uint32_t M,
                                            uint32_t n, uint32_t N, float x_scale,
                                            const float* __restrict__ w_scale) {
    if (m >= M || n >= N) return;
    uint32_t h16[8];
#pragma unroll
    for (uint32_t v = 0u; v < 8u; ++v) h16[v] = ncw6_f2bf16((acc[v] * x_scale) * w_scale[n + v]);
    *reinterpret_cast<uint4*>(out + uint64_t(m) * N + n) = make_uint4(
        h16[0] | (h16[1] << 16), h16[2] | (h16[3] << 16), h16[4] | (h16[5] << 16), h16[6] | (h16[7] << 16));
}

// Linear block id -> (m tile, n tile): a bijection on [0, m_tiles * n_tiles) that walks SM x SN super-tiles (clipped at
// the edges), m fastest inside a super-tile, super-tiles m fastest inside a band of SN n tiles.
__device__ __forceinline__ void ncw6_block_coords(uint32_t b, uint32_t m_tiles, uint32_t n_tiles, uint32_t& mt,
                                                  uint32_t& nt) {
    const uint32_t band   = b / (m_tiles * kSN);
    const uint32_t width  = min(kSN, n_tiles - band * kSN);
    const uint32_t inband = b - band * (m_tiles * kSN);
    const uint32_t sup    = inband / (kSM * width);
    const uint32_t height = min(kSM, m_tiles - sup * kSM);
    const uint32_t rem    = inband - sup * (kSM * width);
    mt                    = sup * kSM + rem % height;
    nt                    = band * kSN + rem / height;
}

__global__ __launch_bounds__(kThreads) void k_nc_trunk_fp8_w6(const uint8_t* __restrict__ x,
                                                              const float* __restrict__ xs,
                                                              const uint8_t* __restrict__ w,
                                                              const float* __restrict__ ws,
                                                              uint16_t* __restrict__ out, uint32_t M, uint32_t N,
                                                              uint32_t K, uint32_t m_tiles, uint32_t n_tiles) {
    __shared__ __attribute__((aligned(16))) uint8_t s_w[2u][kBN * kStride];
    __shared__ __attribute__((aligned(16))) uint8_t s_x[2u][kBM * kStride];

    const uint32_t b = blockIdx.x;
    if (b >= m_tiles * n_tiles) return;  // padded grid (2048-wave stall avoidance); block-uniform, before any barrier

    uint32_t mt, nt;
    ncw6_block_coords(b, m_tiles, n_tiles, mt, nt);
    const uint32_t m0   = mt * kBM;
    const uint32_t n0   = nt * kBN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16  = lane & 15u;
    const uint32_t h    = lane >> 4;

    // Staging: thread -> chunk (tid & 3) of weight rows (tid >> 2) and 64 + (tid >> 2), and of activation row
    // (tid >> 2). Both weight rows have the same swizzle value (they differ by 64).
    const uint32_t sr  = tid >> 2;
    const uint32_t kc  = 16u * (tid & 3u);
    const uint32_t so  = 16u * ((tid & 3u) ^ ncw6_swz(sr));
    const uint32_t so0 = sr * kStride + so;
    const uint32_t so1 = (sr + kBM) * kStride + so;
    const uint32_t ns  = (K + kBK - 1u) / kBK;

    {
        const uint4 w0 = ncw6_ld_chunk(w, n0 + sr, N, kc, K);
        const uint4 w1 = ncw6_ld_chunk(w, n0 + kBM + sr, N, kc, K);
        const uint4 x0 = ncw6_ld_chunk(x, m0 + sr, M, kc, K);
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
    // nw, mw and the second subtile offset 16 are all multiples of 8: one swizzle value per lane for all four rows.
    const uint32_t swz = ncw6_swz(l16);

    const v8f32 z = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32       acc00 = z, acc01 = z, acc10 = z, acc11 = z;  // acc[n subtile][m subtile]

    for (uint32_t sl = 0u; sl < ns; ++sl) {
        const bool     more = (sl + 1u) < ns;  // block-uniform
        const uint32_t kn   = (sl + 1u) * kBK + kc;
        uint4          w0 = make_uint4(0u, 0u, 0u, 0u), w1 = w0, x0 = w0;
        if (more) {  // issue the next slice's global loads ahead of this slice's WMMAs
            w0 = ncw6_ld_chunk(w, n0 + sr, N, kn, K);
            w1 = ncw6_ld_chunk(w, n0 + kBM + sr, N, kn, K);
            x0 = ncw6_ld_chunk(x, m0 + sr, M, kn, K);
        }

        const uint8_t* sw = s_w[sl & 1u];
        const uint8_t* sx = s_x[sl & 1u];
#pragma unroll
        for (uint32_t s = 0u; s < kSteps; ++s) {
            const uint32_t co = 16u * (s ^ swz);  // slot of logical chunk s
            const v2i32    a0 = ncw6_frag(sw + a0o + co);
            const v2i32    a1 = ncw6_frag(sw + a1o + co);
            const v2i32    b0 = ncw6_frag(sx + b0o + co);
            const v2i32    b1 = ncw6_frag(sx + b1o + co);
            acc00             = wmma_fp8(a0, b0, acc00);
            acc01             = wmma_fp8(a0, b1, acc01);
            acc10             = wmma_fp8(a1, b0, acc10);
            acc11             = wmma_fp8(a1, b1, acc11);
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

    ncw6_store8(out, acc00, m_a, M, c0, N, xa, ws);
    ncw6_store8(out, acc01, m_b, M, c0, N, xb, ws);
    ncw6_store8(out, acc10, m_a, M, c1, N, xa, ws);
    ncw6_store8(out, acc11, m_b, M, c1, N, xb, ws);
}

// =====================================================================================================================
// [NC-W10] BM=128 x BN=128 x BK=64 double-buffered FP8 WMMA trunk GEMM (8 waves = 256 threads, 32 KiB LDS -> 2 WGs/CU).
// Wave w owns 64 M-rows (4 subtiles) x 32 N-cols (2 subtiles) = 8 accumulators (64 VGPRs); 6 LDS loads per 8 WMMAs
// (vs 4 per 4 in W6) and 2x fewer global/L2 passes over W. Exact same ascending 16-K WMMA chain & epilogue -> 0-bit
// identical to k_nc_trunk_fp8_w6.
// =====================================================================================================================
constexpr uint32_t kW10BM = 128u;
constexpr uint32_t kW10BN = 128u;
static_assert(2u * (kW10BN + kW10BM) * kStride == 32u * 1024u);

__global__ __launch_bounds__(kThreads, 2) void k_nc_trunk_fp8_w10(const uint8_t* __restrict__ x,
                                                                  const float* __restrict__ xs,
                                                                  const uint8_t* __restrict__ w,
                                                                  const float* __restrict__ ws,
                                                                  uint16_t* __restrict__ out, uint32_t M, uint32_t N,
                                                                  uint32_t K, uint32_t m_tiles, uint32_t n_tiles) {
    __shared__ __attribute__((aligned(16))) uint8_t s_w[2u][kW10BN * kStride];
    __shared__ __attribute__((aligned(16))) uint8_t s_x[2u][kW10BM * kStride];

    const uint32_t b = blockIdx.x;
    if (b >= m_tiles * n_tiles) return;  // block-uniform stall-avoidance padding, before any barrier

    uint32_t mt, nt;
    ncw6_block_coords(b, m_tiles, n_tiles, mt, nt);
    const uint32_t m0   = mt * kW10BM;
    const uint32_t n0   = nt * kW10BN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16  = lane & 15u;
    const uint32_t h    = lane >> 4;

    // Staging: 256 threads = 64 rows x 4 chunks; each thread loads 2 W rows + 2 X rows (offset by 64, same swizzle).
    const uint32_t sr  = tid >> 2;
    const uint32_t kc  = 16u * (tid & 3u);
    const uint32_t so  = 16u * ((tid & 3u) ^ ncw6_swz(sr));
    const uint32_t so0 = sr * kStride + so;
    const uint32_t so1 = (sr + 64u) * kStride + so;
    const uint32_t ns  = (K + kBK - 1u) / kBK;

    {
        const uint4 w0 = ncw6_ld_chunk(w, n0 + sr, N, kc, K);
        const uint4 w1 = ncw6_ld_chunk(w, n0 + 64u + sr, N, kc, K);
        const uint4 x0 = ncw6_ld_chunk(x, m0 + sr, M, kc, K);
        const uint4 x1 = ncw6_ld_chunk(x, m0 + 64u + sr, M, kc, K);
        *reinterpret_cast<uint4*>(&s_w[0][so0]) = w0;
        *reinterpret_cast<uint4*>(&s_w[0][so1]) = w1;
        *reinterpret_cast<uint4*>(&s_x[0][so0]) = x0;
        *reinterpret_cast<uint4*>(&s_x[0][so1]) = x1;
    }
    nc_lds_barrier();

    const uint32_t nw  = (wave & 3u) * 32u;
    const uint32_t mw  = (wave >> 2) * 64u;
    const uint32_t a0o = (nw + l16) * kStride + 8u * h;
    const uint32_t a1o = (nw + 16u + l16) * kStride + 8u * h;
    const uint32_t b0o = (mw + l16) * kStride + 8u * h;
    const uint32_t b1o = (mw + 16u + l16) * kStride + 8u * h;
    const uint32_t b2o = (mw + 32u + l16) * kStride + 8u * h;
    const uint32_t b3o = (mw + 48u + l16) * kStride + 8u * h;
    const uint32_t swz = ncw6_swz(l16);

    const v8f32 z     = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32       acc00 = z, acc01 = z, acc02 = z, acc03 = z;
    v8f32       acc10 = z, acc11 = z, acc12 = z, acc13 = z;

    for (uint32_t sl = 0u; sl < ns; ++sl) {
        const bool     more = (sl + 1u) < ns;
        const uint32_t kn   = (sl + 1u) * kBK + kc;
        uint4          w0 = make_uint4(0u, 0u, 0u, 0u), w1 = w0, x0 = w0, x1 = w0;
        if (more) {
            w0 = ncw6_ld_chunk(w, n0 + sr, N, kn, K);
            w1 = ncw6_ld_chunk(w, n0 + 64u + sr, N, kn, K);
            x0 = ncw6_ld_chunk(x, m0 + sr, M, kn, K);
            x1 = ncw6_ld_chunk(x, m0 + 64u + sr, M, kn, K);
        }

        const uint8_t* sw = s_w[sl & 1u];
        const uint8_t* sx = s_x[sl & 1u];
#pragma unroll
        for (uint32_t s = 0u; s < kSteps; ++s) {
            const uint32_t co = 16u * (s ^ swz);
            const v2i32    a0 = ncw6_frag(sw + a0o + co);
            const v2i32    a1 = ncw6_frag(sw + a1o + co);
            const v2i32    b0 = ncw6_frag(sx + b0o + co);
            const v2i32    b1 = ncw6_frag(sx + b1o + co);
            acc00             = wmma_fp8(a0, b0, acc00);
            acc01             = wmma_fp8(a0, b1, acc01);
            acc10             = wmma_fp8(a1, b0, acc10);
            acc11             = wmma_fp8(a1, b1, acc11);
            const v2i32 b2    = ncw6_frag(sx + b2o + co);
            const v2i32 b3    = ncw6_frag(sx + b3o + co);
            acc02             = wmma_fp8(a0, b2, acc02);
            acc03             = wmma_fp8(a0, b3, acc03);
            acc12             = wmma_fp8(a1, b2, acc12);
            acc13             = wmma_fp8(a1, b3, acc13);
        }

        if (more) {
            const uint32_t st                        = (sl & 1u) ^ 1u;
            *reinterpret_cast<uint4*>(&s_w[st][so0]) = w0;
            *reinterpret_cast<uint4*>(&s_w[st][so1]) = w1;
            *reinterpret_cast<uint4*>(&s_x[st][so0]) = x0;
            *reinterpret_cast<uint4*>(&s_x[st][so1]) = x1;
            nc_lds_barrier();
        }
    }

    const uint32_t m_a = m0 + mw + l16, m_b = m_a + 16u, m_c = m_a + 32u, m_d = m_a + 48u;
    const uint32_t c0  = n0 + nw + 8u * h, c1 = c0 + 16u;
    const float    xa  = m_a < M ? xs[m_a] : 0.0f;
    const float    xb  = m_b < M ? xs[m_b] : 0.0f;
    const float    xc  = m_c < M ? xs[m_c] : 0.0f;
    const float    xd  = m_d < M ? xs[m_d] : 0.0f;

    ncw6_store8(out, acc00, m_a, M, c0, N, xa, ws);
    ncw6_store8(out, acc01, m_b, M, c0, N, xb, ws);
    ncw6_store8(out, acc02, m_c, M, c0, N, xc, ws);
    ncw6_store8(out, acc03, m_d, M, c0, N, xd, ws);
    ncw6_store8(out, acc10, m_a, M, c1, N, xa, ws);
    ncw6_store8(out, acc11, m_b, M, c1, N, xb, ws);
    ncw6_store8(out, acc12, m_c, M, c1, N, xc, ws);
    ncw6_store8(out, acc13, m_d, M, c1, N, xd, ws);
}

// ---------------------------------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------------------------------
Status ncw6_hip(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

Status ncw6_bad(const char* fn, const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + msg);
}

bool ncw6_aligned(const DeviceView& v, uintptr_t a) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & (a - 1u)) == 0u; }

bool ncw6_holds(const DeviceView& v, uint64_t bytes) { return v.valid() && v.size >= bytes; }

// gfx1201 2048-wave dispatch stall (ROCm/TheRock#8634): bump the 1-D grid out of `2048 k +- 64` total waves (surplus
// blocks early-exit). With 8 waves per block the window is at most 17 blocks wide.
uint32_t ncw6_avoid_2048(uint32_t gx) {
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

std::atomic<int> g_nc_trunk_fp8_w6_override{-1};
std::atomic<int> g_nc_w10_trunk_opt_override{-1};

} // namespace

bool nc_trunk_fp8_w6_enabled() noexcept {
    const int ov = g_nc_trunk_fp8_w6_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_NC_TRUNK_FP8_W6");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return on;
}

void nc_set_trunk_fp8_w6_override_for_test(int mode) noexcept {
    g_nc_trunk_fp8_w6_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool nc_w10_trunk_opt_enabled() noexcept {
    const int ov = g_nc_w10_trunk_opt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("MAGNETO_NO_NC_W10_TRUNK_OPT");
        return !(e != nullptr && (std::string_view(e) == "1" || std::string_view(e) == "true" ||
                                  std::string_view(e) == "on"));
    }();
    return on;
}

void nc_set_w10_trunk_opt_override_for_test(int mode) noexcept {
    g_nc_w10_trunk_opt_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

Status launch_nc_trunk_fp8_wmma_w6(HipStream& stream, DeviceView x_fp8, DeviceView x_scale_f32, DeviceView w_fp8,
                                   DeviceView w_scale_f32, DeviceView out_bf16, uint32_t M, uint32_t N, uint32_t K) {
    constexpr const char* fn = "launch_nc_trunk_fp8_wmma_w6";
    if (M == 0u || N == 0u || K == 0u) return Status::Ok();
    if (!nc_trunk_fp8_wmma_w6_supported(M, N, K)) return ncw6_bad(fn, "N % 16 == 0 and K % 32 == 0 required");
    if (M > kMaxDim || N > kMaxDim || K > kMaxDim) return ncw6_bad(fn, "dimension too large");
    const uint64_t m = M, n = N, k = K;
    if (!ncw6_holds(x_fp8, m * k) || !ncw6_holds(x_scale_f32, m * 4u) || !ncw6_holds(w_fp8, n * k) ||
        !ncw6_holds(w_scale_f32, n * 4u) || !ncw6_holds(out_bf16, m * n * 2u)) {
        return ncw6_bad(fn, "views too small");
    }
    if (!ncw6_aligned(x_fp8, 16u) || !ncw6_aligned(w_fp8, 16u) || !ncw6_aligned(out_bf16, 16u) ||
        !ncw6_aligned(x_scale_f32, 4u) || !ncw6_aligned(w_scale_f32, 4u)) {
        return ncw6_bad(fn, "alignment (x / w / out 16 B, scales 4 B) required");
    }
    const uint32_t w10_mt  = (M + kW10BM - 1u) / kW10BM;
    const uint32_t w10_nt  = (N + kW10BN - 1u) / kW10BN;
    const uint64_t w10_blk = uint64_t(w10_mt) * w10_nt;
    if (nc_w10_trunk_opt_enabled() && M >= kW10BM && w10_blk >= 64u && w10_blk <= kMaxBlocks) {
        const uint32_t gx = ncw6_avoid_2048(static_cast<uint32_t>(w10_blk));
        hipLaunchKernelGGL(k_nc_trunk_fp8_w10, dim3(gx), dim3(kThreads), 0,
                           static_cast<hipStream_t>(stream.native_handle()), static_cast<const uint8_t*>(x_fp8.dev_ptr),
                           static_cast<const float*>(x_scale_f32.dev_ptr), static_cast<const uint8_t*>(w_fp8.dev_ptr),
                           static_cast<const float*>(w_scale_f32.dev_ptr), static_cast<uint16_t*>(out_bf16.dev_ptr), M,
                           N, K, w10_mt, w10_nt);
        return ncw6_hip(hipGetLastError(), fn);
    }

    const uint32_t m_tiles = (M + kBM - 1u) / kBM;
    const uint32_t n_tiles = (N + kBN - 1u) / kBN;
    const uint64_t blocks  = uint64_t(m_tiles) * n_tiles;
    if (blocks > kMaxBlocks) return ncw6_bad(fn, "grid too large");

    const uint32_t gx = ncw6_avoid_2048(static_cast<uint32_t>(blocks));
    hipLaunchKernelGGL(k_nc_trunk_fp8_w6, dim3(gx), dim3(kThreads), 0,
                       static_cast<hipStream_t>(stream.native_handle()), static_cast<const uint8_t*>(x_fp8.dev_ptr),
                       static_cast<const float*>(x_scale_f32.dev_ptr), static_cast<const uint8_t*>(w_fp8.dev_ptr),
                       static_cast<const float*>(w_scale_f32.dev_ptr), static_cast<uint16_t*>(out_bf16.dev_ptr), M, N,
                       K, m_tiles, n_tiles);
    return ncw6_hip(hipGetLastError(), fn);
}

} // namespace magneto::nemochonk
