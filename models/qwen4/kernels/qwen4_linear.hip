// models/qwen4/kernels/qwen4_linear.hip — fused multi-output BF16 input projections (gfx1201 wave32, IEEE-strict).
//
// `launch_q4_multi_linear_bf16`: ONE launch computes up to 4 projections y_i = x @ w_i^T that share the same
// BF16 activation x [T, K]. Every output element uses EXACTLY the `dense_gemv_bf16_p12_kernel` recipe:
// 2 output rows per wave32, 4 waves / 128 threads per block, MB in {1, 4, 8, 16} token rows per block, lane l
// accumulates 8-wide K chunks c = l, l+32, ... (bf_dot8_decoded, fma chain) and the lane partials are combined
// by wave32_sum. Hence the result is bit-identical to `launch_dense_gemv_bf16` for every T (rows_exact: row t
// of a T-row launch == the same row alone) -- verified by test_multi_linear. Zero private arrays (PRIV=0).

#include "qwen4_kernels.hpp"

#include "common.cuh"
#include "exl3_device.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace magneto::qwen4 {
namespace {

using kernels::bf_dot8_f4;
using kernels::bf_load8;
using kernels::bf_unpack8_f4;
using kernels::f2bf_rne;
using kernels::kWaveSize;
using kernels::wave32_sum;

constexpr uint32_t kMlMaxSeg = 4u;

struct MlParams {
    const uint16_t* w[kMlMaxSeg];
    void*           y[kMlMaxSeg];
    uint32_t        n[kMlMaxSeg];
    uint32_t        pair_end[kMlMaxSeg];  // exclusive prefix sum of ceil(n_i / 2) over segments
    uint32_t        nseg;
    uint32_t        T;
    uint32_t        K;
    uint32_t        flags;  // bit0: x 16-B aligned; bit (1 + i): w_i 16-B aligned
};

template <int MB, typename OutT>
__global__ __launch_bounds__(128) void k_q4_multi_linear(const uint16_t* __restrict__ X, MlParams p) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t pair = blockIdx.x * 4u + sg;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);
    if (pair >= p.pair_end[kMlMaxSeg - 1u] || m0 >= p.T) return;
    const uint32_t m_valid = (p.T - m0 < static_cast<uint32_t>(MB)) ? (p.T - m0) : static_cast<uint32_t>(MB);

    // Segment select (constant-bound unrolled walk: no dynamic kernarg indexing).
    const uint16_t* wseg   = p.w[0];
    OutT*           yseg   = static_cast<OutT*>(p.y[0]);
    uint32_t        nseg_n = p.n[0];
    uint32_t        base   = 0u;
    bool            w_a16  = (p.flags & 2u) != 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < kMlMaxSeg; ++i) {
        if (pair >= p.pair_end[i - 1u]) {
            wseg   = p.w[i];
            yseg   = static_cast<OutT*>(p.y[i]);
            nseg_n = p.n[i];
            base   = p.pair_end[i - 1u];
            w_a16  = (p.flags & (2u << i)) != 0u;
        }
    }
    const uint32_t row0  = (pair - base) * 2u;
    const bool     x_a16 = (p.flags & 1u) != 0u;
    const uint32_t K     = p.K;
    const uint32_t k8    = K >> 3;

    const uint16_t* wr[2];
    #pragma unroll
    for (uint32_t q = 0u; q < 2u; ++q) {
        const uint32_t lr = (row0 + q < nseg_n) ? (row0 + q) : (nseg_n - 1u);
        wr[q] = wseg + static_cast<uint64_t>(lr) * K;
    }

    float acc[2][MB];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        #pragma unroll
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }

    const uint16_t* Xb = X + static_cast<uint64_t>(m0) * K;
    if constexpr (MB == 1) {
        if (lane < k8) {
            if (x_a16 && w_a16) {
                const uint4* __restrict__ w4_0 = reinterpret_cast<const uint4*>(wr[0]);
                const uint4* __restrict__ w4_1 = reinterpret_cast<const uint4*>(wr[1]);
                const uint4* __restrict__ x4   = reinterpret_cast<const uint4*>(Xb);
                uint4 wv0 = w4_0[lane];
                uint4 wv1 = w4_1[lane];
                uint4 xv  = x4[lane];
                for (uint32_t c = lane; c + kWaveSize < k8; c += kWaveSize) {
                    const uint32_t cn    = c + kWaveSize;
                    const uint4    wv0_n = w4_0[cn];
                    const uint4    wv1_n = w4_1[cn];
                    const uint4    xv_n  = x4[cn];
                    float4 x0, x1, w0, w1;
                    bf_unpack8_f4(xv, x0, x1);
                    bf_unpack8_f4(wv0, w0, w1);
                    acc[0][0] += bf_dot8_f4(w0, w1, x0, x1);
                    bf_unpack8_f4(wv1, w0, w1);
                    acc[1][0] += bf_dot8_f4(w0, w1, x0, x1);
                    wv0 = wv0_n;
                    wv1 = wv1_n;
                    xv  = xv_n;
                }
                float4 x0, x1, w0, w1;
                bf_unpack8_f4(xv, x0, x1);
                bf_unpack8_f4(wv0, w0, w1);
                acc[0][0] += bf_dot8_f4(w0, w1, x0, x1);
                bf_unpack8_f4(wv1, w0, w1);
                acc[1][0] += bf_dot8_f4(w0, w1, x0, x1);
            } else {
                uint4 wv0 = bf_load8(wr[0] + static_cast<uint64_t>(lane) * 8ULL, w_a16);
                uint4 wv1 = bf_load8(wr[1] + static_cast<uint64_t>(lane) * 8ULL, w_a16);
                uint4 xv  = bf_load8(Xb + static_cast<uint64_t>(lane) * 8ULL, x_a16);
                for (uint32_t c = lane; c + kWaveSize < k8; c += kWaveSize) {
                    const uint32_t cn    = c + kWaveSize;
                    const uint4    wv0_n = bf_load8(wr[0] + static_cast<uint64_t>(cn) * 8ULL, w_a16);
                    const uint4    wv1_n = bf_load8(wr[1] + static_cast<uint64_t>(cn) * 8ULL, w_a16);
                    const uint4    xv_n  = bf_load8(Xb + static_cast<uint64_t>(cn) * 8ULL, x_a16);
                    float4 x0, x1, w0, w1;
                    bf_unpack8_f4(xv, x0, x1);
                    bf_unpack8_f4(wv0, w0, w1);
                    acc[0][0] += bf_dot8_f4(w0, w1, x0, x1);
                    bf_unpack8_f4(wv1, w0, w1);
                    acc[1][0] += bf_dot8_f4(w0, w1, x0, x1);
                    wv0 = wv0_n;
                    wv1 = wv1_n;
                    xv  = xv_n;
                }
                float4 x0, x1, w0, w1;
                bf_unpack8_f4(xv, x0, x1);
                bf_unpack8_f4(wv0, w0, w1);
                acc[0][0] += bf_dot8_f4(w0, w1, x0, x1);
                bf_unpack8_f4(wv1, w0, w1);
                acc[1][0] += bf_dot8_f4(w0, w1, x0, x1);
            }
        }
    } else if (x_a16 && w_a16) {
        const uint4* __restrict__ w4_0 = reinterpret_cast<const uint4*>(wr[0]);
        const uint4* __restrict__ w4_1 = reinterpret_cast<const uint4*>(wr[1]);
        for (uint32_t c = lane; c < k8; c += kWaveSize) {
            float4 w0[2], w1[2];
            bf_unpack8_f4(w4_0[c], w0[0], w1[0]);
            bf_unpack8_f4(w4_1[c], w0[1], w1[1]);
            #pragma unroll
            for (int m = 0; m < MB; ++m) {
                if (static_cast<uint32_t>(m) < m_valid) {
                    const uint4 xv = reinterpret_cast<const uint4*>(Xb + static_cast<uint64_t>(m) * K)[c];
                    float4 x0, x1;
                    bf_unpack8_f4(xv, x0, x1);
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) acc[q][m] += bf_dot8_f4(w0[q], w1[q], x0, x1);
                }
            }
        }
    } else {
        for (uint32_t c = lane; c < k8; c += kWaveSize) {
            float4 w0[2], w1[2];
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint4 wv = bf_load8(wr[q] + static_cast<uint64_t>(c) * 8ULL, w_a16);
                bf_unpack8_f4(wv, w0[q], w1[q]);
            }
            #pragma unroll
            for (int m = 0; m < MB; ++m) {
                if (static_cast<uint32_t>(m) < m_valid) {
                    const uint4 xv = bf_load8(Xb + static_cast<uint64_t>(m) * K + static_cast<uint64_t>(c) * 8ULL, x_a16);
                    float4 x0, x1;
                    bf_unpack8_f4(xv, x0, x1);
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) acc[q][m] += bf_dot8_f4(w0[q], w1[q], x0, x1);
                }
            }
        }
    }

    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        #pragma unroll
        for (int m = 0; m < MB; ++m) {
            if (static_cast<uint32_t>(m) < m_valid) {
                const float tot = wave32_sum(acc[q][m]);
                if (lane == 0u && row0 + static_cast<uint32_t>(q) < nseg_n) {
                    const uint64_t idx = static_cast<uint64_t>(m0 + static_cast<uint32_t>(m)) * nseg_n + (row0 + static_cast<uint32_t>(q));
                    if constexpr (sizeof(OutT) == 2) yseg[idx] = f2bf_rne(tot);
                    else yseg[idx] = tot;
                }
            }
        }
    }
}

Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

Status bad(const char* what) {
    return Status::Err(ErrorCode::InvalidArgument, std::string("qwen4_linear: ") + what);
}

template <typename OutT>
void launch_ml(hipStream_t st, const uint16_t* x, const MlParams& p, uint32_t mb, dim3 grid) {
    const dim3 block(128u, 1u, 1u);
    if (mb == 1u)      hipLaunchKernelGGL((k_q4_multi_linear<1, OutT>), grid, block, 0, st, x, p);
    else if (mb == 4u) hipLaunchKernelGGL((k_q4_multi_linear<4, OutT>), grid, block, 0, st, x, p);
    else if (mb == 8u) hipLaunchKernelGGL((k_q4_multi_linear<8, OutT>), grid, block, 0, st, x, p);
    else               hipLaunchKernelGGL((k_q4_multi_linear<16, OutT>), grid, block, 0, st, x, p);
}

__device__ __forceinline__ void lds_barrier_linear() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

template <int MB>
__device__ __forceinline__ void q4_gdn_ab_bf16_body(const uint16_t* __restrict__ X,
                                                    const uint16_t* __restrict__ w_a,
                                                    const uint16_t* __restrict__ w_b,
                                                    uint16_t* __restrict__ y_a,
                                                    uint16_t* __restrict__ y_b,
                                                    float (*s_red)[8],
                                                    uint32_t r_idx, uint32_t m0, uint32_t m_valid,
                                                    uint32_t N, uint32_t K, uint32_t flags) {
    const bool      is_a   = r_idx < N;
    const uint32_t  row    = is_a ? r_idx : (r_idx - N);
    const uint32_t  tid    = threadIdx.x;
    const uint32_t  wave   = tid >> 5;
    const uint32_t  lane   = tid & 31u;
    const bool      x_a16  = (flags & 1u) != 0u;
    const bool      w_a16  = (flags & (is_a ? 2u : 4u)) != 0u;
    const uint16_t* wrow   = (is_a ? w_a : w_b) + static_cast<uint64_t>(row) * K;
    uint16_t*       ydst   = is_a ? y_a : y_b;
    const uint16_t* Xb     = X + static_cast<uint64_t>(m0) * K;
    const uint32_t  k8     = K >> 3;

    float acc[MB];
#pragma unroll
    for (int m = 0; m < MB; ++m) acc[m] = 0.0f;

    if (K == 2048u && x_a16 && w_a16) {
        const uint4 wv = reinterpret_cast<const uint4*>(wrow)[tid];
        float4      w0, w1;
        bf_unpack8_f4(wv, w0, w1);
#pragma unroll
        for (int m = 0; m < MB; ++m) {
            if (static_cast<uint32_t>(m) < m_valid) {
                const uint4 xv = reinterpret_cast<const uint4*>(Xb + static_cast<uint64_t>(m) * 2048u)[tid];
                float4      x0, x1;
                bf_unpack8_f4(xv, x0, x1);
                acc[m] = bf_dot8_f4(w0, w1, x0, x1);
            }
        }
    } else {
        for (uint32_t c = tid; c < k8; c += 256u) {
            const uint4 wv = bf_load8(wrow + static_cast<uint64_t>(c) * 8u, w_a16);
            float4      w0, w1;
            bf_unpack8_f4(wv, w0, w1);
#pragma unroll
            for (int m = 0; m < MB; ++m) {
                if (static_cast<uint32_t>(m) < m_valid) {
                    const uint4 xv = bf_load8(Xb + static_cast<uint64_t>(m) * K + static_cast<uint64_t>(c) * 8u, x_a16);
                    float4      x0, x1;
                    bf_unpack8_f4(xv, x0, x1);
                    acc[m] += bf_dot8_f4(w0, w1, x0, x1);
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MB; ++m) {
        if (static_cast<uint32_t>(m) < m_valid) {
            const float ws = wave32_sum(acc[m]);
            if (lane == 0u) s_red[m][wave] = ws;
        }
    }
    lds_barrier_linear();

    if (tid < m_valid) {
        float tot = s_red[tid][0];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) tot += s_red[tid][w];
        ydst[static_cast<uint64_t>(m0 + tid) * N + row] = f2bf_rne(tot);
    }
}

template <int MB>
__global__ __launch_bounds__(256) void k_q4_gdn_ab_bf16(const uint16_t* __restrict__ X,
                                                        const uint16_t* __restrict__ w_a,
                                                        const uint16_t* __restrict__ w_b,
                                                        uint16_t* __restrict__ y_a,
                                                        uint16_t* __restrict__ y_b,
                                                        uint32_t T, uint32_t N, uint32_t K, uint32_t flags) {
    __shared__ float s_red[MB][8];
    const uint32_t   r_idx = blockIdx.x;
    if (r_idx >= 2u * N) return;
    const uint32_t m0 = blockIdx.y * static_cast<uint32_t>(MB);
    if (m0 >= T) return;
    const uint32_t m_valid = (T - m0 < static_cast<uint32_t>(MB)) ? (T - m0) : static_cast<uint32_t>(MB);
    q4_gdn_ab_bf16_body<MB>(X, w_a, w_b, y_a, y_b, s_red, r_idx, m0, m_valid, N, K, flags);
}

std::atomic<int>      g_gdn_ab_hadq_w14_override{-1};
std::atomic<uint64_t> g_gdn_ab_hadq_w14_launches{0};

constexpr float kW4AmaxMax = 1.0e20f;

__device__ __forceinline__ void q4_lin_quant_scales(float amax, float& out_inv_s, float& out_scale) {
    const bool ok = kernels::ink_isfinite(amax) && (amax > 0.0f) && (amax <= kW4AmaxMax);
    out_inv_s     = ok ? (127.0f / amax) : 0.0f;
    out_scale     = (kernels::ink_isfinite(amax) && amax <= kW4AmaxMax) ? (amax / 127.0f) : 0.0f;
}

__device__ __forceinline__ int8_t q4_lin_quant_elem(float v, float inv_s) {
    int32_t q = static_cast<int32_t>(rintf(v * inv_s));
    q         = (q > 127) ? 127 : ((q < -127) ? -127 : q);
    return static_cast<int8_t>(q);
}

// [P16-W14] Multi-role kernel for T <= 16, K == 2048 (zero-`sum_a`, `codebook == 3` / `mul24` consumers only):
//   - blockIdx.x < 2 * N:               exact `k_q4_gdn_ab_bf16<MB>` (y_a, y_b)
//   - 2 * N <= blockIdx.x < 2 * N + T:  exact `k_exl3_w4a8_had_quant_m1<false>` (MB == 1, pre-packed words) or
//     `k_exl3_w4a8_had_quant_nosum_reg<2u>` (MB >= 4, plain row-major words) on token m = blockIdx.x - 2 * N
//     (`m == 0` zeroes `done[0..255]`).
// 0-bit-diff on `y_a`, `y_b`, `a_i8`, `a_scale`, `done`. LDS-only barrier (`g_inv = 0`), `PRIV = 0`.
template <int MB>
__global__ __launch_bounds__(256) void k_q4_gdn_ab_had_quant_w14(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ w_a, const uint16_t* __restrict__ w_b,
    const __half* __restrict__ suh_f16, uint16_t* __restrict__ y_a, uint16_t* __restrict__ y_b,
    int8_t* __restrict__ a_i8, float* __restrict__ a_scale, uint32_t* __restrict__ done,
    uint32_t T, uint32_t N, uint32_t flags) {
    constexpr bool kPack = (MB == 1);
    __shared__ union {
        float red[MB][8];
        float wmax[8];
    } s;

    const uint32_t r_idx = blockIdx.x;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;

    if (r_idx < 2u * N) {
        q4_gdn_ab_bf16_body<MB>(X, w_a, w_b, y_a, y_b, s.red, r_idx, 0u, T, N, 2048u, flags);
        return;
    }

    const uint32_t m = r_idx - 2u * N;
    if (m >= T) return;

    if (done != nullptr && m == 0u) done[tid] = 0u;

    const uint16_t* x_row = X + static_cast<uint64_t>(m) * 2048u;
    float4          hr[2];
    float           am = 0.0f;
#pragma unroll
    for (uint32_t c = 0u; c < 2u; ++c) {
        const uint32_t ch = wave + c * 8u;
        const uint32_t c4 = ch * 128u + lane * 4u;
        const float4   xv = kernels::exl3_dev::ld_bf16x4(x_row + c4);
        const float4   sv = kernels::exl3_dev::ld_f16x4(suh_f16 + c4);
        hr[c]             = kernels::exl3_dev::had128_sg(make_float4(xv.x * sv.x, xv.y * sv.y, xv.z * sv.z, xv.w * sv.w), lane);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(hr[c].x), fabsf(hr[c].y)), fmaxf(fabsf(hr[c].z), fabsf(hr[c].w))));
    }
    if (!kernels::ink_isfinite(am)) am = __builtin_inff();
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off));
    if (lane == 0u) s.wmax[wave] = am;
    lds_barrier_linear();

    float ram = s.wmax[0];
#pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) ram = fmaxf(ram, s.wmax[w]);
    float inv_s = 0.0f;
    float sc    = 0.0f;
    q4_lin_quant_scales(ram, inv_s, sc);

    uint32_t* const dst_u32 = reinterpret_cast<uint32_t*>(a_i8 + static_cast<uint64_t>(m) * 2048u);
#pragma unroll
    for (uint32_t c = 0u; c < 2u; ++c) {
        const uint32_t ch = wave + c * 8u;
        const int8_t   q0 = q4_lin_quant_elem(hr[c].x, inv_s);
        const int8_t   q1 = q4_lin_quant_elem(hr[c].y, inv_s);
        const int8_t   q2 = q4_lin_quant_elem(hr[c].z, inv_s);
        const int8_t   q3 = q4_lin_quant_elem(hr[c].w, inv_s);
        const uint32_t pk = static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        if constexpr (kPack) {
            const uint32_t rk    = lane & 3u;
            const uint32_t other = static_cast<uint32_t>(__shfl_xor(static_cast<int>(pk), 2, 32));
            if (rk < 2u) {
                const uint32_t kt                = ch * 8u + (lane >> 2);
                dst_u32[kt * 4u + rk * 2u]       = (pk & 0xFFFFu) | ((other & 0xFFFFu) << 16);
                dst_u32[kt * 4u + rk * 2u + 1u]  = (pk >> 16) | (other & 0xFFFF0000u);
            }
        } else {
            dst_u32[ch * 32u + lane] = pk;
        }
    }
    if (tid == 0u) a_scale[m] = sc;
}

}  // namespace

Status launch_q4_multi_linear_bf16(HipStream& stream, const DeviceView& x, const MultiLinearTarget* targets,
                                   uint32_t count, uint32_t T, uint32_t K, bool f32_out) {
    if (T == 0u) return Status::Ok();
    if (targets == nullptr || count == 0u || count > kMlMaxSeg) return bad("count must be 1..4");
    if (K == 0u || (K & 7u) != 0u) return bad("K must be a positive multiple of 8");
    if (x.dev_ptr == nullptr || x.size < uint64_t(T) * K * 2u) return bad("x too small");

    MlParams p{};
    p.T     = T;
    p.K     = K;
    p.nseg  = count;
    p.flags = ((reinterpret_cast<uintptr_t>(x.dev_ptr) & 15u) == 0u) ? 1u : 0u;
    const uint64_t ob   = f32_out ? 4u : 2u;
    uint32_t       cum  = 0u;
    for (uint32_t i = 0u; i < kMlMaxSeg; ++i) {
        if (i < count) {
            const MultiLinearTarget& t = targets[i];
            if (t.n == 0u) return bad("n == 0");
            if (t.w.dev_ptr == nullptr || t.w.size < uint64_t(t.n) * K * 2u) return bad("w too small");
            if (t.y.dev_ptr == nullptr || t.y.size < uint64_t(T) * t.n * ob) return bad("y too small");
            p.w[i] = static_cast<const uint16_t*>(t.w.dev_ptr);
            p.y[i] = t.y.dev_ptr;
            p.n[i] = t.n;
            if ((reinterpret_cast<uintptr_t>(t.w.dev_ptr) & 15u) == 0u) p.flags |= (2u << i);
            cum += (t.n + 1u) / 2u;
        }
        p.pair_end[i] = cum;  // trailing (unused) segments repeat the total -> never selected
    }
    // Unused trailing slots must not be selected: with pair_end[i-1] == total they are unreachable (pair < total).
    for (uint32_t i = count; i < kMlMaxSeg; ++i) {
        p.w[i] = p.w[0];
        p.y[i] = p.y[0];
        p.n[i] = p.n[0];
    }

    const uint32_t mb = (T == 1u) ? 1u : ((T <= 4u) ? 4u : ((T <= 8u) ? 8u : 16u));
    const uint32_t gy = (T + mb - 1u) / mb;
    const uint32_t gx = kernels::avoid_2048_wave_stall((cum + 3u) / 4u, gy, 128u);
    const auto     st = static_cast<hipStream_t>(stream.native_handle());
    const auto*    xp = static_cast<const uint16_t*>(x.dev_ptr);
    if (f32_out) launch_ml<float>(st, xp, p, mb, dim3(gx, gy, 1u));
    else         launch_ml<uint16_t>(st, xp, p, mb, dim3(gx, gy, 1u));
    return hip_err(hipGetLastError(), "launch_q4_multi_linear_bf16");
}

Status launch_q4_gdn_ab_bf16(HipStream& stream, const DeviceView& x, const DeviceView& w_a, const DeviceView& w_b,
                             const DeviceView& y_a, const DeviceView& y_b, uint32_t T, uint32_t N, uint32_t K) {
    if (T == 0u) return Status::Ok();
    if (N == 0u || K == 0u || (K & 7u) != 0u) return bad("gdn_ab: invalid N / K");
    if (x.dev_ptr == nullptr || x.size < uint64_t(T) * K * 2u) return bad("gdn_ab: x too small");
    if (w_a.dev_ptr == nullptr || w_a.size < uint64_t(N) * K * 2u || w_b.dev_ptr == nullptr ||
        w_b.size < uint64_t(N) * K * 2u) {
        return bad("gdn_ab: w_a/w_b too small");
    }
    if (y_a.dev_ptr == nullptr || y_a.size < uint64_t(T) * N * 2u || y_b.dev_ptr == nullptr ||
        y_b.size < uint64_t(T) * N * 2u) {
        return bad("gdn_ab: y_a/y_b too small");
    }

    uint32_t flags = ((reinterpret_cast<uintptr_t>(x.dev_ptr) & 15u) == 0u) ? 1u : 0u;
    if ((reinterpret_cast<uintptr_t>(w_a.dev_ptr) & 15u) == 0u) flags |= 2u;
    if ((reinterpret_cast<uintptr_t>(w_b.dev_ptr) & 15u) == 0u) flags |= 4u;

    const uint32_t mb   = (T == 1u) ? 1u : ((T <= 4u) ? 4u : ((T <= 8u) ? 8u : 16u));
    const uint32_t gy   = (T + mb - 1u) / mb;
    const uint32_t gx   = kernels::avoid_2048_wave_stall(2u * N, gy, 256u);
    const dim3     grid(gx, gy, 1u);
    const dim3     block(256u, 1u, 1u);
    const auto     st   = static_cast<hipStream_t>(stream.native_handle());
    const auto*    xp   = static_cast<const uint16_t*>(x.dev_ptr);
    const auto*    wap  = static_cast<const uint16_t*>(w_a.dev_ptr);
    const auto*    wbp  = static_cast<const uint16_t*>(w_b.dev_ptr);
    auto*          yap  = static_cast<uint16_t*>(y_a.dev_ptr);
    auto*          ybp  = static_cast<uint16_t*>(y_b.dev_ptr);
    if (mb == 1u)      hipLaunchKernelGGL((k_q4_gdn_ab_bf16<1>), grid, block, 0, st, xp, wap, wbp, yap, ybp, T, N, K, flags);
    else if (mb == 4u) hipLaunchKernelGGL((k_q4_gdn_ab_bf16<4>), grid, block, 0, st, xp, wap, wbp, yap, ybp, T, N, K, flags);
    else if (mb == 8u) hipLaunchKernelGGL((k_q4_gdn_ab_bf16<8>), grid, block, 0, st, xp, wap, wbp, yap, ybp, T, N, K, flags);
    else               hipLaunchKernelGGL((k_q4_gdn_ab_bf16<16>), grid, block, 0, st, xp, wap, wbp, yap, ybp, T, N, K, flags);
    return hip_err(hipGetLastError(), "launch_q4_gdn_ab_bf16");
}

void q4_gdn_ab_hadq_set_w14_override_for_test(int mode) {
    g_gdn_ab_hadq_w14_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_gdn_ab_hadq_w14_enabled() noexcept {
    const int ov = g_gdn_ab_hadq_w14_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GDN_AB_HADQ_W14");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

uint64_t q4_gdn_ab_hadq_w14_launches_for_test() noexcept {
    return g_gdn_ab_hadq_w14_launches.load(std::memory_order_relaxed);
}

Status launch_q4_gdn_ab_had_quant_w14(HipStream& stream, const DeviceView& x, const DeviceView& w_a, const DeviceView& w_b,
                                      const DeviceView& suh_f16, const DeviceView& y_a, const DeviceView& y_b,
                                      const DeviceView& dense_ws, uint32_t T, uint32_t N, uint32_t K,
                                      uint64_t a_i8_off, uint64_t a_scale_off, uint64_t done_off, uint64_t done_bytes) {
    if (T == 0u) return Status::Ok();
    if (T > 16u || N == 0u || K != 2048u) {
        return bad("gdn_ab_had_quant_w14: requires 1 <= T <= 16, N > 0, K == 2048");
    }
    if (x.dev_ptr == nullptr || x.size < uint64_t(T) * K * 2u) return bad("gdn_ab_had_quant_w14: x too small");
    if (w_a.dev_ptr == nullptr || w_a.size < uint64_t(N) * K * 2u || w_b.dev_ptr == nullptr ||
        w_b.size < uint64_t(N) * K * 2u) {
        return bad("gdn_ab_had_quant_w14: w_a/w_b too small");
    }
    if (suh_f16.dev_ptr == nullptr || suh_f16.size < uint64_t(K) * 2u) {
        return bad("gdn_ab_had_quant_w14: suh_f16 too small");
    }
    if (y_a.dev_ptr == nullptr || y_a.size < uint64_t(T) * N * 2u || y_b.dev_ptr == nullptr ||
        y_b.size < uint64_t(T) * N * 2u) {
        return bad("gdn_ab_had_quant_w14: y_a/y_b too small");
    }
    if (dense_ws.dev_ptr == nullptr || (reinterpret_cast<uintptr_t>(dense_ws.dev_ptr) & 3u) != 0u) {
        return bad("gdn_ab_had_quant_w14: dense_ws null or unaligned");
    }
    const uint64_t a_i8_bytes    = uint64_t(T) * K;
    const uint64_t a_scale_bytes = uint64_t(T) * 4u;
    if (done_off != 0u || done_bytes != 1024u || dense_ws.size < 1024u) {
        return bad("gdn_ab_had_quant_w14: requires done_off == 0 && done_bytes == 1024");
    }
    if (a_i8_off < 1024u || (a_i8_off & 3u) != 0u || a_i8_off > dense_ws.size ||
        a_i8_bytes > dense_ws.size - a_i8_off) {
        return bad("gdn_ab_had_quant_w14: a_i8 slice out of range");
    }
    if (a_scale_off < 1024u || (a_scale_off & 3u) != 0u || a_scale_off > dense_ws.size ||
        a_scale_bytes > dense_ws.size - a_scale_off) {
        return bad("gdn_ab_had_quant_w14: a_scale slice out of range");
    }
    if (a_i8_off < a_scale_off + a_scale_bytes && a_scale_off < a_i8_off + a_i8_bytes) {
        return bad("gdn_ab_had_quant_w14: a_i8 and a_scale slices overlap");
    }

    uint32_t flags = ((reinterpret_cast<uintptr_t>(x.dev_ptr) & 15u) == 0u) ? 1u : 0u;
    if ((reinterpret_cast<uintptr_t>(w_a.dev_ptr) & 15u) == 0u) flags |= 2u;
    if ((reinterpret_cast<uintptr_t>(w_b.dev_ptr) & 15u) == 0u) flags |= 4u;

    auto* const     ws_base = static_cast<uint8_t*>(dense_ws.dev_ptr);
    int8_t* const   a_i8    = reinterpret_cast<int8_t*>(ws_base + a_i8_off);
    float* const    a_scale = reinterpret_cast<float*>(ws_base + a_scale_off);
    uint32_t* const done    = reinterpret_cast<uint32_t*>(ws_base);

    const uint32_t mb  = (T == 1u) ? 1u : ((T <= 4u) ? 4u : ((T <= 8u) ? 8u : 16u));
    const uint32_t gx  = kernels::avoid_2048_wave_stall(2u * N + T, 1u, 256u);
    const dim3     grid(gx, 1u, 1u);
    const dim3     block(256u, 1u, 1u);
    const auto     st  = static_cast<hipStream_t>(stream.native_handle());
    const auto*    xp  = static_cast<const uint16_t*>(x.dev_ptr);
    const auto*    wap = static_cast<const uint16_t*>(w_a.dev_ptr);
    const auto*    wbp = static_cast<const uint16_t*>(w_b.dev_ptr);
    const auto*    sp  = static_cast<const __half*>(suh_f16.dev_ptr);
    auto*          yap = static_cast<uint16_t*>(y_a.dev_ptr);
    auto*          ybp = static_cast<uint16_t*>(y_b.dev_ptr);
    if (mb == 1u) {
        hipLaunchKernelGGL((k_q4_gdn_ab_had_quant_w14<1>), grid, block, 0, st, xp, wap, wbp, sp, yap, ybp, a_i8,
                           a_scale, done, T, N, flags);
    } else if (mb == 4u) {
        hipLaunchKernelGGL((k_q4_gdn_ab_had_quant_w14<4>), grid, block, 0, st, xp, wap, wbp, sp, yap, ybp, a_i8,
                           a_scale, done, T, N, flags);
    } else if (mb == 8u) {
        hipLaunchKernelGGL((k_q4_gdn_ab_had_quant_w14<8>), grid, block, 0, st, xp, wap, wbp, sp, yap, ybp, a_i8,
                           a_scale, done, T, N, flags);
    } else {
        hipLaunchKernelGGL((k_q4_gdn_ab_had_quant_w14<16>), grid, block, 0, st, xp, wap, wbp, sp, yap, ybp, a_i8,
                           a_scale, done, T, N, flags);
    }
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) g_gdn_ab_hadq_w14_launches.fetch_add(1u, std::memory_order_relaxed);
    return hip_err(err, "launch_q4_gdn_ab_had_quant_w14");
}

}  // namespace magneto::qwen4
