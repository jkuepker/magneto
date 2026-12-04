// models/qwen4/kernels/qwen4_moe_fp8.hip — Qwen4 256-expert MoE (§3.7): FP32 router softmax + top-8,
// exact OCP E4M3FN + 128x128 block-scaled routed experts, BF16 shared expert + sigmoid gate.
//
// Reference-grade wave32 SIMT (IEEE-strict, rows_exact): one wave per output row, each lane owns a fixed
// 4-element slice of every 128-wide K block, the block partial is scaled by `weight_scale_inv[n/128, kb]`
// in FP32 and accumulated per lane in ascending kb, then one fixed butterfly reduction. The result of token
// row t never depends on how many rows are in the launch. Zero LDS, zero private arrays.
// (The FP8 WMMA grouped-GEMM prefill path of §3.7 is a separate, later kernel.)

#include "qwen4_kernels.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace magneto::qwen4 {
namespace {

using kernels::bf_dot8;
using kernels::bf_hi;
using kernels::bf_lo;
using kernels::f2bf_rne;
using kernels::wave32_sum;

constexpr uint32_t kWaves   = 8u;
constexpr uint32_t kThreads = kWaves * 32u;

// Exact OCP F8_E4M3FN (torch.float8_e4m3fn) -> FP32: S(1) E(4, bias 7) M(3); E == 0 subnormal m * 2^-9;
// 0x7F / 0xFF -> quiet NaN; no infinities. Pure bit construction (no FNUZ ambiguity, no FTZ).
__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24;
    const uint32_t u = b & 0x7Fu;
    if (u == 0x7Fu) return __uint_as_float(0x7FC00000u);
    const uint32_t e = u >> 3;
    const uint32_t m = u & 7u;
    if (e == 0u) {
        const float mag = float(m) * 0.001953125f;  // m * 2^-9, exact
        return __uint_as_float(s | __float_as_uint(mag));
    }
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

// 4 FP8 bytes (little-endian in `w`) . 4 BF16 activations (packed in `xv`), fixed FMA chain.
__device__ __forceinline__ float fp8x4_dot_bf16x4(uint32_t w, uint2 xv) {
    float p = fp8_e4m3fn_to_f32(w & 0xFFu) * bf_lo(xv.x);
    p = fmaf(fp8_e4m3fn_to_f32((w >> 8) & 0xFFu), bf_hi(xv.x), p);
    p = fmaf(fp8_e4m3fn_to_f32((w >> 16) & 0xFFu), bf_lo(xv.y), p);
    p = fmaf(fp8_e4m3fn_to_f32(w >> 24), bf_hi(xv.y), p);
    return p;
}

__device__ __forceinline__ float sigmoid_f32(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float silu_f32(float v) { return v / (1.0f + expf(-v)); }

// ---------------------------------------------------------------------------------------------------------
// Router: one wave per token; lane owns experts {lane + 32 j}, j < 8.
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void k_router_topk(const float* __restrict__ logits,
                                                          int32_t* __restrict__ ids, float* __restrict__ wts,
                                                          uint32_t num_tokens, uint32_t num_experts,
                                                          uint32_t topk, uint32_t renorm) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    if (t >= num_tokens) return;
    const float* lg = logits + uint64_t(t) * num_experts;
    const float kNegInf = __uint_as_float(0xFF800000u);

    float p[8];
    float m = kNegInf;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t e = j * 32u + lane;
        p[j] = (e < num_experts) ? lg[e] : kNegInf;
        m = fmaxf(m, p[j]);
    }
#pragma unroll
    for (uint32_t off = 16u; off >= 1u; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));

    float s = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t e = j * 32u + lane;
        p[j] = (e < num_experts) ? expf(p[j] - m) : 0.0f;
        s += p[j];
    }
    s = wave32_sum(s);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t e = j * 32u + lane;
        p[j] = (e < num_experts) ? (p[j] / s) : -1.0f;  // probabilities are >= 0; -1 never wins
    }

    float    my_w   = 0.0f;
    int32_t  my_id  = 0;
    float    selsum = 0.0f;
    for (uint32_t k = 0u; k < topk; ++k) {
        float    bv = -3.0f;
        uint32_t bi = 0xFFFFFFFFu;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {  // ascending expert id within the lane: strict '>' keeps the lowest
            if (p[j] > bv) { bv = p[j]; bi = j * 32u + lane; }
        }
#pragma unroll
        for (uint32_t off = 16u; off >= 1u; off >>= 1) {
            const float    ov = __shfl_xor(bv, off, 32);
            const uint32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (j * 32u + lane == bi) p[j] = -2.0f;  // removed (< any valid probability)
        }
        if (lane == k) { my_w = bv; my_id = static_cast<int32_t>(bi); }
        selsum += bv;  // identical in every lane, k ascending
    }
    if (lane < topk) {
        ids[uint64_t(t) * topk + lane] = my_id;
        wts[uint64_t(t) * topk + lane] = (renorm != 0u) ? (my_w / selsum) : my_w;
    }
}

// ---------------------------------------------------------------------------------------------------------
// 128x128 block dequant (exactly one FP32 rounding per element).
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_fp8_block_dequant(const uint8_t* __restrict__ w, const float* __restrict__ s,
                                                           float* __restrict__ out, uint32_t rows, uint32_t cols) {
    const uint64_t n      = uint64_t(rows) * cols;
    const uint32_t sc     = (cols + kQ4Fp8Block - 1u) / kQ4Fp8Block;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t r = static_cast<uint32_t>(i / cols);
        const uint32_t c = static_cast<uint32_t>(i % cols);
        out[i] = fp8_e4m3fn_to_f32(w[i]) * s[uint64_t(r / kQ4Fp8Block) * sc + c / kQ4Fp8Block];
    }
}

// ---------------------------------------------------------------------------------------------------------
// Routed gate/up: grid (ceil(I / 8), T * topk); wave -> intermediate row i of pair (t, k).
// mid[pair, i] = bf16(silu(g) * u).
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void k_moe_fp8_gate_up(const uint16_t* __restrict__ x,
                                                              const int32_t* __restrict__ ids,
                                                              const uint8_t* __restrict__ gw,
                                                              const float* __restrict__ gs,
                                                              const uint8_t* __restrict__ uw,
                                                              const float* __restrict__ us,
                                                              uint16_t* __restrict__ mid,
                                                              uint32_t hidden, uint32_t inter,
                                                              uint32_t num_experts, uint32_t topk) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const uint32_t pair = blockIdx.y;
    if (i >= inter) return;
    const uint32_t t     = pair / topk;
    const int32_t  e_raw = ids[pair];
    uint16_t*      dst   = mid + uint64_t(pair) * inter + i;
    if (e_raw < 0 || static_cast<uint32_t>(e_raw) >= num_experts) {
        if (lane == 0u) *dst = 0u;
        return;
    }
    const uint64_t e    = static_cast<uint64_t>(e_raw);
    const uint32_t kb_n = hidden / kQ4Fp8Block;
    const uint8_t* grow = gw + (e * inter + i) * hidden;
    const uint8_t* urow = uw + (e * inter + i) * hidden;
    const float*   gsr  = gs + (e * (inter / kQ4Fp8Block) + i / kQ4Fp8Block) * kb_n;
    const float*   usr  = us + (e * (inter / kQ4Fp8Block) + i / kQ4Fp8Block) * kb_n;
    const uint16_t* xr  = x + uint64_t(t) * hidden;

    float ag = 0.0f;
    float au = 0.0f;
    for (uint32_t kb = 0u; kb < kb_n; ++kb) {
        const uint32_t off = kb * kQ4Fp8Block + lane * 4u;
        const uint32_t wg  = *reinterpret_cast<const uint32_t*>(grow + off);
        const uint32_t wu  = *reinterpret_cast<const uint32_t*>(urow + off);
        const uint2    xv  = *reinterpret_cast<const uint2*>(xr + off);
        ag = fmaf(fp8x4_dot_bf16x4(wg, xv), gsr[kb], ag);
        au = fmaf(fp8x4_dot_bf16x4(wu, xv), usr[kb], au);
    }
    ag = wave32_sum(ag);
    au = wave32_sum(au);
    if (lane == 0u) *dst = f2bf_rne(silu_f32(ag) * au);
}

// ---------------------------------------------------------------------------------------------------------
// Routed down + weighted combine: grid (ceil(H / 8), T); wave -> output column n.
// out[t, n] = sum_k w_k * (down_e . mid[t, k]) with k ascending.
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void k_moe_fp8_down(const uint16_t* __restrict__ mid,
                                                           const int32_t* __restrict__ ids,
                                                           const float* __restrict__ wts,
                                                           const uint8_t* __restrict__ dw,
                                                           const float* __restrict__ ds,
                                                           float* __restrict__ out,
                                                           uint32_t hidden, uint32_t inter,
                                                           uint32_t num_experts, uint32_t topk) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const uint32_t t    = blockIdx.y;
    if (n >= hidden) return;
    const uint32_t ib_n = inter / kQ4Fp8Block;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < topk; ++k) {
        const uint32_t pair  = t * topk + k;
        const int32_t  e_raw = ids[pair];
        if (e_raw < 0 || static_cast<uint32_t>(e_raw) >= num_experts) continue;
        const uint64_t  e   = static_cast<uint64_t>(e_raw);
        const uint8_t*  row = dw + (e * hidden + n) * inter;
        const float*    sr  = ds + (e * (hidden / kQ4Fp8Block) + n / kQ4Fp8Block) * ib_n;
        const uint16_t* mr  = mid + uint64_t(pair) * inter;
        float a = 0.0f;
        for (uint32_t ib = 0u; ib < ib_n; ++ib) {
            const uint32_t off = ib * kQ4Fp8Block + lane * 4u;
            const uint32_t w4  = *reinterpret_cast<const uint32_t*>(row + off);
            const uint2    mv  = *reinterpret_cast<const uint2*>(mr + off);
            a = fmaf(fp8x4_dot_bf16x4(w4, mv), sr[ib], a);
        }
        a   = wave32_sum(a);
        acc = fmaf(wts[pair], a, acc);
    }
    if (lane == 0u) out[uint64_t(t) * hidden + n] = acc;
}

// ---------------------------------------------------------------------------------------------------------
// Shared expert gate/up (+ shared_expert_gate scalar as row `inter`): grid (ceil((I + 1) / 8), T).
// ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float bf_row_dot(const uint16_t* __restrict__ w, const uint16_t* __restrict__ x,
                                            uint32_t len, uint32_t lane) {
    float a = 0.0f;
    for (uint32_t c = lane * 8u; c < len; c += 256u) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w + c);
        const uint4 xv = *reinterpret_cast<const uint4*>(x + c);
        a += bf_dot8(wv, xv);
    }
    return wave32_sum(a);
}

__global__ __launch_bounds__(kThreads) void k_shared_gate_up(const uint16_t* __restrict__ x,
                                                             const uint16_t* __restrict__ gw,
                                                             const uint16_t* __restrict__ uw,
                                                             const uint16_t* __restrict__ ginp,
                                                             uint16_t* __restrict__ mid, float* __restrict__ sgate,
                                                             uint32_t hidden, uint32_t inter) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const uint32_t t    = blockIdx.y;
    if (i > inter) return;
    const uint16_t* xr = x + uint64_t(t) * hidden;
    if (i == inter) {
        const float a = bf_row_dot(ginp, xr, hidden, lane);
        if (lane == 0u) sgate[t] = sigmoid_f32(a);
        return;
    }
    const float g = bf_row_dot(gw + uint64_t(i) * hidden, xr, hidden, lane);
    const float u = bf_row_dot(uw + uint64_t(i) * hidden, xr, hidden, lane);
    if (lane == 0u) mid[uint64_t(t) * inter + i] = f2bf_rne(silu_f32(g) * u);
}

// Shared down + combine: grid (ceil(H / 8), T); wave -> n. out = routed + sgate * (down . mid).
template <bool kOutBf16>
__global__ __launch_bounds__(kThreads) void k_shared_down_combine(const uint16_t* __restrict__ mid,
                                                                  const float* __restrict__ sgate,
                                                                  const uint16_t* __restrict__ dw,
                                                                  const float* routed, void* out,
                                                                  uint32_t hidden, uint32_t inter) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const uint32_t t    = blockIdx.y;
    if (n >= hidden) return;
    const float ys = bf_row_dot(dw + uint64_t(n) * inter, mid + uint64_t(t) * inter, inter, lane);
    if (lane != 0u) return;
    const uint64_t o = uint64_t(t) * hidden + n;
    const float    r = (routed != nullptr) ? routed[o] : 0.0f;
    const float    v = r + sgate[t] * ys;
    if constexpr (kOutBf16) static_cast<uint16_t*>(out)[o] = f2bf_rne(v);
    else                    static_cast<float*>(out)[o] = v;
}

// ---------------------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------------------
Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::HipError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

Status bad(const char* what) {
    return Status::Err(ErrorCode::InvalidArgument, std::string("qwen4_moe_fp8: ") + what);
}

bool fits(const DeviceView& v, uint64_t bytes) { return v.dev_ptr != nullptr && v.size >= bytes; }

bool aligned16(const DeviceView& v) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & 15u) == 0u; }

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

} // namespace

Status launch_moe_topk_softmax(HipStream& stream, const DeviceView& logits, const DeviceView& topk_ids,
                               const DeviceView& topk_w, uint32_t num_tokens, uint32_t num_experts,
                               uint32_t topk, bool norm_topk_prob) {
    if (num_tokens == 0u) return Status::Ok();
    if (num_experts == 0u || num_experts > kQ4MoeMaxExperts || (num_experts % 32u) != 0u) {
        return bad("num_experts must be a multiple of 32 in [32, 256]");
    }
    if (topk == 0u || topk > 32u || topk > num_experts) return bad("topk out of range");
    if (!fits(logits, uint64_t(num_tokens) * num_experts * 4u)) return bad("logits too small");
    if (!fits(topk_ids, uint64_t(num_tokens) * topk * 4u) || !fits(topk_w, uint64_t(num_tokens) * topk * 4u)) {
        return bad("topk outputs too small");
    }
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_router_topk, dim3(ceil_div(num_tokens, kWaves)), dim3(kThreads), 0, st,
                       static_cast<const float*>(logits.dev_ptr), static_cast<int32_t*>(topk_ids.dev_ptr),
                       static_cast<float*>(topk_w.dev_ptr), num_tokens, num_experts, topk,
                       norm_topk_prob ? 1u : 0u);
    return hip_err(hipGetLastError(), "launch_moe_topk_softmax");
}

Status launch_fp8_block_dequant_f32(HipStream& stream, const DeviceView& w_fp8, const DeviceView& scale_inv,
                                    const DeviceView& out_f32, uint32_t rows, uint32_t cols) {
    if (rows == 0u || cols == 0u) return Status::Ok();
    const uint64_t n = uint64_t(rows) * cols;
    if (!fits(w_fp8, n) || !fits(out_f32, n * 4u)) return bad("dequant w/out too small");
    if (!fits(scale_inv, uint64_t(ceil_div(rows, kQ4Fp8Block)) * ceil_div(cols, kQ4Fp8Block) * 4u)) {
        return bad("dequant scale_inv too small");
    }
    const uint64_t blocks = std::min<uint64_t>((n + 255u) / 256u, 8192u);
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_fp8_block_dequant, dim3(static_cast<uint32_t>(blocks)), dim3(256), 0, st,
                       static_cast<const uint8_t*>(w_fp8.dev_ptr), static_cast<const float*>(scale_inv.dev_ptr),
                       static_cast<float*>(out_f32.dev_ptr), rows, cols);
    return hip_err(hipGetLastError(), "launch_fp8_block_dequant_f32");
}

Status launch_moe_fp8_routed(HipStream& stream, const DeviceView& x, const DeviceView& topk_ids,
                             const DeviceView& topk_w, const MoeFp8Experts& ex, const DeviceView& out_f32,
                             const DeviceView& workspace, uint32_t num_tokens, uint32_t topk) {
    if (num_tokens == 0u) return Status::Ok();
    const uint32_t H = ex.hidden;
    const uint32_t I = ex.inter;
    const uint32_t E = ex.num_experts;
    if (H == 0u || I == 0u || E == 0u || (H % kQ4Fp8Block) != 0u || (I % kQ4Fp8Block) != 0u) {
        return bad("hidden / inter must be non-zero multiples of 128");
    }
    if (topk == 0u || topk > E) return bad("topk out of range");
    const uint64_t pairs = uint64_t(num_tokens) * topk;
    if (pairs > 65535u) return bad("num_tokens * topk exceeds grid.y (65535)");
    const uint64_t wbytes = uint64_t(E) * I * H;
    const uint64_t sbytes = uint64_t(E) * (I / kQ4Fp8Block) * (H / kQ4Fp8Block) * 4u;
    if (!fits(ex.gate_w, wbytes) || !fits(ex.up_w, wbytes) || !fits(ex.down_w, wbytes)) return bad("expert weights too small");
    if (!fits(ex.gate_s, sbytes) || !fits(ex.up_s, sbytes) || !fits(ex.down_s, sbytes)) return bad("expert scales too small");
    if (!fits(x, uint64_t(num_tokens) * H * 2u) || !aligned16(x)) return bad("x too small / unaligned");
    if (!fits(topk_ids, pairs * 4u) || !fits(topk_w, pairs * 4u)) return bad("topk inputs too small");
    if (!fits(out_f32, uint64_t(num_tokens) * H * 4u)) return bad("out too small");
    if (!fits(workspace, moe_routed_workspace_bytes(num_tokens, topk, I)) || !aligned16(workspace)) {
        return bad("workspace too small / unaligned");
    }
    if (!aligned16(ex.gate_w) || !aligned16(ex.up_w) || !aligned16(ex.down_w)) return bad("expert weights unaligned");

    const auto st  = static_cast<hipStream_t>(stream.native_handle());
    auto*      mid = static_cast<uint16_t*>(workspace.dev_ptr);
    hipLaunchKernelGGL(k_moe_fp8_gate_up, dim3(ceil_div(I, kWaves), static_cast<uint32_t>(pairs)), dim3(kThreads), 0, st,
                       static_cast<const uint16_t*>(x.dev_ptr), static_cast<const int32_t*>(topk_ids.dev_ptr),
                       static_cast<const uint8_t*>(ex.gate_w.dev_ptr), static_cast<const float*>(ex.gate_s.dev_ptr),
                       static_cast<const uint8_t*>(ex.up_w.dev_ptr), static_cast<const float*>(ex.up_s.dev_ptr),
                       mid, H, I, E, topk);
    Status s = hip_err(hipGetLastError(), "launch_moe_fp8_routed(gate_up)");
    if (!s.ok()) return s;
    hipLaunchKernelGGL(k_moe_fp8_down, dim3(ceil_div(H, kWaves), num_tokens), dim3(kThreads), 0, st,
                       static_cast<const uint16_t*>(mid), static_cast<const int32_t*>(topk_ids.dev_ptr),
                       static_cast<const float*>(topk_w.dev_ptr), static_cast<const uint8_t*>(ex.down_w.dev_ptr),
                       static_cast<const float*>(ex.down_s.dev_ptr), static_cast<float*>(out_f32.dev_ptr),
                       H, I, E, topk);
    return hip_err(hipGetLastError(), "launch_moe_fp8_routed(down)");
}

Status launch_moe_shared_combine(HipStream& stream, const DeviceView& x, const MoeSharedExpert& sh,
                                 const DeviceView& routed_f32, const DeviceView& out, Q4DType out_dtype,
                                 const DeviceView& workspace, uint32_t num_tokens) {
    if (num_tokens == 0u) return Status::Ok();
    const uint32_t H = sh.hidden;
    const uint32_t I = sh.inter;
    if (H == 0u || I == 0u || (H % 8u) != 0u || (I % 8u) != 0u) return bad("shared hidden / inter must be multiples of 8");
    if (num_tokens > 65535u) return bad("num_tokens exceeds grid.y (65535)");
    if (!fits(x, uint64_t(num_tokens) * H * 2u) || !aligned16(x)) return bad("x too small / unaligned");
    if (!fits(sh.gate_w, uint64_t(I) * H * 2u) || !fits(sh.up_w, uint64_t(I) * H * 2u) ||
        !fits(sh.down_w, uint64_t(H) * I * 2u) || !fits(sh.gate_inp, uint64_t(H) * 2u)) {
        return bad("shared weights too small");
    }
    if (!aligned16(sh.gate_w) || !aligned16(sh.up_w) || !aligned16(sh.down_w) || !aligned16(sh.gate_inp)) {
        return bad("shared weights unaligned");
    }
    const bool has_routed = routed_f32.dev_ptr != nullptr;
    if (has_routed && !fits(routed_f32, uint64_t(num_tokens) * H * 4u)) return bad("routed too small");
    if (!fits(out, uint64_t(num_tokens) * H * q4_dtype_bytes(out_dtype))) return bad("out too small");
    if (!fits(workspace, moe_shared_workspace_bytes(num_tokens, I)) || !aligned16(workspace)) {
        return bad("workspace too small / unaligned");
    }
    auto* mid   = static_cast<uint16_t*>(workspace.dev_ptr);
    auto* sgate = reinterpret_cast<float*>(static_cast<uint8_t*>(workspace.dev_ptr) +
                                           q4_align256(uint64_t(num_tokens) * I * 2u));
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_shared_gate_up, dim3(ceil_div(I + 1u, kWaves), num_tokens), dim3(kThreads), 0, st,
                       static_cast<const uint16_t*>(x.dev_ptr), static_cast<const uint16_t*>(sh.gate_w.dev_ptr),
                       static_cast<const uint16_t*>(sh.up_w.dev_ptr), static_cast<const uint16_t*>(sh.gate_inp.dev_ptr),
                       mid, sgate, H, I);
    Status s = hip_err(hipGetLastError(), "launch_moe_shared_combine(gate_up)");
    if (!s.ok()) return s;
    const float* routed = has_routed ? static_cast<const float*>(routed_f32.dev_ptr) : nullptr;
    if (out_dtype == Q4DType::BF16) {
        hipLaunchKernelGGL((k_shared_down_combine<true>), dim3(ceil_div(H, kWaves), num_tokens), dim3(kThreads), 0, st,
                           static_cast<const uint16_t*>(mid), static_cast<const float*>(sgate),
                           static_cast<const uint16_t*>(sh.down_w.dev_ptr), routed, out.dev_ptr, H, I);
    } else {
        hipLaunchKernelGGL((k_shared_down_combine<false>), dim3(ceil_div(H, kWaves), num_tokens), dim3(kThreads), 0, st,
                           static_cast<const uint16_t*>(mid), static_cast<const float*>(sgate),
                           static_cast<const uint16_t*>(sh.down_w.dev_ptr), routed, out.dev_ptr, H, I);
    }
    return hip_err(hipGetLastError(), "launch_moe_shared_combine(down)");
}

} // namespace magneto::qwen4
