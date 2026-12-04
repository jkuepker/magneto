// kernels/moe_exl3.hip — Module 2a Phase 3 EXL3 (2.5 bpw single-codebook `mcg` K2/K3 + H128) MoE Kernels
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`) for AMD Radeon AI PRO R9700 (`gfx1201`, wave32).
//
// Exact ExLlamaV3 `mcg` (`0xCBAC1FED`) trellis decode + Block-128 Sylvester Hadamard (`H128`):
//   W_eff[K, N] = diag(suh[K]) * (H128_K / sqrt(128)) * W_trellis[K, N] * (H128_N / sqrt(128)) * diag(svh[N])
//
// Packed `.dynamo` v1 TG-streaming tile layouts:
//   - w13.data   : [E, nb_gu = I/128, 2 (0=gate, 1=up), kt_gu = H/16, 8, 8*K_BITS] uint32_t
//   - w13.scales : [E, 2, I] fp16  (svh_gate, svh_up)
//   - w13.amax   : [2, H] fp16     (shared suh_gate, suh_up across all experts)
//   - w2.data    : [E, nb_dn = H/128, kt_dn = I/16, 8, 8*K_BITS] uint32_t
//   - w2.scales  : [E, H] fp16     (svh_down)
//   - w2.amax    : [E, I] fp16     (per-expert suh_down; fused into w13 epilogue -> mid_rot!)
//
// Guarantees:
//   - Independent `K_BITS in {2, 3}` for `w13` and `w2` (handles mixed 2.5 bpw layers cleanly).
//   - Strict `rows_exact` 0-bit-diff (`R = 1` fused-Had128 == every row of `R = 2..16` Option A union).
//   - Graph-safe fixed-grid early exit `if (blockIdx.x >= u_cnt) return;` + `avoid_2048_wave_stall`.
//   - Fused `TAIL=1` (`mlp_sconv`, `is_block_first`, `StepParams` `pos0` override, linear chain & tree conv).
//   - Grouped prefill helpers (`T >= 17`) pairing lossless trellis BF16 dequant with `hipBLASLt` F32 GEMM.

#include "exl3_launchers.hpp"
#include "common.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace magneto {
namespace kernels {

namespace {

constexpr float kExl3InvSqrt128 = 0.08838834764831845f; // 1.0f / sqrt(128.0f)

// Hardware gfx1201 wave32 FP16 WMMA vector types & intrinsic (FP32 accumulation, 191 TF/s).
typedef _Float16 v8f16 __attribute__((ext_vector_type(8)));
typedef float    v8f32 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8f16 exl3_u4_to_v8f16(uint4 x) {
    return __builtin_bit_cast(v8f16, x);
}

__device__ __forceinline__ v8f32 exl3_wmma_f16_16x16x16(v8f16 a, v8f16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

inline uint32_t exl3_ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

struct Exl3Half4 {
    __half2 lo; // (elem 0, elem 1)
    __half2 hi; // (elem 2, elem 3)
};

struct Exl3LaneMap {
    uint32_t idx0;
    uint32_t idx1;
    uint32_t s2; // K=2: {16, 0} for alignbit; K=3: {0, 8, 16, 24} for alignbit
};

template <uint32_t K_BITS>
__device__ __forceinline__ Exl3LaneMap exl3_make_lane_map(uint32_t lane) {
    Exl3LaneMap m;
    if constexpr (K_BITS == 2u) {
        const uint32_t i1 = lane >> 1;
        m.idx0 = (i1 + 15u) & 15u;
        m.idx1 = i1;
        m.s2   = ((lane & 1u) != 0u) ? 0u : 16u;
    } else {
        const uint32_t b1 = (lane * 8u + 257u) * 3u;
        const uint32_t b0 = b1 - 16u;
        const uint32_t b2 = b1 + 21u;
        const uint32_t i0 = b0 >> 5;
        const uint32_t i2 = (b2 - 1u) >> 5;
        m.idx0 = i0 % 24u;
        m.idx1 = i2 % 24u;
        m.s2   = ((i2 + 1u) << 5) - b2; // {0, 8, 16, 24}
    }
    return m;
}

// Deterministic Split-K (`SK = 4`) partition of `kt_total` (multiple of 8) into 4-tile groups.
// Shared by `r1_prerot`, `r1_fhad`, `w2_r1_splitk`, `w2_r1`, and `union` -> STRICT 0-BIT-DIFF!
__device__ __forceinline__ void exl3_splitk_range(uint32_t kt_total, uint32_t sk,
                                                  uint32_t& kt_beg, uint32_t& kt_end) {
    const uint32_t g  = kt_total >> 2;
    const uint32_t q  = g >> 2;
    const uint32_t r  = g & 3u;
    const uint32_t g0 = sk * q + ((sk < r) ? sk : r);
    const uint32_t g1 = g0 + q + ((sk < r) ? 1u : 0u);
    kt_beg = g0 << 2;
    kt_end = g1 << 2;
}

// Full-rate 24-bit `v_mul_u32_u24` MCG multiply: exact 0-bit-diff vs `(w16 & 0xFFFFu) * 0xCBAC1FEDu`
// across all 65,536 16-bit states, avoiding RDNA4 quarter-rate `v_mul_lo_u32` pipe stalls!
// Precondition: `w16 <= 0xFFFFu` (bits [31:16] == 0).
__device__ __forceinline__ uint32_t exl3_mul_mcg_u24(uint32_t w16) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    uint32_t lo, hi;
    const uint32_t c_lo = 0x00AC1FEDu;
    const uint32_t c_hi = 0x000000CBu;
    // Two single-instruction `asm` statements so `w16` stays live across the first
    // `v_mul_u32_u24` (preventing `%0`/`lo` from clobbering `w16`) and the scheduler
    // can freely interleave across decoded weights.
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(lo) : "s"(c_lo), "v"(w16));
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(hi) : "s"(c_hi), "v"(w16));
    return lo + (hi << 24);
#else
    return (w16 & 0xFFFFu) * 0xCBAC1FEDu;
#endif
}

// Exact bit-level ExLlamaV3 `mcg` codebook decoder (all 65,536 states map to normal FP16 pairs).
__device__ __forceinline__ __half exl3_decode_mcg(uint32_t w16) {
    uint32_t x = exl3_mul_mcg_u24(w16 & 0xFFFFu);
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const __half lo = __ushort_as_half(static_cast<unsigned short>(x & 0xFFFFu));
    const __half hi = __ushort_as_half(static_cast<unsigned short>(x >> 16));
    return __hadd(lo, hi);
}

// Vectorized pair MCG decoder: 2x full-rate `v_mul_u32_u24` + 2x `v_perm_b32` + 1x packed `v_pk_add_f16`!
// 0-bit-diff vs `__halves2half2(exl3_decode_mcg(w_a), exl3_decode_mcg(w_b))` across all 65,536^2 pairs.
// Precondition: `w_a, w_b <= 0xFFFFu`.
__device__ __forceinline__ __half2 exl3_decode_mcg2(uint32_t w_a, uint32_t w_b) {
    const uint32_t xa = (exl3_mul_mcg_u24(w_a) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const uint32_t xb = (exl3_mul_mcg_u24(w_b) & 0x8FFF8FFFu) ^ 0x3B603B60u;
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t lo_pk = __builtin_amdgcn_perm(xb, xa, 0x05040100u);
    const uint32_t hi_pk = __builtin_amdgcn_perm(xb, xa, 0x07060302u);
    return __hadd2(__builtin_bit_cast(__half2, lo_pk), __builtin_bit_cast(__half2, hi_pk));
#else
    const __half ha = __hadd(__ushort_as_half(static_cast<unsigned short>(xa & 0xFFFFu)),
                             __ushort_as_half(static_cast<unsigned short>(xa >> 16)));
    const __half hb = __hadd(__ushort_as_half(static_cast<unsigned short>(xb & 0xFFFFu)),
                             __ushort_as_half(static_cast<unsigned short>(xb >> 16)));
    return __halves2half2(ha, hb);
#endif
}

__device__ __forceinline__ uint32_t exl3_ubfe16(uint32_t src, uint32_t bitpos) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_ubfe(src, bitpos, 16u);
#else
    return (src >> bitpos) & 0xFFFFu;
#endif
}

template <uint32_t K_BITS>
__device__ __forceinline__ void exl3_decode_words_fast(uint32_t a,
                                                       uint32_t b,
                                                       const Exl3LaneMap& lm,
                                                       Exl3Half4& c0_w,
                                                       Exl3Half4& c1_w) {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (K_BITS == 2u) {
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t v32 = __builtin_amdgcn_alignbit(a, b, lm.s2);
#else
        const uint32_t v32 = (lm.s2 == 0u) ? b : ((a << 16) | (b >> 16));
#endif
        w7 = exl3_ubfe16(v32, 0u);
        w6 = exl3_ubfe16(v32, 2u);
        w5 = exl3_ubfe16(v32, 4u);
        w4 = exl3_ubfe16(v32, 6u);
        w3 = exl3_ubfe16(v32, 8u);
        w2 = exl3_ubfe16(v32, 10u);
        w1 = exl3_ubfe16(v32, 12u);
        w0 = exl3_ubfe16(v32, 14u);
    } else {
        // 100% branchless 3-instruction `v_alignbit_b32` funnel shift for all s2 in {0, 8, 16, 24}!
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t lo = __builtin_amdgcn_alignbit(a, b, lm.s2);
        const uint32_t hi = __builtin_amdgcn_alignbit(a >> lm.s2, lo, 12u);
#else
        const uint32_t lo = (lm.s2 == 0u) ? b : ((b >> lm.s2) | (a << (32u - lm.s2)));
        const uint32_t s3 = lm.s2 + 12u;
        const uint32_t hi = (s3 >= 32u) ? (a >> (s3 - 32u))
                                        : ((b >> s3) | (a << (32u - s3)));
#endif
        w7 = exl3_ubfe16(lo, 0u);
        w6 = exl3_ubfe16(lo, 3u);
        w5 = exl3_ubfe16(lo, 6u);
        w4 = exl3_ubfe16(lo, 9u);
        w3 = exl3_ubfe16(hi, 0u);
        w2 = exl3_ubfe16(hi, 3u);
        w1 = exl3_ubfe16(hi, 6u);
        w0 = exl3_ubfe16(hi, 9u);
    }
    c0_w.lo = exl3_decode_mcg2(w0, w1);
    c0_w.hi = exl3_decode_mcg2(w2, w3);
    c1_w.lo = exl3_decode_mcg2(w4, w5);
    c1_w.hi = exl3_decode_mcg2(w6, w7);
}

// Coalesced 1-load-per-lane (`lane < 8*K_BITS`) + wave32 `__shfl` trellis fetch (2.7-4x fewer global loads!).
template <uint32_t K_BITS>
__device__ __forceinline__ uint32_t exl3_load_lane_word(const uint32_t* pw, uint32_t lane) {
    constexpr uint32_t WPT = 8u * K_BITS;
    return (lane < WPT) ? pw[lane] : 0u;
}

template <uint32_t K_BITS>
__device__ __forceinline__ void exl3_decode_shfl_word(uint32_t my_w,
                                                      const Exl3LaneMap& lm,
                                                      Exl3Half4& c0_w,
                                                      Exl3Half4& c1_w) {
    const uint32_t wa = __shfl(my_w, static_cast<int>(lm.idx0), 32);
    const uint32_t wb = __shfl(my_w, static_cast<int>(lm.idx1), 32);
    exl3_decode_words_fast<K_BITS>(wa, wb, lm, c0_w, c1_w);
}

template <uint32_t K_BITS>
__device__ __forceinline__ void exl3_decode_tile_fast(const uint32_t* tile,
                                                      const Exl3LaneMap& lm,
                                                      Exl3Half4& c0_w,
                                                      Exl3Half4& c1_w) {
    exl3_decode_words_fast<K_BITS>(tile[lm.idx0], tile[lm.idx1], lm, c0_w, c1_w);
}

// In-register 128-point Sylvester Walsh-Hadamard transform (scaled by 1/sqrt(128)) across one wave32.
// Lane `l in 0..31` owns elements `4*l + {0, 1, 2, 3}` in `v.{x, y, z, w}`.
__device__ __forceinline__ float4 exl3_had128_sg(float4 v, uint32_t lane) {
    const float s0 = v.x + v.y, d0 = v.x - v.y;
    const float s1 = v.z + v.w, d1 = v.z - v.w;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    #pragma unroll
    for (uint32_t i = 1u; i < 32u; i <<= 1) {
        const float sn = ((lane & i) != 0u) ? -1.0f : 1.0f;
        const float p0 = __shfl_xor(h0, static_cast<int>(i), 32);
        const float p1 = __shfl_xor(h1, static_cast<int>(i), 32);
        const float p2 = __shfl_xor(h2, static_cast<int>(i), 32);
        const float p3 = __shfl_xor(h3, static_cast<int>(i), 32);
        h0 = h0 * sn + p0;
        h1 = h1 * sn + p1;
        h2 = h2 * sn + p2;
        h3 = h3 * sn + p3;
    }
    return make_float4(h0 * kExl3InvSqrt128,
                       h1 * kExl3InvSqrt128,
                       h2 * kExl3InvSqrt128,
                       h3 * kExl3InvSqrt128);
}

__device__ __forceinline__ __half exl3_f32_to_half_safe(float v) {
    if (ink_isnan(v)) {
        return __ushort_as_half(static_cast<unsigned short>(0x7E00u));
    }
    const float clamped = (v > 65504.0f) ? 65504.0f : ((v < -65504.0f) ? -65504.0f : v);
    return __float2half_rn(clamped);
}

__device__ __forceinline__ float4 exl3_load_f16_as_f4(const __half* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL) {
        const uint2 raw = *reinterpret_cast<const uint2*>(p);
        return make_float4(
            __half2float(__ushort_as_half(static_cast<unsigned short>(raw.x & 0xFFFFu))),
            __half2float(__ushort_as_half(static_cast<unsigned short>(raw.x >> 16))),
            __half2float(__ushort_as_half(static_cast<unsigned short>(raw.y & 0xFFFFu))),
            __half2float(__ushort_as_half(static_cast<unsigned short>(raw.y >> 16))));
    }
    return make_float4(__half2float(p[0]), __half2float(p[1]),
                       __half2float(p[2]), __half2float(p[3]));
}

__device__ __forceinline__ float4 exl3_load_bf16_as_f4(const uint16_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL) {
        const uint2 raw = *reinterpret_cast<const uint2*>(p);
        return make_float4(bf_lo(raw.x), bf_hi(raw.x), bf_lo(raw.y), bf_hi(raw.y));
    }
    return make_float4(bf2f(p[0]), bf2f(p[1]), bf2f(p[2]), bf2f(p[3]));
}

__device__ __forceinline__ void exl3_store_f4_as_f16(__half* dst, float4 v) {
    const __half h0 = exl3_f32_to_half_safe(v.x);
    const __half h1 = exl3_f32_to_half_safe(v.y);
    const __half h2 = exl3_f32_to_half_safe(v.z);
    const __half h3 = exl3_f32_to_half_safe(v.w);
    if ((reinterpret_cast<uintptr_t>(dst) & 7ULL) == 0ULL) {
        const uint32_t p0 = static_cast<uint32_t>(__half_as_ushort(h0))
                          | (static_cast<uint32_t>(__half_as_ushort(h1)) << 16);
        const uint32_t p1 = static_cast<uint32_t>(__half_as_ushort(h2))
                          | (static_cast<uint32_t>(__half_as_ushort(h3)) << 16);
        *reinterpret_cast<uint2*>(dst) = make_uint2(p0, p1);
    } else {
        dst[0] = h0; dst[1] = h1; dst[2] = h2; dst[3] = h3;
    }
}

__device__ __forceinline__ void exl3_store_f4_as_bf16(uint16_t* dst, float4 v) {
    const uint16_t b0 = f2bf_rne(v.x);
    const uint16_t b1 = f2bf_rne(v.y);
    const uint16_t b2 = f2bf_rne(v.z);
    const uint16_t b3 = f2bf_rne(v.w);
    if ((reinterpret_cast<uintptr_t>(dst) & 7ULL) == 0ULL) {
        const uint32_t p0 = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        const uint32_t p1 = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16);
        *reinterpret_cast<uint2*>(dst) = make_uint2(p0, p1);
    } else {
        dst[0] = b0; dst[1] = b1; dst[2] = b2; dst[3] = b3;
    }
}

__device__ __forceinline__ __half2 exl3_load_half2(const __half* p) {
    return *reinterpret_cast<const __half2*>(p);
}

__device__ __forceinline__ float exl3_situ_f32(float g_scaled, float u_scaled, float weight_gamma,
                                               float gate_cap, float up_cap) {
    return bf2f(ink_situ_bf16(g_scaled, u_scaled, weight_gamma, gate_cap, up_cap));
}

__device__ __forceinline__ int32_t exl3_tree_step_prev(const uint32_t* tp, int32_t cur) {
    if (cur < 0) return cur - 1;
    const uint32_t w = tp[static_cast<uint32_t>(cur) >> 2];
    const int8_t   p = static_cast<int8_t>((w >> ((static_cast<uint32_t>(cur) & 3u) * 8u)) & 0xFFu);
    return (p < 0) ? -1 : static_cast<int32_t>(p);
}

// ============================================================================
// 0. G0 Diagnostic Kernel: Exhaustive 65,536-State MCG Codebook Verification
// ============================================================================
__global__ void exl3_decode_mcg_verify_kernel(float* out_f32) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 65536u) return;
    out_f32[idx] = __half2float(exl3_decode_mcg(idx));
}

// Pure workgroup LDS-only barrier on gfx1201 (`s_wait_dscnt 0` + `s_barrier_signal/wait`),
// avoiding `__syncthreads()`'s `global_inv scope:SCOPE_SE` L0/L1 cache invalidation!
__device__ __forceinline__ void exl3_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// ============================================================================
// 1. Graph-Safe Option A Union Builder & Prefill Pair Grouper / Gather / Combine
// ============================================================================
__global__ __launch_bounds__(128) void exl3_build_union_kernel(const int32_t* __restrict__ expert_ids,
                                                               uint8_t* __restrict__       union_buf,
                                                               uint32_t* __restrict__      d_u_count,
                                                               uint32_t                    num_rows,
                                                               uint32_t                    num_experts,
                                                               uint32_t                    topk) {
    __shared__ int32_t  s_ids[128];
    __shared__ uint32_t s_sg_sum[4];
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t R    = (num_rows < 16u) ? num_rows : 16u;
    const uint32_t E    = (num_experts < 128u) ? num_experts : 128u;
    const uint32_t RK   = R * topk;
    const bool use_lds  = (RK <= 128u);

    if (use_lds && tid < RK) s_ids[tid] = expert_ids[tid];
    exl3_lds_barrier();
    auto get_id = [&](uint32_t idx) -> int32_t { return use_lds ? s_ids[idx] : expert_ids[idx]; };

    uint32_t max_dup   = 0u;
    uint32_t row_mask0 = 0u;
    uint32_t s0 = 0xFFFFFFFFu, s1 = 0xFFFFFFFFu, s2 = 0xFFFFFFFFu, s3 = 0xFFFFFFFFu;
    if (tid < E) {
        const int32_t my_e = static_cast<int32_t>(tid);
        for (uint32_t r = 0u; r < R; ++r) {
            uint32_t dup = 0u;
            const uint32_t base = r * topk;
            for (uint32_t k = 0u; k < topk; ++k) {
                if (get_id(base + k) == my_e) {
                    if (dup == 0u) {
                        row_mask0 |= (1u << r);
                        const uint32_t sh  = (r & 3u) * 8u;
                        const uint32_t clr = ~(0xFFu << sh);
                        const uint32_t val = (k & 0xFFu) << sh;
                        if (r < 4u)       s0 = (s0 & clr) | val;
                        else if (r < 8u)  s1 = (s1 & clr) | val;
                        else if (r < 12u) s2 = (s2 & clr) | val;
                        else              s3 = (s3 & clr) | val;
                    }
                    ++dup;
                }
            }
            if (dup > max_dup) max_dup = dup;
        }
    }

    const uint32_t sg_pre = wave32_excl_scan_u32(max_dup, lane);
    const uint32_t sg_tot = wave32_sum_u32(max_dup);
    if (lane == 0u) s_sg_sum[sg] = sg_tot;
    exl3_lds_barrier();

    uint32_t sg_base = 0u, acc = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (s < sg) sg_base += s_sg_sum[s];
        acc += s_sg_sum[s];
    }
    const uint32_t out_base = sg_base + sg_pre;

    if (tid == 0u) {
        auto* hdr     = reinterpret_cast<UnionTableHeader*>(union_buf);
        hdr->u_count  = acc;
        hdr->num_rows = R;
        hdr->pad[0]   = 0u;
        hdr->pad[1]   = 0u;
        if (d_u_count != nullptr) *d_u_count = acc;
    }

    if (tid < E && max_dup > 0u) {
        auto* entries = reinterpret_cast<UnionEntry*>(union_buf + sizeof(UnionTableHeader));
        if (out_base < 128u) {
            UnionEntry& dst = entries[out_base];
            dst.expert_id   = tid;
            dst.row_mask    = row_mask0;
            auto* sp        = reinterpret_cast<uint32_t*>(dst.slot_for_row);
            sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3;
        }
        if (__builtin_expect(max_dup > 1u, 0)) {
            const int32_t my_e = static_cast<int32_t>(tid);
            for (uint32_t occ = 1u; occ < max_dup; ++occ) {
                uint32_t rm = 0u;
                uint32_t o0 = 0xFFFFFFFFu, o1 = 0xFFFFFFFFu, o2 = 0xFFFFFFFFu, o3 = 0xFFFFFFFFu;
                for (uint32_t r = 0u; r < R; ++r) {
                    uint32_t seen = 0u;
                    const uint32_t base = r * topk;
                    for (uint32_t k = 0u; k < topk; ++k) {
                        if (get_id(base + k) == my_e) {
                            if (seen == occ) {
                                rm |= (1u << r);
                                const uint32_t sh  = (r & 3u) * 8u;
                                const uint32_t clr = ~(0xFFu << sh);
                                const uint32_t val = (k & 0xFFu) << sh;
                                if (r < 4u)       o0 = (o0 & clr) | val;
                                else if (r < 8u)  o1 = (o1 & clr) | val;
                                else if (r < 12u) o2 = (o2 & clr) | val;
                                else              o3 = (o3 & clr) | val;
                                break;
                            }
                            ++seen;
                        }
                    }
                }
                const uint32_t idx = out_base + occ;
                if (idx < 128u) {
                    UnionEntry& dst = entries[idx];
                    dst.expert_id   = tid;
                    dst.row_mask    = rm;
                    auto* sp        = reinterpret_cast<uint32_t*>(dst.slot_for_row);
                    sp[0] = o0; sp[1] = o1; sp[2] = o2; sp[3] = o3;
                }
            }
        }
    }
}

__global__ void exl3_group_pairs_kernel(const int32_t* expert_ids,
                                        int32_t*       pairs,
                                        int32_t*       inv_perm,
                                        int32_t*       off,
                                        uint32_t       num_rows,
                                        uint32_t       num_experts,
                                        uint32_t       topk) {
    __shared__ uint32_t sg_hist[8][128];
    __shared__ uint32_t sg_off[8][128];
    __shared__ uint32_t s_sg_tot[4];

    const uint32_t tid  = threadIdx.x; // 0..255
    const uint32_t sg   = tid >> 5;    // 0..7
    const uint32_t lane = tid & 31u;
    const uint32_t E    = (num_experts < 128u) ? num_experts : 128u;
    const uint32_t P    = num_rows * topk;

    for (uint32_t i = tid; i < 8u * 128u; i += 256u) {
        sg_hist[i >> 7][i & 127u] = 0u;
    }
    __syncthreads();

    const uint32_t chunk   = (P + 7u) >> 3;
    const uint32_t i_start = sg * chunk;
    const uint32_t i_end   = (i_start + chunk < P) ? (i_start + chunk) : P;

    for (uint32_t i = i_start + lane; i < i_end; i += kWaveSize) {
        const int32_t id = expert_ids[i];
        if (id >= 0 && static_cast<uint32_t>(id) < E) {
            atomicAdd(&sg_hist[sg][static_cast<uint32_t>(id)], 1u);
        } else if (inv_perm != nullptr) {
            inv_perm[i] = -1;
        }
    }
    __syncthreads();

    uint32_t sg_pre[8];
    uint32_t pre_o = 0u;
    if (tid < 128u) {
        uint32_t c = 0u;
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            sg_pre[s] = c;
            c += (tid < E) ? sg_hist[s][tid] : 0u;
        }
        pre_o = wave32_excl_scan_u32(c, lane);
        const uint32_t tot_o = wave32_sum_u32(c);
        if (lane == 0u) s_sg_tot[sg] = tot_o;
    }
    __syncthreads();

    if (tid < 128u) {
        uint32_t base_o = 0u, all_o = 0u;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (s < sg) base_o += s_sg_tot[s];
            all_o += s_sg_tot[s];
        }
        const uint32_t o_e = base_o + pre_o;
        if (tid < E) {
            off[tid] = static_cast<int32_t>(o_e);
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                sg_off[s][tid] = o_e + sg_pre[s];
            }
        }
        if (tid == 0u) off[E] = static_cast<int32_t>(all_o);
    }
    __syncthreads();

    for (uint32_t base = i_start; base < i_end; base += kWaveSize) {
        const uint32_t i      = base + lane;
        const int32_t  id_raw = (i < i_end) ? expert_ids[i] : -1;
        const int32_t  id     = (id_raw >= 0 && static_cast<uint32_t>(id_raw) < E) ? id_raw : -1;
        uint32_t my_rank = 0u, tot = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            const int32_t other = __shfl(id, static_cast<int>(j), 32);
            const bool eq = (id >= 0) && (other == id);
            my_rank += static_cast<uint32_t>(eq && (j < lane));
            tot     += static_cast<uint32_t>(eq);
        }
        const uint32_t dst_base = (id >= 0) ? sg_off[sg][static_cast<uint32_t>(id)] : 0u;
        __builtin_amdgcn_wave_barrier();
        if (id >= 0) {
            const uint32_t dst = dst_base + my_rank;
            pairs[dst] = static_cast<int32_t>(i);
            if (inv_perm != nullptr) inv_perm[i] = static_cast<int32_t>(dst);
            if (my_rank + 1u == tot) {
                sg_off[sg][static_cast<uint32_t>(id)] = dst_base + tot;
            }
        }
        __builtin_amdgcn_wave_barrier();
    }
}

__global__ void exl3_gather_x_wts_kernel(const uint16_t* mlp_in,
                                         const float*    expert_wts,
                                         const int32_t*  pairs,
                                         uint16_t*       x_sorted,
                                         float*          wts_sorted,
                                         uint32_t        total_pairs,
                                         uint32_t        hidden_size,
                                         uint32_t        topk) {
    const uint32_t idx = blockIdx.x;
    if (idx >= total_pairs) return;
    const uint32_t pr  = static_cast<uint32_t>(pairs[idx]);
    const uint32_t row = pr / topk;
    if (threadIdx.x == 0u) wts_sorted[idx] = expert_wts[pr];
    const uint16_t* src = mlp_in   + static_cast<uint64_t>(row) * hidden_size;
    uint16_t*       dst = x_sorted + static_cast<uint64_t>(idx) * hidden_size;
    for (uint32_t c = threadIdx.x; c < hidden_size; c += blockDim.x) {
        dst[c] = src[c];
    }
}

__global__ __launch_bounds__(256) void exl3_combine_prefill_vec8_kernel(const uint16_t* __restrict__ y_pair,
                                                                        const int32_t* __restrict__  expert_ids,
                                                                        uint16_t* __restrict__       out_moe,
                                                                        uint32_t                     num_rows,
                                                                        uint32_t                     hidden_size,
                                                                        uint32_t                     num_experts,
                                                                        uint32_t                     topk) {
    const uint32_t h8    = hidden_size >> 3;
    const uint64_t total = static_cast<uint64_t>(num_rows) * h8;
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t r  = static_cast<uint32_t>(idx / h8);
    const uint32_t c8 = static_cast<uint32_t>(idx - static_cast<uint64_t>(r) * h8);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    const uint4* __restrict__ yp4   = reinterpret_cast<const uint4*>(y_pair);
    const int32_t* __restrict__ idr = expert_ids + static_cast<uint64_t>(r) * topk;
    for (uint32_t k = 0u; k < topk; ++k) {
        const int32_t id = idr[k];
        if (id < 0 || static_cast<uint32_t>(id) >= num_experts) continue;
        const uint4 v = yp4[(static_cast<uint64_t>(r) * topk + k) * h8 + c8];
        s0 += bf_lo(v.x); s1 += bf_hi(v.x);
        s2 += bf_lo(v.y); s3 += bf_hi(v.y);
        s4 += bf_lo(v.z); s5 += bf_hi(v.z);
        s6 += bf_lo(v.w); s7 += bf_hi(v.w);
    }
    reinterpret_cast<uint4*>(out_moe)[idx] = make_uint4(
        bf_pack2(s0, s1), bf_pack2(s2, s3), bf_pack2(s4, s5), bf_pack2(s6, s7));
}

__global__ __launch_bounds__(256) void exl3_combine_prefill_kernel(const uint16_t* __restrict__ y_pair,
                                                                   const int32_t* __restrict__  expert_ids,
                                                                   uint16_t* __restrict__       out_moe,
                                                                   uint32_t                     num_rows,
                                                                   uint32_t                     hidden_size,
                                                                   uint32_t                     num_experts,
                                                                   uint32_t                     topk) {
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(num_rows) * hidden_size;
    if (idx >= total) return;
    const uint32_t r = static_cast<uint32_t>(idx / hidden_size);
    const uint32_t c = static_cast<uint32_t>(idx - static_cast<uint64_t>(r) * hidden_size);

    float sum_c = 0.0f;
    for (uint32_t k = 0u; k < topk; ++k) {
        const int32_t id = expert_ids[static_cast<uint64_t>(r) * topk + k];
        if (id < 0 || static_cast<uint32_t>(id) >= num_experts) continue;
        sum_c += bf2f(y_pair[(static_cast<uint64_t>(r) * topk + k) * hidden_size + c]);
    }
    out_moe[idx] = f2bf_rne(sum_c);
}

// ============================================================================
// 2. Dual-Stream Input Pre-Rotation: `x [R, H]` BF16 -> `x_rot [2, R, H]` FP16 / BF16
//    - R == 1 fast path: 1 wave/WG (`dim3(H/128, 1, 1)`, block 32 -> ~2 us, 0 idle waves!)
//    - R >= 2 general:   8 waves/WG (`dim3(H/128, ceil_div(R, 8), 1)`, block 256)
// ============================================================================
__global__ __launch_bounds__(32) void exl3_had128_in_dual_r1_f16_kernel(const uint16_t* __restrict__ x,
                                                                        const __half* __restrict__   suh_13,
                                                                        __half* __restrict__         x_rot_out,
                                                                        uint32_t                     hidden_size) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col  = blockIdx.x * 128u + lane * 4u;
    if (col + 3u >= hidden_size) return;

    const float4 vx  = exl3_load_bf16_as_f4(x + col);
    const float4 sh0 = exl3_load_f16_as_f4(suh_13 + col);
    const float4 sh1 = exl3_load_f16_as_f4(suh_13 + static_cast<uint64_t>(hidden_size) + col);

    const float4 h0 = exl3_had128_sg(make_float4(vx.x * sh0.x, vx.y * sh0.y, vx.z * sh0.z, vx.w * sh0.w), lane);
    const float4 h1 = exl3_had128_sg(make_float4(vx.x * sh1.x, vx.y * sh1.y, vx.z * sh1.z, vx.w * sh1.w), lane);

    exl3_store_f4_as_f16(x_rot_out + col, h0);
    exl3_store_f4_as_f16(x_rot_out + static_cast<uint64_t>(hidden_size) + col, h1);
}

template <bool OUT_BF16>
__global__ __launch_bounds__(256) void exl3_had128_in_dual_kernel(const uint16_t* __restrict__ x,
                                                                  const __half* __restrict__   suh_13,
                                                                  void* __restrict__           x_rot_out,
                                                                  uint32_t                     num_rows,
                                                                  uint32_t                     hidden_size) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.y * 8u + sg;
    const uint32_t col  = blockIdx.x * 128u + lane * 4u;
    if (row >= num_rows || col + 3u >= hidden_size) return;

    const float4 vx  = exl3_load_bf16_as_f4(x + static_cast<uint64_t>(row) * hidden_size + col);
    const float4 sh0 = exl3_load_f16_as_f4(suh_13 + col);
    const float4 sh1 = exl3_load_f16_as_f4(suh_13 + static_cast<uint64_t>(hidden_size) + col);

    const float4 h0 = exl3_had128_sg(make_float4(vx.x * sh0.x, vx.y * sh0.y, vx.z * sh0.z, vx.w * sh0.w), lane);
    const float4 h1 = exl3_had128_sg(make_float4(vx.x * sh1.x, vx.y * sh1.y, vx.z * sh1.z, vx.w * sh1.w), lane);

    const uint64_t o0 = static_cast<uint64_t>(row) * hidden_size + col;
    const uint64_t o1 = (static_cast<uint64_t>(num_rows) + row) * hidden_size + col;
    if constexpr (OUT_BF16) {
        auto* dst = static_cast<uint16_t*>(x_rot_out);
        exl3_store_f4_as_bf16(dst + o0, h0);
        exl3_store_f4_as_bf16(dst + o1, h1);
    } else {
        auto* dst = static_cast<__half*>(x_rot_out);
        exl3_store_f4_as_f16(dst + o0, h0);
        exl3_store_f4_as_f16(dst + o1, h1);
    }
}

// ============================================================================
// 3a. Phase 4 Pre-Rotated Split-K (`SK = 4`) R = 1 Decode `w13` & `w2`
//     - Eliminates 72x redundant H128(x * suh_13) AND 72/144-WG tail quantization!
//     - Grid = 576 WGs = EXACT 9.0 WGs/CU across 64 CUs, ZERO LDS, ZERO barriers,
//       1-load-per-lane coalesced trellis fetch + `v_mul_u32_u24` + `v_alignbit` + `v_pk_add_f16`!
//     - STRICT 0-BIT-DIFF vs `w13_r1_fhad`, `w2_r1`, and `R=2..16` `union`!
// ============================================================================
template <uint32_t K_BITS>
__global__ __launch_bounds__(256, 3) void exl3_moe_w13_r1_prerot_splitk_kernel(
    const __half* __restrict__   x_rot,
    const int32_t* __restrict__  expert_ids,
    const uint32_t* __restrict__ w13,
    float* __restrict__          partials,
    Exl3SimtParams               p) {
    const uint32_t k_slot = blockIdx.x;
    const uint32_t nb     = blockIdx.y >> 1;
    const uint32_t pass   = blockIdx.y & 1u; // 0 = gate, 1 = up
    const uint32_t sk     = blockIdx.z;      // 0..3
    const uint32_t H      = p.hidden_size;
    const uint32_t I      = p.inter_size;
    const uint32_t nb_gu  = I >> 7;
    if (k_slot >= p.topk || nb >= nb_gu || sk >= 4u) return;

    const int32_t eid = expert_ids[k_slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= p.num_experts) return;
    const uint32_t e = static_cast<uint32_t>(eid);

    const uint32_t sg   = threadIdx.x >> 5;   // 0..7 output 16-col tile
    const uint32_t lane = threadIdx.x & 31u;  // 0..31

    constexpr uint32_t WPT = 8u * K_BITS;
    const uint32_t kt_gu   = H >> 4;
    uint32_t kt_beg = 0u, kt_end = 0u;
    exl3_splitk_range(kt_gu, sk, kt_beg, kt_end);

    const uint32_t c0 = lane >> 2;
    const uint32_t c1 = c0 + 8u;
    float a0 = 0.0f, a1 = 0.0f;

    if (kt_beg < kt_end) {
        const uint64_t base   = ((((static_cast<uint64_t>(e) * nb_gu + nb) * 2ULL + pass) * kt_gu + kt_beg) * 8ULL + sg) * WPT;
        const uint64_t stride = 8ULL * WPT;
        const Exl3LaneMap lm  = exl3_make_lane_map<K_BITS>(lane);
        const uint32_t r0     = (lane & 3u) * 2u;
        const uint32_t r2     = r0 + 8u;

        const __half* __restrict__   xr = x_rot + static_cast<uint64_t>(pass) * H;
        const uint32_t* __restrict__ pw = w13 + base;

        uint32_t my_w = exl3_load_lane_word<K_BITS>(pw, lane);
        pw += stride;
        for (uint32_t kt = kt_beg; kt < kt_end; kt += 4u) {
            __half2 h0 = __float2half2_rn(0.0f);
            __half2 h1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                uint32_t my_w_n = 0u;
                if (u < 3u || (kt + 4u < kt_end)) {
                    my_w_n = exl3_load_lane_word<K_BITS>(pw, lane);
                    pw += stride;
                }
                const uint32_t k0 = (kt + u) << 4;
                const __half2 xlo = exl3_load_half2(xr + k0 + r0);
                const __half2 xhi = exl3_load_half2(xr + k0 + r2);
                Exl3Half4 w0, w1;
                exl3_decode_shfl_word<K_BITS>(my_w, lm, w0, w1);
                h0 = __hfma2(w0.lo, xlo, __hfma2(w0.hi, xhi, h0));
                h1 = __hfma2(w1.lo, xlo, __hfma2(w1.hi, xhi, h1));
                my_w = my_w_n;
            }
            a0 += __half2float(__low2half(h0)) + __half2float(__high2half(h0));
            a1 += __half2float(__low2half(h1)) + __half2float(__high2half(h1));
        }

        a0 += __shfl_xor(a0, 1, 32);
        a0 += __shfl_xor(a0, 2, 32);
        a1 += __shfl_xor(a1, 1, 32);
        a1 += __shfl_xor(a1, 2, 32);
    }

    if ((lane & 3u) == 0u) {
        const uint64_t p_base = (static_cast<uint64_t>(k_slot * 2u + pass) * 4ULL + sk) * I + nb * 128u + sg * 16u;
        partials[p_base + c0] = a0;
        partials[p_base + c1] = a1;
    }
}

__global__ __launch_bounds__(64) void exl3_moe_w13_r1_epilogue_kernel(
    const float* __restrict__   partials,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__   expert_wts,
    const __half* __restrict__  svh_13,
    const __half* __restrict__  suh_dn,
    __half* __restrict__        mid_rot,
    Exl3SimtParams              p) {
    alignas(16) __shared__ float s_out[256]; // [2, 128] (1 KiB)

    const uint32_t k_slot = blockIdx.x;
    const uint32_t nb     = blockIdx.y;
    const uint32_t I      = p.inter_size;
    if (k_slot >= p.topk || nb * 128u >= I) return;

    const int32_t eid = expert_ids[k_slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= p.num_experts) return;
    const uint32_t e = static_cast<uint32_t>(eid);

    const uint32_t sg   = threadIdx.x >> 5;  // 0 = gate, 1 = up
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col  = lane * 4u;

    const uint64_t base0 = (static_cast<uint64_t>(k_slot * 2u + sg) * 4ULL) * I + nb * 128u + col;
    const float4 p0 = *reinterpret_cast<const float4*>(partials + base0 + 0ULL * I);
    const float4 p1 = *reinterpret_cast<const float4*>(partials + base0 + 1ULL * I);
    const float4 p2 = *reinterpret_cast<const float4*>(partials + base0 + 2ULL * I);
    const float4 p3 = *reinterpret_cast<const float4*>(partials + base0 + 3ULL * I);

    const float4 raw = make_float4(
        (((p0.x + p1.x) + p2.x) + p3.x),
        (((p0.y + p1.y) + p2.y) + p3.y),
        (((p0.z + p1.z) + p2.z) + p3.z),
        (((p0.w + p1.w) + p2.w) + p3.w));
    const float4 h  = exl3_had128_sg(raw, lane);
    const float4 sv = exl3_load_f16_as_f4(svh_13 + (static_cast<uint64_t>(e) * 2ULL + sg) * I + nb * 128u + col);
    float* so = s_out + sg * 128u;
    so[col + 0u] = h.x * sv.x;
    so[col + 1u] = h.y * sv.y;
    so[col + 2u] = h.z * sv.z;
    so[col + 3u] = h.w * sv.w;
    exl3_lds_barrier();

    if (sg == 0u) {
        const float  wt  = expert_wts[k_slot];
        const float4 sd  = exl3_load_f16_as_f4(suh_dn + static_cast<uint64_t>(e) * I + nb * 128u + col);
        const float4 act = make_float4(
            exl3_situ_f32(s_out[col + 0u], s_out[128u + col + 0u], wt, p.gate_cap, p.up_cap) * sd.x,
            exl3_situ_f32(s_out[col + 1u], s_out[128u + col + 1u], wt, p.gate_cap, p.up_cap) * sd.y,
            exl3_situ_f32(s_out[col + 2u], s_out[128u + col + 2u], wt, p.gate_cap, p.up_cap) * sd.z,
            exl3_situ_f32(s_out[col + 3u], s_out[128u + col + 3u], wt, p.gate_cap, p.up_cap) * sd.w);
        const float4 rot = exl3_had128_sg(act, lane);
        exl3_store_f4_as_f16(mid_rot + static_cast<uint64_t>(k_slot) * I + nb * 128u + col, rot);
    }
}

template <uint32_t K_BITS>
__global__ __launch_bounds__(256, 3) void exl3_moe_w2_r1_splitk_kernel(
    const __half* __restrict__   mid_rot,
    const int32_t* __restrict__  expert_ids,
    const uint32_t* __restrict__ w2,
    float* __restrict__          partials,
    Exl3SimtParams               p) {
    const uint32_t k_slot = blockIdx.x;
    const uint32_t nb     = blockIdx.y;
    const uint32_t sk     = blockIdx.z;
    const uint32_t H      = p.hidden_size;
    const uint32_t I      = p.inter_size;
    const uint32_t nb_dn  = H >> 7;
    if (k_slot >= p.topk || nb >= nb_dn || sk >= 4u) return;

    const int32_t eid = expert_ids[k_slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= p.num_experts) return;
    const uint32_t e = static_cast<uint32_t>(eid);

    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    constexpr uint32_t WPT = 8u * K_BITS;
    const uint32_t kt_dn   = I >> 4;
    uint32_t kt_beg = 0u, kt_end = 0u;
    exl3_splitk_range(kt_dn, sk, kt_beg, kt_end);

    const uint32_t c0 = lane >> 2;
    const uint32_t c1 = c0 + 8u;
    float a0 = 0.0f, a1 = 0.0f;

    if (kt_beg < kt_end) {
        const uint64_t base_d = (((static_cast<uint64_t>(e) * nb_dn + nb) * kt_dn + kt_beg) * 8ULL + sg) * WPT;
        const uint64_t stride = 8ULL * WPT;
        const Exl3LaneMap lm  = exl3_make_lane_map<K_BITS>(lane);
        const uint32_t r0     = (lane & 3u) * 2u;
        const uint32_t r2     = r0 + 8u;

        const __half* __restrict__   mr = mid_rot + static_cast<uint64_t>(k_slot) * I;
        const uint32_t* __restrict__ pd = w2 + base_d;

        uint32_t my_w = exl3_load_lane_word<K_BITS>(pd, lane);
        pd += stride;
        for (uint32_t kt = kt_beg; kt < kt_end; kt += 4u) {
            __half2 h0 = __float2half2_rn(0.0f);
            __half2 h1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                uint32_t my_w_n = 0u;
                if (u < 3u || (kt + 4u < kt_end)) {
                    my_w_n = exl3_load_lane_word<K_BITS>(pd, lane);
                    pd += stride;
                }
                const uint32_t k0 = (kt + u) << 4;
                const __half2 xlo = exl3_load_half2(mr + k0 + r0);
                const __half2 xhi = exl3_load_half2(mr + k0 + r2);
                Exl3Half4 wd0, wd1;
                exl3_decode_shfl_word<K_BITS>(my_w, lm, wd0, wd1);
                h0 = __hfma2(wd0.lo, xlo, __hfma2(wd0.hi, xhi, h0));
                h1 = __hfma2(wd1.lo, xlo, __hfma2(wd1.hi, xhi, h1));
                my_w = my_w_n;
            }
            a0 += __half2float(__low2half(h0)) + __half2float(__high2half(h0));
            a1 += __half2float(__low2half(h1)) + __half2float(__high2half(h1));
        }

        a0 += __shfl_xor(a0, 1, 32);
        a0 += __shfl_xor(a0, 2, 32);
        a1 += __shfl_xor(a1, 1, 32);
        a1 += __shfl_xor(a1, 2, 32);
    }

    if ((lane & 3u) == 0u) {
        const uint64_t p_base = (static_cast<uint64_t>(k_slot) * 4ULL + sk) * H + nb * 128u + sg * 16u;
        partials[p_base + c0] = a0;
        partials[p_base + c1] = a1;
    }
}

__global__ __launch_bounds__(32) void exl3_moe_w2_r1_epilogue_kernel(
    const float* __restrict__   partials,
    const int32_t* __restrict__ expert_ids,
    const __half* __restrict__  svh_dn,
    uint16_t* __restrict__      y_pair,
    Exl3SimtParams              p) {
    const uint32_t k_slot = blockIdx.x;
    const uint32_t nb     = blockIdx.y;
    const uint32_t H      = p.hidden_size;
    if (k_slot >= p.topk || nb * 128u >= H) return;

    const int32_t eid = expert_ids[k_slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= p.num_experts) return;
    const uint32_t e = static_cast<uint32_t>(eid);

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col  = lane * 4u;

    const uint64_t base0 = (static_cast<uint64_t>(k_slot) * 4ULL) * H + nb * 128u + col;
    const float4 p0 = *reinterpret_cast<const float4*>(partials + base0 + 0ULL * H);
    const float4 p1 = *reinterpret_cast<const float4*>(partials + base0 + 1ULL * H);
    const float4 p2 = *reinterpret_cast<const float4*>(partials + base0 + 2ULL * H);
    const float4 p3 = *reinterpret_cast<const float4*>(partials + base0 + 3ULL * H);

    const float4 raw = make_float4(
        (((p0.x + p1.x) + p2.x) + p3.x),
        (((p0.y + p1.y) + p2.y) + p3.y),
        (((p0.z + p1.z) + p2.z) + p3.z),
        (((p0.w + p1.w) + p2.w) + p3.w));
    const float4 h  = exl3_had128_sg(raw, lane);
    const float4 sv = exl3_load_f16_as_f4(svh_dn + static_cast<uint64_t>(e) * H + nb * 128u + col);
    exl3_store_f4_as_bf16(y_pair + static_cast<uint64_t>(k_slot) * H + nb * 128u + col,
                          make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w));
}

// ============================================================================
// 3b. Standalone R = 1 Decode Fused-Had128 `w13` (16 waves = 512 threads)
//     Synchronized 4-slice `exl3_splitk_range` order -> STRICT 0-BIT-DIFF vs `r1_prerot` & `union`!
// ============================================================================
template <uint32_t K_BITS>
__global__ __launch_bounds__(512) void exl3_moe_w13_r1_fhad_kernel(const uint16_t* __restrict__ x,
                                                                   const __half* __restrict__   suh_13,
                                                                   const int32_t* __restrict__  expert_ids,
                                                                   const float* __restrict__    expert_wts,
                                                                   const uint32_t* __restrict__ w13,
                                                                   const __half* __restrict__   svh_13,
                                                                   const __half* __restrict__   suh_dn,
                                                                   __half* __restrict__         mid_rot,
                                                                   Exl3SimtParams               p) {
    alignas(16) __shared__ __half s_x[4608];   // [2, H <= 2304] (9 KiB LDS)
    alignas(16) __shared__ float  s_out[256];  // [2, 128]       (1 KiB LDS)

    const uint32_t k_slot = blockIdx.x;
    const uint32_t nb     = blockIdx.y;
    const uint32_t H      = p.hidden_size;
    const uint32_t I      = p.inter_size;
    if (k_slot >= p.topk || nb * 128u >= I) return;

    const int32_t eid = expert_ids[k_slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= p.num_experts) return;
    const uint32_t e = static_cast<uint32_t>(eid);

    const uint32_t sg   = threadIdx.x >> 5;   // 0..15
    const uint32_t lane = threadIdx.x & 31u;  // 0..31

    const uint32_t n_blk = H >> 7;
    for (uint32_t blk = sg; blk < n_blk; blk += 16u) {
        const uint32_t col = blk * 128u + lane * 4u;
        const float4 vx  = exl3_load_bf16_as_f4(x + col);
        const float4 sh0 = exl3_load_f16_as_f4(suh_13 + col);
        const float4 sh1 = exl3_load_f16_as_f4(suh_13 + static_cast<uint64_t>(H) + col);
        const float4 h0  = exl3_had128_sg(make_float4(vx.x * sh0.x, vx.y * sh0.y, vx.z * sh0.z, vx.w * sh0.w), lane);
        const float4 h1  = exl3_had128_sg(make_float4(vx.x * sh1.x, vx.y * sh1.y, vx.z * sh1.z, vx.w * sh1.w), lane);
        exl3_store_f4_as_f16(s_x + col,     h0);
        exl3_store_f4_as_f16(s_x + H + col, h1);
    }
    exl3_lds_barrier();

    const uint32_t sg_p = sg >> 3;  // 0 = gate, 1 = up
    const uint32_t sg_c = sg & 7u;  // 0..7 output 16-col tile
    constexpr uint32_t WPT = 8u * K_BITS;
    const uint32_t kt_gu   = H >> 4;
    const uint32_t nb_gu   = I >> 7;
    const uint64_t base    = ((((static_cast<uint64_t>(e) * nb_gu + nb) * 2ULL + sg_p) * kt_gu) * 8ULL + sg_c) * WPT;
    const uint64_t stride  = 8ULL * WPT;

    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    const uint32_t r0 = (lane & 3u) * 2u;
    const uint32_t r2 = r0 + 8u;
    const uint32_t c0 = lane >> 2;
    const uint32_t c1 = c0 + 8u;

    const __half* sx = s_x + sg_p * H;
    float p0_sk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float p1_sk[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (uint32_t sk = 0u; sk < 4u; ++sk) {
        uint32_t kt_beg = 0u, kt_end = 0u;
        exl3_splitk_range(kt_gu, sk, kt_beg, kt_end);
        if (kt_beg >= kt_end) continue;
        const uint32_t* pw = w13 + base + static_cast<uint64_t>(kt_beg) * stride;
        float a0 = 0.0f, a1 = 0.0f;
        uint32_t my_w = exl3_load_lane_word<K_BITS>(pw, lane);
        pw += stride;
        for (uint32_t kt = kt_beg; kt < kt_end; kt += 4u) {
            __half2 h0 = __float2half2_rn(0.0f);
            __half2 h1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                uint32_t my_w_n = 0u;
                if (u < 3u || (kt + 4u < kt_end)) {
                    my_w_n = exl3_load_lane_word<K_BITS>(pw, lane);
                    pw += stride;
                }
                const uint32_t k0 = (kt + u) << 4;
                const __half2 xlo = exl3_load_half2(sx + k0 + r0);
                const __half2 xhi = exl3_load_half2(sx + k0 + r2);
                Exl3Half4 w0, w1;
                exl3_decode_shfl_word<K_BITS>(my_w, lm, w0, w1);
                h0 = __hfma2(w0.lo, xlo, __hfma2(w0.hi, xhi, h0));
                h1 = __hfma2(w1.lo, xlo, __hfma2(w1.hi, xhi, h1));
                my_w = my_w_n;
            }
            a0 += __half2float(__low2half(h0)) + __half2float(__high2half(h0));
            a1 += __half2float(__low2half(h1)) + __half2float(__high2half(h1));
        }
        a0 += __shfl_xor(a0, 1, 32);
        a0 += __shfl_xor(a0, 2, 32);
        a1 += __shfl_xor(a1, 1, 32);
        a1 += __shfl_xor(a1, 2, 32);
        p0_sk[sk] = a0;
        p1_sk[sk] = a1;
    }

    if ((lane & 3u) == 0u) {
        s_out[sg_p * 128u + sg_c * 16u + c0] = (((p0_sk[0] + p0_sk[1]) + p0_sk[2]) + p0_sk[3]);
        s_out[sg_p * 128u + sg_c * 16u + c1] = (((p1_sk[0] + p1_sk[1]) + p1_sk[2]) + p1_sk[3]);
    }
    exl3_lds_barrier();

    if (sg < 2u) {
        const uint32_t col = lane * 4u;
        float* so = s_out + sg * 128u;
        const float4 h  = exl3_had128_sg(make_float4(so[col], so[col + 1u], so[col + 2u], so[col + 3u]), lane);
        const float4 sv = exl3_load_f16_as_f4(svh_13 + (static_cast<uint64_t>(e) * 2ULL + sg) * I + nb * 128u + col);
        so[col + 0u] = h.x * sv.x;
        so[col + 1u] = h.y * sv.y;
        so[col + 2u] = h.z * sv.z;
        so[col + 3u] = h.w * sv.w;
    }
    exl3_lds_barrier();

    if (sg == 0u) {
        const uint32_t col = lane * 4u;
        const float    wt  = expert_wts[k_slot];
        const float4   sd  = exl3_load_f16_as_f4(suh_dn + static_cast<uint64_t>(e) * I + nb * 128u + col);
        const float4 act = make_float4(
            exl3_situ_f32(s_out[col + 0u], s_out[128u + col + 0u], wt, p.gate_cap, p.up_cap) * sd.x,
            exl3_situ_f32(s_out[col + 1u], s_out[128u + col + 1u], wt, p.gate_cap, p.up_cap) * sd.y,
            exl3_situ_f32(s_out[col + 2u], s_out[128u + col + 2u], wt, p.gate_cap, p.up_cap) * sd.z,
            exl3_situ_f32(s_out[col + 3u], s_out[128u + col + 3u], wt, p.gate_cap, p.up_cap) * sd.w
        );
        const float4 rot = exl3_had128_sg(act, lane);
        exl3_store_f4_as_f16(mid_rot + static_cast<uint64_t>(k_slot) * I + nb * 128u + col, rot);
    }
}

// ============================================================================
// 4. Standalone R = 1 Decode `w2` (8 waves = 256 threads)
//    Synchronized 4-slice `exl3_splitk_range` order -> STRICT 0-BIT-DIFF vs `w2_r1_splitk` & `union`!
// ============================================================================
template <uint32_t K_BITS>
__global__ __launch_bounds__(256) void exl3_moe_w2_r1_kernel(const __half* __restrict__   mid_rot,
                                                             const int32_t* __restrict__  expert_ids,
                                                             const uint32_t* __restrict__ w2,
                                                             const __half* __restrict__   svh_dn,
                                                             uint16_t* __restrict__       y_pair,
                                                             Exl3SimtParams               p) {
    alignas(16) __shared__ float s_out[128];  // [128] (0.5 KiB LDS, L1-direct mid_rot!)

    const uint32_t k_slot = blockIdx.x;
    const uint32_t nb     = blockIdx.y;
    const uint32_t H      = p.hidden_size;
    const uint32_t I      = p.inter_size;
    if (k_slot >= p.topk || nb * 128u >= H) return;

    const int32_t eid = expert_ids[k_slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= p.num_experts) return;
    const uint32_t e = static_cast<uint32_t>(eid);

    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;   // 0..7
    const uint32_t lane = tid & 31u;  // 0..31

    const __half* __restrict__ m_src = mid_rot + static_cast<uint64_t>(k_slot) * I;

    constexpr uint32_t WPT = 8u * K_BITS;
    const uint32_t kt_dn   = I >> 4;
    const uint32_t nb_dn   = H >> 7;
    const uint64_t base_d  = (((static_cast<uint64_t>(e) * nb_dn + nb) * kt_dn) * 8ULL + sg) * WPT;
    const uint64_t stride  = 8ULL * WPT;

    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    const uint32_t r0 = (lane & 3u) * 2u;
    const uint32_t r2 = r0 + 8u;
    const uint32_t c0 = lane >> 2;
    const uint32_t c1 = c0 + 8u;

    float p0_sk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float p1_sk[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (uint32_t sk = 0u; sk < 4u; ++sk) {
        uint32_t kt_beg = 0u, kt_end = 0u;
        exl3_splitk_range(kt_dn, sk, kt_beg, kt_end);
        if (kt_beg >= kt_end) continue;
        const uint32_t* pd = w2 + base_d + static_cast<uint64_t>(kt_beg) * stride;
        float a0 = 0.0f, a1 = 0.0f;
        uint32_t my_w = exl3_load_lane_word<K_BITS>(pd, lane);
        pd += stride;
        for (uint32_t kt = kt_beg; kt < kt_end; kt += 4u) {
            __half2 h0 = __float2half2_rn(0.0f);
            __half2 h1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                uint32_t my_w_n = 0u;
                if (u < 3u || (kt + 4u < kt_end)) {
                    my_w_n = exl3_load_lane_word<K_BITS>(pd, lane);
                    pd += stride;
                }
                const uint32_t k0 = (kt + u) << 4;
                const __half2 xlo = exl3_load_half2(m_src + k0 + r0);
                const __half2 xhi = exl3_load_half2(m_src + k0 + r2);
                Exl3Half4 wd0, wd1;
                exl3_decode_shfl_word<K_BITS>(my_w, lm, wd0, wd1);
                h0 = __hfma2(wd0.lo, xlo, __hfma2(wd0.hi, xhi, h0));
                h1 = __hfma2(wd1.lo, xlo, __hfma2(wd1.hi, xhi, h1));
                my_w = my_w_n;
            }
            a0 += __half2float(__low2half(h0)) + __half2float(__high2half(h0));
            a1 += __half2float(__low2half(h1)) + __half2float(__high2half(h1));
        }
        a0 += __shfl_xor(a0, 1, 32);
        a0 += __shfl_xor(a0, 2, 32);
        a1 += __shfl_xor(a1, 1, 32);
        a1 += __shfl_xor(a1, 2, 32);
        p0_sk[sk] = a0;
        p1_sk[sk] = a1;
    }

    if ((lane & 3u) == 0u) {
        s_out[sg * 16u + c0] = (((p0_sk[0] + p0_sk[1]) + p0_sk[2]) + p0_sk[3]);
        s_out[sg * 16u + c1] = (((p1_sk[0] + p1_sk[1]) + p1_sk[2]) + p1_sk[3]);
    }
    exl3_lds_barrier();

    if (sg == 0u) {
        const uint32_t col = lane * 4u;
        const float4 raw = make_float4(s_out[col + 0u], s_out[col + 1u], s_out[col + 2u], s_out[col + 3u]);
        const float4 h   = exl3_had128_sg(raw, lane);
        const float4 sv  = exl3_load_f16_as_f4(svh_dn + static_cast<uint64_t>(e) * H + nb * 128u + col);
        exl3_store_f4_as_bf16(y_pair + static_cast<uint64_t>(k_slot) * H + nb * 128u + col,
                              make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w));
    }
}

// ============================================================================
// 5. Graph-Safe Multi-Row Option A Union `w13` & `w2` (`R = 1..16`, 8 waves = 256 threads)
//    Fixed `u_max` grid with 1-instruction `if (blockIdx.x >= u_cnt) return;` early exit.
//    STRICT 0-BIT-DIFF vs `r1_prerot`, `r1_fhad`, `w2_r1_splitk`, and `w2_r1`!
// ============================================================================
template <uint32_t K_BITS, uint32_t Q>
__device__ __forceinline__ void exl3_w13_union_pass_q(const __half*   x_stream,
                                                      const uint32_t* w13,
                                                      const uint32_t* row_idx,
                                                      uint32_t        e,
                                                      uint32_t        nb,
                                                      uint32_t        pass,
                                                      uint32_t        H,
                                                      uint32_t        nb_gu,
                                                      uint32_t        sg,
                                                      uint32_t        lane,
                                                      const Exl3LaneMap& lm,
                                                      float*          s_dst) {
    constexpr uint32_t WPT = 8u * K_BITS;
    const uint32_t kt_gu   = H >> 4;
    const uint64_t base    = ((((static_cast<uint64_t>(e) * nb_gu + nb) * 2ULL + pass) * kt_gu) * 8ULL + sg) * WPT;
    const uint64_t stride  = 8ULL * WPT;
    const uint32_t r0 = (lane & 3u) * 2u;
    const uint32_t r2 = r0 + 8u;
    const uint32_t c0 = lane >> 2;
    const uint32_t c1 = c0 + 8u;

    uint64_t tok_o[Q];
    float a0_tot[Q], a1_tot[Q];
    #pragma unroll
    for (uint32_t q = 0u; q < Q; ++q) {
        tok_o[q]  = static_cast<uint64_t>(row_idx[q]) * H;
        a0_tot[q] = 0.0f;
        a1_tot[q] = 0.0f;
    }

    for (uint32_t sk = 0u; sk < 4u; ++sk) {
        uint32_t kt_beg = 0u, kt_end = 0u;
        exl3_splitk_range(kt_gu, sk, kt_beg, kt_end);
        float a0[Q], a1[Q];
        #pragma unroll
        for (uint32_t q = 0u; q < Q; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; }

        if (kt_beg < kt_end) {
            const uint32_t* pw = w13 + base + static_cast<uint64_t>(kt_beg) * stride;
            uint32_t my_w = exl3_load_lane_word<K_BITS>(pw, lane);
            pw += stride;
            for (uint32_t kt = kt_beg; kt < kt_end; kt += 4u) {
                __half2 h0[Q], h1[Q];
                #pragma unroll
                for (uint32_t q = 0u; q < Q; ++q) {
                    h0[q] = __float2half2_rn(0.0f);
                    h1[q] = __float2half2_rn(0.0f);
                }
                #pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    uint32_t my_w_n = 0u;
                    if (u < 3u || (kt + 4u < kt_end)) {
                        my_w_n = exl3_load_lane_word<K_BITS>(pw, lane);
                        pw += stride;
                    }
                    Exl3Half4 w0, w1;
                    exl3_decode_shfl_word<K_BITS>(my_w, lm, w0, w1);
                    const uint32_t k0 = (kt + u) << 4;
                    #pragma unroll
                    for (uint32_t q = 0u; q < Q; ++q) {
                        const __half* xr  = x_stream + tok_o[q] + k0;
                        const __half2 xlo = exl3_load_half2(xr + r0);
                        const __half2 xhi = exl3_load_half2(xr + r2);
                        h0[q] = __hfma2(w0.lo, xlo, __hfma2(w0.hi, xhi, h0[q]));
                        h1[q] = __hfma2(w1.lo, xlo, __hfma2(w1.hi, xhi, h1[q]));
                    }
                    my_w = my_w_n;
                }
                #pragma unroll
                for (uint32_t q = 0u; q < Q; ++q) {
                    a0[q] += __half2float(__low2half(h0[q])) + __half2float(__high2half(h0[q]));
                    a1[q] += __half2float(__low2half(h1[q])) + __half2float(__high2half(h1[q]));
                }
            }
            #pragma unroll
            for (uint32_t q = 0u; q < Q; ++q) {
                a0[q] += __shfl_xor(a0[q], 1, 32);
                a0[q] += __shfl_xor(a0[q], 2, 32);
                a1[q] += __shfl_xor(a1[q], 1, 32);
                a1[q] += __shfl_xor(a1[q], 2, 32);
            }
        }
        #pragma unroll
        for (uint32_t q = 0u; q < Q; ++q) {
            a0_tot[q] = (sk == 0u) ? a0[q] : (a0_tot[q] + a0[q]);
            a1_tot[q] = (sk == 0u) ? a1[q] : (a1_tot[q] + a1[q]);
        }
    }

    #pragma unroll
    for (uint32_t q = 0u; q < Q; ++q) {
        if ((lane & 3u) == 0u) {
            s_dst[q * 128u + sg * 16u + c0] = a0_tot[q];
            s_dst[q * 128u + sg * 16u + c1] = a1_tot[q];
        }
    }
}

template <uint32_t K_BITS>
__global__ __launch_bounds__(256) void exl3_moe_w13_union_kernel(const __half* __restrict__   x_rot,
                                                                 const float* __restrict__    expert_wts,
                                                                 const uint8_t* __restrict__  union_buf,
                                                                 const uint32_t* __restrict__ d_u_count,
                                                                 const uint32_t* __restrict__ w13,
                                                                 const __half* __restrict__   svh_13,
                                                                 const __half* __restrict__   suh_dn,
                                                                 __half* __restrict__         mid_rot,
                                                                 Exl3SimtParams               p) {
    __shared__ float s_g[4 * 128]; // 2 KiB
    __shared__ float s_u[4 * 128]; // 2 KiB

    const bool     has_hdr = (p.flags & 64u) != 0u;
    const uint32_t u_cnt   = (d_u_count != nullptr) ? *d_u_count
                           : (has_hdr ? reinterpret_cast<const UnionTableHeader*>(union_buf)->u_count : 128u);
    if (blockIdx.x >= u_cnt) return;

    const uint32_t nb = blockIdx.y;
    const uint32_t H  = p.hidden_size;
    const uint32_t I  = p.inter_size;
    const uint32_t R  = (p.num_rows < 16u) ? p.num_rows : 16u;
    if (nb * 128u >= I) return;

    const auto* entries = reinterpret_cast<const UnionEntry*>(
        union_buf + (has_hdr ? sizeof(UnionTableHeader) : 0ULL));
    const UnionEntry ent = entries[blockIdx.x];
    const uint32_t   e   = ent.expert_id;
    const uint32_t rmask = (R >= 16u) ? 0xFFFFu : ((1u << R) - 1u);
    uint32_t rem = ent.row_mask & rmask;
    if (rem == 0u || e >= p.num_experts) return;

    const uint32_t sg   = threadIdx.x >> 5;   // 0..7
    const uint32_t lane = threadIdx.x & 31u;  // 0..31
    const uint32_t nb_gu = I >> 7;
    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    const __half* x_g = x_rot;
    const __half* x_u = x_rot + static_cast<uint64_t>(R) * H;

    while (rem != 0u) {
        uint32_t row_idx[4];
        uint32_t pair_idx[4];
        uint32_t wcnt = 0u;
        while (rem != 0u && wcnt < 4u) {
            const uint32_t rr = static_cast<uint32_t>(__ffs(static_cast<int>(rem)) - 1);
            rem &= (rem - 1u);
            row_idx[wcnt]  = rr;
            pair_idx[wcnt] = rr * p.topk + static_cast<uint32_t>(ent.slot_for_row[rr]);
            ++wcnt;
        }
        for (uint32_t q = wcnt; q < 4u; ++q) {
            row_idx[q]  = row_idx[0];
            pair_idx[q] = pair_idx[0];
        }

        if (wcnt == 1u) {
            exl3_w13_union_pass_q<K_BITS, 1u>(x_g, w13, row_idx, e, nb, 0u, H, nb_gu, sg, lane, lm, s_g);
            exl3_w13_union_pass_q<K_BITS, 1u>(x_u, w13, row_idx, e, nb, 1u, H, nb_gu, sg, lane, lm, s_u);
        } else if (wcnt == 2u) {
            exl3_w13_union_pass_q<K_BITS, 2u>(x_g, w13, row_idx, e, nb, 0u, H, nb_gu, sg, lane, lm, s_g);
            exl3_w13_union_pass_q<K_BITS, 2u>(x_u, w13, row_idx, e, nb, 1u, H, nb_gu, sg, lane, lm, s_u);
        } else if (wcnt == 3u) {
            exl3_w13_union_pass_q<K_BITS, 3u>(x_g, w13, row_idx, e, nb, 0u, H, nb_gu, sg, lane, lm, s_g);
            exl3_w13_union_pass_q<K_BITS, 3u>(x_u, w13, row_idx, e, nb, 1u, H, nb_gu, sg, lane, lm, s_u);
        } else {
            exl3_w13_union_pass_q<K_BITS, 4u>(x_g, w13, row_idx, e, nb, 0u, H, nb_gu, sg, lane, lm, s_g);
            exl3_w13_union_pass_q<K_BITS, 4u>(x_u, w13, row_idx, e, nb, 1u, H, nb_gu, sg, lane, lm, s_u);
        }
        exl3_lds_barrier();

        if (sg < wcnt) {
            const uint32_t col = lane * 4u;
            const float* sgr = s_g + sg * 128u + col;
            const float* sur = s_u + sg * 128u + col;
            const float4 hg  = exl3_had128_sg(make_float4(sgr[0], sgr[1], sgr[2], sgr[3]), lane);
            const float4 hu  = exl3_had128_sg(make_float4(sur[0], sur[1], sur[2], sur[3]), lane);
            const float4 svg = exl3_load_f16_as_f4(svh_13 + (static_cast<uint64_t>(e) * 2ULL + 0ULL) * I + nb * 128u + col);
            const float4 svu = exl3_load_f16_as_f4(svh_13 + (static_cast<uint64_t>(e) * 2ULL + 1ULL) * I + nb * 128u + col);
            const float4 sd  = exl3_load_f16_as_f4(suh_dn + static_cast<uint64_t>(e) * I + nb * 128u + col);
            const uint32_t pi = pair_idx[sg];
            const float    wt = expert_wts[pi];
            const float4 act  = make_float4(
                exl3_situ_f32(hg.x * svg.x, hu.x * svu.x, wt, p.gate_cap, p.up_cap) * sd.x,
                exl3_situ_f32(hg.y * svg.y, hu.y * svu.y, wt, p.gate_cap, p.up_cap) * sd.y,
                exl3_situ_f32(hg.z * svg.z, hu.z * svu.z, wt, p.gate_cap, p.up_cap) * sd.z,
                exl3_situ_f32(hg.w * svg.w, hu.w * svu.w, wt, p.gate_cap, p.up_cap) * sd.w
            );
            const float4 rot = exl3_had128_sg(act, lane);
            exl3_store_f4_as_f16(mid_rot + static_cast<uint64_t>(pi) * I + nb * 128u + col, rot);
        }
        if (rem != 0u) exl3_lds_barrier();
    }
}

template <uint32_t K_BITS, uint32_t Q>
__device__ __forceinline__ void exl3_w2_union_q(const __half*   mid_rot,
                                                const uint32_t* w2,
                                                const uint32_t* pair_idx,
                                                uint32_t        e,
                                                uint32_t        nb,
                                                uint32_t        I,
                                                uint32_t        nb_dn,
                                                uint32_t        sg,
                                                uint32_t        lane,
                                                const Exl3LaneMap& lm,
                                                float*          s_out) {
    constexpr uint32_t WPT = 8u * K_BITS;
    const uint32_t kt_dn   = I >> 4;
    const uint64_t base_d  = (((static_cast<uint64_t>(e) * nb_dn + nb) * kt_dn) * 8ULL + sg) * WPT;
    const uint64_t stride  = 8ULL * WPT;
    const uint32_t r0 = (lane & 3u) * 2u;
    const uint32_t r2 = r0 + 8u;
    const uint32_t c0 = lane >> 2;
    const uint32_t c1 = c0 + 8u;

    uint64_t m_o[Q];
    float a0_tot[Q], a1_tot[Q];
    #pragma unroll
    for (uint32_t q = 0u; q < Q; ++q) {
        m_o[q]    = static_cast<uint64_t>(pair_idx[q]) * I;
        a0_tot[q] = 0.0f;
        a1_tot[q] = 0.0f;
    }

    for (uint32_t sk = 0u; sk < 4u; ++sk) {
        uint32_t kt_beg = 0u, kt_end = 0u;
        exl3_splitk_range(kt_dn, sk, kt_beg, kt_end);
        float a0[Q], a1[Q];
        #pragma unroll
        for (uint32_t q = 0u; q < Q; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; }

        if (kt_beg < kt_end) {
            const uint32_t* pd = w2 + base_d + static_cast<uint64_t>(kt_beg) * stride;
            uint32_t my_w = exl3_load_lane_word<K_BITS>(pd, lane);
            pd += stride;
            for (uint32_t kt = kt_beg; kt < kt_end; kt += 4u) {
                __half2 h0[Q], h1[Q];
                #pragma unroll
                for (uint32_t q = 0u; q < Q; ++q) {
                    h0[q] = __float2half2_rn(0.0f);
                    h1[q] = __float2half2_rn(0.0f);
                }
                #pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    uint32_t my_w_n = 0u;
                    if (u < 3u || (kt + 4u < kt_end)) {
                        my_w_n = exl3_load_lane_word<K_BITS>(pd, lane);
                        pd += stride;
                    }
                    Exl3Half4 wd0, wd1;
                    exl3_decode_shfl_word<K_BITS>(my_w, lm, wd0, wd1);
                    const uint32_t k0 = (kt + u) << 4;
                    #pragma unroll
                    for (uint32_t q = 0u; q < Q; ++q) {
                        const __half* mr  = mid_rot + m_o[q] + k0;
                        const __half2 xlo = exl3_load_half2(mr + r0);
                        const __half2 xhi = exl3_load_half2(mr + r2);
                        h0[q] = __hfma2(wd0.lo, xlo, __hfma2(wd0.hi, xhi, h0[q]));
                        h1[q] = __hfma2(wd1.lo, xlo, __hfma2(wd1.hi, xhi, h1[q]));
                    }
                    my_w = my_w_n;
                }
                #pragma unroll
                for (uint32_t q = 0u; q < Q; ++q) {
                    a0[q] += __half2float(__low2half(h0[q])) + __half2float(__high2half(h0[q]));
                    a1[q] += __half2float(__low2half(h1[q])) + __half2float(__high2half(h1[q]));
                }
            }
            #pragma unroll
            for (uint32_t q = 0u; q < Q; ++q) {
                a0[q] += __shfl_xor(a0[q], 1, 32);
                a0[q] += __shfl_xor(a0[q], 2, 32);
                a1[q] += __shfl_xor(a1[q], 1, 32);
                a1[q] += __shfl_xor(a1[q], 2, 32);
            }
        }
        #pragma unroll
        for (uint32_t q = 0u; q < Q; ++q) {
            a0_tot[q] = (sk == 0u) ? a0[q] : (a0_tot[q] + a0[q]);
            a1_tot[q] = (sk == 0u) ? a1[q] : (a1_tot[q] + a1[q]);
        }
    }

    #pragma unroll
    for (uint32_t q = 0u; q < Q; ++q) {
        if ((lane & 3u) == 0u) {
            s_out[q * 128u + sg * 16u + c0] = a0_tot[q];
            s_out[q * 128u + sg * 16u + c1] = a1_tot[q];
        }
    }
}

template <uint32_t K_BITS>
__global__ __launch_bounds__(256) void exl3_moe_w2_union_kernel(const __half* __restrict__   mid_rot,
                                                                const uint8_t* __restrict__  union_buf,
                                                                const uint32_t* __restrict__ d_u_count,
                                                                const uint32_t* __restrict__ w2,
                                                                const __half* __restrict__   svh_dn,
                                                                uint16_t* __restrict__       y_pair,
                                                                Exl3SimtParams               p) {
    __shared__ float s_out[4 * 128]; // 2 KiB

    const bool     has_hdr = (p.flags & 64u) != 0u;
    const uint32_t u_cnt   = (d_u_count != nullptr) ? *d_u_count
                           : (has_hdr ? reinterpret_cast<const UnionTableHeader*>(union_buf)->u_count : 128u);
    if (blockIdx.x >= u_cnt) return;

    const uint32_t nb = blockIdx.y;
    const uint32_t H  = p.hidden_size;
    const uint32_t I  = p.inter_size;
    const uint32_t R  = (p.num_rows < 16u) ? p.num_rows : 16u;
    if (nb * 128u >= H) return;

    const auto* entries = reinterpret_cast<const UnionEntry*>(
        union_buf + (has_hdr ? sizeof(UnionTableHeader) : 0ULL));
    const UnionEntry ent = entries[blockIdx.x];
    const uint32_t   e   = ent.expert_id;
    const uint32_t rmask = (R >= 16u) ? 0xFFFFu : ((1u << R) - 1u);
    uint32_t rem = ent.row_mask & rmask;
    if (rem == 0u || e >= p.num_experts) return;

    const uint32_t sg    = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t nb_dn = H >> 7;
    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);

    while (rem != 0u) {
        uint32_t pair_idx[4];
        uint32_t wcnt = 0u;
        while (rem != 0u && wcnt < 4u) {
            const uint32_t rr = static_cast<uint32_t>(__ffs(static_cast<int>(rem)) - 1);
            rem &= (rem - 1u);
            pair_idx[wcnt] = rr * p.topk + static_cast<uint32_t>(ent.slot_for_row[rr]);
            ++wcnt;
        }
        for (uint32_t q = wcnt; q < 4u; ++q) pair_idx[q] = pair_idx[0];

        if (wcnt == 1u)      exl3_w2_union_q<K_BITS, 1u>(mid_rot, w2, pair_idx, e, nb, I, nb_dn, sg, lane, lm, s_out);
        else if (wcnt == 2u) exl3_w2_union_q<K_BITS, 2u>(mid_rot, w2, pair_idx, e, nb, I, nb_dn, sg, lane, lm, s_out);
        else if (wcnt == 3u) exl3_w2_union_q<K_BITS, 3u>(mid_rot, w2, pair_idx, e, nb, I, nb_dn, sg, lane, lm, s_out);
        else                 exl3_w2_union_q<K_BITS, 4u>(mid_rot, w2, pair_idx, e, nb, I, nb_dn, sg, lane, lm, s_out);
        exl3_lds_barrier();

        if (sg < wcnt) {
            const uint32_t col = lane * 4u;
            const float* sor = s_out + sg * 128u + col;
            const float4 h   = exl3_had128_sg(make_float4(sor[0], sor[1], sor[2], sor[3]), lane);
            const float4 sv  = exl3_load_f16_as_f4(svh_dn + static_cast<uint64_t>(e) * H + nb * 128u + col);
            exl3_store_f4_as_bf16(y_pair + static_cast<uint64_t>(pair_idx[sg]) * H + nb * 128u + col,
                                  make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w));
        }
        if (rem != 0u) exl3_lds_barrier();
    }
}

// ============================================================================
// 6. Strictly Ascending `k = 0..topk-1` Combine + Optional `TAIL=1` Epilogue
// ============================================================================
__global__ __launch_bounds__(32) void exl3_moe_gather_tail_kernel(const uint16_t* __restrict__   y_pair,
                                            const int32_t*    expert_ids,
                                            uint16_t*         out_moe,
                                            const uint16_t*   sconv_w,
                                            uint16_t*         conv_ring,
                                            const uint16_t*   attn_out,
                                            uint16_t*         blocks,
                                            uint16_t*         partial,
                                            const StepParams* step_params,
                                            Exl3SimtParams    p) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t H = p.hidden_size;
    if (c >= H) return;

    const uint32_t R = (p.num_rows < 16u) ? p.num_rows : 16u;
    const uint32_t K = p.topk;
    const uint32_t E = p.num_experts;
    const bool fuse_tail      = (p.flags & 1u) != 0u;
    const bool is_block_first = (p.flags & 2u) != 0u;
    const bool has_tree_conv  = (p.flags & 32u) != 0u;

    uint16_t moe_col[16];
    for (uint32_t r = 0u; r < R; ++r) {
        float sum_c = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            const int32_t id = expert_ids[r * K + k];
            if (id < 0 || static_cast<uint32_t>(id) >= E) continue;
            sum_c += bf2f(y_pair[(static_cast<uint64_t>(r) * K + k) * H + c]);
        }
        const uint16_t m_bf = f2bf_rne(sum_c);
        moe_col[r] = m_bf;
        if (!fuse_tail) {
            out_moe[static_cast<uint64_t>(r) * H + c] = m_bf;
        }
    }
    if (!fuse_tail) return;

    const uint32_t pos0 = (step_params != nullptr) ? step_params->pos0 : p.pos0;
    const uint32_t Rr   = (p.ring_rows >= 4u) ? p.ring_rows : 19u;

    float pre_ring[3];
    #pragma unroll
    for (uint32_t l = 1u; l <= 3u; ++l) {
        const int32_t q = static_cast<int32_t>(pos0) - static_cast<int32_t>(l);
        pre_ring[l - 1u] = (q >= 0) ? bf2f(conv_ring[static_cast<uint64_t>(static_cast<uint32_t>(q) % Rr) * H + c]) : 0.0f;
    }

    const float tap0 = bf2f(sconv_w[0ULL * H + c]);
    const float tap1 = bf2f(sconv_w[1ULL * H + c]);
    const float tap2 = bf2f(sconv_w[2ULL * H + c]);
    const float tap3 = bf2f(sconv_w[3ULL * H + c]);

    for (uint32_t r = 0u; r < R; ++r) {
        const float x0 = bf2f(moe_col[r]);
        float x1, x2, x3;
        if (has_tree_conv) {
            const int32_t p1 = exl3_tree_step_prev(p.tree_parent, static_cast<int32_t>(r));
            const int32_t p2 = exl3_tree_step_prev(p.tree_parent, p1);
            const int32_t p3 = exl3_tree_step_prev(p.tree_parent, p2);
            x1 = (p1 >= 0) ? bf2f(moe_col[static_cast<uint32_t>(p1)]) : pre_ring[static_cast<uint32_t>(-1 - p1)];
            x2 = (p2 >= 0) ? bf2f(moe_col[static_cast<uint32_t>(p2)]) : pre_ring[static_cast<uint32_t>(-1 - p2)];
            x3 = (p3 >= 0) ? bf2f(moe_col[static_cast<uint32_t>(p3)]) : pre_ring[static_cast<uint32_t>(-1 - p3)];
        } else {
            x1 = (r >= 1u) ? bf2f(moe_col[r - 1u]) : pre_ring[0];
            x2 = (r >= 2u) ? bf2f(moe_col[r - 2u]) : ((r == 1u) ? pre_ring[0] : pre_ring[1]);
            x3 = (r >= 3u) ? bf2f(moe_col[r - 3u]) : ((r == 2u) ? pre_ring[0] : ((r == 1u) ? pre_ring[1] : pre_ring[2]));
        }

        float conv_sum = fmaf(tap0, x0, x0);
        conv_sum = fmaf(tap1, x1, conv_sum);
        conv_sum = fmaf(tap2, x2, conv_sum);
        conv_sum = fmaf(tap3, x3, conv_sum);
        const uint16_t mc_bf = f2bf_rne(conv_sum * kInvSqrt5);
        const float    mc_f  = bf2f(mc_bf);

        conv_ring[static_cast<uint64_t>((pos0 + r) % Rr) * H + c] = moe_col[r];

        const uint64_t idx   = static_cast<uint64_t>(r) * H + c;
        const float    a_f   = bf2f(attn_out[idx]);
        const uint16_t p_old = partial[idx];
        if (is_block_first) {
            blocks[(static_cast<uint64_t>(p.num_blocks) * R + r) * H + c] = p_old;
            partial[idx] = f2bf_rne(a_f + mc_f);
        } else {
            partial[idx] = f2bf_rne((bf2f(p_old) + a_f) + mc_f);
        }
    }
}

__device__ __forceinline__ uint16_t exl3_f2bf_rne_fast(float v) {
    const uint32_t u    = __float_as_uint(v);
    const uint32_t qnan = (u >> 16) | 0x0040u;
    const uint32_t rne  = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    return static_cast<uint16_t>(((u & 0x7FFFFFFFu) > 0x7F800000u) ? qnan : rne);
}

__device__ __forceinline__ uint32_t exl3_bf_pack2_fast(float lo, float hi) {
    return static_cast<uint32_t>(exl3_f2bf_rne_fast(lo)) |
           (static_cast<uint32_t>(exl3_f2bf_rne_fast(hi)) << 16);
}

// Phase 7: 1-Wave-Generation `vec2` (36 blocks x 32T = 36 <= 64 CUs!) EXL3 gather_tail (0-bit-diff!).
__global__ __launch_bounds__(32) void exl3_moe_gather_tail_vec2_kernel(const uint32_t* __restrict__   y_pair2,
                                                                       const int32_t* __restrict__    expert_ids,
                                                                       const uint32_t* __restrict__   sconv_w2,
                                                                       uint32_t* __restrict__         conv_ring2,
                                                                       const uint32_t* __restrict__   attn_out2,
                                                                       uint32_t* __restrict__         blocks2,
                                                                       uint32_t* __restrict__         partial2,
                                                                       const StepParams* __restrict__ step_params,
                                                                       Exl3SimtParams                 p) {
    const uint32_t tid = threadIdx.x;
    const uint32_t c2  = blockIdx.x * 32u + tid;
    const uint32_t h2  = p.hidden_size >> 1;
    if (c2 >= h2) return;

    const uint32_t R = (p.num_rows < 16u) ? p.num_rows : 16u;
    const uint32_t K = p.topk;
    const uint32_t E = p.num_experts;
    const bool is_block_first = (p.flags & 2u) != 0u;
    const bool has_tree_conv  = (p.flags & 32u) != 0u;
    const uint32_t pos0 = (step_params != nullptr) ? step_params->pos0 : p.pos0;
    const uint32_t Rr   = (p.ring_rows >= 4u) ? p.ring_rows : 19u;

    const uint32_t tw0 = sconv_w2[0ULL * h2 + c2];
    const uint32_t tw1 = sconv_w2[1ULL * h2 + c2];
    const uint32_t tw2 = sconv_w2[2ULL * h2 + c2];
    const uint32_t tw3 = sconv_w2[3ULL * h2 + c2];

    const int32_t q1 = static_cast<int32_t>(pos0) - 1;
    const int32_t q2 = static_cast<int32_t>(pos0) - 2;
    const int32_t q3 = static_cast<int32_t>(pos0) - 3;
    const uint32_t pr0 = (q1 >= 0) ? conv_ring2[static_cast<uint64_t>(static_cast<uint32_t>(q1) % Rr) * h2 + c2] : 0u;
    const uint32_t pr1 = (q2 >= 0) ? conv_ring2[static_cast<uint64_t>(static_cast<uint32_t>(q2) % Rr) * h2 + c2] : 0u;
    const uint32_t pr2 = (q3 >= 0) ? conv_ring2[static_cast<uint64_t>(static_cast<uint32_t>(q3) % Rr) * h2 + c2] : 0u;

    if (R == 1u) {
        float s0 = 0.0f, s1 = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            const int32_t id = expert_ids[k];
            if (id < 0 || static_cast<uint32_t>(id) >= E) continue;
            const uint32_t v = y_pair2[static_cast<uint64_t>(k) * h2 + c2];
            s0 += bf_lo(v); s1 += bf_hi(v);
        }
        const uint32_t m_pk = exl3_bf_pack2_fast(s0, s1);
        conv_ring2[static_cast<uint64_t>(pos0 % Rr) * h2 + c2] = m_pk;

        const float x0_0 = bf_lo(m_pk), x0_1 = bf_hi(m_pk);
        float c0 = fmaf(bf_lo(tw0), x0_0, x0_0);
        c0 = fmaf(bf_lo(tw1), bf_lo(pr0), c0);
        c0 = fmaf(bf_lo(tw2), bf_lo(pr1), c0);
        c0 = fmaf(bf_lo(tw3), bf_lo(pr2), c0);
        const float mc0 = bf2f(exl3_f2bf_rne_fast(c0 * kInvSqrt5));

        float c1 = fmaf(bf_hi(tw0), x0_1, x0_1);
        c1 = fmaf(bf_hi(tw1), bf_hi(pr0), c1);
        c1 = fmaf(bf_hi(tw2), bf_hi(pr1), c1);
        c1 = fmaf(bf_hi(tw3), bf_hi(pr2), c1);
        const float mc1 = bf2f(exl3_f2bf_rne_fast(c1 * kInvSqrt5));

        const uint32_t a_pk  = attn_out2[c2];
        const uint32_t p_old = partial2[c2];
        if (is_block_first) {
            blocks2[static_cast<uint64_t>(p.num_blocks) * h2 + c2] = p_old;
            partial2[c2] = exl3_bf_pack2_fast(bf_lo(a_pk) + mc0, bf_hi(a_pk) + mc1);
        } else {
            partial2[c2] = exl3_bf_pack2_fast((bf_lo(p_old) + bf_lo(a_pk)) + mc0,
                                              (bf_hi(p_old) + bf_hi(a_pk)) + mc1);
        }
        return;
    }

    __shared__ uint32_t s_moe[16][32];
    for (uint32_t r = 0u; r < R; ++r) {
        float s0 = 0.0f, s1 = 0.0f;
        const int32_t*  idr = expert_ids + static_cast<uint64_t>(r) * K;
        const uint32_t* ypr = y_pair2 + static_cast<uint64_t>(r) * K * h2 + c2;
        for (uint32_t k = 0u; k < K; ++k) {
            const int32_t id = idr[k];
            if (id < 0 || static_cast<uint32_t>(id) >= E) continue;
            const uint32_t v = ypr[static_cast<uint64_t>(k) * h2];
            s0 += bf_lo(v); s1 += bf_hi(v);
        }
        s_moe[r][tid] = exl3_bf_pack2_fast(s0, s1);
    }

    auto pick_pre = [&](int32_t idx) -> uint32_t {
        return (idx == -1) ? pr0 : ((idx == -2) ? pr1 : pr2);
    };
    for (uint32_t r = 0u; r < R; ++r) {
        const uint32_t x0_pk = s_moe[r][tid];
        uint32_t x1_pk, x2_pk, x3_pk;
        if (has_tree_conv) {
            const int32_t p1 = exl3_tree_step_prev(p.tree_parent, static_cast<int32_t>(r));
            const int32_t p2 = exl3_tree_step_prev(p.tree_parent, p1);
            const int32_t p3 = exl3_tree_step_prev(p.tree_parent, p2);
            x1_pk = (p1 >= 0) ? s_moe[static_cast<uint32_t>(p1)][tid] : pick_pre(p1);
            x2_pk = (p2 >= 0) ? s_moe[static_cast<uint32_t>(p2)][tid] : pick_pre(p2);
            x3_pk = (p3 >= 0) ? s_moe[static_cast<uint32_t>(p3)][tid] : pick_pre(p3);
        } else {
            x1_pk = (r >= 1u) ? s_moe[r - 1u][tid] : pr0;
            x2_pk = (r >= 2u) ? s_moe[r - 2u][tid] : ((r == 1u) ? pr0 : pr1);
            x3_pk = (r >= 3u) ? s_moe[r - 3u][tid] : ((r == 2u) ? pr0 : ((r == 1u) ? pr1 : pr2));
        }

        const float x0_0 = bf_lo(x0_pk), x0_1 = bf_hi(x0_pk);
        float c0 = fmaf(bf_lo(tw0), x0_0, x0_0);
        c0 = fmaf(bf_lo(tw1), bf_lo(x1_pk), c0);
        c0 = fmaf(bf_lo(tw2), bf_lo(x2_pk), c0);
        c0 = fmaf(bf_lo(tw3), bf_lo(x3_pk), c0);
        const float mc0 = bf2f(exl3_f2bf_rne_fast(c0 * kInvSqrt5));

        float c1 = fmaf(bf_hi(tw0), x0_1, x0_1);
        c1 = fmaf(bf_hi(tw1), bf_hi(x1_pk), c1);
        c1 = fmaf(bf_hi(tw2), bf_hi(x2_pk), c1);
        c1 = fmaf(bf_hi(tw3), bf_hi(x3_pk), c1);
        const float mc1 = bf2f(exl3_f2bf_rne_fast(c1 * kInvSqrt5));

        conv_ring2[static_cast<uint64_t>((pos0 + r) % Rr) * h2 + c2] = x0_pk;

        const uint64_t idx   = static_cast<uint64_t>(r) * h2 + c2;
        const uint32_t a_pk  = attn_out2[idx];
        const uint32_t p_old = partial2[idx];
        if (is_block_first) {
            blocks2[(static_cast<uint64_t>(p.num_blocks) * R + r) * h2 + c2] = p_old;
            partial2[idx] = exl3_bf_pack2_fast(bf_lo(a_pk) + mc0, bf_hi(a_pk) + mc1);
        } else {
            partial2[idx] = exl3_bf_pack2_fast((bf_lo(p_old) + bf_lo(a_pk)) + mc0,
                                               (bf_hi(p_old) + bf_hi(a_pk)) + mc1);
        }
    }
}

// ============================================================================
// 6b. Phase 3 Fused Grouped `gfx1201` FP16 WMMA EXL3 Prefill (`T >= 17`)
//     ONE launch for ALL active experts `w13 + H128 + SiTU + H128`, ONE launch for `w2 + H128 + scatter`!
//     - Native FP16 WMMA (`v_wmma_f32_16x16x16_f16_w32_gfx12`, 191 TF/s, FP32 accumulation)!
//     - ZERO global weight dequant, ZERO `x_sorted` gather, ZERO host sync!
//     - BM = 64, BN = 128 (= 1 full H128 block!), BK = 16 (= 1 EXL3 trellis tile!), Block = 256 (8 waves)!
// ============================================================================
__device__ __forceinline__ uint2 exl3_load_f16x4_u2(const __half* ptr, bool a8) {
    if (a8) {
        return *reinterpret_cast<const uint2*>(ptr);
    }
    const uint32_t p0 = static_cast<uint32_t>(__half_as_ushort(ptr[0]))
                      | (static_cast<uint32_t>(__half_as_ushort(ptr[1])) << 16);
    const uint32_t p1 = static_cast<uint32_t>(__half_as_ushort(ptr[2]))
                      | (static_cast<uint32_t>(__half_as_ushort(ptr[3])) << 16);
    return make_uint2(p0, p1);
}

__device__ __forceinline__ uint4 exl3_load_f16x8_u4(const __half* ptr, bool a16) {
    if (a16) {
        return *reinterpret_cast<const uint4*>(ptr);
    }
    const uint2 lo = exl3_load_f16x4_u2(ptr, false);
    const uint2 hi = exl3_load_f16x4_u2(ptr + 4, false);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

template <uint32_t BM>
union Exl3W13WmmaShared {
    struct {
        alignas(16) uint16_t xg[2][BM][16];   // 1 / 4 KiB double-buffered, XOR-swizzled (0 bank conflicts!)
        alignas(16) uint16_t xu[2][BM][16];   // 1 / 4 KiB
        alignas(16) uint16_t wg[2][128][16];  // 8 KiB
        alignas(16) uint16_t wu[2][128][16];  // 8 KiB
    } gemm;                                   // 18 / 24 KiB total (2 WGs/CU!)
    struct {
        alignas(16) float g[16][132];         // 8.25 KiB
        alignas(16) float u[16][132];         // 8.25 KiB
    } epi;                                    // 16.5 KiB total (reuses gemm LDS!)
};

template <uint32_t BM>
union Exl3W2WmmaShared {
    struct {
        alignas(16) uint16_t m[2][BM][16];    // 1 / 4 KiB double-buffered, XOR-swizzled!
        alignas(16) uint16_t w[2][128][16];   // 8 KiB
    } gemm;                                   // 9 / 12 KiB total (5 WGs/CU!)
    struct {
        alignas(16) float out[16][132];       // 8.25 KiB (reuses gemm LDS!)
    } epi;
};

template <uint32_t K_BITS, uint32_t BM>
__global__ __launch_bounds__(256) void exl3_moe_wmma_w13_situ_f16_kernel(
    const __half* __restrict__   x_rot,
    const float* __restrict__    expert_wts,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint32_t* __restrict__ w13,
    const __half* __restrict__   svh_13,
    const __half* __restrict__   suh_dn,
    __half* __restrict__         mid_rot,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t inter_size,
    uint32_t topk,
    float    gate_cap,
    float    up_cap) {
    static_assert(BM == 16u || BM == 64u, "EXL3 WMMA BM must be 16 or 64");
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb    = blockIdx.x;
    const uint32_t nb_gu = inter_size >> 7;
    if (nb >= nb_gu) return;

    __shared__ Exl3W13WmmaShared<BM> sh;
    __shared__ uint32_t s_tok[BM];
    __shared__ float    s_wt[BM];

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = (BM == 64u) ? (wave >> 2) : 0u;
    const uint32_t n_wave = (BM == 64u) ? (wave & 3u) : wave;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;

    if (tid < BM) {
        if (tid < rows) {
            const uint32_t pr = static_cast<uint32_t>(pairs[s0 + tid]);
            s_tok[tid] = pr / topk;
            s_wt[tid]  = expert_wts[pr];
        } else {
            s_tok[tid] = 0u;
            s_wt[tid]  = 0.0f;
        }
    }
    exl3_lds_barrier();

    constexpr uint32_t WPT = 8u * K_BITS;
    const uint32_t kt_gu   = hidden_size >> 4;
    const uint64_t stride  = 8ULL * WPT;
    const uint64_t base_g  = ((((static_cast<uint64_t>(e) * nb_gu + nb) * 2ULL + 0ULL) * kt_gu) * 8ULL + wave) * WPT;
    const uint64_t base_u  = ((((static_cast<uint64_t>(e) * nb_gu + nb) * 2ULL + 1ULL) * kt_gu) * 8ULL + wave) * WPT;
    const uint32_t* __restrict__ pg = w13 + base_g;
    const uint32_t* __restrict__ pu = w13 + base_u;

    const Exl3LaneMap lm   = exl3_make_lane_map<K_BITS>(lane);
    const uint32_t wn0     = wave * 16u + (lane >> 2);
    const uint32_t wn1     = wn0 + 8u;
    const uint32_t wr0     = (lane & 3u) * 2u;
    const uint32_t w_sw    = (wn0 >> 2) & 1u;
    const uint32_t wr_lo   = (w_sw << 3) | wr0;
    const uint32_t wr_hi   = ((1u ^ w_sw) << 3) | wr0;

    const uint32_t ld_m    = tid >> 2;
    const uint32_t ld_k    = (tid & 3u) << 2;
    const uint32_t ld_k_sw = (((ld_k >> 3) ^ ((ld_m >> 2) & 1u)) << 3) | (ld_k & 7u);
    const bool     ld_in   = (ld_m < BM);
    const bool     ld_ok   = (ld_m < rows);
    const uint64_t ld_off  = ld_ok ? (static_cast<uint64_t>(s_tok[ld_m]) * hidden_size + ld_k) : 0ULL;
    const __half* __restrict__ x_g = x_rot;
    const __half* __restrict__ x_u = x_rot + static_cast<uint64_t>(num_tokens) * hidden_size;
    const bool     x_a8    = ((reinterpret_cast<uintptr_t>(x_rot) & 7ULL) == 0ULL);
    const bool     m_act   = (m_wave * 32u < rows);

    constexpr uint32_t MS_CNT = (BM == 64u) ? 2u : 1u;
    constexpr uint32_t NS_CNT = (BM == 64u) ? 2u : 1u;
    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 ag[MS_CNT][NS_CNT];
    v8f32 au[MS_CNT][NS_CNT];
    #pragma unroll
    for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS_CNT; ++ns) {
            ag[ms][ns] = z8;
            au[ms][ns] = z8;
        }
    }

    auto stage_tile = [&](uint32_t wg_w, uint32_t wu_w, uint2 xg_v, uint2 xu_v, uint32_t b) {
        Exl3Half4 cg0, cg1, cu0, cu1;
        exl3_decode_shfl_word<K_BITS>(wg_w, lm, cg0, cg1);
        exl3_decode_shfl_word<K_BITS>(wu_w, lm, cu0, cu1);
        *reinterpret_cast<__half2*>(&sh.gemm.wg[b][wn0][wr_lo]) = cg0.lo;
        *reinterpret_cast<__half2*>(&sh.gemm.wg[b][wn0][wr_hi]) = cg0.hi;
        *reinterpret_cast<__half2*>(&sh.gemm.wg[b][wn1][wr_lo]) = cg1.lo;
        *reinterpret_cast<__half2*>(&sh.gemm.wg[b][wn1][wr_hi]) = cg1.hi;
        *reinterpret_cast<__half2*>(&sh.gemm.wu[b][wn0][wr_lo]) = cu0.lo;
        *reinterpret_cast<__half2*>(&sh.gemm.wu[b][wn0][wr_hi]) = cu0.hi;
        *reinterpret_cast<__half2*>(&sh.gemm.wu[b][wn1][wr_lo]) = cu1.lo;
        *reinterpret_cast<__half2*>(&sh.gemm.wu[b][wn1][wr_hi]) = cu1.hi;
        if (ld_in) {
            *reinterpret_cast<uint2*>(&sh.gemm.xg[b][ld_m][ld_k_sw]) = xg_v;
            *reinterpret_cast<uint2*>(&sh.gemm.xu[b][ld_m][ld_k_sw]) = xu_v;
        }
    };

    if (kt_gu > 0u) {
        uint32_t my_wg = exl3_load_lane_word<K_BITS>(pg, lane); pg += stride;
        uint32_t my_wu = exl3_load_lane_word<K_BITS>(pu, lane); pu += stride;
        uint2    xg_v  = (ld_in && ld_ok) ? exl3_load_f16x4_u2(x_g + ld_off, x_a8) : make_uint2(0u, 0u);
        uint2    xu_v  = (ld_in && ld_ok) ? exl3_load_f16x4_u2(x_u + ld_off, x_a8) : make_uint2(0u, 0u);
        stage_tile(my_wg, my_wu, xg_v, xu_v, 0u);
        exl3_lds_barrier();

        uint32_t buf = 0u;
        const uint32_t r_sw_col = (h_hlf ^ ((l_idx >> 2) & 1u)) << 3;
        for (uint32_t kt = 0u; kt < kt_gu; ++kt) {
            const uint32_t next_buf = buf ^ 1u;
            uint32_t my_wg_n = 0u, my_wu_n = 0u;
            uint2    xg_n    = make_uint2(0u, 0u), xu_n = make_uint2(0u, 0u);
            if (kt + 1u < kt_gu) {
                my_wg_n = exl3_load_lane_word<K_BITS>(pg, lane); pg += stride;
                my_wu_n = exl3_load_lane_word<K_BITS>(pu, lane); pu += stride;
                if (ld_in && ld_ok) {
                    const uint32_t k0 = (kt + 1u) << 4;
                    xg_n = exl3_load_f16x4_u2(x_g + ld_off + k0, x_a8);
                    xu_n = exl3_load_f16x4_u2(x_u + ld_off + k0, x_a8);
                }
            }

            if (m_act) {
                const uint32_t w_base = n_wave * (NS_CNT * 16u) + l_idx;
                #pragma unroll
                for (uint32_t ns = 0u; ns < NS_CNT; ++ns) {
                    const v8f16 wgf = exl3_u4_to_v8f16(*reinterpret_cast<const uint4*>(&sh.gemm.wg[buf][w_base + ns * 16u][r_sw_col]));
                    const v8f16 wuf = exl3_u4_to_v8f16(*reinterpret_cast<const uint4*>(&sh.gemm.wu[buf][w_base + ns * 16u][r_sw_col]));
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
                        const uint32_t m_loc = m_wave * 32u + ms * 16u + l_idx;
                        const v8f16 xgf = exl3_u4_to_v8f16(*reinterpret_cast<const uint4*>(&sh.gemm.xg[buf][m_loc][r_sw_col]));
                        const v8f16 xuf = exl3_u4_to_v8f16(*reinterpret_cast<const uint4*>(&sh.gemm.xu[buf][m_loc][r_sw_col]));
                        ag[ms][ns] = exl3_wmma_f16_16x16x16(wgf, xgf, ag[ms][ns]);
                        au[ms][ns] = exl3_wmma_f16_16x16x16(wuf, xuf, au[ms][ns]);
                    }
                }
            }

            if (kt + 1u < kt_gu) {
                stage_tile(my_wg_n, my_wu_n, xg_n, xu_n, next_buf);
                exl3_lds_barrier();
                buf = next_buf;
            }
        }
        exl3_lds_barrier(); // Ensure all waves finished reading sh.gemm before reusing sh.epi!
    }

    const uint32_t col4 = lane * 4u;
    const float4 svg = exl3_load_f16_as_f4(svh_13 + (static_cast<uint64_t>(e) * 2ULL + 0ULL) * inter_size + nb * 128u + col4);
    const float4 svu = exl3_load_f16_as_f4(svh_13 + (static_cast<uint64_t>(e) * 2ULL + 1ULL) * inter_size + nb * 128u + col4);
    const float4 sd  = exl3_load_f16_as_f4(suh_dn + static_cast<uint64_t>(e) * inter_size + nb * 128u + col4);

    constexpr uint32_t N_STRIPS = BM / 16u;
    for (uint32_t strip = 0u; strip < N_STRIPS; ++strip) {
        if (strip * 16u >= rows) break;
        const uint32_t strip_mw = (BM == 64u) ? (strip >> 1) : 0u;
        const uint32_t strip_ms = (BM == 64u) ? (strip & 1u) : 0u;
        if (m_wave == strip_mw) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < NS_CNT; ++ns) {
                const uint32_t c_base = n_wave * (NS_CNT * 16u) + ns * 16u + h_hlf * 8u;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sh.epi.g[l_idx][c_base + j] = ag[strip_ms][ns][j];
                    sh.epi.u[l_idx][c_base + j] = au[strip_ms][ns][j];
                }
            }
        }
        exl3_lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t m_loc = strip * 16u + r_sub;
            if (m_loc < rows) {
                const float4 g4  = *reinterpret_cast<const float4*>(&sh.epi.g[r_sub][col4]);
                const float4 u4  = *reinterpret_cast<const float4*>(&sh.epi.u[r_sub][col4]);
                const float4 hg  = exl3_had128_sg(g4, lane);
                const float4 hu  = exl3_had128_sg(u4, lane);
                const float  wt  = s_wt[m_loc];
                const float4 act = make_float4(
                    exl3_situ_f32(hg.x * svg.x, hu.x * svu.x, wt, gate_cap, up_cap) * sd.x,
                    exl3_situ_f32(hg.y * svg.y, hu.y * svu.y, wt, gate_cap, up_cap) * sd.y,
                    exl3_situ_f32(hg.z * svg.z, hu.z * svu.z, wt, gate_cap, up_cap) * sd.z,
                    exl3_situ_f32(hg.w * svg.w, hu.w * svu.w, wt, gate_cap, up_cap) * sd.w);
                const float4 rot = exl3_had128_sg(act, lane);
                exl3_store_f4_as_f16(mid_rot + static_cast<uint64_t>(s0 + m_loc) * inter_size + nb * 128u + col4, rot);
            }
        }
        exl3_lds_barrier();
    }
}

template <uint32_t K_BITS, uint32_t BM>
__global__ __launch_bounds__(256) void exl3_moe_wmma_w2_scatter_f16_kernel(
    const __half* __restrict__   mid_rot,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint32_t* __restrict__ w2,
    const __half* __restrict__   svh_dn,
    uint16_t* __restrict__       y_pair,
    uint32_t hidden_size,
    uint32_t inter_size) {
    static_assert(BM == 16u || BM == 64u, "EXL3 WMMA BM must be 16 or 64");
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb    = blockIdx.x;
    const uint32_t nb_dn = hidden_size >> 7;
    if (nb >= nb_dn) return;

    __shared__ Exl3W2WmmaShared<BM> sh;
    __shared__ uint32_t s_pair[BM];

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = (BM == 64u) ? (wave >> 2) : 0u;
    const uint32_t n_wave = (BM == 64u) ? (wave & 3u) : wave;
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;

    if (tid < BM) {
        s_pair[tid] = (tid < rows) ? static_cast<uint32_t>(pairs[s0 + tid]) : 0u;
    }
    exl3_lds_barrier();

    constexpr uint32_t WPT = 8u * K_BITS;
    const uint32_t kt_dn   = inter_size >> 4;
    const uint64_t stride  = 8ULL * WPT;
    const uint64_t base_d  = (((static_cast<uint64_t>(e) * nb_dn + nb) * kt_dn) * 8ULL + wave) * WPT;
    const uint32_t* __restrict__ pd = w2 + base_d;

    const Exl3LaneMap lm   = exl3_make_lane_map<K_BITS>(lane);
    const uint32_t wn0     = wave * 16u + (lane >> 2);
    const uint32_t wn1     = wn0 + 8u;
    const uint32_t wr0     = (lane & 3u) * 2u;
    const uint32_t w_sw    = (wn0 >> 2) & 1u;
    const uint32_t wr_lo   = (w_sw << 3) | wr0;
    const uint32_t wr_hi   = ((1u ^ w_sw) << 3) | wr0;

    const uint32_t ld_m    = tid >> 2;
    const uint32_t ld_k    = (tid & 3u) << 2;
    const uint32_t ld_k_sw = (((ld_k >> 3) ^ ((ld_m >> 2) & 1u)) << 3) | (ld_k & 7u);
    const bool     ld_in   = (ld_m < BM);
    const bool     ld_ok   = (ld_m < rows);
    const uint64_t ld_off  = ld_ok ? (static_cast<uint64_t>(s0 + ld_m) * inter_size + ld_k) : 0ULL;
    const bool     m_a8    = ((reinterpret_cast<uintptr_t>(mid_rot) & 7ULL) == 0ULL);
    const bool     m_act   = (m_wave * 32u < rows);

    constexpr uint32_t MS_CNT = (BM == 64u) ? 2u : 1u;
    constexpr uint32_t NS_CNT = (BM == 64u) ? 2u : 1u;
    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc[MS_CNT][NS_CNT];
    #pragma unroll
    for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS_CNT; ++ns) acc[ms][ns] = z8;
    }

    auto stage_tile = [&](uint32_t wd_w, uint2 mv, uint32_t b) {
        Exl3Half4 cd0, cd1;
        exl3_decode_shfl_word<K_BITS>(wd_w, lm, cd0, cd1);
        *reinterpret_cast<__half2*>(&sh.gemm.w[b][wn0][wr_lo]) = cd0.lo;
        *reinterpret_cast<__half2*>(&sh.gemm.w[b][wn0][wr_hi]) = cd0.hi;
        *reinterpret_cast<__half2*>(&sh.gemm.w[b][wn1][wr_lo]) = cd1.lo;
        *reinterpret_cast<__half2*>(&sh.gemm.w[b][wn1][wr_hi]) = cd1.hi;
        if (ld_in) {
            *reinterpret_cast<uint2*>(&sh.gemm.m[b][ld_m][ld_k_sw]) = mv;
        }
    };

    if (kt_dn > 0u) {
        uint32_t my_w = exl3_load_lane_word<K_BITS>(pd, lane); pd += stride;
        uint2    mv   = (ld_in && ld_ok) ? exl3_load_f16x4_u2(mid_rot + ld_off, m_a8) : make_uint2(0u, 0u);
        stage_tile(my_w, mv, 0u);
        exl3_lds_barrier();

        uint32_t buf = 0u;
        const uint32_t r_sw_col = (h_hlf ^ ((l_idx >> 2) & 1u)) << 3;
        for (uint32_t kt = 0u; kt < kt_dn; ++kt) {
            const uint32_t next_buf = buf ^ 1u;
            uint32_t my_w_n = 0u;
            uint2    mv_n   = make_uint2(0u, 0u);
            if (kt + 1u < kt_dn) {
                my_w_n = exl3_load_lane_word<K_BITS>(pd, lane); pd += stride;
                if (ld_in && ld_ok) {
                    mv_n = exl3_load_f16x4_u2(mid_rot + ld_off + ((kt + 1u) << 4), m_a8);
                }
            }

            if (m_act) {
                const uint32_t w_base = n_wave * (NS_CNT * 16u) + l_idx;
                #pragma unroll
                for (uint32_t ns = 0u; ns < NS_CNT; ++ns) {
                    const v8f16 wf = exl3_u4_to_v8f16(*reinterpret_cast<const uint4*>(&sh.gemm.w[buf][w_base + ns * 16u][r_sw_col]));
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
                        const uint32_t m_loc = m_wave * 32u + ms * 16u + l_idx;
                        const v8f16 mf = exl3_u4_to_v8f16(*reinterpret_cast<const uint4*>(&sh.gemm.m[buf][m_loc][r_sw_col]));
                        acc[ms][ns] = exl3_wmma_f16_16x16x16(wf, mf, acc[ms][ns]);
                    }
                }
            }

            if (kt + 1u < kt_dn) {
                stage_tile(my_w_n, mv_n, next_buf);
                exl3_lds_barrier();
                buf = next_buf;
            }
        }
        exl3_lds_barrier();
    }

    const uint32_t col4 = lane * 4u;
    const float4 sv = exl3_load_f16_as_f4(svh_dn + static_cast<uint64_t>(e) * hidden_size + nb * 128u + col4);

    constexpr uint32_t N_STRIPS = BM / 16u;
    for (uint32_t strip = 0u; strip < N_STRIPS; ++strip) {
        if (strip * 16u >= rows) break;
        const uint32_t strip_mw = (BM == 64u) ? (strip >> 1) : 0u;
        const uint32_t strip_ms = (BM == 64u) ? (strip & 1u) : 0u;
        if (m_wave == strip_mw) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < NS_CNT; ++ns) {
                const uint32_t c_base = n_wave * (NS_CNT * 16u) + ns * 16u + h_hlf * 8u;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sh.epi.out[l_idx][c_base + j] = acc[strip_ms][ns][j];
                }
            }
        }
        exl3_lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t m_loc = strip * 16u + r_sub;
            if (m_loc < rows) {
                const float4 z4 = *reinterpret_cast<const float4*>(&sh.epi.out[r_sub][col4]);
                const float4 h  = exl3_had128_sg(z4, lane);
                exl3_store_f4_as_bf16(
                    y_pair + static_cast<uint64_t>(s_pair[m_loc]) * hidden_size + nb * 128u + col4,
                    make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w));
            }
        }
        exl3_lds_barrier();
    }
}

// ============================================================================
// 6c. Phase 7 Cooperative `BM=128` FP16 WMMA EXL3 Prefill (`T > 256`)
//     - `w13`: 512T (16 waves = 4 M-waves x 4 N-waves), EXACT 1 trellis decode/wave
//       (waves 0..7 decode Gate, waves 8..15 decode Up -> 2x faster trellis decode!),
//       EXACT 1 `uint4` (16 B) X-load/thread, exact 32 KiB aliased LDS, 1 wave/row epilogue!
//     - `w2`:  256T (8 waves = 2 M-waves x 4 N-waves), EXACT 1 `uint4` (16 B) mid-load/thread,
//       exact 16 KiB aliased LDS!
//     - Halves EXL3 trellis weight reads & MCG decode VALU vs `BM=64` (`PRIV=0, g_inv=0`).
// ============================================================================
union Exl3W13Bm128Shared {
    struct {
        alignas(16) uint16_t xg[2][128][16];  // 8,192 B
        alignas(16) uint16_t xu[2][128][16];  // 8,192 B
        alignas(16) uint16_t wg[2][128][16];  // 8,192 B
        alignas(16) uint16_t wu[2][128][16];  // 8,192 B
    } gemm;                                   // 32,768 B exact!
    struct {
        uint32_t s_tok[128];                  // 512 B (prologue only)
    } pro;
    struct {
        alignas(16) float g[16][132];         // 8,448 B
        alignas(16) float u[16][132];         // 8,448 B
        float             s_wt[128];          // 512 B
    } epi;                                    // 17,408 B <= 32,768 B
};
static_assert(sizeof(Exl3W13Bm128Shared) == 32768u, "Exl3W13Bm128Shared must be exact 32 KiB");

union Exl3W2Bm128Shared {
    struct {
        alignas(16) uint16_t m[2][128][16];   // 8,192 B
        alignas(16) uint16_t w[2][128][16];   // 8,192 B
    } gemm;                                   // 16,384 B exact!
    struct {
        alignas(16) float out[16][132];       // 8,448 B
        uint32_t          s_pair[128];        // 512 B
    } epi;                                    // 8,960 B <= 16,384 B
};
static_assert(sizeof(Exl3W2Bm128Shared) == 16384u, "Exl3W2Bm128Shared must be exact 16 KiB");

template <uint32_t K_BITS>
__global__ __launch_bounds__(512) void exl3_moe_wmma_w13_situ_bm128_f16_kernel(
    const __half* __restrict__   x_rot,
    const float* __restrict__    expert_wts,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint32_t* __restrict__ w13,
    const __half* __restrict__   svh_13,
    const __half* __restrict__   suh_dn,
    __half* __restrict__         mid_rot,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t inter_size,
    uint32_t topk,
    float    gate_cap,
    float    up_cap) {
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb    = blockIdx.x;
    const uint32_t nb_gu = inter_size >> 7;
    if (nb >= nb_gu) return;

    __shared__ Exl3W13Bm128Shared sh;

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;   // 0..15
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;  // 0..3 (32 rows/wave = 2 tiles)
    const uint32_t n_wave = wave & 3u;  // 0..3 (32 cols/wave = 2 tiles)
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;

    if (tid < 128u) {
        if (tid < rows) {
            const uint32_t pr = static_cast<uint32_t>(pairs[s0 + tid]);
            sh.pro.s_tok[tid] = (topk == 8u) ? (pr >> 3) : (pr / topk);
        } else {
            sh.pro.s_tok[tid] = 0u;
        }
    }
    exl3_lds_barrier();

    // 512T X-loading: threads 0..255 load xg (1 uint4/thread), threads 256..511 load xu (1 uint4/thread)!
    const bool     x_is_u  = (tid >= 256u);
    const uint32_t ld_m    = (tid & 255u) >> 1; // 0..127
    const uint32_t ld_k8   = tid & 1u;          // 0 or 1 (8 f16 each = 16 B)
    const uint32_t ld_k_sw = (ld_k8 ^ ((ld_m >> 2) & 1u)) << 3;
    const bool     ld_ok   = (ld_m < rows);
    const __half* __restrict__ x_base = x_is_u ? (x_rot + static_cast<uint64_t>(num_tokens) * hidden_size) : x_rot;
    const uint64_t ld_off  = ld_ok ? (static_cast<uint64_t>(sh.pro.s_tok[ld_m]) * hidden_size + (ld_k8 << 3)) : 0ULL;
    const bool     x_a16   = ((reinterpret_cast<uintptr_t>(x_rot) & 15ULL) == 0ULL) && ((hidden_size & 7u) == 0u);
    exl3_lds_barrier(); // Done reading sh.pro.s_tok before aliasing with sh.gemm!

    // 16-wave W-loading: waves 0..7 decode Gate (8 trellis tiles), waves 8..15 decode Up (8 trellis tiles)!
    constexpr uint32_t WPT = 8u * K_BITS;
    const uint32_t kt_gu   = hidden_size >> 4;
    const uint64_t stride  = 8ULL * WPT;
    const bool     w_is_u  = (wave >= 8u);
    const uint32_t w_sg    = wave & 7u;
    const uint64_t base_w  = ((((static_cast<uint64_t>(e) * nb_gu + nb) * 2ULL + (w_is_u ? 1ULL : 0ULL)) * kt_gu) * 8ULL + w_sg) * WPT;
    const uint32_t* __restrict__ pw = w13 + base_w;

    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    const uint32_t wn0   = w_sg * 16u + (lane >> 2);
    const uint32_t wn1   = wn0 + 8u;
    const uint32_t wr0   = (lane & 3u) * 2u;
    const uint32_t w_sw  = (wn0 >> 2) & 1u;
    const uint32_t wr_lo = (w_sw << 3) | wr0;
    const uint32_t wr_hi = ((1u ^ w_sw) << 3) | wr0;

    const bool m_act = (m_wave * 32u < rows);
    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 ag[2][2] = {{z8, z8}, {z8, z8}};
    v8f32 au[2][2] = {{z8, z8}, {z8, z8}};

    auto stage_tile = [&](uint32_t w_word, uint4 xv, uint32_t b) {
        Exl3Half4 c0, c1;
        exl3_decode_shfl_word<K_BITS>(w_word, lm, c0, c1);
        if (!w_is_u) {
            *reinterpret_cast<__half2*>(&sh.gemm.wg[b][wn0][wr_lo]) = c0.lo;
            *reinterpret_cast<__half2*>(&sh.gemm.wg[b][wn0][wr_hi]) = c0.hi;
            *reinterpret_cast<__half2*>(&sh.gemm.wg[b][wn1][wr_lo]) = c1.lo;
            *reinterpret_cast<__half2*>(&sh.gemm.wg[b][wn1][wr_hi]) = c1.hi;
        } else {
            *reinterpret_cast<__half2*>(&sh.gemm.wu[b][wn0][wr_lo]) = c0.lo;
            *reinterpret_cast<__half2*>(&sh.gemm.wu[b][wn0][wr_hi]) = c0.hi;
            *reinterpret_cast<__half2*>(&sh.gemm.wu[b][wn1][wr_lo]) = c1.lo;
            *reinterpret_cast<__half2*>(&sh.gemm.wu[b][wn1][wr_hi]) = c1.hi;
        }
        if (!x_is_u) {
            *reinterpret_cast<uint4*>(&sh.gemm.xg[b][ld_m][ld_k_sw]) = xv;
        } else {
            *reinterpret_cast<uint4*>(&sh.gemm.xu[b][ld_m][ld_k_sw]) = xv;
        }
    };

    if (kt_gu > 0u) {
        uint32_t my_w = exl3_load_lane_word<K_BITS>(pw, lane); pw += stride;
        uint4    xv   = ld_ok ? exl3_load_f16x8_u4(x_base + ld_off, x_a16) : make_uint4(0u, 0u, 0u, 0u);
        stage_tile(my_w, xv, 0u);
        exl3_lds_barrier();

        uint32_t buf = 0u;
        const uint32_t r_sw_col = (h_hlf ^ ((l_idx >> 2) & 1u)) << 3;
        const uint32_t w_base   = n_wave * 32u + l_idx;
        const uint32_t m_loc0   = m_wave * 32u + l_idx;
        const uint32_t m_loc1   = m_loc0 + 16u;

        for (uint32_t kt = 0u; kt < kt_gu; ++kt) {
            const uint32_t next_buf = buf ^ 1u;
            uint32_t my_w_n = 0u;
            uint4    xv_n   = make_uint4(0u, 0u, 0u, 0u);
            if (kt + 1u < kt_gu) {
                my_w_n = exl3_load_lane_word<K_BITS>(pw, lane); pw += stride;
                if (ld_ok) {
                    xv_n = exl3_load_f16x8_u4(x_base + ld_off + ((kt + 1u) << 4), x_a16);
                }
            }

            if (m_act) {
                const v8f16 xgf0 = exl3_u4_to_v8f16(*reinterpret_cast<const uint4*>(&sh.gemm.xg[buf][m_loc0][r_sw_col]));
                const v8f16 xuf0 = exl3_u4_to_v8f16(*reinterpret_cast<const uint4*>(&sh.gemm.xu[buf][m_loc0][r_sw_col]));
                const v8f16 xgf1 = exl3_u4_to_v8f16(*reinterpret_cast<const uint4*>(&sh.gemm.xg[buf][m_loc1][r_sw_col]));
                const v8f16 xuf1 = exl3_u4_to_v8f16(*reinterpret_cast<const uint4*>(&sh.gemm.xu[buf][m_loc1][r_sw_col]));
                #pragma unroll
                for (uint32_t ns = 0u; ns < 2u; ++ns) {
                    const v8f16 wgf = exl3_u4_to_v8f16(*reinterpret_cast<const uint4*>(&sh.gemm.wg[buf][w_base + ns * 16u][r_sw_col]));
                    const v8f16 wuf = exl3_u4_to_v8f16(*reinterpret_cast<const uint4*>(&sh.gemm.wu[buf][w_base + ns * 16u][r_sw_col]));
                    ag[0][ns] = exl3_wmma_f16_16x16x16(wgf, xgf0, ag[0][ns]);
                    au[0][ns] = exl3_wmma_f16_16x16x16(wuf, xuf0, au[0][ns]);
                    ag[1][ns] = exl3_wmma_f16_16x16x16(wgf, xgf1, ag[1][ns]);
                    au[1][ns] = exl3_wmma_f16_16x16x16(wuf, xuf1, au[1][ns]);
                }
            }

            if (kt + 1u < kt_gu) {
                stage_tile(my_w_n, xv_n, next_buf);
                exl3_lds_barrier();
                buf = next_buf;
            }
        }
        exl3_lds_barrier();
    }

    if (tid < 128u) {
        sh.epi.s_wt[tid] = (tid < rows) ? expert_wts[static_cast<uint32_t>(pairs[s0 + tid])] : 0.0f;
    }
    exl3_lds_barrier();

    const uint32_t col4 = lane * 4u;
    const float4 svg = exl3_load_f16_as_f4(svh_13 + (static_cast<uint64_t>(e) * 2ULL + 0ULL) * inter_size + nb * 128u + col4);
    const float4 svu = exl3_load_f16_as_f4(svh_13 + (static_cast<uint64_t>(e) * 2ULL + 1ULL) * inter_size + nb * 128u + col4);
    const float4 sd  = exl3_load_f16_as_f4(suh_dn + static_cast<uint64_t>(e) * inter_size + nb * 128u + col4);

    for (uint32_t strip = 0u; strip < 8u; ++strip) {
        if (strip * 16u >= rows) break;
        const uint32_t strip_mw = strip >> 1;
        const uint32_t strip_ms = strip & 1u;
        if (m_wave == strip_mw) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < 2u; ++ns) {
                const uint32_t c_base = n_wave * 32u + ns * 16u + h_hlf * 8u;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sh.epi.g[l_idx][c_base + j] = ag[strip_ms][ns][j];
                    sh.epi.u[l_idx][c_base + j] = au[strip_ms][ns][j];
                }
            }
        }
        exl3_lds_barrier();

        // 16 waves = EXACT 1 wave per row of the 16-row strip (2x faster epilogue!)
        const uint32_t m_loc = strip * 16u + wave;
        if (m_loc < rows) {
            const float4 g4  = *reinterpret_cast<const float4*>(&sh.epi.g[wave][col4]);
            const float4 u4  = *reinterpret_cast<const float4*>(&sh.epi.u[wave][col4]);
            const float4 hg  = exl3_had128_sg(g4, lane);
            const float4 hu  = exl3_had128_sg(u4, lane);
            const float  wt  = sh.epi.s_wt[m_loc];
            const float4 act = make_float4(
                exl3_situ_f32(hg.x * svg.x, hu.x * svu.x, wt, gate_cap, up_cap) * sd.x,
                exl3_situ_f32(hg.y * svg.y, hu.y * svu.y, wt, gate_cap, up_cap) * sd.y,
                exl3_situ_f32(hg.z * svg.z, hu.z * svu.z, wt, gate_cap, up_cap) * sd.z,
                exl3_situ_f32(hg.w * svg.w, hu.w * svu.w, wt, gate_cap, up_cap) * sd.w);
            const float4 rot = exl3_had128_sg(act, lane);
            exl3_store_f4_as_f16(mid_rot + static_cast<uint64_t>(s0 + m_loc) * inter_size + nb * 128u + col4, rot);
        }
        exl3_lds_barrier();
    }
}

template <uint32_t K_BITS>
__global__ __launch_bounds__(256, 2) void exl3_moe_wmma_w2_scatter_bm128_f16_kernel(
    const __half* __restrict__   mid_rot,
    const int32_t* __restrict__  pairs,
    const uint2* __restrict__    tile_map,
    const uint32_t* __restrict__ d_num_tiles,
    const uint32_t* __restrict__ w2,
    const __half* __restrict__   svh_dn,
    uint16_t* __restrict__       y_pair,
    uint32_t hidden_size,
    uint32_t inter_size) {
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= d_num_tiles[0]) return;
    const uint32_t nb    = blockIdx.x;
    const uint32_t nb_dn = hidden_size >> 7;
    if (nb >= nb_dn) return;

    __shared__ Exl3W2Bm128Shared sh;

    const uint2    tm   = tile_map[tile_idx];
    const uint32_t e    = tm.x & 0xFFFFu;
    const uint32_t rows = tm.x >> 16;
    const uint32_t s0   = tm.y;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;   // 0..7
    const uint32_t lane   = tid & 31u;
    const uint32_t m_wave = wave >> 2;  // 0..1 (64 rows/wave = 4 tiles)
    const uint32_t n_wave = wave & 3u;  // 0..3 (32 cols/wave = 2 tiles)
    const uint32_t h_hlf  = lane >> 4;
    const uint32_t l_idx  = lane & 15u;

    constexpr uint32_t WPT = 8u * K_BITS;
    const uint32_t kt_dn   = inter_size >> 4;
    const uint64_t stride  = 8ULL * WPT;
    const uint64_t base_d  = (((static_cast<uint64_t>(e) * nb_dn + nb) * kt_dn) * 8ULL + wave) * WPT;
    const uint32_t* __restrict__ pd = w2 + base_d;

    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    const uint32_t wn0   = wave * 16u + (lane >> 2);
    const uint32_t wn1   = wn0 + 8u;
    const uint32_t wr0   = (lane & 3u) * 2u;
    const uint32_t w_sw  = (wn0 >> 2) & 1u;
    const uint32_t wr_lo = (w_sw << 3) | wr0;
    const uint32_t wr_hi = ((1u ^ w_sw) << 3) | wr0;

    // 256T mid_rot loading: EXACT 1 uint4 (16 B = 8 f16) per thread across 128 rows x 16 cols!
    const uint32_t ld_m    = tid >> 1;  // 0..127
    const uint32_t ld_k8   = tid & 1u;  // 0..1
    const uint32_t ld_k_sw = (ld_k8 ^ ((ld_m >> 2) & 1u)) << 3;
    const bool     ld_ok   = (ld_m < rows);
    const uint64_t ld_off  = ld_ok ? (static_cast<uint64_t>(s0 + ld_m) * inter_size + (ld_k8 << 3)) : 0ULL;
    const bool     m_a16   = ((reinterpret_cast<uintptr_t>(mid_rot) & 15ULL) == 0ULL) && ((inter_size & 7u) == 0u);
    const bool     m_act   = (m_wave * 64u < rows);

    const v8f32 z8 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    v8f32 acc[4][2];
    #pragma unroll
    for (uint32_t ms = 0u; ms < 4u; ++ms) {
        acc[ms][0] = z8;
        acc[ms][1] = z8;
    }

    auto stage_tile = [&](uint32_t wd_w, uint4 mv, uint32_t b) {
        Exl3Half4 cd0, cd1;
        exl3_decode_shfl_word<K_BITS>(wd_w, lm, cd0, cd1);
        *reinterpret_cast<__half2*>(&sh.gemm.w[b][wn0][wr_lo]) = cd0.lo;
        *reinterpret_cast<__half2*>(&sh.gemm.w[b][wn0][wr_hi]) = cd0.hi;
        *reinterpret_cast<__half2*>(&sh.gemm.w[b][wn1][wr_lo]) = cd1.lo;
        *reinterpret_cast<__half2*>(&sh.gemm.w[b][wn1][wr_hi]) = cd1.hi;
        *reinterpret_cast<uint4*>(&sh.gemm.m[b][ld_m][ld_k_sw]) = mv;
    };

    if (kt_dn > 0u) {
        uint32_t my_w = exl3_load_lane_word<K_BITS>(pd, lane); pd += stride;
        uint4    mv   = ld_ok ? exl3_load_f16x8_u4(mid_rot + ld_off, m_a16) : make_uint4(0u, 0u, 0u, 0u);
        stage_tile(my_w, mv, 0u);
        exl3_lds_barrier();

        uint32_t buf = 0u;
        const uint32_t r_sw_col = (h_hlf ^ ((l_idx >> 2) & 1u)) << 3;
        const uint32_t w_base   = n_wave * 32u + l_idx;
        const uint32_t m_base   = m_wave * 64u + l_idx;

        for (uint32_t kt = 0u; kt < kt_dn; ++kt) {
            const uint32_t next_buf = buf ^ 1u;
            uint32_t my_w_n = 0u;
            uint4    mv_n   = make_uint4(0u, 0u, 0u, 0u);
            if (kt + 1u < kt_dn) {
                my_w_n = exl3_load_lane_word<K_BITS>(pd, lane); pd += stride;
                if (ld_ok) {
                    mv_n = exl3_load_f16x8_u4(mid_rot + ld_off + ((kt + 1u) << 4), m_a16);
                }
            }

            if (m_act) {
                const v8f16 wf0 = exl3_u4_to_v8f16(*reinterpret_cast<const uint4*>(&sh.gemm.w[buf][w_base +  0u][r_sw_col]));
                const v8f16 wf1 = exl3_u4_to_v8f16(*reinterpret_cast<const uint4*>(&sh.gemm.w[buf][w_base + 16u][r_sw_col]));
                #pragma unroll
                for (uint32_t ms = 0u; ms < 4u; ++ms) {
                    const v8f16 mf = exl3_u4_to_v8f16(*reinterpret_cast<const uint4*>(&sh.gemm.m[buf][m_base + ms * 16u][r_sw_col]));
                    acc[ms][0] = exl3_wmma_f16_16x16x16(wf0, mf, acc[ms][0]);
                    acc[ms][1] = exl3_wmma_f16_16x16x16(wf1, mf, acc[ms][1]);
                }
            }

            if (kt + 1u < kt_dn) {
                stage_tile(my_w_n, mv_n, next_buf);
                exl3_lds_barrier();
                buf = next_buf;
            }
        }
        exl3_lds_barrier();
    }

    if (tid < 128u) {
        sh.epi.s_pair[tid] = (tid < rows) ? static_cast<uint32_t>(pairs[s0 + tid]) : 0u;
    }
    exl3_lds_barrier();

    const uint32_t col4 = lane * 4u;
    const float4 sv = exl3_load_f16_as_f4(svh_dn + static_cast<uint64_t>(e) * hidden_size + nb * 128u + col4);

    for (uint32_t strip = 0u; strip < 8u; ++strip) {
        if (strip * 16u >= rows) break;
        const uint32_t strip_mw = strip >> 2;
        const uint32_t strip_ms = strip & 3u;
        if (m_wave == strip_mw) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < 2u; ++ns) {
                const v8f32 a_sel = (strip_ms == 0u) ? acc[0][ns]
                                  : ((strip_ms == 1u) ? acc[1][ns]
                                  : ((strip_ms == 2u) ? acc[2][ns] : acc[3][ns]));
                const uint32_t c_base = n_wave * 32u + ns * 16u + h_hlf * 8u;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sh.epi.out[l_idx][c_base + j] = a_sel[j];
                }
            }
        }
        exl3_lds_barrier();

        #pragma unroll
        for (uint32_t r_sub = wave; r_sub < 16u; r_sub += 8u) {
            const uint32_t m_loc = strip * 16u + r_sub;
            if (m_loc < rows) {
                const float4 z4 = *reinterpret_cast<const float4*>(&sh.epi.out[r_sub][col4]);
                const float4 h  = exl3_had128_sg(z4, lane);
                exl3_store_f4_as_bf16(
                    y_pair + static_cast<uint64_t>(sh.epi.s_pair[m_loc]) * hidden_size + nb * 128u + col4,
                    make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w));
            }
        }
        exl3_lds_barrier();
    }
}

// ============================================================================
// 7. Grouped Prefill Helpers (`T >= 17`, paired with `hipBLASLt` BF16 -> F32)
// ============================================================================
// Decodes expert `e` `w13` trellis into row-major `[2, I, H]` BF16 (`W_trellis^T` for `trans_b = true`).
// Grid = (nb_gu * 2 * kt_gu, 1, 1), Block = 256 (8 waves = 8 `sg` tiles per `(nb, pass, kt)`).
template <uint32_t K_BITS>
__global__ void exl3_dequant_w13_trellis_bf16_kernel(const uint32_t* w13,
                                                     uint32_t        expert_id,
                                                     uint32_t        inter_size,
                                                     uint32_t        hidden_size,
                                                     uint16_t*       out_bf16) {
    const uint32_t nb_gu = inter_size >> 7;
    const uint32_t kt_gu = hidden_size >> 4;
    const uint32_t total = nb_gu * 2u * kt_gu;
    const uint32_t blk   = blockIdx.x;
    if (blk >= total) return;

    const uint32_t kt   = blk % kt_gu;
    const uint32_t tmp  = blk / kt_gu;
    const uint32_t pass = tmp & 1u;
    const uint32_t nb   = tmp >> 1;

    const uint32_t sg   = threadIdx.x >> 5;  // 0..7
    const uint32_t lane = threadIdx.x & 31u; // 0..31

    constexpr uint32_t WPT = 8u * K_BITS;
    const uint64_t tile_off = (((((static_cast<uint64_t>(expert_id) * nb_gu + nb) * 2ULL + pass) * kt_gu + kt) * 8ULL) + sg) * WPT;

    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    Exl3Half4 w0, w1;
    exl3_decode_tile_fast<K_BITS>(w13 + tile_off, lm, w0, w1);

    const uint32_t r0 = (lane & 3u) * 2u;
    const uint32_t r1 = r0 + 1u;
    const uint32_t r2 = r0 + 8u;
    const uint32_t r3 = r0 + 9u;
    const uint32_t k0 = kt << 4;
    const uint32_t n0 = nb * 128u + sg * 16u + (lane >> 2);
    const uint32_t n1 = n0 + 8u;

    uint16_t* row0 = out_bf16 + (static_cast<uint64_t>(pass) * inter_size + n0) * hidden_size + k0;
    uint16_t* row1 = out_bf16 + (static_cast<uint64_t>(pass) * inter_size + n1) * hidden_size + k0;

    row0[r0] = f2bf_rne(__half2float(__low2half(w0.lo)));
    row0[r1] = f2bf_rne(__half2float(__high2half(w0.lo)));
    row0[r2] = f2bf_rne(__half2float(__low2half(w0.hi)));
    row0[r3] = f2bf_rne(__half2float(__high2half(w0.hi)));

    row1[r0] = f2bf_rne(__half2float(__low2half(w1.lo)));
    row1[r1] = f2bf_rne(__half2float(__high2half(w1.lo)));
    row1[r2] = f2bf_rne(__half2float(__low2half(w1.hi)));
    row1[r3] = f2bf_rne(__half2float(__high2half(w1.hi)));
}

// Decodes expert `e` `w2` trellis into row-major `[H, I]` BF16 (`W2_trellis^T` for `trans_b = true`).
// Grid = (nb_dn * kt_dn, 1, 1), Block = 256 (8 waves = 8 `sg` tiles per `(nb, kt)`).
template <uint32_t K_BITS>
__global__ void exl3_dequant_w2_trellis_bf16_kernel(const uint32_t* w2,
                                                    uint32_t        expert_id,
                                                    uint32_t        hidden_size,
                                                    uint32_t        inter_size,
                                                    uint16_t*       out_bf16) {
    const uint32_t nb_dn = hidden_size >> 7;
    const uint32_t kt_dn = inter_size >> 4;
    const uint32_t total = nb_dn * kt_dn;
    const uint32_t blk   = blockIdx.x;
    if (blk >= total) return;

    const uint32_t kt = blk % kt_dn;
    const uint32_t nb = blk / kt_dn;

    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    constexpr uint32_t WPT = 8u * K_BITS;
    const uint64_t tile_off = ((((static_cast<uint64_t>(expert_id) * nb_dn + nb) * kt_dn + kt) * 8ULL) + sg) * WPT;

    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    Exl3Half4 w0, w1;
    exl3_decode_tile_fast<K_BITS>(w2 + tile_off, lm, w0, w1);

    const uint32_t r0 = (lane & 3u) * 2u;
    const uint32_t r1 = r0 + 1u;
    const uint32_t r2 = r0 + 8u;
    const uint32_t r3 = r0 + 9u;
    const uint32_t k0 = kt << 4;
    const uint32_t n0 = nb * 128u + sg * 16u + (lane >> 2);
    const uint32_t n1 = n0 + 8u;

    uint16_t* row0 = out_bf16 + static_cast<uint64_t>(n0) * inter_size + k0;
    uint16_t* row1 = out_bf16 + static_cast<uint64_t>(n1) * inter_size + k0;

    row0[r0] = f2bf_rne(__half2float(__low2half(w0.lo)));
    row0[r1] = f2bf_rne(__half2float(__high2half(w0.lo)));
    row0[r2] = f2bf_rne(__half2float(__low2half(w0.hi)));
    row0[r3] = f2bf_rne(__half2float(__high2half(w0.hi)));

    row1[r0] = f2bf_rne(__half2float(__low2half(w1.lo)));
    row1[r1] = f2bf_rne(__half2float(__high2half(w1.lo)));
    row1[r2] = f2bf_rne(__half2float(__low2half(w1.hi)));
    row1[r3] = f2bf_rne(__half2float(__high2half(w1.hi)));
}

// Post-hipBLASLt w13 epilogue: H128(z_g)*svh_g, H128(z_u)*svh_u -> exact SiTU * wt * suh_dn -> H128 -> BF16 mid_rot.
// Grid = (I/128, ceil_div(num_rows, 8), 1), Block = 256 (8 waves = 8 rows)
__global__ void exl3_prefill_situ_had128_bf16_kernel(const float*  z_g,
                                                     const float*  z_u,
                                                     const float*  wts_sorted,
                                                     const __half* svh_13,
                                                     const __half* suh_dn,
                                                     uint16_t*     out_mid_rot_bf16,
                                                     uint32_t      expert_id,
                                                     uint32_t      num_rows,
                                                     uint32_t      inter_size,
                                                     float         gate_cap,
                                                     float         up_cap) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.y * 8u + sg;
    const uint32_t nb   = blockIdx.x;
    const uint32_t col  = nb * 128u + lane * 4u;
    if (row >= num_rows || col + 3u >= inter_size) return;

    const float* gp = z_g + static_cast<uint64_t>(row) * inter_size + col;
    const float* up = z_u + static_cast<uint64_t>(row) * inter_size + col;
    const float4 hg  = exl3_had128_sg(make_float4(gp[0], gp[1], gp[2], gp[3]), lane);
    const float4 hu  = exl3_had128_sg(make_float4(up[0], up[1], up[2], up[3]), lane);
    const float4 svg = exl3_load_f16_as_f4(svh_13 + (static_cast<uint64_t>(expert_id) * 2ULL + 0ULL) * inter_size + col);
    const float4 svu = exl3_load_f16_as_f4(svh_13 + (static_cast<uint64_t>(expert_id) * 2ULL + 1ULL) * inter_size + col);
    const float4 sd  = exl3_load_f16_as_f4(suh_dn + static_cast<uint64_t>(expert_id) * inter_size + col);
    const float  wt  = wts_sorted[row];

    const float4 act = make_float4(
        exl3_situ_f32(hg.x * svg.x, hu.x * svu.x, wt, gate_cap, up_cap) * sd.x,
        exl3_situ_f32(hg.y * svg.y, hu.y * svu.y, wt, gate_cap, up_cap) * sd.y,
        exl3_situ_f32(hg.z * svg.z, hu.z * svu.z, wt, gate_cap, up_cap) * sd.z,
        exl3_situ_f32(hg.w * svg.w, hu.w * svu.w, wt, gate_cap, up_cap) * sd.w
    );
    const float4 rot = exl3_had128_sg(act, lane);
    exl3_store_f4_as_bf16(out_mid_rot_bf16 + static_cast<uint64_t>(row) * inter_size + col, rot);
}

// Post-hipBLASLt w2 epilogue: H128(z_dn) * svh_dn -> f2bf_rne -> scatter y_pair[pairs[row], col].
// Grid = (H/128, ceil_div(num_rows, 8), 1), Block = 256 (8 waves = 8 rows)
__global__ void exl3_prefill_post_had128_scatter_kernel(const float*   z_dn,
                                                        const int32_t* pairs,
                                                        const __half*  svh_dn,
                                                        uint16_t*      out_y_pair_bf16,
                                                        uint32_t       expert_id,
                                                        uint32_t       num_rows,
                                                        uint32_t       hidden_size) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.y * 8u + sg;
    const uint32_t nb   = blockIdx.x;
    const uint32_t col  = nb * 128u + lane * 4u;
    if (row >= num_rows || col + 3u >= hidden_size) return;

    const float* zp = z_dn + static_cast<uint64_t>(row) * hidden_size + col;
    const float4 h  = exl3_had128_sg(make_float4(zp[0], zp[1], zp[2], zp[3]), lane);
    const float4 sv = exl3_load_f16_as_f4(svh_dn + static_cast<uint64_t>(expert_id) * hidden_size + col);
    const uint32_t dst_pair = static_cast<uint32_t>(pairs[row]);
    exl3_store_f4_as_bf16(out_y_pair_bf16 + static_cast<uint64_t>(dst_pair) * hidden_size + col,
                          make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w));
}

} // namespace

// ============================================================================
// 8. Host-Callable Launcher Definitions (Pure C++20 ABI in `exl3_launchers.hpp`)
// ============================================================================
void launch_exl3_decode_mcg_verify(void* stream, void* out_mcg_f32_65536) {
    const uint32_t gx = avoid_2048_wave_stall(256u, 1u, 256u);
    hipLaunchKernelGGL(exl3_decode_mcg_verify_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<float*>(out_mcg_f32_65536));
}

void launch_exl3_build_union(void* stream,
                             const void* expert_ids_i32,
                             void* union_buf,
                             void* d_u_count_u32,
                             uint32_t num_rows,
                             uint32_t num_experts,
                             uint32_t topk) {
    hipLaunchKernelGGL(exl3_build_union_kernel, dim3(1u, 1u, 1u), dim3(128u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const int32_t*>(expert_ids_i32),
                       static_cast<uint8_t*>(union_buf),
                       static_cast<uint32_t*>(d_u_count_u32),
                       num_rows, num_experts, topk);
}

void launch_exl3_group_pairs(void* stream,
                             const void* expert_ids_i32,
                             void* pairs_i32,
                             void* inv_perm_i32,
                             void* off_i32,
                             uint32_t num_rows,
                             uint32_t num_experts,
                             uint32_t topk) {
    hipLaunchKernelGGL(exl3_group_pairs_kernel, dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const int32_t*>(expert_ids_i32),
                       static_cast<int32_t*>(pairs_i32),
                       static_cast<int32_t*>(inv_perm_i32),
                       static_cast<int32_t*>(off_i32),
                       num_rows, num_experts, topk);
}

void launch_exl3_gather_x_wts(void* stream,
                              const void* mlp_in_bf16,
                              const void* expert_wts_f32,
                              const void* pairs_i32,
                              void* x_sorted_bf16,
                              void* wts_sorted_f32,
                              uint32_t total_pairs,
                              uint32_t hidden_size,
                              uint32_t topk) {
    if (total_pairs == 0u) return;
    const uint32_t gx = avoid_2048_wave_stall(total_pairs, 1u, 256u);
    hipLaunchKernelGGL(exl3_gather_x_wts_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint16_t*>(mlp_in_bf16),
                       static_cast<const float*>(expert_wts_f32),
                       static_cast<const int32_t*>(pairs_i32),
                       static_cast<uint16_t*>(x_sorted_bf16),
                       static_cast<float*>(wts_sorted_f32),
                       total_pairs, hidden_size, topk);
}

void launch_exl3_combine_prefill(void* stream,
                                 const void* y_pair_bf16,
                                 const void* expert_ids_i32,
                                 void* out_moe_bf16,
                                 uint32_t num_rows,
                                 uint32_t hidden_size,
                                 uint32_t num_experts,
                                 uint32_t topk) {
    const uint64_t total = static_cast<uint64_t>(num_rows) * hidden_size;
    if (total == 0ULL) return;
    auto hs = static_cast<hipStream_t>(stream);
    const bool vec8_ok = ((hidden_size & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(y_pair_bf16) & 15ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(out_moe_bf16) & 15ULL) == 0ULL);
    if (vec8_ok) {
        const uint64_t total_u4 = static_cast<uint64_t>(num_rows) * (hidden_size >> 3);
        const uint32_t blk = (total_u4 <= 16384ULL) ? 64u : 256u;
        const uint32_t gx  = avoid_2048_wave_stall(static_cast<uint32_t>((total_u4 + blk - 1ULL) / blk), 1u, blk);
        hipLaunchKernelGGL(exl3_combine_prefill_vec8_kernel, dim3(gx, 1u, 1u), dim3(blk, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(y_pair_bf16),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<uint16_t*>(out_moe_bf16),
                           num_rows, hidden_size, num_experts, topk);
    } else {
        const uint32_t gx = avoid_2048_wave_stall(static_cast<uint32_t>((total + 255ULL) / 256ULL), 1u, 256u);
        hipLaunchKernelGGL(exl3_combine_prefill_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(y_pair_bf16),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<uint16_t*>(out_moe_bf16),
                           num_rows, hidden_size, num_experts, topk);
    }
}

void launch_exl3_had128_in_dual_f16(void* stream,
                                    const void* x_bf16,
                                    const void* suh_13_f16,
                                    void* out_x_rot_f16,
                                    uint32_t num_rows,
                                    uint32_t hidden_size) {
    if (num_rows == 0u || hidden_size < 128u) return;
    auto hs = static_cast<hipStream_t>(stream);
    if (num_rows == 1u) {
        const uint32_t gx = avoid_2048_wave_stall(hidden_size >> 7, 1u, 32u);
        hipLaunchKernelGGL(exl3_had128_in_dual_r1_f16_kernel, dim3(gx, 1u, 1u), dim3(32u, 1u, 1u), 0, hs,
                           static_cast<const uint16_t*>(x_bf16),
                           static_cast<const __half*>(suh_13_f16),
                           static_cast<__half*>(out_x_rot_f16), hidden_size);
        return;
    }
    const uint32_t gy = exl3_ceil_div(num_rows, 8u);
    const uint32_t gx = avoid_2048_wave_stall(hidden_size >> 7, gy, 256u);
    hipLaunchKernelGGL((exl3_had128_in_dual_kernel<false>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0, hs,
                       static_cast<const uint16_t*>(x_bf16),
                       static_cast<const __half*>(suh_13_f16),
                       out_x_rot_f16, num_rows, hidden_size);
}

void launch_exl3_had128_in_dual_bf16(void* stream,
                                     const void* x_bf16,
                                     const void* suh_13_f16,
                                     void* out_x_rot_bf16,
                                     uint32_t num_rows,
                                     uint32_t hidden_size) {
    if (num_rows == 0u || hidden_size < 128u) return;
    const uint32_t gy = exl3_ceil_div(num_rows, 8u);
    const uint32_t gx = avoid_2048_wave_stall(hidden_size >> 7, gy, 256u);
    hipLaunchKernelGGL((exl3_had128_in_dual_kernel<true>), dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint16_t*>(x_bf16),
                       static_cast<const __half*>(suh_13_f16),
                       out_x_rot_bf16, num_rows, hidden_size);
}

void launch_exl3_moe_w13_r1(void* stream,
                            const void* x_bf16,
                            const void* suh_13_f16,
                            const void* expert_ids_i32,
                            const void* expert_wts_f32,
                            const void* w13_u32,
                            const void* svh_13_f16,
                            const void* suh_dn_f16,
                            void* mid_rot_f16,
                            uint32_t k_bits,
                            const Exl3SimtParams& p) {
    const uint32_t nb_gu = p.inter_size >> 7;
    if (p.topk == 0u || nb_gu == 0u) return;
    const uint32_t gx = avoid_2048_wave_stall(p.topk, nb_gu, 512u);
    dim3 grid(gx, nb_gu, 1u), block(512u, 1u, 1u);
    auto hs = static_cast<hipStream_t>(stream);
    if (k_bits == 3u) {
        hipLaunchKernelGGL((exl3_moe_w13_r1_fhad_kernel<3u>), grid, block, 0, hs,
                           static_cast<const uint16_t*>(x_bf16),
                           static_cast<const __half*>(suh_13_f16),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const float*>(expert_wts_f32),
                           static_cast<const uint32_t*>(w13_u32),
                           static_cast<const __half*>(svh_13_f16),
                           static_cast<const __half*>(suh_dn_f16),
                           static_cast<__half*>(mid_rot_f16), p);
    } else {
        hipLaunchKernelGGL((exl3_moe_w13_r1_fhad_kernel<2u>), grid, block, 0, hs,
                           static_cast<const uint16_t*>(x_bf16),
                           static_cast<const __half*>(suh_13_f16),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const float*>(expert_wts_f32),
                           static_cast<const uint32_t*>(w13_u32),
                           static_cast<const __half*>(svh_13_f16),
                           static_cast<const __half*>(suh_dn_f16),
                           static_cast<__half*>(mid_rot_f16), p);
    }
}

void launch_exl3_moe_w2_r1(void* stream,
                           const void* mid_rot_f16,
                           const void* expert_ids_i32,
                           const void* w2_u32,
                           const void* svh_dn_f16,
                           void* y_pair_bf16,
                           uint32_t k_bits,
                           const Exl3SimtParams& p) {
    const uint32_t nb_dn = p.hidden_size >> 7;
    if (p.topk == 0u || nb_dn == 0u) return;
    const uint32_t gx = avoid_2048_wave_stall(p.topk, nb_dn, 256u);
    dim3 grid(gx, nb_dn, 1u), block(256u, 1u, 1u);
    auto hs = static_cast<hipStream_t>(stream);
    if (k_bits == 3u) {
        hipLaunchKernelGGL((exl3_moe_w2_r1_kernel<3u>), grid, block, 0, hs,
                           static_cast<const __half*>(mid_rot_f16),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const uint32_t*>(w2_u32),
                           static_cast<const __half*>(svh_dn_f16),
                           static_cast<uint16_t*>(y_pair_bf16), p);
    } else {
        hipLaunchKernelGGL((exl3_moe_w2_r1_kernel<2u>), grid, block, 0, hs,
                           static_cast<const __half*>(mid_rot_f16),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const uint32_t*>(w2_u32),
                           static_cast<const __half*>(svh_dn_f16),
                           static_cast<uint16_t*>(y_pair_bf16), p);
    }
}

void launch_exl3_moe_w13_r1_prerot(void* stream,
                                   const void* x_rot_f16,
                                   const void* expert_ids_i32,
                                   const void* expert_wts_f32,
                                   const void* w13_u32,
                                   const void* svh_13_f16,
                                   const void* suh_dn_f16,
                                   void* splitk_partials_f32,
                                   void* mid_rot_f16,
                                   uint32_t k_bits,
                                   const Exl3SimtParams& p) {
    const uint32_t nb_gu = p.inter_size >> 7;
    if (p.topk == 0u || nb_gu == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    const uint32_t gy_sk = nb_gu * 2u;
    const uint32_t gx_sk = avoid_2048_wave_stall(p.topk, gy_sk * 4u, 256u);
    dim3 grid_sk(gx_sk, gy_sk, 4u), block_sk(256u, 1u, 1u);
    if (k_bits == 3u) {
        hipLaunchKernelGGL((exl3_moe_w13_r1_prerot_splitk_kernel<3u>), grid_sk, block_sk, 0, hs,
                           static_cast<const __half*>(x_rot_f16),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const uint32_t*>(w13_u32),
                           static_cast<float*>(splitk_partials_f32), p);
    } else {
        hipLaunchKernelGGL((exl3_moe_w13_r1_prerot_splitk_kernel<2u>), grid_sk, block_sk, 0, hs,
                           static_cast<const __half*>(x_rot_f16),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const uint32_t*>(w13_u32),
                           static_cast<float*>(splitk_partials_f32), p);
    }
    const uint32_t gx_ep = avoid_2048_wave_stall(p.topk, nb_gu, 64u);
    hipLaunchKernelGGL(exl3_moe_w13_r1_epilogue_kernel, dim3(gx_ep, nb_gu, 1u), dim3(64u, 1u, 1u), 0, hs,
                       static_cast<const float*>(splitk_partials_f32),
                       static_cast<const int32_t*>(expert_ids_i32),
                       static_cast<const float*>(expert_wts_f32),
                       static_cast<const __half*>(svh_13_f16),
                       static_cast<const __half*>(suh_dn_f16),
                       static_cast<__half*>(mid_rot_f16), p);
}

void launch_exl3_moe_w2_r1_splitk(void* stream,
                                  const void* mid_rot_f16,
                                  const void* expert_ids_i32,
                                  const void* w2_u32,
                                  const void* svh_dn_f16,
                                  void* splitk_partials_f32,
                                  void* y_pair_bf16,
                                  uint32_t k_bits,
                                  const Exl3SimtParams& p) {
    const uint32_t nb_dn = p.hidden_size >> 7;
    if (p.topk == 0u || nb_dn == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    const uint32_t gx_sk = avoid_2048_wave_stall(p.topk, nb_dn * 4u, 256u);
    dim3 grid_sk(gx_sk, nb_dn, 4u), block_sk(256u, 1u, 1u);
    if (k_bits == 3u) {
        hipLaunchKernelGGL((exl3_moe_w2_r1_splitk_kernel<3u>), grid_sk, block_sk, 0, hs,
                           static_cast<const __half*>(mid_rot_f16),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const uint32_t*>(w2_u32),
                           static_cast<float*>(splitk_partials_f32), p);
    } else {
        hipLaunchKernelGGL((exl3_moe_w2_r1_splitk_kernel<2u>), grid_sk, block_sk, 0, hs,
                           static_cast<const __half*>(mid_rot_f16),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const uint32_t*>(w2_u32),
                           static_cast<float*>(splitk_partials_f32), p);
    }
    const uint32_t gx_ep = avoid_2048_wave_stall(p.topk, nb_dn, 32u);
    hipLaunchKernelGGL(exl3_moe_w2_r1_epilogue_kernel, dim3(gx_ep, nb_dn, 1u), dim3(32u, 1u, 1u), 0, hs,
                       static_cast<const float*>(splitk_partials_f32),
                       static_cast<const int32_t*>(expert_ids_i32),
                       static_cast<const __half*>(svh_dn_f16),
                       static_cast<uint16_t*>(y_pair_bf16), p);
}

void launch_exl3_moe_w13_union(void* stream,
                               const void* x_rot_f16,
                               const void* expert_wts_f32,
                               const void* union_buf,
                               const void* d_u_count_u32,
                               const void* w13_u32,
                               const void* svh_13_f16,
                               const void* suh_dn_f16,
                               void* mid_rot_f16,
                               uint32_t k_bits,
                               uint32_t u_max,
                               const Exl3SimtParams& p) {
    const uint32_t nb_gu = p.inter_size >> 7;
    if (u_max == 0u || nb_gu == 0u) return;
    const uint32_t gx = avoid_2048_wave_stall(u_max, nb_gu, 256u);
    dim3 grid(gx, nb_gu, 1u), block(256u, 1u, 1u);
    auto hs = static_cast<hipStream_t>(stream);
    if (k_bits == 3u) {
        hipLaunchKernelGGL((exl3_moe_w13_union_kernel<3u>), grid, block, 0, hs,
                           static_cast<const __half*>(x_rot_f16),
                           static_cast<const float*>(expert_wts_f32),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count_u32),
                           static_cast<const uint32_t*>(w13_u32),
                           static_cast<const __half*>(svh_13_f16),
                           static_cast<const __half*>(suh_dn_f16),
                           static_cast<__half*>(mid_rot_f16), p);
    } else {
        hipLaunchKernelGGL((exl3_moe_w13_union_kernel<2u>), grid, block, 0, hs,
                           static_cast<const __half*>(x_rot_f16),
                           static_cast<const float*>(expert_wts_f32),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count_u32),
                           static_cast<const uint32_t*>(w13_u32),
                           static_cast<const __half*>(svh_13_f16),
                           static_cast<const __half*>(suh_dn_f16),
                           static_cast<__half*>(mid_rot_f16), p);
    }
}

void launch_exl3_moe_w2_union(void* stream,
                              const void* mid_rot_f16,
                              const void* union_buf,
                              const void* d_u_count_u32,
                              const void* w2_u32,
                              const void* svh_dn_f16,
                              void* y_pair_bf16,
                              uint32_t k_bits,
                              uint32_t u_max,
                              const Exl3SimtParams& p) {
    const uint32_t nb_dn = p.hidden_size >> 7;
    if (u_max == 0u || nb_dn == 0u) return;
    const uint32_t gx = avoid_2048_wave_stall(u_max, nb_dn, 256u);
    dim3 grid(gx, nb_dn, 1u), block(256u, 1u, 1u);
    auto hs = static_cast<hipStream_t>(stream);
    if (k_bits == 3u) {
        hipLaunchKernelGGL((exl3_moe_w2_union_kernel<3u>), grid, block, 0, hs,
                           static_cast<const __half*>(mid_rot_f16),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count_u32),
                           static_cast<const uint32_t*>(w2_u32),
                           static_cast<const __half*>(svh_dn_f16),
                           static_cast<uint16_t*>(y_pair_bf16), p);
    } else {
        hipLaunchKernelGGL((exl3_moe_w2_union_kernel<2u>), grid, block, 0, hs,
                           static_cast<const __half*>(mid_rot_f16),
                           static_cast<const uint8_t*>(union_buf),
                           static_cast<const uint32_t*>(d_u_count_u32),
                           static_cast<const uint32_t*>(w2_u32),
                           static_cast<const __half*>(svh_dn_f16),
                           static_cast<uint16_t*>(y_pair_bf16), p);
    }
}

void launch_exl3_moe_gather_tail(void* stream,
                                 const void* y_pair_bf16,
                                 const void* expert_ids_i32,
                                 void* out_moe_bf16,
                                 const void* sconv_w_bf16,
                                 void* conv_ring_bf16,
                                 const void* attn_out_bf16,
                                 void* blocks_bf16,
                                 void* partial_bf16,
                                 const void* step_params_opt,
                                 const Exl3SimtParams& p) {
    if (p.hidden_size == 0u || p.num_rows == 0u) return;
    if ((p.flags & 1u) == 0u) {
        const uint32_t R = (p.num_rows < 16u) ? p.num_rows : 16u;
        launch_exl3_combine_prefill(stream, y_pair_bf16, expert_ids_i32, out_moe_bf16, R, p.hidden_size, p.num_experts, p.topk);
        return;
    }
    const bool vec2_ok = ((p.hidden_size & 1u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(y_pair_bf16) & 3ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(sconv_w_bf16) & 3ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(conv_ring_bf16) & 3ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(attn_out_bf16) & 3ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(blocks_bf16) & 3ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(partial_bf16) & 3ULL) == 0ULL);
    if (vec2_ok) {
        const uint32_t gx = avoid_2048_wave_stall(exl3_ceil_div(p.hidden_size >> 1, 32u), 1u, 32u);
        hipLaunchKernelGGL(exl3_moe_gather_tail_vec2_kernel, dim3(gx, 1u, 1u), dim3(32u, 1u, 1u), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint32_t*>(y_pair_bf16),
                           static_cast<const int32_t*>(expert_ids_i32),
                           static_cast<const uint32_t*>(sconv_w_bf16),
                           static_cast<uint32_t*>(conv_ring_bf16),
                           static_cast<const uint32_t*>(attn_out_bf16),
                           static_cast<uint32_t*>(blocks_bf16),
                           static_cast<uint32_t*>(partial_bf16),
                           static_cast<const StepParams*>(step_params_opt),
                           p);
        return;
    }
    const uint32_t gx = avoid_2048_wave_stall(exl3_ceil_div(p.hidden_size, 32u), 1u, 32u);
    hipLaunchKernelGGL(exl3_moe_gather_tail_kernel, dim3(gx, 1u, 1u), dim3(32u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint16_t*>(y_pair_bf16),
                       static_cast<const int32_t*>(expert_ids_i32),
                       static_cast<uint16_t*>(out_moe_bf16),
                       static_cast<const uint16_t*>(sconv_w_bf16),
                       static_cast<uint16_t*>(conv_ring_bf16),
                       static_cast<const uint16_t*>(attn_out_bf16),
                       static_cast<uint16_t*>(blocks_bf16),
                       static_cast<uint16_t*>(partial_bf16),
                       static_cast<const StepParams*>(step_params_opt),
                       p);
}

void launch_exl3_dequant_w13_trellis_bf16(void* stream,
                                          const void* w13_u32,
                                          uint32_t expert_id,
                                          uint32_t k_bits,
                                          uint32_t inter_size,
                                          uint32_t hidden_size,
                                          void* out_w13_bf16) {
    const uint32_t nb_gu = inter_size >> 7;
    const uint32_t kt_gu = hidden_size >> 4;
    const uint32_t total = nb_gu * 2u * kt_gu;
    if (total == 0u) return;
    const uint32_t gx = avoid_2048_wave_stall(total, 1u, 256u);
    auto hs = static_cast<hipStream_t>(stream);
    if (k_bits == 3u) {
        hipLaunchKernelGGL((exl3_dequant_w13_trellis_bf16_kernel<3u>), dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint32_t*>(w13_u32), expert_id, inter_size, hidden_size,
                           static_cast<uint16_t*>(out_w13_bf16));
    } else {
        hipLaunchKernelGGL((exl3_dequant_w13_trellis_bf16_kernel<2u>), dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint32_t*>(w13_u32), expert_id, inter_size, hidden_size,
                           static_cast<uint16_t*>(out_w13_bf16));
    }
}

void launch_exl3_dequant_w2_trellis_bf16(void* stream,
                                         const void* w2_u32,
                                         uint32_t expert_id,
                                         uint32_t k_bits,
                                         uint32_t hidden_size,
                                         uint32_t inter_size,
                                         void* out_w2_bf16) {
    const uint32_t nb_dn = hidden_size >> 7;
    const uint32_t kt_dn = inter_size >> 4;
    const uint32_t total = nb_dn * kt_dn;
    if (total == 0u) return;
    const uint32_t gx = avoid_2048_wave_stall(total, 1u, 256u);
    auto hs = static_cast<hipStream_t>(stream);
    if (k_bits == 3u) {
        hipLaunchKernelGGL((exl3_dequant_w2_trellis_bf16_kernel<3u>), dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint32_t*>(w2_u32), expert_id, hidden_size, inter_size,
                           static_cast<uint16_t*>(out_w2_bf16));
    } else {
        hipLaunchKernelGGL((exl3_dequant_w2_trellis_bf16_kernel<2u>), dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0, hs,
                           static_cast<const uint32_t*>(w2_u32), expert_id, hidden_size, inter_size,
                           static_cast<uint16_t*>(out_w2_bf16));
    }
}

void launch_exl3_prefill_situ_had128_bf16(void* stream,
                                          const void* z_g_f32,
                                          const void* z_u_f32,
                                          const void* wts_sorted_f32,
                                          const void* svh_13_f16,
                                          const void* suh_dn_f16,
                                          void* out_mid_rot_bf16,
                                          uint32_t expert_id,
                                          uint32_t num_rows,
                                          uint32_t inter_size,
                                          float gate_cap,
                                          float up_cap) {
    const uint32_t nb_gu = inter_size >> 7;
    if (num_rows == 0u || nb_gu == 0u) return;
    const uint32_t gy = exl3_ceil_div(num_rows, 8u);
    const uint32_t gx = avoid_2048_wave_stall(nb_gu, gy, 256u);
    hipLaunchKernelGGL(exl3_prefill_situ_had128_bf16_kernel, dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const float*>(z_g_f32),
                       static_cast<const float*>(z_u_f32),
                       static_cast<const float*>(wts_sorted_f32),
                       static_cast<const __half*>(svh_13_f16),
                       static_cast<const __half*>(suh_dn_f16),
                       static_cast<uint16_t*>(out_mid_rot_bf16),
                       expert_id, num_rows, inter_size, gate_cap, up_cap);
}

void launch_exl3_prefill_post_had128_scatter(void* stream,
                                             const void* z_dn_f32,
                                             const void* pairs_i32,
                                             const void* svh_dn_f16,
                                             void* out_y_pair_bf16,
                                             uint32_t expert_id,
                                             uint32_t num_rows,
                                             uint32_t hidden_size) {
    const uint32_t nb_dn = hidden_size >> 7;
    if (num_rows == 0u || nb_dn == 0u) return;
    const uint32_t gy = exl3_ceil_div(num_rows, 8u);
    const uint32_t gx = avoid_2048_wave_stall(nb_dn, gy, 256u);
    hipLaunchKernelGGL(exl3_prefill_post_had128_scatter_kernel, dim3(gx, gy, 1u), dim3(256u, 1u, 1u), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const float*>(z_dn_f32),
                       static_cast<const int32_t*>(pairs_i32),
                       static_cast<const __half*>(svh_dn_f16),
                       static_cast<uint16_t*>(out_y_pair_bf16),
                       expert_id, num_rows, hidden_size);
}

void launch_exl3_moe_wmma_w13_situ(void* stream,
                                   const void* x_rot_f16,
                                   const void* expert_wts_f32,
                                   const void* pairs_i32,
                                   const void* tile_map_u2,
                                   const void* d_num_tiles_u32,
                                   const void* w13_u32,
                                   const void* svh_13_f16,
                                   const void* suh_dn_f16,
                                   void* mid_rot_f16,
                                   uint32_t k_bits,
                                   uint32_t max_tiles,
                                   uint32_t num_tokens,
                                   uint32_t hidden_size,
                                   uint32_t inter_size,
                                   uint32_t topk,
                                   float gate_cap,
                                   float up_cap,
                                   uint32_t bm) {
    const uint32_t nb_gu = inter_size >> 7;
    if (max_tiles == 0u || nb_gu == 0u) return;
    auto hs = static_cast<hipStream_t>(stream);
    if (bm == 128u) {
        const uint32_t gx = avoid_2048_wave_stall(nb_gu, max_tiles, 512u);
        dim3 grid(gx, max_tiles, 1u), block(512u, 1u, 1u);
        if (k_bits == 3u) {
            hipLaunchKernelGGL((exl3_moe_wmma_w13_situ_bm128_f16_kernel<3u>), grid, block, 0, hs,
                               static_cast<const __half*>(x_rot_f16),
                               static_cast<const float*>(expert_wts_f32),
                               static_cast<const int32_t*>(pairs_i32),
                               static_cast<const uint2*>(tile_map_u2),
                               static_cast<const uint32_t*>(d_num_tiles_u32),
                               static_cast<const uint32_t*>(w13_u32),
                               static_cast<const __half*>(svh_13_f16),
                               static_cast<const __half*>(suh_dn_f16),
                               static_cast<__half*>(mid_rot_f16),
                               num_tokens, hidden_size, inter_size, topk, gate_cap, up_cap);
        } else {
            hipLaunchKernelGGL((exl3_moe_wmma_w13_situ_bm128_f16_kernel<2u>), grid, block, 0, hs,
                               static_cast<const __half*>(x_rot_f16),
                               static_cast<const float*>(expert_wts_f32),
                               static_cast<const int32_t*>(pairs_i32),
                               static_cast<const uint2*>(tile_map_u2),
                               static_cast<const uint32_t*>(d_num_tiles_u32),
                               static_cast<const uint32_t*>(w13_u32),
                               static_cast<const __half*>(svh_13_f16),
                               static_cast<const __half*>(suh_dn_f16),
                               static_cast<__half*>(mid_rot_f16),
                               num_tokens, hidden_size, inter_size, topk, gate_cap, up_cap);
        }
        return;
    }
    const uint32_t gx = avoid_2048_wave_stall(nb_gu, max_tiles, 256u);
    dim3 grid(gx, max_tiles, 1u), block(256u, 1u, 1u);
    if (bm == 16u) {
        if (k_bits == 3u) {
            hipLaunchKernelGGL((exl3_moe_wmma_w13_situ_f16_kernel<3u, 16u>), grid, block, 0, hs,
                               static_cast<const __half*>(x_rot_f16),
                               static_cast<const float*>(expert_wts_f32),
                               static_cast<const int32_t*>(pairs_i32),
                               static_cast<const uint2*>(tile_map_u2),
                               static_cast<const uint32_t*>(d_num_tiles_u32),
                               static_cast<const uint32_t*>(w13_u32),
                               static_cast<const __half*>(svh_13_f16),
                               static_cast<const __half*>(suh_dn_f16),
                               static_cast<__half*>(mid_rot_f16),
                               num_tokens, hidden_size, inter_size, topk, gate_cap, up_cap);
        } else {
            hipLaunchKernelGGL((exl3_moe_wmma_w13_situ_f16_kernel<2u, 16u>), grid, block, 0, hs,
                               static_cast<const __half*>(x_rot_f16),
                               static_cast<const float*>(expert_wts_f32),
                               static_cast<const int32_t*>(pairs_i32),
                               static_cast<const uint2*>(tile_map_u2),
                               static_cast<const uint32_t*>(d_num_tiles_u32),
                               static_cast<const uint32_t*>(w13_u32),
                               static_cast<const __half*>(svh_13_f16),
                               static_cast<const __half*>(suh_dn_f16),
                               static_cast<__half*>(mid_rot_f16),
                               num_tokens, hidden_size, inter_size, topk, gate_cap, up_cap);
        }
    } else {
        if (k_bits == 3u) {
            hipLaunchKernelGGL((exl3_moe_wmma_w13_situ_f16_kernel<3u, 64u>), grid, block, 0, hs,
                               static_cast<const __half*>(x_rot_f16),
                               static_cast<const float*>(expert_wts_f32),
                               static_cast<const int32_t*>(pairs_i32),
                               static_cast<const uint2*>(tile_map_u2),
                               static_cast<const uint32_t*>(d_num_tiles_u32),
                               static_cast<const uint32_t*>(w13_u32),
                               static_cast<const __half*>(svh_13_f16),
                               static_cast<const __half*>(suh_dn_f16),
                               static_cast<__half*>(mid_rot_f16),
                               num_tokens, hidden_size, inter_size, topk, gate_cap, up_cap);
        } else {
            hipLaunchKernelGGL((exl3_moe_wmma_w13_situ_f16_kernel<2u, 64u>), grid, block, 0, hs,
                               static_cast<const __half*>(x_rot_f16),
                               static_cast<const float*>(expert_wts_f32),
                               static_cast<const int32_t*>(pairs_i32),
                               static_cast<const uint2*>(tile_map_u2),
                               static_cast<const uint32_t*>(d_num_tiles_u32),
                               static_cast<const uint32_t*>(w13_u32),
                               static_cast<const __half*>(svh_13_f16),
                               static_cast<const __half*>(suh_dn_f16),
                               static_cast<__half*>(mid_rot_f16),
                               num_tokens, hidden_size, inter_size, topk, gate_cap, up_cap);
        }
    }
}

void launch_exl3_moe_wmma_w2_scatter(void* stream,
                                     const void* mid_rot_f16,
                                     const void* pairs_i32,
                                     const void* tile_map_u2,
                                     const void* d_num_tiles_u32,
                                     const void* w2_u32,
                                     const void* svh_dn_f16,
                                     void* y_pair_bf16,
                                     uint32_t k_bits,
                                     uint32_t max_tiles,
                                     uint32_t hidden_size,
                                     uint32_t inter_size,
                                     uint32_t bm) {
    const uint32_t nb_dn = hidden_size >> 7;
    if (max_tiles == 0u || nb_dn == 0u) return;
    const uint32_t gx = avoid_2048_wave_stall(nb_dn, max_tiles, 256u);
    dim3 grid(gx, max_tiles, 1u), block(256u, 1u, 1u);
    auto hs = static_cast<hipStream_t>(stream);
    if (bm == 128u) {
        if (k_bits == 3u) {
            hipLaunchKernelGGL((exl3_moe_wmma_w2_scatter_bm128_f16_kernel<3u>), grid, block, 0, hs,
                               static_cast<const __half*>(mid_rot_f16),
                               static_cast<const int32_t*>(pairs_i32),
                               static_cast<const uint2*>(tile_map_u2),
                               static_cast<const uint32_t*>(d_num_tiles_u32),
                               static_cast<const uint32_t*>(w2_u32),
                               static_cast<const __half*>(svh_dn_f16),
                               static_cast<uint16_t*>(y_pair_bf16),
                               hidden_size, inter_size);
        } else {
            hipLaunchKernelGGL((exl3_moe_wmma_w2_scatter_bm128_f16_kernel<2u>), grid, block, 0, hs,
                               static_cast<const __half*>(mid_rot_f16),
                               static_cast<const int32_t*>(pairs_i32),
                               static_cast<const uint2*>(tile_map_u2),
                               static_cast<const uint32_t*>(d_num_tiles_u32),
                               static_cast<const uint32_t*>(w2_u32),
                               static_cast<const __half*>(svh_dn_f16),
                               static_cast<uint16_t*>(y_pair_bf16),
                               hidden_size, inter_size);
        }
        return;
    }
    if (bm == 16u) {
        if (k_bits == 3u) {
            hipLaunchKernelGGL((exl3_moe_wmma_w2_scatter_f16_kernel<3u, 16u>), grid, block, 0, hs,
                               static_cast<const __half*>(mid_rot_f16),
                               static_cast<const int32_t*>(pairs_i32),
                               static_cast<const uint2*>(tile_map_u2),
                               static_cast<const uint32_t*>(d_num_tiles_u32),
                               static_cast<const uint32_t*>(w2_u32),
                               static_cast<const __half*>(svh_dn_f16),
                               static_cast<uint16_t*>(y_pair_bf16),
                               hidden_size, inter_size);
        } else {
            hipLaunchKernelGGL((exl3_moe_wmma_w2_scatter_f16_kernel<2u, 16u>), grid, block, 0, hs,
                               static_cast<const __half*>(mid_rot_f16),
                               static_cast<const int32_t*>(pairs_i32),
                               static_cast<const uint2*>(tile_map_u2),
                               static_cast<const uint32_t*>(d_num_tiles_u32),
                               static_cast<const uint32_t*>(w2_u32),
                               static_cast<const __half*>(svh_dn_f16),
                               static_cast<uint16_t*>(y_pair_bf16),
                               hidden_size, inter_size);
        }
    } else {
        if (k_bits == 3u) {
            hipLaunchKernelGGL((exl3_moe_wmma_w2_scatter_f16_kernel<3u, 64u>), grid, block, 0, hs,
                               static_cast<const __half*>(mid_rot_f16),
                               static_cast<const int32_t*>(pairs_i32),
                               static_cast<const uint2*>(tile_map_u2),
                               static_cast<const uint32_t*>(d_num_tiles_u32),
                               static_cast<const uint32_t*>(w2_u32),
                               static_cast<const __half*>(svh_dn_f16),
                               static_cast<uint16_t*>(y_pair_bf16),
                               hidden_size, inter_size);
        } else {
            hipLaunchKernelGGL((exl3_moe_wmma_w2_scatter_f16_kernel<2u, 64u>), grid, block, 0, hs,
                               static_cast<const __half*>(mid_rot_f16),
                               static_cast<const int32_t*>(pairs_i32),
                               static_cast<const uint2*>(tile_map_u2),
                               static_cast<const uint32_t*>(d_num_tiles_u32),
                               static_cast<const uint32_t*>(w2_u32),
                               static_cast<const __half*>(svh_dn_f16),
                               static_cast<uint16_t*>(y_pair_bf16),
                               hidden_size, inter_size);
        }
    }
}

} // namespace kernels
} // namespace magneto
