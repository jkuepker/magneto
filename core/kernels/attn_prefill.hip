// kernels/attn_prefill.hip — Chunked & Packed Multi-Request Prefill (T = 17..2048, up to 16 Seqs):
// Deferred-Ring-Safe K/V Short-Conv, Q/K/V/R Postproc, Deferred KV/Ring Write, and Double-Buffered
// BF16 Online-Softmax FlashAttention with LDS-Cached On-The-Fly Rank-16 `r @ rel_proj_t`,
// Per-Token Sink, Log-Pos tau(pos), Causal + SWA-1024 Mask, and Vectorized Fused Sigmoid Output Gate!
//
// STRICT gfx1201 NUMERICS GUARDRAIL:
//   Uses BF16 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12`) + FP32 accumulation
//   (or wave32 SIMT BF16 fallback when `!use_wmma_bf16`). NEVER uses FP8 WMMA for attention!
//
// NOTE: Compiled with `-O3 -ffast-math -ffp-contract=fast` via `cmake/HipR9700.cmake`:
//   Every mask/exp2/norm uses finite sentinels (-1e30f) and explicit boolean visibility guards
//   so `-ffast-math` can NEVER produce NaN or division-by-zero artifacts.

#include "attn_common.cuh"
#include "attn_launchers.hpp"

namespace magneto::k_attn {

namespace {

typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));
typedef float  v8f32  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8bf16 u4_to_v8bf16(uint4 x) {
    return __builtin_bit_cast(v8bf16, x);
}

__device__ __forceinline__ uint16_t f32_to_bf16_fast_finite(float x) {
    uint32_t bits = __float_as_uint(x);
    bits += 0x00007FFFu + ((bits >> 16u) & 1u);
    return static_cast<uint16_t>(bits >> 16u);
}

__device__ __forceinline__ uint32_t pack_bf16x2_fast(float lo, float hi) {
    return static_cast<uint32_t>(f32_to_bf16_fast_finite(lo)) |
           (static_cast<uint32_t>(f32_to_bf16_fast_finite(hi)) << 16u);
}

__device__ __forceinline__ float4 ld_bf4_u2(const uint16_t* ptr) {
    const uint2 p = *reinterpret_cast<const uint2*>(ptr);
    return make_float4(bf_lo(p.x), bf_hi(p.x), bf_lo(p.y), bf_hi(p.y));
}

__device__ __forceinline__ void st_bf4_u2(uint16_t* ptr, float4 v) {
    *reinterpret_cast<uint2*>(ptr) = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

__device__ __forceinline__ uint4 ld_bf8_u4_a(const uint16_t* ptr) {
    return *reinterpret_cast<const uint4*>(ptr);
}

// Hardware gfx1201 wave32 BF16 WMMA (16x16x16, FP32 accumulation).
__device__ __forceinline__ v8f32 wmma_bf16_16x16x16(v8bf16 a, v8bf16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

inline bool prefill_hits_2048_stall(uint32_t total_waves) noexcept {
    if (total_waves < 1984u) return false;
    const uint32_t rem = total_waves & 2047u;
    return (rem <= 64u) || (rem >= 1984u);
}

inline uint32_t prefill_pad_grid_avoid_2048(uint32_t g, uint32_t fixed_other, uint32_t waves_per_wg) noexcept {
    if (g == 0u) return 0u;
    while (prefill_hits_2048_stall(g * fixed_other * waves_per_wg)) {
        ++g;
    }
    return g;
}

// Unified per-sequence view shared verbatim by BOTH single-sequence AND packed multi-request
// prefill kernels so packed execution is mathematically guaranteed 0-bit-diff vs sequential!
struct PrefillSeqParams {
    const uint16_t* q_raw;          // [num_tokens, 3072] BF16 (shifted by tok_offset)
    const uint16_t* r_raw;          // [num_tokens, 384]  BF16
    const uint16_t* gate;           // [num_tokens, 3072] BF16
    const uint16_t* sink;           // [num_tokens, 24]   BF16
    const uint16_t* k_raw;          // [num_tokens, 1024] BF16
    const uint16_t* v_raw;          // [num_tokens, 1024] BF16
    const uint16_t* k_taps;         // [num_tokens, 32]   BF16 (or nullptr)
    const uint16_t* v_taps;         // [num_tokens, 32]   BF16 (or nullptr)
    const uint16_t* q_l2_scale;     // [24, 128] BF16
    const uint16_t* rel_l2_scale;   // [24, 16]  BF16
    const uint16_t* rel_proj_t;     // [1024, 16] BF16
    const uint16_t* k_sconv_w;      // [4, 1024] BF16
    const uint16_t* v_sconv_w;      // [4, 1024] BF16
    uint16_t*       conv_ring_k;    // [19, 1024] BF16
    uint16_t*       conv_ring_v;    // [19, 1024] BF16
    void*           kv_cache_k;
    void*           kv_cache_v;
    void*           kv_scales_k;
    void*           kv_scales_v;
    uint16_t*       kv_hot_bf16;
    const int32_t*  page_table;
    uint16_t*       out_gated;      // [num_tokens, 3072] BF16 (shifted by tok_offset)
    uint16_t*       scratch_q;      // [24, scratch_stride, 128] BF16
    uint16_t*       scratch_r;      // [24, scratch_stride, 16]  BF16
    uint16_t*       scratch_k;      // [8,  scratch_stride, 128] BF16
    uint16_t*       scratch_v;      // [8,  scratch_stride, 128] BF16
    uint16_t*       scratch_rel;    // Optional [num_tokens, 24, 1024] BF16 (shifted by tok_offset)
    uint32_t        pos0;
    uint32_t        num_tokens;
    uint32_t        scratch_stride; // T_pad (single) or total_t_pad (packed)
    uint32_t        scratch_off;    // 0 (single) or pad_off[seq] (packed)
    uint32_t        ring_capacity;
    uint32_t        page_tokens;
    uint32_t        kv_dtype;
    bool            is_full_visit;
    bool            rel_on_the_fly;
    bool            has_hot_bf16;
};

__device__ __forceinline__ PrefillSeqParams make_single_seq_params(const AttnPrefillLaunchArgs& a) {
    PrefillSeqParams sp;
    sp.q_raw          = static_cast<const uint16_t*>(a.q_raw);
    sp.r_raw          = static_cast<const uint16_t*>(a.r_raw);
    sp.gate           = static_cast<const uint16_t*>(a.gate);
    sp.sink           = static_cast<const uint16_t*>(a.sink);
    sp.k_raw          = static_cast<const uint16_t*>(a.k_raw);
    sp.v_raw          = static_cast<const uint16_t*>(a.v_raw);
    sp.k_taps         = static_cast<const uint16_t*>(a.k_taps);
    sp.v_taps         = static_cast<const uint16_t*>(a.v_taps);
    sp.q_l2_scale     = static_cast<const uint16_t*>(a.q_l2_scale);
    sp.rel_l2_scale   = static_cast<const uint16_t*>(a.rel_l2_scale);
    sp.rel_proj_t     = static_cast<const uint16_t*>(a.rel_proj_t);
    sp.k_sconv_w      = static_cast<const uint16_t*>(a.k_sconv_w);
    sp.v_sconv_w      = static_cast<const uint16_t*>(a.v_sconv_w);
    sp.conv_ring_k    = static_cast<uint16_t*>(a.conv_ring_k);
    sp.conv_ring_v    = static_cast<uint16_t*>(a.conv_ring_v);
    sp.kv_cache_k     = a.kv_cache_k;
    sp.kv_cache_v     = a.kv_cache_v;
    sp.kv_scales_k    = a.kv_scales_k;
    sp.kv_scales_v    = a.kv_scales_v;
    sp.kv_hot_bf16    = static_cast<uint16_t*>(a.kv_hot_bf16);
    sp.page_table     = static_cast<const int32_t*>(a.page_table);
    sp.out_gated      = static_cast<uint16_t*>(a.out_gated);
    sp.scratch_q      = static_cast<uint16_t*>(a.scratch_q);
    sp.scratch_r      = static_cast<uint16_t*>(a.scratch_r);
    sp.scratch_k      = static_cast<uint16_t*>(a.scratch_k);
    sp.scratch_v      = static_cast<uint16_t*>(a.scratch_v);
    sp.scratch_rel    = static_cast<uint16_t*>(a.scratch_rel);
    sp.pos0           = a.pos0;
    sp.num_tokens     = a.num_tokens;
    sp.scratch_stride = (a.num_tokens + 31u) & ~31u;
    sp.scratch_off    = 0u;
    sp.ring_capacity  = a.ring_capacity;
    sp.page_tokens    = a.page_tokens;
    sp.kv_dtype       = a.kv_dtype;
    sp.is_full_visit  = a.is_full_visit;
    sp.rel_on_the_fly = a.rel_on_the_fly;
    sp.has_hot_bf16   = a.has_hot_bf16;
    return sp;
}

__device__ __forceinline__ PrefillSeqParams make_packed_seq_params(const AttnPrefillPackedLaunchArgs& a,
                                                                   uint32_t seq_idx) {
    const PackedPrefillSeqDescDev& sd = a.seqs[seq_idx];
    const uint64_t off = static_cast<uint64_t>(sd.tok_offset);

    PrefillSeqParams sp;
    sp.q_raw          = static_cast<const uint16_t*>(a.q_raw) + off * kQDim;
    sp.r_raw          = static_cast<const uint16_t*>(a.r_raw) + off * (kNumQHeads * kDRel);
    sp.gate           = static_cast<const uint16_t*>(a.gate)  + off * kQDim;
    sp.sink           = static_cast<const uint16_t*>(a.sink)  + off * kNumQHeads;
    sp.k_raw          = static_cast<const uint16_t*>(a.k_raw) + off * kKVDim;
    sp.v_raw          = static_cast<const uint16_t*>(a.v_raw) + off * kKVDim;
    sp.k_taps         = (a.k_taps != nullptr)
                          ? (static_cast<const uint16_t*>(a.k_taps) + off * (kNumKVHeads * kSConvKernel))
                          : nullptr;
    sp.v_taps         = (a.v_taps != nullptr)
                          ? (static_cast<const uint16_t*>(a.v_taps) + off * (kNumKVHeads * kSConvKernel))
                          : nullptr;
    sp.q_l2_scale     = static_cast<const uint16_t*>(a.q_l2_scale);
    sp.rel_l2_scale   = static_cast<const uint16_t*>(a.rel_l2_scale);
    sp.rel_proj_t     = static_cast<const uint16_t*>(a.rel_proj_t);
    sp.k_sconv_w      = static_cast<const uint16_t*>(a.k_sconv_w);
    sp.v_sconv_w      = static_cast<const uint16_t*>(a.v_sconv_w);
    sp.conv_ring_k    = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(sd.conv_ring_k_ptr));
    sp.conv_ring_v    = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(sd.conv_ring_v_ptr));
    sp.kv_cache_k     = reinterpret_cast<void*>(static_cast<uintptr_t>(sd.kv_cache_k_ptr));
    sp.kv_cache_v     = reinterpret_cast<void*>(static_cast<uintptr_t>(sd.kv_cache_v_ptr));
    sp.kv_scales_k    = reinterpret_cast<void*>(static_cast<uintptr_t>(sd.kv_scales_k_ptr));
    sp.kv_scales_v    = reinterpret_cast<void*>(static_cast<uintptr_t>(sd.kv_scales_v_ptr));
    sp.kv_hot_bf16    = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(sd.kv_hot_bf16_ptr));
    sp.page_table     = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(sd.page_table_ptr));
    sp.out_gated      = static_cast<uint16_t*>(a.out_gated) + off * kQDim;
    sp.scratch_q      = static_cast<uint16_t*>(a.scratch_q);
    sp.scratch_r      = static_cast<uint16_t*>(a.scratch_r);
    sp.scratch_k      = static_cast<uint16_t*>(a.scratch_k);
    sp.scratch_v      = static_cast<uint16_t*>(a.scratch_v);
    sp.scratch_rel    = (a.scratch_rel != nullptr)
                          ? (static_cast<uint16_t*>(a.scratch_rel) + off * (kNumQHeads * kRelExtent))
                          : nullptr;
    sp.pos0           = sd.pos0;
    sp.num_tokens     = sd.tok_len;
    sp.scratch_stride = a.total_t_pad;
    sp.scratch_off    = a.pad_off[seq_idx];
    sp.ring_capacity  = sd.ring_capacity;
    sp.page_tokens    = sd.page_tokens;
    sp.kv_dtype       = a.kv_dtype;
    sp.is_full_visit  = a.is_full_visit;
    sp.rel_on_the_fly = a.rel_on_the_fly;
    sp.has_hot_bf16   = (sd.kv_hot_bf16_ptr != 0ULL);
    return sp;
}

// Fast direct-BF16 KV loader (zero F32->BF16 roundtrip for chunk-local, BF16 cache, and hot BF16).
__device__ __forceinline__ void load_prefill_kv_bf16_u2(uint32_t pos,
                                                        uint32_t kvh,
                                                        uint32_t lane,
                                                        const PrefillSeqParams& sp,
                                                        uint2& out_k2,
                                                        uint2& out_v2) {
    const uint32_t d4 = lane * 4u;
    if (pos >= sp.pos0) {
        const uint64_t off = (static_cast<uint64_t>(kvh) * sp.scratch_stride +
                              sp.scratch_off + (pos - sp.pos0)) * kHeadDim + d4;
        out_k2 = *reinterpret_cast<const uint2*>(sp.scratch_k + off);
        out_v2 = *reinterpret_cast<const uint2*>(sp.scratch_v + off);
        return;
    }
    if (sp.kv_dtype == 0u) {
        const uint64_t row = kv_row_index(pos, kvh, sp.is_full_visit, kNumKVHeads,
                                          sp.ring_capacity, sp.page_tokens, sp.page_table);
        const uint64_t off = row * kHeadDim + d4;
        out_k2 = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(sp.kv_cache_k) + off);
        out_v2 = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(sp.kv_cache_v) + off);
        return;
    }
    if (key_is_in_hot_slab(pos, sp.pos0, sp.has_hot_bf16, sp.kv_dtype) && sp.kv_hot_bf16 != nullptr) {
        const uint32_t slot = (pos < 4u) ? pos : (4u + (pos & 63u));
        out_k2 = *reinterpret_cast<const uint2*>(
            sp.kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, kNumKVHeads, kHeadDim) + d4);
        out_v2 = *reinterpret_cast<const uint2*>(
            sp.kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, kNumKVHeads, kHeadDim) + d4);
        return;
    }
    float4 k4, v4;
    bool is_wht = false;
    load_committed_kv(pos, kvh, lane, sp.pos0,
                      sp.is_full_visit, sp.has_hot_bf16, sp.kv_dtype,
                      kNumKVHeads, kHeadDim, sp.ring_capacity, sp.page_tokens,
                      static_cast<const uint16_t*>(sp.kv_cache_k),
                      static_cast<const uint16_t*>(sp.kv_cache_v),
                      static_cast<const __half*>(sp.kv_scales_k),
                      static_cast<const __half*>(sp.kv_scales_v),
                      sp.kv_hot_bf16, sp.page_table,
                      k4, v4, is_wht);
    if (is_wht) {
        k4 = wht128_wave32(k4, lane); // Self-inverse H_128 recovers unrotated BF16 domain
    }
    out_k2 = make_uint2(pack_bf16x2(k4.x, k4.y), pack_bf16x2(k4.z, k4.w));
    out_v2 = make_uint2(pack_bf16x2(v4.x, v4.y), pack_bf16x2(v4.z, v4.w));
}

// Unrotated FP32 KV loader for SIMT fallback path.
__device__ __forceinline__ void load_prefill_kv_unrotated_f4(uint32_t pos,
                                                             uint32_t kvh,
                                                             uint32_t lane,
                                                             const PrefillSeqParams& sp,
                                                             float4& out_k,
                                                             float4& out_v) {
    const uint32_t d4 = lane * 4u;
    if (pos >= sp.pos0) {
        const uint64_t off = (static_cast<uint64_t>(kvh) * sp.scratch_stride +
                              sp.scratch_off + (pos - sp.pos0)) * kHeadDim + d4;
        out_k = ld_bf4(sp.scratch_k + off);
        out_v = ld_bf4(sp.scratch_v + off);
        return;
    }
    bool is_wht = false;
    load_committed_kv(pos, kvh, lane, sp.pos0,
                      sp.is_full_visit, sp.has_hot_bf16, sp.kv_dtype,
                      kNumKVHeads, kHeadDim, sp.ring_capacity, sp.page_tokens,
                      static_cast<const uint16_t*>(sp.kv_cache_k),
                      static_cast<const uint16_t*>(sp.kv_cache_v),
                      static_cast<const __half*>(sp.kv_scales_k),
                      static_cast<const __half*>(sp.kv_scales_v),
                      sp.kv_hot_bf16, sp.page_table,
                      out_k, out_v, is_wht);
    if (is_wht) {
        out_k = wht128_wave32(out_k, lane);
    }
}

// ============================================================================
// 1. Shared Deferred-Ring-Safe Prefill Prologue Body
// ============================================================================
__device__ __forceinline__ void prefill_prologue_body(const PrefillSeqParams& sp,
                                                      uint32_t h,
                                                      uint32_t t,
                                                      uint32_t lane) {
    const uint32_t d4        = lane * 4u;
    const uint64_t st_idx    = static_cast<uint64_t>(sp.scratch_off) + t;
    const uint64_t q_dst_off = (static_cast<uint64_t>(h) * sp.scratch_stride + st_idx) * kHeadDim + d4;
    const uint64_t r_dst_off = (static_cast<uint64_t>(h) * sp.scratch_stride + st_idx) * kDRel;

    if (t >= sp.num_tokens) {
        if (h < kNumKVHeads) {
            const uint64_t kv_off = (static_cast<uint64_t>(h) * sp.scratch_stride + st_idx) * kHeadDim + d4;
            *reinterpret_cast<uint2*>(sp.scratch_k + kv_off) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(sp.scratch_v + kv_off) = make_uint2(0u, 0u);
        }
        *reinterpret_cast<uint2*>(sp.scratch_q + q_dst_off) = make_uint2(0u, 0u);
        if (lane < kDRel) {
            sp.scratch_r[r_dst_off + lane] = 0u;
        }
        return;
    }

    const uint32_t pos = sp.pos0 + t;

    if (h < kNumKVHeads) {
        const uint32_t kvh    = h;
        const uint32_t kv_c   = kKVDim;
        const uint32_t kvh_of = kvh * kHeadDim + d4;
        const float    cscale = sp.is_full_visit ? kInvSqrt9 : kInvSqrt5;

        float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (sp.is_full_visit && sp.k_taps != nullptr && sp.v_taps != nullptr) {
            const uint64_t toff = (static_cast<uint64_t>(t) * kNumKVHeads + kvh) * kSConvKernel;
            #pragma unroll
            for (uint32_t l = 0u; l < kSConvKernel; ++l) {
                dt_k[l] = bf16_to_f32(sp.k_taps[toff + l]);
                dt_v[l] = bf16_to_f32(sp.v_taps[toff + l]);
            }
        }

        const float4 xk_cur = ld_bf4_u2(sp.k_raw + static_cast<uint64_t>(t) * kv_c + kvh_of);
        const float4 xv_cur = ld_bf4_u2(sp.v_raw + static_cast<uint64_t>(t) * kv_c + kvh_of);
        float4 k_sum = xk_cur;
        float4 v_sum = xv_cur;

        #pragma unroll
        for (uint32_t l = 0u; l < kSConvKernel; ++l) {
            const int64_t src_p = static_cast<int64_t>(pos) - static_cast<int64_t>(l);
            float4 xk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (src_p >= 0) {
                if (l == 0u) {
                    xk = xk_cur;
                    xv = xv_cur;
                } else if (static_cast<uint32_t>(src_p) < sp.pos0) {
                    const uint32_t rp = static_cast<uint32_t>(src_p) % kConvRingRows;
                    xk = ld_bf4_u2(sp.conv_ring_k + static_cast<uint64_t>(rp) * kv_c + kvh_of);
                    xv = ld_bf4_u2(sp.conv_ring_v + static_cast<uint64_t>(rp) * kv_c + kvh_of);
                } else {
                    const uint32_t tr = static_cast<uint32_t>(src_p) - sp.pos0;
                    xk = ld_bf4_u2(sp.k_raw + static_cast<uint64_t>(tr) * kv_c + kvh_of);
                    xv = ld_bf4_u2(sp.v_raw + static_cast<uint64_t>(tr) * kv_c + kvh_of);
                }
            }
            const float4 wk0 = ld_bf4_u2(sp.k_sconv_w + static_cast<uint64_t>(l) * kv_c + kvh_of);
            const float4 wv0 = ld_bf4_u2(sp.v_sconv_w + static_cast<uint64_t>(l) * kv_c + kvh_of);
            k_sum.x = fmaf(wk0.x + dt_k[l], xk.x, k_sum.x);
            k_sum.y = fmaf(wk0.y + dt_k[l], xk.y, k_sum.y);
            k_sum.z = fmaf(wk0.z + dt_k[l], xk.z, k_sum.z);
            k_sum.w = fmaf(wk0.w + dt_k[l], xk.w, k_sum.w);
            v_sum.x = fmaf(wv0.x + dt_v[l], xv.x, v_sum.x);
            v_sum.y = fmaf(wv0.y + dt_v[l], xv.y, v_sum.y);
            v_sum.z = fmaf(wv0.z + dt_v[l], xv.z, v_sum.z);
            v_sum.w = fmaf(wv0.w + dt_v[l], xv.w, v_sum.w);
        }

        const float4 kc    = rA4_f32(make_float4(k_sum.x * cscale, k_sum.y * cscale,
                                                 k_sum.z * cscale, k_sum.w * cscale));
        const float4 vc    = rA4_f32(make_float4(v_sum.x * cscale, v_sum.y * cscale,
                                                 v_sum.z * cscale, v_sum.w * cscale));
        const float  k_ss  = wave_sum_f32(dot4_f32(kc, kc));
        const float  k_mul = fminf(kQkL2Clip / (sqrtf(k_ss) + kSrcEps), 1.0f);
        const float4 k_fin = rA4_f32(make_float4(kc.x * k_mul, kc.y * k_mul, kc.z * k_mul, kc.w * k_mul));

        const float  v_ss  = wave_sum_f32(dot4_f32(vc, vc));
        const float  v_inv = rsqrtf(v_ss * (1.0f / static_cast<float>(kHeadDim)) + kRmsNormEps);
        const float4 v_fin = rA4_f32(make_float4(vc.x * v_inv, vc.y * v_inv, vc.z * v_inv, vc.w * v_inv));

        const uint64_t kv_off = (static_cast<uint64_t>(kvh) * sp.scratch_stride + st_idx) * kHeadDim + d4;
        st_bf4_u2(sp.scratch_k + kv_off, k_fin);
        st_bf4_u2(sp.scratch_v + kv_off, v_fin);
    }

    // Q scale + L2-clip
    const uint64_t q_in   = (static_cast<uint64_t>(t) * kNumQHeads + h) * kHeadDim + d4;
    const float4   q_raw4 = ld_bf4_u2(sp.q_raw + q_in);
    const float4   q_sc4  = ld_bf4_u2(sp.q_l2_scale + h * kHeadDim + d4);
    const float4   qs4    = make_float4(q_raw4.x * q_sc4.x, q_raw4.y * q_sc4.y,
                                        q_raw4.z * q_sc4.z, q_raw4.w * q_sc4.w);
    const float    q_ss   = wave_sum_f32(dot4_f32(qs4, qs4));
    const float    q_mul  = fminf(kQkL2Clip / (sqrtf(q_ss) + kSrcEps), 1.0f);
    float4         q_fin  = rA4_f32(make_float4(qs4.x * q_mul, qs4.y * q_mul,
                                                qs4.z * q_mul, qs4.w * q_mul));

    // R scale + L2-clip
    float r_el = 0.0f;
    if (lane < kDRel) {
        const uint64_t r_in = (static_cast<uint64_t>(t) * kNumQHeads + h) * kDRel + lane;
        r_el = bf16_to_f32(sp.r_raw[r_in]) * bf16_to_f32(sp.rel_l2_scale[h * kDRel + lane]);
    }
    const float r_ss  = wave_sum_f32(r_el * r_el);
    const float r_mul = fminf(kRelL2Clip / (sqrtf(r_ss) + kSrcEps), 1.0f);
    float       r_fin = rA_f32(r_el * r_mul);

    // Log-pos tau(pos) on FULL visits ONLY (NEVER applied to K!)
    if (sp.is_full_visit && pos + 1u > kLogScalingNFloor) {
        const float ratio = static_cast<float>(pos + 1u) / static_cast<float>(kLogScalingNFloor);
        const float tau   = 1.0f + kLogScalingAlpha * logf(ratio);
        q_fin = rA4_f32(make_float4(q_fin.x * tau, q_fin.y * tau, q_fin.z * tau, q_fin.w * tau));
        r_fin = rA_f32(r_fin * tau);
    }

    st_bf4_u2(sp.scratch_q + q_dst_off, q_fin);
    if (lane < kDRel) {
        sp.scratch_r[r_dst_off + lane] = f32_to_bf16(r_fin);
    }

    // Optional materialized rel_buf ONLY when !rel_on_the_fly
    if (!sp.rel_on_the_fly && sp.scratch_rel != nullptr) {
        float rv[kDRel];
        #pragma unroll
        for (uint32_t j = 0u; j < kDRel; ++j) {
            rv[j] = __shfl(r_fin, static_cast<int>(j), 32);
        }
        uint16_t* rel_dst = sp.scratch_rel + (static_cast<uint64_t>(t) * kNumQHeads + h) * kRelExtent;
        for (uint32_t d = lane; d < kRelExtent; d += 32u) {
            const uint16_t* rp  = sp.rel_proj_t + static_cast<uint64_t>(d) * kDRel;
            float           acc = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < kDRel; ++j) {
                acc = fmaf(rv[j], bf16_to_f32(rp[j]), acc);
            }
            rel_dst[d] = f32_to_bf16(acc);
        }
    }
}

__global__ void __launch_bounds__(256) k_prefill_prologue(AttnPrefillLaunchArgs a) {
    const uint32_t h     = blockIdx.x;
    const uint32_t wave  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t t     = blockIdx.y * 8u + wave;
    const uint32_t T_pad = (a.num_tokens + 31u) & ~31u;
    if (h >= kNumQHeads || t >= T_pad) return;
    const PrefillSeqParams sp = make_single_seq_params(a);
    prefill_prologue_body(sp, h, t, lane);
}

__global__ void __launch_bounds__(256) k_prefill_prologue_packed(AttnPrefillPackedLaunchArgs a) {
    const uint32_t h    = blockIdx.x;
    const uint32_t tile = blockIdx.y >> 2u;
    const uint32_t sub  = blockIdx.y & 3u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (h >= kNumQHeads || tile >= a.num_tiles) return;
    const uint32_t seq_idx = static_cast<uint32_t>(a.tile_seq[tile]);
    const uint32_t qb      = static_cast<uint32_t>(a.tile_qb[tile]);
    const uint32_t t       = qb * 32u + sub * 8u + wave;
    const PrefillSeqParams sp = make_packed_seq_params(a, seq_idx);
    prefill_prologue_body(sp, h, t, lane);
}

// ============================================================================
// 2. Phase 6 BK=32 XOR-Swizzled BF16 WMMA FlashAttention Prefill
//    (`v_wmma_f32_16x16x16_bf16`, FP32 Acc, ZERO FP8 WMMA, ZERO `global_inv`!)
//
// Phase 6 gfx1201 Optimizations:
//   - BK = 32 single-buffered XOR-swizzled LDS (18,432 B = 18.0 KB -> 3 WGs/CU on 64 KB LDS!):
//       * `uint4 s_k[32][16]`  (8,192 B, swizzle `c8 ^ (tk & 7)`)         — 0 bank conflicts on WMMA read!
//       * `uint4 s_vt[128][4]` (8,192 B, swizzle `c4 ^ ((d >> 1) & 3)`)   — 0 bank conflicts on WMMA read!
//       * `uint4 s_rp[64][2]`  (2,048 B)                                  — covers all 63 active rel_pos distances!
//   - Pure-LDS `lds_barrier()` (`g_inv = 0`, eliminating 2,048 CU L0/L1 cache flushes/WG at 32K!).
//   - 100% coalesced `uint4` (`global_load_b128`) K/V loads for BOTH BF16 and cold WHT-Q4/WHT-Q8
//     (1 `uint4` K = 16 int8 = exact 1 K-scale block; 1 `uint4` V-Q4 = 32 nibbles = exact 1 V-scale block!).
//   - Wave-shuffle packed `ds_store_b32` V transpose into `s_vt` (2x fewer LDS stores vs scalar `ds_store_b16`!).
//   - Joint 32-key online softmax (2x fewer `o_acc *= alpha` rescalings, 2x `qf` register reuse across `sacc0/sacc1`).
// ============================================================================
__device__ __forceinline__ uint2 unpack_i8x4_bf16x2(uint32_t w, float sc) {
    const float x0 = static_cast<float>(static_cast<int8_t>(w       )) * sc;
    const float x1 = static_cast<float>(static_cast<int8_t>(w >>  8u)) * sc;
    const float x2 = static_cast<float>(static_cast<int8_t>(w >> 16u)) * sc;
    const float x3 = static_cast<float>(static_cast<int8_t>(w >> 24u)) * sc;
    return make_uint2(pack_bf16x2_fast(x0, x1), pack_bf16x2_fast(x2, x3));
}

__device__ __forceinline__ uint4 unpack_q4x8_bf16x4(uint32_t w, float sv, float bias) {
    const float x0 = fmaf(static_cast<float>((w       ) & 15u), sv, bias);
    const float x1 = fmaf(static_cast<float>((w >>  4u) & 15u), sv, bias);
    const float x2 = fmaf(static_cast<float>((w >>  8u) & 15u), sv, bias);
    const float x3 = fmaf(static_cast<float>((w >> 12u) & 15u), sv, bias);
    const float x4 = fmaf(static_cast<float>((w >> 16u) & 15u), sv, bias);
    const float x5 = fmaf(static_cast<float>((w >> 20u) & 15u), sv, bias);
    const float x6 = fmaf(static_cast<float>((w >> 24u) & 15u), sv, bias);
    const float x7 = fmaf(static_cast<float>((w >> 28u) & 15u), sv, bias);
    return make_uint4(pack_bf16x2_fast(x0, x1), pack_bf16x2_fast(x2, x3),
                      pack_bf16x2_fast(x4, x5), pack_bf16x2_fast(x6, x7));
}

__device__ __forceinline__ void store_vt_pair_b32(uint4 (&s_vt)[128][4],
                                                  uint32_t d0,
                                                  uint32_t tk,
                                                  uint32_t w32,
                                                  int shfl_delta) {
    const uint32_t peer = __shfl_xor(w32, shfl_delta, 32);
    const bool     odd  = (tk & 1u) != 0u;
    const uint32_t val  = odd ? ((peer >> 16u) | (w32 & 0xFFFF0000u))
                              : ((w32 & 0xFFFFu) | ((peer & 0xFFFFu) << 16u));
    const uint32_t dw   = d0 + (tk & 1u);
    const uint32_t sc4  = (tk >> 3u) ^ ((dw >> 1u) & 3u);
    const uint32_t s2   = (tk & 7u) >> 1u;
    reinterpret_cast<uint32_t*>(&s_vt[dw][sc4])[s2] = val;
}

template <bool IS_QUANT, uint32_t BQ = 32u>
__device__ __forceinline__ void prefill_wmma_bf16_tile_body(const PrefillSeqParams& sp,
                                                            uint32_t qb,
                                                            uint32_t kvh,
                                                            uint32_t tid) {
    static_assert(BQ == 32u || BQ == 64u, "BQ must be 32 or 64");
    constexpr uint32_t kQTiles  = BQ >> 4u;             // 2 (BQ=32) or 4 (BQ=64)
    constexpr uint32_t kNWaves  = kGqaRatio * kQTiles;  // 6 (BQ=32) or 12 (BQ=64)
    constexpr uint32_t kNTh     = kNWaves * 32u;        // 192 or 384
    constexpr uint32_t kRpRows  = (BQ == 64u) ? 96u : 64u;
    constexpr uint32_t kRpLoads = kRpRows * 2u;         // 192 (BQ=64) or 128 (BQ=32)

    const uint32_t wave = tid >> 5u; // 0 .. kNWaves-1
    const uint32_t lane = tid & 31u; // 0..31

    const uint32_t T     = sp.num_tokens;
    const uint32_t pos0  = sp.pos0;
    const uint32_t q_blk = qb * BQ;
    if (q_blk >= T) return;

    const uint32_t hg    = (BQ == 64u) ? (wave >> 2u) : (wave >> 1u); // 0..2 (GQA head)
    const uint32_t qt    = (BQ == 64u) ? (wave & 3u)  : (wave & 1u);  // 0..kQTiles-1 (16-row Q subtile)
    const uint32_t head  = kvh * kGqaRatio + hg;
    const uint32_t h_hlf = lane >> 4u; // 0..1
    const uint32_t n_row = lane & 15u; // 0..15

    const uint32_t q_tok   = q_blk + qt * 16u + n_row;
    const uint32_t q_abs   = pos0 + q_tok;
    const bool     q_valid = (q_tok < T);

    // Load Q fragment for this wave: 8 steps of 8 contiguous bf16 (64*h_hlf + 8*ks .. +7)
    v8bf16 qf[8];
    const uint64_t  q_st_tok = static_cast<uint64_t>(sp.scratch_off) + (q_valid ? q_tok : 0u);
    const uint16_t* q_base   = sp.scratch_q +
                               (static_cast<uint64_t>(head) * sp.scratch_stride + q_st_tok) * kHeadDim +
                               64u * h_hlf;
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const uint4 raw = q_valid ? ld_bf8_u4_a(q_base + 8u * ks) : make_uint4(0u, 0u, 0u, 0u);
        qf[ks] = u4_to_v8bf16(raw);
    }

    // Load compact BF16 R vector [16] into 2x uint4 (8 VGPRs)
    uint4 r_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 r_hi = make_uint4(0u, 0u, 0u, 0u);
    if (q_valid && sp.rel_on_the_fly) {
        const uint16_t* r_ptr = sp.scratch_r +
                                (static_cast<uint64_t>(head) * sp.scratch_stride + q_st_tok) * kDRel;
        r_lo = ld_bf8_u4_a(r_ptr);
        r_hi = ld_bf8_u4_a(r_ptr + 8u);
    }

    // Key 32-token tile range visible to ANY query in [q_blk .. min(T, q_blk + BQ) - 1]
    const uint32_t first_abs = pos0 + q_blk;
    const uint32_t last_abs  = pos0 + min(T, q_blk + BQ) - 1u;
    const uint32_t k_lo_abs  = (sp.is_full_visit || first_abs + 1u <= kSlidingWindow)
                                 ? 0u : (first_abs + 1u - kSlidingWindow);
    const uint32_t kt_lo     = k_lo_abs >> 5u;
    const uint32_t kt_hi     = (last_abs + 32u) >> 5u; // exclusive 32-key tile count

    // XOR-swizzled 18.0 KB (BQ=32) / 19.0 KB (BQ=64) LDS (3 WGs/CU on gfx1201 64 KB LDS, 0 bank conflicts!).
    __shared__ alignas(16) uint4 s_k[32][16];      // 8,192 B
    __shared__ alignas(16) uint4 s_vt[128][4];     // 8,192 B
    __shared__ alignas(16) uint4 s_rp[kRpRows][2]; // 2,048 B or 3,072 B

    float m_val  = -1e30f;
    float l_val  = 0.0f;
    bool  has_kv = false;
    v8f32 o_acc[8];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o_acc[dt] = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint16_t* rel_proj_p = sp.rel_proj_t;
    const uint16_t* rel_buf_p  = sp.scratch_rel;
    const float     sc2        = kInvSqrt128 * kLog2E;

    // WHT-domain cold range (compiled ONLY in `IS_QUANT == true` specialization -> BF16 has 0 WHT/scale regs!).
    const bool     can_wht_cold = IS_QUANT && kv_uses_wht(sp.kv_dtype) && (sp.pos0 > 0u) &&
                                  (!sp.is_full_visit || sp.page_tokens == 256u);
    const uint32_t cold_limit   = sp.has_hot_bf16 ? ((sp.pos0 > 48u) ? (sp.pos0 - 48u) : 0u) : sp.pos0;
    const uint32_t cold_kt_lo   = can_wht_cold ? max((k_lo_abs + 31u) >> 5u, sp.has_hot_bf16 ? 1u : 0u) : kt_hi;
    const uint32_t cold_kt_hi   = can_wht_cold ? min(kt_hi, cold_limit >> 5u) : kt_hi;
    const bool     has_wht_cold = can_wht_cold && (cold_kt_lo < cold_kt_hi);

    // Coalesced `uint4` BK=32 tile loader (BF16 scratch/committed & 100%-overlapped WHT-Q4/Q8 cold paths).
    auto load_tile_32 = [&](uint32_t kt, bool use_cold_wht) {
        const uint32_t k_start = kt << 5u;

        if constexpr (IS_QUANT) {
            if (use_cold_wht) {
                const bool is_vq4 = (sp.kv_dtype == 3u);
                const int8_t*  pk_base  = nullptr;
                const uint8_t* pv_base  = nullptr;
                const __half*  sk_base  = nullptr;
                const __half*  sv_base  = nullptr;
                uint32_t       base_tok = 0u;
                if (sp.is_full_visit) {
                    const uint32_t pg          = static_cast<uint32_t>(sp.page_table[k_start >> 8u]);
                    const uint64_t pg_row_base = (static_cast<uint64_t>(pg) * kNumKVHeads + kvh) * 256ULL;
                    pk_base  = static_cast<const int8_t*>(sp.kv_cache_k) + pg_row_base * kHeadDim;
                    pv_base  = static_cast<const uint8_t*>(sp.kv_cache_v) + pg_row_base * (is_vq4 ? 64ULL : 128ULL);
                    sk_base  = static_cast<const __half*>(sp.kv_scales_k) + pg_row_base * 8ULL;
                    sv_base  = static_cast<const __half*>(sp.kv_scales_v) + pg_row_base * 4ULL;
                    base_tok = k_start & 255u;
                } else {
                    const uint64_t head_row_base = static_cast<uint64_t>(kvh) * sp.ring_capacity;
                    pk_base  = static_cast<const int8_t*>(sp.kv_cache_k) + head_row_base * kHeadDim;
                    pv_base  = static_cast<const uint8_t*>(sp.kv_cache_v) + head_row_base * (is_vq4 ? 64ULL : 128ULL);
                    sk_base  = static_cast<const __half*>(sp.kv_scales_k) + head_row_base * 8ULL;
                    sv_base  = static_cast<const __half*>(sp.kv_scales_v) + head_row_base * 4ULL;
                    base_tok = k_start % sp.ring_capacity;
                }

                auto load_kq8_item = [&](uint32_t idx) {
                    const uint32_t tk  = idx >> 3u; // 0..31
                    const uint32_t blk = idx & 7u;  // 0..7
                    uint32_t tok = base_tok + tk;
                    if (!sp.is_full_visit && tok >= sp.ring_capacity) tok -= sp.ring_capacity;
                    const uint4 kq = *reinterpret_cast<const uint4*>(pk_base + static_cast<uint64_t>(tok) * kHeadDim + blk * 16u);
                    const float sk = __half2float(sk_base[static_cast<uint64_t>(tok) * 8u + blk]);
                    const uint2 b0 = unpack_i8x4_bf16x2(kq.x, sk);
                    const uint2 b1 = unpack_i8x4_bf16x2(kq.y, sk);
                    const uint2 b2 = unpack_i8x4_bf16x2(kq.z, sk);
                    const uint2 b3 = unpack_i8x4_bf16x2(kq.w, sk);
                    const uint32_t sw = tk & 7u;
                    s_k[tk][(blk * 2u     ) ^ sw] = make_uint4(b0.x, b0.y, b1.x, b1.y);
                    s_k[tk][(blk * 2u + 1u) ^ sw] = make_uint4(b2.x, b2.y, b3.x, b3.y);
                };

                auto load_vq4_item = [&](uint32_t vtid) {
                    const uint32_t tk  = vtid >> 2u; // 0..31
                    const uint32_t blk = vtid & 3u;  // 0..3 (32-dim scale block)
                    uint32_t tok = base_tok + tk;
                    if (!sp.is_full_visit && tok >= sp.ring_capacity) tok -= sp.ring_capacity;
                    const uint4 vp   = *reinterpret_cast<const uint4*>(pv_base + static_cast<uint64_t>(tok) * 64u + blk * 16u);
                    const float sv   = __half2float(sv_base[static_cast<uint64_t>(tok) * 4u + blk]);
                    const float bias = -8.0f * sv;
                    const uint32_t d_base = blk * 32u;

                    {
                        const uint4 v0 = unpack_q4x8_bf16x4(vp.x, sv, bias);
                        store_vt_pair_b32(s_vt, d_base +  0u, tk, v0.x, 4);
                        store_vt_pair_b32(s_vt, d_base +  2u, tk, v0.y, 4);
                        store_vt_pair_b32(s_vt, d_base +  4u, tk, v0.z, 4);
                        store_vt_pair_b32(s_vt, d_base +  6u, tk, v0.w, 4);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    {
                        const uint4 v1 = unpack_q4x8_bf16x4(vp.y, sv, bias);
                        store_vt_pair_b32(s_vt, d_base +  8u, tk, v1.x, 4);
                        store_vt_pair_b32(s_vt, d_base + 10u, tk, v1.y, 4);
                        store_vt_pair_b32(s_vt, d_base + 12u, tk, v1.z, 4);
                        store_vt_pair_b32(s_vt, d_base + 14u, tk, v1.w, 4);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    {
                        const uint4 v2 = unpack_q4x8_bf16x4(vp.z, sv, bias);
                        store_vt_pair_b32(s_vt, d_base + 16u, tk, v2.x, 4);
                        store_vt_pair_b32(s_vt, d_base + 18u, tk, v2.y, 4);
                        store_vt_pair_b32(s_vt, d_base + 20u, tk, v2.z, 4);
                        store_vt_pair_b32(s_vt, d_base + 22u, tk, v2.w, 4);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    {
                        const uint4 v3 = unpack_q4x8_bf16x4(vp.w, sv, bias);
                        store_vt_pair_b32(s_vt, d_base + 24u, tk, v3.x, 4);
                        store_vt_pair_b32(s_vt, d_base + 26u, tk, v3.y, 4);
                        store_vt_pair_b32(s_vt, d_base + 28u, tk, v3.z, 4);
                        store_vt_pair_b32(s_vt, d_base + 30u, tk, v3.w, 4);
                    }
                };

                if (is_vq4) {
                    if constexpr (BQ == 64u) {
                        // Phase 7 1-shot 100%-overlapped WHT-Q4 load: 256 K-Q8 (waves 0..7) || 128 V-Q4 (waves 8..11)!
                        if (tid < 256u) {
                            load_kq8_item(tid);
                        } else {
                            load_vq4_item(tid - 256u);
                        }
                    } else {
                        // BQ=32 (192 threads): 192 K-Q8, then 128 V-Q4 (waves 0..3) || 64 K-Q8 tail (waves 4..5)!
                        load_kq8_item(tid);
                        if (tid < 128u) {
                            load_vq4_item(tid);
                        } else {
                            load_kq8_item(tid + 64u);
                        }
                    }
                } else {
                    const int8_t* pv8 = reinterpret_cast<const int8_t*>(pv_base);
                    #pragma nounroll
                    for (uint32_t idx = tid; idx < 256u; idx += kNTh) {
                        load_kq8_item(idx);
                    }
                    #pragma nounroll
                    for (uint32_t idx = tid; idx < 256u; idx += kNTh) {
                        const uint32_t tk   = idx >> 3u; // 0..31
                        const uint32_t blk8 = idx & 7u;  // 0..7 (16-dim chunk)
                        uint32_t tok = base_tok + tk;
                        if (!sp.is_full_visit && tok >= sp.ring_capacity) tok -= sp.ring_capacity;
                        const uint4 vq = *reinterpret_cast<const uint4*>(pv8 + static_cast<uint64_t>(tok) * kHeadDim + blk8 * 16u);
                        const float sv = __half2float(sv_base[static_cast<uint64_t>(tok) * 4u + (blk8 >> 1u)]);
                        const uint32_t d_base = blk8 * 16u;
                        const uint2 b0 = unpack_i8x4_bf16x2(vq.x, sv);
                        store_vt_pair_b32(s_vt, d_base +  0u, tk, b0.x, 8);
                        store_vt_pair_b32(s_vt, d_base +  2u, tk, b0.y, 8);
                        const uint2 b1 = unpack_i8x4_bf16x2(vq.y, sv);
                        store_vt_pair_b32(s_vt, d_base +  4u, tk, b1.x, 8);
                        store_vt_pair_b32(s_vt, d_base +  6u, tk, b1.y, 8);
                        const uint2 b2 = unpack_i8x4_bf16x2(vq.z, sv);
                        store_vt_pair_b32(s_vt, d_base +  8u, tk, b2.x, 8);
                        store_vt_pair_b32(s_vt, d_base + 10u, tk, b2.y, 8);
                        const uint2 b3 = unpack_i8x4_bf16x2(vq.w, sv);
                        store_vt_pair_b32(s_vt, d_base + 12u, tk, b3.x, 8);
                        store_vt_pair_b32(s_vt, d_base + 14u, tk, b3.y, 8);
                    }
                }
            } else if (k_start >= pos0 && k_start + 31u < pos0 + T) {
                // Chunk-local BF16 fast path: 512 coalesced uint4 loads + shfl_xor(16) ds_store_b32!
                const uint64_t  base_off = (static_cast<uint64_t>(kvh) * sp.scratch_stride +
                                            sp.scratch_off + (k_start - pos0)) * kHeadDim;
                const uint16_t* sk_p     = sp.scratch_k + base_off;
                const uint16_t* sv_p     = sp.scratch_v + base_off;
                #pragma nounroll
                for (uint32_t idx = tid; idx < 512u; idx += kNTh) {
                    const uint32_t tk  = idx >> 4u; // 0..31
                    const uint32_t c8  = idx & 15u; // 0..15
                    const uint64_t off = static_cast<uint64_t>(tk) * kHeadDim + c8 * 8u;
                    const uint4 ku = ld_bf8_u4_a(sk_p + off);
                    const uint4 vu = ld_bf8_u4_a(sv_p + off);
                    s_k[tk][c8 ^ (tk & 7u)] = ku;
                    const uint32_t d0 = c8 * 8u;
                    store_vt_pair_b32(s_vt, d0 + 0u, tk, vu.x, 16);
                    store_vt_pair_b32(s_vt, d0 + 2u, tk, vu.y, 16);
                    store_vt_pair_b32(s_vt, d0 + 4u, tk, vu.z, 16);
                    store_vt_pair_b32(s_vt, d0 + 6u, tk, vu.w, 16);
                }
            } else {
                const uint32_t d4 = lane * 4u;
                #pragma nounroll
                for (uint32_t tk = wave; tk < 32u; tk += kNWaves) {
                    const uint32_t kpos = k_start + tk;
                    uint2 k2 = make_uint2(0u, 0u);
                    uint2 v2 = make_uint2(0u, 0u);
                    if (kpos >= k_lo_abs && kpos < pos0 + T) {
                        load_prefill_kv_bf16_u2(kpos, kvh, lane, sp, k2, v2);
                    }
                    reinterpret_cast<uint2*>(&s_k[tk][(lane >> 1u) ^ (tk & 7u)])[lane & 1u] = k2;
                    const uint32_t c4 = tk >> 3u;
                    const uint32_t t7 = tk & 7u;
                    reinterpret_cast<uint16_t*>(&s_vt[d4 + 0u][c4 ^ (((d4 + 0u) >> 1u) & 3u)])[t7] = static_cast<uint16_t>(v2.x & 0xFFFFu);
                    reinterpret_cast<uint16_t*>(&s_vt[d4 + 1u][c4 ^ (((d4 + 1u) >> 1u) & 3u)])[t7] = static_cast<uint16_t>(v2.x >> 16u);
                    reinterpret_cast<uint16_t*>(&s_vt[d4 + 2u][c4 ^ (((d4 + 2u) >> 1u) & 3u)])[t7] = static_cast<uint16_t>(v2.y & 0xFFFFu);
                    reinterpret_cast<uint16_t*>(&s_vt[d4 + 3u][c4 ^ (((d4 + 3u) >> 1u) & 3u)])[t7] = static_cast<uint16_t>(v2.y >> 16u);
                }
            }
        } else {
            (void)use_cold_wht;
            if (k_start >= pos0 && k_start + 31u < pos0 + T) {
                const uint64_t  base_off = (static_cast<uint64_t>(kvh) * sp.scratch_stride +
                                            sp.scratch_off + (k_start - pos0)) * kHeadDim;
                const uint16_t* sk_p     = sp.scratch_k + base_off;
                const uint16_t* sv_p     = sp.scratch_v + base_off;
                #pragma nounroll
                for (uint32_t idx = tid; idx < 512u; idx += kNTh) {
                    const uint32_t tk  = idx >> 4u;
                    const uint32_t c8  = idx & 15u;
                    const uint64_t off = static_cast<uint64_t>(tk) * kHeadDim + c8 * 8u;
                    const uint4 ku = ld_bf8_u4_a(sk_p + off);
                    const uint4 vu = ld_bf8_u4_a(sv_p + off);
                    s_k[tk][c8 ^ (tk & 7u)] = ku;
                    const uint32_t d0 = c8 * 8u;
                    store_vt_pair_b32(s_vt, d0 + 0u, tk, vu.x, 16);
                    store_vt_pair_b32(s_vt, d0 + 2u, tk, vu.y, 16);
                    store_vt_pair_b32(s_vt, d0 + 4u, tk, vu.z, 16);
                    store_vt_pair_b32(s_vt, d0 + 6u, tk, vu.w, 16);
                }
            } else if (k_start >= k_lo_abs && k_start + 31u < pos0 && (!sp.is_full_visit || sp.page_tokens == 256u)) {
                const uint16_t* pk_base  = nullptr;
                const uint16_t* pv_base  = nullptr;
                uint32_t        base_tok = 0u;
                if (sp.is_full_visit) {
                    const uint32_t pg          = static_cast<uint32_t>(sp.page_table[k_start >> 8u]);
                    const uint64_t pg_row_base = (static_cast<uint64_t>(pg) * kNumKVHeads + kvh) * 256ULL;
                    pk_base  = static_cast<const uint16_t*>(sp.kv_cache_k) + pg_row_base * kHeadDim;
                    pv_base  = static_cast<const uint16_t*>(sp.kv_cache_v) + pg_row_base * kHeadDim;
                    base_tok = k_start & 255u;
                } else {
                    const uint64_t head_row_base = static_cast<uint64_t>(kvh) * sp.ring_capacity;
                    pk_base  = static_cast<const uint16_t*>(sp.kv_cache_k) + head_row_base * kHeadDim;
                    pv_base  = static_cast<const uint16_t*>(sp.kv_cache_v) + head_row_base * kHeadDim;
                    base_tok = k_start % sp.ring_capacity;
                }
                #pragma nounroll
                for (uint32_t idx = tid; idx < 512u; idx += kNTh) {
                    const uint32_t tk = idx >> 4u;
                    const uint32_t c8 = idx & 15u;
                    uint32_t tok = base_tok + tk;
                    if (!sp.is_full_visit && tok >= sp.ring_capacity) tok -= sp.ring_capacity;
                    const uint64_t off = static_cast<uint64_t>(tok) * kHeadDim + c8 * 8u;
                    const uint4 ku = ld_bf8_u4_a(pk_base + off);
                    const uint4 vu = ld_bf8_u4_a(pv_base + off);
                    s_k[tk][c8 ^ (tk & 7u)] = ku;
                    const uint32_t d0 = c8 * 8u;
                    store_vt_pair_b32(s_vt, d0 + 0u, tk, vu.x, 16);
                    store_vt_pair_b32(s_vt, d0 + 2u, tk, vu.y, 16);
                    store_vt_pair_b32(s_vt, d0 + 4u, tk, vu.z, 16);
                    store_vt_pair_b32(s_vt, d0 + 6u, tk, vu.w, 16);
                }
            } else {
                const uint32_t d4 = lane * 4u;
                #pragma nounroll
                for (uint32_t tk = wave; tk < 32u; tk += kNWaves) {
                    const uint32_t kpos = k_start + tk;
                    uint2 k2 = make_uint2(0u, 0u);
                    uint2 v2 = make_uint2(0u, 0u);
                    if (kpos >= k_lo_abs && kpos < pos0 + T) {
                        if (kpos >= pos0) {
                            const uint64_t off = (static_cast<uint64_t>(kvh) * sp.scratch_stride +
                                                  sp.scratch_off + (kpos - pos0)) * kHeadDim + d4;
                            k2 = *reinterpret_cast<const uint2*>(sp.scratch_k + off);
                            v2 = *reinterpret_cast<const uint2*>(sp.scratch_v + off);
                        } else {
                            const uint64_t row = kv_row_index(kpos, kvh, sp.is_full_visit, kNumKVHeads,
                                                              sp.ring_capacity, sp.page_tokens, sp.page_table);
                            k2 = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(sp.kv_cache_k) + row * kHeadDim + d4);
                            v2 = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(sp.kv_cache_v) + row * kHeadDim + d4);
                        }
                    }
                    reinterpret_cast<uint2*>(&s_k[tk][(lane >> 1u) ^ (tk & 7u)])[lane & 1u] = k2;
                    const uint32_t c4 = tk >> 3u;
                    const uint32_t t7 = tk & 7u;
                    reinterpret_cast<uint16_t*>(&s_vt[d4 + 0u][c4 ^ (((d4 + 0u) >> 1u) & 3u)])[t7] = static_cast<uint16_t>(v2.x & 0xFFFFu);
                    reinterpret_cast<uint16_t*>(&s_vt[d4 + 1u][c4 ^ (((d4 + 1u) >> 1u) & 3u)])[t7] = static_cast<uint16_t>(v2.x >> 16u);
                    reinterpret_cast<uint16_t*>(&s_vt[d4 + 2u][c4 ^ (((d4 + 2u) >> 1u) & 3u)])[t7] = static_cast<uint16_t>(v2.y & 0xFFFFu);
                    reinterpret_cast<uint16_t*>(&s_vt[d4 + 3u][c4 ^ (((d4 + 3u) >> 1u) & 3u)])[t7] = static_cast<uint16_t>(v2.y >> 16u);
                }
            }
        }

        // Load <=kRpRows active rel_proj_t rows in 1 coalesced uint4 load per thread (tid < kRpLoads)!
        if (sp.rel_on_the_fly && (first_abs < k_start + 31u + kRelExtent)) {
            if (tid < kRpLoads) {
                const uint32_t d_base = (first_abs > k_start + 31u) ? (first_abs - (k_start + 31u)) : 0u;
                const uint32_t r_idx  = tid >> 1u;
                const uint32_t h8     = tid & 1u;
                const uint32_t d      = d_base + r_idx;
                uint4 rp_u4 = make_uint4(0u, 0u, 0u, 0u);
                if (d < kRelExtent) {
                    rp_u4 = ld_bf8_u4_a(rel_proj_p + static_cast<uint64_t>(d) * kDRel + h8 * 8u);
                }
                s_rp[r_idx][h8] = rp_u4;
            }
        }
    };

    // Unified single-instance tile runner (BF16 runs 1 phase; Quant/WHT runs up to 3 phases with WHT(Q) cold path).
    const uint32_t rem_lo   = has_wht_cold ? cold_kt_hi : kt_lo;
    const uint32_t n_phases = IS_QUANT ? 3u : 1u;

    for (uint32_t ph = 0u; ph < n_phases; ++ph) {
        uint32_t ph_lo        = kt_hi;
        uint32_t ph_hi        = kt_hi;
        bool     use_cold_wht = false;

        if constexpr (!IS_QUANT) {
            ph_lo = kt_lo;
            ph_hi = kt_hi;
        } else {
            if (ph == 0u) {
                if (has_wht_cold && kt_lo < cold_kt_lo) {
                    ph_lo = kt_lo;
                    ph_hi = cold_kt_lo;
                }
            } else if (ph == 1u) {
                if (has_wht_cold) {
                    if (kt_lo < cold_kt_lo) lds_barrier();
                    const uint32_t d4 = lane * 4u;
                    for (uint32_t h_i = 0u; h_i < kGqaRatio; ++h_i) {
                        const uint32_t h_abs = kvh * kGqaRatio + h_i;
                        for (uint32_t qh = 0u; qh < (BQ >> 5u); ++qh) {
                            for (uint32_t r = wave; r < 32u; r += kNWaves) {
                                const uint32_t qr = q_blk + qh * 32u + r;
                                uint2 qw2 = make_uint2(0u, 0u);
                                if (qr < T) {
                                    const uint64_t qoff = (static_cast<uint64_t>(h_abs) * sp.scratch_stride +
                                                           sp.scratch_off + qr) * kHeadDim + d4;
                                    const float4 qw4 = wht128_wave32(ld_bf4_u2(sp.scratch_q + qoff), lane);
                                    qw2 = make_uint2(pack_bf16x2_fast(qw4.x, qw4.y), pack_bf16x2_fast(qw4.z, qw4.w));
                                }
                                reinterpret_cast<uint2*>(&s_k[r][(lane >> 1u) ^ (r & 7u)])[lane & 1u] = qw2;
                            }
                            lds_barrier();
                            if (hg == h_i && ((qt >> 1u) == qh)) {
                                const uint32_t qr_s = (qt & 1u) * 16u + n_row;
                                const uint32_t sw   = n_row & 7u;
                                #pragma unroll
                                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                                    qf[ks] = u4_to_v8bf16(s_k[qr_s][(8u * h_hlf + ks) ^ sw]);
                                }
                            }
                            lds_barrier();
                        }
                    }
                    ph_lo        = cold_kt_lo;
                    ph_hi        = cold_kt_hi;
                    use_cold_wht = true;
                }
            } else {
                if (rem_lo < kt_hi) {
                    if (has_wht_cold) {
                        const uint16_t* q_reload = sp.scratch_q +
                            (static_cast<uint64_t>(head) * sp.scratch_stride + q_st_tok) * kHeadDim +
                            64u * h_hlf;
                        #pragma unroll
                        for (uint32_t ks = 0u; ks < 8u; ++ks) {
                            const uint4 raw = q_valid ? ld_bf8_u4_a(q_reload + 8u * ks) : make_uint4(0u, 0u, 0u, 0u);
                            qf[ks] = u4_to_v8bf16(raw);
                        }
                        lds_barrier();
                    }
                    ph_lo = rem_lo;
                    ph_hi = kt_hi;
                }
            }
        }

        if (ph_lo >= ph_hi) continue;

        const uint32_t sw_k = n_row & 7u;
        const uint32_t sw_v = (n_row >> 1u) & 3u;
        const uint32_t c4_0 = (0u + h_hlf) ^ sw_v;
        const uint32_t c4_1 = (2u + h_hlf) ^ sw_v;

        for (uint32_t kt = ph_lo; kt < ph_hi; ++kt) {
            load_tile_32(kt, use_cold_wht);
            lds_barrier();

            const uint32_t k_start = kt << 5u;

            // S0^T = K[0..15] @ Q^T and S1^T = K[16..31] @ Q^T via gfx1201 BF16 WMMA (2x qf reuse!)
            // sched_barrier at ks==3 caps hoisted ds_load_b128 window to 4x4 VGPRs -> PRIV=0!
            v8f32 sacc0 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            v8f32 sacc1 = v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t c8_sw = (8u * h_hlf + ks) ^ sw_k;
                const uint4    kf0   = s_k[      n_row][c8_sw];
                const uint4    kf1   = s_k[16u + n_row][c8_sw];
                sacc0 = wmma_bf16_16x16x16(u4_to_v8bf16(kf0), qf[ks], sacc0);
                sacc1 = wmma_bf16_16x16x16(u4_to_v8bf16(kf1), qf[ks], sacc1);
                if (ks == 3u) __builtin_amdgcn_sched_barrier(0);
            }

            const bool tile_all_vis = (k_start + 31u <= first_abs) &&
                                      (sp.is_full_visit || (last_abs < k_start + kSlidingWindow));
            const bool tile_has_rel = (first_abs < k_start + 31u + kRelExtent);

            float alpha    = 1.0f;
            uint4 pb0      = make_uint4(0u, 0u, 0u, 0u);
            uint4 pb1      = make_uint4(0u, 0u, 0u, 0u);
            bool  tile_vis = false;
            bool  sub1_vis = true;

            // In-place softmax over sacc0/sacc1 (zero sv0/sv1/w00..w17 temporaries -> -32 VGPRs!)
            auto pack_exp_half = [](const v8f32& sc, float mn, uint32_t vmask, bool all_v, float& rs_io) -> uint4 {
                const float w0 = (all_v || (vmask &   1u)) ? exp2f(sc[0] - mn) : 0.0f;
                const float w1 = (all_v || (vmask &   2u)) ? exp2f(sc[1] - mn) : 0.0f;
                const uint32_t p0 = pack_bf16x2_fast(w0, w1);
                rs_io += (w0 + w1);
                const float w2 = (all_v || (vmask &   4u)) ? exp2f(sc[2] - mn) : 0.0f;
                const float w3 = (all_v || (vmask &   8u)) ? exp2f(sc[3] - mn) : 0.0f;
                const uint32_t p1 = pack_bf16x2_fast(w2, w3);
                rs_io += (w2 + w3);
                const float w4 = (all_v || (vmask &  16u)) ? exp2f(sc[4] - mn) : 0.0f;
                const float w5 = (all_v || (vmask &  32u)) ? exp2f(sc[5] - mn) : 0.0f;
                const uint32_t p2 = pack_bf16x2_fast(w4, w5);
                rs_io += (w4 + w5);
                const float w6 = (all_v || (vmask &  64u)) ? exp2f(sc[6] - mn) : 0.0f;
                const float w7 = (all_v || (vmask & 128u)) ? exp2f(sc[7] - mn) : 0.0f;
                const uint32_t p3 = pack_bf16x2_fast(w6, w7);
                rs_io += (w6 + w7);
                return make_uint4(p0, p1, p2, p3);
            };

            if (tile_all_vis) {
                float mx_local = -1e30f;
                if (!tile_has_rel) {
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const float s0 = sacc0[e] * sc2;
                        const float s1 = sacc1[e] * sc2;
                        sacc0[e] = s0;
                        sacc1[e] = s1;
                        mx_local = fmaxf(mx_local, fmaxf(s0, s1));
                    }
                } else {
                    const uint32_t d_base = (first_abs > k_start + 31u) ? (first_abs - (k_start + 31u)) : 0u;
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const uint32_t kpos0 = k_start + 8u * h_hlf + e;
                        const uint32_t kpos1 = kpos0 + 16u;
                        float s0 = sacc0[e] * sc2;
                        float s1 = sacc1[e] * sc2;
                        if (q_valid) {
                            const uint32_t dist0 = q_abs - kpos0;
                            if (dist0 < kRelExtent) {
                                if (sp.rel_on_the_fly) {
                                    const uint32_t ri0 = dist0 - d_base;
                                    const float    rb0 = dot8_bf16(r_lo, s_rp[ri0][0]) + dot8_bf16(r_hi, s_rp[ri0][1]);
                                    s0 += bf16_to_f32(f32_to_bf16(rb0)) * kLog2E;
                                } else if (rel_buf_p != nullptr) {
                                    s0 += bf16_to_f32(rel_buf_p[(static_cast<uint64_t>(q_tok) * kNumQHeads + head) * kRelExtent + dist0]) * kLog2E;
                                }
                            }
                            const uint32_t dist1 = q_abs - kpos1;
                            if (dist1 < kRelExtent) {
                                if (sp.rel_on_the_fly) {
                                    const uint32_t ri1 = dist1 - d_base;
                                    const float    rb1 = dot8_bf16(r_lo, s_rp[ri1][0]) + dot8_bf16(r_hi, s_rp[ri1][1]);
                                    s1 += bf16_to_f32(f32_to_bf16(rb1)) * kLog2E;
                                } else if (rel_buf_p != nullptr) {
                                    s1 += bf16_to_f32(rel_buf_p[(static_cast<uint64_t>(q_tok) * kNumQHeads + head) * kRelExtent + dist1]) * kLog2E;
                                }
                            }
                        }
                        sacc0[e] = s0;
                        sacc1[e] = s1;
                        mx_local = fmaxf(mx_local, fmaxf(s0, s1));
                    }
                }

                const float mx_tile = fmaxf(mx_local, __shfl_xor(mx_local, 16, 32));
                const float mn      = has_kv ? fmaxf(m_val, mx_tile) : mx_tile;
                alpha = has_kv ? exp2f(m_val - mn) : 0.0f;

                float rs = 0.0f;
                pb0 = pack_exp_half(sacc0, mn, 0xFFu, true, rs);
                pb1 = pack_exp_half(sacc1, mn, 0xFFu, true, rs);
                rs    += __shfl_xor(rs, 16, 32);
                l_val  = l_val * alpha + rs;
                m_val  = mn;
                has_kv = true;
                tile_vis = true;
            } else {
                uint32_t vis0 = 0u, vis1 = 0u;
                float    mx_local = -1e30f;
                const uint32_t d_base = (first_abs > k_start + 31u) ? (first_abs - (k_start + 31u)) : 0u;

                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t kpos0 = k_start + 8u * h_hlf + e;
                    const bool     v0    = q_valid && (kpos0 < pos0 + T) && (kpos0 <= q_abs) &&
                                           (sp.is_full_visit || (q_abs - kpos0 < kSlidingWindow));
                    if (v0) {
                        float s0 = sacc0[e] * sc2;
                        if (tile_has_rel) {
                            const uint32_t dist0 = q_abs - kpos0;
                            if (dist0 < kRelExtent) {
                                if (sp.rel_on_the_fly) {
                                    const uint32_t ri0 = dist0 - d_base;
                                    const float    rb0 = dot8_bf16(r_lo, s_rp[ri0][0]) + dot8_bf16(r_hi, s_rp[ri0][1]);
                                    s0 += bf16_to_f32(f32_to_bf16(rb0)) * kLog2E;
                                } else if (rel_buf_p != nullptr) {
                                    s0 += bf16_to_f32(rel_buf_p[(static_cast<uint64_t>(q_tok) * kNumQHeads + head) * kRelExtent + dist0]) * kLog2E;
                                }
                            }
                        }
                        sacc0[e] = s0;
                        mx_local = fmaxf(mx_local, s0);
                        vis0    |= (1u << e);
                    } else {
                        sacc0[e] = -1e30f;
                    }

                    const uint32_t kpos1 = kpos0 + 16u;
                    const bool     v1    = q_valid && (kpos1 < pos0 + T) && (kpos1 <= q_abs) &&
                                           (sp.is_full_visit || (q_abs - kpos1 < kSlidingWindow));
                    if (v1) {
                        float s1 = sacc1[e] * sc2;
                        if (tile_has_rel) {
                            const uint32_t dist1 = q_abs - kpos1;
                            if (dist1 < kRelExtent) {
                                if (sp.rel_on_the_fly) {
                                    const uint32_t ri1 = dist1 - d_base;
                                    const float    rb1 = dot8_bf16(r_lo, s_rp[ri1][0]) + dot8_bf16(r_hi, s_rp[ri1][1]);
                                    s1 += bf16_to_f32(f32_to_bf16(rb1)) * kLog2E;
                                } else if (rel_buf_p != nullptr) {
                                    s1 += bf16_to_f32(rel_buf_p[(static_cast<uint64_t>(q_tok) * kNumQHeads + head) * kRelExtent + dist1]) * kLog2E;
                                }
                            }
                        }
                        sacc1[e] = s1;
                        mx_local = fmaxf(mx_local, s1);
                        vis1    |= (1u << e);
                    } else {
                        sacc1[e] = -1e30f;
                    }
                }

                const bool  any_local = ((vis0 | vis1) != 0u);
                const float mx_peer   = __shfl_xor(mx_local, 16, 32);
                const bool  any_peer  = (__shfl_xor(any_local ? 1 : 0, 16, 32) != 0);
                tile_vis              = any_local || any_peer;
                sub1_vis              = wave_any(vis1 != 0u);
                const float mx_tile   = fmaxf(mx_local, mx_peer);

                if (tile_vis) {
                    const float mn = has_kv ? fmaxf(m_val, mx_tile) : mx_tile;
                    alpha = has_kv ? exp2f(m_val - mn) : 0.0f;
                    float rs = 0.0f;
                    pb0 = pack_exp_half(sacc0, mn, vis0, false, rs);
                    if (sub1_vis) {
                        pb1 = pack_exp_half(sacc1, mn, vis1, false, rs);
                    }
                    rs    += __shfl_xor(rs, 16, 32);
                    l_val  = l_val * alpha + rs;
                    m_val  = mn;
                    has_kv = true;
                }
            }

            // O^T = V^T @ P^T via gfx1201 BF16 WMMA (single-copy 32-WMMA loop, sched_barrier caps live ds_loads!)
            if (wave_any(tile_vis)) {
                if (wave_any(alpha != 1.0f)) {
                    #pragma unroll
                    for (uint32_t dt = 0u; dt < 8u; ++dt) {
                        o_acc[dt] = o_acc[dt] * alpha;
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                const v8bf16 p0 = u4_to_v8bf16(pb0);
                #pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
                    const uint32_t d = dt * 16u + n_row;
                    o_acc[dt] = wmma_bf16_16x16x16(u4_to_v8bf16(s_vt[d][c4_0]), p0, o_acc[dt]);
                    if (dt == 3u) __builtin_amdgcn_sched_barrier(0);
                }
                if (sub1_vis) {
                    __builtin_amdgcn_sched_barrier(0);
                    const v8bf16 p1 = u4_to_v8bf16(pb1);
                    #pragma unroll
                    for (uint32_t dt = 0u; dt < 8u; ++dt) {
                        const uint32_t d = dt * 16u + n_row;
                        o_acc[dt] = wmma_bf16_16x16x16(u4_to_v8bf16(s_vt[d][c4_1]), p1, o_acc[dt]);
                        if (dt == 3u) __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }

            if (kt + 1u < ph_hi) {
                lds_barrier();
            }
        }
    }

    // Per-token sink integration + vectorized uint4 fused sigmoid output gate
    if (q_valid) {
        const float sink_s = bf16_to_f32(sp.sink[static_cast<uint64_t>(q_tok) * kNumQHeads + head]) * kLog2E;
        const float m_tot  = has_kv ? fmaxf(m_val, sink_s) : sink_s;
        const float s_kv   = has_kv ? exp2f(m_val - m_tot) : 0.0f;
        const float s_snk  = exp2f(sink_s - m_tot);
        const float denom  = l_val * s_kv + s_snk;
        const float o_sc   = (has_kv && denom > 0.0f) ? (s_kv / denom) : 0.0f;

        const uint64_t  row_off  = (static_cast<uint64_t>(q_tok) * kNumQHeads + head) * kHeadDim + 8u * h_hlf;
        const uint16_t* gate_row = sp.gate + row_off;
        uint16_t*       out_row  = sp.out_gated + row_off;

        #pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            const v8f32 ov  = o_acc[dt] * o_sc;
            const uint4 g8  = ld_bf8_u4_a(gate_row + dt * 16u);
            const float y0  = ov[0] * (1.0f / (1.0f + expf(-bf_lo(g8.x))));
            const float y1  = ov[1] * (1.0f / (1.0f + expf(-bf_hi(g8.x))));
            const float y2  = ov[2] * (1.0f / (1.0f + expf(-bf_lo(g8.y))));
            const float y3  = ov[3] * (1.0f / (1.0f + expf(-bf_hi(g8.y))));
            const float y4  = ov[4] * (1.0f / (1.0f + expf(-bf_lo(g8.z))));
            const float y5  = ov[5] * (1.0f / (1.0f + expf(-bf_hi(g8.z))));
            const float y6  = ov[6] * (1.0f / (1.0f + expf(-bf_lo(g8.w))));
            const float y7  = ov[7] * (1.0f / (1.0f + expf(-bf_hi(g8.w))));
            *reinterpret_cast<uint4*>(out_row + dt * 16u) = make_uint4(
                pack_bf16x2(y0, y1), pack_bf16x2(y2, y3),
                pack_bf16x2(y4, y5), pack_bf16x2(y6, y7));
        }
    }
}

template <bool IS_QUANT>
__global__ void __launch_bounds__(192, 2) k_attn_prefill_wmma_bf16(AttnPrefillLaunchArgs a) {
    const uint32_t num_qb = (a.num_tokens + 31u) >> 5u;
    const uint32_t kvh    = blockIdx.y;
    if (blockIdx.x >= num_qb || kvh >= kNumKVHeads) return;
    // Reverse causal scheduling: heaviest causal Q-blocks launch first to eliminate CU tail imbalance!
    const uint32_t qb = (num_qb - 1u) - blockIdx.x;
    const PrefillSeqParams sp = make_single_seq_params(a);
    prefill_wmma_bf16_tile_body<IS_QUANT, 32u>(sp, qb, kvh, threadIdx.x);
}

// Phase 7 BQ=64 (12 waves = 384 threads, 19 KB LDS -> 3 WGs/CU):
// 2.0x fewer KV reads & WHT-Q4 dequants, 1-shot 100%-overlapped 256 K-Q8 || 128 V-Q4!
template <bool IS_QUANT>
__global__ void __launch_bounds__(384, 2) k_attn_prefill_wmma_bf16_bq64(AttnPrefillLaunchArgs a) {
    const uint32_t num_qb = (a.num_tokens + 63u) >> 6u;
    const uint32_t kvh    = blockIdx.y;
    if (blockIdx.x >= num_qb || kvh >= kNumKVHeads) return;
    const uint32_t qb = (num_qb - 1u) - blockIdx.x;
    const PrefillSeqParams sp = make_single_seq_params(a);
    prefill_wmma_bf16_tile_body<IS_QUANT, 64u>(sp, qb, kvh, threadIdx.x);
}

template <bool IS_QUANT>
__global__ void __launch_bounds__(192, 2) k_attn_prefill_wmma_bf16_packed(AttnPrefillPackedLaunchArgs a) {
    const uint32_t tile = blockIdx.x;
    const uint32_t kvh  = blockIdx.y;
    if (tile >= a.num_tiles || kvh >= kNumKVHeads) return;
    const uint32_t seq_idx = static_cast<uint32_t>(a.tile_seq[tile]);
    const uint32_t qb      = static_cast<uint32_t>(a.tile_qb[tile]);
    const PrefillSeqParams sp = make_packed_seq_params(a, seq_idx);
    prefill_wmma_bf16_tile_body<IS_QUANT, 32u>(sp, qb, kvh, threadIdx.x);
}

// ============================================================================
// 2b. Reference Wave32 SIMT BF16 FlashAttention Prefill (`use_wmma_bf16 = false`)
// ============================================================================
__device__ __forceinline__ void prefill_simt_bf16_tok_body(const PrefillSeqParams& sp,
                                                           uint32_t t,
                                                           uint32_t kvh,
                                                           uint32_t tid) {
    if (t >= sp.num_tokens) return;
    const uint32_t wave  = tid >> 5u; // 0..2 (GQA head)
    const uint32_t lane  = tid & 31u; // 0..31 (4 dims/lane)
    const uint32_t q_abs = sp.pos0 + t;
    const uint32_t head  = kvh * kGqaRatio + wave;
    const uint32_t d4    = lane * 4u;
    const uint64_t st_i  = static_cast<uint64_t>(sp.scratch_off) + t;

    const float  sc2 = kInvSqrt128 * kLog2E;
    const float4 q0  = ld_bf4(sp.scratch_q + (static_cast<uint64_t>(head) * sp.scratch_stride + st_i) * kHeadDim + d4);
    const float4 q_s = make_float4(q0.x * sc2, q0.y * sc2, q0.z * sc2, q0.w * sc2);

    float rv[kDRel];
    if (sp.rel_on_the_fly) {
        const uint16_t* rp = sp.scratch_r + (static_cast<uint64_t>(head) * sp.scratch_stride + st_i) * kDRel;
        #pragma unroll
        for (uint32_t j = 0u; j < kDRel; ++j) rv[j] = bf16_to_f32(rp[j]);
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < kDRel; ++j) rv[j] = 0.0f;
    }

    const uint32_t k_lo = (sp.is_full_visit || q_abs + 1u <= kSlidingWindow)
                            ? 0u : (q_abs + 1u - kSlidingWindow);
    const uint32_t k_hi = q_abs + 1u;

    __shared__ float s_k[16][kHeadDim];
    __shared__ float s_v[16][kHeadDim];

    float  m_val  = -1e30f;
    float  l_val  = 0.0f;
    bool   has_kv = false;
    float4 o_acc  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const uint16_t* rel_proj_p = sp.rel_proj_t;
    const uint16_t* rel_buf_p  = sp.scratch_rel;

    for (uint32_t base = k_lo; base < k_hi; base += 16u) {
        const uint32_t n_valid = min(16u, k_hi - base);
        for (uint32_t tk = wave; tk < n_valid; tk += 3u) {
            float4 k4, v4;
            load_prefill_kv_unrotated_f4(base + tk, kvh, lane, sp, k4, v4);
            *reinterpret_cast<float4*>(&s_k[tk][d4]) = k4;
            *reinterpret_cast<float4*>(&s_v[tk][d4]) = v4;
        }
        lds_barrier();

        for (uint32_t tk = 0u; tk < n_valid; ++tk) {
            const uint32_t kpos = base + tk;
            const float4   k4   = *reinterpret_cast<const float4*>(&s_k[tk][d4]);
            const float4   v4   = *reinterpret_cast<const float4*>(&s_v[tk][d4]);
            float          sc   = wave_sum_f32(dot4_f32(q_s, k4));
            const uint32_t dist = q_abs - kpos;
            if (dist < kRelExtent) {
                if (sp.rel_on_the_fly) {
                    const uint16_t* rp = rel_proj_p + static_cast<uint64_t>(dist) * kDRel;
                    float rb = 0.0f;
                    #pragma unroll
                    for (uint32_t j = 0u; j < kDRel; ++j) rb = fmaf(rv[j], bf16_to_f32(rp[j]), rb);
                    sc += bf16_to_f32(f32_to_bf16(rb)) * kLog2E;
                } else if (rel_buf_p != nullptr) {
                    sc += bf16_to_f32(rel_buf_p[(static_cast<uint64_t>(t) * kNumQHeads + head) * kRelExtent + dist]) * kLog2E;
                }
            }
            if (!has_kv || sc > m_val) {
                const float fac = has_kv ? exp2f(m_val - sc) : 0.0f;
                l_val *= fac;
                o_acc.x *= fac; o_acc.y *= fac; o_acc.z *= fac; o_acc.w *= fac;
                m_val  = sc;
                has_kv = true;
            }
            const float w = exp2f(sc - m_val);
            l_val += w;
            o_acc.x = fmaf(w, v4.x, o_acc.x);
            o_acc.y = fmaf(w, v4.y, o_acc.y);
            o_acc.z = fmaf(w, v4.z, o_acc.z);
            o_acc.w = fmaf(w, v4.w, o_acc.w);
        }
        lds_barrier();
    }

    const float sink_s = bf16_to_f32(sp.sink[static_cast<uint64_t>(t) * kNumQHeads + head]) * kLog2E;
    const float m_tot  = has_kv ? fmaxf(m_val, sink_s) : sink_s;
    const float s_kv   = has_kv ? exp2f(m_val - m_tot) : 0.0f;
    const float s_snk  = exp2f(sink_s - m_tot);
    const float denom  = l_val * s_kv + s_snk;
    const float o_sc   = (has_kv && denom > 0.0f) ? (s_kv / denom) : 0.0f;

    const uint64_t out_off = (static_cast<uint64_t>(t) * kNumQHeads + head) * kHeadDim + d4;
    const float4   g4      = ld_bf4(sp.gate + out_off);
    const float4   gated   = make_float4((o_acc.x * o_sc) * (1.0f / (1.0f + expf(-g4.x))),
                                         (o_acc.y * o_sc) * (1.0f / (1.0f + expf(-g4.y))),
                                         (o_acc.z * o_sc) * (1.0f / (1.0f + expf(-g4.z))),
                                         (o_acc.w * o_sc) * (1.0f / (1.0f + expf(-g4.w))));
    st_bf4(sp.out_gated + out_off, gated);
}

__global__ void __launch_bounds__(96) k_attn_prefill_simt_bf16(AttnPrefillLaunchArgs a) {
    const uint32_t t   = blockIdx.x;
    const uint32_t kvh = blockIdx.y;
    if (t >= a.num_tokens || kvh >= kNumKVHeads) return;
    const PrefillSeqParams sp = make_single_seq_params(a);
    prefill_simt_bf16_tok_body(sp, t, kvh, threadIdx.x);
}

__global__ void __launch_bounds__(96) k_attn_prefill_simt_bf16_packed(AttnPrefillPackedLaunchArgs a) {
    const uint32_t tile = blockIdx.x >> 5u;
    const uint32_t sub  = blockIdx.x & 31u;
    const uint32_t kvh  = blockIdx.y;
    if (tile >= a.num_tiles || kvh >= kNumKVHeads) return;
    const uint32_t seq_idx = static_cast<uint32_t>(a.tile_seq[tile]);
    const uint32_t qb      = static_cast<uint32_t>(a.tile_qb[tile]);
    const uint32_t t       = qb * 32u + sub;
    const PrefillSeqParams sp = make_packed_seq_params(a, seq_idx);
    prefill_simt_bf16_tok_body(sp, t, kvh, threadIdx.x);
}

// ============================================================================
// 3. Deferred KV Cache + Hot Slab + Conv Ring Write Epilogue (Safe for T > 16!)
// ============================================================================
__device__ __forceinline__ void prefill_kv_write_body(const PrefillSeqParams& sp,
                                                      uint32_t t,
                                                      uint32_t kvh,
                                                      uint32_t lane) {
    if (t >= sp.num_tokens) return;

    const uint32_t T          = sp.num_tokens;
    const uint32_t pos        = sp.pos0 + t;
    const uint32_t d4         = lane * 4u;
    const bool     is_ring    = !sp.is_full_visit;
    const uint32_t kv_start   = (is_ring && T > sp.ring_capacity) ? (T - sp.ring_capacity) : 0u;
    const uint32_t ring_start = (T > kConvRingRows) ? (T - kConvRingRows) : 0u;

    const uint64_t src_off = (static_cast<uint64_t>(kvh) * sp.scratch_stride +
                              sp.scratch_off + t) * kHeadDim + d4;
    const uint2 k2 = *reinterpret_cast<const uint2*>(sp.scratch_k + src_off);
    const uint2 v2 = *reinterpret_cast<const uint2*>(sp.scratch_v + src_off);

    if (t >= kv_start && sp.kv_cache_k != nullptr && sp.kv_cache_v != nullptr) {
        const uint64_t row = kv_row_index(pos, kvh, sp.is_full_visit, kNumKVHeads,
                                          sp.ring_capacity, sp.page_tokens, sp.page_table);
        if (sp.kv_dtype == 0u) {
            *reinterpret_cast<uint2*>(static_cast<uint16_t*>(sp.kv_cache_k) + row * kHeadDim + d4) = k2;
            *reinterpret_cast<uint2*>(static_cast<uint16_t*>(sp.kv_cache_v) + row * kHeadDim + d4) = v2;
        } else {
            const float4 k4 = make_float4(bf_lo(k2.x), bf_hi(k2.x), bf_lo(k2.y), bf_hi(k2.y));
            const float4 v4 = make_float4(bf_lo(v2.x), bf_hi(v2.x), bf_lo(v2.y), bf_hi(v2.y));
            if (kv_uses_wht(sp.kv_dtype)) {
                quant_store_q8(wht128_wave32(k4, lane), 16u, row, kHeadDim, lane,
                               static_cast<int8_t*>(sp.kv_cache_k),
                               static_cast<__half*>(sp.kv_scales_k));
            } else {
                quant_store_q8(k4, 32u, row, kHeadDim, lane,
                               static_cast<int8_t*>(sp.kv_cache_k),
                               static_cast<__half*>(sp.kv_scales_k));
            }
            if (sp.kv_dtype == 3u) {
                quant_store_v_q4(v4, row, kHeadDim, lane,
                                 static_cast<uint8_t*>(sp.kv_cache_v),
                                 static_cast<__half*>(sp.kv_scales_v));
            } else {
                quant_store_q8(v4, 32u, row, kHeadDim, lane,
                               static_cast<int8_t*>(sp.kv_cache_v),
                               static_cast<__half*>(sp.kv_scales_v));
            }
        }
    }

    const uint32_t hot_N = sp.pos0 + T;
    if (sp.has_hot_bf16 && sp.kv_dtype != 0u && sp.kv_hot_bf16 != nullptr &&
        (pos < 4u || pos + 64u >= hot_N)) {
        const uint32_t slot = (pos < 4u) ? pos : (4u + (pos & 63u));
        *reinterpret_cast<uint2*>(sp.kv_hot_bf16 +
            hot_row_offset(slot, 0u, kvh, kNumKVHeads, kHeadDim) + d4) = k2;
        *reinterpret_cast<uint2*>(sp.kv_hot_bf16 +
            hot_row_offset(slot, 1u, kvh, kNumKVHeads, kHeadDim) + d4) = v2;
    }

    if (t >= ring_start && sp.conv_ring_k != nullptr && sp.conv_ring_v != nullptr) {
        const uint32_t rp     = pos % kConvRingRows;
        const uint32_t kvh_of = kvh * kHeadDim + d4;
        *reinterpret_cast<uint2*>(sp.conv_ring_k + static_cast<uint64_t>(rp) * kKVDim + kvh_of) =
            *reinterpret_cast<const uint2*>(sp.k_raw + static_cast<uint64_t>(t) * kKVDim + kvh_of);
        *reinterpret_cast<uint2*>(sp.conv_ring_v + static_cast<uint64_t>(rp) * kKVDim + kvh_of) =
            *reinterpret_cast<const uint2*>(sp.v_raw + static_cast<uint64_t>(t) * kKVDim + kvh_of);
    }
}

__global__ void __launch_bounds__(128) k_prefill_kv_write(AttnPrefillLaunchArgs a) {
    const uint32_t kvh  = blockIdx.y;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t    = blockIdx.x * 4u + wave;
    if (t >= a.num_tokens || kvh >= kNumKVHeads) return;
    const PrefillSeqParams sp = make_single_seq_params(a);
    prefill_kv_write_body(sp, t, kvh, lane);
}

__global__ void __launch_bounds__(128) k_prefill_kv_write_packed(AttnPrefillPackedLaunchArgs a) {
    const uint32_t tile = blockIdx.x >> 3u;
    const uint32_t sub  = blockIdx.x & 7u;
    const uint32_t kvh  = blockIdx.y;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (tile >= a.num_tiles || kvh >= kNumKVHeads) return;
    const uint32_t seq_idx = static_cast<uint32_t>(a.tile_seq[tile]);
    const uint32_t qb      = static_cast<uint32_t>(a.tile_qb[tile]);
    const uint32_t t       = qb * 32u + sub * 4u + wave;
    const PrefillSeqParams sp = make_packed_seq_params(a, seq_idx);
    prefill_kv_write_body(sp, t, kvh, lane);
}

} // namespace

void hip_launch_attn_prefill(void* hip_stream, const AttnPrefillLaunchArgs& a) {
    if (a.num_tokens == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    const uint32_t T_pad = (a.num_tokens + 31u) & ~31u;

    // 1. Deferred-ring-safe prologue (K/V sconv + Q/K/V/R clip/norm/tau)
    const uint32_t gy_pro = prefill_pad_grid_avoid_2048((T_pad + 7u) >> 3u, kNumQHeads, 8u);
    hipLaunchKernelGGL(k_prefill_prologue,
                       dim3(kNumQHeads, gy_pro, 1u), dim3(256u, 1u, 1u), 0, st, a);

    // 2. BF16 FlashAttention (WMMA BF16 or reference SIMT BF16 — NEVER FP8!)
    //    BQ=64 (12 waves, 210v -> 2 WGs/CU) accelerates BF16 4K/16K prefill (+2.3%..+8.8%).
    //    Keep BQ=32 (6 waves -> 2 WGs/CU + overlapped 128 V-Q4 || 64 K-Q8) for quantized KV
    //    so WHT-Q4 avoids the 12-wave x 247v 1-WG/CU occupancy cliff at 32K!
    if (a.use_wmma_bf16) {
        if (a.kv_dtype == 0u && a.num_tokens >= 512u) {
            const uint32_t gx_wmma64 = prefill_pad_grid_avoid_2048((a.num_tokens + 63u) >> 6u, kNumKVHeads, 12u);
            hipLaunchKernelGGL((k_attn_prefill_wmma_bf16_bq64<false>),
                               dim3(gx_wmma64, kNumKVHeads, 1u), dim3(384u, 1u, 1u), 0, st, a);
        } else {
            const uint32_t gx_wmma = prefill_pad_grid_avoid_2048((a.num_tokens + 31u) >> 5u, kNumKVHeads, 6u);
            if (a.kv_dtype == 0u) {
                hipLaunchKernelGGL((k_attn_prefill_wmma_bf16<false>),
                                   dim3(gx_wmma, kNumKVHeads, 1u), dim3(192u, 1u, 1u), 0, st, a);
            } else {
                hipLaunchKernelGGL((k_attn_prefill_wmma_bf16<true>),
                                   dim3(gx_wmma, kNumKVHeads, 1u), dim3(192u, 1u, 1u), 0, st, a);
            }
        }
    } else {
        const uint32_t gx_simt = prefill_pad_grid_avoid_2048(a.num_tokens, kNumKVHeads, 3u);
        hipLaunchKernelGGL(k_attn_prefill_simt_bf16,
                           dim3(gx_simt, kNumKVHeads, 1u), dim3(96u, 1u, 1u), 0, st, a);
    }

    // 3. Deferred KV cache + hot slab + conv ring write (runs strictly AFTER attention reads old cache/ring!)
    const uint32_t gx_kv = prefill_pad_grid_avoid_2048((a.num_tokens + 3u) >> 2u, kNumKVHeads, 4u);
    hipLaunchKernelGGL(k_prefill_kv_write,
                       dim3(gx_kv, kNumKVHeads, 1u), dim3(128u, 1u, 1u), 0, st, a);
}

void hip_launch_attn_prefill_packed(void* hip_stream, const AttnPrefillPackedLaunchArgs& a) {
    if (a.num_seqs == 0u || a.num_tiles == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    // 1. Packed deferred-ring-safe prologue (4 WGs of 8 waves per 32-token tile)
    const uint32_t gy_pro = prefill_pad_grid_avoid_2048(a.num_tiles * 4u, kNumQHeads, 8u);
    hipLaunchKernelGGL(k_prefill_prologue_packed,
                       dim3(kNumQHeads, gy_pro, 1u), dim3(256u, 1u, 1u), 0, st, a);

    // 2. Packed BF16 FlashAttention across all <=16 requests in ONE launch (NEVER FP8!)
    if (a.use_wmma_bf16) {
        const uint32_t gx_wmma = prefill_pad_grid_avoid_2048(a.num_tiles, kNumKVHeads, 6u);
        if (a.kv_dtype == 0u) {
            hipLaunchKernelGGL((k_attn_prefill_wmma_bf16_packed<false>),
                               dim3(gx_wmma, kNumKVHeads, 1u), dim3(192u, 1u, 1u), 0, st, a);
        } else {
            hipLaunchKernelGGL((k_attn_prefill_wmma_bf16_packed<true>),
                               dim3(gx_wmma, kNumKVHeads, 1u), dim3(192u, 1u, 1u), 0, st, a);
        }
    } else {
        const uint32_t gx_simt = prefill_pad_grid_avoid_2048(a.num_tiles * 32u, kNumKVHeads, 3u);
        hipLaunchKernelGGL(k_attn_prefill_simt_bf16_packed,
                           dim3(gx_simt, kNumKVHeads, 1u), dim3(96u, 1u, 1u), 0, st, a);
    }

    // 3. Packed deferred KV cache + hot slab + conv ring write (8 WGs of 4 waves per 32-token tile)
    const uint32_t gx_kv = prefill_pad_grid_avoid_2048(a.num_tiles * 8u, kNumKVHeads, 4u);
    hipLaunchKernelGGL(k_prefill_kv_write_packed,
                       dim3(gx_kv, kNumKVHeads, 1u), dim3(128u, 1u, 1u), 0, st, a);
}

} // namespace magneto::k_attn
