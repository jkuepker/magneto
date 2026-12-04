// kernels/attn_decode.hip — IEEE-Strict High-Occupancy Wave32 GQA-3 Split-K Decode & Verify Attention
//
// Target: AMD Radeon AI PRO R9700 (gfx1201, wave32). Compiled IEEE-strict (`-fno-fast-math -ffp-contract=off`).
// Exact Inkling-2-Mini contracts:
//   - K/V K=4 short conv (static 5^-0.5 on 40 SWA visits, dynamic 9^-0.5 on 8 full visits) -> BF16
//   - K L2-clip (theta_qk = 22.627416997969522f, src_eps = 1e-6f, NO learned scale)
//   - V unit RMSNorm (rms_norm_eps = 1e-6f, NO gamma)
//   - Q scale + L2-clip, R scale + L2-clip (theta_rel = 8.0f)
//   - Log-pos scaling tau(pos) = 1.0f + 0.1f * logf((pos + 1) / 8192.0f) for pos + 1 > 8192 on FULL visits ONLY,
//     applied to Q and R (NEVER K!), rounded to BF16 after clip AND after *tau!
//   - KV cache write into SWA ring (pos % ring_capacity) or paged full KV slab via page_table[pos / page_tokens]
//     across all 4 KVDtypes (BF16, Q8_B32, WHT_KQ8B16_VQ8B32, WHT_KQ8B16_VQ4B32) + hot BF16 slab
//   - Wave32 Split-K GQA-3 (H=24, Hk=8, G=3, Dh=128, scale=1/sqrt(128)) + coalesced dynamic-extent rel_proj_t +
//     exact per-query sink + fused sigmoid output gate + strict ascending split combine (0-bit-diff exact_rows R=1..16!)
//   - Fixed-address StepParams support for HIP Graph invariance.
//
// Phase 3 gfx1201 Optimizations:
//   - Prologue BIAS_PRE: dynamic extent `max_rel = min(1024, pos_r + 1)` + 2-lanes/row 100% coalesced `uint4` loads
//     (cuts `rv` VGPRs 16->8 and memory instructions up to 128x at short seqlen).
//   - `k_attn_decode_exact_s1`: 64-key sub-chunks (16 keys/wave -> lights up all 4 waves even at seqlen 48!),
//     zero-division BF16 SWA-ring / Full-paged 4-key software-pipelined unroll (`global_load_b64`, 0-bit-diff!),
//     and single-split fused sink + sigmoid(gate) epilogue (skips `k_attn_decode_combine` when `num_splits == 1`).
//   - `k_attn_decode_gqa_splitk`: LDS score buffer (0 B private scratch) + fast early exit on empty splits.

#include "attn_common.cuh"
#include "attn_launchers.hpp"

namespace magneto::k_attn {

namespace {

// Direct 8-byte aligned BF16x4 load/store (zero runtime alignment branch; all KV/Q/gate rows are 256B-aligned
// and `d4 = lane * 4` is 8B-aligned).
__device__ __forceinline__ float4 u2_to_bf4(uint2 p) {
    return make_float4(bf_lo(p.x), bf_hi(p.x), bf_lo(p.y), bf_hi(p.y));
}

__device__ __forceinline__ float4 ld_bf4_u2(const uint16_t* ptr) {
    return u2_to_bf4(*reinterpret_cast<const uint2*>(ptr));
}

__device__ __forceinline__ void st_bf4_u2(uint16_t* ptr, float4 v) {
    *reinterpret_cast<uint2*>(ptr) = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

__device__ __forceinline__ uint4 ld_bf8_u4_aligned(const uint16_t* ptr) {
    return *reinterpret_cast<const uint4*>(ptr);
}

// Deterministic balanced Split-K stride for `exact_rows` (pure function of `n_vis = hi - lo` ONLY!).
// Eliminates the 69x split-59 tail stall at 32K (`n_vis=32769` -> 57 balanced splits of 576 keys vs
// 59x256 + 1x17665!) while keeping <= 58 active splits for ALL n_vis so `R=1` == `R=2..16` and
// `batch` == sequential `R=1` remain 100% 0-bit-diff (even when R=16 nudges num_splits 60 -> 59).
__device__ __forceinline__ uint32_t decode_exact_split_stride(uint32_t n_vis) {
    if (n_vis <= 14848u) return kSplitKExact; // <= 58 * 256  (0..14.5K: unchanged)
    if (n_vis <= 33408u) return 576u;         // <= 58 * 576  (14.5K..32.6K: 57 balanced splits @ 32K!)
    if (n_vis <= 66816u) return 1152u;        // <= 58 * 1152 (32.6K..65.2K: 57 balanced splits @ 64K!)
    if (n_vis <= 133632u) return 2304u;
    return 4608u;
}

__device__ __forceinline__ void decode_step_f4(float4 q4,
                                               float4 k4,
                                               float4 v4,
                                               float rel_bias_log2,
                                               bool has_rel,
                                               float& m_sg,
                                               float& l_sg,
                                               float4& o_sg) {
    float score = wave_sum_f32(dot4_f32(q4, k4));
    if (has_rel) score += rel_bias_log2;
    if (score > m_sg) {
        const float fac = (m_sg == -INFINITY) ? 0.0f : exp2f(m_sg - score);
        l_sg *= fac;
        o_sg.x *= fac; o_sg.y *= fac; o_sg.z *= fac; o_sg.w *= fac;
        m_sg = score;
    }
    const float w = exp2f(score - m_sg);
    l_sg += w;
    o_sg.x = fmaf(w, v4.x, o_sg.x);
    o_sg.y = fmaf(w, v4.y, o_sg.y);
    o_sg.z = fmaf(w, v4.z, o_sg.z);
    o_sg.w = fmaf(w, v4.w, o_sg.w);
}

// Fast 0-bit-diff cold-region quantized KV inner loop (`WHT_KQ8B16_VQ4B32` when IS_Q4=true,
// or `Q8_B32` / `WHT_KQ8B16_VQ8B32` when IS_Q4=false):
//   - Zero hot-slab checks, zero candidate checks, zero integer divisions in hot loop
//   - Hoists `page_table[j >> 8]` once per 256-token page (Full) or `j % ring_cap` once per wave (SWA)
//   - 4-key unrolled prefetch of `char4` K + `uchar2`/`char4` V + 1 coalesced wave32 `__half` scale load!
//   - Advances `j` to `cold_hi` (on Full with non-256 `page_tokens`, returns without advancing `j`).
template <bool IS_FULL, bool IS_Q4>
__device__ __forceinline__ void decode_cold_quant_range(uint32_t&       j,
                                                        uint32_t        cold_hi,
                                                        uint32_t        ref_pos,
                                                        uint32_t        kvh,
                                                        uint32_t        lane,
                                                        uint32_t        ring_cap,
                                                        uint32_t        page_tokens,
                                                        uint32_t        kv_dtype,
                                                        const void*     kv_cache_k,
                                                        const void*     kv_cache_v,
                                                        const __half*   kv_scales_k,
                                                        const __half*   kv_scales_v,
                                                        const int32_t*  page_table,
                                                        float4          q_use,
                                                        const uint16_t* rel_row,
                                                        float&          m_sg,
                                                        float&          l_sg,
                                                        float4&         o_sg) {
    if (j >= cold_hi) return;
    if constexpr (IS_FULL) {
        if (page_tokens != 256u) return;
    }

    const uint32_t d4        = lane * 4u;
    const uint32_t knb       = IS_Q4 ? 8u : ((kv_dtype == 1u) ? 4u : 8u);
    const uint32_t k_blk_idx = IS_Q4 ? (lane >> 2u) : ((kv_dtype == 1u) ? (lane >> 3u) : (lane >> 2u));
    const uint32_t v_blk_idx = lane >> 3u;

    auto run_contig_4x = [&](const int8_t*  pk_base,
                             const uint8_t* pv_base,
                             const __half*  sk_base,
                             const __half*  sv_base,
                             uint32_t&      tok,
                             uint32_t       seg_end) {
        const bool seg_no_rel = (ref_pos >= kRelExtent) && (seg_end <= ref_pos - kRelExtent + 1u);
        auto run_4x_loop = [&](auto no_rel_tag) {
            constexpr bool NO_REL = decltype(no_rel_tag)::value;
            while (j + 4u <= seg_end) {
                const uint64_t k_off0 = static_cast<uint64_t>(tok) * kHeadDim + d4;
                const char4 kq0 = *reinterpret_cast<const char4*>(pk_base + k_off0);
                const char4 kq1 = *reinterpret_cast<const char4*>(pk_base + k_off0 + 128u);
                const char4 kq2 = *reinterpret_cast<const char4*>(pk_base + k_off0 + 256u);
                const char4 kq3 = *reinterpret_cast<const char4*>(pk_base + k_off0 + 384u);

                // Coalesced wave32 K-scale load (32 __half = 64B for knb=8, or 16 __half = 32B for knb=4)
                const uint64_t sk_off0 = static_cast<uint64_t>(tok) * knb;
                const float sk_lane = (lane < 4u * knb) ? __half2float(sk_base[sk_off0 + lane]) : 0.0f;

                // Coalesced 16-lane V-scale load (4 keys x 4 blocks = 16 __half = 32B)
                const uint64_t sv_off0 = static_cast<uint64_t>(tok) * 4u;
                const float sv_lane = (lane < 16u) ? __half2float(sv_base[sv_off0 + lane]) : 0.0f;

                const uint32_t d0 = ref_pos - j;
                auto get_rel = [&](uint32_t dist, bool& hr) -> float {
                    if constexpr (NO_REL) {
                        (void)dist;
                        hr = false;
                        return 0.0f;
                    } else {
                        hr = (dist < kRelExtent);
                        return hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                    }
                };

                if constexpr (IS_Q4) {
                    const uint64_t v_off0 = static_cast<uint64_t>(tok) * 64u + lane * 2u;
                    const uchar2 vp0 = *reinterpret_cast<const uchar2*>(pv_base + v_off0);
                    const uchar2 vp1 = *reinterpret_cast<const uchar2*>(pv_base + v_off0 + 64u);
                    const uchar2 vp2 = *reinterpret_cast<const uchar2*>(pv_base + v_off0 + 128u);
                    const uchar2 vp3 = *reinterpret_cast<const uchar2*>(pv_base + v_off0 + 192u);

                    bool hr = false;
                    const float sk0 = __shfl(sk_lane, static_cast<int>(0u * 8u + k_blk_idx), 32);
                    const float sv0 = __shfl(sv_lane, static_cast<int>(0u * 4u + v_blk_idx), 32);
                    const float rb0 = get_rel(d0, hr);
                    decode_step_f4(
                        q_use,
                        make_float4(static_cast<float>(kq0.x) * sk0, static_cast<float>(kq0.y) * sk0,
                                    static_cast<float>(kq0.z) * sk0, static_cast<float>(kq0.w) * sk0),
                        make_float4(static_cast<float>(static_cast<int>(vp0.x & 15u) - 8) * sv0,
                                    static_cast<float>(static_cast<int>(vp0.x >> 4u) - 8) * sv0,
                                    static_cast<float>(static_cast<int>(vp0.y & 15u) - 8) * sv0,
                                    static_cast<float>(static_cast<int>(vp0.y >> 4u) - 8) * sv0),
                        rb0, hr, m_sg, l_sg, o_sg);

                    const float sk1 = __shfl(sk_lane, static_cast<int>(1u * 8u + k_blk_idx), 32);
                    const float sv1 = __shfl(sv_lane, static_cast<int>(1u * 4u + v_blk_idx), 32);
                    const float rb1 = get_rel(d0 - 1u, hr);
                    decode_step_f4(
                        q_use,
                        make_float4(static_cast<float>(kq1.x) * sk1, static_cast<float>(kq1.y) * sk1,
                                    static_cast<float>(kq1.z) * sk1, static_cast<float>(kq1.w) * sk1),
                        make_float4(static_cast<float>(static_cast<int>(vp1.x & 15u) - 8) * sv1,
                                    static_cast<float>(static_cast<int>(vp1.x >> 4u) - 8) * sv1,
                                    static_cast<float>(static_cast<int>(vp1.y & 15u) - 8) * sv1,
                                    static_cast<float>(static_cast<int>(vp1.y >> 4u) - 8) * sv1),
                        rb1, hr, m_sg, l_sg, o_sg);

                    const float sk2 = __shfl(sk_lane, static_cast<int>(2u * 8u + k_blk_idx), 32);
                    const float sv2 = __shfl(sv_lane, static_cast<int>(2u * 4u + v_blk_idx), 32);
                    const float rb2 = get_rel(d0 - 2u, hr);
                    decode_step_f4(
                        q_use,
                        make_float4(static_cast<float>(kq2.x) * sk2, static_cast<float>(kq2.y) * sk2,
                                    static_cast<float>(kq2.z) * sk2, static_cast<float>(kq2.w) * sk2),
                        make_float4(static_cast<float>(static_cast<int>(vp2.x & 15u) - 8) * sv2,
                                    static_cast<float>(static_cast<int>(vp2.x >> 4u) - 8) * sv2,
                                    static_cast<float>(static_cast<int>(vp2.y & 15u) - 8) * sv2,
                                    static_cast<float>(static_cast<int>(vp2.y >> 4u) - 8) * sv2),
                        rb2, hr, m_sg, l_sg, o_sg);

                    const float sk3 = __shfl(sk_lane, static_cast<int>(3u * 8u + k_blk_idx), 32);
                    const float sv3 = __shfl(sv_lane, static_cast<int>(3u * 4u + v_blk_idx), 32);
                    const float rb3 = get_rel(d0 - 3u, hr);
                    decode_step_f4(
                        q_use,
                        make_float4(static_cast<float>(kq3.x) * sk3, static_cast<float>(kq3.y) * sk3,
                                    static_cast<float>(kq3.z) * sk3, static_cast<float>(kq3.w) * sk3),
                        make_float4(static_cast<float>(static_cast<int>(vp3.x & 15u) - 8) * sv3,
                                    static_cast<float>(static_cast<int>(vp3.x >> 4u) - 8) * sv3,
                                    static_cast<float>(static_cast<int>(vp3.y & 15u) - 8) * sv3,
                                    static_cast<float>(static_cast<int>(vp3.y >> 4u) - 8) * sv3),
                        rb3, hr, m_sg, l_sg, o_sg);
                } else {
                    const int8_t* pv8 = reinterpret_cast<const int8_t*>(pv_base);
                    const char4 vq0 = *reinterpret_cast<const char4*>(pv8 + k_off0);
                    const char4 vq1 = *reinterpret_cast<const char4*>(pv8 + k_off0 + 128u);
                    const char4 vq2 = *reinterpret_cast<const char4*>(pv8 + k_off0 + 256u);
                    const char4 vq3 = *reinterpret_cast<const char4*>(pv8 + k_off0 + 384u);

                    bool hr = false;
                    const float sk0 = __shfl(sk_lane, static_cast<int>(0u * knb + k_blk_idx), 32);
                    const float sv0 = __shfl(sv_lane, static_cast<int>(0u * 4u + v_blk_idx), 32);
                    const float rb0 = get_rel(d0, hr);
                    decode_step_f4(
                        q_use,
                        make_float4(static_cast<float>(kq0.x) * sk0, static_cast<float>(kq0.y) * sk0,
                                    static_cast<float>(kq0.z) * sk0, static_cast<float>(kq0.w) * sk0),
                        make_float4(static_cast<float>(vq0.x) * sv0, static_cast<float>(vq0.y) * sv0,
                                    static_cast<float>(vq0.z) * sv0, static_cast<float>(vq0.w) * sv0),
                        rb0, hr, m_sg, l_sg, o_sg);

                    const float sk1 = __shfl(sk_lane, static_cast<int>(1u * knb + k_blk_idx), 32);
                    const float sv1 = __shfl(sv_lane, static_cast<int>(1u * 4u + v_blk_idx), 32);
                    const float rb1 = get_rel(d0 - 1u, hr);
                    decode_step_f4(
                        q_use,
                        make_float4(static_cast<float>(kq1.x) * sk1, static_cast<float>(kq1.y) * sk1,
                                    static_cast<float>(kq1.z) * sk1, static_cast<float>(kq1.w) * sk1),
                        make_float4(static_cast<float>(vq1.x) * sv1, static_cast<float>(vq1.y) * sv1,
                                    static_cast<float>(vq1.z) * sv1, static_cast<float>(vq1.w) * sv1),
                        rb1, hr, m_sg, l_sg, o_sg);

                    const float sk2 = __shfl(sk_lane, static_cast<int>(2u * knb + k_blk_idx), 32);
                    const float sv2 = __shfl(sv_lane, static_cast<int>(2u * 4u + v_blk_idx), 32);
                    const float rb2 = get_rel(d0 - 2u, hr);
                    decode_step_f4(
                        q_use,
                        make_float4(static_cast<float>(kq2.x) * sk2, static_cast<float>(kq2.y) * sk2,
                                    static_cast<float>(kq2.z) * sk2, static_cast<float>(kq2.w) * sk2),
                        make_float4(static_cast<float>(vq2.x) * sv2, static_cast<float>(vq2.y) * sv2,
                                    static_cast<float>(vq2.z) * sv2, static_cast<float>(vq2.w) * sv2),
                        rb2, hr, m_sg, l_sg, o_sg);

                    const float sk3 = __shfl(sk_lane, static_cast<int>(3u * knb + k_blk_idx), 32);
                    const float sv3 = __shfl(sv_lane, static_cast<int>(3u * 4u + v_blk_idx), 32);
                    const float rb3 = get_rel(d0 - 3u, hr);
                    decode_step_f4(
                        q_use,
                        make_float4(static_cast<float>(kq3.x) * sk3, static_cast<float>(kq3.y) * sk3,
                                    static_cast<float>(kq3.z) * sk3, static_cast<float>(kq3.w) * sk3),
                        make_float4(static_cast<float>(vq3.x) * sv3, static_cast<float>(vq3.y) * sv3,
                                    static_cast<float>(vq3.z) * sv3, static_cast<float>(vq3.w) * sv3),
                        rb3, hr, m_sg, l_sg, o_sg);
                }
                j   += 4u;
                tok += 4u;
            }
        };
        if (seg_no_rel) run_4x_loop(std::true_type{});
        else            run_4x_loop(std::false_type{});
        for (; j < seg_end; ++j, ++tok) {
            const float sk = __half2float(sk_base[static_cast<uint64_t>(tok) * knb + k_blk_idx]);
            const char4 kq = *reinterpret_cast<const char4*>(pk_base + static_cast<uint64_t>(tok) * kHeadDim + d4);
            const float sv = __half2float(sv_base[static_cast<uint64_t>(tok) * 4u + v_blk_idx]);
            float4 v4;
            if constexpr (IS_Q4) {
                const uchar2 vp = *reinterpret_cast<const uchar2*>(pv_base + static_cast<uint64_t>(tok) * 64u + lane * 2u);
                v4 = make_float4(static_cast<float>(static_cast<int>(vp.x & 15u) - 8) * sv,
                                 static_cast<float>(static_cast<int>(vp.x >> 4u) - 8) * sv,
                                 static_cast<float>(static_cast<int>(vp.y & 15u) - 8) * sv,
                                 static_cast<float>(static_cast<int>(vp.y >> 4u) - 8) * sv);
            } else {
                const char4 vq = *reinterpret_cast<const char4*>(
                    reinterpret_cast<const int8_t*>(pv_base) + static_cast<uint64_t>(tok) * kHeadDim + d4);
                v4 = make_float4(static_cast<float>(vq.x) * sv, static_cast<float>(vq.y) * sv,
                                 static_cast<float>(vq.z) * sv, static_cast<float>(vq.w) * sv);
            }
            const uint32_t dist = ref_pos - j;
            const bool     hr   = (!seg_no_rel) && (dist < kRelExtent);
            const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
            decode_step_f4(
                q_use,
                make_float4(static_cast<float>(kq.x) * sk, static_cast<float>(kq.y) * sk,
                            static_cast<float>(kq.z) * sk, static_cast<float>(kq.w) * sk),
                v4, rb, hr, m_sg, l_sg, o_sg);
        }
    };

    if constexpr (IS_FULL) {
        while (j < cold_hi) {
            const uint32_t pg_i        = j >> 8u;
            const uint32_t pg          = static_cast<uint32_t>(page_table[pg_i]);
            const uint32_t pg_end      = min(cold_hi, (pg_i + 1u) << 8u);
            const uint64_t pg_row_base = (static_cast<uint64_t>(pg) * kNumKVHeads + kvh) * 256ULL;
            const int8_t*  pk_base     = static_cast<const int8_t*>(kv_cache_k) + pg_row_base * kHeadDim;
            const uint8_t* pv_base     = static_cast<const uint8_t*>(kv_cache_v) + pg_row_base * (IS_Q4 ? 64ULL : 128ULL);
            const __half*  sk_base     = kv_scales_k + pg_row_base * knb;
            const __half*  sv_base     = kv_scales_v + pg_row_base * 4ULL;
            uint32_t tok = j & 255u;
            run_contig_4x(pk_base, pv_base, sk_base, sv_base, tok, pg_end);
        }
    } else {
        const uint64_t head_row_base = static_cast<uint64_t>(kvh) * ring_cap;
        const int8_t*  pk_base       = static_cast<const int8_t*>(kv_cache_k) + head_row_base * kHeadDim;
        const uint8_t* pv_base       = static_cast<const uint8_t*>(kv_cache_v) + head_row_base * (IS_Q4 ? 64ULL : 128ULL);
        const __half*  sk_base       = kv_scales_k + head_row_base * knb;
        const __half*  sv_base       = kv_scales_v + head_row_base * 4ULL;
        uint32_t slot = j % ring_cap;
        while (j < cold_hi) {
            const uint32_t seg_end = min(cold_hi, j + (ring_cap - slot));
            run_contig_4x(pk_base, pv_base, sk_base, sv_base, slot, seg_end);
            if (slot == ring_cap) slot = 0u;
        }
    }
}

struct DecodePosInfo {
    uint32_t pos0;
    uint32_t pos_r;
    uint32_t amask_r;
};

__device__ __forceinline__ DecodePosInfo resolve_pos(const AttnDecodeLaunchArgs& a, uint32_t r) {
    DecodePosInfo info{};
    const StepParams* sp = static_cast<const StepParams*>(a.step_params);
    if (sp != nullptr) {
        info.pos0    = sp->pos0;
        const uint32_t pl = sp->pos_lane[r];
        const uint32_t am = sp->ancestor_mask[r];
        info.pos_r   = (pl != 0u) ? pl : (info.pos0 + r);
        info.amask_r = (am != 0u) ? am : ((1u << (r + 1u)) - 1u);
    } else {
        info.pos0    = a.pos0;
        const uint32_t pl = a.pos_lane[r];
        const uint32_t am = a.ancestor_mask[r];
        info.pos_r   = (pl != 0u) ? pl : (info.pos0 + r);
        info.amask_r = (am != 0u) ? am : ((1u << (r + 1u)) - 1u);
    }
    return info;
}

__device__ __forceinline__ int find_cand_lane(uint32_t target_pos,
                                              uint32_t amask,
                                              uint32_t pos0,
                                              uint32_t R,
                                              const AttnDecodeLaunchArgs& a) {
    const StepParams* sp = static_cast<const StepParams*>(a.step_params);
    uint32_t m = amask & ((R >= 16u) ? 0xFFFFu : ((1u << R) - 1u));
    while (m != 0u) {
        const uint32_t j = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
        m &= (m - 1u);
        const uint32_t pl = (sp != nullptr) ? sp->pos_lane[j] : a.pos_lane[j];
        const uint32_t pj = (pl != 0u) ? pl : (pos0 + j);
        if (pj == target_pos) return static_cast<int>(j);
    }
    return -1;
}

__device__ __forceinline__ void load_any_kv_row(uint32_t cand_lane,
                                                uint32_t key_pos,
                                                bool is_cand,
                                                uint32_t kvh,
                                                uint32_t lane,
                                                uint32_t ref_pos0,
                                                const AttnDecodeLaunchArgs& a,
                                                float4& out_k,
                                                float4& out_v,
                                                bool& out_is_wht) {
    if (is_cand) {
        const uint64_t off = (static_cast<uint64_t>(cand_lane) * kNumKVHeads + kvh) * kHeadDim + lane * 4u;
        out_k = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_k_proc) + off);
        out_v = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_v_proc) + off);
        out_is_wht = false;
        return;
    }
    load_committed_kv(key_pos, kvh, lane, ref_pos0,
                      a.is_full_visit, a.has_hot_bf16, a.kv_dtype,
                      kNumKVHeads, kHeadDim, a.ring_capacity, a.page_tokens,
                      static_cast<const uint16_t*>(a.kv_cache_k),
                      static_cast<const uint16_t*>(a.kv_cache_v),
                      static_cast<const __half*>(a.kv_scales_k),
                      static_cast<const __half*>(a.kv_scales_v),
                      static_cast<const uint16_t*>(a.kv_hot_bf16),
                      static_cast<const int32_t*>(a.page_table),
                      out_k, out_v, out_is_wht);
}

// ============================================================================
// 1. 4-Wave Overlapped Decode / Verify Prologue:
//    - Wave 0: Q/R Scale+Clip+tau(pos) + Optional WHT(Q) -> s_r[16]
//    - Wave 1 (h < 8): IN PARALLEL with Wave 0! K/V Short-Conv + K Clip + V Unit RMS +
//      WHT(K) + Coalesced Q8/Q4 + Hot-BF16 + Conv Ring Write
//    - Waves 0..3 (128 threads): 4x parallel coalesced `uint4` BIAS_PRE with packed 32-bit
//      aligned BF16x2 stores (slashes 32K WHT-Q4 prologue 1,178 us -> ~300 us/step!).
// Grid: (H=24, R, 1), Block: (128, 1, 1)
// ============================================================================
__device__ __forceinline__ void decode_bias_pre_4wave(const float      (&s_r)[16],
                                                      const uint16_t*  rel_proj_p,
                                                      uint16_t*        rel_dst,
                                                      uint32_t         max_rel,
                                                      uint32_t         wave,
                                                      uint32_t         lane) {
    const uint32_t sub    = lane & 1u;
    const uint32_t base_j = sub * 8u;
    const float rv0 = s_r[base_j + 0u];
    const float rv1 = s_r[base_j + 1u];
    const float rv2 = s_r[base_j + 2u];
    const float rv3 = s_r[base_j + 3u];
    const float rv4 = s_r[base_j + 4u];
    const float rv5 = s_r[base_j + 5u];
    const float rv6 = s_r[base_j + 6u];
    const float rv7 = s_r[base_j + 7u];

    const uint32_t d0 = wave * 16u + (lane >> 1u);
    for (uint32_t d = d0; d < max_rel; d += 64u) {
        const uint4 wp = ld_bf8_u4_aligned(rel_proj_p + static_cast<uint64_t>(d) * kDRel + base_j);
        float acc = rv0 * bf_lo(wp.x);
        acc = fmaf(rv1, bf_hi(wp.x), acc);
        acc = fmaf(rv2, bf_lo(wp.y), acc);
        acc = fmaf(rv3, bf_hi(wp.y), acc);
        acc = fmaf(rv4, bf_lo(wp.z), acc);
        acc = fmaf(rv5, bf_hi(wp.z), acc);
        acc = fmaf(rv6, bf_lo(wp.w), acc);
        acc = fmaf(rv7, bf_hi(wp.w), acc);
        acc += __shfl_xor(acc, 1, 32);
        const uint32_t bf_self = static_cast<uint32_t>(f32_to_bf16(acc));
        const uint32_t bf_peer = __shfl_xor(bf_self, 2, 32);
        if ((lane & 3u) == 0u) {
            if (d + 1u < max_rel) {
                *reinterpret_cast<uint32_t*>(rel_dst + d) = bf_self | (bf_peer << 16u);
            } else {
                rel_dst[d] = static_cast<uint16_t>(bf_self);
            }
        }
    }
}

__global__ __launch_bounds__(128, 4) void k_attn_decode_prologue(AttnDecodeLaunchArgs a) {
    const uint32_t h    = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u; // 0..3
    const uint32_t lane = tid & 31u;
    if (h >= kNumQHeads || r >= a.num_rows) return;

    const DecodePosInfo pi = resolve_pos(a, r);
    const uint32_t      d4 = lane * 4u;

    __shared__ float s_r[16];

    // Wave 1 (h < Hk = 8): CONV_PRE + K/V clip/norm + WHT(K) + coalesced quant_store + hot/ring write
    if (wave == 1u && h < kNumKVHeads) {
        const uint32_t  kvh    = h;
        const uint32_t  kv_c   = kKVDim; // 1024
        const uint32_t  kvh_of = kvh * kHeadDim + d4;
        const float     cscale = a.is_full_visit ? kInvSqrt9 : kInvSqrt5;

        const uint16_t* k_raw_p   = static_cast<const uint16_t*>(a.k_raw);
        const uint16_t* v_raw_p   = static_cast<const uint16_t*>(a.v_raw);
        const uint16_t* k_w_p     = static_cast<const uint16_t*>(a.k_sconv_w);
        const uint16_t* v_w_p     = static_cast<const uint16_t*>(a.v_sconv_w);
        uint16_t*       ring_k_p  = static_cast<uint16_t*>(a.conv_ring_k);
        uint16_t*       ring_v_p  = static_cast<uint16_t*>(a.conv_ring_v);

        float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (a.is_full_visit && a.k_taps != nullptr && a.v_taps != nullptr) {
            const uint16_t* kt_p = static_cast<const uint16_t*>(a.k_taps);
            const uint16_t* vt_p = static_cast<const uint16_t*>(a.v_taps);
            const uint64_t  toff = (static_cast<uint64_t>(r) * kNumKVHeads + kvh) * kSConvKernel;
            #pragma unroll
            for (uint32_t l = 0u; l < kSConvKernel; ++l) {
                dt_k[l] = bf16_to_f32(kt_p[toff + l]);
                dt_v[l] = bf16_to_f32(vt_p[toff + l]);
            }
        }

        const float4 xk_cur = ld_bf4_u2(k_raw_p + static_cast<uint64_t>(r) * kv_c + kvh_of);
        const float4 xv_cur = ld_bf4_u2(v_raw_p + static_cast<uint64_t>(r) * kv_c + kvh_of);
        float4 k_sum = xk_cur;
        float4 v_sum = xv_cur;

        #pragma unroll
        for (uint32_t l = 0u; l < kSConvKernel; ++l) {
            const int64_t src_p = static_cast<int64_t>(pi.pos_r) - static_cast<int64_t>(l);
            float4 xk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (src_p >= 0) {
                if (l == 0u) {
                    xk = xk_cur;
                    xv = xv_cur;
                } else if (static_cast<uint32_t>(src_p) < pi.pos0) {
                    const uint32_t rp = static_cast<uint32_t>(src_p) % kConvRingRows;
                    xk = ld_bf4_u2(ring_k_p + static_cast<uint64_t>(rp) * kv_c + kvh_of);
                    xv = ld_bf4_u2(ring_v_p + static_cast<uint64_t>(rp) * kv_c + kvh_of);
                } else {
                    const int j = find_cand_lane(static_cast<uint32_t>(src_p), pi.amask_r, pi.pos0, a.num_rows, a);
                    if (j >= 0) {
                        xk = ld_bf4_u2(k_raw_p + static_cast<uint64_t>(j) * kv_c + kvh_of);
                        xv = ld_bf4_u2(v_raw_p + static_cast<uint64_t>(j) * kv_c + kvh_of);
                    }
                }
            }
            const float4 wk0 = ld_bf4_u2(k_w_p + static_cast<uint64_t>(l) * kv_c + kvh_of);
            const float4 wv0 = ld_bf4_u2(v_w_p + static_cast<uint64_t>(l) * kv_c + kvh_of);
            const float4 wk  = make_float4(wk0.x + dt_k[l], wk0.y + dt_k[l], wk0.z + dt_k[l], wk0.w + dt_k[l]);
            const float4 wv  = make_float4(wv0.x + dt_v[l], wv0.y + dt_v[l], wv0.z + dt_v[l], wv0.w + dt_v[l]);
            k_sum.x = fmaf(wk.x, xk.x, k_sum.x);
            k_sum.y = fmaf(wk.y, xk.y, k_sum.y);
            k_sum.z = fmaf(wk.z, xk.z, k_sum.z);
            k_sum.w = fmaf(wk.w, xk.w, k_sum.w);
            v_sum.x = fmaf(wv.x, xv.x, v_sum.x);
            v_sum.y = fmaf(wv.y, xv.y, v_sum.y);
            v_sum.z = fmaf(wv.z, xv.z, v_sum.z);
            v_sum.w = fmaf(wv.w, xv.w, v_sum.w);
        }

        const float4 kc = rA4_f32(make_float4(k_sum.x * cscale, k_sum.y * cscale,
                                              k_sum.z * cscale, k_sum.w * cscale));
        const float4 vc = rA4_f32(make_float4(v_sum.x * cscale, v_sum.y * cscale,
                                              v_sum.z * cscale, v_sum.w * cscale));

        const float  k_ss  = wave_sum_f32(dot4_f32(kc, kc));
        const float  k_mul = fminf(kQkL2Clip / (sqrtf(k_ss) + kSrcEps), 1.0f);
        const float4 k_fin = rA4_f32(make_float4(kc.x * k_mul, kc.y * k_mul, kc.z * k_mul, kc.w * k_mul));

        const float  v_ss  = wave_sum_f32(dot4_f32(vc, vc));
        const float  v_inv = rsqrtf(v_ss * (1.0f / static_cast<float>(kHeadDim)) + kRmsNormEps);
        const float4 v_fin = rA4_f32(make_float4(vc.x * v_inv, vc.y * v_inv, vc.z * v_inv, vc.w * v_inv));

        const uint64_t cand_off = (static_cast<uint64_t>(r) * kNumKVHeads + kvh) * kHeadDim + d4;
        st_bf4_u2(static_cast<uint16_t*>(a.scratch_k_proc) + cand_off, k_fin);
        st_bf4_u2(static_cast<uint16_t*>(a.scratch_v_proc) + cand_off, v_fin);

        const uint32_t pj = pi.pos0 + r;
        if (a.kv_cache_k != nullptr && a.kv_cache_v != nullptr) {
            const uint64_t row = kv_row_index(pj, kvh, a.is_full_visit, kNumKVHeads,
                                              a.ring_capacity, a.page_tokens,
                                              static_cast<const int32_t*>(a.page_table));
            if (a.kv_dtype == 0u) {
                st_bf4_u2(static_cast<uint16_t*>(a.kv_cache_k) + row * kHeadDim + d4, k_fin);
                st_bf4_u2(static_cast<uint16_t*>(a.kv_cache_v) + row * kHeadDim + d4, v_fin);
            } else {
                if (kv_uses_wht(a.kv_dtype)) {
                    const float4 kw = wht128_wave32(k_fin, lane);
                    quant_store_q8(kw, 16u, row, kHeadDim, lane,
                                   static_cast<int8_t*>(a.kv_cache_k),
                                   static_cast<__half*>(a.kv_scales_k));
                } else {
                    quant_store_q8(k_fin, 32u, row, kHeadDim, lane,
                                   static_cast<int8_t*>(a.kv_cache_k),
                                   static_cast<__half*>(a.kv_scales_k));
                }
                if (a.kv_dtype == 3u) {
                    quant_store_v_q4(v_fin, row, kHeadDim, lane,
                                     static_cast<uint8_t*>(a.kv_cache_v),
                                     static_cast<__half*>(a.kv_scales_v));
                } else {
                    quant_store_q8(v_fin, 32u, row, kHeadDim, lane,
                                   static_cast<int8_t*>(a.kv_cache_v),
                                   static_cast<__half*>(a.kv_scales_v));
                }
                if (a.has_hot_bf16 && a.kv_hot_bf16 != nullptr) {
                    const uint32_t slot = (pj < 4u) ? pj : (4u + (pj & 63u));
                    st_bf4_u2(static_cast<uint16_t*>(a.kv_hot_bf16) +
                                  hot_row_offset(slot, 0u, kvh, kNumKVHeads, kHeadDim) + d4, k_fin);
                    st_bf4_u2(static_cast<uint16_t*>(a.kv_hot_bf16) +
                                  hot_row_offset(slot, 1u, kvh, kNumKVHeads, kHeadDim) + d4, v_fin);
                }
            }
        }
        if (ring_k_p != nullptr && ring_v_p != nullptr) {
            const uint32_t rp = pj % kConvRingRows;
            st_bf4_u2(ring_k_p + static_cast<uint64_t>(rp) * kv_c + kvh_of, xk_cur);
            st_bf4_u2(ring_v_p + static_cast<uint64_t>(rp) * kv_c + kvh_of, xv_cur);
        }
    }

    // Wave 0: Q scale + L2-clip, R scale + L2-clip, tau(pos), optional WHT(Q), publish s_r[16]
    if (wave == 0u) {
        const uint64_t  q_off  = (static_cast<uint64_t>(r) * kNumQHeads + h) * kHeadDim + d4;
        const float4    q_raw4 = ld_bf4_u2(static_cast<const uint16_t*>(a.q_raw) + q_off);
        const float4    q_sc4  = ld_bf4_u2(static_cast<const uint16_t*>(a.q_l2_scale) + h * kHeadDim + d4);
        const float4    qs4    = make_float4(q_raw4.x * q_sc4.x, q_raw4.y * q_sc4.y,
                                             q_raw4.z * q_sc4.z, q_raw4.w * q_sc4.w);
        const float     q_ss   = wave_sum_f32(dot4_f32(qs4, qs4));
        const float     q_mul  = fminf(kQkL2Clip / (sqrtf(q_ss) + kSrcEps), 1.0f);
        float4          q_fin  = rA4_f32(make_float4(qs4.x * q_mul, qs4.y * q_mul,
                                                     qs4.z * q_mul, qs4.w * q_mul));

        float r_el = 0.0f;
        if (lane < kDRel) {
            const uint64_t r_off = (static_cast<uint64_t>(r) * kNumQHeads + h) * kDRel + lane;
            const float    rr    = bf16_to_f32(static_cast<const uint16_t*>(a.r_raw)[r_off]);
            const float    rs    = bf16_to_f32(static_cast<const uint16_t*>(a.rel_l2_scale)[h * kDRel + lane]);
            r_el = rr * rs;
        }
        const float r_ss  = wave_sum_f32(r_el * r_el);
        const float r_mul = fminf(kRelL2Clip / (sqrtf(r_ss) + kSrcEps), 1.0f);
        float       r_fin = rA_f32(r_el * r_mul);

        if (a.is_full_visit && pi.pos_r + 1u > kLogScalingNFloor) {
            const float ratio = static_cast<float>(pi.pos_r + 1u) / static_cast<float>(kLogScalingNFloor);
            const float tau   = 1.0f + kLogScalingAlpha * logf(ratio);
            q_fin = rA4_f32(make_float4(q_fin.x * tau, q_fin.y * tau, q_fin.z * tau, q_fin.w * tau));
            r_fin = rA_f32(r_fin * tau);
        }

        st_bf4_u2(static_cast<uint16_t*>(a.scratch_q) + q_off, q_fin);
        if (lane < kDRel) s_r[lane] = r_fin;

        if (kv_uses_wht(a.kv_dtype) && a.scratch_qwht != nullptr) {
            const float4 qw = wht128_wave32(q_fin, lane);
            *reinterpret_cast<float4*>(static_cast<float*>(a.scratch_qwht) + q_off) = qw;
        }
    }
    lds_barrier();

    // All 4 waves (128 threads): 4x parallel coalesced BIAS_PRE with aligned uint32_t stores!
    const uint32_t  max_rel    = min(kRelExtent, pi.pos_r + 1u);
    const uint16_t* rel_proj_p = static_cast<const uint16_t*>(a.rel_proj_t);
    uint16_t*       rel_dst    = static_cast<uint16_t*>(a.scratch_rel) +
                                 (static_cast<uint64_t>(r) * kNumQHeads + h) * kRelExtent;
    decode_bias_pre_4wave(s_r, rel_proj_p, rel_dst, max_rel, wave, lane);
}

// ============================================================================
// 2a. Strict Rows-Exact Split-K Stage 1 (`exact_rows = true`, 0-bit-diff R=1..16)
//     - 64-key sub-chunks (16 keys/wave) light up all 4 waves even at seqlen 48!
//     - Zero-division BF16 SWA-ring & Full-paged 4-key software-pipelined unroll!
//     - Fused single-split sink + sigmoid(gate) epilogue when `a.num_splits == 1`.
// Grid: (kGqaRatio * R, Hk=8, num_splits), Block: (128, 1, 1) (4 waves = 16 keys/wave/sub-chunk)
// L2-locality swizzle: all `3 * R` WGs for the same `(kvh, sp)` dispatch consecutively and hit
// the exact same `~124-295 KB` KV slice hot in L2 (up to 8x less GDDR6 traffic on 32K WHT-Q4 verify!).
// ============================================================================
// KV_MODE: 0 = BF16, 1 = WHT_KQ8B16_VQ4B32 (32K flagship fast path), 2 = Q8_B32 / WHT_KQ8B16_VQ8B32.
template <bool IS_FULL, uint32_t KV_MODE>
__global__ __launch_bounds__(128, 4) void k_attn_decode_exact_s1(AttnDecodeLaunchArgs a) {
    const uint32_t rg   = blockIdx.x;
    const uint32_t kvh  = blockIdx.y;
    const uint32_t sp   = blockIdx.z;
    const uint32_t r    = rg / kGqaRatio;
    const uint32_t g    = rg - r * kGqaRatio;
    const uint32_t h    = kvh * kGqaRatio + g;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (kvh >= kNumKVHeads || r >= a.num_rows || sp >= a.num_splits) return;

    const DecodePosInfo pi  = resolve_pos(a, r);
    const uint32_t      d4  = lane * 4u;
    const uint32_t      lo  = (IS_FULL || pi.pos_r + 1u <= kSlidingWindow)
                                ? 0u : (pi.pos_r + 1u - kSlidingWindow);
    const uint32_t      hi  = pi.pos_r + 1u;

    const uint64_t out_ml_idx  = (static_cast<uint64_t>(r) * kNumQHeads + h) * a.num_splits + sp;
    const uint64_t out_acc_off = out_ml_idx * kHeadDim + d4;

    float2* split_ml  = static_cast<float2*>(a.scratch_ml);
    float*  split_acc = static_cast<float*>(a.scratch_acc);

    const uint32_t n_vis     = hi - lo;
    const uint32_t sp_stride = decode_exact_split_stride(n_vis);
    const uint32_t sp_lo     = lo + sp * sp_stride;
    if (sp_lo >= hi) {
        if (a.num_splits == 1u) {
            if (wave == 0u) {
                const uint64_t out_off = (static_cast<uint64_t>(r) * kNumQHeads + h) * kHeadDim + d4;
                st_bf4_u2(static_cast<uint16_t*>(a.out_gated) + out_off, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
            }
        } else if (tid == 0u) {
            split_ml[out_ml_idx] = make_float2(-INFINITY, 0.0f);
        }
        return;
    }
    // If HIP Graph replay advanced pos0 past a.num_splits * sp_stride, the last split covers the tail.
    const uint32_t sp_end = (sp + 1u == a.num_splits) ? hi : min(hi, sp_lo + sp_stride);

    const uint64_t  q_off   = (static_cast<uint64_t>(r) * kNumQHeads + h) * kHeadDim + d4;
    const float     q_sc    = kInvSqrt128 * kLog2E;
    const float4    q_raw0  = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_q) + q_off);
    const float4    q_raw_s = make_float4(q_raw0.x * q_sc, q_raw0.y * q_sc, q_raw0.z * q_sc, q_raw0.w * q_sc);
    float4          q_wht_s = q_raw_s;
    if constexpr (KV_MODE != 0u) {
        if (kv_uses_wht(a.kv_dtype) && a.scratch_qwht != nullptr) {
            const float4 qw0 = *reinterpret_cast<const float4*>(static_cast<const float*>(a.scratch_qwht) + q_off);
            q_wht_s = make_float4(qw0.x * q_sc, qw0.y * q_sc, qw0.z * q_sc, qw0.w * q_sc);
        }
    }
    const uint16_t* rel_row = static_cast<const uint16_t*>(a.scratch_rel) +
                              (static_cast<uint64_t>(r) * kNumQHeads + h) * kRelExtent;

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][kHeadDim];

    float  m_all = -INFINITY;
    float  l_all = 0.0f;
    float4 a_all = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Outer loop over `sp_stride`-sized logical split groups:
    //   - Multi-split (`sp + 1 < num_splits`): runs 1 iteration (`[sp_lo, sp_end)`).
    //   - Single-split (`num_splits == 1`) or overflow tail: merges each `sp_stride` group in
    //     exact ascending order identically to `k_attn_decode_combine` -> 100.000% 0-bit-diff!
    for (uint32_t g_lo = sp_lo; g_lo < sp_end; g_lo += sp_stride) {
        const uint32_t g_end = min(sp_end, g_lo + sp_stride);
        float  m_acc = -INFINITY;
        float  l_acc = 0.0f;
        float4 a_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        // 64-key sub-chunks (16 keys/wave) saturate all 4 waves at short seqlen while remaining 100% 0-bit-diff!
        for (uint32_t chunk_lo = g_lo; chunk_lo < g_end; chunk_lo += 64u) {
            const uint32_t chunk_hi = min(g_end, chunk_lo + 64u);
            const uint32_t sg_lo    = chunk_lo + wave * 16u;
            const uint32_t sg_hi    = min(chunk_hi, sg_lo + 16u);

            float  m_sg = -INFINITY;
            float  l_sg = 0.0f;
            float4 o_sg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            auto step_bf16_u2 = [&](uint2 ku, uint2 vu, float rel_bias_log2, bool has_rel) {
                const float4 k4 = u2_to_bf4(ku);
                const float4 v4 = u2_to_bf4(vu);
                float score = wave_sum_f32(dot4_f32(q_raw_s, k4));
                if (has_rel) score += rel_bias_log2;
                if (score > m_sg) {
                    const float fac = (m_sg == -INFINITY) ? 0.0f : exp2f(m_sg - score);
                    l_sg *= fac;
                    o_sg.x *= fac; o_sg.y *= fac; o_sg.z *= fac; o_sg.w *= fac;
                    m_sg = score;
                }
                const float w = exp2f(score - m_sg);
                l_sg += w;
                o_sg.x = fmaf(w, v4.x, o_sg.x);
                o_sg.y = fmaf(w, v4.y, o_sg.y);
                o_sg.z = fmaf(w, v4.z, o_sg.z);
                o_sg.w = fmaf(w, v4.w, o_sg.w);
            };

            uint32_t j = sg_lo;
            if constexpr (KV_MODE == 0u) {
                if (j < sg_hi) {
                    const uint32_t comm_hi = min(sg_hi, pi.pos0);
                    if (j < comm_hi) {
                        if constexpr (!IS_FULL) {
                            // Fast BF16 SWA ring path: 1 modulo per wave + 4-key software-pipelined unroll!
                            const uint32_t  ring_cap = a.ring_capacity;
                            const uint16_t* kv_k_h   = static_cast<const uint16_t*>(a.kv_cache_k) +
                                                       static_cast<uint64_t>(kvh) * ring_cap * kHeadDim + d4;
                            const uint16_t* kv_v_h   = static_cast<const uint16_t*>(a.kv_cache_v) +
                                                       static_cast<uint64_t>(kvh) * ring_cap * kHeadDim + d4;
                            uint32_t slot = j % ring_cap;
                            while (j + 4u <= comm_hi && slot + 4u <= ring_cap) {
                                const uint64_t off0 = static_cast<uint64_t>(slot) * kHeadDim;
                                const uint2 k0u = *reinterpret_cast<const uint2*>(kv_k_h + off0);
                                const uint2 v0u = *reinterpret_cast<const uint2*>(kv_v_h + off0);
                                const uint2 k1u = *reinterpret_cast<const uint2*>(kv_k_h + off0 + 128u);
                                const uint2 v1u = *reinterpret_cast<const uint2*>(kv_v_h + off0 + 128u);
                                const uint2 k2u = *reinterpret_cast<const uint2*>(kv_k_h + off0 + 256u);
                                const uint2 v2u = *reinterpret_cast<const uint2*>(kv_v_h + off0 + 256u);
                                const uint2 k3u = *reinterpret_cast<const uint2*>(kv_k_h + off0 + 384u);
                                const uint2 v3u = *reinterpret_cast<const uint2*>(kv_v_h + off0 + 384u);
                                const uint32_t d0 = pi.pos_r - j;
                                const bool h0 = (d0      < kRelExtent);
                                const bool h1 = (d0 - 1u < kRelExtent);
                                const bool h2 = (d0 - 2u < kRelExtent);
                                const bool h3 = (d0 - 3u < kRelExtent);
                                const float rb0 = h0 ? (bf16_to_f32(rel_row[d0     ]) * kLog2E) : 0.0f;
                                const float rb1 = h1 ? (bf16_to_f32(rel_row[d0 - 1u]) * kLog2E) : 0.0f;
                                const float rb2 = h2 ? (bf16_to_f32(rel_row[d0 - 2u]) * kLog2E) : 0.0f;
                                const float rb3 = h3 ? (bf16_to_f32(rel_row[d0 - 3u]) * kLog2E) : 0.0f;
                                step_bf16_u2(k0u, v0u, rb0, h0);
                                step_bf16_u2(k1u, v1u, rb1, h1);
                                step_bf16_u2(k2u, v2u, rb2, h2);
                                step_bf16_u2(k3u, v3u, rb3, h3);
                                j    += 4u;
                                slot += 4u;
                                if (slot == ring_cap) slot = 0u;
                            }
                            for (; j < comm_hi; ++j) {
                                const uint64_t off  = static_cast<uint64_t>(slot) * kHeadDim;
                                const uint2    ku   = *reinterpret_cast<const uint2*>(kv_k_h + off);
                                const uint2    vu   = *reinterpret_cast<const uint2*>(kv_v_h + off);
                                const uint32_t dist = pi.pos_r - j;
                                const bool     hr   = (dist < kRelExtent);
                                const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                                step_bf16_u2(ku, vu, rb, hr);
                                if (++slot == ring_cap) slot = 0u;
                            }
                        } else if (a.page_tokens == 256u) {
                            // Fast BF16 Full paged path: cached page_table[j >> 8] + 4-key unroll + hoisted no_rel!
                            const int32_t*  pt     = static_cast<const int32_t*>(a.page_table);
                            const uint16_t* kv_k_p = static_cast<const uint16_t*>(a.kv_cache_k) + d4;
                            const uint16_t* kv_v_p = static_cast<const uint16_t*>(a.kv_cache_v) + d4;
                            while (j < comm_hi) {
                                const uint32_t  pg_i        = j >> 8u;
                                const uint32_t  pg          = static_cast<uint32_t>(pt[pg_i]);
                                const uint32_t  pg_end      = min(comm_hi, (pg_i + 1u) << 8u);
                                const uint64_t  pg_row_base = (static_cast<uint64_t>(pg) * kNumKVHeads + kvh) * 256ULL;
                                const uint16_t* pk          = kv_k_p + pg_row_base * kHeadDim;
                                const uint16_t* pv          = kv_v_p + pg_row_base * kHeadDim;
                                const bool      pg_no_rel   = (pi.pos_r >= kRelExtent) && (pg_end <= pi.pos_r - kRelExtent + 1u);
                                uint32_t tok = j & 255u;
                                if (pg_no_rel) {
                                    while (j + 4u <= pg_end) {
                                        const uint64_t off0 = static_cast<uint64_t>(tok) * kHeadDim;
                                        const uint2 k0u = *reinterpret_cast<const uint2*>(pk + off0);
                                        const uint2 v0u = *reinterpret_cast<const uint2*>(pv + off0);
                                        const uint2 k1u = *reinterpret_cast<const uint2*>(pk + off0 + 128u);
                                        const uint2 v1u = *reinterpret_cast<const uint2*>(pv + off0 + 128u);
                                        const uint2 k2u = *reinterpret_cast<const uint2*>(pk + off0 + 256u);
                                        const uint2 v2u = *reinterpret_cast<const uint2*>(pv + off0 + 256u);
                                        const uint2 k3u = *reinterpret_cast<const uint2*>(pk + off0 + 384u);
                                        const uint2 v3u = *reinterpret_cast<const uint2*>(pv + off0 + 384u);
                                        step_bf16_u2(k0u, v0u, 0.0f, false);
                                        step_bf16_u2(k1u, v1u, 0.0f, false);
                                        step_bf16_u2(k2u, v2u, 0.0f, false);
                                        step_bf16_u2(k3u, v3u, 0.0f, false);
                                        j   += 4u;
                                        tok += 4u;
                                    }
                                    for (; j < pg_end; ++j, ++tok) {
                                        const uint64_t off = static_cast<uint64_t>(tok) * kHeadDim;
                                        step_bf16_u2(*reinterpret_cast<const uint2*>(pk + off),
                                                     *reinterpret_cast<const uint2*>(pv + off), 0.0f, false);
                                    }
                                } else {
                                    while (j + 4u <= pg_end) {
                                        const uint64_t off0 = static_cast<uint64_t>(tok) * kHeadDim;
                                        const uint2 k0u = *reinterpret_cast<const uint2*>(pk + off0);
                                        const uint2 v0u = *reinterpret_cast<const uint2*>(pv + off0);
                                        const uint2 k1u = *reinterpret_cast<const uint2*>(pk + off0 + 128u);
                                        const uint2 v1u = *reinterpret_cast<const uint2*>(pv + off0 + 128u);
                                        const uint2 k2u = *reinterpret_cast<const uint2*>(pk + off0 + 256u);
                                        const uint2 v2u = *reinterpret_cast<const uint2*>(pv + off0 + 256u);
                                        const uint2 k3u = *reinterpret_cast<const uint2*>(pk + off0 + 384u);
                                        const uint2 v3u = *reinterpret_cast<const uint2*>(pv + off0 + 384u);
                                        const uint32_t d0 = pi.pos_r - j;
                                        const bool h0 = (d0      < kRelExtent);
                                        const bool h1 = (d0 - 1u < kRelExtent);
                                        const bool h2 = (d0 - 2u < kRelExtent);
                                        const bool h3 = (d0 - 3u < kRelExtent);
                                        const float rb0 = h0 ? (bf16_to_f32(rel_row[d0     ]) * kLog2E) : 0.0f;
                                        const float rb1 = h1 ? (bf16_to_f32(rel_row[d0 - 1u]) * kLog2E) : 0.0f;
                                        const float rb2 = h2 ? (bf16_to_f32(rel_row[d0 - 2u]) * kLog2E) : 0.0f;
                                        const float rb3 = h3 ? (bf16_to_f32(rel_row[d0 - 3u]) * kLog2E) : 0.0f;
                                        step_bf16_u2(k0u, v0u, rb0, h0);
                                        step_bf16_u2(k1u, v1u, rb1, h1);
                                        step_bf16_u2(k2u, v2u, rb2, h2);
                                        step_bf16_u2(k3u, v3u, rb3, h3);
                                        j   += 4u;
                                        tok += 4u;
                                    }
                                    for (; j < pg_end; ++j, ++tok) {
                                        const uint64_t off  = static_cast<uint64_t>(tok) * kHeadDim;
                                        const uint2    ku   = *reinterpret_cast<const uint2*>(pk + off);
                                        const uint2    vu   = *reinterpret_cast<const uint2*>(pv + off);
                                        const uint32_t dist = pi.pos_r - j;
                                        const bool     hr   = (dist < kRelExtent);
                                        const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                                        step_bf16_u2(ku, vu, rb, hr);
                                    }
                                }
                            }
                        }
                    }
                    // Candidate rows [max(sg_lo, pi.pos0) .. sg_hi) or non-256 page_tokens fallback
                    for (; j < sg_hi; ++j) {
                        const bool is_cand = (j >= pi.pos0);
                        if (is_cand) {
                            const int cand_lane = find_cand_lane(j, pi.amask_r, pi.pos0, a.num_rows, a);
                            if (cand_lane < 0) continue;
                            const uint64_t off  = (static_cast<uint64_t>(cand_lane) * kNumKVHeads + kvh) * kHeadDim + d4;
                            const uint2    ku   = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(a.scratch_k_proc) + off);
                            const uint2    vu   = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(a.scratch_v_proc) + off);
                            const uint32_t dist = pi.pos_r - j;
                            const bool     hr   = (dist < kRelExtent);
                            const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                            step_bf16_u2(ku, vu, rb, hr);
                        } else if constexpr (IS_FULL) {
                            const uint64_t row  = kv_row_index(j, kvh, true, kNumKVHeads,
                                                               a.ring_capacity, a.page_tokens,
                                                               static_cast<const int32_t*>(a.page_table));
                            const uint2    ku   = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(a.kv_cache_k) + row * kHeadDim + d4);
                            const uint2    vu   = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(a.kv_cache_v) + row * kHeadDim + d4);
                            const uint32_t dist = pi.pos_r - j;
                            const bool     hr   = (dist < kRelExtent);
                            const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                            step_bf16_u2(ku, vu, rb, hr);
                        }
                    }
                }
            } else {
                // Fast 32K Quantized KV (WHT_KQ8B16_VQ4B32 / Q8_B32 / WHT_KQ8B16_VQ8B32 + Hot BF16) exact path!
                if (j < sg_hi) {
                    const uint32_t comm_hi = min(sg_hi, pi.pos0);
                    const bool     has_hot = a.has_hot_bf16 && (a.kv_hot_bf16 != nullptr);
                    const uint32_t cold_lo = has_hot ? max(j, 4u) : j;
                    const uint32_t cold_hi = has_hot ? ((pi.pos_r > 48u) ? min(comm_hi, pi.pos_r - 48u) : 0u) : comm_hi;
                    const uint32_t pre_hi  = min(comm_hi, cold_lo);

                    for (; j < pre_hi; ++j) {
                        float4 k4, v4;
                        bool   use_wht = false;
                        load_any_kv_row(0u, j, false, kvh, lane, pi.pos_r, a, k4, v4, use_wht);
                        const uint32_t dist = pi.pos_r - j;
                        const bool     hr   = (dist < kRelExtent);
                        const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                        decode_step_f4(use_wht ? q_wht_s : q_raw_s, k4, v4, rb, hr, m_sg, l_sg, o_sg);
                    }

                    if (j < cold_hi) {
                        const float4 q_cold = (KV_MODE == 1u || kv_uses_wht(a.kv_dtype)) ? q_wht_s : q_raw_s;
                        decode_cold_quant_range<IS_FULL, (KV_MODE == 1u)>(
                            j, cold_hi, pi.pos_r, kvh, lane, a.ring_capacity, a.page_tokens, a.kv_dtype,
                            a.kv_cache_k, a.kv_cache_v,
                            static_cast<const __half*>(a.kv_scales_k),
                            static_cast<const __half*>(a.kv_scales_v),
                            static_cast<const int32_t*>(a.page_table),
                            q_cold, rel_row, m_sg, l_sg, o_sg);
                    }

                    for (; j < sg_hi; ++j) {
                        const bool is_cand   = (j >= pi.pos0);
                        int        cand_lane = 0;
                        if (is_cand) {
                            cand_lane = find_cand_lane(j, pi.amask_r, pi.pos0, a.num_rows, a);
                            if (cand_lane < 0) continue;
                        }
                        float4 k4, v4;
                        bool   use_wht = false;
                        load_any_kv_row(static_cast<uint32_t>(cand_lane), j, is_cand, kvh, lane, pi.pos_r, a, k4, v4, use_wht);
                        const uint32_t dist = pi.pos_r - j;
                        const bool     hr   = (dist < kRelExtent);
                        const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                        decode_step_f4(use_wht ? q_wht_s : q_raw_s, k4, v4, rb, hr, m_sg, l_sg, o_sg);
                    }
                }
            }

            if (lane == 0u) {
                s_m[wave] = m_sg;
                s_l[wave] = l_sg;
            }
            *reinterpret_cast<float4*>(&s_acc[wave][d4]) = o_sg;
            lds_barrier();

            if (wave == 0u) {
                float  mc = -INFINITY;
                float  lc = 0.0f;
                float4 ac = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const float ls = s_l[s];
                    if (ls <= 0.0f) continue;
                    const float  ms  = s_m[s];
                    const float4 as4 = *reinterpret_cast<const float4*>(&s_acc[s][d4]);
                    if (lc <= 0.0f) {
                        mc = ms;
                        lc = ls;
                        ac = as4;
                    } else {
                        const float mn = fmaxf(mc, ms);
                        const float fa = exp2f(mc - mn);
                        const float fb = exp2f(ms - mn);
                        lc   = lc * fa + ls * fb;
                        ac.x = ac.x * fa + as4.x * fb;
                        ac.y = ac.y * fa + as4.y * fb;
                        ac.z = ac.z * fa + as4.z * fb;
                        ac.w = ac.w * fa + as4.w * fb;
                        mc   = mn;
                    }
                }
                if (lc > 0.0f) {
                    if (l_acc <= 0.0f) {
                        m_acc = mc;
                        l_acc = lc;
                        a_acc = ac;
                    } else {
                        const float mn = fmaxf(m_acc, mc);
                        const float fa = exp2f(m_acc - mn);
                        const float fb = exp2f(mc - mn);
                        l_acc   = l_acc * fa + lc * fb;
                        a_acc.x = a_acc.x * fa + ac.x * fb;
                        a_acc.y = a_acc.y * fa + ac.y * fb;
                        a_acc.z = a_acc.z * fa + ac.z * fb;
                        a_acc.w = a_acc.w * fa + ac.w * fb;
                        m_acc   = mn;
                    }
                }
            }
            lds_barrier();
        }

        if (wave == 0u && l_acc > 0.0f) {
            if (l_all <= 0.0f) {
                m_all = m_acc;
                l_all = l_acc;
                a_all = a_acc;
            } else {
                const float mn = fmaxf(m_all, m_acc);
                const float fa = exp2f(m_all - mn);
                const float fb = exp2f(m_acc - mn);
                l_all   = l_all * fa + l_acc * fb;
                a_all.x = a_all.x * fa + a_acc.x * fb;
                a_all.y = a_all.y * fa + a_acc.y * fb;
                a_all.z = a_all.z * fa + a_acc.z * fb;
                a_all.w = a_all.w * fa + a_acc.w * fb;
                m_all   = mn;
            }
        }
    }

    if (wave == 0u) {
        if (a.num_splits == 1u) {
            // Single-split fast path: fuse exact per-query sink + sigmoid(gate) directly (0-bit-diff!).
            const float sink_s = bf16_to_f32(static_cast<const uint16_t*>(a.sink)[static_cast<uint64_t>(r) * kNumQHeads + h]) * kLog2E;
            float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (l_all > 0.0f) {
                const float m_fin = fmaxf(m_all, sink_s);
                const float s_kv  = exp2f(m_all - m_fin);
                const float s_snk = exp2f(sink_s - m_fin);
                const float denom = l_all * s_kv + s_snk;
                const float inv   = s_kv / denom;
                o4 = make_float4(a_all.x * inv, a_all.y * inv, a_all.z * inv, a_all.w * inv);
            }
            const uint64_t out_off = (static_cast<uint64_t>(r) * kNumQHeads + h) * kHeadDim + d4;
            const float4   g4      = ld_bf4_u2(static_cast<const uint16_t*>(a.gate) + out_off);
            const float4   gated   = make_float4(o4.x * sigmoid_f32(g4.x), o4.y * sigmoid_f32(g4.y),
                                                 o4.z * sigmoid_f32(g4.z), o4.w * sigmoid_f32(g4.w));
            st_bf4_u2(static_cast<uint16_t*>(a.out_gated) + out_off, gated);
        } else {
            if (lane == 0u) split_ml[out_ml_idx] = make_float2(m_all, l_all);
            *reinterpret_cast<float4*>(split_acc + out_acc_off) = a_all;
        }
    }
}

// ============================================================================
// 2a-bis. Phase 7 Lean 1-Head-Per-Wave GQA-Shared Exact Split-K Core (`RB = 1, 2, 4`)
//         - `NW = 3 * RB` waves (`96 / 192 / 384` threads): each wave owns ONLY ONE `(ri, g)` head!
//           * `RB = 1` ( 3 waves, `BK =  6`, 3 KB BF16 /  6 KB Quant LDS): 3x KV sharing (R=1 long ctx & B=4..16 batch!)
//           * `RB = 2` ( 6 waves, `BK = 12`, 6 KB BF16 / 12 KB Quant LDS): 6x KV sharing (R=2 & Local WHT-Q4 verify!)
//           * `RB = 4` (12 waves, `BK = 12`, 6 KB BF16 / 12 KB Quant LDS): 12x KV sharing (32K/4K Full verify & batch verify!)
//         - ALL accumulators (`o_sg, a_ch, a_grp, a_all`) fit in 20 VGPRs/wave -> ZERO `s_ch_a`/`s_all_a` LDS,
//           ~72-96 VGPRs total (vs 206v in Phase 6b!), `PRIV=0`, `g_inv=0`, ZERO `% ring_cap` in inner loop!
//         - 100.000% 0-bit-diff `rows_exact` vs sequential `R = 1` `k_attn_decode_exact_s1` across:
//           * BF16, WHT_KQ8B16_VQ4B32, WHT_KQ8B16_VQ8B32, Q8_B32
//           * SWA-1024 (shifted `lo_r`), Full Paged-256, Hot/Cold boundary, Candidates, single-split & multi-split!
// ============================================================================
struct SharedSlotView {
    const void*     kv_cache_k;
    const void*     kv_cache_v;
    const __half*   kv_scales_k;
    const __half*   kv_scales_v;
    const uint16_t* kv_hot_bf16;
    const int32_t*  page_table;
    const uint16_t* scratch_q;
    const float*    scratch_qwht;
    const uint16_t* scratch_k_proc;
    const uint16_t* scratch_v_proc;
    const uint16_t* scratch_rel;
    const uint16_t* sink;
    const uint16_t* gate;
    uint16_t*       out_gated;
    float2*         scratch_ml;
    float*          scratch_acc;
    uint32_t        ring_cap;
    uint32_t        page_tokens;
    uint32_t        kv_dtype;
    uint32_t        num_splits;
    bool            has_hot;
};

__device__ __forceinline__ void merge_online_f4(float& m_dst, float& l_dst, float4& a_dst,
                                                float  m_src, float  l_src, float4  a_src) {
    if (l_src <= 0.0f) return;
    if (l_dst <= 0.0f) {
        m_dst = m_src;
        l_dst = l_src;
        a_dst = a_src;
    } else {
        const float mn = fmaxf(m_dst, m_src);
        const float fa = exp2f(m_dst - mn);
        const float fb = exp2f(m_src - mn);
        l_dst   = l_dst * fa + l_src * fb;
        a_dst.x = a_dst.x * fa + a_src.x * fb;
        a_dst.y = a_dst.y * fa + a_src.y * fb;
        a_dst.z = a_dst.z * fa + a_src.z * fb;
        a_dst.w = a_dst.w * fa + a_src.w * fb;
        m_dst   = mn;
    }
}

template <bool IS_FULL, uint32_t KV_MODE, uint32_t RB>
__device__ __forceinline__ void decode_exact_shared_gqa_core(const SharedSlotView& sv,
                                                             uint32_t              kvh,
                                                             uint32_t              sp,
                                                             uint32_t              pos0,
                                                             uint32_t              slot_row_base,
                                                             uint32_t              r_local_base,
                                                             uint32_t              r_cnt) {
    constexpr uint32_t kNW    = kGqaRatio * RB;         // 3, 6, or 12 waves
    constexpr uint32_t kBK    = (RB == 1u) ? 6u : 12u;  // 6 (RB=1) or 12 (RB=2,4) keys/tile
    constexpr uint32_t kKpw   = kBK / kNW;              // 2 (RB=1,2) or 1 (RB=4) keys/wave
    // BF16: uint2[kBK][32] x 2 = kBK * 512 B (3 KB or 6 KB)
    // Quant: float4[kBK][32] x 2 = kBK * 1024 B (6 KB or 12 KB)
    constexpr uint32_t kKvU32 = (KV_MODE == 0u) ? (kBK * 128u) : (kBK * 256u);

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u; // 0 .. kNW-1
    const uint32_t lane = tid & 31u;
    const uint32_t d4   = lane * 4u;
    const uint32_t ri   = (RB == 1u) ? 0u : (wave / kGqaRatio);
    const uint32_t g    = (RB == 1u) ? wave : (wave - ri * kGqaRatio);
    const uint32_t h    = kvh * kGqaRatio + g;

    __shared__ alignas(16) uint32_t s_kv_buf[kKvU32];

    const bool     active_r    = (RB == 1u) ? true : (ri < r_cnt);
    const uint32_t ridx        = slot_row_base + r_local_base + (active_r ? ri : 0u);
    const uint32_t pos_r       = pos0 + r_local_base + (active_r ? ri : 0u);
    const uint32_t lo_r        = (IS_FULL || pos_r + 1u <= kSlidingWindow) ? 0u : (pos_r + 1u - kSlidingWindow);
    const uint32_t hi_r        = pos_r + 1u;
    const uint32_t n_vis_r     = hi_r - lo_r;
    const uint32_t sp_stride_r = decode_exact_split_stride(n_vis_r);
    const uint32_t sp_lo_r     = lo_r + sp * sp_stride_r;
    const uint32_t sp_end_r    = (sp + 1u == sv.num_splits) ? hi_r : min(hi_r, sp_lo_r + sp_stride_r);
    const bool     work_r      = active_r && (sp_lo_r < sp_end_r);

    uint32_t u_lo        = sp_lo_r;
    uint32_t u_hi        = sp_end_r;
    bool     same_stride = true;

    if constexpr (RB > 1u) {
        if (g == 0u && lane == 0u) {
            s_kv_buf[0u + ri]  = work_r ? sp_lo_r : 0xFFFFFFFFu;
            s_kv_buf[4u + ri]  = work_r ? sp_end_r : 0u;
            s_kv_buf[8u + ri]  = sp_stride_r;
            s_kv_buf[12u + ri] = work_r ? 1u : 0u;
        }
        lds_barrier();

        u_lo = 0xFFFFFFFFu;
        u_hi = 0u;
        uint32_t ref_stride = 0u;
        #pragma unroll
        for (uint32_t i = 0u; i < RB; ++i) {
            if (s_kv_buf[12u + i] != 0u) {
                const uint32_t lo_i = s_kv_buf[0u + i];
                const uint32_t hi_i = s_kv_buf[4u + i];
                const uint32_t st_i = s_kv_buf[8u + i];
                if (lo_i < u_lo) u_lo = lo_i;
                if (hi_i > u_hi) u_hi = hi_i;
                if (ref_stride == 0u) ref_stride = st_i;
                else if (st_i != ref_stride) same_stride = false;
            }
        }
        lds_barrier();
    } else {
        if (!work_r) {
            u_lo = 1u;
            u_hi = 0u;
        }
    }

    if (u_lo >= u_hi) {
        if (active_r) {
            if (sv.num_splits == 1u) {
                const uint64_t out_off = (static_cast<uint64_t>(ridx) * kNumQHeads + h) * kHeadDim + d4;
                st_bf4_u2(sv.out_gated + out_off, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
            } else if (lane == 0u) {
                const uint64_t out_ml_idx = (static_cast<uint64_t>(ridx) * kNumQHeads + h) * sv.num_splits + sp;
                sv.scratch_ml[out_ml_idx] = make_float2(-INFINITY, 0.0f);
            }
        }
        return;
    }

    const float     q_sc         = kInvSqrt128 * kLog2E;
    const bool      use_wht_cold = (KV_MODE != 0u) && ((KV_MODE == 1u) || kv_uses_wht(sv.kv_dtype));
    const uint16_t* rel_row      = sv.scratch_rel + (static_cast<uint64_t>(ridx) * kNumQHeads + h) * kRelExtent;

    // Single GQA head Q in 4 VGPRs!
    float4 q_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (work_r) {
        const uint64_t q_off = (static_cast<uint64_t>(ridx) * kNumQHeads + h) * kHeadDim + d4;
        if constexpr (KV_MODE != 0u) {
            if (use_wht_cold && sv.scratch_qwht != nullptr) {
                const float4 qw0 = *reinterpret_cast<const float4*>(sv.scratch_qwht + q_off);
                q_reg = make_float4(qw0.x * q_sc, qw0.y * q_sc, qw0.z * q_sc, qw0.w * q_sc);
            } else {
                const float4 qr0 = ld_bf4_u2(sv.scratch_q + q_off);
                q_reg = make_float4(qr0.x * q_sc, qr0.y * q_sc, qr0.z * q_sc, qr0.w * q_sc);
            }
        } else {
            const float4 qr0 = ld_bf4_u2(sv.scratch_q + q_off);
            q_reg = make_float4(qr0.x * q_sc, qr0.y * q_sc, qr0.z * q_sc, qr0.w * q_sc);
        }
    }

    // Exact 4-level deterministic accumulator state ALL in registers (20 VGPRs total, 0 LDS!)
    float  m_sg  = -INFINITY, l_sg  = 0.0f;
    float4 o_sg  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  m_ch  = -INFINITY, l_ch  = 0.0f;
    float4 a_ch  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  m_grp = -INFINITY, l_grp = 0.0f;
    float4 a_grp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  m_all = -INFINITY, l_all = 0.0f;
    float4 a_all = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const bool multi_grp    = work_r && ((sp_end_r - sp_lo_r) > sp_stride_r);
    uint32_t   next_grp_end = work_r ? min(sp_end_r, sp_lo_r + sp_stride_r) : 0u;

    auto flush_if_boundary = [&](uint32_t j_key) {
        const uint32_t rel_j   = j_key - sp_lo_r;
        const bool     end_grp = (j_key + 1u == next_grp_end);
        if (((rel_j & 15u) == 15u) || end_grp) {
            const bool end_ch = ((rel_j & 63u) == 63u) || end_grp;
            merge_online_f4(m_ch, l_ch, a_ch, m_sg, l_sg, o_sg);
            m_sg = -INFINITY;
            l_sg = 0.0f;
            o_sg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (end_ch) {
                merge_online_f4(m_grp, l_grp, a_grp, m_ch, l_ch, a_ch);
                m_ch = -INFINITY;
                l_ch = 0.0f;
                a_ch = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (end_grp && multi_grp) {
                    merge_online_f4(m_all, l_all, a_all, m_grp, l_grp, a_grp);
                    m_grp = -INFINITY;
                    l_grp = 0.0f;
                    a_grp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    next_grp_end = min(sp_end_r, next_grp_end + sp_stride_r);
                }
            }
        }
    };

    auto load_q_raw = [&]() -> float4 {
        const uint64_t q_off = (static_cast<uint64_t>(ridx) * kNumQHeads + h) * kHeadDim + d4;
        const float4   qr0   = ld_bf4_u2(sv.scratch_q + q_off);
        return make_float4(qr0.x * q_sc, qr0.y * q_sc, qr0.z * q_sc, qr0.w * q_sc);
    };

    auto step_wave_key_raw = [&](uint32_t j_key, float4 k4, float4 v4, bool use_wht) {
        const uint32_t dist = pos_r - j_key;
        const bool     hr   = (dist < kRelExtent);
        const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
        const float4   q4   = (KV_MODE == 0u || use_wht == use_wht_cold) ? q_reg : load_q_raw();
        decode_step_f4(q4, k4, v4, rb, hr, m_sg, l_sg, o_sg);
        flush_if_boundary(j_key);
    };

    const uint32_t knb       = (KV_MODE == 1u) ? 8u : ((sv.kv_dtype == 1u) ? 4u : 8u);
    const uint32_t k_blk_idx = (KV_MODE == 1u) ? (lane >> 2u) : ((sv.kv_dtype == 1u) ? (lane >> 3u) : (lane >> 2u));
    const uint32_t v_blk_idx = lane >> 3u;
    const uint32_t pos_first = pos0 + r_local_base;
    const uint32_t pos_last  = pos0 + r_local_base + (r_cnt - 1u);

    // Precompute ring slot ONCE before loop (zero `% ring_cap` integer divisions in inner loop!).
    uint32_t ring_slot = (!IS_FULL) ? (u_lo % sv.ring_cap) : 0u;

    if (!same_stride) {
        if (work_r) {
            for (uint32_t j = sp_lo_r; j < sp_end_r; ++j) {
                float4 k4, v4;
                bool   is_w = false;
                if (j >= pos0) {
                    const uint32_t cand_row = slot_row_base + (j - pos0);
                    const uint64_t off      = (static_cast<uint64_t>(cand_row) * kNumKVHeads + kvh) * kHeadDim + d4;
                    k4 = ld_bf4_u2(sv.scratch_k_proc + off);
                    v4 = ld_bf4_u2(sv.scratch_v_proc + off);
                } else {
                    load_committed_kv(j, kvh, lane, pos_r,
                                      IS_FULL, sv.has_hot, sv.kv_dtype,
                                      kNumKVHeads, kHeadDim, sv.ring_cap, sv.page_tokens,
                                      static_cast<const uint16_t*>(sv.kv_cache_k),
                                      static_cast<const uint16_t*>(sv.kv_cache_v),
                                      sv.kv_scales_k, sv.kv_scales_v, sv.kv_hot_bf16, sv.page_table,
                                      k4, v4, is_w);
                }
                step_wave_key_raw(j, k4, v4, is_w);
            }
        }
    } else if constexpr (KV_MODE == 0u) {
        // BF16 Cooperative kBK-key LDS Tile Loop (3 KB or 6 KB LDS -> 8+ WGs/CU!)
        uint2* s_kv_k = reinterpret_cast<uint2*>(s_kv_buf);
        uint2* s_kv_v = reinterpret_cast<uint2*>(s_kv_buf + kBK * 64u);

        uint32_t j_tile = u_lo;
        while (j_tile < u_hi) {
            uint32_t t_hi = min(u_hi, j_tile + kBK);
            if (j_tile < pos0) {
                t_hi = min(t_hi, pos0);
                if constexpr (IS_FULL) {
                    if (sv.page_tokens == 256u) {
                        const uint32_t pg_i        = j_tile >> 8u;
                        t_hi                       = min(t_hi, (pg_i + 1u) << 8u);
                        const uint32_t  n_tk       = t_hi - j_tile;
                        const uint32_t  pg         = static_cast<uint32_t>(sv.page_table[pg_i]);
                        const uint64_t  pg_row_base = (static_cast<uint64_t>(pg) * kNumKVHeads + kvh) * 256ULL;
                        const uint16_t* pk         = static_cast<const uint16_t*>(sv.kv_cache_k) + pg_row_base * kHeadDim + d4;
                        const uint16_t* pv         = static_cast<const uint16_t*>(sv.kv_cache_v) + pg_row_base * kHeadDim + d4;
                        const uint32_t  base_tok   = j_tile & 255u;
                        if constexpr (kKpw == 1u) {
                            if (wave < n_tk) {
                                const uint64_t off0 = static_cast<uint64_t>(base_tok + wave) * kHeadDim;
                                s_kv_k[wave * 32u + lane] = *reinterpret_cast<const uint2*>(pk + off0);
                                s_kv_v[wave * 32u + lane] = *reinterpret_cast<const uint2*>(pv + off0);
                            }
                        } else {
                            const uint32_t tk0 = wave * 2u;
                            if (tk0 + 1u < n_tk) {
                                const uint64_t off0 = static_cast<uint64_t>(base_tok + tk0) * kHeadDim;
                                const uint2 k0 = *reinterpret_cast<const uint2*>(pk + off0);
                                const uint2 v0 = *reinterpret_cast<const uint2*>(pv + off0);
                                const uint2 k1 = *reinterpret_cast<const uint2*>(pk + off0 + kHeadDim);
                                const uint2 v1 = *reinterpret_cast<const uint2*>(pv + off0 + kHeadDim);
                                s_kv_k[tk0 * 32u + lane]        = k0;
                                s_kv_v[tk0 * 32u + lane]        = v0;
                                s_kv_k[(tk0 + 1u) * 32u + lane] = k1;
                                s_kv_v[(tk0 + 1u) * 32u + lane] = v1;
                            } else if (tk0 < n_tk) {
                                const uint64_t off0 = static_cast<uint64_t>(base_tok + tk0) * kHeadDim;
                                s_kv_k[tk0 * 32u + lane] = *reinterpret_cast<const uint2*>(pk + off0);
                                s_kv_v[tk0 * 32u + lane] = *reinterpret_cast<const uint2*>(pv + off0);
                            }
                        }
                    } else {
                        const uint32_t n_tk = t_hi - j_tile;
                        #pragma unroll
                        for (uint32_t kk = 0u; kk < kKpw; ++kk) {
                            const uint32_t tk = wave * kKpw + kk;
                            if (tk < n_tk) {
                                const uint64_t row = kv_row_index(j_tile + tk, kvh, true, kNumKVHeads,
                                                                  sv.ring_cap, sv.page_tokens, sv.page_table);
                                s_kv_k[tk * 32u + lane] = *reinterpret_cast<const uint2*>(
                                    static_cast<const uint16_t*>(sv.kv_cache_k) + row * kHeadDim + d4);
                                s_kv_v[tk * 32u + lane] = *reinterpret_cast<const uint2*>(
                                    static_cast<const uint16_t*>(sv.kv_cache_v) + row * kHeadDim + d4);
                            }
                        }
                    }
                } else {
                    const uint32_t  ring_cap = sv.ring_cap;
                    const uint32_t  slot0    = ring_slot;
                    t_hi                     = min(t_hi, j_tile + (ring_cap - slot0));
                    const uint32_t  n_tk     = t_hi - j_tile;
                    const uint16_t* pk       = static_cast<const uint16_t*>(sv.kv_cache_k) +
                                               static_cast<uint64_t>(kvh) * ring_cap * kHeadDim + d4;
                    const uint16_t* pv       = static_cast<const uint16_t*>(sv.kv_cache_v) +
                                               static_cast<uint64_t>(kvh) * ring_cap * kHeadDim + d4;
                    if constexpr (kKpw == 1u) {
                        if (wave < n_tk) {
                            const uint64_t off0 = static_cast<uint64_t>(slot0 + wave) * kHeadDim;
                            s_kv_k[wave * 32u + lane] = *reinterpret_cast<const uint2*>(pk + off0);
                            s_kv_v[wave * 32u + lane] = *reinterpret_cast<const uint2*>(pv + off0);
                        }
                    } else {
                        const uint32_t tk0 = wave * 2u;
                        if (tk0 + 1u < n_tk) {
                            const uint64_t off0 = static_cast<uint64_t>(slot0 + tk0) * kHeadDim;
                            const uint2 k0 = *reinterpret_cast<const uint2*>(pk + off0);
                            const uint2 v0 = *reinterpret_cast<const uint2*>(pv + off0);
                            const uint2 k1 = *reinterpret_cast<const uint2*>(pk + off0 + kHeadDim);
                            const uint2 v1 = *reinterpret_cast<const uint2*>(pv + off0 + kHeadDim);
                            s_kv_k[tk0 * 32u + lane]        = k0;
                            s_kv_v[tk0 * 32u + lane]        = v0;
                            s_kv_k[(tk0 + 1u) * 32u + lane] = k1;
                            s_kv_v[(tk0 + 1u) * 32u + lane] = v1;
                        } else if (tk0 < n_tk) {
                            const uint64_t off0 = static_cast<uint64_t>(slot0 + tk0) * kHeadDim;
                            s_kv_k[tk0 * 32u + lane] = *reinterpret_cast<const uint2*>(pk + off0);
                            s_kv_v[tk0 * 32u + lane] = *reinterpret_cast<const uint2*>(pv + off0);
                        }
                    }
                }
            } else {
                const uint32_t n_tk = t_hi - j_tile;
                #pragma unroll
                for (uint32_t kk = 0u; kk < kKpw; ++kk) {
                    const uint32_t tk = wave * kKpw + kk;
                    if (tk < n_tk) {
                        const uint32_t cand_row = slot_row_base + ((j_tile + tk) - pos0);
                        const uint64_t off      = (static_cast<uint64_t>(cand_row) * kNumKVHeads + kvh) * kHeadDim + d4;
                        s_kv_k[tk * 32u + lane] = *reinterpret_cast<const uint2*>(sv.scratch_k_proc + off);
                        s_kv_v[tk * 32u + lane] = *reinterpret_cast<const uint2*>(sv.scratch_v_proc + off);
                    }
                }
            }
            lds_barrier();

            if (work_r && sp_lo_r < t_hi && sp_end_r > j_tile) {
                const uint32_t tk_lo  = (sp_lo_r > j_tile) ? (sp_lo_r - j_tile) : 0u;
                const uint32_t tk_hi  = min(t_hi, sp_end_r) - j_tile;
                const bool     no_rel = (pos_r >= kRelExtent) && ((j_tile + tk_hi) <= (pos_r - kRelExtent + 1u));
                if (no_rel) {
                    for (uint32_t tk = tk_lo; tk < tk_hi; ++tk) {
                        const float4 k4 = u2_to_bf4(s_kv_k[tk * 32u + lane]);
                        const float4 v4 = u2_to_bf4(s_kv_v[tk * 32u + lane]);
                        decode_step_f4(q_reg, k4, v4, 0.0f, false, m_sg, l_sg, o_sg);
                        flush_if_boundary(j_tile + tk);
                    }
                } else {
                    for (uint32_t tk = tk_lo; tk < tk_hi; ++tk) {
                        const uint32_t j_key = j_tile + tk;
                        const float4   k4    = u2_to_bf4(s_kv_k[tk * 32u + lane]);
                        const float4   v4    = u2_to_bf4(s_kv_v[tk * 32u + lane]);
                        const uint32_t dist  = pos_r - j_key;
                        const bool     hr    = (dist < kRelExtent);
                        const float    rb    = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                        decode_step_f4(q_reg, k4, v4, rb, hr, m_sg, l_sg, o_sg);
                        flush_if_boundary(j_key);
                    }
                }
            }
            lds_barrier();
            if constexpr (!IS_FULL) {
                ring_slot += (t_hi - j_tile);
                if (ring_slot >= sv.ring_cap) ring_slot -= sv.ring_cap;
            }
            j_tile = t_hi;
        }
    } else {
        // Quantized KV (WHT-Q4 / Q8 + Hot BF16) Cooperative kBK-key LDS Tile Loop (6 KB or 12 KB LDS!)
        float4* s_kv_k = reinterpret_cast<float4*>(s_kv_buf);
        float4* s_kv_v = reinterpret_cast<float4*>(s_kv_buf + kBK * 128u);

        const uint32_t cold_lo    = sv.has_hot ? 4u : 0u;
        const uint32_t cold_hi    = sv.has_hot ? ((pos_first > 48u) ? min(pos0, pos_first - 48u) : 0u) : pos0;
        const uint32_t hot_all_lo = (pos_last > 48u) ? (pos_last - 48u) : 0u;

        uint32_t j_tile = u_lo;
        while (j_tile < u_hi) {
            if (j_tile >= cold_lo && j_tile < cold_hi && (!IS_FULL || sv.page_tokens == 256u)) {
                // Case 1 (99.8% of 32K tiles): Pure Cold WHT-Q4/Q8 cooperative load + dequant ONCE across kNW queries!
                uint32_t t_hi = min(min(u_hi, cold_hi), j_tile + kBK);
                const int8_t*  pk_base  = nullptr;
                const uint8_t* pv_base  = nullptr;
                const __half*  sk_base  = nullptr;
                const __half*  sv_base  = nullptr;
                uint32_t       base_tok = 0u;
                if constexpr (IS_FULL) {
                    const uint32_t pg_i        = j_tile >> 8u;
                    const uint32_t pg          = static_cast<uint32_t>(sv.page_table[pg_i]);
                    t_hi                       = min(t_hi, (pg_i + 1u) << 8u);
                    const uint64_t pg_row_base = (static_cast<uint64_t>(pg) * kNumKVHeads + kvh) * 256ULL;
                    pk_base  = static_cast<const int8_t*>(sv.kv_cache_k) + pg_row_base * kHeadDim;
                    pv_base  = static_cast<const uint8_t*>(sv.kv_cache_v) + pg_row_base * ((KV_MODE == 1u) ? 64ULL : 128ULL);
                    sk_base  = sv.kv_scales_k + pg_row_base * knb;
                    sv_base  = sv.kv_scales_v + pg_row_base * 4ULL;
                    base_tok = j_tile & 255u;
                } else {
                    const uint32_t slot0         = ring_slot;
                    t_hi                         = min(t_hi, j_tile + (sv.ring_cap - slot0));
                    const uint64_t head_row_base = static_cast<uint64_t>(kvh) * sv.ring_cap;
                    pk_base  = static_cast<const int8_t*>(sv.kv_cache_k) + head_row_base * kHeadDim;
                    pv_base  = static_cast<const uint8_t*>(sv.kv_cache_v) + head_row_base * ((KV_MODE == 1u) ? 64ULL : 128ULL);
                    sk_base  = sv.kv_scales_k + head_row_base * knb;
                    sv_base  = sv.kv_scales_v + head_row_base * 4ULL;
                    base_tok = slot0;
                }

                const uint32_t n_tk = t_hi - j_tile;
                if constexpr (kKpw == 1u) {
                    if (wave < n_tk) {
                        const uint32_t tok0    = base_tok + wave;
                        const float    sk_lane = (lane < knb) ? __half2float(sk_base[tok0 * knb + lane]) : 0.0f;
                        const float    sv_lane = (lane < 4u)  ? __half2float(sv_base[tok0 * 4u  + lane]) : 0.0f;
                        const char4    kq0     = *reinterpret_cast<const char4*>(pk_base + tok0 * kHeadDim + d4);
                        const float    sk0     = __shfl(sk_lane, static_cast<int>(k_blk_idx), 32);
                        const float    svf0    = __shfl(sv_lane, static_cast<int>(v_blk_idx), 32);
                        float4 v40;
                        if constexpr (KV_MODE == 1u) {
                            const uchar2 vp0 = *reinterpret_cast<const uchar2*>(pv_base + tok0 * 64u + lane * 2u);
                            v40 = make_float4(static_cast<float>(static_cast<int>(vp0.x & 15u) - 8) * svf0,
                                              static_cast<float>(static_cast<int>(vp0.x >> 4u) - 8) * svf0,
                                              static_cast<float>(static_cast<int>(vp0.y & 15u) - 8) * svf0,
                                              static_cast<float>(static_cast<int>(vp0.y >> 4u) - 8) * svf0);
                        } else {
                            const char4 vq0 = *reinterpret_cast<const char4*>(
                                reinterpret_cast<const int8_t*>(pv_base) + tok0 * kHeadDim + d4);
                            v40 = make_float4(static_cast<float>(vq0.x) * svf0, static_cast<float>(vq0.y) * svf0,
                                              static_cast<float>(vq0.z) * svf0, static_cast<float>(vq0.w) * svf0);
                        }
                        s_kv_k[wave * 32u + lane] = make_float4(static_cast<float>(kq0.x) * sk0, static_cast<float>(kq0.y) * sk0,
                                                                static_cast<float>(kq0.z) * sk0, static_cast<float>(kq0.w) * sk0);
                        s_kv_v[wave * 32u + lane] = v40;
                    }
                } else {
                    const uint32_t tk0 = wave * 2u;
                    if (tk0 + 1u < n_tk) {
                        const uint32_t tok0    = base_tok + tk0;
                        const float    sk_lane = (lane < 2u * knb) ? __half2float(sk_base[tok0 * knb + lane]) : 0.0f;
                        const float    sv_lane = (lane < 8u)       ? __half2float(sv_base[tok0 * 4u  + lane]) : 0.0f;
                        const char4    kq0     = *reinterpret_cast<const char4*>(pk_base + tok0 * kHeadDim + d4);
                        const char4    kq1     = *reinterpret_cast<const char4*>(pk_base + (tok0 + 1u) * kHeadDim + d4);
                        const float    sk0     = __shfl(sk_lane, static_cast<int>(k_blk_idx), 32);
                        const float    sk1     = __shfl(sk_lane, static_cast<int>(knb + k_blk_idx), 32);
                        const float    svf0    = __shfl(sv_lane, static_cast<int>(v_blk_idx), 32);
                        const float    svf1    = __shfl(sv_lane, static_cast<int>(4u + v_blk_idx), 32);

                        float4 v40, v41;
                        if constexpr (KV_MODE == 1u) {
                            const uchar2 vp0 = *reinterpret_cast<const uchar2*>(pv_base + tok0 * 64u + lane * 2u);
                            const uchar2 vp1 = *reinterpret_cast<const uchar2*>(pv_base + (tok0 + 1u) * 64u + lane * 2u);
                            v40 = make_float4(static_cast<float>(static_cast<int>(vp0.x & 15u) - 8) * svf0,
                                              static_cast<float>(static_cast<int>(vp0.x >> 4u) - 8) * svf0,
                                              static_cast<float>(static_cast<int>(vp0.y & 15u) - 8) * svf0,
                                              static_cast<float>(static_cast<int>(vp0.y >> 4u) - 8) * svf0);
                            v41 = make_float4(static_cast<float>(static_cast<int>(vp1.x & 15u) - 8) * svf1,
                                              static_cast<float>(static_cast<int>(vp1.x >> 4u) - 8) * svf1,
                                              static_cast<float>(static_cast<int>(vp1.y & 15u) - 8) * svf1,
                                              static_cast<float>(static_cast<int>(vp1.y >> 4u) - 8) * svf1);
                        } else {
                            const int8_t* pv8 = reinterpret_cast<const int8_t*>(pv_base);
                            const char4   vq0 = *reinterpret_cast<const char4*>(pv8 + tok0 * kHeadDim + d4);
                            const char4   vq1 = *reinterpret_cast<const char4*>(pv8 + (tok0 + 1u) * kHeadDim + d4);
                            v40 = make_float4(static_cast<float>(vq0.x) * svf0, static_cast<float>(vq0.y) * svf0,
                                              static_cast<float>(vq0.z) * svf0, static_cast<float>(vq0.w) * svf0);
                            v41 = make_float4(static_cast<float>(vq1.x) * svf1, static_cast<float>(vq1.y) * svf1,
                                              static_cast<float>(vq1.z) * svf1, static_cast<float>(vq1.w) * svf1);
                        }
                        s_kv_k[tk0 * 32u + lane]        = make_float4(static_cast<float>(kq0.x) * sk0, static_cast<float>(kq0.y) * sk0,
                                                                      static_cast<float>(kq0.z) * sk0, static_cast<float>(kq0.w) * sk0);
                        s_kv_v[tk0 * 32u + lane]        = v40;
                        s_kv_k[(tk0 + 1u) * 32u + lane] = make_float4(static_cast<float>(kq1.x) * sk1, static_cast<float>(kq1.y) * sk1,
                                                                      static_cast<float>(kq1.z) * sk1, static_cast<float>(kq1.w) * sk1);
                        s_kv_v[(tk0 + 1u) * 32u + lane] = v41;
                    } else if (tk0 < n_tk) {
                        const uint32_t tok0    = base_tok + tk0;
                        const float    sk_lane = (lane < knb) ? __half2float(sk_base[tok0 * knb + lane]) : 0.0f;
                        const float    sv_lane = (lane < 4u)  ? __half2float(sv_base[tok0 * 4u  + lane]) : 0.0f;
                        const char4    kq0     = *reinterpret_cast<const char4*>(pk_base + tok0 * kHeadDim + d4);
                        const float    sk0     = __shfl(sk_lane, static_cast<int>(k_blk_idx), 32);
                        const float    svf0    = __shfl(sv_lane, static_cast<int>(v_blk_idx), 32);
                        float4 v40;
                        if constexpr (KV_MODE == 1u) {
                            const uchar2 vp0 = *reinterpret_cast<const uchar2*>(pv_base + tok0 * 64u + lane * 2u);
                            v40 = make_float4(static_cast<float>(static_cast<int>(vp0.x & 15u) - 8) * svf0,
                                              static_cast<float>(static_cast<int>(vp0.x >> 4u) - 8) * svf0,
                                              static_cast<float>(static_cast<int>(vp0.y & 15u) - 8) * svf0,
                                              static_cast<float>(static_cast<int>(vp0.y >> 4u) - 8) * svf0);
                        } else {
                            const char4 vq0 = *reinterpret_cast<const char4*>(
                                reinterpret_cast<const int8_t*>(pv_base) + tok0 * kHeadDim + d4);
                            v40 = make_float4(static_cast<float>(vq0.x) * svf0, static_cast<float>(vq0.y) * svf0,
                                              static_cast<float>(vq0.z) * svf0, static_cast<float>(vq0.w) * svf0);
                        }
                        s_kv_k[tk0 * 32u + lane] = make_float4(static_cast<float>(kq0.x) * sk0, static_cast<float>(kq0.y) * sk0,
                                                               static_cast<float>(kq0.z) * sk0, static_cast<float>(kq0.w) * sk0);
                        s_kv_v[tk0 * 32u + lane] = v40;
                    }
                }
                lds_barrier();

                if (work_r && sp_lo_r < t_hi && sp_end_r > j_tile) {
                    const uint32_t tk_lo  = (sp_lo_r > j_tile) ? (sp_lo_r - j_tile) : 0u;
                    const uint32_t tk_hi  = min(t_hi, sp_end_r) - j_tile;
                    const bool     no_rel = (pos_r >= kRelExtent) && ((j_tile + tk_hi) <= (pos_r - kRelExtent + 1u));
                    if (no_rel) {
                        for (uint32_t tk = tk_lo; tk < tk_hi; ++tk) {
                            const float4 k4 = s_kv_k[tk * 32u + lane];
                            const float4 v4 = s_kv_v[tk * 32u + lane];
                            decode_step_f4(q_reg, k4, v4, 0.0f, false, m_sg, l_sg, o_sg);
                            flush_if_boundary(j_tile + tk);
                        }
                    } else {
                        for (uint32_t tk = tk_lo; tk < tk_hi; ++tk) {
                            const uint32_t j_key = j_tile + tk;
                            const float4   k4    = s_kv_k[tk * 32u + lane];
                            const float4   v4    = s_kv_v[tk * 32u + lane];
                            const uint32_t dist  = pos_r - j_key;
                            const bool     hr    = (dist < kRelExtent);
                            const float    rb    = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                            decode_step_f4(q_reg, k4, v4, rb, hr, m_sg, l_sg, o_sg);
                            flush_if_boundary(j_key);
                        }
                    }
                }
                lds_barrier();
                if constexpr (!IS_FULL) {
                    ring_slot += (t_hi - j_tile);
                    if (ring_slot >= sv.ring_cap) ring_slot -= sv.ring_cap;
                }
                j_tile = t_hi;
            } else if ((j_tile >= pos0) ||
                       (sv.has_hot && j_tile < 4u && j_tile < pos0) ||
                       (sv.has_hot && j_tile >= hot_all_lo && j_tile < pos0)) {
                // Case 2: Pure Hot-BF16 or Candidate-BF16 cooperative tile (uses q_raw!)
                uint32_t t_hi = min(u_hi, j_tile + kBK);
                if (j_tile < pos0) {
                    t_hi = min(t_hi, pos0);
                    if (j_tile < 4u) t_hi = min(t_hi, 4u);
                }
                const uint32_t n_tk = t_hi - j_tile;
                #pragma unroll
                for (uint32_t kk = 0u; kk < kKpw; ++kk) {
                    const uint32_t tk = wave * kKpw + kk;
                    if (tk < n_tk) {
                        const uint32_t j_pos = j_tile + tk;
                        if (j_pos >= pos0) {
                            const uint32_t cand_row = slot_row_base + (j_pos - pos0);
                            const uint64_t off      = (static_cast<uint64_t>(cand_row) * kNumKVHeads + kvh) * kHeadDim + d4;
                            s_kv_k[tk * 32u + lane] = ld_bf4_u2(sv.scratch_k_proc + off);
                            s_kv_v[tk * 32u + lane] = ld_bf4_u2(sv.scratch_v_proc + off);
                        } else {
                            const uint32_t slot = (j_pos < 4u) ? j_pos : (4u + (j_pos & 63u));
                            s_kv_k[tk * 32u + lane] = ld_bf4_u2(sv.kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, kNumKVHeads, kHeadDim) + d4);
                            s_kv_v[tk * 32u + lane] = ld_bf4_u2(sv.kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, kNumKVHeads, kHeadDim) + d4);
                        }
                    }
                }
                lds_barrier();

                if (work_r && sp_lo_r < t_hi && sp_end_r > j_tile) {
                    const float4   qr    = use_wht_cold ? load_q_raw() : q_reg;
                    const uint32_t tk_lo = (sp_lo_r > j_tile) ? (sp_lo_r - j_tile) : 0u;
                    const uint32_t tk_hi = min(t_hi, sp_end_r) - j_tile;
                    for (uint32_t tk = tk_lo; tk < tk_hi; ++tk) {
                        const uint32_t j_key = j_tile + tk;
                        const float4   k4    = s_kv_k[tk * 32u + lane];
                        const float4   v4    = s_kv_v[tk * 32u + lane];
                        const uint32_t dist  = pos_r - j_key;
                        const bool     hr    = (dist < kRelExtent);
                        const float    rb    = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                        decode_step_f4(qr, k4, v4, rb, hr, m_sg, l_sg, o_sg);
                        flush_if_boundary(j_key);
                    }
                }
                lds_barrier();
                if constexpr (!IS_FULL) {
                    ring_slot += (t_hi - j_tile);
                    while (ring_slot >= sv.ring_cap) ring_slot -= sv.ring_cap;
                }
                j_tile = t_hi;
            } else {
                // Case 3 (<= 3 hot/cold boundary keys or non-256 page_tokens fallback): exact per-wave load!
                uint32_t t_hi = min(u_hi, j_tile + 4u);
                const uint32_t next_hot = min(hot_all_lo, pos0);
                if (sv.has_hot && j_tile < next_hot) t_hi = min(t_hi, next_hot);
                if (work_r && sp_lo_r < t_hi && sp_end_r > j_tile) {
                    const uint32_t lo_w = max(j_tile, sp_lo_r);
                    const uint32_t hi_w = min(t_hi, sp_end_r);
                    for (uint32_t j_key = lo_w; j_key < hi_w; ++j_key) {
                        float4 k4, v4;
                        bool   is_w = false;
                        load_committed_kv(j_key, kvh, lane, pos_r,
                                          IS_FULL, sv.has_hot, sv.kv_dtype,
                                          kNumKVHeads, kHeadDim, sv.ring_cap, sv.page_tokens,
                                          static_cast<const uint16_t*>(sv.kv_cache_k),
                                          static_cast<const uint16_t*>(sv.kv_cache_v),
                                          sv.kv_scales_k, sv.kv_scales_v, sv.kv_hot_bf16, sv.page_table,
                                          k4, v4, is_w);
                        step_wave_key_raw(j_key, k4, v4, is_w);
                    }
                }
                if constexpr (!IS_FULL) {
                    ring_slot += (t_hi - j_tile);
                    while (ring_slot >= sv.ring_cap) ring_slot -= sv.ring_cap;
                }
                j_tile = t_hi;
            }
        }
    }

    // Final write / single-split fused sink + sigmoid(gate): each wave writes its own `(ri, g)` head!
    if (active_r) {
        const float  m_acc = multi_grp ? m_all : m_grp;
        const float  l_acc = multi_grp ? l_all : l_grp;
        const float4 a_acc = multi_grp ? a_all : a_grp;
        if (sv.num_splits == 1u) {
            const float sink_s = bf16_to_f32(sv.sink[static_cast<uint64_t>(ridx) * kNumQHeads + h]) * kLog2E;
            float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (l_acc > 0.0f) {
                const float m_fin = fmaxf(m_acc, sink_s);
                const float s_kv  = exp2f(m_acc - m_fin);
                const float s_snk = exp2f(sink_s - m_fin);
                const float denom = l_acc * s_kv + s_snk;
                const float inv   = s_kv / denom;
                o4 = make_float4(a_acc.x * inv, a_acc.y * inv, a_acc.z * inv, a_acc.w * inv);
            }
            const uint64_t out_off = (static_cast<uint64_t>(ridx) * kNumQHeads + h) * kHeadDim + d4;
            const float4   g4      = ld_bf4_u2(sv.gate + out_off);
            const float4   gated   = make_float4(o4.x * sigmoid_f32(g4.x), o4.y * sigmoid_f32(g4.y),
                                                 o4.z * sigmoid_f32(g4.z), o4.w * sigmoid_f32(g4.w));
            st_bf4_u2(sv.out_gated + out_off, gated);
        } else {
            const uint64_t out_ml_idx = (static_cast<uint64_t>(ridx) * kNumQHeads + h) * sv.num_splits + sp;
            if (lane == 0u) sv.scratch_ml[out_ml_idx] = make_float2(m_acc, l_acc);
            *reinterpret_cast<float4*>(sv.scratch_acc + out_ml_idx * kHeadDim + d4) = a_acc;
        }
    }
}

// Grid: (ceil(R / RB), Hk=8, num_splits), Block: (32 * 3 * RB, 1, 1)
template <bool IS_FULL, uint32_t KV_MODE, uint32_t RB>
__global__ __launch_bounds__(32 * kGqaRatio * RB, (RB == 4u) ? 2 : 4)
void k_attn_decode_exact_s1_shared(AttnDecodeLaunchArgs a) {
    const uint32_t r_base = blockIdx.x * RB;
    const uint32_t kvh    = blockIdx.y;
    const uint32_t sp     = blockIdx.z;
    if (kvh >= kNumKVHeads || sp >= a.num_splits || r_base >= a.num_rows) return;
    const uint32_t      r_cnt = min(RB, a.num_rows - r_base);
    const DecodePosInfo pi0   = resolve_pos(a, r_base);

    SharedSlotView sv{};
    sv.kv_cache_k     = a.kv_cache_k;
    sv.kv_cache_v     = a.kv_cache_v;
    sv.kv_scales_k    = static_cast<const __half*>(a.kv_scales_k);
    sv.kv_scales_v    = static_cast<const __half*>(a.kv_scales_v);
    sv.kv_hot_bf16    = static_cast<const uint16_t*>(a.kv_hot_bf16);
    sv.page_table     = static_cast<const int32_t*>(a.page_table);
    sv.scratch_q      = static_cast<const uint16_t*>(a.scratch_q);
    sv.scratch_qwht   = static_cast<const float*>(a.scratch_qwht);
    sv.scratch_k_proc = static_cast<const uint16_t*>(a.scratch_k_proc);
    sv.scratch_v_proc = static_cast<const uint16_t*>(a.scratch_v_proc);
    sv.scratch_rel    = static_cast<const uint16_t*>(a.scratch_rel);
    sv.sink           = static_cast<const uint16_t*>(a.sink);
    sv.gate           = static_cast<const uint16_t*>(a.gate);
    sv.out_gated      = static_cast<uint16_t*>(a.out_gated);
    sv.scratch_ml     = static_cast<float2*>(a.scratch_ml);
    sv.scratch_acc    = static_cast<float*>(a.scratch_acc);
    sv.ring_cap       = a.ring_capacity;
    sv.page_tokens    = a.page_tokens;
    sv.kv_dtype       = a.kv_dtype;
    sv.num_splits     = a.num_splits;
    sv.has_hot        = a.has_hot_bf16 && (a.kv_hot_bf16 != nullptr);

    decode_exact_shared_gqa_core<IS_FULL, KV_MODE, RB>(sv, kvh, sp, pi0.pos0, 0u, r_base, r_cnt);
}

// ============================================================================
// 2b. Fast KV-Sharing GQA-3 Split-K (`exact_rows = false`, shares each [16, 128]
//     KV tile ONCE across all 3 * R queries of a KV head, 0 B private scratch!)
// Grid: (Hk=8, num_splits, 1), Block: (128, 1, 1) (4 waves)
// ============================================================================
__global__ void k_attn_decode_gqa_splitk(AttnDecodeLaunchArgs a) {
    const uint32_t kvh  = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (kvh >= kNumKVHeads || sp >= a.num_splits) return;

    const uint32_t R    = a.num_rows;
    const uint32_t Q_M  = kGqaRatio * R; // <= 48
    const float    q_sc = kInvSqrt128 * kLog2E;

    const DecodePosInfo p0_info = resolve_pos(a, 0u);
    const uint32_t pos0 = p0_info.pos0;

    uint32_t k_min = pos0;
    for (uint32_t r = 0u; r < R; ++r) {
        const DecodePosInfo pr = resolve_pos(a, r);
        const uint32_t lor = (a.is_full_visit || pr.pos_r + 1u <= kSlidingWindow)
                               ? 0u : (pr.pos_r + 1u - kSlidingWindow);
        k_min = min(k_min, lor);
    }
    const uint32_t n_comm = (pos0 > k_min) ? (pos0 - k_min) : 0u;
    const uint32_t per_sp = (n_comm == 0u) ? 0u : (((n_comm + a.num_splits - 1u) / a.num_splits + 15u) & ~15u);
    const uint32_t sp_lo  = k_min + sp * per_sp;
    const uint32_t sp_hi  = min(pos0, sp_lo + per_sp);

    float2* split_ml = static_cast<float2*>(a.scratch_ml);
    float*  split_ac = static_cast<float*>(a.scratch_acc);

    // Fast early exit on empty non-zero splits!
    if (sp > 0u && sp_lo >= sp_hi) {
        for (uint32_t idx = tid; idx < Q_M; idx += 128u) {
            const uint32_t r      = idx / kGqaRatio;
            const uint32_t h      = kvh * kGqaRatio + (idx % kGqaRatio);
            const uint64_t idx_ml = (static_cast<uint64_t>(r) * kNumQHeads + h) * a.num_splits + sp;
            split_ml[idx_ml] = make_float2(-INFINITY, 0.0f);
        }
        return;
    }

    __shared__ float    s_tile[16][132];
    __shared__ float    s_scores[16][16]; // 1 KB LDS: eliminates 256 B private scratch spill!
    __shared__ uint32_t s_pos[16];
    __shared__ uint32_t s_wht[16];

    const uint16_t* rel_all = static_cast<const uint16_t*>(a.scratch_rel);

    for (uint32_t q_chunk = 0u; q_chunk < Q_M; q_chunk += 16u) {
        uint32_t q_idx[4];
        uint32_t q_pos[4];
        uint32_t q_lo[4];
        uint32_t q_mask[4];
        bool     q_live[4];
        float4   q_raw[4];
        float4   q_wht_v[4];
        float    m_st[4];
        float    l_st[4];
        float4   a_st[4];

        #pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            const uint32_t idx = q_chunk + wave + 4u * m;
            q_idx[m]  = idx;
            q_live[m] = (idx < Q_M) && (idx < q_chunk + 16u);
            if (q_live[m]) {
                const uint32_t      r  = idx / kGqaRatio;
                const uint32_t      g  = idx % kGqaRatio;
                const uint32_t      h  = kvh * kGqaRatio + g;
                const DecodePosInfo pi = resolve_pos(a, r);
                q_pos[m]  = pi.pos_r;
                q_mask[m] = pi.amask_r;
                q_lo[m]   = (a.is_full_visit || pi.pos_r + 1u <= kSlidingWindow)
                              ? 0u : (pi.pos_r + 1u - kSlidingWindow);
                const uint64_t qoff = (static_cast<uint64_t>(r) * kNumQHeads + h) * kHeadDim + lane * 4u;
                const float4   qr0  = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_q) + qoff);
                q_raw[m]   = make_float4(qr0.x * q_sc, qr0.y * q_sc, qr0.z * q_sc, qr0.w * q_sc);
                if (kv_uses_wht(a.kv_dtype) && a.scratch_qwht != nullptr) {
                    const float4 qw0 = *reinterpret_cast<const float4*>(static_cast<const float*>(a.scratch_qwht) + qoff);
                    q_wht_v[m] = make_float4(qw0.x * q_sc, qw0.y * q_sc, qw0.z * q_sc, qw0.w * q_sc);
                } else {
                    q_wht_v[m] = q_raw[m];
                }
            } else {
                q_pos[m] = 0u; q_mask[m] = 0u; q_lo[m] = 0u;
                q_raw[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                q_wht_v[m] = q_raw[m];
            }
            m_st[m] = -INFINITY;
            l_st[m] = 0.0f;
            a_st[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        // Phase A: Committed prefix [sp_lo .. sp_hi) in tiles of BK = 16
        for (uint32_t base = sp_lo; base < sp_hi; base += 16u) {
            const uint32_t n_valid = min(16u, sp_hi - base);
            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t tk = wave + 4u * step;
                if (tk < n_valid) {
                    const uint32_t kpos = base + tk;
                    float4 k4, v4_unused;
                    bool   is_w = false;
                    load_committed_kv(kpos, kvh, lane, pos0,
                                      a.is_full_visit, a.has_hot_bf16, a.kv_dtype,
                                      kNumKVHeads, kHeadDim, a.ring_capacity, a.page_tokens,
                                      static_cast<const uint16_t*>(a.kv_cache_k),
                                      static_cast<const uint16_t*>(a.kv_cache_v),
                                      static_cast<const __half*>(a.kv_scales_k),
                                      static_cast<const __half*>(a.kv_scales_v),
                                      static_cast<const uint16_t*>(a.kv_hot_bf16),
                                      static_cast<const int32_t*>(a.page_table),
                                      k4, v4_unused, is_w);
                    *reinterpret_cast<float4*>(&s_tile[tk][lane * 4u]) = k4;
                    if (lane == 0u) {
                        s_pos[tk] = kpos;
                        s_wht[tk] = is_w ? 1u : 0u;
                    }
                }
            }
            lds_barrier();

            for (uint32_t tk = 0u; tk < n_valid; ++tk) {
                const float4   k4    = *reinterpret_cast<const float4*>(&s_tile[tk][lane * 4u]);
                const bool     use_w = (s_wht[tk] != 0u);
                const uint32_t kpos  = s_pos[tk];
                #pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    const uint32_t qslot = wave + 4u * m;
                    if (!q_live[m]) {
                        if (lane == 0u) s_scores[qslot][tk] = -INFINITY;
                        continue;
                    }
                    const float4 q4 = use_w ? q_wht_v[m] : q_raw[m];
                    float sc = wave_sum_f32(dot4_f32(q4, k4));
                    if (lane == 0u) {
                        if (kpos >= q_lo[m] && kpos <= q_pos[m]) {
                            const uint32_t dist = q_pos[m] - kpos;
                            if (dist < kRelExtent) {
                                const uint32_t r = q_idx[m] / kGqaRatio;
                                const uint32_t h = kvh * kGqaRatio + (q_idx[m] % kGqaRatio);
                                sc += bf16_to_f32(rel_all[(static_cast<uint64_t>(r) * kNumQHeads + h) * kRelExtent + dist]) * kLog2E;
                            }
                            s_scores[qslot][tk] = sc;
                        } else {
                            s_scores[qslot][tk] = -INFINITY;
                        }
                    }
                }
            }
            lds_barrier();

            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t tk = wave + 4u * step;
                if (tk < n_valid) {
                    const uint32_t kpos = base + tk;
                    float4 k4_unused, v4;
                    bool   is_w = false;
                    load_committed_kv(kpos, kvh, lane, pos0,
                                      a.is_full_visit, a.has_hot_bf16, a.kv_dtype,
                                      kNumKVHeads, kHeadDim, a.ring_capacity, a.page_tokens,
                                      static_cast<const uint16_t*>(a.kv_cache_k),
                                      static_cast<const uint16_t*>(a.kv_cache_v),
                                      static_cast<const __half*>(a.kv_scales_k),
                                      static_cast<const __half*>(a.kv_scales_v),
                                      static_cast<const uint16_t*>(a.kv_hot_bf16),
                                      static_cast<const int32_t*>(a.page_table),
                                      k4_unused, v4, is_w);
                    *reinterpret_cast<float4*>(&s_tile[tk][lane * 4u]) = v4;
                }
            }
            lds_barrier();

            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                if (!q_live[m]) continue;
                const uint32_t qslot = wave + 4u * m;
                float mx = -INFINITY;
                for (uint32_t tk = 0u; tk < n_valid; ++tk) mx = fmaxf(mx, s_scores[qslot][tk]);
                if (mx == -INFINITY) continue;
                const float mn  = fmaxf(m_st[m], mx);
                const float fac = (m_st[m] == -INFINITY) ? 0.0f : exp2f(m_st[m] - mn);
                l_st[m] *= fac;
                a_st[m].x *= fac; a_st[m].y *= fac; a_st[m].z *= fac; a_st[m].w *= fac;
                m_st[m] = mn;
                for (uint32_t tk = 0u; tk < n_valid; ++tk) {
                    const float sc = s_scores[qslot][tk];
                    if (sc == -INFINITY) continue;
                    const float  w  = exp2f(sc - mn);
                    const float4 v4 = *reinterpret_cast<const float4*>(&s_tile[tk][lane * 4u]);
                    l_st[m] += w;
                    a_st[m].x = fmaf(w, v4.x, a_st[m].x);
                    a_st[m].y = fmaf(w, v4.y, a_st[m].y);
                    a_st[m].z = fmaf(w, v4.z, a_st[m].z);
                    a_st[m].w = fmaf(w, v4.w, a_st[m].w);
                }
            }
            lds_barrier();
        }

        // Phase B: Split 0 processes candidate rows [0..R-1] directly from k_proc / v_proc
        if (sp == 0u && R > 0u) {
            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t cj = wave + 4u * step;
                if (cj < R) {
                    const float4 k4 = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_k_proc) +
                                                (static_cast<uint64_t>(cj) * kNumKVHeads + kvh) * kHeadDim + lane * 4u);
                    *reinterpret_cast<float4*>(&s_tile[cj][lane * 4u]) = k4;
                    if (lane == 0u) s_pos[cj] = resolve_pos(a, cj).pos_r;
                }
            }
            lds_barrier();

            for (uint32_t cj = 0u; cj < R; ++cj) {
                const float4   k4   = *reinterpret_cast<const float4*>(&s_tile[cj][lane * 4u]);
                const uint32_t kpos = s_pos[cj];
                #pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    const uint32_t qslot = wave + 4u * m;
                    if (!q_live[m]) {
                        if (lane == 0u) s_scores[qslot][cj] = -INFINITY;
                        continue;
                    }
                    float sc = wave_sum_f32(dot4_f32(q_raw[m], k4));
                    if (lane == 0u) {
                        const bool is_anc = ((q_mask[m] >> cj) & 1u) != 0u;
                        if (is_anc && kpos >= q_lo[m] && kpos <= q_pos[m]) {
                            const uint32_t dist = q_pos[m] - kpos;
                            if (dist < kRelExtent) {
                                const uint32_t r = q_idx[m] / kGqaRatio;
                                const uint32_t h = kvh * kGqaRatio + (q_idx[m] % kGqaRatio);
                                sc += bf16_to_f32(rel_all[(static_cast<uint64_t>(r) * kNumQHeads + h) * kRelExtent + dist]) * kLog2E;
                            }
                            s_scores[qslot][cj] = sc;
                        } else {
                            s_scores[qslot][cj] = -INFINITY;
                        }
                    }
                }
            }
            lds_barrier();

            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t cj = wave + 4u * step;
                if (cj < R) {
                    const float4 v4 = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_v_proc) +
                                                (static_cast<uint64_t>(cj) * kNumKVHeads + kvh) * kHeadDim + lane * 4u);
                    *reinterpret_cast<float4*>(&s_tile[cj][lane * 4u]) = v4;
                }
            }
            lds_barrier();

            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                if (!q_live[m]) continue;
                const uint32_t qslot = wave + 4u * m;
                float mx = -INFINITY;
                for (uint32_t cj = 0u; cj < R; ++cj) mx = fmaxf(mx, s_scores[qslot][cj]);
                if (mx == -INFINITY) continue;
                const float mn  = fmaxf(m_st[m], mx);
                const float fac = (m_st[m] == -INFINITY) ? 0.0f : exp2f(m_st[m] - mn);
                l_st[m] *= fac;
                a_st[m].x *= fac; a_st[m].y *= fac; a_st[m].z *= fac; a_st[m].w *= fac;
                m_st[m] = mn;
                for (uint32_t cj = 0u; cj < R; ++cj) {
                    const float sc = s_scores[qslot][cj];
                    if (sc == -INFINITY) continue;
                    const float  w  = exp2f(sc - mn);
                    const float4 v4 = *reinterpret_cast<const float4*>(&s_tile[cj][lane * 4u]);
                    l_st[m] += w;
                    a_st[m].x = fmaf(w, v4.x, a_st[m].x);
                    a_st[m].y = fmaf(w, v4.y, a_st[m].y);
                    a_st[m].z = fmaf(w, v4.z, a_st[m].z);
                    a_st[m].w = fmaf(w, v4.w, a_st[m].w);
                }
            }
            lds_barrier();
        }

        #pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            if (!q_live[m]) continue;
            const uint32_t r      = q_idx[m] / kGqaRatio;
            const uint32_t h      = kvh * kGqaRatio + (q_idx[m] % kGqaRatio);
            const uint64_t idx_ml = (static_cast<uint64_t>(r) * kNumQHeads + h) * a.num_splits + sp;
            if (lane == 0u) split_ml[idx_ml] = make_float2(m_st[m], l_st[m]);
            *reinterpret_cast<float4*>(split_ac + idx_ml * kHeadDim + lane * 4u) = a_st[m];
        }
    }
}

// ============================================================================
// 3. Ascending Split Combine + Exact Per-Query Sink + Fused Sigmoid Output Gate
// Grid: (H=24, R, 1), Block: (32, 1, 1)
// ============================================================================
__global__ void k_attn_decode_combine(AttnDecodeLaunchArgs a) {
    const uint32_t h    = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (h >= kNumQHeads || r >= a.num_rows) return;

    uint32_t num_sp = a.num_splits;
    if (a.exact_rows) {
        const DecodePosInfo pi = resolve_pos(a, r);
        const uint32_t lo      = (a.is_full_visit || pi.pos_r + 1u <= kSlidingWindow)
                                   ? 0u : (pi.pos_r + 1u - kSlidingWindow);
        const uint32_t n_vis     = pi.pos_r - lo + 1u;
        const uint32_t sp_stride = decode_exact_split_stride(n_vis);
        num_sp = min(a.num_splits, (n_vis + sp_stride - 1u) / sp_stride);
    }

    const float2*  split_ml  = static_cast<const float2*>(a.scratch_ml);
    const float*   split_acc = static_cast<const float*>(a.scratch_acc);
    const uint64_t base_ml   = (static_cast<uint64_t>(r) * kNumQHeads + h) * a.num_splits;
    const uint32_t d4        = lane * 4u;

    float  m_tot = -INFINITY;
    float  l_tot = 0.0f;
    float4 a_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (num_sp == 1u) {
        const float2 ml = split_ml[base_ml];
        if (ml.y > 0.0f) {
            m_tot = ml.x;
            l_tot = ml.y;
            a_tot = *reinterpret_cast<const float4*>(split_acc + base_ml * kHeadDim + d4);
        }
    } else {
        // Strictly ascending split order 0 .. num_sp-1 for 0-bit-diff rows_exact!
        for (uint32_t sp = 0u; sp < num_sp; ++sp) {
            const float2 ml = split_ml[base_ml + sp];
            if (ml.y <= 0.0f) continue;
            const float4 as4 = *reinterpret_cast<const float4*>(split_acc + (base_ml + sp) * kHeadDim + d4);
            if (l_tot <= 0.0f) {
                m_tot = ml.x;
                l_tot = ml.y;
                a_tot = as4;
            } else {
                const float mn = fmaxf(m_tot, ml.x);
                const float fa = exp2f(m_tot - mn);
                const float fb = exp2f(ml.x - mn);
                l_tot   = l_tot * fa + ml.y * fb;
                a_tot.x = a_tot.x * fa + as4.x * fb;
                a_tot.y = a_tot.y * fa + as4.y * fb;
                a_tot.z = a_tot.z * fa + as4.z * fb;
                a_tot.w = a_tot.w * fa + as4.w * fb;
                m_tot   = mn;
            }
        }
    }

    // Exact per-query sink integration
    const float sink_s = bf16_to_f32(static_cast<const uint16_t*>(a.sink)[static_cast<uint64_t>(r) * kNumQHeads + h]) * kLog2E;
    float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (l_tot > 0.0f) {
        const float m_fin = fmaxf(m_tot, sink_s);
        const float s_kv  = exp2f(m_tot - m_fin);
        const float s_snk = exp2f(sink_s - m_fin);
        const float denom = l_tot * s_kv + s_snk;
        const float inv   = s_kv / denom;
        o4 = make_float4(a_tot.x * inv, a_tot.y * inv, a_tot.z * inv, a_tot.w * inv);
    }

    // Fused sigmoid output gate: bf16(o * sigmoid(gate))
    const uint64_t out_off = (static_cast<uint64_t>(r) * kNumQHeads + h) * kHeadDim + d4;
    const float4   g4      = ld_bf4_u2(static_cast<const uint16_t*>(a.gate) + out_off);
    const float4   gated   = make_float4(o4.x * sigmoid_f32(g4.x), o4.y * sigmoid_f32(g4.y),
                                         o4.z * sigmoid_f32(g4.z), o4.w * sigmoid_f32(g4.w));
    st_bf4_u2(static_cast<uint16_t*>(a.out_gated) + out_off, gated);
}

// ============================================================================
// 4. Batched Multi-Slot Decode Attention (`B = 1..16` independent slots,
//    `grid.z = B`, heterogeneous `pos[b]`, 100% 0-bit-diff vs sequential R=1!)
// ============================================================================
__device__ __forceinline__ BatchSlotDescDev get_batch_slot(const AttnDecodeBatchLaunchArgs& a, uint32_t b) {
    if (a.slots_dev != nullptr) {
        return static_cast<const BatchSlotDescDev*>(a.slots_dev)[b];
    }
    return a.inline_slots[b];
}


// Grid: (H=24, R_s, B), Block: (128, 1, 1) — 4-wave overlapped multi-row batched prologue!
// Supports `rows_per_slot = R_s (1..16)` & `open_verify = true` with zero ring/hot hazards:
// row `row_idx = b * R_s + r` at `pos_r = sd.pos + r` reads lags `l <= r` from `k_raw/v_raw`
// and lags `l > r` from `conv_ring`, writes KV/hot/ring safely into `[sd.pos .. sd.pos + R_s)`!
__global__ __launch_bounds__(128, 4) void k_attn_decode_batch_prologue(AttnDecodeBatchLaunchArgs a) {
    const uint32_t h    = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t b    = blockIdx.z;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u; // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t R_s  = (a.rows_per_slot > 0u) ? a.rows_per_slot : 1u;
    if (h >= kNumQHeads || r >= R_s || b >= a.batch_size) return;

    const BatchSlotDescDev sd      = get_batch_slot(a, b);
    const uint32_t         pos     = sd.pos + r;
    const uint32_t         row_idx = b * R_s + r;
    const uint32_t         d4      = lane * 4u;

    __shared__ float s_r[16];

    // Wave 1 (h < Hk = 8): CONV_PRE + K/V clip/norm + WHT(K) + coalesced quant_store + hot/ring write
    if (wave == 1u && h < kNumKVHeads) {
        const uint32_t  kvh      = h;
        const uint32_t  kv_c     = kKVDim;
        const uint32_t  kvh_of   = kvh * kHeadDim + d4;
        const float     cscale   = a.is_full_visit ? kInvSqrt9 : kInvSqrt5;

        const uint16_t* k_raw_p  = static_cast<const uint16_t*>(a.k_raw);
        const uint16_t* v_raw_p  = static_cast<const uint16_t*>(a.v_raw);
        const uint16_t* k_w_p    = static_cast<const uint16_t*>(a.k_sconv_w);
        const uint16_t* v_w_p    = static_cast<const uint16_t*>(a.v_sconv_w);
        uint16_t*       ring_k_p = reinterpret_cast<uint16_t*>(sd.conv_k_ptr);
        uint16_t*       ring_v_p = reinterpret_cast<uint16_t*>(sd.conv_v_ptr);

        float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (a.is_full_visit && a.k_taps != nullptr && a.v_taps != nullptr) {
            const uint16_t* kt_p = static_cast<const uint16_t*>(a.k_taps);
            const uint16_t* vt_p = static_cast<const uint16_t*>(a.v_taps);
            const uint64_t  toff = (static_cast<uint64_t>(row_idx) * kNumKVHeads + kvh) * kSConvKernel;
            #pragma unroll
            for (uint32_t l = 0u; l < kSConvKernel; ++l) {
                dt_k[l] = bf16_to_f32(kt_p[toff + l]);
                dt_v[l] = bf16_to_f32(vt_p[toff + l]);
            }
        }

        const float4 xk_cur = ld_bf4_u2(k_raw_p + static_cast<uint64_t>(row_idx) * kv_c + kvh_of);
        const float4 xv_cur = ld_bf4_u2(v_raw_p + static_cast<uint64_t>(row_idx) * kv_c + kvh_of);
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
                } else if (l <= r) {
                    xk = ld_bf4_u2(k_raw_p + static_cast<uint64_t>(row_idx - l) * kv_c + kvh_of);
                    xv = ld_bf4_u2(v_raw_p + static_cast<uint64_t>(row_idx - l) * kv_c + kvh_of);
                } else {
                    const uint32_t rp = static_cast<uint32_t>(src_p) % kConvRingRows;
                    xk = ld_bf4_u2(ring_k_p + static_cast<uint64_t>(rp) * kv_c + kvh_of);
                    xv = ld_bf4_u2(ring_v_p + static_cast<uint64_t>(rp) * kv_c + kvh_of);
                }
            }
            const float4 wk0 = ld_bf4_u2(k_w_p + static_cast<uint64_t>(l) * kv_c + kvh_of);
            const float4 wv0 = ld_bf4_u2(v_w_p + static_cast<uint64_t>(l) * kv_c + kvh_of);
            const float4 wk  = make_float4(wk0.x + dt_k[l], wk0.y + dt_k[l], wk0.z + dt_k[l], wk0.w + dt_k[l]);
            const float4 wv  = make_float4(wv0.x + dt_v[l], wv0.y + dt_v[l], wv0.z + dt_v[l], wv0.w + dt_v[l]);
            k_sum.x = fmaf(wk.x, xk.x, k_sum.x);
            k_sum.y = fmaf(wk.y, xk.y, k_sum.y);
            k_sum.z = fmaf(wk.z, xk.z, k_sum.z);
            k_sum.w = fmaf(wk.w, xk.w, k_sum.w);
            v_sum.x = fmaf(wv.x, xv.x, v_sum.x);
            v_sum.y = fmaf(wv.y, xv.y, v_sum.y);
            v_sum.z = fmaf(wv.z, xv.z, v_sum.z);
            v_sum.w = fmaf(wv.w, xv.w, v_sum.w);
        }

        const float4 kc = rA4_f32(make_float4(k_sum.x * cscale, k_sum.y * cscale,
                                              k_sum.z * cscale, k_sum.w * cscale));
        const float4 vc = rA4_f32(make_float4(v_sum.x * cscale, v_sum.y * cscale,
                                              v_sum.z * cscale, v_sum.w * cscale));

        const float  k_ss  = wave_sum_f32(dot4_f32(kc, kc));
        const float  k_mul = fminf(kQkL2Clip / (sqrtf(k_ss) + kSrcEps), 1.0f);
        const float4 k_fin = rA4_f32(make_float4(kc.x * k_mul, kc.y * k_mul, kc.z * k_mul, kc.w * k_mul));

        const float  v_ss  = wave_sum_f32(dot4_f32(vc, vc));
        const float  v_inv = rsqrtf(v_ss * (1.0f / static_cast<float>(kHeadDim)) + kRmsNormEps);
        const float4 v_fin = rA4_f32(make_float4(vc.x * v_inv, vc.y * v_inv, vc.z * v_inv, vc.w * v_inv));

        const uint64_t cand_off = (static_cast<uint64_t>(row_idx) * kNumKVHeads + kvh) * kHeadDim + d4;
        st_bf4_u2(static_cast<uint16_t*>(a.scratch_k_proc) + cand_off, k_fin);
        st_bf4_u2(static_cast<uint16_t*>(a.scratch_v_proc) + cand_off, v_fin);

        if (sd.swa_k_ptr != 0ULL && sd.swa_v_ptr != 0ULL) {
            const uint64_t row = kv_row_index(pos, kvh, a.is_full_visit, kNumKVHeads,
                                              sd.ring_cap, sd.page_tokens,
                                              reinterpret_cast<const int32_t*>(sd.page_table_ptr));
            if (a.kv_dtype == 0u) {
                st_bf4_u2(reinterpret_cast<uint16_t*>(sd.swa_k_ptr) + row * kHeadDim + d4, k_fin);
                st_bf4_u2(reinterpret_cast<uint16_t*>(sd.swa_v_ptr) + row * kHeadDim + d4, v_fin);
            } else {
                if (kv_uses_wht(a.kv_dtype)) {
                    const float4 kw = wht128_wave32(k_fin, lane);
                    quant_store_q8(kw, 16u, row, kHeadDim, lane,
                                   reinterpret_cast<int8_t*>(sd.swa_k_ptr),
                                   reinterpret_cast<__half*>(sd.scales_k_ptr));
                } else {
                    quant_store_q8(k_fin, 32u, row, kHeadDim, lane,
                                   reinterpret_cast<int8_t*>(sd.swa_k_ptr),
                                   reinterpret_cast<__half*>(sd.scales_k_ptr));
                }
                if (a.kv_dtype == 3u) {
                    quant_store_v_q4(v_fin, row, kHeadDim, lane,
                                     reinterpret_cast<uint8_t*>(sd.swa_v_ptr),
                                     reinterpret_cast<__half*>(sd.scales_v_ptr));
                } else {
                    quant_store_q8(v_fin, 32u, row, kHeadDim, lane,
                                   reinterpret_cast<int8_t*>(sd.swa_v_ptr),
                                   reinterpret_cast<__half*>(sd.scales_v_ptr));
                }
                if (sd.hot_ptr != 0ULL) {
                    const uint32_t slot = (pos < 4u) ? pos : (4u + (pos & 63u));
                    st_bf4_u2(reinterpret_cast<uint16_t*>(sd.hot_ptr) +
                                  hot_row_offset(slot, 0u, kvh, kNumKVHeads, kHeadDim) + d4, k_fin);
                    st_bf4_u2(reinterpret_cast<uint16_t*>(sd.hot_ptr) +
                                  hot_row_offset(slot, 1u, kvh, kNumKVHeads, kHeadDim) + d4, v_fin);
                }
            }
        }
        if (ring_k_p != nullptr && ring_v_p != nullptr) {
            const uint32_t rp = pos % kConvRingRows;
            st_bf4_u2(ring_k_p + static_cast<uint64_t>(rp) * kv_c + kvh_of, xk_cur);
            st_bf4_u2(ring_v_p + static_cast<uint64_t>(rp) * kv_c + kvh_of, xv_cur);
        }
    }

    // Wave 0: Q/R scale + L2-clip + log-pos tau(pos) + optional WHT(Q)
    if (wave == 0u) {
        const uint64_t q_off  = (static_cast<uint64_t>(row_idx) * kNumQHeads + h) * kHeadDim + d4;
        const float4   q_raw4 = ld_bf4_u2(static_cast<const uint16_t*>(a.q_raw) + q_off);
        const float4   q_sc4  = ld_bf4_u2(static_cast<const uint16_t*>(a.q_l2_scale) + h * kHeadDim + d4);
        const float4   qs4    = make_float4(q_raw4.x * q_sc4.x, q_raw4.y * q_sc4.y,
                                            q_raw4.z * q_sc4.z, q_raw4.w * q_sc4.w);
        const float    q_ss   = wave_sum_f32(dot4_f32(qs4, qs4));
        const float    q_mul  = fminf(kQkL2Clip / (sqrtf(q_ss) + kSrcEps), 1.0f);
        float4         q_fin  = rA4_f32(make_float4(qs4.x * q_mul, qs4.y * q_mul,
                                                    qs4.z * q_mul, qs4.w * q_mul));

        float r_el = 0.0f;
        if (lane < kDRel) {
            const uint64_t r_off = (static_cast<uint64_t>(row_idx) * kNumQHeads + h) * kDRel + lane;
            const float    rr    = bf16_to_f32(static_cast<const uint16_t*>(a.r_raw)[r_off]);
            const float    rs    = bf16_to_f32(static_cast<const uint16_t*>(a.rel_l2_scale)[h * kDRel + lane]);
            r_el = rr * rs;
        }
        const float r_ss  = wave_sum_f32(r_el * r_el);
        const float r_mul = fminf(kRelL2Clip / (sqrtf(r_ss) + kSrcEps), 1.0f);
        float       r_fin = rA_f32(r_el * r_mul);

        if (a.is_full_visit && pos + 1u > kLogScalingNFloor) {
            const float ratio = static_cast<float>(pos + 1u) / static_cast<float>(kLogScalingNFloor);
            const float tau   = 1.0f + kLogScalingAlpha * logf(ratio);
            q_fin = rA4_f32(make_float4(q_fin.x * tau, q_fin.y * tau, q_fin.z * tau, q_fin.w * tau));
            r_fin = rA_f32(r_fin * tau);
        }

        st_bf4_u2(static_cast<uint16_t*>(a.scratch_q) + q_off, q_fin);
        if (lane < kDRel) s_r[lane] = r_fin;

        if (kv_uses_wht(a.kv_dtype) && a.scratch_qwht != nullptr) {
            const float4 qw = wht128_wave32(q_fin, lane);
            *reinterpret_cast<float4*>(static_cast<float*>(a.scratch_qwht) + q_off) = qw;
        }
    }
    lds_barrier();

    const uint32_t  max_rel    = min(kRelExtent, pos + 1u);
    const uint16_t* rel_proj_p = static_cast<const uint16_t*>(a.rel_proj_t);
    uint16_t*       rel_dst    = static_cast<uint16_t*>(a.scratch_rel) +
                                 (static_cast<uint64_t>(row_idx) * kNumQHeads + h) * kRelExtent;
    decode_bias_pre_4wave(s_r, rel_proj_p, rel_dst, max_rel, wave, lane);
}

// Grid: (H=24, num_splits, B), Block: (128, 1, 1) — fast 24-WG/slot 4-key-unrolled batch decode (`R_s == 1`)!
// 100.000% 0-bit-diff vs sequential R=1 `k_attn_decode_exact_s1`, ~64 VGPRs, 2 KB LDS -> max GPU occupancy!
template <bool IS_FULL, uint32_t KV_MODE>
__global__ __launch_bounds__(128, 4) void k_attn_decode_batch_exact_s1(AttnDecodeBatchLaunchArgs a) {
    const uint32_t h    = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t b    = blockIdx.z;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (h >= kNumQHeads || b >= a.batch_size || sp >= a.num_splits) return;

    const BatchSlotDescDev sd  = get_batch_slot(a, b);
    const uint32_t         pos = sd.pos;
    const uint32_t         kvh = h / kGqaRatio;
    const uint32_t         d4  = lane * 4u;
    const uint32_t         lo  = (IS_FULL || pos + 1u <= kSlidingWindow) ? 0u : (pos + 1u - kSlidingWindow);
    const uint32_t         hi  = pos + 1u;

    const uint64_t out_ml_idx  = (static_cast<uint64_t>(b) * kNumQHeads + h) * a.num_splits + sp;
    const uint64_t out_acc_off = out_ml_idx * kHeadDim + d4;

    float2* split_ml  = static_cast<float2*>(a.scratch_ml);
    float*  split_acc = static_cast<float*>(a.scratch_acc);

    const uint32_t n_vis     = hi - lo;
    const uint32_t sp_stride = decode_exact_split_stride(n_vis);
    const uint32_t sp_lo     = lo + sp * sp_stride;
    if (sp_lo >= hi) {
        if (a.num_splits == 1u) {
            if (wave == 0u) {
                const uint64_t out_off = (static_cast<uint64_t>(b) * kNumQHeads + h) * kHeadDim + d4;
                st_bf4_u2(static_cast<uint16_t*>(a.out_gated) + out_off, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
            }
        } else if (tid == 0u) {
            split_ml[out_ml_idx] = make_float2(-INFINITY, 0.0f);
        }
        return;
    }
    const uint32_t sp_end = (sp + 1u == a.num_splits) ? hi : min(hi, sp_lo + sp_stride);

    const uint64_t  q_off   = (static_cast<uint64_t>(b) * kNumQHeads + h) * kHeadDim + d4;
    const float     q_sc    = kInvSqrt128 * kLog2E;
    const float4    q_raw0  = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_q) + q_off);
    const float4    q_raw_s = make_float4(q_raw0.x * q_sc, q_raw0.y * q_sc, q_raw0.z * q_sc, q_raw0.w * q_sc);
    float4          q_wht_s = q_raw_s;
    if constexpr (KV_MODE != 0u) {
        if (kv_uses_wht(a.kv_dtype) && a.scratch_qwht != nullptr) {
            const float4 qw0 = *reinterpret_cast<const float4*>(static_cast<const float*>(a.scratch_qwht) + q_off);
            q_wht_s = make_float4(qw0.x * q_sc, qw0.y * q_sc, qw0.z * q_sc, qw0.w * q_sc);
        }
    }
    const uint16_t* rel_row = static_cast<const uint16_t*>(a.scratch_rel) +
                              (static_cast<uint64_t>(b) * kNumQHeads + h) * kRelExtent;

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][kHeadDim];

    float  m_all = -INFINITY;
    float  l_all = 0.0f;
    float4 a_all = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint32_t g_lo = sp_lo; g_lo < sp_end; g_lo += sp_stride) {
        const uint32_t g_end = min(sp_end, g_lo + sp_stride);
        float  m_acc = -INFINITY;
        float  l_acc = 0.0f;
        float4 a_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (uint32_t chunk_lo = g_lo; chunk_lo < g_end; chunk_lo += 64u) {
            const uint32_t chunk_hi = min(g_end, chunk_lo + 64u);
            const uint32_t sg_lo    = chunk_lo + wave * 16u;
            const uint32_t sg_hi    = min(chunk_hi, sg_lo + 16u);

            float  m_sg = -INFINITY;
            float  l_sg = 0.0f;
            float4 o_sg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            auto step_bf16_u2 = [&](uint2 ku, uint2 vu, float rel_bias_log2, bool has_rel) {
                const float4 k4 = u2_to_bf4(ku);
                const float4 v4 = u2_to_bf4(vu);
                float score = wave_sum_f32(dot4_f32(q_raw_s, k4));
                if (has_rel) score += rel_bias_log2;
                if (score > m_sg) {
                    const float fac = (m_sg == -INFINITY) ? 0.0f : exp2f(m_sg - score);
                    l_sg *= fac;
                    o_sg.x *= fac; o_sg.y *= fac; o_sg.z *= fac; o_sg.w *= fac;
                    m_sg = score;
                }
                const float w = exp2f(score - m_sg);
                l_sg += w;
                o_sg.x = fmaf(w, v4.x, o_sg.x);
                o_sg.y = fmaf(w, v4.y, o_sg.y);
                o_sg.z = fmaf(w, v4.z, o_sg.z);
                o_sg.w = fmaf(w, v4.w, o_sg.w);
            };

            uint32_t j = sg_lo;
            if constexpr (KV_MODE == 0u) {
                if (j < sg_hi) {
                    const uint32_t comm_hi = min(sg_hi, pos);
                    if (j < comm_hi) {
                        if constexpr (!IS_FULL) {
                            const uint32_t  ring_cap = sd.ring_cap;
                            const uint16_t* kv_k_h   = reinterpret_cast<const uint16_t*>(sd.swa_k_ptr) +
                                                       static_cast<uint64_t>(kvh) * ring_cap * kHeadDim + d4;
                            const uint16_t* kv_v_h   = reinterpret_cast<const uint16_t*>(sd.swa_v_ptr) +
                                                       static_cast<uint64_t>(kvh) * ring_cap * kHeadDim + d4;
                            uint32_t slot = j % ring_cap;
                            while (j + 4u <= comm_hi && slot + 4u <= ring_cap) {
                                const uint64_t off0 = static_cast<uint64_t>(slot) * kHeadDim;
                                const uint2 k0u = *reinterpret_cast<const uint2*>(kv_k_h + off0);
                                const uint2 v0u = *reinterpret_cast<const uint2*>(kv_v_h + off0);
                                const uint2 k1u = *reinterpret_cast<const uint2*>(kv_k_h + off0 + 128u);
                                const uint2 v1u = *reinterpret_cast<const uint2*>(kv_v_h + off0 + 128u);
                                const uint2 k2u = *reinterpret_cast<const uint2*>(kv_k_h + off0 + 256u);
                                const uint2 v2u = *reinterpret_cast<const uint2*>(kv_v_h + off0 + 256u);
                                const uint2 k3u = *reinterpret_cast<const uint2*>(kv_k_h + off0 + 384u);
                                const uint2 v3u = *reinterpret_cast<const uint2*>(kv_v_h + off0 + 384u);
                                const uint32_t d0 = pos - j;
                                const bool h0 = (d0      < kRelExtent);
                                const bool h1 = (d0 - 1u < kRelExtent);
                                const bool h2 = (d0 - 2u < kRelExtent);
                                const bool h3 = (d0 - 3u < kRelExtent);
                                const float rb0 = h0 ? (bf16_to_f32(rel_row[d0     ]) * kLog2E) : 0.0f;
                                const float rb1 = h1 ? (bf16_to_f32(rel_row[d0 - 1u]) * kLog2E) : 0.0f;
                                const float rb2 = h2 ? (bf16_to_f32(rel_row[d0 - 2u]) * kLog2E) : 0.0f;
                                const float rb3 = h3 ? (bf16_to_f32(rel_row[d0 - 3u]) * kLog2E) : 0.0f;
                                step_bf16_u2(k0u, v0u, rb0, h0);
                                step_bf16_u2(k1u, v1u, rb1, h1);
                                step_bf16_u2(k2u, v2u, rb2, h2);
                                step_bf16_u2(k3u, v3u, rb3, h3);
                                j    += 4u;
                                slot += 4u;
                                if (slot == ring_cap) slot = 0u;
                            }
                            for (; j < comm_hi; ++j) {
                                const uint64_t off  = static_cast<uint64_t>(slot) * kHeadDim;
                                const uint2    ku   = *reinterpret_cast<const uint2*>(kv_k_h + off);
                                const uint2    vu   = *reinterpret_cast<const uint2*>(kv_v_h + off);
                                const uint32_t dist = pos - j;
                                const bool     hr   = (dist < kRelExtent);
                                const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                                step_bf16_u2(ku, vu, rb, hr);
                                if (++slot == ring_cap) slot = 0u;
                            }
                        } else if (sd.page_tokens == 256u) {
                            const int32_t*  pt     = reinterpret_cast<const int32_t*>(sd.page_table_ptr);
                            const uint16_t* kv_k_p = reinterpret_cast<const uint16_t*>(sd.swa_k_ptr) + d4;
                            const uint16_t* kv_v_p = reinterpret_cast<const uint16_t*>(sd.swa_v_ptr) + d4;
                            while (j < comm_hi) {
                                const uint32_t  pg_i        = j >> 8u;
                                const uint32_t  pg          = static_cast<uint32_t>(pt[pg_i]);
                                const uint32_t  pg_end      = min(comm_hi, (pg_i + 1u) << 8u);
                                const uint64_t  pg_row_base = (static_cast<uint64_t>(pg) * kNumKVHeads + kvh) * 256ULL;
                                const uint16_t* pk          = kv_k_p + pg_row_base * kHeadDim;
                                const uint16_t* pv          = kv_v_p + pg_row_base * kHeadDim;
                                const bool      pg_no_rel   = (pos >= kRelExtent) && (pg_end <= pos - kRelExtent + 1u);
                                uint32_t tok = j & 255u;
                                if (pg_no_rel) {
                                    while (j + 4u <= pg_end) {
                                        const uint64_t off0 = static_cast<uint64_t>(tok) * kHeadDim;
                                        const uint2 k0u = *reinterpret_cast<const uint2*>(pk + off0);
                                        const uint2 v0u = *reinterpret_cast<const uint2*>(pv + off0);
                                        const uint2 k1u = *reinterpret_cast<const uint2*>(pk + off0 + 128u);
                                        const uint2 v1u = *reinterpret_cast<const uint2*>(pv + off0 + 128u);
                                        const uint2 k2u = *reinterpret_cast<const uint2*>(pk + off0 + 256u);
                                        const uint2 v2u = *reinterpret_cast<const uint2*>(pv + off0 + 256u);
                                        const uint2 k3u = *reinterpret_cast<const uint2*>(pk + off0 + 384u);
                                        const uint2 v3u = *reinterpret_cast<const uint2*>(pv + off0 + 384u);
                                        step_bf16_u2(k0u, v0u, 0.0f, false);
                                        step_bf16_u2(k1u, v1u, 0.0f, false);
                                        step_bf16_u2(k2u, v2u, 0.0f, false);
                                        step_bf16_u2(k3u, v3u, 0.0f, false);
                                        j   += 4u;
                                        tok += 4u;
                                    }
                                    for (; j < pg_end; ++j, ++tok) {
                                        const uint64_t off = static_cast<uint64_t>(tok) * kHeadDim;
                                        step_bf16_u2(*reinterpret_cast<const uint2*>(pk + off),
                                                     *reinterpret_cast<const uint2*>(pv + off), 0.0f, false);
                                    }
                                } else {
                                    while (j + 4u <= pg_end) {
                                        const uint64_t off0 = static_cast<uint64_t>(tok) * kHeadDim;
                                        const uint2 k0u = *reinterpret_cast<const uint2*>(pk + off0);
                                        const uint2 v0u = *reinterpret_cast<const uint2*>(pv + off0);
                                        const uint2 k1u = *reinterpret_cast<const uint2*>(pk + off0 + 128u);
                                        const uint2 v1u = *reinterpret_cast<const uint2*>(pv + off0 + 128u);
                                        const uint2 k2u = *reinterpret_cast<const uint2*>(pk + off0 + 256u);
                                        const uint2 v2u = *reinterpret_cast<const uint2*>(pv + off0 + 256u);
                                        const uint2 k3u = *reinterpret_cast<const uint2*>(pk + off0 + 384u);
                                        const uint2 v3u = *reinterpret_cast<const uint2*>(pv + off0 + 384u);
                                        const uint32_t d0 = pos - j;
                                        const bool h0 = (d0      < kRelExtent);
                                        const bool h1 = (d0 - 1u < kRelExtent);
                                        const bool h2 = (d0 - 2u < kRelExtent);
                                        const bool h3 = (d0 - 3u < kRelExtent);
                                        const float rb0 = h0 ? (bf16_to_f32(rel_row[d0     ]) * kLog2E) : 0.0f;
                                        const float rb1 = h1 ? (bf16_to_f32(rel_row[d0 - 1u]) * kLog2E) : 0.0f;
                                        const float rb2 = h2 ? (bf16_to_f32(rel_row[d0 - 2u]) * kLog2E) : 0.0f;
                                        const float rb3 = h3 ? (bf16_to_f32(rel_row[d0 - 3u]) * kLog2E) : 0.0f;
                                        step_bf16_u2(k0u, v0u, rb0, h0);
                                        step_bf16_u2(k1u, v1u, rb1, h1);
                                        step_bf16_u2(k2u, v2u, rb2, h2);
                                        step_bf16_u2(k3u, v3u, rb3, h3);
                                        j   += 4u;
                                        tok += 4u;
                                    }
                                    for (; j < pg_end; ++j, ++tok) {
                                        const uint64_t off  = static_cast<uint64_t>(tok) * kHeadDim;
                                        const uint2    ku   = *reinterpret_cast<const uint2*>(pk + off);
                                        const uint2    vu   = *reinterpret_cast<const uint2*>(pv + off);
                                        const uint32_t dist = pos - j;
                                        const bool     hr   = (dist < kRelExtent);
                                        const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                                        step_bf16_u2(ku, vu, rb, hr);
                                    }
                                }
                            }
                        }
                    }
                    for (; j < sg_hi; ++j) {
                        if (j == pos) {
                            const uint64_t off  = (static_cast<uint64_t>(b) * kNumKVHeads + kvh) * kHeadDim + d4;
                            const uint2    ku   = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(a.scratch_k_proc) + off);
                            const uint2    vu   = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(a.scratch_v_proc) + off);
                            const float    rb   = bf16_to_f32(rel_row[0u]) * kLog2E;
                            step_bf16_u2(ku, vu, rb, true);
                        } else if constexpr (IS_FULL) {
                            const uint64_t row  = kv_row_index(j, kvh, true, kNumKVHeads,
                                                               sd.ring_cap, sd.page_tokens,
                                                               reinterpret_cast<const int32_t*>(sd.page_table_ptr));
                            const uint2    ku   = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(sd.swa_k_ptr) + row * kHeadDim + d4);
                            const uint2    vu   = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(sd.swa_v_ptr) + row * kHeadDim + d4);
                            const uint32_t dist = pos - j;
                            const bool     hr   = (dist < kRelExtent);
                            const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                            step_bf16_u2(ku, vu, rb, hr);
                        }
                    }
                }
            } else {
                if (j < sg_hi) {
                    const uint32_t comm_hi = min(sg_hi, pos);
                    const bool     has_hot = (sd.hot_ptr != 0ULL);
                    const uint32_t cold_lo = has_hot ? max(j, 4u) : j;
                    const uint32_t cold_hi = has_hot ? ((pos > 48u) ? min(comm_hi, pos - 48u) : 0u) : comm_hi;
                    const uint32_t pre_hi  = min(comm_hi, cold_lo);

                    for (; j < pre_hi; ++j) {
                        float4 k4, v4;
                        bool   use_wht = false;
                        load_committed_kv(j, kvh, lane, pos,
                                          IS_FULL, has_hot, a.kv_dtype,
                                          kNumKVHeads, kHeadDim, sd.ring_cap, sd.page_tokens,
                                          reinterpret_cast<const uint16_t*>(sd.swa_k_ptr),
                                          reinterpret_cast<const uint16_t*>(sd.swa_v_ptr),
                                          reinterpret_cast<const __half*>(sd.scales_k_ptr),
                                          reinterpret_cast<const __half*>(sd.scales_v_ptr),
                                          reinterpret_cast<const uint16_t*>(sd.hot_ptr),
                                          reinterpret_cast<const int32_t*>(sd.page_table_ptr),
                                          k4, v4, use_wht);
                        const uint32_t dist = pos - j;
                        const bool     hr   = (dist < kRelExtent);
                        const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                        decode_step_f4(use_wht ? q_wht_s : q_raw_s, k4, v4, rb, hr, m_sg, l_sg, o_sg);
                    }

                    if (j < cold_hi) {
                        const float4 q_cold = (KV_MODE == 1u || kv_uses_wht(a.kv_dtype)) ? q_wht_s : q_raw_s;
                        decode_cold_quant_range<IS_FULL, (KV_MODE == 1u)>(
                            j, cold_hi, pos, kvh, lane, sd.ring_cap, sd.page_tokens, a.kv_dtype,
                            reinterpret_cast<const void*>(sd.swa_k_ptr),
                            reinterpret_cast<const void*>(sd.swa_v_ptr),
                            reinterpret_cast<const __half*>(sd.scales_k_ptr),
                            reinterpret_cast<const __half*>(sd.scales_v_ptr),
                            reinterpret_cast<const int32_t*>(sd.page_table_ptr),
                            q_cold, rel_row, m_sg, l_sg, o_sg);
                    }

                    for (; j < sg_hi; ++j) {
                        float4 k4, v4;
                        bool   use_wht = false;
                        if (j == pos) {
                            const uint64_t off = (static_cast<uint64_t>(b) * kNumKVHeads + kvh) * kHeadDim + d4;
                            k4 = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_k_proc) + off);
                            v4 = ld_bf4_u2(static_cast<const uint16_t*>(a.scratch_v_proc) + off);
                            use_wht = false;
                        } else {
                            load_committed_kv(j, kvh, lane, pos,
                                              IS_FULL, has_hot, a.kv_dtype,
                                              kNumKVHeads, kHeadDim, sd.ring_cap, sd.page_tokens,
                                              reinterpret_cast<const uint16_t*>(sd.swa_k_ptr),
                                              reinterpret_cast<const uint16_t*>(sd.swa_v_ptr),
                                              reinterpret_cast<const __half*>(sd.scales_k_ptr),
                                              reinterpret_cast<const __half*>(sd.scales_v_ptr),
                                              reinterpret_cast<const uint16_t*>(sd.hot_ptr),
                                              reinterpret_cast<const int32_t*>(sd.page_table_ptr),
                                              k4, v4, use_wht);
                        }
                        const uint32_t dist = pos - j;
                        const bool     hr   = (dist < kRelExtent);
                        const float    rb   = hr ? (bf16_to_f32(rel_row[dist]) * kLog2E) : 0.0f;
                        decode_step_f4(use_wht ? q_wht_s : q_raw_s, k4, v4, rb, hr, m_sg, l_sg, o_sg);
                    }
                }
            }

            if (lane == 0u) {
                s_m[wave] = m_sg;
                s_l[wave] = l_sg;
            }
            *reinterpret_cast<float4*>(&s_acc[wave][d4]) = o_sg;
            lds_barrier();

            if (wave == 0u) {
                float  mc = -INFINITY;
                float  lc = 0.0f;
                float4 ac = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const float ls = s_l[s];
                    if (ls <= 0.0f) continue;
                    const float  ms  = s_m[s];
                    const float4 as4 = *reinterpret_cast<const float4*>(&s_acc[s][d4]);
                    if (lc <= 0.0f) {
                        mc = ms;
                        lc = ls;
                        ac = as4;
                    } else {
                        const float mn = fmaxf(mc, ms);
                        const float fa = exp2f(mc - mn);
                        const float fb = exp2f(ms - mn);
                        lc   = lc * fa + ls * fb;
                        ac.x = ac.x * fa + as4.x * fb;
                        ac.y = ac.y * fa + as4.y * fb;
                        ac.z = ac.z * fa + as4.z * fb;
                        ac.w = ac.w * fa + as4.w * fb;
                        mc   = mn;
                    }
                }
                if (lc > 0.0f) {
                    if (l_acc <= 0.0f) {
                        m_acc = mc;
                        l_acc = lc;
                        a_acc = ac;
                    } else {
                        const float mn = fmaxf(m_acc, mc);
                        const float fa = exp2f(m_acc - mn);
                        const float fb = exp2f(mc - mn);
                        l_acc   = l_acc * fa + lc * fb;
                        a_acc.x = a_acc.x * fa + ac.x * fb;
                        a_acc.y = a_acc.y * fa + ac.y * fb;
                        a_acc.z = a_acc.z * fa + ac.z * fb;
                        a_acc.w = a_acc.w * fa + ac.w * fb;
                        m_acc   = mn;
                    }
                }
            }
            lds_barrier();
        }

        if (wave == 0u && l_acc > 0.0f) {
            if (l_all <= 0.0f) {
                m_all = m_acc;
                l_all = l_acc;
                a_all = a_acc;
            } else {
                const float mn = fmaxf(m_all, m_acc);
                const float fa = exp2f(m_all - mn);
                const float fb = exp2f(m_acc - mn);
                l_all   = l_all * fa + l_acc * fb;
                a_all.x = a_all.x * fa + a_acc.x * fb;
                a_all.y = a_all.y * fa + a_acc.y * fb;
                a_all.z = a_all.z * fa + a_acc.z * fb;
                a_all.w = a_all.w * fa + a_acc.w * fb;
                m_all   = mn;
            }
        }
    }

    if (wave == 0u) {
        if (a.num_splits == 1u) {
            const float sink_s = bf16_to_f32(static_cast<const uint16_t*>(a.sink)[static_cast<uint64_t>(b) * kNumQHeads + h]) * kLog2E;
            float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (l_all > 0.0f) {
                const float m_fin = fmaxf(m_all, sink_s);
                const float s_kv  = exp2f(m_all - m_fin);
                const float s_snk = exp2f(sink_s - m_fin);
                const float denom = l_all * s_kv + s_snk;
                const float inv   = s_kv / denom;
                o4 = make_float4(a_all.x * inv, a_all.y * inv, a_all.z * inv, a_all.w * inv);
            }
            const uint64_t out_off = (static_cast<uint64_t>(b) * kNumQHeads + h) * kHeadDim + d4;
            const float4   g4      = ld_bf4_u2(static_cast<const uint16_t*>(a.gate) + out_off);
            const float4   gated   = make_float4(o4.x * sigmoid_f32(g4.x), o4.y * sigmoid_f32(g4.y),
                                                 o4.z * sigmoid_f32(g4.z), o4.w * sigmoid_f32(g4.w));
            st_bf4_u2(static_cast<uint16_t*>(a.out_gated) + out_off, gated);
        } else {
            if (lane == 0u) split_ml[out_ml_idx] = make_float2(m_all, l_all);
            *reinterpret_cast<float4*>(split_acc + out_acc_off) = a_all;
        }
    }
}

// Grid: (Hk=8 * ceil(R_s / RB), num_splits, B), Block: (32 * 3 * RB, 1, 1)
// Phase 7 Lean 1-head/wave GQA-shared batched exact Split-K:
//   - `RB = 1` ( 3 waves, 3 KB BF16 /  6 KB Quant LDS): 3x KV sharing for `B=1..16, R_s==1` (fixes 81us local-ring anomaly!)
//   - `RB = 4` (12 waves, 6 KB BF16 / 12 KB Quant LDS): 12x KV sharing for `R_s >= 2` batched verify (~84 VGPRs vs 206v!)
// 100.000% 0-bit-diff vs sequential R=1 `k_attn_decode_exact_s1`, `PRIV=0`, `g_inv=0`!
template <bool IS_FULL, uint32_t KV_MODE, uint32_t RB>
__global__ __launch_bounds__(32 * kGqaRatio * RB, (RB == 4u) ? 2 : 4)
void k_attn_decode_batch_exact_s1_shared(AttnDecodeBatchLaunchArgs a) {
    const uint32_t kvh    = blockIdx.x & 7u;
    const uint32_t r_base = (RB == 1u) ? 0u : ((blockIdx.x >> 3u) * RB);
    const uint32_t sp     = blockIdx.y;
    const uint32_t b      = blockIdx.z;
    const uint32_t R_s    = (a.rows_per_slot > 0u) ? a.rows_per_slot : 1u;
    if (kvh >= kNumKVHeads || sp >= a.num_splits || b >= a.batch_size || r_base >= R_s) return;

    const BatchSlotDescDev sd    = get_batch_slot(a, b);
    const uint32_t         r_cnt = (RB == 1u) ? 1u : min(RB, R_s - r_base);

    SharedSlotView sv{};
    sv.kv_cache_k     = reinterpret_cast<const void*>(sd.swa_k_ptr);
    sv.kv_cache_v     = reinterpret_cast<const void*>(sd.swa_v_ptr);
    sv.kv_scales_k    = reinterpret_cast<const __half*>(sd.scales_k_ptr);
    sv.kv_scales_v    = reinterpret_cast<const __half*>(sd.scales_v_ptr);
    sv.kv_hot_bf16    = reinterpret_cast<const uint16_t*>(sd.hot_ptr);
    sv.page_table     = reinterpret_cast<const int32_t*>(sd.page_table_ptr);
    sv.scratch_q      = static_cast<const uint16_t*>(a.scratch_q);
    sv.scratch_qwht   = static_cast<const float*>(a.scratch_qwht);
    sv.scratch_k_proc = static_cast<const uint16_t*>(a.scratch_k_proc);
    sv.scratch_v_proc = static_cast<const uint16_t*>(a.scratch_v_proc);
    sv.scratch_rel    = static_cast<const uint16_t*>(a.scratch_rel);
    sv.sink           = static_cast<const uint16_t*>(a.sink);
    sv.gate           = static_cast<const uint16_t*>(a.gate);
    sv.out_gated      = static_cast<uint16_t*>(a.out_gated);
    sv.scratch_ml     = static_cast<float2*>(a.scratch_ml);
    sv.scratch_acc    = static_cast<float*>(a.scratch_acc);
    sv.ring_cap       = sd.ring_cap;
    sv.page_tokens    = sd.page_tokens;
    sv.kv_dtype       = a.kv_dtype;
    sv.num_splits     = a.num_splits;
    sv.has_hot        = (sd.hot_ptr != 0ULL);

    decode_exact_shared_gqa_core<IS_FULL, KV_MODE, RB>(sv, kvh, sp, sd.pos, b * R_s, r_base, r_cnt);
}

// Grid: (H=24, R_s, B), Block: (32, 1, 1)
__global__ void k_attn_decode_batch_combine(AttnDecodeBatchLaunchArgs a) {
    const uint32_t h    = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t b    = blockIdx.z;
    const uint32_t lane = threadIdx.x;
    const uint32_t R_s  = (a.rows_per_slot > 0u) ? a.rows_per_slot : 1u;
    if (h >= kNumQHeads || r >= R_s || b >= a.batch_size) return;

    const BatchSlotDescDev sd        = get_batch_slot(a, b);
    const uint32_t         pos       = sd.pos + r;
    const uint32_t         row_idx   = b * R_s + r;
    const uint32_t         lo        = (a.is_full_visit || pos + 1u <= kSlidingWindow) ? 0u : (pos + 1u - kSlidingWindow);
    const uint32_t         n_vis     = pos - lo + 1u;
    const uint32_t         sp_stride = decode_exact_split_stride(n_vis);
    const uint32_t         num_sp    = min(a.num_splits, (n_vis + sp_stride - 1u) / sp_stride);

    const float2*  split_ml  = static_cast<const float2*>(a.scratch_ml);
    const float*   split_acc = static_cast<const float*>(a.scratch_acc);
    const uint64_t base_ml   = (static_cast<uint64_t>(row_idx) * kNumQHeads + h) * a.num_splits;
    const uint32_t d4        = lane * 4u;

    float  m_tot = -INFINITY;
    float  l_tot = 0.0f;
    float4 a_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (num_sp == 1u) {
        const float2 ml = split_ml[base_ml];
        if (ml.y > 0.0f) {
            m_tot = ml.x;
            l_tot = ml.y;
            a_tot = *reinterpret_cast<const float4*>(split_acc + base_ml * kHeadDim + d4);
        }
    } else {
        for (uint32_t sp = 0u; sp < num_sp; ++sp) {
            const float2 ml = split_ml[base_ml + sp];
            if (ml.y <= 0.0f) continue;
            const float4 as4 = *reinterpret_cast<const float4*>(split_acc + (base_ml + sp) * kHeadDim + d4);
            if (l_tot <= 0.0f) {
                m_tot = ml.x;
                l_tot = ml.y;
                a_tot = as4;
            } else {
                const float mn = fmaxf(m_tot, ml.x);
                const float fa = exp2f(m_tot - mn);
                const float fb = exp2f(ml.x - mn);
                l_tot   = l_tot * fa + ml.y * fb;
                a_tot.x = a_tot.x * fa + as4.x * fb;
                a_tot.y = a_tot.y * fa + as4.y * fb;
                a_tot.z = a_tot.z * fa + as4.z * fb;
                a_tot.w = a_tot.w * fa + as4.w * fb;
                m_tot   = mn;
            }
        }
    }

    const float sink_s = bf16_to_f32(static_cast<const uint16_t*>(a.sink)[static_cast<uint64_t>(row_idx) * kNumQHeads + h]) * kLog2E;
    float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (l_tot > 0.0f) {
        const float m_fin = fmaxf(m_tot, sink_s);
        const float s_kv  = exp2f(m_tot - m_fin);
        const float s_snk = exp2f(sink_s - m_fin);
        const float denom = l_tot * s_kv + s_snk;
        const float inv   = s_kv / denom;
        o4 = make_float4(a_tot.x * inv, a_tot.y * inv, a_tot.z * inv, a_tot.w * inv);
    }

    const uint64_t out_off = (static_cast<uint64_t>(row_idx) * kNumQHeads + h) * kHeadDim + d4;
    const float4   g4      = ld_bf4_u2(static_cast<const uint16_t*>(a.gate) + out_off);
    const float4   gated   = make_float4(o4.x * sigmoid_f32(g4.x), o4.y * sigmoid_f32(g4.y),
                                         o4.z * sigmoid_f32(g4.z), o4.w * sigmoid_f32(g4.w));
    st_bf4_u2(static_cast<uint16_t*>(a.out_gated) + out_off, gated);
}

} // namespace

void hip_launch_attn_decode_fused(void* hip_stream, const AttnDecodeLaunchArgs& a) {
    if (a.num_rows == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    // 1. 4-wave overlapped Prologue: Wave 1 CONV_PRE/WHT(K)/quant || Wave 0 Q/R/WHT(Q) -> 4-wave BIAS_PRE
    hipLaunchKernelGGL(k_attn_decode_prologue,
                       dim3(kNumQHeads, a.num_rows, 1u), dim3(128u, 1u, 1u), 0, st, a);

    // 2. Attention Split-K stage (Phase 7 lean 1-head/wave GQA-shared RB=1/2/4 for long ctx / WHT-Q4; 24-WG exact_s1 for short ctx/tree)
    if (a.exact_rows) {
        auto launch_exact = [&](auto full_tag, auto kv_tag) {
            constexpr bool     IS_FULL = decltype(full_tag)::value;
            constexpr uint32_t KV_MODE = decltype(kv_tag)::value;
            if (a.shared_rb == 4u) {
                const uint32_t r_tiles = (a.num_rows + 3u) >> 2u;
                hipLaunchKernelGGL((k_attn_decode_exact_s1_shared<IS_FULL, KV_MODE, 4u>),
                                   dim3(r_tiles, kNumKVHeads, a.num_splits), dim3(384u, 1u, 1u), 0, st, a);
            } else if (a.shared_rb == 2u) {
                const uint32_t r_tiles = (a.num_rows + 1u) >> 1u;
                hipLaunchKernelGGL((k_attn_decode_exact_s1_shared<IS_FULL, KV_MODE, 2u>),
                                   dim3(r_tiles, kNumKVHeads, a.num_splits), dim3(192u, 1u, 1u), 0, st, a);
            } else if (a.shared_rb == 1u) {
                hipLaunchKernelGGL((k_attn_decode_exact_s1_shared<IS_FULL, KV_MODE, 1u>),
                                   dim3(a.num_rows, kNumKVHeads, a.num_splits), dim3(96u, 1u, 1u), 0, st, a);
            } else {
                const dim3 grid(kGqaRatio * a.num_rows, kNumKVHeads, a.num_splits);
                hipLaunchKernelGGL((k_attn_decode_exact_s1<IS_FULL, KV_MODE>), grid, dim3(128u, 1u, 1u), 0, st, a);
            }
        };

        if (a.kv_dtype == 0u) {
            if (a.is_full_visit) launch_exact(std::true_type{},  std::integral_constant<uint32_t, 0u>{});
            else                 launch_exact(std::false_type{}, std::integral_constant<uint32_t, 0u>{});
        } else if (a.kv_dtype == 3u) {
            if (a.is_full_visit) launch_exact(std::true_type{},  std::integral_constant<uint32_t, 1u>{});
            else                 launch_exact(std::false_type{}, std::integral_constant<uint32_t, 1u>{});
        } else {
            if (a.is_full_visit) launch_exact(std::true_type{},  std::integral_constant<uint32_t, 2u>{});
            else                 launch_exact(std::false_type{}, std::integral_constant<uint32_t, 2u>{});
        }

        if (a.num_splits == 1u) {
            return; // Single-split exact_s1 / shared_rb4 fused sink + sigmoid(gate) + out_gated directly!
        }
    } else {
        hipLaunchKernelGGL(k_attn_decode_gqa_splitk,
                           dim3(kNumKVHeads, a.num_splits, 1u), dim3(128u, 1u, 1u), 0, st, a);
    }

    // 3. Ascending split combine + per-query sink + fused sigmoid output gate
    hipLaunchKernelGGL(k_attn_decode_combine,
                       dim3(kNumQHeads, a.num_rows, 1u), dim3(32u, 1u, 1u), 0, st, a);
}

void hip_launch_attn_decode_batch(void* hip_stream, const AttnDecodeBatchLaunchArgs& a) {
    if (a.batch_size == 0u || a.batch_size > 16u) return;
    const uint32_t R_s = (a.rows_per_slot > 0u) ? a.rows_per_slot : 1u;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    // 1. 4-wave Batched Multi-Row Prologue across all B slots x R_s rows in ONE launch!
    hipLaunchKernelGGL(k_attn_decode_batch_prologue,
                       dim3(kNumQHeads, R_s, a.batch_size), dim3(128u, 1u, 1u), 0, st, a);

    // 2. Batched KV-Sharing Exact Split-K Stage 1 (Phase 7 lean 1-head/wave GQA-shared!)
    auto launch_batch = [&](auto full_tag, auto kv_tag) {
        constexpr bool     IS_FULL = decltype(full_tag)::value;
        constexpr uint32_t KV_MODE = decltype(kv_tag)::value;
        if (R_s == 1u) {
            if (a.use_gqa_shared) {
                const dim3 grid(kNumKVHeads, a.num_splits, a.batch_size);
                hipLaunchKernelGGL((k_attn_decode_batch_exact_s1_shared<IS_FULL, KV_MODE, 1u>),
                                   grid, dim3(96u, 1u, 1u), 0, st, a);
            } else {
                const dim3 grid(kNumQHeads, a.num_splits, a.batch_size);
                hipLaunchKernelGGL((k_attn_decode_batch_exact_s1<IS_FULL, KV_MODE>),
                                   grid, dim3(128u, 1u, 1u), 0, st, a);
            }
        } else {
            const uint32_t r_tiles = (R_s + 3u) >> 2u;
            const dim3 grid(kNumKVHeads * r_tiles, a.num_splits, a.batch_size);
            hipLaunchKernelGGL((k_attn_decode_batch_exact_s1_shared<IS_FULL, KV_MODE, 4u>),
                               grid, dim3(384u, 1u, 1u), 0, st, a);
        }
    };

    if (a.kv_dtype == 0u) {
        if (a.is_full_visit) launch_batch(std::true_type{},  std::integral_constant<uint32_t, 0u>{});
        else                 launch_batch(std::false_type{}, std::integral_constant<uint32_t, 0u>{});
    } else if (a.kv_dtype == 3u) {
        if (a.is_full_visit) launch_batch(std::true_type{},  std::integral_constant<uint32_t, 1u>{});
        else                 launch_batch(std::false_type{}, std::integral_constant<uint32_t, 1u>{});
    } else {
        if (a.is_full_visit) launch_batch(std::true_type{},  std::integral_constant<uint32_t, 2u>{});
        else                 launch_batch(std::false_type{}, std::integral_constant<uint32_t, 2u>{});
    }

    if (a.num_splits == 1u) {
        return; // Single-split fast path fused sink + sigmoid(gate) directly!
    }

    // 3. Batched Multi-Row Ascending Combine (`grid = (H=24, R_s, B)`)
    hipLaunchKernelGGL(k_attn_decode_batch_combine,
                       dim3(kNumQHeads, R_s, a.batch_size), dim3(32u, 1u, 1u), 0, st, a);
}

} // namespace magneto::k_attn
