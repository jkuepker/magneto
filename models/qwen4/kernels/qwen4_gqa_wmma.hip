// models/qwen4/kernels/qwen4_gqa_wmma.hip — Qwen4 GQA Class F prefill attention (fast-math TU: `*_wmma*.hip`).
//
// Dense causal FlashAttention, head_dim 256, BF16 WMMA (`v_wmma_f32_16x16x16_bf16`, FP32 accumulation; NEVER FP8)
// with the sigmoid(gate) epilogue fused. One block = 16 consecutive tokens of ONE sequence x all nq / nkv Q heads of
// one KV head (wave w = Q head kvh * R + w), so every 32-key K/V tile staged in LDS is shared by R waves.
//
// Transposed formulation (keeps P in registers, no LDS round trip):
//   S^T[key, q] = K[key, :] . Q[q, :]   A = K fragment (row = key), B = Q fragment (col = q), 16 K-steps over d.
//   Lane l = (q = l & 15, h = l >> 4) holds S^T rows key = 8 h + v (v = 0..7) of each 16-key sub-tile, so the
//   per-query softmax needs only a lane-local reduction plus one xor-16 exchange.
//   O^T[d, q] += V^T[d, key] . P^T[key, q]   A = V^T fragment (V staged transposed in LDS), B = P^T fragment =
//   the bf16-rounded S^T accumulator layout of the same lane (key 8 h + v), accumulators O^T[16 dt + 8 h + v, q].
// Operand layout (gfx12 wave32 16x16x16): A lane l = row l & 15, K elements 8 (l >> 4) .. +8; B lane l = column
// l & 15, same K elements; accumulator lane l = column l & 15, rows 8 (l >> 4) .. +8.
//
// Fast-math TU: no infinities are used (finite sentinel for masked scores). Static LDS 36.9 KB.

#include "qwen4_gqa_internal.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>

namespace magneto::qwen4 {
namespace {

using kernels::bf_pack2;

typedef float  v8f32 __attribute__((ext_vector_type(8)));
typedef __bf16 v8bf16 __attribute__((ext_vector_type(8)));

constexpr uint32_t kHd      = kQ4GqaHeadDim;  // 256
constexpr uint32_t kBQ      = detail::kGqaWmmaRows;  // 16 query rows
constexpr uint32_t kBK      = 32u;            // keys per tile (2 WMMA K-steps for P V)
constexpr uint32_t kKStride = kHd + 8u;       // bf16 elements per K row in LDS (528 B: conflict-free b128)
constexpr uint32_t kVStride = kBK + 8u;       // bf16 elements per V^T row in LDS (80 B)
constexpr float    kNeg     = -1.0e30f;       // finite "minus infinity"
constexpr float    kNegHalf = -1.0e29f;

__device__ __forceinline__ void q4_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ v8bf16 u4_to_v8bf16(uint4 u) { return __builtin_bit_cast(v8bf16, u); }

__device__ __forceinline__ v8f32 wmma_bf16(v8bf16 a, v8bf16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ const uint16_t* kv_row_f(const uint8_t* base, const int32_t* page_table, uint32_t max_pages,
                                                    int32_t slot, uint32_t pos, uint32_t page_tokens,
                                                    uint64_t page_stride, uint32_t nkv, uint32_t kvh) {
    const int32_t  page = page_table[uint64_t(uint32_t(slot)) * max_pages + pos / page_tokens];
    const uint32_t row  = pos % page_tokens;
    return reinterpret_cast<const uint16_t*>(base + uint64_t(page) * page_stride) + (uint64_t(row) * nkv + kvh) * kHd;
}

// grid (chunk slots, nkv), block (nq / nkv) * 32. Chunk slot c -> (sequence, first token) via cu_seqlens; slots
// past the last chunk exit block-uniformly.
__global__ __launch_bounds__(256) void k_gqa_attn_wmma(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                                                       const uint8_t* __restrict__ k_cache,
                                                       const uint8_t* __restrict__ v_cache,
                                                       const int32_t* __restrict__ page_table, uint32_t max_pages,
                                                       uint32_t page_tokens, uint64_t page_stride,
                                                       const int32_t* __restrict__ tok_pos,
                                                       const int32_t* __restrict__ tok_slot,
                                                       const int32_t* __restrict__ cu_seqlens, uint32_t num_seqs,
                                                       uint16_t* __restrict__ out, uint32_t nq, uint32_t nkv) {
    __shared__ __attribute__((aligned(16))) uint16_t s_k[kBK * kKStride];
    __shared__ __attribute__((aligned(16))) uint16_t s_vt[kHd * kVStride];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t kvh  = blockIdx.y;
    const uint32_t ratio = nq / nkv;
    const uint32_t hq   = kvh * ratio + w;

    // ---- chunk slot -> (t0, nrows) ----
    uint32_t t0 = 0u, nrows = 0u, first = 0u;
    bool     found = false;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t b0  = cu_seqlens[s];
        const int32_t b1  = cu_seqlens[s + 1u];
        const uint32_t len = (b1 > b0) ? uint32_t(b1 - b0) : 0u;
        const uint32_t nch = (len + kBQ - 1u) / kBQ;
        if (blockIdx.x < first + nch) {
            t0     = uint32_t(b0) + (blockIdx.x - first) * kBQ;
            nrows  = min(kBQ, uint32_t(b1) - t0);
            found  = true;
            break;
        }
        first += nch;
    }
    if (!found) return;

    // Sequence slot = slot of the first valid row; kmax = largest position among rows of that slot.
    int32_t slot = -1;
    for (uint32_t r = 0u; r < nrows; ++r) {
        const int32_t sl = tok_slot[t0 + r];
        if (slot < 0 && sl >= 0 && tok_pos[t0 + r] >= 0) slot = sl;
    }
    int32_t kmax = -1;
    if (slot >= 0) {
        for (uint32_t r = 0u; r < nrows; ++r) {
            if (tok_slot[t0 + r] == slot) kmax = max(kmax, tok_pos[t0 + r]);
        }
    }

    const uint32_t qr = lane & 15u;   // query row of this lane's S^T / O^T column
    const uint32_t hh = lane >> 4;    // lane half
    const bool     q_in = qr < nrows;
    int32_t        pos_q = -1;
    if (q_in && slot >= 0 && tok_slot[t0 + qr] == slot) pos_q = tok_pos[t0 + qr];
    const uint16_t* qrow = q + (uint64_t(t0 + (q_in ? qr : 0u)) * nq + hq) * kHd;

    v8f32 o_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float m_run  = kNeg;
    float l_part = 0.0f;

    for (int32_t k0 = 0; k0 <= kmax; k0 += int32_t(kBK)) {
        const uint32_t n_keys = min(kBK, uint32_t(kmax + 1 - k0));

        // ---- stage K [32][256] (coalesced rows) and V^T [256][32] (lane = key) ----
        for (uint32_t idx = tid; idx < kBK * 32u; idx += blockDim.x) {
            const uint32_t r = idx >> 5, c = idx & 31u;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (r < n_keys) {
                const uint16_t* kr = kv_row_f(k_cache, page_table, max_pages, slot, uint32_t(k0) + r, page_tokens,
                                              page_stride, nkv, kvh);
                u = *reinterpret_cast<const uint4*>(kr + c * 8u);
            }
            *reinterpret_cast<uint4*>(&s_k[r * kKStride + c * 8u]) = u;
        }
        for (uint32_t idx = tid; idx < kBK * 32u; idx += blockDim.x) {
            const uint32_t r = idx & 31u, c = idx >> 5;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (r < n_keys) {
                const uint16_t* vr = kv_row_f(v_cache, page_table, max_pages, slot, uint32_t(k0) + r, page_tokens,
                                              page_stride, nkv, kvh);
                u = *reinterpret_cast<const uint4*>(vr + c * 8u);
            }
            const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                s_vt[(c * 8u + e) * kVStride + r] = static_cast<uint16_t>((wd[e >> 1] >> ((e & 1u) * 16u)) & 0xFFFFu);
            }
        }
        q4_lds_barrier();

        // ---- S^T = K Q^T for two 16-key sub-tiles ----
        v8f32 s0, s1;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) { s0[v] = 0.0f; s1[v] = 0.0f; }
#pragma unroll
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            const uint4 qu = q_in ? *reinterpret_cast<const uint4*>(qrow + ks * 16u + hh * 8u)
                                  : make_uint4(0u, 0u, 0u, 0u);
            const uint4 ka = *reinterpret_cast<const uint4*>(&s_k[qr * kKStride + ks * 16u + hh * 8u]);
            const uint4 kb = *reinterpret_cast<const uint4*>(&s_k[(16u + qr) * kKStride + ks * 16u + hh * 8u]);
            s0 = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(qu), s0);
            s1 = wmma_bf16(u4_to_v8bf16(kb), u4_to_v8bf16(qu), s1);
        }

        // ---- masked online softmax (per query column; keys of this lane: 8 h + v, 16 + 8 h + v) ----
        float sv[16];
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            const int32_t key0 = k0 + int32_t(hh * 8u + v);
            sv[v]      = (key0 <= pos_q) ? s0[v] * 0.0625f : kNeg;
            sv[8u + v] = (key0 + 16 <= pos_q) ? s1[v] * 0.0625f : kNeg;
        }
        float mt = sv[0];
#pragma unroll
        for (uint32_t i = 1u; i < 16u; ++i) mt = fmaxf(mt, sv[i]);
        mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
        const float m_new = fmaxf(m_run, mt);
        const float corr  = expf(m_run - m_new);
        float       p[16];
        float       psum = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            p[i] = (sv[i] > kNegHalf) ? expf(sv[i] - m_new) : 0.0f;
            psum += p[i];
        }
        l_part = l_part * corr + psum;
        m_run  = m_new;
#pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] *= corr;
        }
        const uint4 pb0 = make_uint4(bf_pack2(p[0], p[1]), bf_pack2(p[2], p[3]), bf_pack2(p[4], p[5]), bf_pack2(p[6], p[7]));
        const uint4 pb1 = make_uint4(bf_pack2(p[8], p[9]), bf_pack2(p[10], p[11]), bf_pack2(p[12], p[13]), bf_pack2(p[14], p[15]));

        // ---- O^T += V^T P^T ----
#pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint32_t d  = dt * 16u + qr;
            const uint4    va = *reinterpret_cast<const uint4*>(&s_vt[d * kVStride + hh * 8u]);
            const uint4    vb = *reinterpret_cast<const uint4*>(&s_vt[d * kVStride + 16u + hh * 8u]);
            o_acc[dt] = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt]);
            o_acc[dt] = wmma_bf16(u4_to_v8bf16(vb), u4_to_v8bf16(pb1), o_acc[dt]);
        }
        q4_lds_barrier();
    }

    // ---- epilogue: out[t, hq, d] = O / l * sigmoid(gate) (rows without any key write 0) ----
    if (!q_in) return;
    const float l   = l_part + __shfl_xor(l_part, 16, 32);
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint64_t base = (uint64_t(t0 + qr) * nq + hq) * kHd;
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        const uint32_t d0 = dt * 16u + hh * 8u;
        const uint4    gu = *reinterpret_cast<const uint4*>(gate + base + d0);
        const uint32_t gw[4] = {gu.x, gu.y, gu.z, gu.w};
        float          o[8];
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            const float g = __uint_as_float((gw[v >> 1] << ((v & 1u) ? 0u : 16u)) & 0xFFFF0000u);
            o[v]          = o_acc[dt][v] * inv * (1.0f / (1.0f + expf(-g)));
        }
        *reinterpret_cast<uint4*>(out + base + d0) =
            make_uint4(bf_pack2(o[0], o[1]), bf_pack2(o[2], o[3]), bf_pack2(o[4], o[5]), bf_pack2(o[6], o[7]));
    }
}

// Sparse QSA prefill: 1 block (256T = 8 wave32s) per (token t, KV head kvh); all 8 Q heads share every 32-key
// K/V tile from sel[t, 0 .. cnt). Waves (0..3, 4..7) split S^T across d (64 dims/wave) and all 8 waves split O^T
// across d (32 dims/wave), so each wave holds only 2 v8f32 accs + 4 uint4 Q slices -> 0 spills, <= 42 KB LDS.
__global__ __launch_bounds__(256) void k_gqa_sparse_wmma(const uint16_t* __restrict__ q,
                                                          const uint16_t* __restrict__ gate,
                                                          const uint8_t* __restrict__ k_cache,
                                                          const uint8_t* __restrict__ v_cache,
                                                          const int32_t* __restrict__ page_table, uint32_t max_pages,
                                                          uint32_t page_tokens, uint64_t page_stride,
                                                          const int32_t* __restrict__ tok_pos,
                                                          const int32_t* __restrict__ tok_slot,
                                                          const int32_t* __restrict__ sel,
                                                          const int32_t* __restrict__ sel_count,
                                                          uint32_t num_tokens, uint32_t sel_stride,
                                                          uint16_t* __restrict__ out, uint32_t nq, uint32_t nkv) {
    __shared__ __attribute__((aligned(16))) uint16_t s_k[kBK * kKStride];
    __shared__ __attribute__((aligned(16))) uint16_t s_vt[kHd * kVStride];
    __shared__ float s_part[2][4][8][16];

    const uint32_t t = blockIdx.x;
    if (t >= num_tokens) return;  // block-uniform stall-avoidance exit before any barrier

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t sub  = w >> 2;  // 0: keys 0..15, 1: keys 16..31
    const uint32_t wg   = w & 3u;  // 64-dim K-slice of Q
    const uint32_t kvh  = blockIdx.y;
    const uint32_t qr   = lane & 15u;
    const uint32_t hh   = lane >> 4;
    const bool     q_in = qr < detail::kGqaSparseWmmaRatio;

    const int32_t  slot = tok_slot[t];
    const int32_t  pos  = tok_pos[t];
    const int32_t  cnt  = (slot >= 0 && pos >= 0) ? sel_count[t] : 0;
    const int32_t* tsel = sel + uint64_t(t) * sel_stride;

    uint4 q_reg[4];
    const uint16_t* qbase = q + (uint64_t(t) * nq + kvh * detail::kGqaSparseWmmaRatio + (q_in ? qr : 0u)) * kHd;
#pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        q_reg[ks] = (q_in && cnt > 0)
                        ? *reinterpret_cast<const uint4*>(qbase + wg * 64u + ks * 16u + hh * 8u)
                        : make_uint4(0u, 0u, 0u, 0u);
    }

    v8f32 o_acc[2];
#pragma unroll
    for (uint32_t dt_loc = 0u; dt_loc < 2u; ++dt_loc) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt_loc][v] = 0.0f;
    }
    float m_run  = kNeg;
    float l_part = 0.0f;

    for (int32_t k0 = 0; k0 < cnt; k0 += int32_t(kBK)) {
        const uint32_t n_keys = min(kBK, uint32_t(cnt - k0));

        for (uint32_t idx = tid; idx < kBK * 32u; idx += blockDim.x) {
            const uint32_t r = idx >> 5, c = idx & 31u;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (r < n_keys) {
                const int32_t kpos = tsel[k0 + int32_t(r)];
                if (kpos >= 0 && uint32_t(kpos) / page_tokens < max_pages) {
                    const uint16_t* kr = kv_row_f(k_cache, page_table, max_pages, slot, uint32_t(kpos), page_tokens,
                                                  page_stride, nkv, kvh);
                    u = *reinterpret_cast<const uint4*>(kr + c * 8u);
                }
            }
            *reinterpret_cast<uint4*>(&s_k[r * kKStride + c * 8u]) = u;
        }
        for (uint32_t idx = tid; idx < kBK * 32u; idx += blockDim.x) {
            const uint32_t r = idx & 31u, c = idx >> 5;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (r < n_keys) {
                const int32_t kpos = tsel[k0 + int32_t(r)];
                if (kpos >= 0 && uint32_t(kpos) / page_tokens < max_pages) {
                    const uint16_t* vr = kv_row_f(v_cache, page_table, max_pages, slot, uint32_t(kpos), page_tokens,
                                                  page_stride, nkv, kvh);
                    u = *reinterpret_cast<const uint4*>(vr + c * 8u);
                }
            }
            const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                s_vt[(c * 8u + e) * kVStride + r] = static_cast<uint16_t>((wd[e >> 1] >> ((e & 1u) * 16u)) & 0xFFFFu);
            }
        }
        q4_lds_barrier();

        v8f32 s_acc;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) s_acc[v] = 0.0f;
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint4 ka =
                *reinterpret_cast<const uint4*>(&s_k[(sub * 16u + qr) * kKStride + wg * 64u + ks * 16u + hh * 8u]);
            s_acc = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(q_reg[ks]), s_acc);
        }
        if (q_in) {
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) s_part[sub][wg][qr][hh * 8u + v] = s_acc[v];
        }
        q4_lds_barrier();

        float sv[16];
        if (q_in) {
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                const uint32_t krel = hh * 8u + v;
                const int32_t  key0 = k0 + int32_t(krel);
                const int32_t  key1 = key0 + 16;
                const float    sum0 = s_part[0][0][qr][krel] + s_part[0][1][qr][krel] +
                                   s_part[0][2][qr][krel] + s_part[0][3][qr][krel];
                const float    sum1 = s_part[1][0][qr][krel] + s_part[1][1][qr][krel] +
                                   s_part[1][2][qr][krel] + s_part[1][3][qr][krel];
                sv[v]      = (key0 < cnt && tsel[key0] >= 0) ? sum0 * 0.0625f : kNeg;
                sv[8u + v] = (key1 < cnt && tsel[key1] >= 0) ? sum1 * 0.0625f : kNeg;
            }
        } else {
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) sv[i] = kNeg;
        }
        float mt = sv[0];
#pragma unroll
        for (uint32_t i = 1u; i < 16u; ++i) mt = fmaxf(mt, sv[i]);
        mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
        const float m_new = fmaxf(m_run, mt);
        const float corr  = expf(m_run - m_new);
        float       p[16];
        float       psum = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            p[i] = (q_in && sv[i] > kNegHalf) ? expf(sv[i] - m_new) : 0.0f;
            psum += p[i];
        }
        l_part = l_part * corr + psum;
        m_run  = m_new;
#pragma unroll
        for (uint32_t dt_loc = 0u; dt_loc < 2u; ++dt_loc) {
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt_loc][v] *= corr;
        }
        const uint4 pb0 =
            make_uint4(bf_pack2(p[0], p[1]), bf_pack2(p[2], p[3]), bf_pack2(p[4], p[5]), bf_pack2(p[6], p[7]));
        const uint4 pb1 =
            make_uint4(bf_pack2(p[8], p[9]), bf_pack2(p[10], p[11]), bf_pack2(p[12], p[13]), bf_pack2(p[14], p[15]));
#pragma unroll
        for (uint32_t dt_loc = 0u; dt_loc < 2u; ++dt_loc) {
            const uint32_t d  = (w * 2u + dt_loc) * 16u + qr;
            const uint4    va = *reinterpret_cast<const uint4*>(&s_vt[d * kVStride + hh * 8u]);
            const uint4    vb = *reinterpret_cast<const uint4*>(&s_vt[d * kVStride + 16u + hh * 8u]);
            o_acc[dt_loc]     = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt_loc]);
            o_acc[dt_loc]     = wmma_bf16(u4_to_v8bf16(vb), u4_to_v8bf16(pb1), o_acc[dt_loc]);
        }
        q4_lds_barrier();
    }

    if (!q_in) return;
    const float    l    = l_part + __shfl_xor(l_part, 16, 32);
    const float    inv  = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint64_t base = (uint64_t(t) * nq + kvh * detail::kGqaSparseWmmaRatio + qr) * kHd;
#pragma unroll
    for (uint32_t dt_loc = 0u; dt_loc < 2u; ++dt_loc) {
        const uint32_t d0    = (w * 2u + dt_loc) * 16u + hh * 8u;
        const uint4    gu    = *reinterpret_cast<const uint4*>(gate + base + d0);
        const uint32_t gw[4] = {gu.x, gu.y, gu.z, gu.w};
        float          o[8];
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            const float g = __uint_as_float((gw[v >> 1] << ((v & 1u) ? 0u : 16u)) & 0xFFFF0000u);
            o[v]          = o_acc[dt_loc][v] * inv * (1.0f / (1.0f + expf(-g)));
        }
        *reinterpret_cast<uint4*>(out + base + d0) =
            make_uint4(bf_pack2(o[0], o[1]), bf_pack2(o[2], o[3]), bf_pack2(o[4], o[5]), bf_pack2(o[6], o[7]));
    }
}

// Grouped sparse QSA prefill: 1 block (256T = 8 wave32s) per 16-query chunk of ONE sequence x KV head;
// waves 0..7 are all 8 Q heads (cols 0..15 hold query rows t0..t0+nrows-1), so K/V tiles are formed by a 16-way
// wave-0 union-merge over sorted `sel` lists and shared across up to 16 queries x 8 Q heads (up to 16x KV bandwidth cut).
__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_grouped(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv) {
    __shared__ __attribute__((aligned(16))) uint16_t s_k[kBK * kKStride];
    __shared__ __attribute__((aligned(16))) uint16_t s_vt[kHd * kVStride];
    __shared__ int32_t  s_kpos[kBK];
    __shared__ uint16_t s_mask[kBK];
    __shared__ int32_t  s_idx[kBQ];
    __shared__ int32_t  s_cnt[kBQ];
    __shared__ int32_t  s_next[kBQ];
    __shared__ uint32_t s_nkeys;

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;
    const uint32_t kvh   = blockIdx.y;
    const uint32_t ratio = nq / nkv;
    const uint32_t hq    = kvh * ratio + w;

    // ---- chunk slot -> (t0, nrows) ----
    uint32_t t0 = 0u, nrows = 0u, first = 0u;
    bool     found = false;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  b0  = cu_seqlens[s];
        const int32_t  b1  = cu_seqlens[s + 1u];
        const uint32_t len = (b1 > b0) ? uint32_t(b1 - b0) : 0u;
        const uint32_t nch = (len + kBQ - 1u) / kBQ;
        if (blockIdx.x < first + nch) {
            t0    = uint32_t(b0) + (blockIdx.x - first) * kBQ;
            nrows = min(kBQ, uint32_t(b1) - t0);
            found = true;
            break;
        }
        first += nch;
    }
    if (!found) return;

    int32_t slot = -1;
    for (uint32_t r = 0u; r < nrows; ++r) {
        const int32_t sl = tok_slot[t0 + r];
        if (slot < 0 && sl >= 0 && tok_pos[t0 + r] >= 0) slot = sl;
    }

    if (tid < kBQ) {
        const bool ok_q = (tid < nrows) && (slot >= 0) && (tok_slot[t0 + tid] == slot) && (tok_pos[t0 + tid] >= 0);
        const int32_t  cnt  = ok_q ? max(0, sel_count[t0 + tid]) : 0;
        const int32_t* tsel = sel + uint64_t(t0 + tid) * sel_stride;
        int32_t        idx  = 0;
        int32_t        nk   = 0x7FFFFFFF;
        while (idx < cnt) {
            const int32_t v = tsel[idx];
            if (v >= 0 && v < 0x7FFFFFFF) {
                nk = v;
                break;
            }
            ++idx;
        }
        s_cnt[tid]  = cnt;
        s_idx[tid]  = idx;
        s_next[tid] = nk;
    }
    q4_lds_barrier();

    const uint32_t qr   = lane & 15u;
    const uint32_t hh   = lane >> 4;
    const bool     q_in = qr < nrows;
    const uint16_t* qrow = q + (uint64_t(t0 + (q_in ? qr : 0u)) * nq + hq) * kHd;

    v8f32 o_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float m_run  = kNeg;
    float l_part = 0.0f;

    while (true) {
        if (w == 0u) {
            const bool     q_act = (lane < nrows);
            const int32_t  cnt   = q_act ? s_cnt[lane] : 0;
            const int32_t* tselq = q_act ? (sel + uint64_t(t0 + lane) * sel_stride) : nullptr;
            int32_t        idx   = q_act ? s_idx[lane] : 0;
            int32_t        nk    = q_act ? s_next[lane] : 0x7FFFFFFF;
            uint32_t       nk_tile = kBK;
            for (uint32_t r = 0u; r < kBK; ++r) {
                int32_t kmin = nk;
                kmin = min(kmin, __shfl_xor(kmin, 1, 32));
                kmin = min(kmin, __shfl_xor(kmin, 2, 32));
                kmin = min(kmin, __shfl_xor(kmin, 4, 32));
                kmin = min(kmin, __shfl_xor(kmin, 8, 32));
                if (kmin == 0x7FFFFFFF) {
                    nk_tile = r;
                    break;
                }
                const bool     hit  = q_act && (nk == kmin);
                const uint32_t mask = static_cast<uint32_t>(__ballot(hit)) & 0xFFFFu;
                if (lane == 0u) {
                    s_kpos[r] = kmin;
                    s_mask[r] = static_cast<uint16_t>(mask);
                }
                if (hit) {
                    ++idx;
                    nk = 0x7FFFFFFF;
                    while (idx < cnt) {
                        const int32_t v = tselq[idx];
                        if (v > kmin && v < 0x7FFFFFFF) {
                            nk = v;
                            break;
                        }
                        ++idx;
                    }
                }
            }
            if (q_act) {
                s_idx[lane]  = idx;
                s_next[lane] = nk;
            }
            if (lane == 0u) s_nkeys = nk_tile;
        }
        q4_lds_barrier();
        const uint32_t n_keys = s_nkeys;
        if (n_keys == 0u) break;

        // ---- stage union K [n_keys][256] and V^T [256][n_keys] ----
        for (uint32_t idx = tid; idx < kBK * 32u; idx += blockDim.x) {
            const uint32_t r = idx >> 5, c = idx & 31u;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (r < n_keys) {
                const int32_t kpos = s_kpos[r];
                if (kpos >= 0 && uint32_t(kpos) / page_tokens < max_pages) {
                    const uint16_t* kr = kv_row_f(k_cache, page_table, max_pages, slot, uint32_t(kpos), page_tokens,
                                                  page_stride, nkv, kvh);
                    u = *reinterpret_cast<const uint4*>(kr + c * 8u);
                }
            }
            *reinterpret_cast<uint4*>(&s_k[r * kKStride + c * 8u]) = u;
        }
        for (uint32_t idx = tid; idx < kBK * 32u; idx += blockDim.x) {
            const uint32_t r = idx & 31u, c = idx >> 5;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (r < n_keys) {
                const int32_t kpos = s_kpos[r];
                if (kpos >= 0 && uint32_t(kpos) / page_tokens < max_pages) {
                    const uint16_t* vr = kv_row_f(v_cache, page_table, max_pages, slot, uint32_t(kpos), page_tokens,
                                                  page_stride, nkv, kvh);
                    u = *reinterpret_cast<const uint4*>(vr + c * 8u);
                }
            }
            const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                s_vt[(c * 8u + e) * kVStride + r] = static_cast<uint16_t>((wd[e >> 1] >> ((e & 1u) * 16u)) & 0xFFFFu);
            }
        }
        q4_lds_barrier();

        // ---- S^T = K Q^T for two 16-key sub-tiles ----
        v8f32 s0, s1;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) { s0[v] = 0.0f; s1[v] = 0.0f; }
#pragma unroll
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            const uint4 qu = q_in ? *reinterpret_cast<const uint4*>(qrow + ks * 16u + hh * 8u)
                                  : make_uint4(0u, 0u, 0u, 0u);
            const uint4 ka = *reinterpret_cast<const uint4*>(&s_k[qr * kKStride + ks * 16u + hh * 8u]);
            const uint4 kb = *reinterpret_cast<const uint4*>(&s_k[(16u + qr) * kKStride + ks * 16u + hh * 8u]);
            s0 = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(qu), s0);
            s1 = wmma_bf16(u4_to_v8bf16(kb), u4_to_v8bf16(qu), s1);
        }

        // ---- per-query masked online softmax ----
        float sv[16];
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            const uint32_t r0 = hh * 8u + v;
            const uint32_t r1 = 16u + r0;
            const bool     v0 = q_in && (r0 < n_keys) && (((s_mask[r0] >> qr) & 1u) != 0u);
            const bool     v1 = q_in && (r1 < n_keys) && (((s_mask[r1] >> qr) & 1u) != 0u);
            sv[v]      = v0 ? s0[v] * 0.0625f : kNeg;
            sv[8u + v] = v1 ? s1[v] * 0.0625f : kNeg;
        }
        float mt = sv[0];
#pragma unroll
        for (uint32_t i = 1u; i < 16u; ++i) mt = fmaxf(mt, sv[i]);
        mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
        const float m_new = fmaxf(m_run, mt);
        const float corr  = expf(m_run - m_new);
        float       p[16];
        float       psum = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            p[i] = (sv[i] > kNegHalf) ? expf(sv[i] - m_new) : 0.0f;
            psum += p[i];
        }
        l_part = l_part * corr + psum;
        m_run  = m_new;
#pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] *= corr;
        }
        const uint4 pb0 = make_uint4(bf_pack2(p[0], p[1]), bf_pack2(p[2], p[3]), bf_pack2(p[4], p[5]), bf_pack2(p[6], p[7]));
        const uint4 pb1 = make_uint4(bf_pack2(p[8], p[9]), bf_pack2(p[10], p[11]), bf_pack2(p[12], p[13]), bf_pack2(p[14], p[15]));

        // ---- O^T += V^T P^T ----
#pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint32_t d  = dt * 16u + qr;
            const uint4    va = *reinterpret_cast<const uint4*>(&s_vt[d * kVStride + hh * 8u]);
            const uint4    vb = *reinterpret_cast<const uint4*>(&s_vt[d * kVStride + 16u + hh * 8u]);
            o_acc[dt] = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt]);
            o_acc[dt] = wmma_bf16(u4_to_v8bf16(vb), u4_to_v8bf16(pb1), o_acc[dt]);
        }
        q4_lds_barrier();
    }

    if (!q_in) return;
    const float    l    = l_part + __shfl_xor(l_part, 16, 32);
    const float    inv  = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint64_t base = (uint64_t(t0 + qr) * nq + hq) * kHd;
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        const uint32_t d0 = dt * 16u + hh * 8u;
        const uint4    gu = *reinterpret_cast<const uint4*>(gate + base + d0);
        const uint32_t gw[4] = {gu.x, gu.y, gu.z, gu.w};
        float          o[8];
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            const float g = __uint_as_float((gw[v >> 1] << ((v & 1u) ? 0u : 16u)) & 0xFFFF0000u);
            o[v]          = o_acc[dt][v] * inv * (1.0f / (1.0f + expf(-g)));
        }
        *reinterpret_cast<uint4*>(out + base + d0) =
            make_uint4(bf_pack2(o[0], o[1]), bf_pack2(o[2], o[3]), bf_pack2(o[4], o[5]), bf_pack2(o[6], o[7]));
    }
}

} // namespace

namespace detail {

Status gqa_class_f_run(const GqaClassFArgs& a) {
    if (a.num_tokens == 0u) return Status::Ok();
    if (a.nkv == 0u || a.nq % a.nkv != 0u || a.nq / a.nkv > 8u || a.nkv > 65535u || a.num_seqs == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_gqa_wmma: bad head counts / num_seqs");
    }
    const uint32_t ratio  = a.nq / a.nkv;
    const uint32_t chunks = (a.num_tokens + kBQ - 1u) / kBQ + a.num_seqs;
    const uint32_t gx     = moe_grid_avoid_stall(a.nkv, chunks, ratio);
    const auto     st     = static_cast<hipStream_t>(a.stream);
    hipLaunchKernelGGL(k_gqa_attn_wmma, dim3(gx, a.nkv), dim3(ratio * 32u), 0, st, a.q, a.gate, a.k_cache, a.v_cache,
                       a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens,
                       a.num_seqs, a.out, a.nq, a.nkv);
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::HipError,
                       std::string("k_gqa_attn_wmma failed: ") + (name ? name : "unknown"));
}

Status gqa_sparse_wmma_run(const GqaSparseWmmaArgs& a) {
    if (a.num_tokens == 0u) return Status::Ok();
    if (a.nkv == 0u || a.nq != kGqaSparseWmmaRatio * a.nkv || a.nkv > 65535u) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_gqa_wmma: sparse WMMA requires nq == 8 * nkv");
    }
    const auto st = static_cast<hipStream_t>(a.stream);
    if (a.cu_seqlens != nullptr && a.num_seqs > 0u) {
        const uint32_t chunks = (a.num_tokens + kBQ - 1u) / kBQ + a.num_seqs;
        const uint32_t gx     = moe_grid_avoid_stall(a.nkv, chunks, 8u);
        hipLaunchKernelGGL(k_gqa_sparse_wmma_grouped, dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate, a.k_cache,
                           a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot,
                           a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
    } else {
        const uint32_t gx = moe_grid_avoid_stall(a.nkv, a.num_tokens, 8u);
        hipLaunchKernelGGL(k_gqa_sparse_wmma, dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate, a.k_cache, a.v_cache,
                           a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot, a.sel,
                           a.sel_count, a.num_tokens, a.sel_stride, a.out, a.nq, a.nkv);
    }
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::HipError,
                       std::string("k_gqa_sparse_wmma failed: ") + (name ? name : "unknown"));
}

} // namespace detail
} // namespace magneto::qwen4
