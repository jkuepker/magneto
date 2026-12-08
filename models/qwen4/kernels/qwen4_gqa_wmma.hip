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
// Fast-math TU: no infinities are used (finite sentinel for masked scores). The K tile and the V^T tile share one
// LDS union (K is consumed by S^T before V^T is staged): static LDS k_gqa_attn_wmma 20,992 B (was 37,376 B),
// k_gqa_sparse_wmma_grouped 23,364 B (was 37,764 B) -> >= 2 workgroups per CU.

#include "qwen4_gqa_internal.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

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
constexpr uint32_t kSelWin  = 32u;            // per-query LDS window of sel entries (grouped QSA merge)
static_assert(kSelWin % 4u == 0u && kBQ * (kSelWin / 4u) <= 256u, "one 16 B refill quad per thread");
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

// Byte offset of the (pos, kvh) row inside the paged K (and, identically, V) cache: one page_table lookup and one
// / % per key, shared by the K and V row pointers.
__device__ __forceinline__ uint64_t kv_off_f(const int32_t* page_table, uint32_t max_pages, int32_t slot, uint32_t pos,
                                             uint32_t page_tokens, uint64_t page_stride, uint32_t nkv, uint32_t kvh) {
    const int32_t  page = page_table[uint64_t(uint32_t(slot)) * max_pages + pos / page_tokens];
    const uint32_t row  = pos % page_tokens;
    return uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * (kHd * 2u);
}

__device__ __forceinline__ const uint16_t* kv_row_f(const uint8_t* base, const int32_t* page_table, uint32_t max_pages,
                                                    int32_t slot, uint32_t pos, uint32_t page_tokens,
                                                    uint64_t page_stride, uint32_t nkv, uint32_t kvh) {
    return reinterpret_cast<const uint16_t*>(
        base + kv_off_f(page_table, max_pages, slot, pos, page_tokens, page_stride, nkv, kvh));
}

// K tile [32][kKStride] and V^T tile [256][kVStride] share one LDS buffer: 20,480 B instead of 16,896 + 20,480 B.
union alignas(16) KVTile {
    uint16_t k[kBK * kKStride];
    uint16_t vt[kHd * kVStride];
};
static_assert(sizeof(KVTile) == kHd * kVStride * 2u, "KVTile = max(K tile, V^T tile)");

// Per-key row tables hold BYTE OFFSETS into the cache (kNoRow: zero row), not pointers: the row address is formed at
// the load from the kernel-argument base, so it stays a global (not flat) access and can be scheduled past the
// ds_store of the previous row.
constexpr uint64_t kNoRow = ~0ull;

// Stage K rows [32][256] from the per-key row offsets (kNoRow -> zero row; coalesced 16 B columns).
__device__ __forceinline__ void stage_k(uint16_t* s_k, const uint8_t* __restrict__ k_cache, const uint64_t* s_kptr,
                                        uint32_t tid, uint32_t nthr) {
    for (uint32_t idx = tid; idx < kBK * 32u; idx += nthr) {
        const uint32_t r   = idx >> 5, c = idx & 31u;
        const uint64_t off = s_kptr[r];
        uint4          u   = make_uint4(0u, 0u, 0u, 0u);
        if (off != kNoRow) u = *reinterpret_cast<const uint4*>(k_cache + off + c * 16u);
        *reinterpret_cast<uint4*>(&s_k[r * kKStride + c * 8u]) = u;
    }
}

// Stage V^T [256][32] (lane = key) from the per-key row offsets (kNoRow -> zero column).
__device__ __forceinline__ void stage_vt(uint16_t* s_vt, const uint8_t* __restrict__ v_cache, const uint64_t* s_vptr,
                                         uint32_t tid, uint32_t nthr) {
#pragma unroll 1
    for (uint32_t idx = tid; idx < kBK * 32u; idx += nthr) {
        const uint32_t r   = idx & 31u, c = idx >> 5;
        const uint64_t off = s_vptr[r];
        uint4          u   = make_uint4(0u, 0u, 0u, 0u);
        if (off != kNoRow) u = *reinterpret_cast<const uint4*>(v_cache + off + c * 16u);
        const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            s_vt[(c * 8u + e) * kVStride + r] = static_cast<uint16_t>((wd[e >> 1] >> ((e & 1u) * 16u)) & 0xFFFFu);
        }
    }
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
    __shared__ KVTile   s_kv;         // s_kv.k (K tile) and s_kv.vt (V^T tile) are never live at the same time
    __shared__ uint64_t s_kptr[kBK];  // K / V row byte offsets of the current tile (kNoRow: zero row); live
    __shared__ uint64_t s_vptr[kBK];  // across both stagings, so NOT part of the union

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;
    const uint32_t kvh  = blockIdx.y;
    const uint32_t ratio = nq / nkv;
    const uint32_t hq   = kvh * ratio + w;
    uint16_t* const s_k  = s_kv.k;
    uint16_t* const s_vt = s_kv.vt;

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

    // Per-tile K / V row pointers: page_table lookup + / % once per key (was once per key per 16 B column, 32x).
    auto key_ptrs = [&](int32_t kb) {
        if (tid < kBK) {
            const int32_t key = kb + int32_t(tid);
            const uint64_t off =
                (key <= kmax)
                    ? kv_off_f(page_table, max_pages, slot, uint32_t(key), page_tokens, page_stride, nkv, kvh)
                    : kNoRow;
            s_kptr[tid] = off;  // K and V caches share the paged layout: same offset
            s_vptr[tid] = off;
        }
    };

    // Barrier schedule per 32-key tile (union s_kv.k / s_kv.vt, pointer tables s_kptr / s_vptr):
    //   [stage K: read s_kptr, write k] B1 [S^T: read k] B2 [stage V^T: read s_vptr, write vt] B3
    //   [O^T: read vt; write s_kptr / s_vptr of the next tile] B4
    //   k write (t+1) vs vt read (t): B4(t).  vt write (t) vs k read (t): B2(t).  k read (t) vs k write (t+1): B2(t).
    //   s_kptr / s_vptr write (t+1, after B3(t)) vs reads (t, before B1(t) / B3(t)) and vs reads (t+1): B4(t).
    if (kmax >= 0) key_ptrs(0);
    q4_lds_barrier();

    for (int32_t k0 = 0; k0 <= kmax; k0 += int32_t(kBK)) {
        // ---- stage K [32][256] (coalesced rows; keys > kmax are zero rows) ----
        stage_k(s_k, k_cache, s_kptr, tid, blockDim.x);
        q4_lds_barrier();  // B1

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
        q4_lds_barrier();  // B2: every wave is done reading s_kv.k

        // ---- stage V^T [256][32] (lane = key) into the same LDS ----
        stage_vt(s_vt, v_cache, s_vptr, tid, blockDim.x);
        q4_lds_barrier();  // B3

        // ---- O^T += V^T P^T ----
#pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint32_t d = dt * 16u + qr;
            const uint4 va = *reinterpret_cast<const uint4*>(&s_vt[d * kVStride + hh * 8u]);
            o_acc[dt] = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt]);
            const uint4 vb = *reinterpret_cast<const uint4*>(&s_vt[d * kVStride + 16u + hh * 8u]);
            o_acc[dt] = wmma_bf16(u4_to_v8bf16(vb), u4_to_v8bf16(pb1), o_acc[dt]);
        }
        if (k0 + int32_t(kBK) <= kmax) key_ptrs(k0 + int32_t(kBK));  // tables of the next tile (all readers past B3)
        q4_lds_barrier();  // B4: vt reads done before the next K stage; next tables visible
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
// The merge reads the lists from a per-query 32-entry LDS window refilled cooperatively (coalesced 16 B loads) once
// per tile, emits aligned 4-key QSA groups in one step when provably identical to the 1-key path, and publishes
// per-slot K / V row pointers (one page lookup per key). LDS 23,364 B (was 37,764 B).
__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_grouped(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv) {
    __shared__ KVTile   s_kv;                     // s_kv.k / s_kv.vt: never live at the same time
    __shared__ uint64_t s_kptr[kBK];              // K / V row byte offset of tile slot r (kNoRow: zero row)
    __shared__ __attribute__((aligned(16))) int32_t s_sel_buf[kBQ * kSelWin];  // sel[q, base_q .. base_q + 32)
    __shared__ uint16_t s_mask[kBK];
    __shared__ int32_t  s_idx[kBQ];    // cursor: first sel index not yet consumed (deferred-scan form)
    __shared__ int32_t  s_last[kBQ];   // last key emitted for the query (-1: none)
    __shared__ int32_t  s_cnt[kBQ];
    __shared__ int32_t  s_qpos[kBQ];   // causal limit (tok_pos) of the query, -1 if inactive
    __shared__ uint32_t s_nkeys;
    __shared__ uint32_t s_t0;
    __shared__ uint32_t s_nrows;
    __shared__ int32_t  s_slot;

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;
    const uint32_t kvh   = blockIdx.y;
    const uint32_t ratio = nq / nkv;
    const uint32_t hq    = kvh * ratio + w;
    uint16_t* const s_k  = s_kv.k;
    uint16_t* const s_vt = s_kv.vt;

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

    if (tid == 0u) {
        s_t0    = t0;
        s_nrows = nrows;
        s_slot  = slot;
    }

    // Per-query merge state. The cursor scan is deferred: the next key of a query is "the first valid sel entry
    // (> last, < 0x7FFFFFFF) at index >= idx", recomputed at the start of every merge from (idx, last), which is
    // exactly the key the original eager scan (threshold = the query's last emitted key, -1 initially) found.
    if (tid < kBQ) {
        const bool ok_q = (tid < nrows) && (slot >= 0) && (tok_slot[t0 + tid] == slot) && (tok_pos[t0 + tid] >= 0);
        s_cnt[tid]  = ok_q ? max(0, sel_count[t0 + tid]) : 0;
        s_qpos[tid] = ok_q ? tok_pos[t0 + tid] : -1;
        s_idx[tid]  = 0;
        s_last[tid] = -1;
    }

    // Cooperative sel window refill: 128 threads (query qq = tid >> 3, 16 B quad j = tid & 7) load
    // sel[qq, base .. base + 32), base = s_idx[qq] & ~3, with one coalesced 16 B load each (scalar if sel / sel_stride
    // are not 16 B aligned); entries >= cnt are 0x7FFFFFFF (never read: the merge only reads indices < cnt, and falls
    // back to global sel for indices outside the window). Reads only sel / s_cnt / s_idx; called by ALL threads
    // between two block barriers (never inside the wave-0 merge).
    auto refill = [&]() {
        if (tid < kBQ * (kSelWin / 4u)) {
            const bool     sel_vec = ((reinterpret_cast<uintptr_t>(sel) & 15u) == 0u) && ((sel_stride & 3u) == 0u);
            const uint32_t qq      = tid >> 3;
            const uint32_t j       = tid & 7u;
            const uint32_t ucnt    = uint32_t(s_cnt[qq]);
            const uint32_t e0      = (uint32_t(s_idx[qq]) & ~3u) + 4u * j;
            int4           val     = make_int4(0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF);
            if (e0 < ucnt) {
                const int32_t* row = sel + uint64_t(s_t0 + qq) * sel_stride;
                if (sel_vec && e0 + 4u <= ucnt) {
                    val = *reinterpret_cast<const int4*>(row + e0);
                } else {
                    val.x = row[e0];
                    if (e0 + 1u < ucnt) val.y = row[e0 + 1u];
                    if (e0 + 2u < ucnt) val.z = row[e0 + 2u];
                    if (e0 + 3u < ucnt) val.w = row[e0 + 3u];
                }
            }
            *reinterpret_cast<int4*>(&s_sel_buf[qq * kSelWin + 4u * j]) = val;
        }
    };
    q4_lds_barrier();  // s_cnt / s_idx / s_last / s_qpos visible
    refill();
    q4_lds_barrier();  // first window visible to the merge

    const uint32_t qr = lane & 15u;
    const uint32_t hh = lane >> 4;

    v8f32 o_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float m_run  = kNeg;
    float l_part = 0.0f;

    // Barrier schedule per tile (B0 .. B3 are full-block; the merge is wave 0 only and contains NO barrier):
    //   [merge (w0): read s_sel_buf / s_idx / s_last / s_cnt / s_qpos; write s_kptr / s_vptr / s_mask / s_idx /
    //    s_last / s_nkeys] B0 [n_keys = s_nkeys (break if 0); stage K: read s_kptr, write k; refill: read s_idx /
    //    s_cnt, write s_sel_buf] B1 [S^T: read k; softmax: read s_mask] B2 [stage V^T: read s_vptr, write vt] B3
    //   [O^T: read vt] -> next merge.
    //   k write (t+1) vs vt read (t): B0(t+1) (every wave finishes O^T(t) before arriving). vt write vs k read: B2.
    //   merge(t+1) runs only after wave 0 passed B3(t), i.e. after every wave's last read of s_kptr / s_vptr /
    //   s_mask / s_nkeys / s_idx (t) and after every refill(t) write of s_sel_buf (before B1(t)).
    while (true) {
        if (w == 0u) {
            // 16-way union merge over the sorted per-query lists; lane = query (lanes >= nrows / >= 16 inactive,
            // their next key is 0x7FFFFFFF). kmin is reduced over the FULL wave, so it and every branch on it are
            // wave-uniform: all __shfl_xor / __ballot below run on the converged wave.
            const bool     q_act = (lane < s_nrows);
            const uint32_t ucnt  = q_act ? uint32_t(s_cnt[lane]) : 0u;
            const int32_t  qlim  = q_act ? s_qpos[lane] : -1;
            uint32_t       idx   = q_act ? uint32_t(s_idx[lane]) : 0u;
            int32_t        last  = q_act ? s_last[lane] : -1;
            const uint32_t wbase = idx & ~3u;  // == the refill's window base (same s_idx)
            const int32_t* wbuf  = &s_sel_buf[(lane & 15u) * kSelWin];
            const int32_t* tselq = sel + uint64_t(s_t0 + (q_act ? lane : 0u)) * sel_stride;
            auto sel_at = [&](uint32_t i) -> int32_t {  // i < ucnt
                const uint32_t o = i - wbase;
                return (o < kSelWin) ? wbuf[o] : tselq[i];
            };
            auto scan = [&]() -> int32_t {  // next valid key > last at index >= idx (idx is left on it)
                while (idx < ucnt) {
                    const int32_t v = sel_at(idx);
                    if (v > last && v < 0x7FFFFFFF) return v;
                    ++idx;
                }
                return 0x7FFFFFFF;
            };
            int32_t  nk      = scan();
            int32_t  my_key  = -1;  // key of tile slot r == lane
            uint32_t my_mask = 0u;
            uint32_t r       = 0u;
            while (r < kBK) {
                int32_t kmin = nk;
                kmin = min(kmin, __shfl_xor(kmin, 1, 32));
                kmin = min(kmin, __shfl_xor(kmin, 2, 32));
                kmin = min(kmin, __shfl_xor(kmin, 4, 32));
                kmin = min(kmin, __shfl_xor(kmin, 8, 32));
                kmin = min(kmin, __shfl_xor(kmin, 16, 32));
                if (kmin == 0x7FFFFFFF) break;  // wave-uniform
                const bool     hit  = (nk == kmin);  // implies q_act (inactive lanes hold 0x7FFFFFFF > kmin)
                const uint32_t mask = static_cast<uint32_t>(__ballot(hit)) & 0xFFFFu;
                // 4-token aligned QSA group fast path: emit kmin .. kmin + 3 with the same mask in one step iff the
                // 1-key path would provably do the same 4 times: every hitting lane's next 3 raw entries are exactly
                // kmin + 1, + 2, + 3 (each is then the first valid entry > the previous key, so the eager scan stops
                // on it), all within cnt and within the query's causal limit; every other lane's next key is
                // >= kmin + 4 (so it hits none of them); and the 4 slots fit in this tile (tile boundaries unchanged).
                uint32_t step = 1u;
                if ((kmin & 3) == 0 && r + 4u <= kBK && kmin < 0x7FFFFFFC) {  // wave-uniform; kmin + 3 < 0x7FFFFFFF
                    bool ok;
                    if (hit) {
                        ok = (idx + 3u < ucnt) && (kmin + 3 <= qlim) && (sel_at(idx + 1u) == kmin + 1) &&
                             (sel_at(idx + 2u) == kmin + 2) && (sel_at(idx + 3u) == kmin + 3);
                    } else {
                        ok = (uint32_t(nk) - uint32_t(kmin)) >= 4u;  // nk > kmin here
                    }
                    if (static_cast<uint32_t>(__ballot(!ok)) == 0u) step = 4u;
                }
                if (lane - r < step) {  // slots r .. r + step - 1 -> lanes r .. r + step - 1
                    my_key  = kmin + int32_t(lane - r);
                    my_mask = mask;
                }
                r += step;
                if (hit) {
                    last = kmin + int32_t(step) - 1;
                    idx += step;
                    // Tile full: defer the scan to the next merge (same (idx, last) -> same key).
                    nk = (r < kBK) ? scan() : 0x7FFFFFFF;
                }
            }
            // Slot r == lane: row pointers (page lookup once per key) + query mask; slots >= n_keys are zero rows.
            uint64_t off = kNoRow;
            if (lane < r && my_key >= 0 && uint32_t(my_key) / page_tokens < max_pages) {
                off = kv_off_f(page_table, max_pages, s_slot, uint32_t(my_key), page_tokens, page_stride, nkv, kvh);
            }
            s_kptr[lane] = off;  // K and V caches share the paged layout: same offset
            s_mask[lane] = static_cast<uint16_t>(lane < r ? my_mask : 0u);
            if (q_act) {
                s_idx[lane]  = int32_t(idx);
                s_last[lane] = last;
            }
            if (lane == 0u) s_nkeys = r;
        }
        q4_lds_barrier();  // B0
        const uint32_t n_keys = s_nkeys;
        if (n_keys == 0u) break;  // block-uniform

        // ---- stage union K [n_keys][256] (+ refill of the sel windows for the next merge) ----
        stage_k(s_k, k_cache, s_kptr, tid, blockDim.x);
        refill();
        q4_lds_barrier();  // B1

        // ---- S^T = K Q^T for two 16-key sub-tiles ----
        const bool      q_in = qr < s_nrows;
        const uint16_t* qrow = q + (uint64_t(s_t0 + (q_in ? qr : 0u)) * nq + hq) * kHd;
        v8f32           s0, s1;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) { s0[v] = 0.0f; s1[v] = 0.0f; }
#pragma unroll 4
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            const uint4 qu = q_in ? *reinterpret_cast<const uint4*>(qrow + ks * 16u + hh * 8u)
                                  : make_uint4(0u, 0u, 0u, 0u);
            const uint4 ka = *reinterpret_cast<const uint4*>(&s_k[qr * kKStride + ks * 16u + hh * 8u]);
            const uint4 kb = *reinterpret_cast<const uint4*>(&s_k[(16u + qr) * kKStride + ks * 16u + hh * 8u]);
            s0 = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(qu), s0);
            s1 = wmma_bf16(u4_to_v8bf16(kb), u4_to_v8bf16(qu), s1);
        }

        // ---- per-query masked online softmax (in-place on s0/s1 to save VGPRs) ----
        float mt = kNeg;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            const uint32_t r0 = hh * 8u + v;
            const uint32_t r1 = 16u + r0;
            const bool     v0 = q_in && (r0 < n_keys) && (((s_mask[r0] >> qr) & 1u) != 0u);
            const bool     v1 = q_in && (r1 < n_keys) && (((s_mask[r1] >> qr) & 1u) != 0u);
            s0[v] = v0 ? s0[v] * 0.0625f : kNeg;
            s1[v] = v1 ? s1[v] * 0.0625f : kNeg;
            mt    = fmaxf(mt, fmaxf(s0[v], s1[v]));
        }
        mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
        const float m_new = fmaxf(m_run, mt);
        const float corr  = expf(m_run - m_new);
        float       psum  = 0.0f;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            s0[v] = (s0[v] > kNegHalf) ? expf(s0[v] - m_new) : 0.0f;
            s1[v] = (s1[v] > kNegHalf) ? expf(s1[v] - m_new) : 0.0f;
            psum += s0[v] + s1[v];
        }
        l_part = l_part * corr + psum;
        m_run  = m_new;
#pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] *= corr;
        }
        const uint4 pb0 = make_uint4(bf_pack2(s0[0], s0[1]), bf_pack2(s0[2], s0[3]),
                                     bf_pack2(s0[4], s0[5]), bf_pack2(s0[6], s0[7]));
        const uint4 pb1 = make_uint4(bf_pack2(s1[0], s1[1]), bf_pack2(s1[2], s1[3]),
                                     bf_pack2(s1[4], s1[5]), bf_pack2(s1[6], s1[7]));
        q4_lds_barrier();  // B2: every wave is done reading s_kv.k (and s_mask)

        // ---- stage union V^T [256][n_keys] into the same LDS ----
        stage_vt(s_vt, v_cache, s_kptr, tid, blockDim.x);
        q4_lds_barrier();  // B3

        // ---- O^T += V^T P^T ----
#pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint32_t d = dt * 16u + qr;
            const uint4 va = *reinterpret_cast<const uint4*>(&s_vt[d * kVStride + hh * 8u]);
            o_acc[dt] = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt]);
            const uint4 vb = *reinterpret_cast<const uint4*>(&s_vt[d * kVStride + 16u + hh * 8u]);
            o_acc[dt] = wmma_bf16(u4_to_v8bf16(vb), u4_to_v8bf16(pb1), o_acc[dt]);
        }
        // No trailing barrier: the next merge (wave 0) touches no union LDS, and B0 of the next tile separates these
        // vt reads from the next K stage.
    }

    if (qr >= s_nrows) return;
    const float    l    = l_part + __shfl_xor(l_part, 16, 32);
    const float    inv  = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint64_t base = (uint64_t(s_t0 + qr) * nq + hq) * kHd;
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

// Optimized grouped sparse QSA prefill:
//   - Coalesced 128 B v_cache loads + intra-wave xor-8 transpose into swizzled uint4 s_vt[256][4] (16,384 B,
//     4x uint32_t LDS stores instead of 32-way uncoalesced loads + 8x uint16_t LDS stores).
//   - kSelWinOpt = 64 (stride 68, reduced LDS bank conflicts, 256-thread branchless refill, global sel fallback
//     only when skipped entries push offset >= 64).
//   - Windows are refilled lazily: wave 0 keeps s_wbase[q] and publishes s_refill_mask (queries whose idx - wbase >
//     kSelWinOpt - kBK with entries left past the window); refill() is skipped entirely when the mask is 0. Reads
//     past the window fall back to global sel, so arbitrary / duplicate / short lists stay exact.
//   - Wave 0 merge advances by 8 (then 4) keys when all hitting lanes hold contiguous aligned ascending keys and every
//     other lane is >= step ahead; such a run inside one page needs a single page-table lookup.
//   - Power-of-2 bit-shift/mask page lookup in Wave 0 merge.
//   - Hoisted loop-invariant Q row pointer + prefetched Q loads overlapped with B1 / WMMA, uint4 s_mask loads,
//     and wave-uniform corr != 1.0f rescale skip.
constexpr uint32_t kSelWinOpt    = 64u;
constexpr uint32_t kSelStrideOpt = kSelWinOpt + 4u;  // 68 ints (272 B)

union alignas(16) KVTileGrouped {
    uint16_t k[kBK * kKStride];  // 16,896 B
    uint4    vt[kHd][4];         // 16,384 B (k8 ^ ((d >> 3) & 3u))
};

__device__ __forceinline__ void stage_k_grouped(uint16_t* s_k, const uint8_t* __restrict__ k_cache,
                                                const uint64_t* s_kptr, uint32_t w, uint32_t lane) {
    uint4 ku[4];
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t r   = it * 8u + w;
        const uint64_t off = s_kptr[r];
        ku[it] = (off != kNoRow) ? *reinterpret_cast<const uint4*>(k_cache + off + lane * 16u)
                                 : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t r = it * 8u + w;
        *reinterpret_cast<uint4*>(&s_k[r * kKStride + lane * 8u]) = ku[it];
    }
}

__device__ __forceinline__ void stage_vt_grouped(uint4 (*s_vt)[4], const uint8_t* __restrict__ v_cache,
                                                 const uint64_t* s_vptr, uint32_t tid) {
    const uint32_t r          = tid >> 3;          // key 0..31
    const uint32_t lc         = tid & 7u;          // 8-dim chunk in 64-dim quarter (128 B coalesced per 8 lanes)
    const bool     r_odd      = (r & 1u) != 0u;
    const uint32_t k8         = r >> 3;            // 0..3
    const uint32_t pair_in_k8 = (r >> 1) & 3u;     // 0..3
    const uint32_t k8_phys    = k8 ^ (lc & 3u);
    const uint64_t off        = s_vptr[r];
    const uint32_t d_off      = r_odd ? 4u : 0u;

#pragma unroll 1
    for (uint32_t cq = 0u; cq < 4u; ++cq) {
        const uint32_t c = cq * 8u + lc;
        const uint4    u = (off != kNoRow) ? *reinterpret_cast<const uint4*>(v_cache + off + c * 16u)
                                           : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t s0    = r_odd ? u.z : u.x;
        const uint32_t s1    = r_odd ? u.w : u.y;
        const uint32_t send0 = r_odd ? u.x : u.z;
        const uint32_t send1 = r_odd ? u.y : u.w;
        const uint32_t recv0 = __shfl_xor(send0, 8, 32);
        const uint32_t recv1 = __shfl_xor(send1, 8, 32);
        const uint32_t e0    = r_odd ? recv0 : s0;
        const uint32_t o0    = r_odd ? s0 : recv0;
        const uint32_t e1    = r_odd ? recv1 : s1;
        const uint32_t o1    = r_odd ? s1 : recv1;
        const uint32_t d_base = c * 8u + d_off;
        reinterpret_cast<uint32_t*>(&s_vt[d_base + 0u][k8_phys])[pair_in_k8] = (e0 & 0xFFFFu) | (o0 << 16);
        reinterpret_cast<uint32_t*>(&s_vt[d_base + 1u][k8_phys])[pair_in_k8] = (e0 >> 16) | (o0 & 0xFFFF0000u);
        reinterpret_cast<uint32_t*>(&s_vt[d_base + 2u][k8_phys])[pair_in_k8] = (e1 & 0xFFFFu) | (o1 << 16);
        reinterpret_cast<uint32_t*>(&s_vt[d_base + 3u][k8_phys])[pair_in_k8] = (e1 >> 16) | (o1 & 0xFFFF0000u);
    }
}

__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_grouped_opt(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv) {
    __shared__ KVTileGrouped s_kv;
    __shared__ uint64_t      s_kptr[kBK];
    __shared__ __attribute__((aligned(16))) int32_t  s_sel_buf[kBQ * kSelStrideOpt];
    __shared__ __attribute__((aligned(16))) uint16_t s_mask[kBK];
    __shared__ int32_t  s_idx[kBQ];
    __shared__ int32_t  s_last[kBQ];
    __shared__ int32_t  s_cnt[kBQ];
    __shared__ int32_t  s_qpos[kBQ];
    __shared__ int32_t  s_wbase[kBQ];      // per-query base index of the s_sel_buf window (multiple of 4)
    __shared__ uint32_t s_refill_mask;     // bit q: query q's window must be refilled before the next merge
    __shared__ uint32_t s_nkeys;

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;
    const uint32_t kvh   = blockIdx.y;
    const uint32_t ratio = nq / nkv;
    const uint32_t hq    = kvh * ratio + w;
    uint16_t* const s_k  = s_kv.k;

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
        s_cnt[tid]   = ok_q ? max(0, sel_count[t0 + tid]) : 0;
        s_qpos[tid]  = ok_q ? tok_pos[t0 + tid] : -1;
        s_idx[tid]   = 0;
        s_last[tid]  = -1;
        s_wbase[tid] = 0;
    }

    const bool sel_vec = ((reinterpret_cast<uintptr_t>(sel) & 15u) == 0u) && ((sel_stride & 3u) == 0u);
    // Refills the 64-entry window of every query whose bit is set in `rmask` (new base = s_idx & ~3). Must be called
    // by all 256 threads with a block-uniform rmask, after the barrier that publishes s_idx / s_cnt.
    auto refill = [&](uint32_t rmask) {
        const uint32_t qq = tid >> 4;
        if (((rmask >> qq) & 1u) == 0u) return;
        const uint32_t j    = tid & 15u;
        const uint32_t ucnt = uint32_t(s_cnt[qq]);
        const uint32_t wb   = uint32_t(s_idx[qq]) & ~3u;
        const uint32_t e0   = wb + 4u * j;
        if (j == 0u) s_wbase[qq] = int32_t(wb);
        int4           val  = make_int4(0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF);
        if (e0 < ucnt) {
            const int32_t* row = sel + uint64_t(t0 + qq) * sel_stride;
            if (sel_vec && e0 + 4u <= ucnt) {
                val = *reinterpret_cast<const int4*>(row + e0);
            } else {
                val.x = row[e0];
                if (e0 + 1u < ucnt) val.y = row[e0 + 1u];
                if (e0 + 2u < ucnt) val.z = row[e0 + 2u];
                if (e0 + 3u < ucnt) val.w = row[e0 + 3u];
            }
        }
        *reinterpret_cast<int4*>(&s_sel_buf[qq * kSelStrideOpt + 4u * j]) = val;
    };
    q4_lds_barrier();
    refill(0xFFFFu);
    q4_lds_barrier();

    const uint32_t  qr       = lane & 15u;
    const uint32_t  hh       = lane >> 4;
    const bool      q_in     = qr < nrows;
    const uint16_t* qrow     = q + (uint64_t(t0 + (q_in ? qr : 0u)) * nq + hq) * kHd;
    const bool      pt_pow2  = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t  pt_shift = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t  pt_mask  = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * 2u;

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
            const uint32_t ucnt  = q_act ? uint32_t(s_cnt[lane]) : 0u;
            const int32_t  qlim  = q_act ? s_qpos[lane] : -1;
            uint32_t       idx   = q_act ? uint32_t(s_idx[lane]) : 0u;
            int32_t        last  = q_act ? s_last[lane] : -1;
            const uint32_t wbase = q_act ? uint32_t(s_wbase[lane]) : 0u;  // <= idx; window = [wbase, wbase + 64)
            const int32_t* wbuf  = &s_sel_buf[(lane & 15u) * kSelStrideOpt];
            const int32_t* tselq = sel + uint64_t(t0 + (q_act ? lane : 0u)) * sel_stride;
            auto sel_at = [&](uint32_t i) -> int32_t {
                const uint32_t o = i - wbase;
                return (o < kSelWinOpt) ? wbuf[o] : tselq[i];
            };
            auto scan = [&]() -> int32_t {
                while (idx < ucnt) {
                    const int32_t v = sel_at(idx);
                    if (v > last && v < 0x7FFFFFFF) return v;
                    ++idx;
                }
                return 0x7FFFFFFF;
            };
            int32_t  nk      = scan();
            int32_t  my_key  = -1;
            uint32_t my_mask = 0u;
            uint32_t r       = 0u;
            uint64_t my_off  = kNoRow;  // set directly for lanes covered by a contiguous in-page run
            bool     my_have = false;
            while (r < kBK) {
                int32_t kmin = nk;
                kmin = min(kmin, __shfl_xor(kmin, 1, 32));
                kmin = min(kmin, __shfl_xor(kmin, 2, 32));
                kmin = min(kmin, __shfl_xor(kmin, 4, 32));
                kmin = min(kmin, __shfl_xor(kmin, 8, 32));
                kmin = min(kmin, __shfl_xor(kmin, 16, 32));
                if (kmin == 0x7FFFFFFF) break;
                const bool     hit  = (nk == kmin);
                const uint32_t mask = static_cast<uint32_t>(__ballot(hit)) & 0xFFFFu;
                uint32_t       step = 1u;
                // Contiguous-run fast advance (exact): every hitting lane has kmin .. kmin + step - 1 as its next
                // `step` list entries (and they are causal), every other lane is >= step keys ahead.
                if ((kmin & 3) == 0 && r + 4u <= kBK && kmin < 0x7FFFFFFC) {
                    bool ok;
                    if (hit) {
                        ok = (idx + 3u < ucnt) && (kmin + 3 <= qlim) && (sel_at(idx + 1u) == kmin + 1) &&
                             (sel_at(idx + 2u) == kmin + 2) && (sel_at(idx + 3u) == kmin + 3);
                    } else {
                        ok = (uint32_t(nk) - uint32_t(kmin)) >= 4u;
                    }
                    if (static_cast<uint32_t>(__ballot(!ok)) == 0u) {
                        step = 4u;
                        if ((kmin & 7) == 0 && r + 8u <= kBK && kmin < 0x7FFFFFF8) {
                            bool ok8;
                            if (hit) {
                                ok8 = (idx + 7u < ucnt) && (kmin + 7 <= qlim) && (sel_at(idx + 4u) == kmin + 4) &&
                                      (sel_at(idx + 5u) == kmin + 5) && (sel_at(idx + 6u) == kmin + 6) &&
                                      (sel_at(idx + 7u) == kmin + 7);
                            } else {
                                ok8 = (uint32_t(nk) - uint32_t(kmin)) >= 8u;
                            }
                            if (static_cast<uint32_t>(__ballot(!ok8)) == 0u) step = 8u;
                        }
                    }
                }
                if (step > 1u) {
                    // One page-table lookup for the whole run when it stays inside one page (kmin is wave-uniform).
                    const uint32_t upos = uint32_t(kmin);
                    const uint32_t row0 = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                    if (row0 + step <= page_tokens) {  // wave-uniform
                        const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                        const bool     p_ok  = p_idx < max_pages;
                        const int32_t  page =
                            p_ok ? page_table[uint64_t(uint32_t(slot)) * max_pages + p_idx] : 0;  // uniform address
                        if (lane - r < step) {
                            if (p_ok) {
                                my_off = uint64_t(page) * page_stride +
                                         (uint64_t(row0 + (lane - r)) * nkv + kvh) * kRowBytes;
                            }
                            my_have = true;
                        }
                    }
                }
                if (lane - r < step) {
                    my_key  = kmin + int32_t(lane - r);
                    my_mask = mask;
                }
                r += step;
                if (hit) {
                    last = kmin + int32_t(step) - 1;
                    idx += step;
                    nk = (r < kBK) ? scan() : 0x7FFFFFFF;
                }
            }
            uint64_t off = kNoRow;
            if (lane < r && my_key >= 0) {
                if (my_have) {
                    off = my_off;
                } else {
                    const uint32_t upos  = uint32_t(my_key);
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = page_table[uint64_t(uint32_t(slot)) * max_pages + p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                    }
                }
            }
            s_kptr[lane] = off;
            s_mask[lane] = static_cast<uint16_t>(lane < r ? my_mask : 0u);
            if (q_act) {
                s_idx[lane]  = int32_t(idx);
                s_last[lane] = last;
            }
            // Queries whose next tile could run past their 64-entry window (idx - wbase > 64 - 32) while entries
            // remain beyond the window get refilled (base = idx & ~3); everyone else keeps the current window.
            const bool need = q_act && (idx - wbase > kSelWinOpt - kBK) && (wbase + kSelWinOpt < ucnt);
            const uint32_t rm = static_cast<uint32_t>(__ballot(need)) & 0xFFFFu;
            if (lane == 0u) {
                s_nkeys       = r;
                s_refill_mask = rm;
            }
        }
        q4_lds_barrier();  // B0
        const uint32_t n_keys = s_nkeys;
        if (n_keys == 0u) break;

        stage_k_grouped(s_k, k_cache, s_kptr, w, lane);
        {
            const uint32_t rmask = s_refill_mask;  // block-uniform (written by wave 0 before B0)
            if (rmask != 0u) refill(rmask);
        }
        uint4 qu_cur = q_in ? *reinterpret_cast<const uint4*>(qrow + hh * 8u) : make_uint4(0u, 0u, 0u, 0u);
        q4_lds_barrier();  // B1

        v8f32 s0, s1;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            s0[v] = 0.0f;
            s1[v] = 0.0f;
        }
#pragma unroll 4
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            uint4 qu_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (ks + 1u < 16u && q_in) {
                qu_nxt = *reinterpret_cast<const uint4*>(qrow + (ks + 1u) * 16u + hh * 8u);
            }
            const uint4 ka = *reinterpret_cast<const uint4*>(&s_k[qr * kKStride + ks * 16u + hh * 8u]);
            const uint4 kb = *reinterpret_cast<const uint4*>(&s_k[(16u + qr) * kKStride + ks * 16u + hh * 8u]);
            s0             = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(qu_cur), s0);
            s1             = wmma_bf16(u4_to_v8bf16(kb), u4_to_v8bf16(qu_cur), s1);
            qu_cur         = qu_nxt;
        }

        const uint4    mk0    = *reinterpret_cast<const uint4*>(&s_mask[hh * 8u]);
        const uint4    mk1    = *reinterpret_cast<const uint4*>(&s_mask[16u + hh * 8u]);
        const uint32_t mw0[4] = {mk0.x, mk0.y, mk0.z, mk0.w};
        const uint32_t mw1[4] = {mk1.x, mk1.y, mk1.z, mk1.w};
        float          mt     = kNeg;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            const uint32_t m0 = (mw0[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
            const uint32_t m1 = (mw1[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
            const bool     v0 = q_in && (((m0 >> qr) & 1u) != 0u);
            const bool     v1 = q_in && (((m1 >> qr) & 1u) != 0u);
            s0[v]             = v0 ? s0[v] * 0.0625f : kNeg;
            s1[v]             = v1 ? s1[v] * 0.0625f : kNeg;
            mt                = fmaxf(mt, fmaxf(s0[v], s1[v]));
        }
        mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
        const float m_new = fmaxf(m_run, mt);
        const float corr  = expf(m_run - m_new);
        float       psum  = 0.0f;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            s0[v] = (s0[v] > kNegHalf) ? expf(s0[v] - m_new) : 0.0f;
            s1[v] = (s1[v] > kNegHalf) ? expf(s1[v] - m_new) : 0.0f;
            psum += s0[v] + s1[v];
        }
        l_part = l_part * corr + psum;
        m_run  = m_new;
        if (__any(corr != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] *= corr;
            }
        }
        const uint4 pb0 = make_uint4(bf_pack2(s0[0], s0[1]), bf_pack2(s0[2], s0[3]),
                                     bf_pack2(s0[4], s0[5]), bf_pack2(s0[6], s0[7]));
        const uint4 pb1 = make_uint4(bf_pack2(s1[0], s1[1]), bf_pack2(s1[2], s1[3]),
                                     bf_pack2(s1[4], s1[5]), bf_pack2(s1[6], s1[7]));
        q4_lds_barrier();  // B2

        stage_vt_grouped(s_kv.vt, v_cache, s_kptr, tid);
        q4_lds_barrier();  // B3

#pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint32_t d  = dt * 16u + qr;
            const uint32_t sw = (d >> 3) & 3u;
            const uint4    va = s_kv.vt[d][hh ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt]);
            const uint4 vb    = s_kv.vt[d][(2u + hh) ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(vb), u4_to_v8bf16(pb1), o_acc[dt]);
        }
    }

    if (!q_in) return;
    const float    l    = l_part + __shfl_xor(l_part, 16, 32);
    const float    inv  = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint64_t base = (uint64_t(t0 + qr) * nq + hq) * kHd;
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        const uint32_t d0    = dt * 16u + hh * 8u;
        const uint4    gu    = *reinterpret_cast<const uint4*>(gate + base + d0);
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

bool gqa_sparse_opt_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GQA_SPARSE_OPT");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

std::atomic<int> g_gqa_wmma_7b_opt_override{-1};

// MAGNETO_Q4_QSA_7B_OPT (default 1): lean grouped sparse QSA (KVTileGrouped coalesced stage_vt_grouped,
// power-of-2 page lookup, uint4 s_mask loads, corr != 1.0f skip) without the 64-slot refill / step-8 bloat.
bool gqa_qsa_7b_opt_enabled() noexcept {
    const int ov = g_gqa_wmma_7b_opt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_QSA_7B_OPT");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_grouped_7b(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv) {
    __shared__ KVTileGrouped s_kv;
    __shared__ uint64_t      s_kptr[kBK];
    __shared__ __attribute__((aligned(16))) int32_t  s_sel_buf[kBQ * kSelWin];
    __shared__ __attribute__((aligned(16))) uint16_t s_mask[kBK];
    __shared__ int32_t  s_idx[kBQ];
    __shared__ int32_t  s_last[kBQ];
    __shared__ int32_t  s_cnt[kBQ];
    __shared__ int32_t  s_qpos[kBQ];
    __shared__ uint32_t s_nkeys;
    __shared__ uint32_t s_t0;
    __shared__ uint32_t s_nrows;
    __shared__ int32_t  s_slot;

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;
    const uint32_t kvh   = blockIdx.y;
    const uint32_t ratio = nq / nkv;
    const uint32_t hq    = kvh * ratio + w;
    uint16_t* const s_k  = s_kv.k;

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

    if (tid == 0u) {
        s_t0    = t0;
        s_nrows = nrows;
        s_slot  = slot;
    }

    if (tid < kBQ) {
        const bool ok_q = (tid < nrows) && (slot >= 0) && (tok_slot[t0 + tid] == slot) && (tok_pos[t0 + tid] >= 0);
        s_cnt[tid]  = ok_q ? max(0, sel_count[t0 + tid]) : 0;
        s_qpos[tid] = ok_q ? tok_pos[t0 + tid] : -1;
        s_idx[tid]  = 0;
        s_last[tid] = -1;
    }

    const bool sel_vec = ((reinterpret_cast<uintptr_t>(sel) & 15u) == 0u) && ((sel_stride & 3u) == 0u);
    auto refill = [&]() {
        if (tid < kBQ * (kSelWin / 4u)) {
            const uint32_t qq   = tid >> 3;
            const uint32_t j    = tid & 7u;
            const uint32_t ucnt = uint32_t(s_cnt[qq]);
            const uint32_t e0   = (uint32_t(s_idx[qq]) & ~3u) + 4u * j;
            int4           val  = make_int4(0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF);
            if (e0 < ucnt) {
                const int32_t* row = sel + uint64_t(s_t0 + qq) * sel_stride;
                if (sel_vec && e0 + 4u <= ucnt) {
                    val = *reinterpret_cast<const int4*>(row + e0);
                } else {
                    val.x = row[e0];
                    if (e0 + 1u < ucnt) val.y = row[e0 + 1u];
                    if (e0 + 2u < ucnt) val.z = row[e0 + 2u];
                    if (e0 + 3u < ucnt) val.w = row[e0 + 3u];
                }
            }
            *reinterpret_cast<int4*>(&s_sel_buf[qq * kSelWin + 4u * j]) = val;
        }
    };
    q4_lds_barrier();
    refill();
    q4_lds_barrier();

    const uint32_t qr        = lane & 15u;
    const uint32_t hh        = lane >> 4;
    const bool     pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * 2u;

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
            const bool     q_act = (lane < s_nrows);
            const uint32_t ucnt  = q_act ? uint32_t(s_cnt[lane]) : 0u;
            const int32_t  qlim  = q_act ? s_qpos[lane] : -1;
            uint32_t       idx   = q_act ? uint32_t(s_idx[lane]) : 0u;
            int32_t        last  = q_act ? s_last[lane] : -1;
            const uint32_t wbase = idx & ~3u;
            const int32_t* wbuf  = &s_sel_buf[(lane & 15u) * kSelWin];
            const int32_t* tselq = sel + uint64_t(s_t0 + (q_act ? lane : 0u)) * sel_stride;
            auto sel_at = [&](uint32_t i) -> int32_t {
                const uint32_t o = i - wbase;
                return (o < kSelWin) ? wbuf[o] : tselq[i];
            };
            auto scan = [&]() -> int32_t {
                while (idx < ucnt) {
                    const int32_t v = sel_at(idx);
                    if (v > last && v < 0x7FFFFFFF) return v;
                    ++idx;
                }
                return 0x7FFFFFFF;
            };
            int32_t  nk      = scan();
            int32_t  my_key  = -1;
            uint32_t my_mask = 0u;
            uint32_t r       = 0u;
            while (r < kBK) {
                int32_t kmin = nk;
                kmin = min(kmin, __shfl_xor(kmin, 1, 32));
                kmin = min(kmin, __shfl_xor(kmin, 2, 32));
                kmin = min(kmin, __shfl_xor(kmin, 4, 32));
                kmin = min(kmin, __shfl_xor(kmin, 8, 32));
                kmin = min(kmin, __shfl_xor(kmin, 16, 32));
                if (kmin == 0x7FFFFFFF) break;
                const bool     hit  = (nk == kmin);
                const uint32_t mask = static_cast<uint32_t>(__ballot(hit)) & 0xFFFFu;
                uint32_t       step = 1u;
                if ((kmin & 3) == 0 && r + 4u <= kBK && kmin < 0x7FFFFFFC) {
                    bool ok;
                    if (hit) {
                        ok = (idx + 3u < ucnt) && (kmin + 3 <= qlim) && (sel_at(idx + 1u) == kmin + 1) &&
                             (sel_at(idx + 2u) == kmin + 2) && (sel_at(idx + 3u) == kmin + 3);
                    } else {
                        ok = (uint32_t(nk) - uint32_t(kmin)) >= 4u;
                    }
                    if (static_cast<uint32_t>(__ballot(!ok)) == 0u) step = 4u;
                }
                if (lane - r < step) {
                    my_key  = kmin + int32_t(lane - r);
                    my_mask = mask;
                }
                r += step;
                if (hit) {
                    last = kmin + int32_t(step) - 1;
                    idx += step;
                    nk = (r < kBK) ? scan() : 0x7FFFFFFF;
                }
            }
            uint64_t off = kNoRow;
            if (lane < r && my_key >= 0) {
                const uint32_t upos  = uint32_t(my_key);
                const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                if (p_idx < max_pages) {
                    const int32_t  page = page_table[uint64_t(uint32_t(s_slot)) * max_pages + p_idx];
                    const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                    off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                }
            }
            s_kptr[lane] = off;
            s_mask[lane] = static_cast<uint16_t>(lane < r ? my_mask : 0u);
            if (q_act) {
                s_idx[lane]  = int32_t(idx);
                s_last[lane] = last;
            }
            if (lane == 0u) s_nkeys = r;
        }
        q4_lds_barrier();  // B0
        const uint32_t n_keys = s_nkeys;
        if (n_keys == 0u) break;

        stage_k(s_k, k_cache, s_kptr, tid, blockDim.x);
        refill();
        q4_lds_barrier();  // B1

        const bool      q_in = qr < s_nrows;
        const uint16_t* qrow = q + (uint64_t(s_t0 + (q_in ? qr : 0u)) * nq + hq) * kHd;
        v8f32           s0, s1;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) { s0[v] = 0.0f; s1[v] = 0.0f; }
#pragma unroll 4
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            const uint4 qu = q_in ? *reinterpret_cast<const uint4*>(qrow + ks * 16u + hh * 8u)
                                  : make_uint4(0u, 0u, 0u, 0u);
            const uint4 ka = *reinterpret_cast<const uint4*>(&s_k[qr * kKStride + ks * 16u + hh * 8u]);
            const uint4 kb = *reinterpret_cast<const uint4*>(&s_k[(16u + qr) * kKStride + ks * 16u + hh * 8u]);
            s0             = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(qu), s0);
            s1             = wmma_bf16(u4_to_v8bf16(kb), u4_to_v8bf16(qu), s1);
        }

        const uint4    mk0    = *reinterpret_cast<const uint4*>(&s_mask[hh * 8u]);
        const uint4    mk1    = *reinterpret_cast<const uint4*>(&s_mask[16u + hh * 8u]);
        const uint32_t mw0[4] = {mk0.x, mk0.y, mk0.z, mk0.w};
        const uint32_t mw1[4] = {mk1.x, mk1.y, mk1.z, mk1.w};
        float          mt     = kNeg;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            const uint32_t m0 = (mw0[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
            const uint32_t m1 = (mw1[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
            const bool     v0 = q_in && (((m0 >> qr) & 1u) != 0u);
            const bool     v1 = q_in && (((m1 >> qr) & 1u) != 0u);
            s0[v]             = v0 ? s0[v] * 0.0625f : kNeg;
            s1[v]             = v1 ? s1[v] * 0.0625f : kNeg;
            mt                = fmaxf(mt, fmaxf(s0[v], s1[v]));
        }
        mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
        const float m_new = fmaxf(m_run, mt);
        const float corr  = expf(m_run - m_new);
        float       psum  = 0.0f;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            s0[v] = (s0[v] > kNegHalf) ? expf(s0[v] - m_new) : 0.0f;
            s1[v] = (s1[v] > kNegHalf) ? expf(s1[v] - m_new) : 0.0f;
            psum += s0[v] + s1[v];
        }
        l_part = l_part * corr + psum;
        m_run  = m_new;
        if (__any(corr != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] *= corr;
            }
        }
        const uint4 pb0 = make_uint4(bf_pack2(s0[0], s0[1]), bf_pack2(s0[2], s0[3]),
                                     bf_pack2(s0[4], s0[5]), bf_pack2(s0[6], s0[7]));
        const uint4 pb1 = make_uint4(bf_pack2(s1[0], s1[1]), bf_pack2(s1[2], s1[3]),
                                     bf_pack2(s1[4], s1[5]), bf_pack2(s1[6], s1[7]));
        q4_lds_barrier();  // B2

        stage_vt_grouped(s_kv.vt, v_cache, s_kptr, tid);
        q4_lds_barrier();  // B3

#pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint32_t d  = dt * 16u + qr;
            const uint32_t sw = (d >> 3) & 3u;
            const uint4    va = s_kv.vt[d][hh ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt]);
            const uint4 vb    = s_kv.vt[d][(2u + hh) ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(vb), u4_to_v8bf16(pb1), o_acc[dt]);
        }
    }

    if (qr >= s_nrows) return;
    const float    l    = l_part + __shfl_xor(l_part, 16, 32);
    const float    inv  = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint64_t base = (uint64_t(s_t0 + qr) * nq + hq) * kHd;
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        const uint32_t d0    = dt * 16u + hh * 8u;
        const uint4    gu    = *reinterpret_cast<const uint4*>(gate + base + d0);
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

void gqa_wmma_set_7b_opt_override_for_test(int mode) {
    g_gqa_wmma_7b_opt_override.store(mode, std::memory_order_relaxed);
}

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
        const int      ov_7b  = g_gqa_wmma_7b_opt_override.load(std::memory_order_relaxed);
        if (ov_7b >= 0) {
            if (ov_7b != 0) {
                hipLaunchKernelGGL(k_gqa_sparse_wmma_grouped_7b, dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate,
                                   a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride,
                                   a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride,
                                   a.out, a.nq, a.nkv);
            } else {
                hipLaunchKernelGGL(k_gqa_sparse_wmma_grouped, dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate,
                                   a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride,
                                   a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride,
                                   a.out, a.nq, a.nkv);
            }
        } else if (gqa_sparse_opt_enabled()) {
            hipLaunchKernelGGL(k_gqa_sparse_wmma_grouped_opt, dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate,
                               a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos,
                               a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq,
                               a.nkv);
        } else if (gqa_qsa_7b_opt_enabled()) {
            hipLaunchKernelGGL(k_gqa_sparse_wmma_grouped_7b, dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate,
                               a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos,
                               a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq,
                               a.nkv);
        } else {
            hipLaunchKernelGGL(k_gqa_sparse_wmma_grouped, dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate, a.k_cache,
                               a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot,
                               a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
        }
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
