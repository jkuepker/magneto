// models/qwen4/kernels/qwen4_gqa_qsa.hip — Qwen4 full attention (GQA 8:1, head_dim 256, partial NeoX RoPE-64)
// and the QSA sparse indexer (§3.6), gfx1201 wave32, IEEE-strict.
//
//   k_gqa_qk_norm_rope : q/k zero-centered RMSNorm (group 256) -> BF16 -> RoPE on dims [0, 64) at tok_pos;
//                        q/gate split; k, v written to the paged BF16 KV cache.
//   k_gqa_attn_split / _combine : Class X split-K decode attention (<= 9 row-local splits, K/V LDS tiles shared by
//                        the Q heads of a KV head, dense fast path skipping the `sel` indirection when the list is
//                        exactly [0, pos]), times sigmoid(gate). Sparse and dense calls run the SAME code on the
//                        same token sequence, so an all-selected sparse call is bit-identical to dense.
//   k_gqa_attn_ref     : the serial one-wave32-per-(token, Q head) FP32 online softmax (G0-Q oracle).
//   (qwen4_gqa_wmma.hip: Class F BF16 WMMA FlashAttention for dense prefill.)
//   k_qsa_norm_rope    : indexer q_layernorm / k_layernorm (group 128); iq RoPE-64 at tok_pos.
//   k_qsa_compress     : groups completed by this batch -> bf16(RoPE-64(bf16(mean of 4 ik), 4g)).
//   k_qsa_pending      : stash ik of each sequence's trailing incomplete group (ring pos & 7, 8 entries).
//   k_qsa_score        : score[g] = sum_h relu(iq_h . key_g) / sqrt(128) for complete groups (L > 2051 only).
//   k_qsa_select       : deterministic top-k by (score desc, group asc) via a 4-pass 8-bit radix threshold select +
//                        index-bound tie search + ordered block-scan compaction (all LDS-only).
//
// Lane layouts: the norm/RoPE kernels give lane l the dims {l + 32 m} so each RoPE pair (i, i + 32) is
// lane-local; the attention/score kernels give lane l a contiguous dim slice for 16 B / 8 B loads.
// No kernel holds a dynamically indexed private array (PRIV = 0); block-level exchange is LDS-only.

#include "qwen4_gqa_internal.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace magneto::qwen4 {
namespace {

using kernels::bf2f;
using kernels::bf_hi;
using kernels::bf_lo;
using kernels::bf_pack2;
using kernels::f2bf_rne;
using kernels::group16_sum;
using kernels::rA_f32;
using kernels::wave32_excl_scan_u32;
using kernels::wave32_sum;
using kernels::wave32_sum_u32;

constexpr uint32_t kGqaHd    = kQ4GqaHeadDim;  // 256
constexpr uint32_t kQsaHd    = kQ4QsaHeadDim;  // 128
constexpr uint32_t kQsaNh    = kQ4QsaHeads;    // 4
constexpr uint32_t kQsaRow   = (kQsaNh + 1u) * kQsaHd;  // 640
constexpr uint32_t kCmp      = kQ4QsaCompress; // 4
// Pending ring: 16 entries indexed pos & 15 (== qwen4_state.hpp kQ4QsaPendingSlots; keep in sync). A verify window
// of <= 16 rows then never aliases two of its own rows, so rolling back needs only the committed entries.
constexpr uint32_t kRing     = 4u * kQ4QsaCompress; // 16
static_assert((kRing & (kRing - 1u)) == 0u && kRing % kCmp == 0u, "ring must be a power-of-two multiple of kCmp");
constexpr uint32_t kSelCap   = kQ4QsaMaxSelected;  // 2051
constexpr uint32_t kSelWaves = 8u;
constexpr uint32_t kSelThreads = kSelWaves * 32u;

__device__ __forceinline__ void q4_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float sigmoid_f32(float v) { return 1.0f / (1.0f + expf(-v)); }

// NeoX rotate_half on the pair (x[i], x[i + rot/2]) at absolute position `pos`, i = pair index.
// inv_freq_i = 1 / theta^(2i / rot) (FP32, as HF computes it); angle = float(pos) * inv_freq_i.
__device__ __forceinline__ void rope_pair(float& lo, float& hi, uint32_t i, uint32_t rot, float theta, int32_t pos) {
    const float inv = 1.0f / powf(theta, float(2u * i) / float(rot));
    const float ang = float(pos) * inv;
    const float cs  = cosf(ang);
    const float sn  = sinf(ang);
    const float a   = lo;
    const float b   = hi;
    lo = a * cs - b * sn;
    hi = b * cs + a * sn;
}

// Byte offset of the (slot, pos, kvh) KV row inside a paged cache (identical layout for K and V).
__device__ __forceinline__ uint64_t kv_off(const int32_t* page_table, uint32_t max_pages, int32_t slot, int32_t pos,
                                           uint32_t page_tokens, uint64_t page_stride, uint32_t nkv, uint32_t kvh) {
    const int32_t  page = page_table[uint64_t(slot) * max_pages + uint32_t(pos) / page_tokens];
    const uint32_t row  = uint32_t(pos) % page_tokens;
    return uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * (kGqaHd * 2u);
}

__device__ __forceinline__ const uint16_t* kv_row(const uint8_t* base, const int32_t* page_table, uint32_t max_pages,
                                                  int32_t slot, int32_t pos, uint32_t page_tokens,
                                                  uint64_t page_stride, uint32_t nkv, uint32_t kvh) {
    return reinterpret_cast<const uint16_t*>(
        base + kv_off(page_table, max_pages, slot, pos, page_tokens, page_stride, nkv, kvh));
}

// ---------------------------------------------------------------------------------------------------------
// GQA q/k norm + RoPE + paged KV write. grid (T, ceil((nq + nkv) / 8)), block 256: wave -> head index
// w = 8 * blockIdx.y + wave; w < nq -> Q head w, else KV head w - nq.
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_gqa_qk_norm_rope(const uint16_t* __restrict__ qg,
                                                           const uint16_t* __restrict__ k_raw,
                                                           const uint16_t* __restrict__ v_raw,
                                                           const uint16_t* __restrict__ q_norm_w,
                                                           const uint16_t* __restrict__ k_norm_w,
                                                           const int32_t* __restrict__ tok_pos,
                                                           const int32_t* __restrict__ tok_slot,
                                                           uint8_t* k_cache, uint8_t* v_cache,
                                                           const int32_t* __restrict__ page_table,
                                                           uint32_t max_pages, uint32_t page_tokens,
                                                           uint64_t page_stride,
                                                           uint16_t* __restrict__ q_out, uint16_t* __restrict__ gate_out,
                                                           uint32_t nq, uint32_t nkv, uint32_t rot, float theta,
                                                           float eps) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t w    = blockIdx.y * 8u + (threadIdx.x >> 5);
    const uint32_t t    = blockIdx.x;
    if (w >= nq + nkv) return;
    const int32_t  pos  = tok_pos[t];
    const bool     is_q = w < nq;
    const uint32_t hh   = is_q ? w : (w - nq);

    const uint16_t* src  = is_q ? (qg + (uint64_t(t) * nq + hh) * (2u * kGqaHd))
                                : (k_raw + (uint64_t(t) * nkv + hh) * kGqaHd);
    const uint16_t* nw   = is_q ? q_norm_w : k_norm_w;
    float x[8];
    float ss = 0.0f;
#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        x[m] = bf2f(src[lane + 32u * m]);
        ss   = fmaf(x[m], x[m], ss);
    }
    ss = wave32_sum(ss);
    const float r = 1.0f / sqrtf(ss / float(kGqaHd) + eps);
#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) x[m] = rA_f32((x[m] * r) * (1.0f + bf2f(nw[lane + 32u * m])));
    // RoPE pairs (lane, lane + 32) live in x[0], x[1] (rot == 64, validated on the host).
    rope_pair(x[0], x[1], lane, rot, theta, pos);

    if (is_q) {
        uint16_t*       qo = q_out + (uint64_t(t) * nq + hh) * kGqaHd;
        uint16_t*       go = gate_out + (uint64_t(t) * nq + hh) * kGqaHd;
        const uint16_t* gi = src + kGqaHd;
#pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            qo[lane + 32u * m] = f2bf_rne(x[m]);
            go[lane + 32u * m] = gi[lane + 32u * m];
        }
        return;
    }
    const int32_t slot = tok_slot[t];
    if (slot < 0 || pos < 0) return;
    uint16_t* kd = const_cast<uint16_t*>(kv_row(k_cache, page_table, max_pages, slot, pos, page_tokens, page_stride, nkv, hh));
    uint16_t* vd = const_cast<uint16_t*>(kv_row(v_cache, page_table, max_pages, slot, pos, page_tokens, page_stride, nkv, hh));
    const uint16_t* vs = v_raw + (uint64_t(t) * nkv + hh) * kGqaHd;
#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        kd[lane + 32u * m] = f2bf_rne(x[m]);
        vd[lane + 32u * m] = vs[lane + 32u * m];
    }
}

// ---------------------------------------------------------------------------------------------------------
// Paged attention * sigmoid(gate). grid (T, nkv), block (nq / nkv) * 32: wave -> Q head of this KV head.
// Lane owns dims [8 lane, 8 lane + 8). `sel == nullptr` => implicit dense list [0, pos].
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_gqa_attn_ref(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                                                       const uint8_t* __restrict__ k_cache,
                                                       const uint8_t* __restrict__ v_cache,
                                                       const int32_t* __restrict__ page_table, uint32_t max_pages,
                                                       uint32_t page_tokens, uint64_t page_stride,
                                                       const int32_t* __restrict__ tok_pos,
                                                       const int32_t* __restrict__ tok_slot,
                                                       const int32_t* __restrict__ sel, const int32_t* __restrict__ sel_count,
                                                       uint32_t sel_stride, uint16_t* __restrict__ out,
                                                       uint32_t nq, uint32_t nkv) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t    = blockIdx.x;
    const uint32_t kvh  = blockIdx.y;
    const uint32_t hq   = kvh * (nq / nkv) + (threadIdx.x >> 5);
    const int32_t  pos  = tok_pos[t];
    const int32_t  slot = tok_slot[t];
    const uint64_t qo   = (uint64_t(t) * nq + hq) * kGqaHd + lane * 8u;

    const int32_t count = (slot < 0 || pos < 0) ? 0 : ((sel != nullptr) ? sel_count[t] : (pos + 1));

    float qv[8];
    {
        const uint4 u = *reinterpret_cast<const uint4*>(q + qo);
        qv[0] = bf_lo(u.x); qv[1] = bf_hi(u.x); qv[2] = bf_lo(u.y); qv[3] = bf_hi(u.y);
        qv[4] = bf_lo(u.z); qv[5] = bf_hi(u.z); qv[6] = bf_lo(u.w); qv[7] = bf_hi(u.w);
    }
    float acc[8];
#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) acc[m] = 0.0f;
    float mx = __uint_as_float(0xFF800000u);  // -inf
    float l  = 0.0f;

    for (int32_t i = 0; i < count; ++i) {
        const int32_t   j  = (sel != nullptr) ? sel[uint64_t(t) * sel_stride + uint32_t(i)] : i;
        const uint16_t* kr = kv_row(k_cache, page_table, max_pages, slot, j, page_tokens, page_stride, nkv, kvh);
        const uint16_t* vr = kv_row(v_cache, page_table, max_pages, slot, j, page_tokens, page_stride, nkv, kvh);
        const uint4 ku = *reinterpret_cast<const uint4*>(kr + lane * 8u);
        float p = qv[0] * bf_lo(ku.x);
        p = fmaf(qv[1], bf_hi(ku.x), p);
        p = fmaf(qv[2], bf_lo(ku.y), p);
        p = fmaf(qv[3], bf_hi(ku.y), p);
        p = fmaf(qv[4], bf_lo(ku.z), p);
        p = fmaf(qv[5], bf_hi(ku.z), p);
        p = fmaf(qv[6], bf_lo(ku.w), p);
        p = fmaf(qv[7], bf_hi(ku.w), p);
        const float s     = wave32_sum(p) * 0.0625f;  // 1 / sqrt(256), exact
        const float m_new = fmaxf(mx, s);
        const float corr  = expf(mx - m_new);
        const float e     = expf(s - m_new);
        l  = l * corr + e;
        mx = m_new;
        const uint4 vu = *reinterpret_cast<const uint4*>(vr + lane * 8u);
        acc[0] = acc[0] * corr + e * bf_lo(vu.x);
        acc[1] = acc[1] * corr + e * bf_hi(vu.x);
        acc[2] = acc[2] * corr + e * bf_lo(vu.y);
        acc[3] = acc[3] * corr + e * bf_hi(vu.y);
        acc[4] = acc[4] * corr + e * bf_lo(vu.z);
        acc[5] = acc[5] * corr + e * bf_hi(vu.z);
        acc[6] = acc[6] * corr + e * bf_lo(vu.w);
        acc[7] = acc[7] * corr + e * bf_hi(vu.w);
    }

    const uint4 gu = *reinterpret_cast<const uint4*>(gate + qo);
    float gv[8];
    gv[0] = bf_lo(gu.x); gv[1] = bf_hi(gu.x); gv[2] = bf_lo(gu.y); gv[3] = bf_hi(gu.y);
    gv[4] = bf_lo(gu.z); gv[5] = bf_hi(gu.z); gv[6] = bf_lo(gu.w); gv[7] = bf_hi(gu.w);
    float o[8];
#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) o[m] = ((l > 0.0f) ? (acc[m] / l) : 0.0f) * sigmoid_f32(gv[m]);
    *reinterpret_cast<uint4*>(out + qo) =
        make_uint4(bf_pack2(o[0], o[1]), bf_pack2(o[2], o[3]), bf_pack2(o[4], o[5]), bf_pack2(o[6], o[7]));
}

// ---------------------------------------------------------------------------------------------------------
// Split-K attention (Class X). A row's list of `count` positions is cut into n_split <= 9 row-local splits
// (a pure function of `count`, never of T / R / the host). Split kernel: grid (T, nkv, 9), block (nq / nkv) * 32;
// the Q heads of one KV head share every 32-position K/V tile staged in LDS (one global read per KV head instead
// of per Q head). K and V time-share one LDS tile buffer (K -> scores -> barrier -> V -> PV; ~25.3 KB LDS total)
// and the tile's 32 KV row offsets are resolved once (one page-table lookup per position) into s_kv_off.
// Within a tile lane r of wave w computes s_r = q_w . K[r] (fixed 4-chain FMA order, no cross-lane
// reduction), the tile softmax update is one wave32 max / sum, and P V walks the tile in ascending position with
// the lane owning dims [8 lane, 8 lane + 8). Combine kernel: grid (T, nq), block 32, merges splits in ascending order.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kGqaTile    = 32u;
constexpr uint32_t kGqaRowLds  = kGqaHd + 8u;     // bf16 elements per LDS row (528 B)
constexpr uint32_t kGqaPartRow = kGqaHd + 2u;     // F32 per (t, hq, split): 256 acc + m + l
constexpr uint32_t kGqaMaxR    = 8u;              // max Q heads per KV head

__device__ __forceinline__ void gqa_split_geometry(uint32_t count, uint32_t& kS, uint32_t& n_split) {
    kS = (count <= 256u * kQ4GqaMaxSplits)
             ? 256u
             : ((((count + kQ4GqaMaxSplits - 1u) / kQ4GqaMaxSplits) + 31u) & ~31u);
    n_split = (count + kS - 1u) / kS;
}

__device__ __forceinline__ float wave32_max_f(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    return v;
}

__global__ __launch_bounds__(256) void k_gqa_attn_split(const uint16_t* __restrict__ q,
                                                         const uint8_t* __restrict__ k_cache,
                                                         const uint8_t* __restrict__ v_cache,
                                                         const int32_t* __restrict__ page_table, uint32_t max_pages,
                                                         uint32_t page_tokens, uint64_t page_stride,
                                                         const int32_t* __restrict__ tok_pos,
                                                         const int32_t* __restrict__ tok_slot,
                                                         const int32_t* __restrict__ sel,
                                                         const int32_t* __restrict__ sel_count, uint32_t sel_stride,
                                                         float* __restrict__ part, uint32_t T, uint32_t nq,
                                                         uint32_t nkv) {
    // K/V union: the tile's K rows live here until every wave has its scores, then the V rows overwrite them.
    __shared__ __attribute__((aligned(16))) uint16_t s_kv[kGqaTile * kGqaRowLds];
    __shared__ float    s_q[kGqaMaxR * kGqaHd];
    __shared__ uint64_t s_kv_off[kGqaTile];  // per-tile KV row byte offsets (shared by the K and V caches)

    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;
    const uint32_t kvh   = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t ratio = nq / nkv;
    const uint32_t hq    = kvh * ratio + w;
    const int32_t  pos   = tok_pos[t];
    const int32_t  slot  = tok_slot[t];
    const int32_t  count = (slot < 0 || pos < 0) ? 0 : ((sel != nullptr) ? sel_count[t] : (pos + 1));
    float* const   prow  = part + ((uint64_t(t) * nq + hq) * kQ4GqaMaxSplits + split) * kGqaPartRow;

    if (count <= 0) {  // block-uniform
        if (split == 0u) {
#pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) prow[lane * 8u + m] = 0.0f;
            if (lane == 0u) {
                prow[kGqaHd]      = __uint_as_float(0xFF800000u);
                prow[kGqaHd + 1u] = 0.0f;
            }
        }
        return;
    }
    uint32_t kS, n_split;
    gqa_split_geometry(uint32_t(count), kS, n_split);
    if (split >= n_split) return;  // block-uniform
    const uint32_t start = split * kS;
    const uint32_t end   = min(uint32_t(count), start + kS);
    // sel is an ascending unique list inside [0, pos]: count == pos + 1 <=> the list is exactly [0 .. pos].
    const bool dense_pfx = (sel == nullptr) || (count == pos + 1);
    const int32_t* const selt = (sel != nullptr) ? (sel + uint64_t(t) * sel_stride) : nullptr;
    const bool     pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t pt_mask   = page_tokens - 1u;

    for (uint32_t i = tid; i < ratio * kGqaHd; i += blockDim.x) {
        s_q[i] = bf2f(q[(uint64_t(t) * nq + uint64_t(kvh) * ratio + (i >> 8)) * kGqaHd + (i & 255u)]);
    }

    float acc[8];
#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) acc[m] = 0.0f;
    float mx = __uint_as_float(0xFF800000u);  // -inf
    float l  = 0.0f;
    const float* const qw = &s_q[w * kGqaHd];

    for (uint32_t i0 = start; i0 < end; i0 += kGqaTile) {
        const uint32_t n_tile = min(kGqaTile, end - i0);
        // ---- one page-table lookup per tile position (blockDim >= 32 >= n_tile). The barrier also retires every
        //      wave's PV reads of the previous tile's V rows before s_kv / s_kv_off are overwritten. ----
        if (tid < n_tile) {
            const uint32_t j     = uint32_t(dense_pfx ? int32_t(i0 + tid) : selt[i0 + tid]);
            const uint32_t p_idx = pt_pow2 ? (j >> pt_shift) : (j / page_tokens);
            const uint32_t row   = pt_pow2 ? (j & pt_mask) : (j % page_tokens);
            const int32_t  page  = page_table[uint64_t(slot) * max_pages + p_idx];
            s_kv_off[tid]        = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * (kGqaHd * 2u);
        }
        q4_lds_barrier();
        // ---- stage K rows of this tile (coalesced 16 B loads; lane = 16 B chunk of a 512 B row) ----
        for (uint32_t idx = tid; idx < kGqaTile * 32u; idx += blockDim.x) {
            const uint32_t r = idx >> 5, c = idx & 31u;
            uint4 ku = make_uint4(0u, 0u, 0u, 0u);
            if (r < n_tile) ku = *(reinterpret_cast<const uint4*>(k_cache + s_kv_off[r]) + c);
            *reinterpret_cast<uint4*>(&s_kv[r * kGqaRowLds + c * 8u]) = ku;
        }
        q4_lds_barrier();

        // ---- scores: lane r <-> position i0 + r ----
        float s = __uint_as_float(0xFF800000u);
        if (lane < n_tile) {
            const uint4* kp = reinterpret_cast<const uint4*>(&s_kv[lane * kGqaRowLds]);
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
            for (uint32_t c = 0u; c < 32u; ++c) {
                const uint4 ku = kp[c];
                const float* qc = qw + c * 8u;
                p0 = fmaf(qc[0], bf_lo(ku.x), p0);
                p1 = fmaf(qc[1], bf_hi(ku.x), p1);
                p2 = fmaf(qc[2], bf_lo(ku.y), p2);
                p3 = fmaf(qc[3], bf_hi(ku.y), p3);
                p0 = fmaf(qc[4], bf_lo(ku.z), p0);
                p1 = fmaf(qc[5], bf_hi(ku.z), p1);
                p2 = fmaf(qc[6], bf_lo(ku.w), p2);
                p3 = fmaf(qc[7], bf_hi(ku.w), p3);
            }
            s = ((p0 + p1) + (p2 + p3)) * 0.0625f;  // 1 / sqrt(256), exact
        }
        const float m_new = fmaxf(mx, wave32_max_f(s));
        const float corr  = expf(mx - m_new);
        const float e     = (lane < n_tile) ? expf(s - m_new) : 0.0f;
        l  = l * corr + wave32_sum(e);
        mx = m_new;
#pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) acc[m] *= corr;
        // ---- every wave is done with the K rows: stage V into the same LDS buffer (same s_kv_off) ----
        q4_lds_barrier();
        for (uint32_t idx = tid; idx < kGqaTile * 32u; idx += blockDim.x) {
            const uint32_t r = idx >> 5, c = idx & 31u;
            uint4 vu = make_uint4(0u, 0u, 0u, 0u);
            if (r < n_tile) vu = *(reinterpret_cast<const uint4*>(v_cache + s_kv_off[r]) + c);
            *reinterpret_cast<uint4*>(&s_kv[r * kGqaRowLds + c * 8u]) = vu;
        }
        q4_lds_barrier();
        for (uint32_t j = 0u; j < n_tile; ++j) {
            const float  ej = __shfl(e, int(j), 32);
            const uint4  vu = *reinterpret_cast<const uint4*>(&s_kv[j * kGqaRowLds + lane * 8u]);
            acc[0] = fmaf(ej, bf_lo(vu.x), acc[0]);
            acc[1] = fmaf(ej, bf_hi(vu.x), acc[1]);
            acc[2] = fmaf(ej, bf_lo(vu.y), acc[2]);
            acc[3] = fmaf(ej, bf_hi(vu.y), acc[3]);
            acc[4] = fmaf(ej, bf_lo(vu.z), acc[4]);
            acc[5] = fmaf(ej, bf_hi(vu.z), acc[5]);
            acc[6] = fmaf(ej, bf_lo(vu.w), acc[6]);
            acc[7] = fmaf(ej, bf_hi(vu.w), acc[7]);
        }
        // No trailing barrier: the next tile's s_kv_off barrier orders these V reads before any LDS overwrite.
    }

#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) prow[lane * 8u + m] = acc[m];
    if (lane == 0u) {
        prow[kGqaHd]      = mx;
        prow[kGqaHd + 1u] = l;
    }
}

__global__ __launch_bounds__(32) void k_gqa_attn_combine(const uint16_t* __restrict__ gate,
                                                          const int32_t* __restrict__ tok_pos,
                                                          const int32_t* __restrict__ tok_slot,
                                                          const int32_t* __restrict__ sel_count,
                                                          const float* __restrict__ part, bool has_sel,
                                                          uint16_t* __restrict__ out, uint32_t T, uint32_t nq) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t hq   = blockIdx.y;
    const int32_t  pos  = tok_pos[t];
    const int32_t  slot = tok_slot[t];
    const int32_t  count = (slot < 0 || pos < 0) ? 0 : (has_sel ? sel_count[t] : (pos + 1));
    const uint64_t qo   = (uint64_t(t) * nq + hq) * kGqaHd + lane * 8u;

    float acc[8];
#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) acc[m] = 0.0f;
    float mx = __uint_as_float(0xFF800000u);  // -inf
    float l  = 0.0f;
    if (count > 0) {
        uint32_t kS, n_split;
        gqa_split_geometry(uint32_t(count), kS, n_split);
        for (uint32_t s = 0u; s < n_split; ++s) {
            const float* row = part + ((uint64_t(t) * nq + hq) * kQ4GqaMaxSplits + s) * kGqaPartRow;
            const float ms = row[kGqaHd], ls = row[kGqaHd + 1u];
            const float m_new = fmaxf(mx, ms);
            const float c0 = expf(mx - m_new), c1 = expf(ms - m_new);
            l = l * c0 + ls * c1;
#pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) acc[m] = acc[m] * c0 + c1 * row[lane * 8u + m];
            mx = m_new;
        }
    }
    const uint4 gu = *reinterpret_cast<const uint4*>(gate + qo);
    float gv[8];
    gv[0] = bf_lo(gu.x); gv[1] = bf_hi(gu.x); gv[2] = bf_lo(gu.y); gv[3] = bf_hi(gu.y);
    gv[4] = bf_lo(gu.z); gv[5] = bf_hi(gu.z); gv[6] = bf_lo(gu.w); gv[7] = bf_hi(gu.w);
    float o[8];
#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) o[m] = ((l > 0.0f) ? (acc[m] / l) : 0.0f) * sigmoid_f32(gv[m]);
    *reinterpret_cast<uint4*>(out + qo) =
        make_uint4(bf_pack2(o[0], o[1]), bf_pack2(o[2], o[3]), bf_pack2(o[4], o[5]), bf_pack2(o[6], o[7]));
}

// ---------------------------------------------------------------------------------------------------------
// QSA indexer norm + RoPE. grid (T), block 5 * 32: wave w < 4 -> iq head w, wave 4 -> ik.
// ---------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(160) void k_qsa_norm_rope(const uint16_t* __restrict__ iqk, const uint16_t* __restrict__ q_ln_w,
                                                       const uint16_t* __restrict__ k_ln_w,
                                                       const int32_t* __restrict__ tok_pos,
                                                       uint16_t* __restrict__ iq_out, uint16_t* __restrict__ ik_out,
                                                       uint32_t rot, float theta, float eps) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t w    = threadIdx.x >> 5;
    const uint32_t t    = blockIdx.x;
    const bool     is_q = w < kQsaNh;
    const uint16_t* src = iqk + uint64_t(t) * kQsaRow + w * kQsaHd;
    const uint16_t* nw  = is_q ? q_ln_w : k_ln_w;
    float x[4];
    float ss = 0.0f;
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        x[m] = bf2f(src[lane + 32u * m]);
        ss   = fmaf(x[m], x[m], ss);
    }
    ss = wave32_sum(ss);
    const float r = 1.0f / sqrtf(ss / float(kQsaHd) + eps);
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) x[m] = rA_f32((x[m] * r) * (1.0f + bf2f(nw[lane + 32u * m])));
    if (is_q) {
        rope_pair(x[0], x[1], lane, rot, theta, tok_pos[t]);
        uint16_t* dst = iq_out + (uint64_t(t) * kQsaNh + w) * kQsaHd;
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) dst[lane + 32u * m] = f2bf_rne(x[m]);
    } else {
        uint16_t* dst = ik_out + uint64_t(t) * kQsaHd;
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) dst[lane + 32u * m] = f2bf_rne(x[m]);
    }
}

// Batch row holding (slot, pos), or -1: tokens of a sequence are contiguous with ascending positions.
__device__ __forceinline__ int32_t batch_row_of(const int32_t* tok_slot, const int32_t* tok_pos, uint32_t T,
                                                uint32_t t, int32_t slot, int32_t pos_t, int32_t pos_q) {
    const int64_t idx = int64_t(t) - int64_t(pos_t - pos_q);
    if (idx < 0 || idx >= int64_t(T)) return -1;
    if (tok_slot[idx] != slot || tok_pos[idx] != pos_q) return -1;
    return static_cast<int32_t>(idx);
}

// Compress groups completed by this batch. grid (ceil(T / 8)), block 256: wave -> token t.
__global__ __launch_bounds__(256) void k_qsa_compress(const int32_t* __restrict__ tok_pos,
                                                      const int32_t* __restrict__ tok_slot,
                                                      const uint16_t* __restrict__ ik_out,
                                                      const uint8_t* __restrict__ pending, uint64_t pending_stride,
                                                      uint8_t* __restrict__ groups, uint64_t groups_stride,
                                                      uint32_t max_groups, uint32_t T, uint32_t rot, float theta) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t    = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (t >= T) return;
    const int32_t pos  = tok_pos[t];
    const int32_t slot = tok_slot[t];
    if (slot < 0 || pos < 0 || (uint32_t(pos) % kCmp) != kCmp - 1u) return;
    const uint32_t g = uint32_t(pos) / kCmp;
    if (g >= max_groups) return;
    const auto* pend = reinterpret_cast<const uint16_t*>(pending + uint64_t(slot) * pending_stride);
    float x[4];
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) x[m] = 0.0f;
    for (uint32_t qq = 0u; qq < kCmp; ++qq) {
        const int32_t   pq  = int32_t(g * kCmp + qq);
        const int32_t   row = batch_row_of(tok_slot, tok_pos, T, t, slot, pos, pq);
        const uint16_t* src = (row >= 0) ? (ik_out + uint64_t(row) * kQsaHd) : (pend + uint64_t((g * kCmp + qq) & (kRing - 1u)) * kQsaHd);
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) x[m] += bf2f(src[lane + 32u * m]);
    }
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) x[m] = rA_f32(x[m] * 0.25f);
    rope_pair(x[0], x[1], lane, rot, theta, int32_t(g * kCmp));
    auto* dst = reinterpret_cast<uint16_t*>(groups + uint64_t(slot) * groups_stride) + uint64_t(g) * kQsaHd;
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) dst[lane + 32u * m] = f2bf_rne(x[m]);
}

// Stash ik of trailing incomplete groups. grid (ceil(T / 8)), block 256: wave -> token t.
__global__ __launch_bounds__(256) void k_qsa_pending(const int32_t* __restrict__ tok_pos,
                                                     const int32_t* __restrict__ tok_slot,
                                                     const uint16_t* __restrict__ ik_out,
                                                     uint8_t* __restrict__ pending, uint64_t pending_stride, uint32_t T) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t    = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (t >= T) return;
    const int32_t pos  = tok_pos[t];
    const int32_t slot = tok_slot[t];
    if (slot < 0 || pos < 0 || (uint32_t(pos) % kCmp) == kCmp - 1u) return;
    // Skip only if a strictly later row with the same (pos & 7) in this segment overwrites it cleanly in-batch.
    if (batch_row_of(tok_slot, tok_pos, T, t, slot, pos, pos + int32_t(kRing)) >= 0) return;
    auto* dst = reinterpret_cast<uint16_t*>(pending + uint64_t(slot) * pending_stride) +
                uint64_t(uint32_t(pos) & (kRing - 1u)) * kQsaHd;
    const uint16_t* src = ik_out + uint64_t(t) * kQsaHd;
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) dst[lane + 32u * m] = src[lane + 32u * m];
}

// Scores for complete groups. grid (min(ceil(gbound / 8), 256), >= T), block 256: wave -> group g of token t,
// grid-stride over the groups (row t >= T are stall-avoidance padding rows and exit immediately).
constexpr uint32_t kScoreMaxBlocksX = 240u;  // 240 * 8 = 1920 waves avoids the 2048-wave stall window
__global__ __launch_bounds__(256) void k_qsa_score(const int32_t* __restrict__ tok_pos,
                                                   const int32_t* __restrict__ tok_slot,
                                                   const uint16_t* __restrict__ iq_out,
                                                   const uint8_t* __restrict__ groups, uint64_t groups_stride,
                                                   float* __restrict__ scores, uint32_t max_groups, uint32_t T) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t    = blockIdx.y;
    if (t >= T) return;
    const int32_t  pos  = tok_pos[t];
    const int32_t  slot = tok_slot[t];
    if (slot < 0 || pos < 0) return;
    const uint32_t L = uint32_t(pos) + 1u;
    if (L <= kSelCap) return;
    const uint32_t n_c    = L / kCmp;
    const uint32_t limit  = (n_c < max_groups) ? n_c : max_groups;
    const uint32_t stride = gridDim.x * 8u;
    uint32_t       g      = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (g >= limit) return;  // wave-uniform
    // iq[t, 0..kQsaNh-1, 4 lane .. 4 lane + 3] is loop-invariant: hold it in 2 * kQsaNh VGPRs (8 for kQsaNh == 4).
    static_assert(kQsaNh <= 8u, "k_qsa_score iq register hoist (2 * kQsaNh VGPRs) sized for <= 8 indexer heads");
    uint2 qu[kQsaNh];
#pragma unroll
    for (uint32_t hh = 0u; hh < kQsaNh; ++hh) {
        qu[hh] = *reinterpret_cast<const uint2*>(iq_out + (uint64_t(t) * kQsaNh + hh) * kQsaHd + lane * 4u);
    }
    const auto* keys = reinterpret_cast<const uint16_t*>(groups + uint64_t(slot) * groups_stride) + lane * 4u;
    uint2 ku = *reinterpret_cast<const uint2*>(keys + uint64_t(g) * kQsaHd);
    for (;;) {
        // Software prefetch of the next group's key slice (wave-uniform guard) while scoring the current one.
        const uint32_t g_nxt  = g + stride;
        uint2          ku_nxt = make_uint2(0u, 0u);
        if (g_nxt < limit) ku_nxt = *reinterpret_cast<const uint2*>(keys + uint64_t(g_nxt) * kQsaHd);
        const float k0 = bf_lo(ku.x), k1 = bf_hi(ku.x), k2 = bf_lo(ku.y), k3 = bf_hi(ku.y);
        float sc = 0.0f;
#pragma unroll
        for (uint32_t hh = 0u; hh < kQsaNh; ++hh) {
            float p = bf_lo(qu[hh].x) * k0;
            p = fmaf(bf_hi(qu[hh].x), k1, p);
            p = fmaf(bf_lo(qu[hh].y), k2, p);
            p = fmaf(bf_hi(qu[hh].y), k3, p);
            const float d = wave32_sum(p);
            sc += (d > 0.0f) ? d : 0.0f;
        }
        if (lane == 0u) scores[uint64_t(t) * max_groups + g] = sc / sqrtf(float(kQsaHd));
        if (g_nxt >= limit) break;  // wave-uniform
        g  = g_nxt;
        ku = ku_nxt;
    }
}

__device__ __forceinline__ uint32_t block_count(uint32_t v, uint32_t* red) {
    v = wave32_sum_u32(v);
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = v;
    q4_lds_barrier();
    uint32_t s = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kSelWaves; ++i) s += red[i];
    q4_lds_barrier();
    return s;
}

// Order key of a score (scores are >= 0; -0 / NaN canonicalize to 0).
__device__ __forceinline__ uint32_t score_key(float s) { return (s > 0.0f) ? __float_as_uint(s) : 0u; }

// Selection + ordered compaction. grid (T), block 256.
__global__ __launch_bounds__(kSelThreads) void k_qsa_select(const int32_t* __restrict__ tok_pos,
                                                            const int32_t* __restrict__ tok_slot,
                                                            const float* __restrict__ scores, uint32_t max_groups,
                                                            int32_t* __restrict__ sel, int32_t* __restrict__ sel_count) {
    static_assert(kSelThreads == 256u, "radix select: one histogram bin per thread");
    __shared__ uint32_t red[kSelWaves];
    __shared__ uint32_t wtot[kSelWaves];
    __shared__ uint32_t s_hist[256];   // 1 KB 8-bit radix histogram
    __shared__ uint32_t s_rsel[2];     // {selected digit, remaining rank}
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;
    const uint32_t t    = blockIdx.x;
    const int32_t  pos  = tok_pos[t];
    const int32_t  slot = tok_slot[t];
    int32_t*       out  = sel + uint64_t(t) * kSelCap;
    if (slot < 0 || pos < 0) {
        if (tid == 0u) sel_count[t] = 0;
        return;
    }
    const uint32_t L = uint32_t(pos) + 1u;
    if (L <= kSelCap) {  // exact dense: every causal token
        for (uint32_t i = tid; i < L; i += kSelThreads) out[i] = int32_t(i);
        if (tid == 0u) sel_count[t] = int32_t(L);
        return;
    }
    const uint32_t n_c_raw = L / kCmp;
    const uint32_t n_c     = n_c_raw < max_groups ? n_c_raw : max_groups;
    const uint32_t forced  = ((L % kCmp) == 0u) ? (n_c_raw - 1u) : 0xFFFFFFFFu;  // current group complete
    const uint32_t K       = kQ4QsaTopkGroups - ((forced != 0xFFFFFFFFu) ? 1u : 0u);
    const float*   sc      = scores + uint64_t(t) * max_groups;

    // (1) thr = K-th largest key among candidates (g < n_c, g != forced), via a 4-pass MSB-first 8-bit radix
    //     select (bytes 24, 16, 8, 0). Bit-identical to the 31-bit greedy descent "max v in [0, 2^31) with
    //     #{key >= v} >= K": keys are <= 0x7F800000 (bit 31 never set), so that maximum is the K-th largest key
    //     when C >= K >= 1, 0 when C < K (no candidate bit ever accepted), and 0x7FFFFFFF when K == 0 (every
    //     candidate bit accepted).
    uint32_t thr = 0u;
    if (K == 0u) {
        thr = 0x7FFFFFFFu;
    } else {
        uint32_t prefix = 0u;  // selected high bytes of thr
        uint32_t mask   = 0u;  // bytes of prefix fixed so far
        uint32_t k_rem  = K;   // rank of thr among keys matching prefix (1-based, from the top)
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t shift = 24u - 8u * pass;
            s_hist[tid] = 0u;
            q4_lds_barrier();
            for (uint32_t g = tid; g < n_c; g += kSelThreads) {
                if (g == forced) continue;
                const uint32_t k = score_key(sc[g]);
                if ((k & mask) == prefix) atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
            q4_lds_barrier();
            // Thread tid owns digit 255 - tid: an inclusive scan over tid counts keys with digit >= 255 - tid.
            const uint32_t digit = 255u - tid;
            const uint32_t h     = s_hist[digit];
            const uint32_t excl  = wave32_excl_scan_u32(h, lane);
            if (lane == 31u) wtot[wid] = excl + h;
            q4_lds_barrier();
            uint32_t before = 0u;
            uint32_t total  = 0u;
#pragma unroll
            for (uint32_t i = 0u; i < kSelWaves; ++i) {
                before += (i < wid) ? wtot[i] : 0u;
                total  += wtot[i];
            }
            const uint32_t cum_excl = before + excl;  // keys (matching prefix) with digit > this digit
            // Exactly one non-empty digit brackets k_rem whenever total >= k_rem.
            if (cum_excl < k_rem && k_rem <= cum_excl + h) {
                s_rsel[0] = digit;
                s_rsel[1] = k_rem - cum_excl;
            }
            q4_lds_barrier();
            if (total < k_rem) break;  // block-uniform; only possible in pass 0 (C < K) -> thr = 0
            prefix |= s_rsel[0] << shift;
            mask   |= 0xFFu << shift;
            k_rem   = s_rsel[1];
            if (pass == 3u) thr = prefix;
        }
    }
    // (2) ties at thr: keep the m lowest group indices -> bound I.
    uint32_t cgt = 0u;
    for (uint32_t g = tid; g < n_c; g += kSelThreads) cgt += (g != forced && score_key(sc[g]) > thr) ? 1u : 0u;
    const uint32_t m_ties = K - block_count(cgt, red);
    uint32_t lo = 0u;
    uint32_t hi = n_c;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        uint32_t c = 0u;
        for (uint32_t g = tid; g < mid; g += kSelThreads) c += (g != forced && score_key(sc[g]) == thr) ? 1u : 0u;
        if (block_count(c, red) >= m_ties) hi = mid;
        else                               lo = mid + 1u;
    }
    const uint32_t tie_bound = lo;

    // (3) ordered compaction of selected groups (ascending g), then the incomplete tail.
    uint32_t out_groups = 0u;
    for (uint32_t base = 0u; base < n_c; base += kSelThreads) {
        const uint32_t g = base + tid;
        uint32_t f = 0u;
        if (g < n_c) {
            const uint32_t k = score_key(sc[g]);
            f = (g == forced || k > thr || (k == thr && g < tie_bound)) ? 1u : 0u;
        }
        const uint32_t excl = wave32_excl_scan_u32(f, lane);
        if (lane == 31u) wtot[wid] = excl + f;
        q4_lds_barrier();
        uint32_t before = 0u;
        uint32_t total  = 0u;
#pragma unroll
        for (uint32_t i = 0u; i < kSelWaves; ++i) {
            before += (i < wid) ? wtot[i] : 0u;
            total  += wtot[i];
        }
        q4_lds_barrier();
        if (f != 0u) {
            const uint32_t slot_i = out_groups + before + excl;
#pragma unroll
            for (uint32_t qq = 0u; qq < kCmp; ++qq) out[slot_i * kCmp + qq] = int32_t(g * kCmp + qq);
        }
        out_groups += total;
    }
    const uint32_t tail0 = n_c_raw * kCmp;
    const uint32_t ntail = L - tail0;  // 0..3 (0 when the current group is complete)
    if (tid < ntail) out[out_groups * kCmp + tid] = int32_t(tail0 + tid);
    if (tid == 0u) sel_count[t] = int32_t(out_groups * kCmp + ntail);
}

// Optimized QSA score (MAGNETO_Q4_QSA_7B_OPT, default 1): 16 lanes per group (2 groups/wave, 16 groups/block),
// 16 B uint4 loads of iq_out and ik_groups, group16_sum (4 shuffles/head), and 2x fewer blocks at pf4k.
__global__ __launch_bounds__(256) void k_qsa_score_opt(const int32_t* __restrict__ tok_pos,
                                                       const int32_t* __restrict__ tok_slot,
                                                       const uint16_t* __restrict__ iq_out,
                                                       const uint8_t* __restrict__ groups, uint64_t groups_stride,
                                                       float* __restrict__ scores, uint32_t max_groups, uint32_t T) {
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t sub   = lane & 15u;
    const uint32_t half  = lane >> 4;
    const uint32_t t     = blockIdx.y;
    if (t >= T) return;
    const int32_t  pos   = tok_pos[t];
    const int32_t  slot  = tok_slot[t];
    if (slot < 0 || pos < 0) return;
    const uint32_t L     = uint32_t(pos) + 1u;
    if (L <= kSelCap) return;
    const uint32_t n_c    = L / kCmp;
    const uint32_t limit  = (n_c < max_groups) ? n_c : max_groups;
    const uint32_t stride = gridDim.x * 16u;
    uint32_t       g      = (blockIdx.x * 8u + (threadIdx.x >> 5)) * 2u + half;
    if (g >= limit) return;  // half-wave uniform (group16_sum never crosses 16-lane boundary)

    static_assert(kQsaNh <= 8u, "k_qsa_score_opt iq register hoist sized for <= 8 indexer heads");
    uint4 qu[kQsaNh];
#pragma unroll
    for (uint32_t hh = 0u; hh < kQsaNh; ++hh) {
        qu[hh] = *reinterpret_cast<const uint4*>(iq_out + (uint64_t(t) * kQsaNh + hh) * kQsaHd + sub * 8u);
    }
    const auto* keys = reinterpret_cast<const uint16_t*>(groups + uint64_t(slot) * groups_stride) + sub * 8u;
    uint4 ku = *reinterpret_cast<const uint4*>(keys + uint64_t(g) * kQsaHd);
    for (;;) {
        const uint32_t g_nxt  = g + stride;
        uint4          ku_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (g_nxt < limit) ku_nxt = *reinterpret_cast<const uint4*>(keys + uint64_t(g_nxt) * kQsaHd);
        const float k0 = bf_lo(ku.x), k1 = bf_hi(ku.x), k2 = bf_lo(ku.y), k3 = bf_hi(ku.y);
        const float k4 = bf_lo(ku.z), k5 = bf_hi(ku.z), k6 = bf_lo(ku.w), k7 = bf_hi(ku.w);
        float sc = 0.0f;
#pragma unroll
        for (uint32_t hh = 0u; hh < kQsaNh; ++hh) {
            float p = bf_lo(qu[hh].x) * k0;
            p = fmaf(bf_hi(qu[hh].x), k1, p);
            p = fmaf(bf_lo(qu[hh].y), k2, p);
            p = fmaf(bf_hi(qu[hh].y), k3, p);
            p = fmaf(bf_lo(qu[hh].z), k4, p);
            p = fmaf(bf_hi(qu[hh].z), k5, p);
            p = fmaf(bf_lo(qu[hh].w), k6, p);
            p = fmaf(bf_hi(qu[hh].w), k7, p);
            const float d = group16_sum(p);
            sc += (d > 0.0f) ? d : 0.0f;
        }
        if (sub == 0u) scores[uint64_t(t) * max_groups + g] = sc / sqrtf(float(kQsaHd));
        if (g_nxt >= limit) break;  // half-wave uniform
        g  = g_nxt;
        ku = ku_nxt;
    }
}

// Optimized deterministic QSA select (MAGNETO_Q4_QSA_7B_OPT, default 1):
//   - Preserves L <= 2051 exact-dense invariant verbatim.
//   - Caches score_key(sc[g]) in 16 KiB LDS s_keys[4096] for n_c <= 4096 (up to 16K ctx) -> 1 global pass instead of 17+.
//   - Clears s_hist during read-out (13 radix barriers vs 17), counts cgt + ceq together and skips binary search
//     when m_ties == 0 or m_ties >= ceq (0 barriers instead of 24), uses 1-pass LDS chunk scan for 0 < m_ties < ceq,
//     and ping-pongs wtot[2][8] in compaction (1 barrier/chunk instead of 2). Bit-identical to k_qsa_select.
constexpr uint32_t kSelLdsCap = 4096u;
__global__ __launch_bounds__(kSelThreads) void k_qsa_select_opt(const int32_t* __restrict__ tok_pos,
                                                                const int32_t* __restrict__ tok_slot,
                                                                const float* __restrict__ scores, uint32_t max_groups,
                                                                int32_t* __restrict__ sel,
                                                                int32_t* __restrict__ sel_count) {
    static_assert(kSelThreads == 256u, "radix select: one histogram bin per thread");
    __shared__ uint32_t s_keys[kSelLdsCap];  // 16,384 B
    __shared__ uint32_t red[kSelWaves];       //     32 B
    __shared__ uint32_t wtot[2][kSelWaves];   //     64 B
    __shared__ uint32_t s_hist[256];          //  1,024 B
    __shared__ uint32_t s_rsel[2];            //      8 B
    __shared__ uint32_t s_tie_bound;          //      4 B
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;
    const uint32_t t    = blockIdx.x;
    const int32_t  pos  = tok_pos[t];
    const int32_t  slot = tok_slot[t];
    int32_t*       out  = sel + uint64_t(t) * kSelCap;
    if (slot < 0 || pos < 0) {
        if (tid == 0u) sel_count[t] = 0;
        return;
    }
    const uint32_t L = uint32_t(pos) + 1u;
    if (L <= kSelCap) {  // exact dense: every causal token
        for (uint32_t i = tid; i < L; i += kSelThreads) out[i] = int32_t(i);
        if (tid == 0u) sel_count[t] = int32_t(L);
        return;
    }
    const uint32_t n_c_raw = L / kCmp;
    const uint32_t n_c     = n_c_raw < max_groups ? n_c_raw : max_groups;
    const uint32_t forced  = ((L % kCmp) == 0u) ? (n_c_raw - 1u) : 0xFFFFFFFFu;
    const uint32_t K       = kQ4QsaTopkGroups - ((forced != 0xFFFFFFFFu) ? 1u : 0u);
    const float*   sc      = scores + uint64_t(t) * max_groups;
    const bool     use_lds = (n_c <= kSelLdsCap);

    if (use_lds) {
        for (uint32_t g = tid; g < n_c; g += kSelThreads) s_keys[g] = score_key(sc[g]);
    }
    s_hist[tid] = 0u;
    if (tid == 0u) s_tie_bound = n_c;
    q4_lds_barrier();

    auto key_at = [&](uint32_t g) -> uint32_t { return use_lds ? s_keys[g] : score_key(sc[g]); };

    // (1) 4-pass MSB-first 8-bit radix select.
    uint32_t thr = 0u;
    if (K == 0u) {
        thr = 0x7FFFFFFFu;
    } else {
        uint32_t prefix = 0u;
        uint32_t mask   = 0u;
        uint32_t k_rem  = K;
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t shift = 24u - 8u * pass;
            for (uint32_t g = tid; g < n_c; g += kSelThreads) {
                if (g == forced) continue;
                const uint32_t k = key_at(g);
                if ((k & mask) == prefix) atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
            q4_lds_barrier();
            const uint32_t digit = 255u - tid;
            const uint32_t h     = s_hist[digit];
            s_hist[digit]        = 0u;  // zero for the next pass before end-of-pass barrier
            const uint32_t excl  = wave32_excl_scan_u32(h, lane);
            if (lane == 31u) wtot[0][wid] = excl + h;
            q4_lds_barrier();
            uint32_t before = 0u;
            uint32_t total  = 0u;
#pragma unroll
            for (uint32_t i = 0u; i < kSelWaves; ++i) {
                before += (i < wid) ? wtot[0][i] : 0u;
                total  += wtot[0][i];
            }
            const uint32_t cum_excl = before + excl;
            if (cum_excl < k_rem && k_rem <= cum_excl + h) {
                s_rsel[0] = digit;
                s_rsel[1] = k_rem - cum_excl;
            }
            q4_lds_barrier();
            if (total < k_rem) break;
            prefix |= s_rsel[0] << shift;
            mask   |= 0xFFu << shift;
            k_rem   = s_rsel[1];
            if (pass == 3u) thr = prefix;
        }
    }

    // (2) Single-pass cgt + ceq count -> fast tie_bound (skip binary search when m_ties == 0 or >= ceq).
    uint32_t cgt = 0u;
    uint32_t ceq = 0u;
    for (uint32_t g = tid; g < n_c; g += kSelThreads) {
        if (g != forced) {
            const uint32_t k = key_at(g);
            cgt += (k > thr) ? 1u : 0u;
            ceq += (k == thr) ? 1u : 0u;
        }
    }
    const uint32_t cgt_w = wave32_sum_u32(cgt);
    const uint32_t ceq_w = wave32_sum_u32(ceq);
    if (lane == 0u) {
        red[wid]     = cgt_w;
        wtot[0][wid] = ceq_w;
    }
    q4_lds_barrier();
    uint32_t total_gt = 0u;
    uint32_t total_eq = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kSelWaves; ++i) {
        total_gt += red[i];
        total_eq += wtot[0][i];
    }
    q4_lds_barrier();

    const uint32_t m_ties = (K > total_gt) ? (K - total_gt) : 0u;
    uint32_t       tie_bound = 0u;
    if (m_ties == 0u) {
        tie_bound = 0u;
    } else if (m_ties >= total_eq) {
        tie_bound = n_c;
    } else if (use_lds) {
        uint32_t eq_so_far = 0u;
        for (uint32_t base = 0u, iter = 0u; base < n_c; base += kSelThreads, ++iter) {
            const uint32_t g     = base + tid;
            const uint32_t is_eq = (g < n_c && g != forced && s_keys[g] == thr) ? 1u : 0u;
            const uint32_t excl  = wave32_excl_scan_u32(is_eq, lane);
            if (lane == 31u) wtot[iter & 1u][wid] = excl + is_eq;
            q4_lds_barrier();
            uint32_t before   = 0u;
            uint32_t chunk_eq = 0u;
#pragma unroll
            for (uint32_t i = 0u; i < kSelWaves; ++i) {
                before   += (i < wid) ? wtot[iter & 1u][i] : 0u;
                chunk_eq += wtot[iter & 1u][i];
            }
            if (eq_so_far < m_ties && m_ties <= eq_so_far + chunk_eq) {
                if (is_eq != 0u && eq_so_far + before + excl + 1u == m_ties) s_tie_bound = g + 1u;
                break;
            }
            eq_so_far += chunk_eq;
        }
        q4_lds_barrier();
        tie_bound = s_tie_bound;
    } else {
        uint32_t lo = 0u;
        uint32_t hi = n_c;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            uint32_t       c   = 0u;
            for (uint32_t g = tid; g < mid; g += kSelThreads) c += (g != forced && score_key(sc[g]) == thr) ? 1u : 0u;
            if (block_count(c, red) >= m_ties) hi = mid;
            else                               lo = mid + 1u;
        }
        tie_bound = lo;
    }

    // (3) Ordered compaction with ping-pong wtot[2][8] (1 barrier per 256-group chunk).
    uint32_t out_groups = 0u;
    for (uint32_t base = 0u, iter = 0u; base < n_c; base += kSelThreads, ++iter) {
        const uint32_t g = base + tid;
        uint32_t       f = 0u;
        if (g < n_c) {
            const uint32_t k = key_at(g);
            f                = (g == forced || k > thr || (k == thr && g < tie_bound)) ? 1u : 0u;
        }
        const uint32_t excl = wave32_excl_scan_u32(f, lane);
        if (lane == 31u) wtot[iter & 1u][wid] = excl + f;
        q4_lds_barrier();
        uint32_t before = 0u;
        uint32_t total  = 0u;
#pragma unroll
        for (uint32_t i = 0u; i < kSelWaves; ++i) {
            before += (i < wid) ? wtot[iter & 1u][i] : 0u;
            total  += wtot[iter & 1u][i];
        }
        if (f != 0u) {
            const uint32_t slot_i = out_groups + before + excl;
#pragma unroll
            for (uint32_t qq = 0u; qq < kCmp; ++qq) out[slot_i * kCmp + qq] = int32_t(g * kCmp + qq);
        }
        out_groups += total;
    }
    const uint32_t tail0 = n_c_raw * kCmp;
    const uint32_t ntail = L - tail0;
    if (tid < ntail) out[out_groups * kCmp + tid] = int32_t(tail0 + tid);
    if (tid == 0u) sel_count[t] = int32_t(out_groups * kCmp + ntail);
}

std::atomic<int> g_qsa_7b_opt_override{-1};

bool qsa_7b_opt_enabled() noexcept {
    const int ov = g_qsa_7b_opt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_QSA_7B_OPT");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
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

Status bad(const char* what) { return Status::Err(ErrorCode::InvalidArgument, std::string("qwen4_gqa_qsa: ") + what); }

bool fits(const DeviceView& v, uint64_t bytes) { return v.dev_ptr != nullptr && v.size >= bytes; }

bool aligned16(const DeviceView& v) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & 15u) == 0u; }

Status check_tokens(const Q4Batch& b) {
    if (b.num_tokens > 0x7FFFFFFFu) return bad("num_tokens too large");
    if (!fits(b.tok_pos, uint64_t(b.num_tokens) * 4u) || !fits(b.tok_slot, uint64_t(b.num_tokens) * 4u)) {
        return bad("tok_pos / tok_slot too small");
    }
    return Status::Ok();
}

Status check_gqa(const GqaDims& d, const PagedKvView& kv) {
    if (d.head_dim != kGqaHd) return bad("GQA head_dim must be 256");
    if (d.rotary_dim != kQ4RotaryDim) return bad("GQA rotary_dim must be 64");
    if (d.num_q_heads == 0u || d.num_kv_heads == 0u || (d.num_q_heads % d.num_kv_heads) != 0u ||
        d.num_q_heads / d.num_kv_heads > 8u || d.num_kv_heads > 65535u) {
        return bad("GQA head counts invalid (need nq % nkv == 0 and nq / nkv <= 8)");
    }
    if (kv.k.dev_ptr == nullptr || kv.v.dev_ptr == nullptr || kv.page_table.dev_ptr == nullptr) return bad("KV view null");
    if (kv.page_tokens == 0u || kv.max_pages == 0u) return bad("page_tokens / max_pages must be non-zero");
    if (kv.page_stride_bytes < uint64_t(kv.page_tokens) * d.num_kv_heads * kGqaHd * 2u ||
        (kv.page_stride_bytes % 16u) != 0u || !aligned16(kv.k) || !aligned16(kv.v)) {
        return bad("KV page stride too small / unaligned");
    }
    return Status::Ok();
}

Status check_attn_args(const Q4Batch& batch, const GqaDims& dims, const DeviceView& q, const DeviceView& gate,
                       const PagedKvView& kv, const DeviceView& out) {
    Status s = check_tokens(batch);
    if (!s.ok()) return s;
    s = check_gqa(dims, kv);
    if (!s.ok()) return s;
    const uint64_t n = uint64_t(batch.num_tokens) * dims.num_q_heads * kGqaHd * 2u;
    if (!fits(q, n) || !fits(gate, n) || !fits(out, n)) return bad("q/gate/out too small");
    if (!aligned16(q) || !aligned16(gate) || !aligned16(out)) return bad("q/gate/out must be 16 B aligned");
    return Status::Ok();
}

// Class X split-K path (split kernel + ascending-split combine). `sel == nullptr` => implicit dense list [0, pos].
Status launch_attn_split(HipStream& stream, const Q4Batch& batch, const GqaDims& dims, const DeviceView& q,
                         const DeviceView& gate, const PagedKvView& kv, const int32_t* sel, const int32_t* sel_count,
                         uint32_t sel_stride, const DeviceView& out, const DeviceView& workspace) {
    if (batch.num_tokens == 0u) return Status::Ok();
    Status s = check_attn_args(batch, dims, q, gate, kv, out);
    if (!s.ok()) return s;
    if (!fits(workspace, gqa_attn_workspace_bytes(batch.num_tokens, dims))) return bad("split-K workspace too small");
    if (!aligned16(workspace)) return bad("split-K workspace must be 16 B aligned");
    const uint32_t T     = batch.num_tokens;
    const uint32_t ratio = dims.num_q_heads / dims.num_kv_heads;
    const auto     st    = static_cast<hipStream_t>(stream.native_handle());
    const auto*    pos   = static_cast<const int32_t*>(batch.tok_pos.dev_ptr);
    const auto*    slot  = static_cast<const int32_t*>(batch.tok_slot.dev_ptr);
    auto*          part  = static_cast<float*>(workspace.dev_ptr);
    // Padded rows (x) avoid the 2048*k +- 64 wave stall windows; they exit on the device (t >= T).
    const uint32_t gx = detail::moe_grid_avoid_stall(uint64_t(dims.num_kv_heads) * kQ4GqaMaxSplits, T, ratio);
    hipLaunchKernelGGL(k_gqa_attn_split, dim3(gx, dims.num_kv_heads, kQ4GqaMaxSplits), dim3(ratio * 32u), 0, st,
                       static_cast<const uint16_t*>(q.dev_ptr), static_cast<const uint8_t*>(kv.k.dev_ptr),
                       static_cast<const uint8_t*>(kv.v.dev_ptr), static_cast<const int32_t*>(kv.page_table.dev_ptr),
                       kv.max_pages, kv.page_tokens, kv.page_stride_bytes, pos, slot, sel, sel_count, sel_stride, part,
                       T, dims.num_q_heads, dims.num_kv_heads);
    s = hip_err(hipGetLastError(), "k_gqa_attn_split");
    if (!s.ok()) return s;
    const uint32_t gc = detail::moe_grid_avoid_stall(dims.num_q_heads, T, 1u);
    hipLaunchKernelGGL(k_gqa_attn_combine, dim3(gc, dims.num_q_heads), dim3(32), 0, st,
                       static_cast<const uint16_t*>(gate.dev_ptr), pos, slot, sel_count, static_cast<const float*>(part),
                       sel != nullptr, static_cast<uint16_t*>(out.dev_ptr), T, dims.num_q_heads);
    return hip_err(hipGetLastError(), "k_gqa_attn_combine");
}

// Serial reference kernel (one wave per (token, Q head)).
Status launch_attn(HipStream& stream, const Q4Batch& batch, const GqaDims& dims, const DeviceView& q,
                   const DeviceView& gate, const PagedKvView& kv, const int32_t* sel, const int32_t* sel_count,
                   uint32_t sel_stride, const DeviceView& out) {
    if (batch.num_tokens == 0u) return Status::Ok();
    const Status s = check_attn_args(batch, dims, q, gate, kv, out);
    if (!s.ok()) return s;
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_gqa_attn_ref, dim3(batch.num_tokens, dims.num_kv_heads),
                       dim3((dims.num_q_heads / dims.num_kv_heads) * 32u), 0, st,
                       static_cast<const uint16_t*>(q.dev_ptr), static_cast<const uint16_t*>(gate.dev_ptr),
                       static_cast<const uint8_t*>(kv.k.dev_ptr), static_cast<const uint8_t*>(kv.v.dev_ptr),
                       static_cast<const int32_t*>(kv.page_table.dev_ptr), kv.max_pages, kv.page_tokens,
                       kv.page_stride_bytes, static_cast<const int32_t*>(batch.tok_pos.dev_ptr),
                       static_cast<const int32_t*>(batch.tok_slot.dev_ptr), sel, sel_count, sel_stride,
                       static_cast<uint16_t*>(out.dev_ptr), dims.num_q_heads, dims.num_kv_heads);
    return hip_err(hipGetLastError(), "k_gqa_attn");
}

} // namespace

Status launch_gqa_split_q_gate_rope(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                    const DeviceView& qg, const DeviceView& k_raw, const DeviceView& v_raw,
                                    const DeviceView& q_norm_w, const DeviceView& k_norm_w,
                                    const PagedKvView& kv, const DeviceView& q_out, const DeviceView& gate_out,
                                    float eps) {
    if (batch.num_tokens == 0u) return Status::Ok();
    Status s = check_tokens(batch);
    if (!s.ok()) return s;
    s = check_gqa(dims, kv);
    if (!s.ok()) return s;
    const uint64_t T = batch.num_tokens;
    if (!fits(qg, T * dims.num_q_heads * 2u * kGqaHd * 2u)) return bad("qg too small");
    if (!fits(k_raw, T * dims.num_kv_heads * kGqaHd * 2u) || !fits(v_raw, T * dims.num_kv_heads * kGqaHd * 2u)) {
        return bad("k_raw / v_raw too small");
    }
    if (!fits(q_norm_w, kGqaHd * 2u) || !fits(k_norm_w, kGqaHd * 2u)) return bad("q/k norm weights too small");
    if (!fits(q_out, T * dims.num_q_heads * kGqaHd * 2u) || !fits(gate_out, T * dims.num_q_heads * kGqaHd * 2u)) {
        return bad("q_out / gate_out too small");
    }
    const auto st = static_cast<hipStream_t>(stream.native_handle());
    hipLaunchKernelGGL(k_gqa_qk_norm_rope, dim3(batch.num_tokens, (dims.num_q_heads + dims.num_kv_heads + 7u) / 8u),
                       dim3(256), 0, st, static_cast<const uint16_t*>(qg.dev_ptr), static_cast<const uint16_t*>(k_raw.dev_ptr),
                       static_cast<const uint16_t*>(v_raw.dev_ptr), static_cast<const uint16_t*>(q_norm_w.dev_ptr),
                       static_cast<const uint16_t*>(k_norm_w.dev_ptr),
                       static_cast<const int32_t*>(batch.tok_pos.dev_ptr),
                       static_cast<const int32_t*>(batch.tok_slot.dev_ptr), static_cast<uint8_t*>(kv.k.dev_ptr),
                       static_cast<uint8_t*>(kv.v.dev_ptr), static_cast<const int32_t*>(kv.page_table.dev_ptr),
                       kv.max_pages, kv.page_tokens, kv.page_stride_bytes, static_cast<uint16_t*>(q_out.dev_ptr),
                       static_cast<uint16_t*>(gate_out.dev_ptr), dims.num_q_heads, dims.num_kv_heads,
                       dims.rotary_dim, dims.rope_theta, eps);
    return hip_err(hipGetLastError(), "launch_gqa_split_q_gate_rope");
}

namespace {
Status check_sel(const Q4Batch& batch, const DeviceView& sel_idx, const DeviceView& sel_count, uint32_t sel_stride) {
    if (sel_stride == 0u) return bad("sel_stride must be non-zero");
    if (!fits(sel_idx, uint64_t(batch.num_tokens) * sel_stride * 4u) ||
        !fits(sel_count, uint64_t(batch.num_tokens) * 4u)) {
        return bad("sel_idx / sel_count too small");
    }
    return Status::Ok();
}
} // namespace

Status launch_gqa_paged_attn_gate(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                  const DeviceView& q, const DeviceView& gate, const PagedKvView& kv,
                                  const DeviceView& sel_idx, const DeviceView& sel_count, uint32_t sel_stride,
                                  const DeviceView& out, const DeviceView& workspace, bool rows_exact) {
    if (batch.num_tokens == 0u) return Status::Ok();
    const Status s = check_sel(batch, sel_idx, sel_count, sel_stride);
    if (!s.ok()) return s;
    if (!rows_exact && batch.num_tokens >= detail::kGqaSparseWmmaMinTokens &&
        dims.num_q_heads == detail::kGqaSparseWmmaRatio * dims.num_kv_heads && dims.head_dim == kGqaHd) {
        const Status ws = check_attn_args(batch, dims, q, gate, kv, out);
        if (!ws.ok()) return ws;
        detail::GqaSparseWmmaArgs a;
        a.stream      = stream.native_handle();
        a.q           = static_cast<const uint16_t*>(q.dev_ptr);
        a.gate        = static_cast<const uint16_t*>(gate.dev_ptr);
        a.k_cache     = static_cast<const uint8_t*>(kv.k.dev_ptr);
        a.v_cache     = static_cast<const uint8_t*>(kv.v.dev_ptr);
        a.page_table  = static_cast<const int32_t*>(kv.page_table.dev_ptr);
        a.tok_pos     = static_cast<const int32_t*>(batch.tok_pos.dev_ptr);
        a.tok_slot    = static_cast<const int32_t*>(batch.tok_slot.dev_ptr);
        if (batch.num_seqs > 0u && fits(batch.cu_seqlens, uint64_t(batch.num_seqs + 1u) * 4u)) {
            a.cu_seqlens = static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr);
            a.num_seqs   = batch.num_seqs;
        }
        a.sel         = static_cast<const int32_t*>(sel_idx.dev_ptr);
        a.sel_count   = static_cast<const int32_t*>(sel_count.dev_ptr);
        a.out         = static_cast<uint16_t*>(out.dev_ptr);
        a.page_stride = kv.page_stride_bytes;
        a.max_pages   = kv.max_pages;
        a.page_tokens = kv.page_tokens;
        a.num_tokens  = batch.num_tokens;
        a.sel_stride  = sel_stride;
        a.nq          = dims.num_q_heads;
        a.nkv         = dims.num_kv_heads;
        return detail::gqa_sparse_wmma_run(a);
    }
    return launch_attn_split(stream, batch, dims, q, gate, kv, static_cast<const int32_t*>(sel_idx.dev_ptr),
                             static_cast<const int32_t*>(sel_count.dev_ptr), sel_stride, out, workspace);
}

Status launch_gqa_dense_attn_gate(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                  const DeviceView& q, const DeviceView& gate, const PagedKvView& kv,
                                  const DeviceView& out, const DeviceView& workspace, bool rows_exact) {
    if (batch.num_tokens == 0u) return Status::Ok();
    // Class F prefill: BF16 WMMA FlashAttention over contiguous per-sequence segments. Anything the segment
    // table cannot describe (no / short cu_seqlens, rows outside every segment) takes the split-K path.
    if (!rows_exact && batch.num_seqs > 0u && fits(batch.cu_seqlens, uint64_t(batch.num_seqs + 1u) * 4u)) {
        const Status s = check_attn_args(batch, dims, q, gate, kv, out);
        if (!s.ok()) return s;
        // cu_seqlens lives in device memory: the host cannot validate cu_seqlens[num_seqs] == num_tokens, so that
        // is a documented contract (the graph builds cu_seqlens and tok_pos / tok_slot from one batch descriptor).
        detail::GqaClassFArgs a;
        a.stream      = stream.native_handle();
        a.q           = static_cast<const uint16_t*>(q.dev_ptr);
        a.gate        = static_cast<const uint16_t*>(gate.dev_ptr);
        a.k_cache     = static_cast<const uint8_t*>(kv.k.dev_ptr);
        a.v_cache     = static_cast<const uint8_t*>(kv.v.dev_ptr);
        a.page_table  = static_cast<const int32_t*>(kv.page_table.dev_ptr);
        a.tok_pos     = static_cast<const int32_t*>(batch.tok_pos.dev_ptr);
        a.tok_slot    = static_cast<const int32_t*>(batch.tok_slot.dev_ptr);
        a.cu_seqlens  = static_cast<const int32_t*>(batch.cu_seqlens.dev_ptr);
        a.out         = static_cast<uint16_t*>(out.dev_ptr);
        a.page_stride = kv.page_stride_bytes;
        a.max_pages   = kv.max_pages;
        a.page_tokens = kv.page_tokens;
        a.num_tokens  = batch.num_tokens;
        a.num_seqs    = batch.num_seqs;
        a.nq          = dims.num_q_heads;
        a.nkv         = dims.num_kv_heads;
        return detail::gqa_class_f_run(a);
    }
    return launch_attn_split(stream, batch, dims, q, gate, kv, nullptr, nullptr, 0u, out, workspace);
}

Status launch_gqa_paged_attn_gate_ref(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                      const DeviceView& q, const DeviceView& gate, const PagedKvView& kv,
                                      const DeviceView& sel_idx, const DeviceView& sel_count, uint32_t sel_stride,
                                      const DeviceView& out) {
    if (batch.num_tokens == 0u) return Status::Ok();
    const Status s = check_sel(batch, sel_idx, sel_count, sel_stride);
    if (!s.ok()) return s;
    return launch_attn(stream, batch, dims, q, gate, kv, static_cast<const int32_t*>(sel_idx.dev_ptr),
                       static_cast<const int32_t*>(sel_count.dev_ptr), sel_stride, out);
}

Status launch_gqa_dense_attn_gate_ref(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                      const DeviceView& q, const DeviceView& gate, const PagedKvView& kv,
                                      const DeviceView& out) {
    return launch_attn(stream, batch, dims, q, gate, kv, nullptr, nullptr, 0u, out);
}

Status launch_qsa_index_and_select(HipStream& stream, const Q4Batch& batch, const QsaDims& dims,
                                   const DeviceView& iqk_raw, const DeviceView& q_ln_w, const DeviceView& k_ln_w,
                                   const QsaBuffers& bufs, const DeviceView& iq_out, const DeviceView& ik_out,
                                   const DeviceView& scores, const DeviceView& sel_idx,
                                   const DeviceView& sel_count, uint32_t max_ctx_tokens, float eps) {
    if (batch.num_tokens == 0u) return Status::Ok();
    Status s = check_tokens(batch);
    if (!s.ok()) return s;
    if (dims.num_heads != kQsaNh || dims.head_dim != kQsaHd || dims.rotary_dim != kQ4RotaryDim) {
        return bad("QSA dims must be 4 heads x 128, rotary 64");
    }
    if (bufs.max_groups == 0u) return bad("max_groups must be non-zero");
    if (batch.num_tokens > 65535u) return bad("num_tokens exceeds grid.y (65535)");
    const uint64_t T = batch.num_tokens;
    if (!fits(iqk_raw, T * kQsaRow * 2u)) return bad("iqk_raw too small");
    if (!fits(q_ln_w, kQsaHd * 2u) || !fits(k_ln_w, kQsaHd * 2u)) return bad("layernorm weights too small");
    if (!fits(iq_out, T * kQsaNh * kQsaHd * 2u) || !aligned16(iq_out)) return bad("iq_out too small / unaligned");
    if (!fits(ik_out, T * kQsaHd * 2u)) return bad("ik_out too small");
    if (!fits(scores, T * bufs.max_groups * 4u)) return bad("scores too small");
    if (!fits(sel_idx, T * kSelCap * 4u) || !fits(sel_count, T * 4u)) return bad("sel_idx / sel_count too small");
    const uint64_t pend_bytes = uint64_t(kRing) * kQsaHd * 2u;
    const uint64_t grp_bytes  = uint64_t(bufs.max_groups) * kQsaHd * 2u;
    if (bufs.ik_pending.base.dev_ptr == nullptr || bufs.ik_pending.stride_bytes < pend_bytes ||
        bufs.ik_pending.base.size < pend_bytes) {
        return bad("ik_pending too small");
    }
    if (bufs.ik_groups.base.dev_ptr == nullptr || bufs.ik_groups.stride_bytes < grp_bytes ||
        bufs.ik_groups.base.size < grp_bytes || (bufs.ik_groups.stride_bytes % 16u) != 0u ||
        !aligned16(bufs.ik_groups.base)) {
        return bad("ik_groups too small / unaligned");
    }

    const auto* pos   = static_cast<const int32_t*>(batch.tok_pos.dev_ptr);
    const auto* slot  = static_cast<const int32_t*>(batch.tok_slot.dev_ptr);
    auto*       iq    = static_cast<uint16_t*>(iq_out.dev_ptr);
    auto*       ik    = static_cast<uint16_t*>(ik_out.dev_ptr);
    auto*       pend  = static_cast<uint8_t*>(bufs.ik_pending.base.dev_ptr);
    auto*       grp   = static_cast<uint8_t*>(bufs.ik_groups.base.dev_ptr);
    const auto  st    = static_cast<hipStream_t>(stream.native_handle());
    const uint32_t tb = (batch.num_tokens + 7u) / 8u;

    hipLaunchKernelGGL(k_qsa_norm_rope, dim3(batch.num_tokens), dim3((kQsaNh + 1u) * 32u), 0, st,
                       static_cast<const uint16_t*>(iqk_raw.dev_ptr), static_cast<const uint16_t*>(q_ln_w.dev_ptr),
                       static_cast<const uint16_t*>(k_ln_w.dev_ptr), pos, iq, ik, dims.rotary_dim, dims.rope_theta, eps);
    s = hip_err(hipGetLastError(), "launch_qsa_index_and_select(norm_rope)");
    if (!s.ok()) return s;
    hipLaunchKernelGGL(k_qsa_compress, dim3(tb), dim3(256), 0, st, pos, slot, static_cast<const uint16_t*>(ik),
                       static_cast<const uint8_t*>(pend), bufs.ik_pending.stride_bytes, grp, bufs.ik_groups.stride_bytes,
                       bufs.max_groups, batch.num_tokens, dims.rotary_dim, dims.rope_theta);
    s = hip_err(hipGetLastError(), "launch_qsa_index_and_select(compress)");
    if (!s.ok()) return s;
    hipLaunchKernelGGL(k_qsa_pending, dim3(tb), dim3(256), 0, st, pos, slot, static_cast<const uint16_t*>(ik), pend,
                       bufs.ik_pending.stride_bytes, batch.num_tokens);
    s = hip_err(hipGetLastError(), "launch_qsa_index_and_select(pending)");
    if (!s.ok()) return s;

    const uint64_t ctx    = (max_ctx_tokens != 0u) ? max_ctx_tokens : uint64_t(bufs.max_groups) * kCmp;
    const bool     use_7b = qsa_7b_opt_enabled();
    if (ctx > kSelCap) {
        const uint64_t gb     = (ctx + kCmp - 1u) / kCmp;
        const uint32_t gbound = static_cast<uint32_t>(gb < bufs.max_groups ? gb : bufs.max_groups);
        if (use_7b) {
            const uint32_t gx = std::min<uint32_t>((gbound + 15u) / 16u, kScoreMaxBlocksX);
            const uint32_t gy = detail::moe_grid_avoid_stall(gx, batch.num_tokens, 8u);
            if (gy > 65535u) return bad("score grid.y exceeds 65535");
            hipLaunchKernelGGL(k_qsa_score_opt, dim3(gx, gy), dim3(256), 0, st, pos, slot,
                               static_cast<const uint16_t*>(iq), static_cast<const uint8_t*>(grp),
                               bufs.ik_groups.stride_bytes, static_cast<float*>(scores.dev_ptr), bufs.max_groups,
                               batch.num_tokens);
        } else {
            const uint32_t gx = std::min<uint32_t>((gbound + 7u) / 8u, kScoreMaxBlocksX);
            // Pad grid.y (rows) away from the 2048*k +- 64 wave stall windows; padded rows exit on `t >= T`.
            const uint32_t gy = detail::moe_grid_avoid_stall(gx, batch.num_tokens, 8u);
            if (gy > 65535u) return bad("score grid.y exceeds 65535");
            hipLaunchKernelGGL(k_qsa_score, dim3(gx, gy), dim3(256), 0, st, pos, slot,
                               static_cast<const uint16_t*>(iq), static_cast<const uint8_t*>(grp),
                               bufs.ik_groups.stride_bytes, static_cast<float*>(scores.dev_ptr), bufs.max_groups,
                               batch.num_tokens);
        }
        s = hip_err(hipGetLastError(), "launch_qsa_index_and_select(score)");
        if (!s.ok()) return s;
    }
    if (use_7b) {
        hipLaunchKernelGGL(k_qsa_select_opt, dim3(batch.num_tokens), dim3(kSelThreads), 0, st, pos, slot,
                           static_cast<const float*>(scores.dev_ptr), bufs.max_groups,
                           static_cast<int32_t*>(sel_idx.dev_ptr), static_cast<int32_t*>(sel_count.dev_ptr));
    } else {
        hipLaunchKernelGGL(k_qsa_select, dim3(batch.num_tokens), dim3(kSelThreads), 0, st, pos, slot,
                           static_cast<const float*>(scores.dev_ptr), bufs.max_groups,
                           static_cast<int32_t*>(sel_idx.dev_ptr), static_cast<int32_t*>(sel_count.dev_ptr));
    }
    return hip_err(hipGetLastError(), "launch_qsa_index_and_select(select)");
}

void qsa_set_7b_opt_override_for_test(int mode) {
    g_qsa_7b_opt_override.store(mode, std::memory_order_relaxed);
}

} // namespace magneto::qwen4
