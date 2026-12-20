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
// 1-byte KV (opt-in, PagedKvView::kv_fp8 / kv_q8): every kernel is templated on `kKvMode` (0 = BF16, 1 = FP8 E4M3,
// 2 = symmetric INT8); the K / V staging paths load 1 B elements (8 B per 16 B BF16 chunk) + the per-(page, row, kvh)
// F32 scale and dequantize (RNE) into the SAME BF16 LDS layouts, so all WMMA (`v_wmma_f32_16x16x16_bf16`, FP32
// accumulation) code is shared. Modes 1 and 2 share the row / scale layout (`kKvMode != 0u`); only the 8-byte dequant
// differs. kKvMode == 0 instantiates the original code unchanged.
//
// Fast-math TU: no infinities are used (finite sentinel for masked scores). The K tile and the V^T tile share one
// LDS union (K is consumed by S^T before V^T is staged): static LDS k_gqa_attn_wmma 20,992 B (was 37,376 B),
// k_gqa_sparse_wmma_grouped 23,364 B (was 37,764 B) -> >= 2 workgroups per CU.

#include "qwen4_gqa_internal.hpp"
#include "qwen4_gqa_wmma.hpp"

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

// ---- FP8 (OCP E4M3) paged KV ------------------------------------------------------------------------------------
// kKvMode != 0 (1 = FP8, 2 = INT8): K / V rows are kHd bytes (1 B / element) + ONE F32 scale per (page, row, kvh) at
// float index page * scale_stride + row * nkv + kvh. Every staging path dequantizes (code * scale -> BF16, RNE) into
// the SAME BF16 LDS layouts, so all WMMA / softmax / accumulation code below is shared and unchanged (BF16 WMMA, FP32
// acc). kKvMode == 0 instantiates exactly the pre-existing code (the helpers collapse via `if constexpr`).
__device__ __forceinline__ uint64_t kv_off_f8(const int32_t* page_table, uint32_t max_pages, int32_t slot, uint32_t pos,
                                              uint32_t page_tokens, uint64_t page_stride, uint64_t scale_stride,
                                              uint32_t nkv, uint32_t kvh, uint32_t& sidx) {
    const int32_t  page = page_table[uint64_t(uint32_t(slot)) * max_pages + pos / page_tokens];
    const uint32_t row  = pos % page_tokens;
    const uint64_t ri   = uint64_t(row) * nkv + kvh;
    sidx                = static_cast<uint32_t>(uint64_t(page) * scale_stride + ri);
    return uint64_t(page) * page_stride + ri * kHd;
}

// Row byte offset (+ FP8 scale index in `sidx`, 0 for BF16) of (slot, pos, kvh); BF16 path == kv_off_f.
template <uint32_t kKvMode>
__device__ __forceinline__ uint64_t kv_off_t(const int32_t* page_table, uint32_t max_pages, int32_t slot, uint32_t pos,
                                             uint32_t page_tokens, uint64_t page_stride,
                                             [[maybe_unused]] uint64_t scale_stride, uint32_t nkv, uint32_t kvh,
                                             uint32_t& sidx) {
    if constexpr (kKvMode != 0u) {
        return kv_off_f8(page_table, max_pages, slot, pos, page_tokens, page_stride, scale_stride, nkv, kvh, sidx);
    } else {
        sidx = 0u;
        return kv_off_f(page_table, max_pages, slot, pos, page_tokens, page_stride, nkv, kvh);
    }
}

// 8 E4M3 bytes (byte j = element j) * scale -> 8 BF16 (RNE) packed like a 16 B BF16 load of the same 8 elements.
__device__ __forceinline__ uint4 kv_dequant8(uint2 raw, float scale) {
    return make_uint4(
        bf_pack2(detail::q4_e4m3_to_f32(static_cast<uint8_t>(raw.x)) * scale,
                 detail::q4_e4m3_to_f32(static_cast<uint8_t>(raw.x >> 8)) * scale),
        bf_pack2(detail::q4_e4m3_to_f32(static_cast<uint8_t>(raw.x >> 16)) * scale,
                 detail::q4_e4m3_to_f32(static_cast<uint8_t>(raw.x >> 24)) * scale),
        bf_pack2(detail::q4_e4m3_to_f32(static_cast<uint8_t>(raw.y)) * scale,
                 detail::q4_e4m3_to_f32(static_cast<uint8_t>(raw.y >> 8)) * scale),
        bf_pack2(detail::q4_e4m3_to_f32(static_cast<uint8_t>(raw.y >> 16)) * scale,
                 detail::q4_e4m3_to_f32(static_cast<uint8_t>(raw.y >> 24)) * scale));
}

// 8 symmetric INT8 bytes (byte j = element j, two's complement) * scale -> 8 BF16 (RNE), packed identically to
// kv_dequant8. int8 -> f32 is exact; the single fp32 product is rounded once to BF16 (same helper as FP8).
__device__ __forceinline__ uint4 kv_dequant8_q8(uint2 raw, float scale) {
    return make_uint4(
        bf_pack2(static_cast<float>(static_cast<int8_t>(raw.x)) * scale,
                 static_cast<float>(static_cast<int8_t>(raw.x >> 8)) * scale),
        bf_pack2(static_cast<float>(static_cast<int8_t>(raw.x >> 16)) * scale,
                 static_cast<float>(static_cast<int8_t>(raw.x >> 24)) * scale),
        bf_pack2(static_cast<float>(static_cast<int8_t>(raw.y)) * scale,
                 static_cast<float>(static_cast<int8_t>(raw.y >> 8)) * scale),
        bf_pack2(static_cast<float>(static_cast<int8_t>(raw.y >> 16)) * scale,
                 static_cast<float>(static_cast<int8_t>(raw.y >> 24)) * scale));
}

// 8 elements (dims 8 c .. 8 c + 7) of the cache row at byte offset `off` as 8 packed BF16: one 16 B load (BF16, mode 0)
// or one 8 B load + dequant (mode 1 = FP8 E4M3, mode 2 = symmetric INT8). The caller guarantees `off != kNoRow`.
template <uint32_t kKvMode>
__device__ __forceinline__ uint4 kv_load8(const uint8_t* __restrict__ base, uint64_t off, uint32_t c,
                                          [[maybe_unused]] const float* __restrict__ scales,
                                          [[maybe_unused]] uint32_t sidx) {
    if constexpr (kKvMode == 2u) {
        return kv_dequant8_q8(*reinterpret_cast<const uint2*>(base + off + c * 8u), scales[sidx]);
    } else if constexpr (kKvMode == 1u) {
        return kv_dequant8(*reinterpret_cast<const uint2*>(base + off + c * 8u), scales[sidx]);
    } else {
        return *reinterpret_cast<const uint4*>(base + off + c * 16u);
    }
}

// Scale index of tile slot r from the per-tile LDS table (FP8 only; BF16 never touches the 1-entry placeholder).
template <uint32_t kKvMode>
__device__ __forceinline__ uint32_t sc_at([[maybe_unused]] const uint32_t* s_sc, [[maybe_unused]] uint32_t r) {
    if constexpr (kKvMode != 0u) return s_sc[r];
    else return 0u;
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
template <uint32_t kKvMode>
__device__ __forceinline__ void stage_k(uint16_t* s_k, const uint8_t* __restrict__ k_cache,
                                        [[maybe_unused]] const float* __restrict__ k_scales, const uint64_t* s_kptr,
                                        [[maybe_unused]] const uint32_t* s_sc, uint32_t tid, uint32_t nthr) {
    for (uint32_t idx = tid; idx < kBK * 32u; idx += nthr) {
        const uint32_t r   = idx >> 5, c = idx & 31u;
        const uint64_t off = s_kptr[r];
        uint4          u   = make_uint4(0u, 0u, 0u, 0u);
        if (off != kNoRow) u = kv_load8<kKvMode>(k_cache, off, c, k_scales, sc_at<kKvMode>(s_sc, r));
        *reinterpret_cast<uint4*>(&s_k[r * kKStride + c * 8u]) = u;
    }
}

// Stage V^T [256][32] (lane = key) from the per-key row offsets (kNoRow -> zero column).
template <uint32_t kKvMode>
__device__ __forceinline__ void stage_vt(uint16_t* s_vt, const uint8_t* __restrict__ v_cache,
                                         [[maybe_unused]] const float* __restrict__ v_scales, const uint64_t* s_vptr,
                                         [[maybe_unused]] const uint32_t* s_sc, uint32_t tid, uint32_t nthr) {
#pragma unroll 1
    for (uint32_t idx = tid; idx < kBK * 32u; idx += nthr) {
        const uint32_t r   = idx & 31u, c = idx >> 5;
        const uint64_t off = s_vptr[r];
        uint4          u   = make_uint4(0u, 0u, 0u, 0u);
        if (off != kNoRow) u = kv_load8<kKvMode>(v_cache, off, c, v_scales, sc_at<kKvMode>(s_sc, r));
        const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            s_vt[(c * 8u + e) * kVStride + r] = static_cast<uint16_t>((wd[e >> 1] >> ((e & 1u) * 16u)) & 0xFFFFu);
        }
    }
}

// grid (chunk slots, nkv), block (nq / nkv) * 32. Chunk slot c -> (sequence, first token) via cu_seqlens; slots
// past the last chunk exit block-uniformly.
template <uint32_t kKvMode>
__global__ __launch_bounds__(256) void k_gqa_attn_wmma(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                                                       const uint8_t* __restrict__ k_cache,
                                                       const uint8_t* __restrict__ v_cache,
                                                       const int32_t* __restrict__ page_table, uint32_t max_pages,
                                                       uint32_t page_tokens, uint64_t page_stride,
                                                       const int32_t* __restrict__ tok_pos,
                                                       const int32_t* __restrict__ tok_slot,
                                                       const int32_t* __restrict__ cu_seqlens, uint32_t num_seqs,
                                                       uint16_t* __restrict__ out, uint32_t nq, uint32_t nkv,
                                                       [[maybe_unused]] const float* __restrict__ k_scales,
                                                       [[maybe_unused]] const float* __restrict__ v_scales,
                                                       [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTile   s_kv;         // s_kv.k (K tile) and s_kv.vt (V^T tile) are never live at the same time
    __shared__ uint64_t s_kptr[kBK];  // K / V row byte offsets of the current tile (kNoRow: zero row); live
    __shared__ uint64_t s_vptr[kBK];  // across both stagings, so NOT part of the union
    [[maybe_unused]] __shared__ uint32_t s_sc[kKvMode != 0u ?kBK : 1u];  // FP8 only: per-key scale float index (K == V)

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
            [[maybe_unused]] uint32_t sidx = 0u;
            const uint64_t off =
                (key <= kmax)
                    ? kv_off_t<kKvMode>(page_table, max_pages, slot, uint32_t(key), page_tokens, page_stride,
                                       scale_stride, nkv, kvh, sidx)
                    : kNoRow;
            s_kptr[tid] = off;  // K and V caches share the paged layout: same offset
            s_vptr[tid] = off;
            if constexpr (kKvMode != 0u) s_sc[tid] = sidx;  // K and V scales share the layout: same index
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
        stage_k<kKvMode>(s_k, k_cache, k_scales, s_kptr, s_sc, tid, blockDim.x);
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
        stage_vt<kKvMode>(s_vt, v_cache, v_scales, s_vptr, s_sc, tid, blockDim.x);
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
template <uint32_t kKvMode>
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
                                                          uint16_t* __restrict__ out, uint32_t nq, uint32_t nkv,
                                                          [[maybe_unused]] const float* __restrict__ k_scales,
                                                          [[maybe_unused]] const float* __restrict__ v_scales,
                                                          [[maybe_unused]] uint64_t scale_stride) {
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
                    if constexpr (kKvMode != 0u) {
                        uint32_t       sidx;
                        const uint64_t off = kv_off_f8(page_table, max_pages, slot, uint32_t(kpos), page_tokens,
                                                       page_stride, scale_stride, nkv, kvh, sidx);
                        u = kv_load8<kKvMode>(k_cache, off, c, k_scales, sidx);
                    } else {
                        const uint16_t* kr = kv_row_f(k_cache, page_table, max_pages, slot, uint32_t(kpos),
                                                      page_tokens, page_stride, nkv, kvh);
                        u = *reinterpret_cast<const uint4*>(kr + c * 8u);
                    }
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
                    if constexpr (kKvMode != 0u) {
                        uint32_t       sidx;
                        const uint64_t off = kv_off_f8(page_table, max_pages, slot, uint32_t(kpos), page_tokens,
                                                       page_stride, scale_stride, nkv, kvh, sidx);
                        u = kv_load8<kKvMode>(v_cache, off, c, v_scales, sidx);
                    } else {
                        const uint16_t* vr = kv_row_f(v_cache, page_table, max_pages, slot, uint32_t(kpos),
                                                      page_tokens, page_stride, nkv, kvh);
                        u = *reinterpret_cast<const uint4*>(vr + c * 8u);
                    }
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
template <uint32_t kKvMode>
__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_grouped(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTile   s_kv;                     // s_kv.k / s_kv.vt: never live at the same time
    __shared__ uint64_t s_kptr[kBK];              // K / V row byte offset of tile slot r (kNoRow: zero row)
    [[maybe_unused]] __shared__ uint32_t s_sc[kKvMode != 0u ?kBK : 1u];  // FP8 only: per-slot scale float index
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
            uint64_t off  = kNoRow;
            [[maybe_unused]] uint32_t sidx = 0u;
            if (lane < r && my_key >= 0 && uint32_t(my_key) / page_tokens < max_pages) {
                off = kv_off_t<kKvMode>(page_table, max_pages, s_slot, uint32_t(my_key), page_tokens, page_stride,
                                       scale_stride, nkv, kvh, sidx);
            }
            s_kptr[lane] = off;  // K and V caches share the paged layout: same offset
            if constexpr (kKvMode != 0u) s_sc[lane] = sidx;  // ... and the same scale index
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
        stage_k<kKvMode>(s_k, k_cache, k_scales, s_kptr, s_sc, tid, blockDim.x);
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
        stage_vt<kKvMode>(s_vt, v_cache, v_scales, s_kptr, s_sc, tid, blockDim.x);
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

template <uint32_t kKvMode>
__device__ __forceinline__ void stage_k_grouped(uint16_t* s_k, const uint8_t* __restrict__ k_cache,
                                                [[maybe_unused]] const float* __restrict__ k_scales,
                                                const uint64_t* s_kptr, [[maybe_unused]] const uint32_t* s_sc,
                                                uint32_t w, uint32_t lane) {
    uint4 ku[4];
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t r   = it * 8u + w;
        const uint64_t off = s_kptr[r];
        ku[it] = (off != kNoRow) ? kv_load8<kKvMode>(k_cache, off, lane, k_scales, sc_at<kKvMode>(s_sc, r))
                                 : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t r = it * 8u + w;
        *reinterpret_cast<uint4*>(&s_k[r * kKStride + lane * 8u]) = ku[it];
    }
}

template <uint32_t kKvMode>
__device__ __forceinline__ void stage_vt_grouped(uint4 (*s_vt)[4], const uint8_t* __restrict__ v_cache,
                                                 [[maybe_unused]] const float* __restrict__ v_scales,
                                                 const uint64_t* s_vptr, [[maybe_unused]] const uint32_t* s_sc,
                                                 uint32_t tid) {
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
        const uint4    u = (off != kNoRow) ? kv_load8<kKvMode>(v_cache, off, c, v_scales, sc_at<kKvMode>(s_sc, r))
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

template <uint32_t kKvMode>
__device__ __forceinline__ void stage_vt_grouped_128(uint4 (*s_vt)[4], const uint8_t* __restrict__ v_cache,
                                                     [[maybe_unused]] const float* __restrict__ v_scales,
                                                     const uint64_t* s_vptr, [[maybe_unused]] const uint32_t* s_sc,
                                                     uint32_t tid) {
#pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t tt         = tid + pass * 128u;
        const uint32_t r          = tt >> 3;          // key 0..31
        const uint32_t lc         = tt & 7u;          // 8-dim chunk in 64-dim quarter
        const bool     r_odd      = (r & 1u) != 0u;
        const uint32_t k8         = r >> 3;           // 0..3
        const uint32_t pair_in_k8 = (r >> 1) & 3u;    // 0..3
        const uint32_t k8_phys    = k8 ^ (lc & 3u);
        const uint64_t off        = s_vptr[r];
        const uint32_t d_off      = r_odd ? 4u : 0u;

#pragma unroll 1
        for (uint32_t cq = 0u; cq < 4u; ++cq) {
            const uint32_t c = cq * 8u + lc;
            const uint4    u = (off != kNoRow) ? kv_load8<kKvMode>(v_cache, off, c, v_scales, sc_at<kKvMode>(s_sc, r))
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
}

template <uint32_t kKvMode>
__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_grouped_opt(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTileGrouped s_kv;
    __shared__ uint64_t      s_kptr[kBK];
    [[maybe_unused]] __shared__ uint32_t s_sc[kKvMode != 0u ?kBK : 1u];  // FP8 only: per-slot scale float index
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
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ?1u : 2u);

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
            [[maybe_unused]] uint32_t my_sidx = 0u;      // FP8 scale float index paired with my_off (unused for BF16)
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
                                if constexpr (kKvMode != 0u) {
                                    my_sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride +
                                                                    uint64_t(row0 + (lane - r)) * nkv + kvh);
                                }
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
            uint64_t off  = kNoRow;
            [[maybe_unused]] uint32_t sidx = 0u;  // FP8 scale float index of the row (unused for BF16)
            if (lane < r && my_key >= 0) {
                if (my_have) {
                    off  = my_off;
                    sidx = my_sidx;
                } else {
                    const uint32_t upos  = uint32_t(my_key);
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = page_table[uint64_t(uint32_t(slot)) * max_pages + p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
            }
            s_kptr[lane] = off;
            if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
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

        stage_k_grouped<kKvMode>(s_k, k_cache, k_scales, s_kptr, s_sc, w, lane);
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

        stage_vt_grouped<kKvMode>(s_kv.vt, v_cache, v_scales, s_kptr, s_sc, tid);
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
std::atomic<int> g_gqa_wmma_9c_sq_lds_override{-1};
std::atomic<int> g_gqa_wmma_9d_qcache_override{-1};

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

// MAGNETO_Q4_QSA_SQ_LDS (default 0; "1" opts in): 4-wave (128T) grouped sparse QSA caching Q in LDS once per block
// (eliminates repeated global Q loads per K-tile; halves WG size to stay within 64 KiB static LDS).
bool gqa_qsa_9c_sq_lds_enabled() noexcept {
    const int ov = g_gqa_wmma_9c_sq_lds_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_QSA_SQ_LDS");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

// MAGNETO_Q4_QSA_Q_CACHE (default 0; "1" opts in): 8-wave (256T) grouped sparse QSA (7b) with first 128 dims of Q cached in LDS
// `s_q_lo[8][16][17]` (34 KiB) + second 128 dims in registers `q_hi[8]` (A/B showed `7b` beats `9d` by +55..+65 tok/s).
bool gqa_qsa_9d_qcache_enabled() noexcept {
    const int ov = g_gqa_wmma_9d_qcache_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_QSA_Q_CACHE");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

// ---- [P16-W5] k_gqa_sparse_wmma_grouped_w5: the 7b grouped sparse QSA kernel (BF16 WMMA, FP32 accumulation; NEVER FP8 math) --
// MAGNETO_Q4_GQA_W5_OPT (default 0 = the unchanged 7b kernel; "1" opts into this kernel). Same algorithm / LDS layout / barrier schedule as 7b, with:
//   * exp2f + a score prescale of 1 / 16 * log2(e): m_run, the running max and corr live in log2 units (the finite kNeg /
//     kNegHalf masking sentinels are unchanged: valid scores are far above kNegHalf), no expf range-reduction multiply;
//   * the V^T tile's global loads (4 x 16 B per thread) are issued right after the S^T WMMA loop (after its Q loads, the
//     load counter is in-order) and their latency hides behind the softmax; only the shuffle + LDS store waits for B2;
//   * the third pre-loop barrier is skipped on dense blocks (block-uniform; s_sel_buf is only used by non-dense blocks).
// Same register-only state as 7b (PRIV = 0, VSP = 0, SSP = 0 expected: +16 VGPRs for the V staging registers).
constexpr float kLog2e     = 1.4426950408889634f;
constexpr float kScoreLog2 = 0.0625f * kLog2e;  // 1 / sqrt(head_dim = 256) * log2(e)

// V^T staging, split in two: the global loads of the thread's 4 x 8-dim chunks (key r = tid >> 3, chunk lc = tid & 7) ...
template <uint32_t kKvMode>
__device__ __forceinline__ void vt_grouped_load(uint4 (&u)[4], const uint8_t* __restrict__ v_cache,
                                                [[maybe_unused]] const float* __restrict__ v_scales,
                                                const uint64_t* s_vptr, [[maybe_unused]] const uint32_t* s_sc,
                                                uint32_t tid) {
    const uint32_t r   = tid >> 3;
    const uint32_t lc  = tid & 7u;
    const uint64_t off = s_vptr[r];
#pragma unroll
    for (uint32_t cq = 0u; cq < 4u; ++cq) {
        const uint32_t c = cq * 8u + lc;
        u[cq]            = (off != kNoRow) ? kv_load8<kKvMode>(v_cache, off, c, v_scales, sc_at<kKvMode>(s_sc, r))
                                           : make_uint4(0u, 0u, 0u, 0u);
    }
}

// ... and the pair shuffle + transposed LDS stores (identical to stage_vt_grouped's body).
__device__ __forceinline__ void vt_grouped_store(uint4 (*s_vt)[4], uint32_t tid, const uint4 (&uq)[4]) {
    const uint32_t r          = tid >> 3;
    const uint32_t lc         = tid & 7u;
    const bool     r_odd      = (r & 1u) != 0u;
    const uint32_t k8         = r >> 3;
    const uint32_t pair_in_k8 = (r >> 1) & 3u;
    const uint32_t k8_phys    = k8 ^ (lc & 3u);
    const uint32_t d_off      = r_odd ? 4u : 0u;
#pragma unroll
    for (uint32_t cq = 0u; cq < 4u; ++cq) {
        const uint32_t c     = cq * 8u + lc;
        const uint4    u     = uq[cq];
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

std::atomic<int> g_gqa_wmma_w5_opt_override{-1};

// MAGNETO_Q4_GQA_W5_OPT (default 0 = legacy 7b kernel; "1" = opt-in W5 kernel). Read once and cached; the test override wins.
bool gqa_w5_opt_enabled() noexcept {
    const int ov = g_gqa_wmma_w5_opt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GQA_W5_OPT");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

template <uint32_t kKvMode>
__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_grouped_w5(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTileGrouped s_kv;
    __shared__ uint64_t      s_kptr[kBK];
    [[maybe_unused]] __shared__ uint32_t s_sc[kKvMode != 0u ?kBK : 1u];  // FP8 only: per-slot scale float index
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
    __shared__ uint32_t s_dense;
    __shared__ uint32_t s_max_qpos;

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
    if (w == 0u) {
        const bool     q_act    = (lane < s_nrows);
        const int32_t  qp       = q_act ? s_qpos[lane] : -1;
        const bool     dense_ok = !q_act || (qp >= 0 && qp <= 2050 && s_cnt[lane] == qp + 1);
        const uint32_t any_bad  = static_cast<uint32_t>(__ballot(!dense_ok));
        int32_t        mq       = q_act ? qp : -1;
        mq                      = max(mq, __shfl_xor(mq, 1, 32));
        mq                      = max(mq, __shfl_xor(mq, 2, 32));
        mq                      = max(mq, __shfl_xor(mq, 4, 32));
        mq                      = max(mq, __shfl_xor(mq, 8, 32));
        if (lane == 0u) {
            s_dense    = (s_slot >= 0 && mq >= 0 && any_bad == 0u) ? 1u : 0u;
            s_max_qpos = static_cast<uint32_t>(mq >= 0 ? mq : 0);
        }
    }
    q4_lds_barrier();
    const bool dense_block = (s_dense != 0u);  // block-uniform (all threads read the same LDS word after the barrier)
    if (!dense_block) {
        refill();
        q4_lds_barrier();  // dense blocks never read s_sel_buf: no barrier needed (the in-loop B0 publishes the tables)
    }

    const uint32_t qr        = lane & 15u;
    const uint32_t hh        = lane >> 4;
    const bool     pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ?1u : 2u);

    v8f32 o_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float m_run  = kNeg;
    float l_part = 0.0f;
    uint32_t dense_k0 = 0u;

    while (true) {
        if (w == 0u) {
            if (dense_block) {
                const uint32_t end_k = s_max_qpos + 1u;
                const uint32_t r     = (dense_k0 < end_k) ? min(kBK, end_k - dense_k0) : 0u;
                uint64_t       off   = kNoRow;
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 scale float index of the row (unused for BF16)
                uint16_t       mask  = 0u;
                if (lane < r) {
                    const uint32_t upos  = dense_k0 + lane;
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = page_table[uint64_t(uint32_t(s_slot)) * max_pages + p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                    const uint32_t nrows_l = s_nrows;
                    uint32_t       m32     = 0u;
#pragma unroll
                    for (uint32_t qq = 0u; qq < kBQ; ++qq) {
                        if (qq < nrows_l && int32_t(upos) <= s_qpos[qq]) m32 |= (1u << qq);
                    }
                    mask = static_cast<uint16_t>(m32);
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                s_mask[lane] = mask;
                if (lane == 0u) s_nkeys = r;
            } else {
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
                            ok = (idx + 3u < ucnt) && (kmin + 3 <= qlim) && (sel_at(idx + 3u) == kmin + 3);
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
                uint64_t off  = kNoRow;
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 scale float index of the row (unused for BF16)
                if (lane < r && my_key >= 0) {
                    const uint32_t upos  = uint32_t(my_key);
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = page_table[uint64_t(uint32_t(s_slot)) * max_pages + p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                s_mask[lane] = static_cast<uint16_t>(lane < r ? my_mask : 0u);
                if (q_act) {
                    s_idx[lane]  = int32_t(idx);
                    s_last[lane] = last;
                }
                if (lane == 0u) s_nkeys = r;
            }
        }
        q4_lds_barrier();  // B0
        const uint32_t n_keys = s_nkeys;
        if (n_keys == 0u) break;

        stage_k<kKvMode>(s_k, k_cache, k_scales, s_kptr, s_sc, tid, blockDim.x);
        if (dense_block) dense_k0 += n_keys;
        else refill();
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

        // V^T global loads of this tile: in flight while the softmax runs (s_kptr / s_sc stay valid until the next B0).
        uint4 vreg[4];
        vt_grouped_load<kKvMode>(vreg, v_cache, v_scales, s_kptr, s_sc, tid);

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
            s0[v]             = v0 ? s0[v] * kScoreLog2 : kNeg;  // log2-domain score
            s1[v]             = v1 ? s1[v] * kScoreLog2 : kNeg;
            mt                = fmaxf(mt, fmaxf(s0[v], s1[v]));
        }
        mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
        const float m_new = fmaxf(m_run, mt);
        const float corr  = exp2f(m_run - m_new);
        float       psum  = 0.0f;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            s0[v] = (s0[v] > kNegHalf) ? exp2f(s0[v] - m_new) : 0.0f;
            s1[v] = (s1[v] > kNegHalf) ? exp2f(s1[v] - m_new) : 0.0f;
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
        q4_lds_barrier();  // B2: every wave is done reading s_kv.k (vt aliases it)

        vt_grouped_store(s_kv.vt, tid, vreg);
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
            o[v]          = o_acc[dt][v] * inv * (1.0f / (1.0f + exp2f(-g * kLog2e)));
        }
        *reinterpret_cast<uint4*>(out + base + d0) =
            make_uint4(bf_pack2(o[0], o[1]), bf_pack2(o[2], o[3]), bf_pack2(o[4], o[5]), bf_pack2(o[6], o[7]));
    }
}

template <uint32_t kKvMode>
__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_grouped_7b(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTileGrouped s_kv;
    __shared__ uint64_t      s_kptr[kBK];
    [[maybe_unused]] __shared__ uint32_t s_sc[kKvMode != 0u ?kBK : 1u];  // FP8 only: per-slot scale float index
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
    __shared__ uint32_t s_dense;
    __shared__ uint32_t s_max_qpos;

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
    if (w == 0u) {
        const bool     q_act    = (lane < s_nrows);
        const int32_t  qp       = q_act ? s_qpos[lane] : -1;
        const bool     dense_ok = !q_act || (qp >= 0 && qp <= 2050 && s_cnt[lane] == qp + 1);
        const uint32_t any_bad  = static_cast<uint32_t>(__ballot(!dense_ok));
        int32_t        mq       = q_act ? qp : -1;
        mq                      = max(mq, __shfl_xor(mq, 1, 32));
        mq                      = max(mq, __shfl_xor(mq, 2, 32));
        mq                      = max(mq, __shfl_xor(mq, 4, 32));
        mq                      = max(mq, __shfl_xor(mq, 8, 32));
        if (lane == 0u) {
            s_dense    = (s_slot >= 0 && mq >= 0 && any_bad == 0u) ? 1u : 0u;
            s_max_qpos = static_cast<uint32_t>(mq >= 0 ? mq : 0);
        }
    }
    q4_lds_barrier();
    const bool dense_block = (s_dense != 0u);
    if (!dense_block) refill();
    q4_lds_barrier();

    const uint32_t qr        = lane & 15u;
    const uint32_t hh        = lane >> 4;
    const bool     pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ?1u : 2u);

    v8f32 o_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float m_run  = kNeg;
    float l_part = 0.0f;
    uint32_t dense_k0 = 0u;

    while (true) {
        if (w == 0u) {
            if (dense_block) {
                const uint32_t end_k = s_max_qpos + 1u;
                const uint32_t r     = (dense_k0 < end_k) ? min(kBK, end_k - dense_k0) : 0u;
                uint64_t       off   = kNoRow;
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 scale float index of the row (unused for BF16)
                uint16_t       mask  = 0u;
                if (lane < r) {
                    const uint32_t upos  = dense_k0 + lane;
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = page_table[uint64_t(uint32_t(s_slot)) * max_pages + p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                    const uint32_t nrows_l = s_nrows;
                    uint32_t       m32     = 0u;
#pragma unroll
                    for (uint32_t qq = 0u; qq < kBQ; ++qq) {
                        if (qq < nrows_l && int32_t(upos) <= s_qpos[qq]) m32 |= (1u << qq);
                    }
                    mask = static_cast<uint16_t>(m32);
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                s_mask[lane] = mask;
                if (lane == 0u) s_nkeys = r;
            } else {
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
                            ok = (idx + 3u < ucnt) && (kmin + 3 <= qlim) && (sel_at(idx + 3u) == kmin + 3);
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
                uint64_t off  = kNoRow;
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 scale float index of the row (unused for BF16)
                if (lane < r && my_key >= 0) {
                    const uint32_t upos  = uint32_t(my_key);
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = page_table[uint64_t(uint32_t(s_slot)) * max_pages + p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                s_mask[lane] = static_cast<uint16_t>(lane < r ? my_mask : 0u);
                if (q_act) {
                    s_idx[lane]  = int32_t(idx);
                    s_last[lane] = last;
                }
                if (lane == 0u) s_nkeys = r;
            }
        }
        q4_lds_barrier();  // B0
        const uint32_t n_keys = s_nkeys;
        if (n_keys == 0u) break;

        stage_k<kKvMode>(s_k, k_cache, k_scales, s_kptr, s_sc, tid, blockDim.x);
        if (dense_block) dense_k0 += n_keys;
        else refill();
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

        stage_vt_grouped<kKvMode>(s_kv.vt, v_cache, v_scales, s_kptr, s_sc, tid);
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

template <uint32_t kKvMode>
__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_grouped_9d(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTileGrouped s_kv;
    __shared__ uint4         s_q_lo[8][16][17]; // 34,816 B (padded stride 17 uint4 -> zero LDS bank conflicts)
    __shared__ uint64_t      s_kptr[kBK];
    [[maybe_unused]] __shared__ uint32_t s_sc[kKvMode != 0u ?kBK : 1u];  // FP8 only: per-slot scale float index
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
    __shared__ uint32_t s_dense;
    __shared__ uint32_t s_max_qpos;
    static_assert(sizeof(KVTileGrouped) + sizeof(s_q_lo) + sizeof(s_kptr) + sizeof(s_sel_buf) + sizeof(s_mask) +
                          sizeof(s_idx) + sizeof(s_last) + sizeof(s_cnt) + sizeof(s_qpos) + 24u <=
                      65536u,
                  "k_gqa_sparse_wmma_grouped_9d LDS must stay <= 64 KiB");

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
    if (w == 0u) {
        const bool     q_act    = (lane < s_nrows);
        const int32_t  qp       = q_act ? s_qpos[lane] : -1;
        const bool     dense_ok = !q_act || (qp >= 0 && qp <= 2050 && s_cnt[lane] == qp + 1);
        const uint32_t any_bad  = static_cast<uint32_t>(__ballot(!dense_ok));
        int32_t        mq       = q_act ? qp : -1;
        mq                      = max(mq, __shfl_xor(mq, 1, 32));
        mq                      = max(mq, __shfl_xor(mq, 2, 32));
        mq                      = max(mq, __shfl_xor(mq, 4, 32));
        mq                      = max(mq, __shfl_xor(mq, 8, 32));
        if (lane == 0u) {
            s_dense    = (s_slot >= 0 && mq >= 0 && any_bad == 0u) ? 1u : 0u;
            s_max_qpos = static_cast<uint32_t>(mq >= 0 ? mq : 0);
        }
    }
    q4_lds_barrier();
    const bool dense_block = (s_dense != 0u);
    if (!dense_block) refill();
    q4_lds_barrier();

    const uint32_t qr        = lane & 15u;
    const uint32_t hh        = lane >> 4;
    const bool     pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ?1u : 2u);

    // Cache Q once per wave before the K-tile loop: low 128 dims in wave-private LDS `s_q_lo`, high 128 dims in
    // registers `q_hi[8]`. Zero global Q reloads inside while (true).
    const bool      q_in = qr < s_nrows;
    const uint16_t* qrow = q + (uint64_t(s_t0 + (q_in ? qr : 0u)) * nq + hq) * kHd;
    uint4           q_hi[8];
#pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        s_q_lo[w][qr][ks * 2u + hh] = q_in ? *reinterpret_cast<const uint4*>(qrow + ks * 16u + hh * 8u)
                                           : make_uint4(0u, 0u, 0u, 0u);
        q_hi[ks]                    = q_in ? *reinterpret_cast<const uint4*>(qrow + (8u + ks) * 16u + hh * 8u)
                                           : make_uint4(0u, 0u, 0u, 0u);
    }

    v8f32 o_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float    m_run    = kNeg;
    float    l_part   = 0.0f;
    uint32_t dense_k0 = 0u;

    while (true) {
        if (w == 0u) {
            if (dense_block) {
                const uint32_t end_k = s_max_qpos + 1u;
                const uint32_t r     = (dense_k0 < end_k) ? min(kBK, end_k - dense_k0) : 0u;
                uint64_t       off   = kNoRow;
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 scale float index of the row (unused for BF16)
                uint16_t       mask  = 0u;
                if (lane < r) {
                    const uint32_t upos  = dense_k0 + lane;
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = page_table[uint64_t(uint32_t(s_slot)) * max_pages + p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                    const uint32_t nrows_l = s_nrows;
                    uint32_t       m32     = 0u;
#pragma unroll
                    for (uint32_t qq = 0u; qq < kBQ; ++qq) {
                        if (qq < nrows_l && int32_t(upos) <= s_qpos[qq]) m32 |= (1u << qq);
                    }
                    mask = static_cast<uint16_t>(m32);
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                s_mask[lane] = mask;
                if (lane == 0u) s_nkeys = r;
            } else {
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
                            ok = (idx + 3u < ucnt) && (kmin + 3 <= qlim) && (sel_at(idx + 3u) == kmin + 3);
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
                uint64_t off  = kNoRow;
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 scale float index of the row (unused for BF16)
                if (lane < r && my_key >= 0) {
                    const uint32_t upos  = uint32_t(my_key);
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = page_table[uint64_t(uint32_t(s_slot)) * max_pages + p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                s_mask[lane] = static_cast<uint16_t>(lane < r ? my_mask : 0u);
                if (q_act) {
                    s_idx[lane]  = int32_t(idx);
                    s_last[lane] = last;
                }
                if (lane == 0u) s_nkeys = r;
            }
        }
        q4_lds_barrier();  // B0
        const uint32_t n_keys = s_nkeys;
        if (n_keys == 0u) break;

        stage_k<kKvMode>(s_k, k_cache, k_scales, s_kptr, s_sc, tid, blockDim.x);
        if (dense_block) dense_k0 += n_keys;
        else refill();
        q4_lds_barrier();  // B1

        v8f32 s0, s1;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) { s0[v] = 0.0f; s1[v] = 0.0f; }
#pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint4 qu = s_q_lo[w][qr][ks * 2u + hh];
            const uint4 ka = *reinterpret_cast<const uint4*>(&s_k[qr * kKStride + ks * 16u + hh * 8u]);
            const uint4 kb = *reinterpret_cast<const uint4*>(&s_k[(16u + qr) * kKStride + ks * 16u + hh * 8u]);
            s0             = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(qu), s0);
            s1             = wmma_bf16(u4_to_v8bf16(kb), u4_to_v8bf16(qu), s1);
        }
#pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint4 qu = q_hi[ks];
            const uint4 ka = *reinterpret_cast<const uint4*>(&s_k[qr * kKStride + (8u + ks) * 16u + hh * 8u]);
            const uint4 kb = *reinterpret_cast<const uint4*>(&s_k[(16u + qr) * kKStride + (8u + ks) * 16u + hh * 8u]);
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

        stage_vt_grouped<kKvMode>(s_kv.vt, v_cache, v_scales, s_kptr, s_sc, tid);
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

template <uint32_t kKvMode>
__global__ __launch_bounds__(128) void k_gqa_sparse_wmma_grouped_9c(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTileGrouped s_kv;
    [[maybe_unused]] __shared__ uint32_t s_sc[kKvMode != 0u ?kBK : 1u];  // FP8 only: per-slot scale float index
    __shared__ uint4         s_q[4][16][32];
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
    __shared__ uint32_t s_dense;
    __shared__ uint32_t s_max_qpos;
    static_assert(sizeof(KVTileGrouped) + sizeof(s_q) + sizeof(s_kptr) + sizeof(s_sel_buf) + sizeof(s_mask) +
                          sizeof(s_idx) + sizeof(s_last) + sizeof(s_cnt) + sizeof(s_qpos) + 24u <=
                      65536u,
                  "k_gqa_sparse_wmma_grouped_9c LDS must stay <= 64 KiB");

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;  // 0..3
    const uint32_t kvh   = blockIdx.y >> 1u;
    const uint32_t hq    = kvh * 8u + (blockIdx.y & 1u) * 4u + w;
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
    if (w == 0u) {
        const bool     q_act    = (lane < s_nrows);
        const int32_t  qp       = q_act ? s_qpos[lane] : -1;
        const bool     dense_ok = !q_act || (qp >= 0 && qp <= 2050 && s_cnt[lane] == qp + 1);
        const uint32_t any_bad  = static_cast<uint32_t>(__ballot(!dense_ok));
        int32_t        mq       = q_act ? qp : -1;
        mq                      = max(mq, __shfl_xor(mq, 1, 32));
        mq                      = max(mq, __shfl_xor(mq, 2, 32));
        mq                      = max(mq, __shfl_xor(mq, 4, 32));
        mq                      = max(mq, __shfl_xor(mq, 8, 32));
        if (lane == 0u) {
            s_dense    = (s_slot >= 0 && mq >= 0 && any_bad == 0u) ? 1u : 0u;
            s_max_qpos = static_cast<uint32_t>(mq >= 0 ? mq : 0);
        }
    }
    const uint32_t qr   = lane & 15u;
    const uint32_t hh   = lane >> 4;
    const bool     q_in = qr < nrows;
    {
        const uint16_t* qrow = q + (uint64_t(t0 + (q_in ? qr : 0u)) * nq + hq) * kHd;
#pragma unroll
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            const uint4 qu = q_in ? *reinterpret_cast<const uint4*>(qrow + ks * 16u + hh * 8u)
                                  : make_uint4(0u, 0u, 0u, 0u);
            s_q[w][qr][(ks * 2u + hh) ^ qr] = qu;
        }
    }
    q4_lds_barrier();
    const bool dense_block = (s_dense != 0u);
    if (!dense_block) refill();
    q4_lds_barrier();

    const bool         pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t     pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t     pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ?1u : 2u);

    v8f32 o_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float    m_run    = kNeg;
    float    l_part   = 0.0f;
    uint32_t dense_k0 = 0u;

    while (true) {
        if (w == 0u) {
            if (dense_block) {
                const uint32_t end_k = s_max_qpos + 1u;
                const uint32_t r     = (dense_k0 < end_k) ? min(kBK, end_k - dense_k0) : 0u;
                uint64_t       off   = kNoRow;
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 scale float index of the row (unused for BF16)
                uint16_t       mask  = 0u;
                if (lane < r) {
                    const uint32_t upos  = dense_k0 + lane;
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = page_table[uint64_t(uint32_t(s_slot)) * max_pages + p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                    const uint32_t nrows_l = s_nrows;
                    uint32_t       m32     = 0u;
#pragma unroll
                    for (uint32_t qq = 0u; qq < kBQ; ++qq) {
                        if (qq < nrows_l && int32_t(upos) <= s_qpos[qq]) m32 |= (1u << qq);
                    }
                    mask = static_cast<uint16_t>(m32);
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                s_mask[lane] = mask;
                if (lane == 0u) s_nkeys = r;
            } else {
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
                            ok = (idx + 3u < ucnt) && (kmin + 3 <= qlim) && (sel_at(idx + 3u) == kmin + 3);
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
                uint64_t off  = kNoRow;
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 scale float index of the row (unused for BF16)
                if (lane < r && my_key >= 0) {
                    const uint32_t upos  = uint32_t(my_key);
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = page_table[uint64_t(uint32_t(s_slot)) * max_pages + p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                s_mask[lane] = static_cast<uint16_t>(lane < r ? my_mask : 0u);
                if (q_act) {
                    s_idx[lane]  = int32_t(idx);
                    s_last[lane] = last;
                }
                if (lane == 0u) s_nkeys = r;
            }
        }
        q4_lds_barrier();  // B0
        const uint32_t n_keys = s_nkeys;
        if (n_keys == 0u) break;

        stage_k<kKvMode>(s_k, k_cache, k_scales, s_kptr, s_sc, tid, 128u);
        if (dense_block) dense_k0 += n_keys;
        else refill();
        q4_lds_barrier();  // B1

        v8f32 s0, s1;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) { s0[v] = 0.0f; s1[v] = 0.0f; }
#pragma unroll 4
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            const uint4 qu = s_q[w][qr][(ks * 2u + hh) ^ qr];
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

        stage_vt_grouped_128<kKvMode>(s_kv.vt, v_cache, v_scales, s_kptr, s_sc, tid);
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

// ---------------------------------------------------------------------------------------------------------------------
// [P16-W10] grouped sparse QSA kernel: swizzled K tile (16,384 B union), double-buffered tile metadata, lazy 48-entry sel
// window, dense / sparse fast merges, software-pipelined K/V global prefetch (one uint4[4] register set).
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t kSelWinW10 = 48u;
static_assert(kBQ * kSelWinW10 / 4u == 192u, "W10 refill: 192 quad threads");

union alignas(16) KVTileW10 {
    uint4 k[kBK][32];   // chunk c of row r stored at c ^ (r & 7)
    uint4 vt[kHd][4];   // k8 ^ ((d >> 3) & 3u)
};
static_assert(sizeof(KVTileW10) == 16384u, "KVTileW10 = 16,384 B");

template <uint32_t kKvMode>
__device__ __forceinline__ void k_grouped_load(uint4 (&ku)[4], const uint8_t* __restrict__ k_cache,
                                               [[maybe_unused]] const float* __restrict__ k_scales,
                                               const uint64_t* s_kptr, [[maybe_unused]] const uint32_t* s_sc,
                                               uint32_t w, uint32_t lane) {
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t r   = it * 8u + w;
        const uint64_t off = s_kptr[r];
        ku[it] = (off != kNoRow) ? kv_load8<kKvMode>(k_cache, off, lane, k_scales, sc_at<kKvMode>(s_sc, r))
                                 : make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void k_grouped_store(uint4 (*s_k)[32], const uint4 (&ku)[4], uint32_t w, uint32_t lane) {
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t r = it * 8u + w;
        s_k[r][lane ^ (r & 7u)] = ku[it];
    }
}

std::atomic<int> g_gqa_wmma_w10_override{-1};

// MAGNETO_Q4_GQA_W10 (default off; "1" opts in). Slot C8 A/B: the 7b grouped kernel is faster than W10 (+6.59 ms on
// TP=2 4K, ~14+ ms on 1x 4K), so 7b stays the default. The test override (>= 0) wins.
bool gqa_w10_enabled() noexcept {
    const int ov = g_gqa_wmma_w10_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GQA_W10");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

template <uint32_t kKvMode>
__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_grouped_w10(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTileW10     s_kv;
    __shared__ uint64_t      s_kptr[2][kBK];
    [[maybe_unused]] __shared__ uint32_t s_sc[2][kKvMode != 0u ? kBK : 1u];
    __shared__ __attribute__((aligned(16))) int32_t  s_sel_buf[kBQ * kSelWinW10];
    __shared__ __attribute__((aligned(16))) uint16_t s_mask[2][kBK];
    __shared__ int32_t  s_idx[kBQ];
    __shared__ int32_t  s_last[kBQ];
    __shared__ int32_t  s_cnt[kBQ];
    __shared__ int32_t  s_qpos[kBQ];
    __shared__ int32_t  s_wbase[kBQ];
    __shared__ uint32_t s_nkeys[2];
    __shared__ uint32_t s_k0[2];
    __shared__ uint32_t s_refill_mask;
    __shared__ uint32_t s_t0;
    __shared__ uint32_t s_nrows;
    __shared__ int32_t  s_slot;
    __shared__ uint32_t s_dense;
    __shared__ uint32_t s_max_qpos;
    static_assert(sizeof(KVTileW10) + 2u * kBK * 8u + 2u * (kKvMode != 0u ? kBK : 1u) * 4u + kBQ * kSelWinW10 * 4u +
                          2u * kBK * 2u + 5u * kBQ * 4u + 16u + 24u <= 21504u,
                  "W10 static LDS must stay <= 21504 B (3 WGs / WGP)");

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;
    const uint32_t kvh   = blockIdx.y;
    const uint32_t ratio = nq / nkv;
    const uint32_t hq    = kvh * ratio + w;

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
        s_cnt[tid]   = ok_q ? max(0, sel_count[t0 + tid]) : 0;
        s_qpos[tid]  = ok_q ? tok_pos[t0 + tid] : -1;
        s_idx[tid]   = 0;
        s_last[tid]  = -1;
        s_wbase[tid] = 0;
    }

    const bool sel_vec = ((reinterpret_cast<uintptr_t>(sel) & 15u) == 0u) && ((sel_stride & 3u) == 0u);
    // Division-free coalesced refill of the 48-entry windows of the queries in `rmask` (base = idx & ~3).
    auto refill = [&](uint32_t rmask) {
        if (tid < 192u) {
            uint32_t qq, j;
            if (tid < 128u) { qq = tid >> 3; j = tid & 7u; }
            else            { qq = (tid - 128u) >> 2; j = 8u + (tid & 3u); }
            if (((rmask >> qq) & 1u) == 0u) return;
            const uint32_t ucnt = uint32_t(s_cnt[qq]);
            const uint32_t base = uint32_t(s_idx[qq]) & ~3u;
            const uint32_t e0   = base + 4u * j;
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
            *reinterpret_cast<int4*>(&s_sel_buf[qq * kSelWinW10 + 4u * j]) = val;
            if (j == 0u) s_wbase[qq] = int32_t(base);
        }
    };
    q4_lds_barrier();
    if (w == 0u) {
        const bool     q_act    = (lane < s_nrows);
        const int32_t  qp       = q_act ? s_qpos[lane] : -1;
        const bool     dense_ok = !q_act || (qp >= 0 && qp <= 2050 && s_cnt[lane] == qp + 1);
        const uint32_t any_bad  = static_cast<uint32_t>(__ballot(!dense_ok));
        int32_t        mq       = q_act ? qp : -1;
        mq                      = max(mq, __shfl_xor(mq, 1, 32));
        mq                      = max(mq, __shfl_xor(mq, 2, 32));
        mq                      = max(mq, __shfl_xor(mq, 4, 32));
        mq                      = max(mq, __shfl_xor(mq, 8, 32));
        if (lane == 0u) {
            s_dense    = (s_slot >= 0 && mq >= 0 && any_bad == 0u) ? 1u : 0u;
            s_max_qpos = static_cast<uint32_t>(mq >= 0 ? mq : 0);
        }
    }
    q4_lds_barrier();
    const bool dense_block = (s_dense != 0u);
    if (!dense_block) refill(0xFFFFu);
    q4_lds_barrier();

    const uint32_t qr        = lane & 15u;
    const uint32_t hh        = lane >> 4;
    const bool     pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ? 1u : 2u);
    const bool         q_in   = qr < s_nrows;
    const int32_t      pos_q  = q_in ? s_qpos[qr] : -1;
    const uint16_t*    qrow   = q + (uint64_t(s_t0 + (q_in ? qr : 0u)) * nq + hq) * kHd;
    const int32_t      slot_u = s_slot;

    uint32_t dense_k0 = 0u;  // wave 0 only: first key of the next dense tile to build

    // Wave-0 tile metadata builder for buffer t.
    auto merge = [&](uint32_t t) {
        if (dense_block) {
            const uint32_t end_k = s_max_qpos + 1u;
            const uint32_t k0    = dense_k0;
            const uint32_t r     = (k0 < end_k) ? min(kBK, end_k - k0) : 0u;
            uint64_t       off   = kNoRow;
            [[maybe_unused]] uint32_t sidx = 0u;
            if (lane < r) {
                if (pt_pow2 && ((k0 & pt_mask) + kBK <= page_tokens)) {
                    const uint32_t p_idx = k0 >> pt_shift;
                    if (p_idx < max_pages) {
                        const int32_t  page = page_table[uint64_t(uint32_t(slot_u)) * max_pages + p_idx];
                        const uint32_t row  = (k0 & pt_mask) + lane;
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                } else {
                    const uint32_t upos  = k0 + lane;
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = page_table[uint64_t(uint32_t(slot_u)) * max_pages + p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
            }
            s_kptr[t][lane] = off;
            if constexpr (kKvMode != 0u) s_sc[t][lane] = sidx;
            if (lane == 0u) {
                s_nkeys[t] = r;
                s_k0[t]    = k0;
            }
            dense_k0 = k0 + kBK;
        } else {
            const bool     q_act = (lane < s_nrows);
            const uint32_t ucnt  = q_act ? uint32_t(s_cnt[lane]) : 0u;
            const int32_t  qlim  = q_act ? s_qpos[lane] : -1;
            uint32_t       idx   = q_act ? uint32_t(s_idx[lane]) : 0u;
            int32_t        last  = q_act ? s_last[lane] : -1;
            const uint32_t wbase = q_act ? uint32_t(s_wbase[lane]) : 0u;
            const int32_t* wbuf  = &s_sel_buf[(lane & 15u) * kSelWinW10];
            const int32_t* tselq = sel + uint64_t(s_t0 + (q_act ? lane : 0u)) * sel_stride;
            auto sel_at = [&](uint32_t i) -> int32_t {
                const uint32_t o = i - wbase;
                return (o < kSelWinW10) ? wbuf[o] : tselq[i];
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
            bool     my_have = false;
            uint64_t my_off  = kNoRow;
            [[maybe_unused]] uint32_t my_sidx = 0u;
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
                            if (static_cast<uint32_t>(__ballot(!ok8)) == 0u) {
                                step = 8u;
                                if ((kmin & 15) == 0 && r + 16u <= kBK && kmin < 0x7FFFFFF0) {
                                    bool ok16;
                                    if (hit) {
                                        ok16 = (idx + 15u < ucnt) && (kmin + 15 <= qlim);
#pragma unroll
                                        for (uint32_t d = 8u; d < 16u; ++d) {
                                            ok16 = ok16 && (sel_at(idx + d) == kmin + int32_t(d));
                                        }
                                    } else {
                                        ok16 = (uint32_t(nk) - uint32_t(kmin)) >= 16u;
                                    }
                                    if (static_cast<uint32_t>(__ballot(!ok16)) == 0u) step = 16u;
                                }
                            }
                        }
                    }
                }
                if (step > 1u) {
                    const uint32_t upos = uint32_t(kmin);
                    const uint32_t row0 = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                    if (row0 + step <= page_tokens) {  // wave-uniform
                        const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                        const bool     p_ok  = p_idx < max_pages;
                        const int32_t  page =
                            p_ok ? page_table[uint64_t(uint32_t(slot_u)) * max_pages + p_idx] : 0;
                        if (lane - r < step) {
                            if (p_ok) {
                                my_off = uint64_t(page) * page_stride +
                                         (uint64_t(row0 + (lane - r)) * nkv + kvh) * kRowBytes;
                                if constexpr (kKvMode != 0u) {
                                    my_sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride +
                                                                    uint64_t(row0 + (lane - r)) * nkv + kvh);
                                }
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
            [[maybe_unused]] uint32_t sidx = 0u;
            if (lane < r && my_key >= 0) {
                if (my_have) {
                    off  = my_off;
                    sidx = my_sidx;
                } else {
                    const uint32_t upos  = uint32_t(my_key);
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = page_table[uint64_t(uint32_t(slot_u)) * max_pages + p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
            }
            s_kptr[t][lane] = off;
            if constexpr (kKvMode != 0u) s_sc[t][lane] = sidx;
            s_mask[t][lane] = static_cast<uint16_t>(lane < r ? my_mask : 0u);
            if (q_act) {
                s_idx[lane]  = int32_t(idx);
                s_last[lane] = last;
            }
            const bool     need = q_act && (idx - wbase > kBK - 16u + 0u) && (wbase + kSelWinW10 < ucnt);
            const uint32_t rm   = static_cast<uint32_t>(__ballot(need)) & 0xFFFFu;
            if (lane == 0u) {
                s_nkeys[t]    = r;
                s_refill_mask = rm;
            }
        }
    };

    v8f32 o_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float m_run  = kNeg;
    float l_part = 0.0f;

    if (w == 0u) merge(0u);
    q4_lds_barrier();
    uint32_t n   = s_nkeys[0];
    uint32_t buf = 0u;
    uint4    kv_pf[4];
    if (n > 0u) k_grouped_load<kKvMode>(kv_pf, k_cache, k_scales, s_kptr[0], s_sc[0], w, lane);

    while (n > 0u) {
        const uint32_t nxt     = buf ^ 1u;
        const uint32_t tile_k0 = s_k0[buf];
        k_grouped_store(s_kv.k, kv_pf, w, lane);
        q4_lds_barrier();  // B1: K tile visible
        vt_grouped_load<kKvMode>(kv_pf, v_cache, v_scales, s_kptr[buf], s_sc[buf], tid);  // V flies during S^T

        v8f32 s0, s1;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) { s0[v] = 0.0f; s1[v] = 0.0f; }
        uint4 qu_cur = q_in ? *reinterpret_cast<const uint4*>(qrow + hh * 8u) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 4
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            uint4 qu_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (ks < 15u && q_in) qu_nxt = *reinterpret_cast<const uint4*>(qrow + (ks + 1u) * 16u + hh * 8u);
            const uint32_t c  = (2u * ks + hh) ^ (qr & 7u);
            const uint4    ka = s_kv.k[qr][c];
            const uint4    kb = s_kv.k[16u + qr][c];
            s0                = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(qu_cur), s0);
            s1                = wmma_bf16(u4_to_v8bf16(kb), u4_to_v8bf16(qu_cur), s1);
            qu_cur            = qu_nxt;
        }

        if (w == 0u) merge(nxt);  // next tile metadata, overlapped with the other waves' softmax

        uint32_t mw0[4] = {0u, 0u, 0u, 0u};
        uint32_t mw1[4] = {0u, 0u, 0u, 0u};
        if (!dense_block) {
            const uint4 mk0 = *reinterpret_cast<const uint4*>(&s_mask[buf][hh * 8u]);
            const uint4 mk1 = *reinterpret_cast<const uint4*>(&s_mask[buf][16u + hh * 8u]);
            mw0[0] = mk0.x; mw0[1] = mk0.y; mw0[2] = mk0.z; mw0[3] = mk0.w;
            mw1[0] = mk1.x; mw1[1] = mk1.y; mw1[2] = mk1.z; mw1[3] = mk1.w;
        }
        float mt = kNeg;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            bool v0, v1;
            if (dense_block) {
                v0 = int32_t(tile_k0 + hh * 8u + v) <= pos_q;
                v1 = int32_t(tile_k0 + 16u + hh * 8u + v) <= pos_q;
            } else {
                const uint32_t m0 = (mw0[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
                const uint32_t m1 = (mw1[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
                v0 = q_in && (((m0 >> qr) & 1u) != 0u);
                v1 = q_in && (((m1 >> qr) & 1u) != 0u);
            }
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
        q4_lds_barrier();  // B2: S^T done with K tile; next-tile metadata visible

        vt_grouped_store(s_kv.vt, tid, kv_pf);
        if (!dense_block) refill(s_refill_mask);
        q4_lds_barrier();  // B3: V^T visible

        const uint32_t n_next = s_nkeys[nxt];
        if (n_next > 0u) k_grouped_load<kKvMode>(kv_pf, k_cache, k_scales, s_kptr[nxt], s_sc[nxt], w, lane);

#pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint32_t d  = dt * 16u + qr;
            const uint32_t sw = (d >> 3) & 3u;
            const uint4    va = s_kv.vt[d][hh ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt]);
            const uint4 vb    = s_kv.vt[d][(2u + hh) ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(vb), u4_to_v8bf16(pb1), o_acc[dt]);
        }
        q4_lds_barrier();  // B0: O^T done with the V^T tile before the next K store
        buf = nxt;
        n   = n_next;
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

// ---- [P16-W12] k_gqa_sparse_wmma_grouped_w12: 7b grouped sparse QSA, 0-bit-identical to k_gqa_sparse_wmma_grouped_7b ----
// MAGNETO_Q4_GQA_W12 (default 1; "0" = legacy 7b kernel). BF16 WMMA + FP32 accumulation only. Same kBK = 32 key sets /
// tile boundaries, same `* 0.0625f` + expf softmax, same ks = 0..15 S^T order, same o_acc rescale and sigmoid(gate)
// epilogue as 7b; single-buffered LDS metadata, NO V prefetch registers held across softmax / O^T (W10 lesson). Changes:
//   * stage_k_grouped (4 independent 16 B global loads per thread, wave-uniform row r = it * 8 + w);
//   * loop-invariant q_in / pos_q / qrow / page-table row hoisted out of the tile loop; t0 / nrows / slot stay uniform
//     registers (no s_t0 / s_nrows / s_slot LDS); n_keys / dense / refill mask are readfirstlane'd (scalar branches);
//   * dense blocks (S <= 2051): no third pre-loop barrier, no s_mask build (wave 0's 16-iteration per-key loop) and no
//     s_mask reads: validity is `key <= pos_q` against the per-wave dense_k0 register (keys >= n_keys are > max pos_q,
//     so this equals 7b's mask bit exactly); single-page tiles read ONE page_table entry (lane 0) + __shfl broadcast;
//   * sparse blocks: 48-entry sel windows with s_wbase + lazy s_refill_mask refill (skipped entirely when no query's
//     window runs low), and aligned step-16 / step-8 / step-4 run fast-forward in the wave-0 merge (exact for the
//     sorted, unique k_qsa_select lists 7b's step-4 check already assumes; emits the identical key / mask sequence).
// Static LDS: 20,628 B (BF16) / 20,752 B (FP8 / INT8) <= 21,504 B (3 WGs / WGP).
constexpr uint32_t kSelWinW12 = 48u;
static_assert(kSelWinW12 % 4u == 0u && kSelWinW12 >= kBK + 16u && kBQ * (kSelWinW12 / 4u) <= 256u,
              "W12 refill: one 16 B quad per thread, window covers one full tile + the step-16 probe");

__device__ __forceinline__ uint32_t q4_uniform_u32(uint32_t x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(x)));
#else
    return x;
#endif
}

std::atomic<int> g_gqa_wmma_w12_override{-1};

// MAGNETO_Q4_GQA_W12 (default 1; "0" = legacy 7b grouped kernel). Read once and cached; the test override (>= 0) wins.
bool gqa_w12_enabled() noexcept {
    const int ov = g_gqa_wmma_w12_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GQA_W12");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P16-W14] skip_sparse != 0u: only the exact-dense blocks (all 16 rows ok, pos <= 2050, sel_count == pos + 1) are
// computed; every other (sparse) block returns right after the s_dense broadcast and is owned by
// k_gqa_sparse_wmma_qpack_w14.
template <uint32_t kKvMode>
__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_grouped_w12(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, uint32_t skip_sparse, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTileGrouped s_kv;
    __shared__ uint64_t      s_kptr[kBK];
    [[maybe_unused]] __shared__ uint32_t s_sc[kKvMode != 0u ? kBK : 1u];  // FP8 / INT8 only: per-slot scale index
    __shared__ __attribute__((aligned(16))) int32_t  s_sel_buf[kBQ * kSelWinW12];
    __shared__ __attribute__((aligned(16))) uint16_t s_mask[kBK];  // sparse blocks only
    __shared__ int32_t  s_idx[kBQ];
    __shared__ int32_t  s_last[kBQ];
    __shared__ int32_t  s_cnt[kBQ];
    __shared__ int32_t  s_qpos[kBQ];
    __shared__ int32_t  s_wbase[kBQ];
    __shared__ uint32_t s_nkeys;
    __shared__ uint32_t s_refill_mask;
    __shared__ uint32_t s_dense;
    __shared__ uint32_t s_max_qpos;
    static_assert(sizeof(KVTileGrouped) + kBK * 8u + (kKvMode != 0u ? kBK : 1u) * 4u + kBQ * kSelWinW12 * 4u +
                          kBK * 2u + 5u * kBQ * 4u + 4u * 4u <= 21504u,
                  "W12 static LDS must stay <= 21504 B (3 WGs / WGP)");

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
    // Coalesced, division-free refill of the 48-entry windows of the queries in `rmask` (window base = idx & ~3):
    // threads 0..127 cover quads 0..7 (8 lanes = 128 B per query), threads 128..191 cover quads 8..11.
    auto refill = [&](uint32_t rmask) {
        if (tid < kBQ * (kSelWinW12 / 4u)) {
            uint32_t qq, j;
            if (tid < 128u) { qq = tid >> 3; j = tid & 7u; }
            else            { qq = (tid - 128u) >> 2; j = 8u + (tid & 3u); }
            if (((rmask >> qq) & 1u) == 0u) return;
            const uint32_t ucnt = uint32_t(s_cnt[qq]);
            const uint32_t base = uint32_t(s_idx[qq]) & ~3u;
            const uint32_t e0   = base + 4u * j;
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
            *reinterpret_cast<int4*>(&s_sel_buf[qq * kSelWinW12 + 4u * j]) = val;
            if (j == 0u) s_wbase[qq] = int32_t(base);
        }
    };
    q4_lds_barrier();
    if (w == 0u) {
        const bool     q_act    = (lane < nrows);
        const int32_t  qp       = q_act ? s_qpos[lane] : -1;
        const bool     dense_ok = !q_act || (qp >= 0 && qp <= 2050 && s_cnt[lane] == qp + 1);
        const uint32_t any_bad  = static_cast<uint32_t>(__ballot(!dense_ok));
        int32_t        mq       = q_act ? qp : -1;
        mq                      = max(mq, __shfl_xor(mq, 1, 32));
        mq                      = max(mq, __shfl_xor(mq, 2, 32));
        mq                      = max(mq, __shfl_xor(mq, 4, 32));
        mq                      = max(mq, __shfl_xor(mq, 8, 32));
        if (lane == 0u) {
            s_dense    = (slot >= 0 && mq >= 0 && any_bad == 0u) ? 1u : 0u;
            s_max_qpos = static_cast<uint32_t>(mq >= 0 ? mq : 0);
        }
    }
    q4_lds_barrier();
    const bool     dense_block = q4_uniform_u32(s_dense) != 0u;
    if (skip_sparse != 0u && !dense_block) return;  // block-uniform, after pre-loop barrier: sparse groups belong to qpack_w14
    const uint32_t dense_end   = q4_uniform_u32(s_max_qpos) + 1u;  // wave 0, dense blocks only
    if (!dense_block) {  // block-uniform: dense blocks never touch s_sel_buf / s_wbase
        refill(0xFFFFu);
        q4_lds_barrier();
    }

    const uint32_t     qr        = lane & 15u;
    const uint32_t     hh        = lane >> 4;
    const bool         pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t     pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t     pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ? 1u : 2u);
    // Loop-invariant per-lane Q / position state (s_qpos is final after the first barrier).
    const bool         q_in   = qr < nrows;
    const int32_t      pos_q  = q_in ? s_qpos[qr] : -1;
    const uint16_t*    qrow   = q + (uint64_t(t0 + (q_in ? qr : 0u)) * nq + hq) * kHd;
    const int32_t*     pt_row = page_table + (slot >= 0 ? uint64_t(uint32_t(slot)) * max_pages : 0ull);

    v8f32 o_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float    m_run    = kNeg;
    float    l_part   = 0.0f;
    uint32_t dense_k0 = 0u;  // every wave: first key of the current / next dense tile (uniform register)

    while (true) {
        if (w == 0u) {
            if (dense_block) {
                const uint32_t k0  = dense_k0;
                const uint32_t r   = (k0 < dense_end) ? min(kBK, dense_end - k0) : 0u;
                uint64_t       off = kNoRow;
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 / INT8 scale float index of the row
                if (pt_pow2 && ((k0 & pt_mask) + kBK <= page_tokens)) {
                    // Wave-uniform: the whole tile lies in one page -> ONE page_table read + broadcast.
                    const uint32_t p_idx = k0 >> pt_shift;
                    if (r > 0u && p_idx < max_pages) {
                        int32_t pg = 0;
                        if (lane == 0u) pg = pt_row[p_idx];
                        const int32_t page = __shfl(pg, 0, 32);
                        if (lane < r) {
                            const uint32_t row = (k0 & pt_mask) + lane;
                            off                = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                            if constexpr (kKvMode != 0u) {
                                sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                            }
                        }
                    }
                } else if (lane < r) {
                    const uint32_t upos  = k0 + lane;
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                if (lane == 0u) s_nkeys = r;
            } else {
                const bool     q_act = (lane < nrows);
                const uint32_t ucnt  = q_act ? uint32_t(s_cnt[lane]) : 0u;
                const int32_t  qlim  = q_act ? s_qpos[lane] : -1;
                uint32_t       idx   = q_act ? uint32_t(s_idx[lane]) : 0u;
                int32_t        last  = q_act ? s_last[lane] : -1;
                const uint32_t wbase = q_act ? uint32_t(s_wbase[lane]) : 0u;
                const int32_t* wbuf  = &s_sel_buf[(lane & 15u) * kSelWinW12];
                const int32_t* tselq = sel + uint64_t(t0 + (q_act ? lane : 0u)) * sel_stride;
                auto sel_at = [&](uint32_t i) -> int32_t {
                    const uint32_t o = i - wbase;
                    return (o < kSelWinW12) ? wbuf[o] : tselq[i];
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
                    if ((kmin & 3) == 0 && r + 4u <= kBK && kmin < 0x7FFFFFF0) {
                        // Largest aligned run first (16 -> 8 -> 4); kmin / r are wave-uniform so the probe loop is too.
                        uint32_t cand = ((kmin & 15) == 0 && r + 16u <= kBK) ? 16u
                                        : (((kmin & 7) == 0 && r + 8u <= kBK) ? 8u : 4u);
                        while (true) {
                            const int32_t kend = kmin + int32_t(cand) - 1;
                            bool          ok;
                            if (hit) {
                                ok = (idx + cand - 1u < ucnt) && (kend <= qlim) && (sel_at(idx + cand - 1u) == kend);
                            } else {
                                ok = (uint32_t(nk) - uint32_t(kmin)) >= cand;
                            }
                            if (static_cast<uint32_t>(__ballot(!ok)) == 0u) {
                                step = cand;
                                break;
                            }
                            if (cand == 4u) break;
                            cand >>= 1;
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
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 / INT8 scale float index of the row
                if (lane < r && my_key >= 0) {
                    const uint32_t upos  = uint32_t(my_key);
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                s_mask[lane] = static_cast<uint16_t>(lane < r ? my_mask : 0u);
                if (q_act) {
                    s_idx[lane]  = int32_t(idx);
                    s_last[lane] = last;
                }
                // Lazy refill: only queries whose window has < kBK unread entries left AND more entries beyond it.
                const bool     need = q_act && (idx - wbase > kSelWinW12 - kBK) && (wbase + kSelWinW12 < ucnt);
                const uint32_t rm   = static_cast<uint32_t>(__ballot(need)) & 0xFFFFu;
                if (lane == 0u) {
                    s_nkeys       = r;
                    s_refill_mask = rm;
                }
            }
        }
        q4_lds_barrier();  // B0
        const uint32_t n_keys = q4_uniform_u32(s_nkeys);
        if (n_keys == 0u) break;

        stage_k_grouped<kKvMode>(s_k, k_cache, k_scales, s_kptr, s_sc, w, lane);
        const uint32_t tile_k0 = dense_k0;
        if (dense_block) {
            dense_k0 += n_keys;
        } else {
            const uint32_t rm = q4_uniform_u32(s_refill_mask);
            if (rm != 0u) refill(rm);
        }
        q4_lds_barrier();  // B1

        v8f32 s0, s1;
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

        float mt = kNeg;
        if (dense_block) {
            // s0[v] / s1[v] hold keys tile_k0 + hh * 8 + v / tile_k0 + 16 + hh * 8 + v; pos_q = -1 for !q_in rows.
            const int32_t dlim = pos_q - int32_t(tile_k0 + hh * 8u);
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                const bool v0 = int32_t(v) <= dlim;
                const bool v1 = int32_t(16u + v) <= dlim;
                s0[v]         = v0 ? s0[v] * 0.0625f : kNeg;
                s1[v]         = v1 ? s1[v] * 0.0625f : kNeg;
                mt            = fmaxf(mt, fmaxf(s0[v], s1[v]));
            }
        } else {
            const uint4    mk0    = *reinterpret_cast<const uint4*>(&s_mask[hh * 8u]);
            const uint4    mk1    = *reinterpret_cast<const uint4*>(&s_mask[16u + hh * 8u]);
            const uint32_t mw0[4] = {mk0.x, mk0.y, mk0.z, mk0.w};
            const uint32_t mw1[4] = {mk1.x, mk1.y, mk1.z, mk1.w};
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

        stage_vt_grouped<kKvMode>(s_kv.vt, v_cache, v_scales, s_kptr, s_sc, tid);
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

// ---- [P16-W15] k_gqa_sparse_wmma_grouped_w15: W12 + V^T register prefetch + log2-domain exp2f softmax (sparse blocks) ----
// MAGNETO_Q4_GQA_W15 (default 1; "0" = W12). Same 16-token grouped key union (kBQ = 16; the Wave 14 2-token union regressed),
// same merge / page lookup / LDS layout / barriers B0..B3 as k_gqa_sparse_wmma_grouped_w12 (no new __shared__, <= 21,504 B:
// 3 WGs / WGP), BF16 WMMA + FP32 accumulation only. Changes:
//   * V^T staging is split: the global loads of the thread's 4 x 8-dim chunks (key tid >> 3, BF16: 4 x 16 B; FP8 / INT8:
//     4 x 8 B raw codes + the row's F32 scale, dequantized only AFTER B2) are issued right after the S^T WMMA loop, so the
//     V-cache latency hides behind the softmax, the o_acc rescale and B2; only the pair shuffle + transposed LDS store
//     (vt_grouped_store, identical layout to stage_vt_grouped) stays between B2 and B3. The V^T tile is bit-identical.
//   * sparse blocks: scores are pre-scaled by 1 / 16 * log2(e) (kScoreLog2) and m_run / m_new / corr live in log2 units
//     (exp2f -> v_exp_f32 directly; finite kNeg / kNegHalf sentinels unchanged).
//   * dense blocks (S <= 2051 exact-dense groups): W12's `* 0.0625f` + expf math verbatim (block-uniform branch), so the
//     QSA exact-dense gate (sparse path == dense attention for contexts <= 2051) keeps W12's bits.
constexpr uint32_t kW15VtChunks = 4u;  // 8-dim chunks per thread of the 32-key x 256-dim V tile (256 threads)

std::atomic<int>      g_gqa_wmma_w15_override{-1};
std::atomic<uint64_t> g_gqa_w15_launches{0};

// MAGNETO_Q4_GQA_W15 env value (default 1; "0" disables). Read once and cached (HipGraph-invariant).
bool gqa_w15_env_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GQA_W15");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P17-W17] MAGNETO_Q4_GQA_W17 (default 1; "0" = the exact W15 kernel instantiation). Unlike the cached W12..W16 readers this
// is re-read from the environment on every host launch (a getenv is ns-scale and host-only; the choice is baked into the
// captured kernel node, so HipGraph replay is unaffected), so setenv between launches takes effect in-process. A test
// override (>= 0) beats the env.
std::atomic<int>      g_gqa_w17_override{-1};
std::atomic<uint64_t> g_gqa_w17_launches{0};
std::atomic<uint64_t> g_gqa_w17_dense_launches{0};  // k_gqa_attn_wmma_w17 launches (dense Class F prefill)

bool gqa_w17_enabled() noexcept {
    const int ov = g_gqa_w17_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* e = std::getenv("MAGNETO_Q4_GQA_W17");
    return !(e != nullptr && std::string_view(e) == "0");
}

// V^T global loads of this thread (no dequant: FP8 / INT8 codes stay raw until after B2).
template <uint32_t kKvMode>
__device__ __forceinline__ void vt_w15_load([[maybe_unused]] uint4 (&vb)[kW15VtChunks],
                                            [[maybe_unused]] uint2 (&vq)[kW15VtChunks], [[maybe_unused]] float& vsc,
                                            const uint8_t* __restrict__ v_cache,
                                            [[maybe_unused]] const float* __restrict__ v_scales,
                                            const uint64_t* s_vptr, [[maybe_unused]] const uint32_t* s_sc,
                                            uint32_t tid) {
    const uint32_t r   = tid >> 3;
    const uint32_t lc  = tid & 7u;
    const uint64_t off = s_vptr[r];
    const bool     ok  = off != kNoRow;
    if constexpr (kKvMode != 0u) {
        vsc = ok ? v_scales[s_sc[r]] : 0.0f;
#pragma unroll
        for (uint32_t cq = 0u; cq < kW15VtChunks; ++cq) {
            const uint32_t c = cq * 8u + lc;
            vq[cq] = ok ? *reinterpret_cast<const uint2*>(v_cache + off + c * 8u) : make_uint2(0u, 0u);
        }
    } else {
#pragma unroll
        for (uint32_t cq = 0u; cq < kW15VtChunks; ++cq) {
            const uint32_t c = cq * 8u + lc;
            vb[cq] = ok ? *reinterpret_cast<const uint4*>(v_cache + off + c * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// Dequant (FP8 / INT8: the same kv_dequant8 / kv_dequant8_q8 RNE as kv_load8; kNoRow rows: code 0 x scale 0 = +0) + the
// pair shuffle / transposed LDS stores of stage_vt_grouped (vt_grouped_store). Called by all 256 threads (shuffles).
template <uint32_t kKvMode>
__device__ __forceinline__ void vt_w15_store(uint4 (*s_vt)[4], uint32_t tid,
                                             [[maybe_unused]] const uint4 (&vb)[kW15VtChunks],
                                             [[maybe_unused]] const uint2 (&vq)[kW15VtChunks],
                                             [[maybe_unused]] float vsc) {
    if constexpr (kKvMode == 0u) {
        vt_grouped_store(s_vt, tid, vb);
    } else {
        uint4 u[kW15VtChunks];
#pragma unroll
        for (uint32_t cq = 0u; cq < kW15VtChunks; ++cq) {
            if constexpr (kKvMode == 2u) u[cq] = kv_dequant8_q8(vq[cq], vsc);
            else                         u[cq] = kv_dequant8(vq[cq], vsc);
        }
        vt_grouped_store(s_vt, tid, u);
    }
}

// [P17-W17] kW17 (MAGNETO_Q4_GQA_W17): bit-identical to kW17 = false; the tile loop is unchanged (a first attempt that
// skipped the empty second 16-key half of tail tiles via a branch split the 128-VGPR o_acc live range and spilled: removed).
// The only difference is heaviest-first block order (see the block mapping below). Neither changes any block's arithmetic, so the output stays 0-bit equal to W15.
// Considered and NOT done (cannot be validated without ISA dumps / hardware A/B): the 32-key tile already rescales O once per
// tile (not per 16 keys); caching Q in VGPRs (+64) or a 9th builder wave would push the 256-VGPR / 3-WG-per-WGP budget; 64-key
// tiles / more LDS were W16's regression.
template <uint32_t kKvMode, bool kW17 = false>
__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_grouped_w15(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTileGrouped s_kv;
    __shared__ uint64_t      s_kptr[kBK];
    [[maybe_unused]] __shared__ uint32_t s_sc[kKvMode != 0u ? kBK : 1u];  // FP8 / INT8 only: per-slot scale index
    __shared__ __attribute__((aligned(16))) int32_t  s_sel_buf[kBQ * kSelWinW12];
    __shared__ __attribute__((aligned(16))) uint16_t s_mask[kBK];  // sparse blocks only
    __shared__ int32_t  s_idx[kBQ];
    __shared__ int32_t  s_last[kBQ];
    __shared__ int32_t  s_cnt[kBQ];
    __shared__ int32_t  s_qpos[kBQ];
    __shared__ int32_t  s_wbase[kBQ];
    __shared__ uint32_t s_nkeys;
    __shared__ uint32_t s_refill_mask;
    __shared__ uint32_t s_dense;
    __shared__ uint32_t s_max_qpos;
    static_assert(sizeof(KVTileGrouped) + kBK * 8u + (kKvMode != 0u ? kBK : 1u) * 4u + kBQ * kSelWinW12 * 4u +
                          kBK * 2u + 5u * kBQ * 4u + 4u * 4u <= 21504u,
                  "W15 static LDS must stay <= 21504 B (3 WGs / WGP)");
    static_assert(kBK * 8u == 256u && kW15VtChunks * 8u * 8u == kHd,
                  "W15 V^T staging: 256 threads = 32 keys x 8 lanes, 4 x 8-dim chunks (8 lanes x 4 = 32 chunks = 256 dims)");

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;
    const uint32_t kvh   = blockIdx.y;
    const uint32_t ratio = nq / nkv;
    const uint32_t hq    = kvh * ratio + w;
    uint16_t* const s_k  = s_kv.k;

    // [P17-W17] heaviest-first block order: the work of a 16-token block grows with its position (exact-dense ramp up to
    // 2051 keys, flat ~2051 keys afterwards), and the hardware dispatches workgroups in ascending linear id, so the
    // legacy ascending order leaves the longest blocks for the tail of the grid. kW17 maps blockIdx.x to the chunk index
    // counted from the END (padding blocks >= total exit here as before). Every block computes the same values.
    uint32_t blk = blockIdx.x;
    if constexpr (kW17) {
        uint32_t total = 0u;
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            const int32_t b0 = cu_seqlens[s];
            const int32_t b1 = cu_seqlens[s + 1u];
            total += (b1 > b0) ? (uint32_t(b1 - b0) + kBQ - 1u) / kBQ : 0u;
        }
        if (blockIdx.x >= total) return;  // block-uniform
        blk = total - 1u - blockIdx.x;
    }
    uint32_t t0 = 0u, nrows = 0u, first = 0u;
    bool     found = false;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  b0  = cu_seqlens[s];
        const int32_t  b1  = cu_seqlens[s + 1u];
        const uint32_t len = (b1 > b0) ? uint32_t(b1 - b0) : 0u;
        const uint32_t nch = (len + kBQ - 1u) / kBQ;
        if (blk < first + nch) {
            t0    = uint32_t(b0) + (blk - first) * kBQ;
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
    // W12's coalesced, division-free refill of the 48-entry windows of the queries in `rmask`.
    auto refill = [&](uint32_t rmask) {
        if (tid < kBQ * (kSelWinW12 / 4u)) {
            uint32_t qq, j;
            if (tid < 128u) { qq = tid >> 3; j = tid & 7u; }
            else            { qq = (tid - 128u) >> 2; j = 8u + (tid & 3u); }
            if (((rmask >> qq) & 1u) == 0u) return;
            const uint32_t ucnt = uint32_t(s_cnt[qq]);
            const uint32_t base = uint32_t(s_idx[qq]) & ~3u;
            const uint32_t e0   = base + 4u * j;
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
            *reinterpret_cast<int4*>(&s_sel_buf[qq * kSelWinW12 + 4u * j]) = val;
            if (j == 0u) s_wbase[qq] = int32_t(base);
        }
    };
    q4_lds_barrier();
    if (w == 0u) {
        const bool     q_act    = (lane < nrows);
        const int32_t  qp       = q_act ? s_qpos[lane] : -1;
        const bool     dense_ok = !q_act || (qp >= 0 && qp <= 2050 && s_cnt[lane] == qp + 1);
        const uint32_t any_bad  = static_cast<uint32_t>(__ballot(!dense_ok));
        int32_t        mq       = q_act ? qp : -1;
        mq                      = max(mq, __shfl_xor(mq, 1, 32));
        mq                      = max(mq, __shfl_xor(mq, 2, 32));
        mq                      = max(mq, __shfl_xor(mq, 4, 32));
        mq                      = max(mq, __shfl_xor(mq, 8, 32));
        if (lane == 0u) {
            s_dense    = (slot >= 0 && mq >= 0 && any_bad == 0u) ? 1u : 0u;
            s_max_qpos = static_cast<uint32_t>(mq >= 0 ? mq : 0);
        }
    }
    q4_lds_barrier();
    const bool     dense_block = q4_uniform_u32(s_dense) != 0u;
    const uint32_t dense_end   = q4_uniform_u32(s_max_qpos) + 1u;  // wave 0, dense blocks only
    if (!dense_block) {  // block-uniform: dense blocks never touch s_sel_buf / s_wbase
        refill(0xFFFFu);
        q4_lds_barrier();
    }

    const uint32_t     qr        = lane & 15u;
    const uint32_t     hh        = lane >> 4;
    const bool         pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t     pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t     pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ? 1u : 2u);
    const bool         q_in   = qr < nrows;
    const int32_t      pos_q  = q_in ? s_qpos[qr] : -1;
    const uint16_t*    qrow   = q + (uint64_t(t0 + (q_in ? qr : 0u)) * nq + hq) * kHd;
    const int32_t*     pt_row = page_table + (slot >= 0 ? uint64_t(uint32_t(slot)) * max_pages : 0ull);

    v8f32 o_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float    m_run    = kNeg;  // dense blocks: natural-log units (W12); sparse blocks: log2 units
    float    l_part   = 0.0f;
    uint32_t dense_k0 = 0u;  // every wave: first key of the current / next dense tile (uniform register)
    uint4    vb[kW15VtChunks];  // V^T staging registers (BF16)
    uint2    vq[kW15VtChunks];  // V^T staging registers (FP8 / INT8 raw codes)
    float    vsc = 0.0f;        // FP8 / INT8 row scale of this thread's V row
#pragma unroll
    for (uint32_t cq = 0u; cq < kW15VtChunks; ++cq) {
        vb[cq] = make_uint4(0u, 0u, 0u, 0u);
        vq[cq] = make_uint2(0u, 0u);
    }

    while (true) {
        if (w == 0u) {
            if (dense_block) {
                const uint32_t k0  = dense_k0;
                const uint32_t r   = (k0 < dense_end) ? min(kBK, dense_end - k0) : 0u;
                uint64_t       off = kNoRow;
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 / INT8 scale float index of the row
                if (pt_pow2 && ((k0 & pt_mask) + kBK <= page_tokens)) {
                    const uint32_t p_idx = k0 >> pt_shift;
                    if (r > 0u && p_idx < max_pages) {
                        int32_t pg = 0;
                        if (lane == 0u) pg = pt_row[p_idx];
                        const int32_t page = __shfl(pg, 0, 32);
                        if (lane < r) {
                            const uint32_t row = (k0 & pt_mask) + lane;
                            off                = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                            if constexpr (kKvMode != 0u) {
                                sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                            }
                        }
                    }
                } else if (lane < r) {
                    const uint32_t upos  = k0 + lane;
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                if (lane == 0u) s_nkeys = r;
            } else {
                const bool     q_act = (lane < nrows);
                const uint32_t ucnt  = q_act ? uint32_t(s_cnt[lane]) : 0u;
                const int32_t  qlim  = q_act ? s_qpos[lane] : -1;
                uint32_t       idx   = q_act ? uint32_t(s_idx[lane]) : 0u;
                int32_t        last  = q_act ? s_last[lane] : -1;
                const uint32_t wbase = q_act ? uint32_t(s_wbase[lane]) : 0u;
                const int32_t* wbuf  = &s_sel_buf[(lane & 15u) * kSelWinW12];
                const int32_t* tselq = sel + uint64_t(t0 + (q_act ? lane : 0u)) * sel_stride;
                auto sel_at = [&](uint32_t i) -> int32_t {
                    const uint32_t o = i - wbase;
                    return (o < kSelWinW12) ? wbuf[o] : tselq[i];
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
                    if ((kmin & 3) == 0 && r + 4u <= kBK && kmin < 0x7FFFFFF0) {
                        uint32_t cand = ((kmin & 15) == 0 && r + 16u <= kBK) ? 16u
                                        : (((kmin & 7) == 0 && r + 8u <= kBK) ? 8u : 4u);
                        while (true) {
                            const int32_t kend = kmin + int32_t(cand) - 1;
                            bool          ok;
                            if (hit) {
                                ok = (idx + cand - 1u < ucnt) && (kend <= qlim) && (sel_at(idx + cand - 1u) == kend);
                            } else {
                                ok = (uint32_t(nk) - uint32_t(kmin)) >= cand;
                            }
                            if (static_cast<uint32_t>(__ballot(!ok)) == 0u) {
                                step = cand;
                                break;
                            }
                            if (cand == 4u) break;
                            cand >>= 1;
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
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 / INT8 scale float index of the row
                if (lane < r && my_key >= 0) {
                    const uint32_t upos  = uint32_t(my_key);
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                s_mask[lane] = static_cast<uint16_t>(lane < r ? my_mask : 0u);
                if (q_act) {
                    s_idx[lane]  = int32_t(idx);
                    s_last[lane] = last;
                }
                const bool     need = q_act && (idx - wbase > kSelWinW12 - kBK) && (wbase + kSelWinW12 < ucnt);
                const uint32_t rm   = static_cast<uint32_t>(__ballot(need)) & 0xFFFFu;
                if (lane == 0u) {
                    s_nkeys       = r;
                    s_refill_mask = rm;
                }
            }
        }
        q4_lds_barrier();  // B0
        const uint32_t n_keys = q4_uniform_u32(s_nkeys);
        if (n_keys == 0u) break;

        stage_k_grouped<kKvMode>(s_k, k_cache, k_scales, s_kptr, s_sc, w, lane);
        const uint32_t tile_k0 = dense_k0;
        if (dense_block) {
            dense_k0 += n_keys;
        } else {
            const uint32_t rm = q4_uniform_u32(s_refill_mask);
            if (rm != 0u) refill(rm);
        }
        q4_lds_barrier();  // B1

        v8f32 s0, s1;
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

        // V^T global loads of this tile: issued after the Q loads of the S^T loop (in-order load counter), consumed only
        // after B2 -> the V latency overlaps the softmax, the o_acc rescale and B2. s_kptr / s_sc stay valid until the
        // next B0 (wave 0 rewrites them only after B3).
        vt_w15_load<kKvMode>(vb, vq, vsc, v_cache, v_scales, s_kptr, s_sc, tid);

        float mt = kNeg;
        if (dense_block) {
            // W12 verbatim: natural-log scores (* 1 / 16).
            const int32_t dlim = pos_q - int32_t(tile_k0 + hh * 8u);
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                const bool v0 = int32_t(v) <= dlim;
                const bool v1 = int32_t(16u + v) <= dlim;
                s0[v]         = v0 ? s0[v] * 0.0625f : kNeg;
                s1[v]         = v1 ? s1[v] * 0.0625f : kNeg;
                mt            = fmaxf(mt, fmaxf(s0[v], s1[v]));
            }
        } else {
            // log2-domain scores: s * (1 / 16) * log2(e).
            const uint4    mk0    = *reinterpret_cast<const uint4*>(&s_mask[hh * 8u]);
            const uint4    mk1    = *reinterpret_cast<const uint4*>(&s_mask[16u + hh * 8u]);
            const uint32_t mw0[4] = {mk0.x, mk0.y, mk0.z, mk0.w};
            const uint32_t mw1[4] = {mk1.x, mk1.y, mk1.z, mk1.w};
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                const uint32_t m0 = (mw0[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
                const uint32_t m1 = (mw1[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
                const bool     v0 = q_in && (((m0 >> qr) & 1u) != 0u);
                const bool     v1 = q_in && (((m1 >> qr) & 1u) != 0u);
                s0[v]             = v0 ? s0[v] * kScoreLog2 : kNeg;
                s1[v]             = v1 ? s1[v] * kScoreLog2 : kNeg;
                mt                = fmaxf(mt, fmaxf(s0[v], s1[v]));
            }
        }
        mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
        const float m_new = fmaxf(m_run, mt);
        float       corr;
        float       psum = 0.0f;
        if (dense_block) {  // block-uniform: W12's expf softmax (natural-log units)
            corr = expf(m_run - m_new);
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                s0[v] = (s0[v] > kNegHalf) ? expf(s0[v] - m_new) : 0.0f;
                s1[v] = (s1[v] > kNegHalf) ? expf(s1[v] - m_new) : 0.0f;
                psum += s0[v] + s1[v];
            }
        } else {  // log2 units: v_exp_f32 directly, no range-reduction multiply
            corr = exp2f(m_run - m_new);
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                s0[v] = (s0[v] > kNegHalf) ? exp2f(s0[v] - m_new) : 0.0f;
                s1[v] = (s1[v] > kNegHalf) ? exp2f(s1[v] - m_new) : 0.0f;
                psum += s0[v] + s1[v];
            }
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
        q4_lds_barrier();  // B2: every wave is done reading the K tile (V^T aliases it)

        vt_w15_store<kKvMode>(s_kv.vt, tid, vb, vq, vsc);
        q4_lds_barrier();  // B3

#pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint32_t d  = dt * 16u + qr;
            const uint32_t sw = (d >> 3) & 3u;
            const uint4    va = s_kv.vt[d][hh ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt]);
            const uint4 vbv   = s_kv.vt[d][(2u + hh) ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(vbv), u4_to_v8bf16(pb1), o_acc[dt]);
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

// ==== [P23] k_gqa_sparse_wmma_grouped_p23: software-pipelined W15 / W17 (MAGNETO_Q4_PF_QSA_P23, default 1; "0" = W15 / W17) ======
// Why W15 is slow (post-P22 rocprofv3: 12.74 ms / call 1x, 6.21 ms TP=2, ~6x the WMMA floor of its 64 WMMA per wave per tile): every
// 32-key tile is a fully SERIAL chain  [wave 0 key merge] -> B0 -> [K global loads, latency fully exposed] -> LDS -> B1 -> S^T ->
// softmax -> B2 -> V^T -> B3 -> P V, so per tile the block pays the wave-0 merge (7 waves parked at B0) PLUS one full global-load
// round trip of the K tile before any WMMA can start. The failed alternatives attacked other things: P20 (32-token blocks, 16 waves)
// regrouped the online softmax and doubled the union of keys per block; P21 (split-D) needed 6 barriers / tile and changed the score
// chain (ulp drift); W16 (64-key tiles) spilled the LDS budget to 2 WGs / WGP.
// P23 keeps W15's block, tile, union order, LDS layout (+ 336 B), barriers per tile (4) and EVERY arithmetic instruction, and only
// re-times the two latency sources:
//   * the key table of tile t + 1 (wave 0's merge, W15's code verbatim) is built DURING tile t, after wave 0's V loads are issued and
//     its softmax is packed (between B1 and B2: its V latency hides under the merge), into the other half of a double-buffered table
//     (s_kptr / s_sc / s_mask / s_nkeys / s_refill_mask [2]): the merge no longer runs while 7 waves wait at B0;
//   * the K tile of t + 1 is loaded into 4 uint4 registers (BF16; FP8 / INT8: raw 8 B codes + the row scale, dequantized at the LDS
//     store exactly like kv_load8 / vt_w15_store) right after B2 + the V^T store of tile t, so its global latency overlaps B3 and the
//     32 P V WMMAs of tile t; after a B0' (every wave done reading V^T, which aliases K) the registers are stored and B1 follows.
//   * the sel-window refill of the table built for t + 1 runs between B2 and B3 of tile t (W15: between B0 and B1 of t + 1): it still
//     follows the merge that requested it and precedes the next merge (which runs after B1 of t + 1), so window contents are W15's.
// Per tile: B1 | S^T + V loads + softmax + [wave 0: merge t + 1] | B2 | V^T store + refill + K(t + 1) loads | B3 | P V | B0' | K store.
// VGPRs at wave 0's merge: o_acc (128) + V^T staging (16) + pb0 / pb1 (8) + the merge state -- s0 / s1 are already dead.
// Same tiles, same keys per tile, same K / V^T bytes, same WMMA order, same softmax => out is 0-bit-diff vs W15 / W17 (therefore the
// QSA exact-dense <= 2051 parity is W15's). kW17 = W17's heaviest-first block order. VGPRs: the K registers (16) are live only from
// after the V^T store (vb dead) through P V (s0 / s1 dead), i.e. below W15's softmax-phase peak (o_acc 128 + vb 16 + s0 / s1 16).
// Static LDS = W15's 20,628 B (BF16) + 336 B = 20,964 B (<= 21,504 B: 3 WGs / WGP kept). LDS-only barriers, none inside a
// lane- / wave-dependent branch; every loop exit is block-uniform (n_keys from LDS after a barrier).
// [P27] kDenseOnly (MAGNETO_Q4_PF_QSA_P27): sparse blocks exit right after the block-uniform s_dense broadcast (before any tile work;
// k_gqa_sparse_wmma_bq8_p27 owns them); exact-dense blocks run the unchanged code => bit-identical to kDenseOnly = false on them.
template <uint32_t kKvMode, bool kW17 = false, bool kDenseOnly = false>
__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_grouped_p23(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTileGrouped s_kv;
    __shared__ uint64_t      s_kptr[2][kBK];
    [[maybe_unused]] __shared__ uint32_t s_sc[2][kKvMode != 0u ? kBK : 1u];  // FP8 / INT8 only: per-slot scale index
    __shared__ __attribute__((aligned(16))) int32_t  s_sel_buf[kBQ * kSelWinW12];
    __shared__ __attribute__((aligned(16))) uint16_t s_mask[2][kBK];  // sparse blocks only
    __shared__ int32_t  s_idx[kBQ];
    __shared__ int32_t  s_last[kBQ];
    __shared__ int32_t  s_cnt[kBQ];
    __shared__ int32_t  s_qpos[kBQ];
    __shared__ int32_t  s_wbase[kBQ];
    __shared__ uint32_t s_nkeys[2];
    __shared__ uint32_t s_refill_mask[2];
    __shared__ uint32_t s_dense;
    __shared__ uint32_t s_max_qpos;
    static_assert(sizeof(KVTileGrouped) + 2u * kBK * 8u + 2u * (kKvMode != 0u ? kBK : 1u) * 4u + kBQ * kSelWinW12 * 4u +
                          2u * kBK * 2u + 5u * kBQ * 4u + 6u * 4u <= 21504u,
                  "P23 static LDS must stay <= 21504 B (3 WGs / WGP)");
    static_assert(kBK * 8u == 256u && kW15VtChunks * 8u * 8u == kHd,
                  "P23 V^T staging: 256 threads = 32 keys x 8 lanes, 4 x 8-dim chunks (8 lanes x 4 = 32 chunks = 256 dims)");

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;
    const uint32_t kvh   = blockIdx.y;
    const uint32_t ratio = nq / nkv;
    const uint32_t hq    = kvh * ratio + w;
    uint16_t* const s_k  = s_kv.k;

    // ---- block -> 16-token chunk (W15 / W17 verbatim) ----
    uint32_t blk = blockIdx.x;
    if constexpr (kW17) {
        uint32_t total = 0u;
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            const int32_t b0 = cu_seqlens[s];
            const int32_t b1 = cu_seqlens[s + 1u];
            total += (b1 > b0) ? (uint32_t(b1 - b0) + kBQ - 1u) / kBQ : 0u;
        }
        if (blockIdx.x >= total) return;  // block-uniform
        blk = total - 1u - blockIdx.x;
    }
    uint32_t t0 = 0u, nrows = 0u, first = 0u;
    bool     found = false;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  b0  = cu_seqlens[s];
        const int32_t  b1  = cu_seqlens[s + 1u];
        const uint32_t len = (b1 > b0) ? uint32_t(b1 - b0) : 0u;
        const uint32_t nch = (len + kBQ - 1u) / kBQ;
        if (blk < first + nch) {
            t0    = uint32_t(b0) + (blk - first) * kBQ;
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
    // W12's coalesced, division-free refill of the 48-entry windows of the queries in `rmask` (W15 verbatim).
    auto refill = [&](uint32_t rmask) {
        if (tid < kBQ * (kSelWinW12 / 4u)) {
            uint32_t qq, j;
            if (tid < 128u) { qq = tid >> 3; j = tid & 7u; }
            else            { qq = (tid - 128u) >> 2; j = 8u + (tid & 3u); }
            if (((rmask >> qq) & 1u) == 0u) return;
            const uint32_t ucnt = uint32_t(s_cnt[qq]);
            const uint32_t base = uint32_t(s_idx[qq]) & ~3u;
            const uint32_t e0   = base + 4u * j;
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
            *reinterpret_cast<int4*>(&s_sel_buf[qq * kSelWinW12 + 4u * j]) = val;
            if (j == 0u) s_wbase[qq] = int32_t(base);
        }
    };
    q4_lds_barrier();
    if (w == 0u) {
        const bool     q_act    = (lane < nrows);
        const int32_t  qp       = q_act ? s_qpos[lane] : -1;
        const bool     dense_ok = !q_act || (qp >= 0 && qp <= 2050 && s_cnt[lane] == qp + 1);
        const uint32_t any_bad  = static_cast<uint32_t>(__ballot(!dense_ok));
        int32_t        mq       = q_act ? qp : -1;
        mq                      = max(mq, __shfl_xor(mq, 1, 32));
        mq                      = max(mq, __shfl_xor(mq, 2, 32));
        mq                      = max(mq, __shfl_xor(mq, 4, 32));
        mq                      = max(mq, __shfl_xor(mq, 8, 32));
        if (lane == 0u) {
            s_dense    = (slot >= 0 && mq >= 0 && any_bad == 0u) ? 1u : 0u;
            s_max_qpos = static_cast<uint32_t>(mq >= 0 ? mq : 0);
        }
    }
    q4_lds_barrier();
    const bool     dense_block = q4_uniform_u32(s_dense) != 0u;
    const uint32_t dense_end   = q4_uniform_u32(s_max_qpos) + 1u;  // wave 0, dense blocks only
    if constexpr (kDenseOnly) {
        if (!dense_block) return;  // block-uniform, before any further barrier: the P27 sparse kernel owns this block
    }
    if (!dense_block) {  // block-uniform: dense blocks never touch s_sel_buf / s_wbase
        refill(0xFFFFu);
    }
    q4_lds_barrier();

    const uint32_t     qr        = lane & 15u;
    const uint32_t     hh        = lane >> 4;
    const bool         pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t     pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t     pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ? 1u : 2u);
    const bool         q_in   = qr < nrows;
    const int32_t      pos_q  = q_in ? s_qpos[qr] : -1;
    const uint16_t*    qrow   = q + (uint64_t(t0 + (q_in ? qr : 0u)) * nq + hq) * kHd;
    const int32_t*     pt_row = page_table + (slot >= 0 ? uint64_t(uint32_t(slot)) * max_pages : 0ull);

    v8f32 o_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float    m_run    = kNeg;  // dense blocks: natural-log units (W12); sparse blocks: log2 units
    float    l_part   = 0.0f;
    uint32_t tile_k0  = 0u;  // every wave: first key of the CURRENT dense tile (uniform register)
    uint32_t dense_k0 = 0u;  // every wave: first key of the NEXT dense tile (= tile_k0 + n_cur)
    uint32_t cur      = 1u;  // table half of the current tile (the first table is built into half 0 = cur ^ 1)
    uint32_t n_cur    = 0u;  // keys of the current tile (0: no current tile yet, first iteration)
    uint4    vb[kW15VtChunks];  // V^T staging registers (BF16)
    uint2    vq[kW15VtChunks];  // V^T staging registers (FP8 / INT8 raw codes)
    float    vsc = 0.0f;        // FP8 / INT8 row scale of this thread's V row
#pragma unroll
    for (uint32_t cq = 0u; cq < kW15VtChunks; ++cq) {
        vb[cq] = make_uint4(0u, 0u, 0u, 0u);
        vq[cq] = make_uint2(0u, 0u);
    }

    while (true) {
        const uint32_t nb = cur ^ 1u;  // table half being built for the next tile
        v8f32          s0, s1;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) { s0[v] = 0.0f; s1[v] = 0.0f; }
        if (n_cur != 0u) {  // block-uniform
#pragma unroll 4
            for (uint32_t ks = 0u; ks < 16u; ++ks) {
                const uint4 qu = q_in ? *reinterpret_cast<const uint4*>(qrow + ks * 16u + hh * 8u)
                                      : make_uint4(0u, 0u, 0u, 0u);
                const uint4 ka = *reinterpret_cast<const uint4*>(&s_k[qr * kKStride + ks * 16u + hh * 8u]);
                const uint4 kb = *reinterpret_cast<const uint4*>(&s_k[(16u + qr) * kKStride + ks * 16u + hh * 8u]);
                s0             = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(qu), s0);
                s1             = wmma_bf16(u4_to_v8bf16(kb), u4_to_v8bf16(qu), s1);
            }
            // V^T global loads of the current tile (W15): consumed only after B2.
            vt_w15_load<kKvMode>(vb, vq, vsc, v_cache, v_scales, s_kptr[cur], s_sc[cur], tid);
        }

        // ---- softmax of the current tile (W15 verbatim) ----
        uint4 pb0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pb1 = pb0;
        if (n_cur != 0u) {  // block-uniform
            float mt = kNeg;
            if (dense_block) {
                const int32_t dlim = pos_q - int32_t(tile_k0 + hh * 8u);
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    const bool v0 = int32_t(v) <= dlim;
                    const bool v1 = int32_t(16u + v) <= dlim;
                    s0[v]         = v0 ? s0[v] * 0.0625f : kNeg;
                    s1[v]         = v1 ? s1[v] * 0.0625f : kNeg;
                    mt            = fmaxf(mt, fmaxf(s0[v], s1[v]));
                }
            } else {
                const uint4    mk0    = *reinterpret_cast<const uint4*>(&s_mask[cur][hh * 8u]);
                const uint4    mk1    = *reinterpret_cast<const uint4*>(&s_mask[cur][16u + hh * 8u]);
                const uint32_t mw0[4] = {mk0.x, mk0.y, mk0.z, mk0.w};
                const uint32_t mw1[4] = {mk1.x, mk1.y, mk1.z, mk1.w};
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    const uint32_t m0 = (mw0[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
                    const uint32_t m1 = (mw1[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
                    const bool     v0 = q_in && (((m0 >> qr) & 1u) != 0u);
                    const bool     v1 = q_in && (((m1 >> qr) & 1u) != 0u);
                    s0[v]             = v0 ? s0[v] * kScoreLog2 : kNeg;
                    s1[v]             = v1 ? s1[v] * kScoreLog2 : kNeg;
                    mt                = fmaxf(mt, fmaxf(s0[v], s1[v]));
                }
            }
            mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
            const float m_new = fmaxf(m_run, mt);
            float       corr;
            float       psum = 0.0f;
            if (dense_block) {  // block-uniform: W12's expf softmax (natural-log units)
                corr = expf(m_run - m_new);
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    s0[v] = (s0[v] > kNegHalf) ? expf(s0[v] - m_new) : 0.0f;
                    s1[v] = (s1[v] > kNegHalf) ? expf(s1[v] - m_new) : 0.0f;
                    psum += s0[v] + s1[v];
                }
            } else {  // log2 units: v_exp_f32 directly, no range-reduction multiply
                corr = exp2f(m_run - m_new);
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    s0[v] = (s0[v] > kNegHalf) ? exp2f(s0[v] - m_new) : 0.0f;
                    s1[v] = (s1[v] > kNegHalf) ? exp2f(s1[v] - m_new) : 0.0f;
                    psum += s0[v] + s1[v];
                }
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
            pb0 = make_uint4(bf_pack2(s0[0], s0[1]), bf_pack2(s0[2], s0[3]), bf_pack2(s0[4], s0[5]), bf_pack2(s0[6], s0[7]));
            pb1 = make_uint4(bf_pack2(s1[0], s1[1]), bf_pack2(s1[2], s1[3]), bf_pack2(s1[4], s1[5]), bf_pack2(s1[6], s1[7]));
        }
        // ---- wave 0: key table of the NEXT tile into half nb (W15's merge verbatim; only the table half differs). After the
        // softmax pack: s0 / s1 are dead, so the merge state sits next to o_acc + the V^T staging registers + pb0 / pb1 only ----
        if (w == 0u) {
            if (dense_block) {
                const uint32_t k0  = dense_k0;
                const uint32_t r   = (k0 < dense_end) ? min(kBK, dense_end - k0) : 0u;
                uint64_t       off = kNoRow;
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 / INT8 scale float index of the row
                if (pt_pow2 && ((k0 & pt_mask) + kBK <= page_tokens)) {
                    const uint32_t p_idx = k0 >> pt_shift;
                    if (r > 0u && p_idx < max_pages) {
                        int32_t pg = 0;
                        if (lane == 0u) pg = pt_row[p_idx];
                        const int32_t page = __shfl(pg, 0, 32);
                        if (lane < r) {
                            const uint32_t row = (k0 & pt_mask) + lane;
                            off                = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                            if constexpr (kKvMode != 0u) {
                                sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                            }
                        }
                    }
                } else if (lane < r) {
                    const uint32_t upos  = k0 + lane;
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                s_kptr[nb][lane] = off;
                if constexpr (kKvMode != 0u) s_sc[nb][lane] = sidx;
                if (lane == 0u) s_nkeys[nb] = r;
            } else {
                const bool     q_act = (lane < nrows);
                const uint32_t ucnt  = q_act ? uint32_t(s_cnt[lane]) : 0u;
                const int32_t  qlim  = q_act ? s_qpos[lane] : -1;
                uint32_t       idx   = q_act ? uint32_t(s_idx[lane]) : 0u;
                int32_t        last  = q_act ? s_last[lane] : -1;
                const uint32_t wbase = q_act ? uint32_t(s_wbase[lane]) : 0u;
                const int32_t* wbuf  = &s_sel_buf[(lane & 15u) * kSelWinW12];
                const int32_t* tselq = sel + uint64_t(t0 + (q_act ? lane : 0u)) * sel_stride;
                auto sel_at = [&](uint32_t i) -> int32_t {
                    const uint32_t o = i - wbase;
                    return (o < kSelWinW12) ? wbuf[o] : tselq[i];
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
                    if ((kmin & 3) == 0 && r + 4u <= kBK && kmin < 0x7FFFFFF0) {
                        uint32_t cand = ((kmin & 15) == 0 && r + 16u <= kBK) ? 16u
                                        : (((kmin & 7) == 0 && r + 8u <= kBK) ? 8u : 4u);
                        while (true) {
                            const int32_t kend = kmin + int32_t(cand) - 1;
                            bool          ok;
                            if (hit) {
                                ok = (idx + cand - 1u < ucnt) && (kend <= qlim) && (sel_at(idx + cand - 1u) == kend);
                            } else {
                                ok = (uint32_t(nk) - uint32_t(kmin)) >= cand;
                            }
                            if (static_cast<uint32_t>(__ballot(!ok)) == 0u) {
                                step = cand;
                                break;
                            }
                            if (cand == 4u) break;
                            cand >>= 1;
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
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 / INT8 scale float index of the row
                if (lane < r && my_key >= 0) {
                    const uint32_t upos  = uint32_t(my_key);
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                s_kptr[nb][lane] = off;
                if constexpr (kKvMode != 0u) s_sc[nb][lane] = sidx;
                s_mask[nb][lane] = static_cast<uint16_t>(lane < r ? my_mask : 0u);
                if (q_act) {
                    s_idx[lane]  = int32_t(idx);
                    s_last[lane] = last;
                }
                const bool     need = q_act && (idx - wbase > kSelWinW12 - kBK) && (wbase + kSelWinW12 < ucnt);
                const uint32_t rm   = static_cast<uint32_t>(__ballot(need)) & 0xFFFFu;
                if (lane == 0u) {
                    s_nkeys[nb]       = r;
                    s_refill_mask[nb] = rm;
                }
            }
        }

        q4_lds_barrier();  // B2: K tile reads done (V^T aliases it); the next table (half nb) is published

        const uint32_t n_next = q4_uniform_u32(s_nkeys[nb]);
        if (n_cur != 0u) vt_w15_store<kKvMode>(s_kv.vt, tid, vb, vq, vsc);
        if (n_next != 0u && !dense_block) {  // block-uniform: the sel windows the next merge needs (W15: after B0 of t + 1)
            const uint32_t rm = q4_uniform_u32(s_refill_mask[nb]);
            if (rm != 0u) refill(rm);
        }
        // K tile of the next tile into registers (stage_k_grouped's rows r = it * 8 + w, 16 B column = lane; kNoRow -> +0). For an
        // empty next tile every row is kNoRow (no load is issued). FP8 / INT8: raw codes + row scale, dequantized at the store.
        [[maybe_unused]] uint4 kb4[4];
        [[maybe_unused]] uint2 kq2[4];
        [[maybe_unused]] float ksc[4];
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t r   = it * 8u + w;
            const uint64_t off = s_kptr[nb][r];
            const bool     ok  = off != kNoRow;
            kb4[it]            = make_uint4(0u, 0u, 0u, 0u);
            kq2[it]            = make_uint2(0u, 0u);
            ksc[it]            = 0.0f;
            if constexpr (kKvMode != 0u) {
                if (ok) {
                    kq2[it] = *reinterpret_cast<const uint2*>(k_cache + off + lane * 8u);
                    ksc[it] = k_scales[sc_at<kKvMode>(s_sc[nb], r)];
                }
            } else {
                if (ok) kb4[it] = *reinterpret_cast<const uint4*>(k_cache + off + lane * 16u);
            }
        }
        q4_lds_barrier();  // B3: V^T staged

        if (n_cur != 0u) {  // block-uniform
#pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
                const uint32_t d  = dt * 16u + qr;
                const uint32_t sw = (d >> 3) & 3u;
                const uint4    va = s_kv.vt[d][hh ^ sw];
                o_acc[dt]         = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt]);
                const uint4 vbv   = s_kv.vt[d][(2u + hh) ^ sw];
                o_acc[dt]         = wmma_bf16(u4_to_v8bf16(vbv), u4_to_v8bf16(pb1), o_acc[dt]);
            }
        }
        if (n_next == 0u) break;  // block-uniform

        q4_lds_barrier();  // B0': every wave done reading V^T (aliases the K tile)
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t r = it * 8u + w;
            uint4          u = kb4[it];
            if constexpr (kKvMode == 2u) u = kv_dequant8_q8(kq2[it], ksc[it]);
            else if constexpr (kKvMode == 1u) u = kv_dequant8(kq2[it], ksc[it]);
            *reinterpret_cast<uint4*>(&s_k[r * kKStride + lane * 8u]) = u;
        }
        q4_lds_barrier();  // B1: K tile staged

        cur      = nb;
        n_cur    = n_next;
        tile_k0  = dense_k0;
        dense_k0 = dense_k0 + n_next;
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

// [P23] MAGNETO_Q4_PF_QSA_P23 (default 1; exactly "0" disables): k_gqa_sparse_wmma_grouped_p23 in the W15 / W17 slot (same grid /
// block / args; the W15 and W17 launch counters still count the slot, the P23 counter counts the P23 enqueues). Env read once and
// cached (HipGraph-invariant); the test override (>= 0) wins and applies wherever the W15 slot is reached (pinned or not): the
// kernel is 0-bit-diff vs W15 / W17, so a pinned W15 comparison stays a W15 comparison with the override at 0.
std::atomic<int>      g_gqa_pf_qsa_p23_override{-1};
std::atomic<uint64_t> g_gqa_pf_qsa_p23_launches{0};

bool gqa_pf_qsa_p23_on() noexcept {
    const int ov = g_gqa_pf_qsa_p23_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_PF_QSA_P23");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// ==== [P27] MAGNETO_Q4_PF_QSA_P27 (default 1; exactly "0" disables): union-reduced sparse QSA prefill ===========================
// Why P23 is slow on sparse blocks: its 16-token block streams the UNION of 16 top-2048 lists, ~3x one list (the P24 header's
// measurement), so ~2/3 of every S^T / softmax / P V WMMA column-slot is masked out. Each 32-key tile costs a block 8 waves x 64
// WMMAs + 64 KiB of LDS fragment reads no matter how many of its 16 x 8 (query, head) columns select the key.
// Why the earlier fixes lost: bq4 / W14 qpack cut the union but ran 4-wave (128-thread) blocks (12 waves / WGP instead of 24: latency
// bound) and bq4 / bq8 split D across waves (a per-tile score exchange + 2 extra barriers; bq8 at 27 KiB = 2 WGs / WGP); P21 split-D
// also changed the score chain; P20 (32 tokens) doubled the union.
// P27 = TWO launches in the P23 slot (both write disjoint tokens; HipGraph-invariant host shapes only):
//   (1) k_gqa_sparse_wmma_grouped_p23<.., kDenseOnly = true>: every exact-dense 16-token block runs P23's code unchanged (sparse
//       blocks exit after the s_dense broadcast) => the QSA exact-dense (<= 2051) output keeps P23's / W12's bits;
//   (2) k_gqa_sparse_wmma_bq8_p27: every SPARSE 16-token chunk is split into two 8-token blocks (each with its own key union: 8 lists,
//       ~2/3 of the 16-list union under the observed overlap). 256 threads = 8 waves = 4 head pairs x 2 key halves:
//       * WMMA columns = 2 heads x 8 tokens (lane & 15 -> head 2 hp + (col >> 3), token col & 7), so ALL 8 Q heads of the KV head
//         still share every K / V tile (one K / V load per tile per block, as P23), with 16 useful columns per WMMA;
//       * wave (hp, kh) computes S^T and P V for keys kh * 16 .. + 15 of each 32-key tile (16 + 16 WMMAs) with its OWN online
//         softmax state (m, l, O) per column -- no per-tile cross-wave exchange or extra barrier; the two key halves are merged ONCE
//         per block (flash-decoding style: m = max, O = O0 2^(m0 - m) + O1 2^(m1 - m)) through LDS in 4 passes of 4 d-tiles;
//       * P23's tile pipeline verbatim: wave 0 builds the next tile's key table (the W12 merge over <= 8 lists) during the current
//         tile into a double-buffered table, the next K tile is register-prefetched under B3 + P V, V^T loads fly under the softmax,
//         4 LDS-only barriers per tile, same LDS layouts (static LDS 19,256 B BF16 / 19,504 B 1 B KV <= 21,504 B: 3 WGs / WGP).
//   Sparse-block numerics: log2-domain exp2f softmax (P23's sparse math), FP32 accumulation, BF16 WMMA only (never FP8); results
//   differ from P23 only by FP32 rounding of the split online softmax (validated against the double-precision reference).
// VGPRs: P23's working set with s0 / s1 (16) replaced by one s (8) and pb0 / pb1 (8) by pb (4): <= P23 (o_acc 128 + V staging 16 +
// K staging 16 + merge state), which compiles spill-free under the same __launch_bounds__(256); the end-of-block merge holds o_acc +
// 8 exchanged floats per d-tile. Work per (query, head): ~0.64x P23's WMMA / LDS / exp work at the measured 3x union inflation
// (estimate; union(8) / union(16) from a common + private list model), ~1.3x its K / V tile and Q-fragment loads (L2 / L0 hits).
constexpr uint32_t kBQ8P27   = 8u;  // tokens per sparse block
constexpr uint32_t kP27Pairs = 4u;  // head pairs per block (8 Q heads of the KV head)
static_assert(kBQ8P27 * (kSelWinW12 / 4u) == 96u, "P27 refill: 96 quad threads (64 x 8-quad + 32 x 4-quad)");
static_assert(detail::kGqaSparseWmmaRatio == 2u * kP27Pairs, "P27: 4 head pairs cover the 8 Q heads of a KV head");
static_assert(kP27Pairs * 4u * 8u * 32u * 4u <= sizeof(KVTileGrouped), "P27: one o_acc exchange pass fits the K / V tile");
static_assert(kBQ8P27 * kSelWinW12 >= kP27Pairs * 2u * 32u, "P27: the m / l exchange fits s_sel_buf");

std::atomic<int>      g_gqa_pf_qsa_p27_override{-1};
std::atomic<uint64_t> g_gqa_pf_qsa_p27_launches{0};

// Pruned in Gate 1A (opt-in default 0; non-empty != "0" enables).
bool gqa_pf_qsa_p27_env_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_PF_QSA_P27");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return enabled;
}

template <uint32_t kKvMode, bool kW17 = false>
__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_bq8_p27(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTileGrouped s_kv;
    __shared__ uint64_t      s_kptr[2][kBK];
    [[maybe_unused]] __shared__ uint32_t s_sc[2][kKvMode != 0u ? kBK : 1u];  // FP8 / INT8 only: per-slot scale index
    __shared__ __attribute__((aligned(16))) int32_t  s_sel_buf[kBQ8P27 * kSelWinW12];  // + the end-of-block m / l exchange
    __shared__ __attribute__((aligned(16))) uint16_t s_mask[2][kBK];
    __shared__ int32_t  s_idx[kBQ8P27];
    __shared__ int32_t  s_last[kBQ8P27];
    __shared__ int32_t  s_cnt[kBQ8P27];
    __shared__ int32_t  s_qpos[kBQ8P27];
    __shared__ int32_t  s_wbase[kBQ8P27];
    __shared__ uint32_t s_nkeys[2];
    __shared__ uint32_t s_refill_mask[2];
    static_assert(sizeof(KVTileGrouped) + 2u * kBK * 8u + 2u * (kKvMode != 0u ? kBK : 1u) * 4u + kBQ8P27 * kSelWinW12 * 4u +
                          2u * kBK * 2u + 5u * kBQ8P27 * 4u + 4u * 4u <= 21504u,
                  "P27 static LDS must stay <= 21504 B (3 WGs / WGP)");
    static_assert(kBK * 8u == 256u && kW15VtChunks * 8u * 8u == kHd, "P27 V^T staging: 256 threads = 32 keys x 8 lanes");

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;
    const uint32_t hp    = w & 3u;   // head pair: Q heads 2 hp, 2 hp + 1 of the KV head
    const uint32_t kh    = w >> 2;   // key half of every 32-key tile
    const uint32_t kvh   = blockIdx.y;
    const uint32_t ratio = nq / nkv;
    uint16_t* const s_k  = s_kv.k;

    // ---- block -> (16-token chunk of P23's mapping, 8-token half) ----
    uint32_t total16 = 0u;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t b0 = cu_seqlens[s];
        const int32_t b1 = cu_seqlens[s + 1u];
        total16 += (b1 > b0) ? (uint32_t(b1 - b0) + kBQ - 1u) / kBQ : 0u;
    }
    if (blockIdx.x >= 2u * total16) return;  // block-uniform (padding / stall-avoidance blocks)
    const uint32_t half = blockIdx.x & 1u;
    const uint32_t blk  = kW17 ? (total16 - 1u - (blockIdx.x >> 1)) : (blockIdx.x >> 1);  // [P17-W17] heaviest-first
    uint32_t tc0 = 0u, nrows16 = 0u, first = 0u;
    bool     found = false;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  b0  = cu_seqlens[s];
        const int32_t  b1  = cu_seqlens[s + 1u];
        const uint32_t len = (b1 > b0) ? uint32_t(b1 - b0) : 0u;
        const uint32_t nch = (len + kBQ - 1u) / kBQ;
        if (blk < first + nch) {
            tc0     = uint32_t(b0) + (blk - first) * kBQ;
            nrows16 = min(kBQ, uint32_t(b1) - tc0);
            found   = true;
            break;
        }
        first += nch;
    }
    if (!found) return;

    // P23's slot rule over the WHOLE 16-token chunk (so both halves and the dense-only P23 launch agree on it).
    int32_t slot = -1;
    for (uint32_t r = 0u; r < nrows16; ++r) {
        const int32_t sl = tok_slot[tc0 + r];
        if (slot < 0 && sl >= 0 && tok_pos[tc0 + r] >= 0) slot = sl;
    }
    // P23's exact-dense predicate over the 16-token chunk, evaluated redundantly by every wave (lanes 0..15; wave-uniform result,
    // identical in all waves => block-uniform exit without a barrier). Dense chunks belong to the kDenseOnly P23 launch.
    {
        const bool    q_act = lane < nrows16;
        const bool    ok_q  = q_act && slot >= 0 && tok_slot[tc0 + lane] == slot && tok_pos[tc0 + lane] >= 0;
        const int32_t qp    = ok_q ? tok_pos[tc0 + lane] : -1;
        const int32_t cnt   = ok_q ? max(0, sel_count[tc0 + lane]) : 0;
        const bool    d_ok  = !q_act || (qp >= 0 && qp <= 2050 && cnt == qp + 1);
        const uint32_t any_bad = static_cast<uint32_t>(__ballot(!d_ok));
        int32_t       mq    = q_act ? qp : -1;
        mq                  = max(mq, __shfl_xor(mq, 1, 32));
        mq                  = max(mq, __shfl_xor(mq, 2, 32));
        mq                  = max(mq, __shfl_xor(mq, 4, 32));
        mq                  = max(mq, __shfl_xor(mq, 8, 32));
        const int32_t mq0   = __shfl(mq, 0, 32);
        if (slot >= 0 && mq0 >= 0 && any_bad == 0u) return;  // block-uniform: exact-dense chunk
    }
    if (nrows16 <= half * kBQ8P27) return;  // block-uniform: empty second half of a short chunk
    const uint32_t t0    = tc0 + half * kBQ8P27;
    const uint32_t nrows = min(kBQ8P27, nrows16 - half * kBQ8P27);

    if (tid < kBQ8P27) {
        const bool ok_q = (tid < nrows) && (slot >= 0) && (tok_slot[t0 + tid] == slot) && (tok_pos[t0 + tid] >= 0);
        s_cnt[tid]   = ok_q ? max(0, sel_count[t0 + tid]) : 0;
        s_qpos[tid]  = ok_q ? tok_pos[t0 + tid] : -1;
        s_idx[tid]   = 0;
        s_last[tid]  = -1;
        s_wbase[tid] = 0;
    }

    const bool sel_vec = ((reinterpret_cast<uintptr_t>(sel) & 15u) == 0u) && ((sel_stride & 3u) == 0u);
    // W12's coalesced, division-free refill of the 48-entry windows of the queries in `rmask` (8 queries: 96 quad threads).
    auto refill = [&](uint32_t rmask) {
        if (tid < kBQ8P27 * (kSelWinW12 / 4u)) {
            uint32_t qq, j;
            if (tid < 64u) { qq = tid >> 3; j = tid & 7u; }
            else           { qq = (tid - 64u) >> 2; j = 8u + (tid & 3u); }
            if (((rmask >> qq) & 1u) == 0u) return;
            const uint32_t ucnt = uint32_t(s_cnt[qq]);
            const uint32_t base = uint32_t(s_idx[qq]) & ~3u;
            const uint32_t e0   = base + 4u * j;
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
            *reinterpret_cast<int4*>(&s_sel_buf[qq * kSelWinW12 + 4u * j]) = val;
            if (j == 0u) s_wbase[qq] = int32_t(base);
        }
    };
    q4_lds_barrier();
    refill(0xFFu);
    q4_lds_barrier();

    const uint32_t     col       = lane & 15u;  // WMMA B / C column (S^T / O^T); also the A row (key) index of S^T
    const uint32_t     hh        = lane >> 4;
    const uint32_t     qtok      = col & 7u;    // token of the column inside the block
    const uint32_t     hq        = kvh * ratio + 2u * hp + (col >> 3);
    const bool         pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t     pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t     pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ? 1u : 2u);
    const bool         q_in      = qtok < nrows;
    const uint16_t*    qrow      = q + (uint64_t(t0 + (q_in ? qtok : 0u)) * nq + hq) * kHd;
    const int32_t*     pt_row    = page_table + (slot >= 0 ? uint64_t(uint32_t(slot)) * max_pages : 0ull);

    v8f32 o_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float    m_run  = kNeg;  // log2 units (P23's sparse math), this wave's key half only
    float    l_part = 0.0f;
    uint32_t cur    = 1u;    // table half of the current tile (the first table is built into half 0 = cur ^ 1)
    uint32_t n_cur  = 0u;    // keys of the current tile (0: no current tile yet, first iteration)
    uint4    vb[kW15VtChunks];  // V^T staging registers (BF16)
    uint2    vq[kW15VtChunks];  // V^T staging registers (FP8 / INT8 raw codes)
    float    vsc = 0.0f;        // FP8 / INT8 row scale of this thread's V row
#pragma unroll
    for (uint32_t cq = 0u; cq < kW15VtChunks; ++cq) {
        vb[cq] = make_uint4(0u, 0u, 0u, 0u);
        vq[cq] = make_uint2(0u, 0u);
    }

    while (true) {
        const uint32_t nb = cur ^ 1u;  // table half being built for the next tile
        v8f32          sv;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) sv[v] = 0.0f;
        if (n_cur != 0u) {  // block-uniform
#pragma unroll 4
            for (uint32_t ks = 0u; ks < 16u; ++ks) {
                const uint4 qu = q_in ? *reinterpret_cast<const uint4*>(qrow + ks * 16u + hh * 8u)
                                      : make_uint4(0u, 0u, 0u, 0u);
                const uint4 ka = *reinterpret_cast<const uint4*>(&s_k[(kh * 16u + col) * kKStride + ks * 16u + hh * 8u]);
                sv             = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(qu), sv);
            }
            // V^T global loads of the current tile (W15 / P23): consumed only after B2.
            vt_w15_load<kKvMode>(vb, vq, vsc, v_cache, v_scales, s_kptr[cur], s_sc[cur], tid);
        }

        // ---- softmax of this wave's key half (P23's sparse log2-domain math) ----
        uint4 pb = make_uint4(0u, 0u, 0u, 0u);
        if (n_cur != 0u) {  // block-uniform
            float          mt     = kNeg;
            const uint4    mk     = *reinterpret_cast<const uint4*>(&s_mask[cur][kh * 16u + hh * 8u]);
            const uint32_t mw[4]  = {mk.x, mk.y, mk.z, mk.w};
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                const uint32_t m  = (mw[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
                const bool     ok = q_in && (((m >> qtok) & 1u) != 0u);
                sv[v]             = ok ? sv[v] * kScoreLog2 : kNeg;
                mt                = fmaxf(mt, sv[v]);
            }
            mt                = fmaxf(mt, __shfl_xor(mt, 16, 32));
            const float m_new = fmaxf(m_run, mt);
            const float corr  = exp2f(m_run - m_new);
            float       psum  = 0.0f;
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                sv[v] = (sv[v] > kNegHalf) ? exp2f(sv[v] - m_new) : 0.0f;
                psum += sv[v];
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
            pb = make_uint4(bf_pack2(sv[0], sv[1]), bf_pack2(sv[2], sv[3]), bf_pack2(sv[4], sv[5]), bf_pack2(sv[6], sv[7]));
        }
        // ---- wave 0: key table of the NEXT tile into half nb (P23's sparse merge verbatim over <= 8 lists) ----
        if (w == 0u) {
            const bool     q_act = (lane < nrows);
            const uint32_t ucnt  = q_act ? uint32_t(s_cnt[lane]) : 0u;
            const int32_t  qlim  = q_act ? s_qpos[lane] : -1;
            uint32_t       idx   = q_act ? uint32_t(s_idx[lane]) : 0u;
            int32_t        last  = q_act ? s_last[lane] : -1;
            const uint32_t wbase = q_act ? uint32_t(s_wbase[lane]) : 0u;
            const int32_t* wbuf  = &s_sel_buf[(lane & 7u) * kSelWinW12];
            const int32_t* tselq = sel + uint64_t(t0 + (q_act ? lane : 0u)) * sel_stride;
            auto sel_at = [&](uint32_t i) -> int32_t {
                const uint32_t o = i - wbase;
                return (o < kSelWinW12) ? wbuf[o] : tselq[i];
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
                const uint32_t mask = static_cast<uint32_t>(__ballot(hit)) & 0xFFu;
                uint32_t       step = 1u;
                if ((kmin & 3) == 0 && r + 4u <= kBK && kmin < 0x7FFFFFF0) {
                    uint32_t cand = ((kmin & 15) == 0 && r + 16u <= kBK) ? 16u
                                    : (((kmin & 7) == 0 && r + 8u <= kBK) ? 8u : 4u);
                    while (true) {
                        const int32_t kend = kmin + int32_t(cand) - 1;
                        bool          ok;
                        if (hit) {
                            ok = (idx + cand - 1u < ucnt) && (kend <= qlim) && (sel_at(idx + cand - 1u) == kend);
                        } else {
                            ok = (uint32_t(nk) - uint32_t(kmin)) >= cand;
                        }
                        if (static_cast<uint32_t>(__ballot(!ok)) == 0u) {
                            step = cand;
                            break;
                        }
                        if (cand == 4u) break;
                        cand >>= 1;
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
            [[maybe_unused]] uint32_t sidx = 0u;  // FP8 / INT8 scale float index of the row
            if (lane < r && my_key >= 0) {
                const uint32_t upos  = uint32_t(my_key);
                const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                if (p_idx < max_pages) {
                    const int32_t  page = pt_row[p_idx];
                    const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                    off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                    if constexpr (kKvMode != 0u) {
                        sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                    }
                }
            }
            s_kptr[nb][lane] = off;
            if constexpr (kKvMode != 0u) s_sc[nb][lane] = sidx;
            s_mask[nb][lane] = static_cast<uint16_t>(lane < r ? my_mask : 0u);
            if (q_act) {
                s_idx[lane]  = int32_t(idx);
                s_last[lane] = last;
            }
            const bool     need = q_act && (idx - wbase > kSelWinW12 - kBK) && (wbase + kSelWinW12 < ucnt);
            const uint32_t rm   = static_cast<uint32_t>(__ballot(need)) & 0xFFu;
            if (lane == 0u) {
                s_nkeys[nb]       = r;
                s_refill_mask[nb] = rm;
            }
        }

        q4_lds_barrier();  // B2: K tile reads done (V^T aliases it); the next table (half nb) is published

        const uint32_t n_next = q4_uniform_u32(s_nkeys[nb]);
        if (n_cur != 0u) vt_w15_store<kKvMode>(s_kv.vt, tid, vb, vq, vsc);
        if (n_next != 0u) {  // block-uniform: the sel windows the next merge needs (P23)
            const uint32_t rm = q4_uniform_u32(s_refill_mask[nb]);
            if (rm != 0u) refill(rm);
        }
        // K tile of the next tile into registers (P23 verbatim: rows r = it * 8 + w, 16 B column = lane; kNoRow -> +0).
        [[maybe_unused]] uint4 kb4[4];
        [[maybe_unused]] uint2 kq2[4];
        [[maybe_unused]] float ksc[4];
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t r   = it * 8u + w;
            const uint64_t off = s_kptr[nb][r];
            const bool     ok  = off != kNoRow;
            kb4[it]            = make_uint4(0u, 0u, 0u, 0u);
            kq2[it]            = make_uint2(0u, 0u);
            ksc[it]            = 0.0f;
            if constexpr (kKvMode != 0u) {
                if (ok) {
                    kq2[it] = *reinterpret_cast<const uint2*>(k_cache + off + lane * 8u);
                    ksc[it] = k_scales[sc_at<kKvMode>(s_sc[nb], r)];
                }
            } else {
                if (ok) kb4[it] = *reinterpret_cast<const uint4*>(k_cache + off + lane * 16u);
            }
        }
        q4_lds_barrier();  // B3: V^T staged

        if (n_cur != 0u) {  // block-uniform: P V over this wave's 16 keys (V^T chunks 2 kh + hh)
#pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
                const uint32_t d  = dt * 16u + col;
                const uint32_t sw = (d >> 3) & 3u;
                const uint4    va = s_kv.vt[d][(2u * kh + hh) ^ sw];
                o_acc[dt]         = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb), o_acc[dt]);
            }
        }
        if (n_next == 0u) break;  // block-uniform

        q4_lds_barrier();  // B0': every wave done reading V^T (aliases the K tile)
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t r = it * 8u + w;
            uint4          u = kb4[it];
            if constexpr (kKvMode == 2u) u = kv_dequant8_q8(kq2[it], ksc[it]);
            else if constexpr (kKvMode == 1u) u = kv_dequant8(kq2[it], ksc[it]);
            *reinterpret_cast<uint4*>(&s_k[r * kKStride + lane * 8u]) = u;
        }
        q4_lds_barrier();  // B1: K tile staged

        cur   = nb;
        n_cur = n_next;
    }

    // ---- merge the two key halves of every column: waves kh = 1 -> LDS -> waves kh = 0 (4 passes of 4 d-tiles) ----
    q4_lds_barrier();  // every wave done reading the last V^T tile (the exchange aliases s_kv) and s_sel_buf
    float* const xo  = reinterpret_cast<float*>(&s_kv);
    float* const xml = reinterpret_cast<float*>(&s_sel_buf[0]);
    if (kh == 1u) {
        xml[(hp * 2u + 0u) * 32u + lane] = m_run;
        xml[(hp * 2u + 1u) * 32u + lane] = l_part;
    }
    float c0 = 1.0f, c1 = 0.0f;
#pragma unroll
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        if (kh == 1u) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) xo[((hp * 4u + i) * 8u + v) * 32u + lane] = o_acc[pass * 4u + i][v];
            }
        }
        q4_lds_barrier();
        if (kh == 0u) {
            if (pass == 0u) {
                const float m1 = xml[(hp * 2u + 0u) * 32u + lane];
                const float l1 = xml[(hp * 2u + 1u) * 32u + lane];
                const float mm = fmaxf(m_run, m1);
                c0             = exp2f(m_run - mm);
                c1             = exp2f(m1 - mm);
                l_part         = l_part * c0 + l1 * c1;
            }
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    o_acc[pass * 4u + i][v] = o_acc[pass * 4u + i][v] * c0 + xo[((hp * 4u + i) * 8u + v) * 32u + lane] * c1;
                }
            }
        }
        q4_lds_barrier();
    }

    if (kh != 0u || !q_in) return;  // lanes l and l ^ 16 share the column (and q_in): the xor-16 partner is active
    const float    l    = l_part + __shfl_xor(l_part, 16, 32);
    const float    inv  = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint64_t base = (uint64_t(t0 + qtok) * nq + hq) * kHd;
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

// ==== [P30W2] MAGNETO_Q4_PF_QSA_P30W2 (default 1; exactly "0" disables): bitmap-union BQ = 8 sparse QSA prefill ==================
// Why bq8_p27 never ran in production: gqa_pf_qsa_p27_env_enabled() was turned opt-in when P27 was pruned in Gate 1A (only a
// non-empty MAGNETO_Q4_PF_QSA_P27 != "0" enables it; the qwen4_gqa_internal.hpp comment still says "default 1"), and
// MAGNETO_Q4_PF_QSA_BQ4_P24 defaults to 0 as well, so the unpinned production dispatch falls through to gqa_pf_qsa_p23_on() and
// launches k_gqa_sparse_wmma_grouped_p23<kMode, kW17 = true, kDenseOnly = false> for EVERY 16-token chunk (the rocprofv3 symbol).
// Why P23 is slow at T = 4K..8K: (1) its 16-token block streams the UNION of 16 top-2048 lists (~3x one list), so ~2/3 of every
// S^T / softmax / P V WMMA column slot is masked out; (2) the union is built by wave 0's serial kmin / ballot merge: one 5-shuffle
// min-reduction + ballot + run probe PER KEY (or aligned run), ~32 dependent iterations per 32-key tile, plus the 48-entry window
// refills -- the other 7 waves wait for it every tile. P27 cut (1) to 8-token unions but kept the serial merge (2).
// P30W2 = TWO launches in the P23 slot (disjoint tokens; host shapes only => HipGraph-invariant):
//   (1) k_gqa_sparse_wmma_grouped_p23<.., kDenseOnly = true>: exact-dense 16-token chunks run P23's code unchanged => the QSA
//       exact-dense (<= 2051) output is bit-identical to P23 / W15 / W12 (and therefore to the dense-attention gate);
//   (2) k_gqa_sparse_wmma_bq8_p30w2: every SPARSE 16-token chunk as two 8-token blocks (P27's mapping, dense chunks exit) with an
//       EXACT, deduplicated, sorted union built in parallel through an LDS bitmap instead of the serial merge:
//       * window [w0, w0 + kWinP30) of key positions, one mask byte per position (bit t = token t of the block selects it);
//         wave t scatters token t's sel entries of the window with ds_or_b32 (4 independent coalesced 128 B sel loads per round,
//         the consumed prefix advances by popcount(ballot) -- the lists are ascending, k_qsa_select's contract), duplicates
//         collapse into the same bit, negative entries / 0x7FFFFFFF padding are skipped exactly like P23's scan();
//       * w0 = min over the 8 tokens of their next unconsumed entry (empty position ranges are skipped, never scanned);
//       * the key table of the NEXT tile is the next <= 32 non-zero mask bytes from wave 0's cursor (32 positions per step:
//         one ds_read_u8 + ballot + popcount rank; ~2-4 steps per tile at the observed 25-50 % union density) and ONE page-table
//         lookup per slot after the loop (P23 issued it per merged key run as well);
//       * a window rebuild (clear after B2, scatter after B3 + P V; both behind barriers the tile loop already has) happens
//         when wave 0's cursor exhausts the window: every ~30 tiles at 8K, no extra barrier;
//       * compute: P27's verbatim -- 4 head pairs x 2 key halves (WMMA columns = 2 heads x 8 tokens), per-key-half online softmax
//         in log2 units merged once per block, P23's double-buffered table + register-prefetched K tile + V^T loads under the
//         softmax, 4 LDS-only barriers per tile.
//   Numerics (sparse blocks): BF16 WMMA (v_wmma_f32_16x16x16_bf16) with FP32 accumulation ONLY (FP8 / INT8 KV is dequantized to
//   BF16 at staging exactly like P23), log2-domain exp2f softmax, the same keys / masks per (token, head) as P23 (the union order
//   is ascending as P23's): outputs differ from P23 by FP32 rounding of the split online softmax only.
// LDS (static): K | V^T union 16,896 + s_kptr 512 + s_sc 256 (1 B KV; 8 BF16) + bitmap kWinP30 (3,328) + masks 64 + slot offsets
// 128 + next keys 64 + 16 = 21,264 B (1 B KV) / 21,016 B (BF16) <= 21,504 B: 3 WGs / WGP like P23 / P27.
// VGPRs: P27's working set (o_acc 128 + V staging 16 + K staging 16 + s 8 + pb 4 + softmax / merge state) with the merge
// state replaced by the cursor scan (<= 6 transient VGPRs on wave 0) and the scatter (<= 12 transient VGPRs, only live in the
// rebuild branch after P V where s / pb are dead) -- at or below P27's peak; every array index is a compile-time constant.
// Barriers: q4_lds_barrier only (s_wait_dscnt + s_barrier, never __syncthreads => no global_inv), none inside a lane- / wave-
// dependent branch; every early return precedes the first barrier and is block-uniform. Atomics: LDS-scope relaxed ds_or only.
constexpr uint32_t kBQ8P30  = 8u;      // tokens per sparse block (= waves: wave t scatters token t)
constexpr uint32_t kWinP30  = 3328u;   // key positions per bitmap window (one mask byte each; 13 x 256)
constexpr uint32_t kScatP30 = 4u;      // independent 32-entry sel loads per scatter round (128 entries)
static_assert(kBQ8P30 == 2u * kP27Pairs && kBQ8P30 * 32u == 256u, "P30W2: 8 waves = 8 tokens = 4 head pairs x 2 key halves");
static_assert(kWinP30 % 4u == 0u && kWinP30 >= kP27Pairs * 2u * 32u * 4u, "P30W2: bitmap words; the m / l exchange fits");

std::atomic<int>      g_gqa_pf_qsa_p30w2_override{-1};
std::atomic<uint64_t> g_gqa_pf_qsa_p30w2_launches{0};

// MAGNETO_Q4_PF_QSA_P30W2: default on, exactly "0" disables. Read once and cached (HipGraph-invariant).
bool gqa_pf_qsa_p30w2_env_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_PF_QSA_P30W2");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// Relaxed, workgroup-scope LDS OR (ds_or_b32; no cache maintenance, no global_inv).
__device__ __forceinline__ void p30w2_lds_or(uint32_t* p, uint32_t v) {
    (void)__hip_atomic_fetch_or(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
}

template <uint32_t kKvMode, bool kW17 = false>
__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_bq8_p30w2(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTileGrouped s_kv;
    __shared__ uint64_t      s_kptr[2][kBK];
    [[maybe_unused]] __shared__ uint32_t s_sc[2][kKvMode != 0u ? kBK : 1u];  // FP8 / INT8 only: per-slot scale index
    __shared__ __attribute__((aligned(16))) uint32_t s_bm[kWinP30 / 4u];     // byte k: token mask of key w0 + k (+ m / l exchange)
    __shared__ __attribute__((aligned(16))) uint8_t  s_mask[2][kBK];         // token mask of every tile slot
    __shared__ int32_t  s_slot_off[kBK];                                     // wave 0: window offset of every slot
    __shared__ int32_t  s_next[2][kBQ8P30];                                  // next unconsumed sel entry per token
    __shared__ uint32_t s_nkeys[2];
    __shared__ uint32_t s_rebuild[2];
    static_assert(sizeof(KVTileGrouped) + 2u * kBK * 8u + 2u * (kKvMode != 0u ? kBK : 1u) * 4u + kWinP30 + 2u * kBK +
                          kBK * 4u + 2u * kBQ8P30 * 4u + 4u * 4u <= 21504u,
                  "P30W2 static LDS must stay <= 21504 B (3 WGs / WGP)");
    static_assert(kBK * 8u == 256u && kW15VtChunks * 8u * 8u == kHd, "P30W2 V^T staging: 256 threads = 32 keys x 8 lanes");

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;
    const uint32_t hp    = w & 3u;   // head pair: Q heads 2 hp, 2 hp + 1 of the KV head
    const uint32_t kh    = w >> 2;   // key half of every 32-key tile
    const uint32_t kvh   = blockIdx.y;
    const uint32_t ratio = nq / nkv;
    uint16_t* const s_k  = s_kv.k;
    const uint8_t* const s_bm8 = reinterpret_cast<const uint8_t*>(&s_bm[0]);

    // ---- block -> (16-token chunk of P23's mapping, 8-token half): P27 verbatim ----
    uint32_t total16 = 0u;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t b0 = cu_seqlens[s];
        const int32_t b1 = cu_seqlens[s + 1u];
        total16 += (b1 > b0) ? (uint32_t(b1 - b0) + kBQ - 1u) / kBQ : 0u;
    }
    if (blockIdx.x >= 2u * total16) return;  // block-uniform (padding / stall-avoidance blocks)
    const uint32_t half = blockIdx.x & 1u;
    const uint32_t blk  = kW17 ? (total16 - 1u - (blockIdx.x >> 1)) : (blockIdx.x >> 1);  // [P17-W17] heaviest-first
    uint32_t tc0 = 0u, nrows16 = 0u, first = 0u;
    bool     found = false;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  b0  = cu_seqlens[s];
        const int32_t  b1  = cu_seqlens[s + 1u];
        const uint32_t len = (b1 > b0) ? uint32_t(b1 - b0) : 0u;
        const uint32_t nch = (len + kBQ - 1u) / kBQ;
        if (blk < first + nch) {
            tc0     = uint32_t(b0) + (blk - first) * kBQ;
            nrows16 = min(kBQ, uint32_t(b1) - tc0);
            found   = true;
            break;
        }
        first += nch;
    }
    if (!found) return;

    // P23's slot rule over the WHOLE 16-token chunk (both halves and the dense-only P23 launch agree on it).
    int32_t slot = -1;
    for (uint32_t r = 0u; r < nrows16; ++r) {
        const int32_t sl = tok_slot[tc0 + r];
        if (slot < 0 && sl >= 0 && tok_pos[tc0 + r] >= 0) slot = sl;
    }
    // P23's exact-dense predicate over the 16-token chunk, evaluated redundantly by every wave (wave-uniform, identical in all
    // waves => block-uniform exit without a barrier). Dense chunks belong to the kDenseOnly P23 launch.
    {
        const bool    q_act = lane < nrows16;
        const bool    ok_q  = q_act && slot >= 0 && tok_slot[tc0 + lane] == slot && tok_pos[tc0 + lane] >= 0;
        const int32_t qp    = ok_q ? tok_pos[tc0 + lane] : -1;
        const int32_t cnt   = ok_q ? max(0, sel_count[tc0 + lane]) : 0;
        const bool    d_ok  = !q_act || (qp >= 0 && qp <= 2050 && cnt == qp + 1);
        const uint32_t any_bad = static_cast<uint32_t>(__ballot(!d_ok));
        int32_t       mq    = q_act ? qp : -1;
        mq                  = max(mq, __shfl_xor(mq, 1, 32));
        mq                  = max(mq, __shfl_xor(mq, 2, 32));
        mq                  = max(mq, __shfl_xor(mq, 4, 32));
        mq                  = max(mq, __shfl_xor(mq, 8, 32));
        const int32_t mq0   = __shfl(mq, 0, 32);
        if (slot >= 0 && mq0 >= 0 && any_bad == 0u) return;  // block-uniform: exact-dense chunk
    }
    if (nrows16 <= half * kBQ8P30) return;  // block-uniform: empty second half of a short chunk
    const uint32_t t0    = tc0 + half * kBQ8P30;
    const uint32_t nrows = min(kBQ8P30, nrows16 - half * kBQ8P30);

    // ---- wave w owns token w of the block for the union scatter (P23's per-query validity / count rule) ----
    const bool     tok_ok  = (w < nrows) && (slot >= 0) && (tok_slot[t0 + w] == slot) && (tok_pos[t0 + w] >= 0);
    const uint32_t tok_cnt = tok_ok ? uint32_t(max(0, sel_count[t0 + w])) : 0u;
    const int32_t* tok_sel = sel + uint64_t(t0 + (w < nrows ? w : 0u)) * sel_stride;
    uint32_t       tok_idx = 0u;  // first unconsumed entry of this wave's list (wave-uniform)
    // Consume this token's entries below w0 + wlen: negatives are skipped (P23's `v > last` with last = -1), entries in
    // [w0, w0 + wlen) set bit w of their mask byte. Ascending lists => the consumed entries are a prefix of every 128-entry
    // round. Returns the next unconsumed entry (0x7FFFFFFF = none). Wave-uniform loop, called by all 32 lanes.
    auto scatter = [&](uint32_t w0, uint32_t wlen) -> int32_t {
        while (tok_idx < tok_cnt) {
            int32_t v[kScatP30];
#pragma unroll
            for (uint32_t j = 0u; j < kScatP30; ++j) {
                const uint32_t i = tok_idx + j * 32u + lane;
                v[j]             = (i < tok_cnt) ? tok_sel[i] : 0x7FFFFFFF;
            }
            uint32_t taken = 0u;
#pragma unroll
            for (uint32_t j = 0u; j < kScatP30; ++j) {
                const uint32_t o    = uint32_t(v[j]) - w0;
                const bool     in_w = (v[j] >= 0) && (v[j] != 0x7FFFFFFF) && (o < wlen);
                if (in_w) p30w2_lds_or(&s_bm[o >> 2], (1u << w) << ((o & 3u) * 8u));
                taken += static_cast<uint32_t>(__popc(static_cast<uint32_t>(__ballot((v[j] < 0) || in_w))));
            }
            tok_idx += taken;
            if (taken < kScatP30 * 32u) break;
        }
        return (tok_idx < tok_cnt) ? tok_sel[tok_idx] : 0x7FFFFFFF;
    };
    // Smallest next entry over the 8 tokens (block-uniform; LDS after a barrier).
    auto next_min = [&](uint32_t p) -> int32_t {
        int32_t m = s_next[p][0];
#pragma unroll
        for (uint32_t t = 1u; t < kBQ8P30; ++t) m = min(m, s_next[p][t]);
        return static_cast<int32_t>(q4_uniform_u32(static_cast<uint32_t>(m)));
    };

    // ---- prologue: skip negative entries, clear the bitmap, first window ----
    {
        const int32_t nx = scatter(0u, 0u);
        if (lane == 0u) s_next[0][w] = nx;
    }
    for (uint32_t i = tid; i < kWinP30 / 4u; i += 256u) s_bm[i] = 0u;
    q4_lds_barrier();
    uint32_t par   = 0u;  // s_next[par]: every token's next entry past the current window
    uint32_t wbase = 0u;  // current window base (block-uniform)
    const int32_t first_key = next_min(0u);
    const bool    any_keys  = first_key != 0x7FFFFFFF;  // block-uniform
    if (any_keys) {
        wbase            = uint32_t(first_key);
        const int32_t nx = scatter(wbase, kWinP30);
        if (lane == 0u) s_next[1][w] = nx;
        par = 1u;
    }
    q4_lds_barrier();

    const uint32_t     col       = lane & 15u;  // WMMA B / C column (S^T / O^T); also the A row (key) index of S^T
    const uint32_t     hh        = lane >> 4;
    const uint32_t     qtok      = col & 7u;    // token of the column inside the block
    const uint32_t     hq        = kvh * ratio + 2u * hp + (col >> 3);
    const bool         pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t     pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t     pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ? 1u : 2u);
    const bool         q_in      = qtok < nrows;
    const uint16_t*    qrow      = q + (uint64_t(t0 + (q_in ? qtok : 0u)) * nq + hq) * kHd;
    const int32_t*     pt_row    = page_table + (slot >= 0 ? uint64_t(uint32_t(slot)) * max_pages : 0ull);

    v8f32 o_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float    m_run  = kNeg;  // log2 units (P23's sparse math), this wave's key half only
    float    l_part = 0.0f;
    uint32_t cur    = 1u;    // table half of the current tile (the first table is built into half 0 = cur ^ 1)
    uint32_t n_cur  = 0u;    // keys of the current tile (0: no current tile / bubble)
    uint32_t cursor = any_keys ? 0u : kWinP30;  // wave 0: next unscanned position of the window (no keys: exhausted)
    uint4    vb[kW15VtChunks];  // V^T staging registers (BF16)
    uint2    vq[kW15VtChunks];  // V^T staging registers (FP8 / INT8 raw codes)
    float    vsc = 0.0f;        // FP8 / INT8 row scale of this thread's V row
#pragma unroll
    for (uint32_t cq = 0u; cq < kW15VtChunks; ++cq) {
        vb[cq] = make_uint4(0u, 0u, 0u, 0u);
        vq[cq] = make_uint2(0u, 0u);
    }

    while (true) {
        const uint32_t nb = cur ^ 1u;  // table half being built for the next tile
        v8f32          sv;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) sv[v] = 0.0f;
        if (n_cur != 0u) {  // block-uniform
#pragma unroll 4
            for (uint32_t ks = 0u; ks < 16u; ++ks) {
                const uint4 qu = q_in ? *reinterpret_cast<const uint4*>(qrow + ks * 16u + hh * 8u)
                                      : make_uint4(0u, 0u, 0u, 0u);
                const uint4 ka = *reinterpret_cast<const uint4*>(&s_k[(kh * 16u + col) * kKStride + ks * 16u + hh * 8u]);
                sv             = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(qu), sv);
            }
            // V^T global loads of the current tile (W15 / P23): consumed only after B2.
            vt_w15_load<kKvMode>(vb, vq, vsc, v_cache, v_scales, s_kptr[cur], s_sc[cur], tid);
        }

        // ---- softmax of this wave's key half (P27's log2-domain math; 8-bit token masks) ----
        uint4 pb = make_uint4(0u, 0u, 0u, 0u);
        if (n_cur != 0u) {  // block-uniform
            float       mt = kNeg;
            const uint2 mk = *reinterpret_cast<const uint2*>(&s_mask[cur][kh * 16u + hh * 8u]);
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                const uint32_t m  = ((v < 4u ? mk.x : mk.y) >> ((v & 3u) * 8u)) & 0xFFu;
                const bool     ok = q_in && (((m >> qtok) & 1u) != 0u);
                sv[v]             = ok ? sv[v] * kScoreLog2 : kNeg;
                mt                = fmaxf(mt, sv[v]);
            }
            mt                = fmaxf(mt, __shfl_xor(mt, 16, 32));
            const float m_new = fmaxf(m_run, mt);
            const float corr  = exp2f(m_run - m_new);
            float       psum  = 0.0f;
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                sv[v] = (sv[v] > kNegHalf) ? exp2f(sv[v] - m_new) : 0.0f;
                psum += sv[v];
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
            pb = make_uint4(bf_pack2(sv[0], sv[1]), bf_pack2(sv[2], sv[3]), bf_pack2(sv[4], sv[5]), bf_pack2(sv[6], sv[7]));
        }
        // ---- wave 0: table of the NEXT tile into half nb = the next <= 32 non-zero mask bytes from the cursor ----
        if (w == 0u) {
            uint32_t r = 0u;
            while (r < kBK && cursor < kWinP30) {  // wave-uniform (r / cursor derive from ballots)
                const uint32_t pos  = cursor + lane;
                const uint32_t mb   = (pos < kWinP30) ? uint32_t(s_bm8[pos]) : 0u;
                const uint32_t bal  = static_cast<uint32_t>(__ballot(mb != 0u));
                const uint32_t rank = static_cast<uint32_t>(__popc(bal & ((1u << lane) - 1u)));
                const uint32_t need = kBK - r;
                if (mb != 0u && rank < need) {
                    s_slot_off[r + rank] = int32_t(pos);
                    s_mask[nb][r + rank] = static_cast<uint8_t>(mb);
                }
                const uint32_t cnt = static_cast<uint32_t>(__popc(bal));
                if (cnt >= need) {  // the tile is full: resume right after its last key
                    const uint32_t lastb = static_cast<uint32_t>(__ballot(mb != 0u && rank == need - 1u));
                    cursor += static_cast<uint32_t>(__ffs(static_cast<int32_t>(lastb)));
                    r = kBK;
                } else {
                    cursor += 32u;
                    r += cnt;
                }
            }
            bool want_rb = false;
            if (cursor >= kWinP30) {  // wave-uniform: window exhausted -> rebuild iff any token has entries left
                int32_t m = s_next[par][0];
#pragma unroll
                for (uint32_t t = 1u; t < kBQ8P30; ++t) m = min(m, s_next[par][t]);
                want_rb = m != 0x7FFFFFFF;
            }
            uint64_t off = kNoRow;
            [[maybe_unused]] uint32_t sidx = 0u;  // FP8 / INT8 scale float index of the row
            if (lane < r) {
                const uint32_t upos  = wbase + uint32_t(s_slot_off[lane]);
                const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                if (p_idx < max_pages) {
                    const int32_t  page = pt_row[p_idx];
                    const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                    off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                    if constexpr (kKvMode != 0u) {
                        sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                    }
                }
            } else {
                s_mask[nb][lane] = static_cast<uint8_t>(0u);
            }
            s_kptr[nb][lane] = off;
            if constexpr (kKvMode != 0u) s_sc[nb][lane] = sidx;
            if (lane == 0u) {
                s_nkeys[nb]   = r;
                s_rebuild[nb] = want_rb ? 1u : 0u;
            }
        }

        q4_lds_barrier();  // B2: K tile reads done (V^T aliases it); the next table (half nb) is published

        const uint32_t n_next  = q4_uniform_u32(s_nkeys[nb]);
        const bool     rebuild = q4_uniform_u32(s_rebuild[nb]) != 0u;
        if (n_cur != 0u) vt_w15_store<kKvMode>(s_kv.vt, tid, vb, vq, vsc);
        uint32_t nwin = 0u;
        if (rebuild) {  // block-uniform: next window base + clear (wave 0's bitmap reads all precede B2)
            nwin = uint32_t(next_min(par));
            for (uint32_t i = tid; i < kWinP30 / 4u; i += 256u) s_bm[i] = 0u;
        }
        // K tile of the next tile into registers (P23 verbatim: rows r = it * 8 + w, 16 B column = lane; kNoRow -> +0).
        [[maybe_unused]] uint4 kb4[4];
        [[maybe_unused]] uint2 kq2[4];
        [[maybe_unused]] float ksc[4];
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t r   = it * 8u + w;
            const uint64_t off = s_kptr[nb][r];
            const bool     ok  = off != kNoRow;
            kb4[it]            = make_uint4(0u, 0u, 0u, 0u);
            kq2[it]            = make_uint2(0u, 0u);
            ksc[it]            = 0.0f;
            if constexpr (kKvMode != 0u) {
                if (ok) {
                    kq2[it] = *reinterpret_cast<const uint2*>(k_cache + off + lane * 8u);
                    ksc[it] = k_scales[sc_at<kKvMode>(s_sc[nb], r)];
                }
            } else {
                if (ok) kb4[it] = *reinterpret_cast<const uint4*>(k_cache + off + lane * 16u);
            }
        }
        q4_lds_barrier();  // B3: V^T staged; the bitmap is clear (rebuild)

        if (n_cur != 0u) {  // block-uniform: P V over this wave's 16 keys (V^T chunks 2 kh + hh)
#pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
                const uint32_t d  = dt * 16u + col;
                const uint32_t sw = (d >> 3) & 3u;
                const uint4    va = s_kv.vt[d][(2u * kh + hh) ^ sw];
                o_acc[dt]         = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb), o_acc[dt]);
            }
        }
        if (rebuild) {  // block-uniform: scatter the next window (read by wave 0's build after B0' / B1)
            wbase            = nwin;
            const int32_t nx = scatter(wbase, kWinP30);
            if (lane == 0u) s_next[par ^ 1u][w] = nx;
            par ^= 1u;
            cursor = 0u;
        }
        if (n_next == 0u && !rebuild) break;  // block-uniform

        q4_lds_barrier();  // B0': every wave done reading V^T (aliases the K tile)
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t r = it * 8u + w;
            uint4          u = kb4[it];
            if constexpr (kKvMode == 2u) u = kv_dequant8_q8(kq2[it], ksc[it]);
            else if constexpr (kKvMode == 1u) u = kv_dequant8(kq2[it], ksc[it]);
            *reinterpret_cast<uint4*>(&s_k[r * kKStride + lane * 8u]) = u;
        }
        q4_lds_barrier();  // B1: K tile staged; the scattered window is complete

        cur   = nb;
        n_cur = n_next;
    }

    // ---- merge the two key halves of every column: waves kh = 1 -> LDS -> waves kh = 0 (P27 verbatim, m / l in the bitmap) ----
    q4_lds_barrier();  // every wave done reading the last V^T tile (the exchange aliases s_kv) and the bitmap
    float* const xo  = reinterpret_cast<float*>(&s_kv);
    float* const xml = reinterpret_cast<float*>(&s_bm[0]);
    if (kh == 1u) {
        xml[(hp * 2u + 0u) * 32u + lane] = m_run;
        xml[(hp * 2u + 1u) * 32u + lane] = l_part;
    }
    float c0 = 1.0f, c1 = 0.0f;
#pragma unroll
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        if (kh == 1u) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) xo[((hp * 4u + i) * 8u + v) * 32u + lane] = o_acc[pass * 4u + i][v];
            }
        }
        q4_lds_barrier();
        if (kh == 0u) {
            if (pass == 0u) {
                const float m1 = xml[(hp * 2u + 0u) * 32u + lane];
                const float l1 = xml[(hp * 2u + 1u) * 32u + lane];
                const float mm = fmaxf(m_run, m1);
                c0             = exp2f(m_run - mm);
                c1             = exp2f(m1 - mm);
                l_part         = l_part * c0 + l1 * c1;
            }
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    o_acc[pass * 4u + i][v] = o_acc[pass * 4u + i][v] * c0 + xo[((hp * 4u + i) * 8u + v) * 32u + lane] * c1;
                }
            }
        }
        q4_lds_barrier();
    }

    if (kh != 0u || !q_in) return;  // lanes l and l ^ 16 share the column (and q_in): the xor-16 partner is active
    const float    l    = l_part + __shfl_xor(l_part, 16, 32);
    const float    inv  = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint64_t base = (uint64_t(t0 + qtok) * nq + hq) * kHd;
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

// ==== [P21-W1] k_gqa_sparse_wmma_grouped_p21: split-D grouped sparse QSA (2 waves per Q head, Q resident in VGPRs) ===========
// MAGNETO_Q4_GQA_SPLITD_P21 (default 1; "0" = W15 / W17 exactly as before). BF16 WMMA + FP32 accumulation only (never FP8
// attention math; FP8 / INT8 KV codes are dequantized to BF16 on staging exactly like kv_load8 / vt_w15_store).
// Why: W15 runs one wave per Q head with o_acc[16] (128 VGPRs, ~218 VGPRs total) and re-reads its 16-row x 256-dim Q fragment
// from global memory for EVERY 32-key tile (16 x 16 B per lane per tile = 64 KiB per block per tile, twice the K + V bytes).
// P21 splits head_dim 256 across TWO waves per Q head:
//   * workgroup = 4 Q heads x 2 D-halves = 8 waves (256 threads). Wave w: Q head kvh * ratio + 4 * hg + (w >> 1), D-half
//     dh = w & 1 (dims dh * 128 .. + 127). Grid (chunks, nkv * ratio / 4), blockIdx.y = kvh * (ratio / 4) + hg: ratio = 8 (TP=1
//     16 / 2, TP=2 8 / 1) -> 2 workgroups per KV head and 16-token chunk; ratio = 4 -> 1. Host predicate
//     detail::gqa_splitd_p21_geometry_ok (ratio % 4 == 0, ratio >= 4); anything else stays on W15 / W17.
//   * each wave keeps its 128-dim Q fragment in VGPRs for the WHOLE key loop (q_reg[8] = 32 VGPRs, loaded once before the
//     loop: zero per-tile Q reloads) and accumulates only its own 8 D-tiles (o_acc[8] = 64 VGPRs instead of 128).
//   * S^T: each wave computes the partial scores of both 16-key sub-tiles over its 128 dims (8 WMMA K-steps each, s0 / s1).
//     After BX (every wave done reading K) the partials are written into the K | V^T union (no extra LDS), after BY each wave
//     adds its partner's (w ^ 1): s = own + partner. IEEE addition is commutative, so the two waves of a head hold the
//     bit-identical s and therefore identical masks, m_run, corr, P (pb0 / pb1) and l.
//   * softmax and P V: W15 verbatim (dense blocks: `* 0.0625f` + expf, natural-log units; sparse blocks: kScoreLog2 + exp2f,
//     log2 units; same kNeg / kNegHalf sentinels, same wave-uniform rescale skip, same per-D-tile WMMA order on the wave's own
//     8 tiles of V^T). The key-merge / page lookup / sel-window refill / dense test are W15's code verbatim (wave 0).
// Numerics vs W15: s = (8-step WMMA chain) + (8-step WMMA chain) instead of one 16-step chain: FP32 score rounding differs at
// the ulp level, everything downstream is W15's arithmetic on the same 32-key tiles -> dense outputs rel_l2 << 1e-4, sparse
// outputs identical tile grouping (no online-softmax regrouping as in P20).
// Barriers per 32-key tile (6, all LDS-only q4_lds_barrier: s_wait_dscnt + s_barrier, never __syncthreads, g_inv = 0, never
// inside a wave- or lane-dependent branch): B0 key table | B1 K staged | BX K reads done | BY partials written | B2 partner
// partials read (V^T aliases them) | B3 V^T staged. V^T round-0 global loads are issued before B2 (latency overlaps the wait).
// Static LDS = W15's: 16,896 (K | V^T | partials) + 256 + 128 (s_sc, 1 B KV) + 3,072 + 64 + 320 + 16 = 20,628 B (BF16) /
// 20,752 B (FP8 / INT8) <= 28 KiB: 2 WGs / WGP (64 KiB) with margin, 3 by LDS.
// VGPR budget (__launch_bounds__(256, 2)): resident q_reg 32 + o_acc 64 + ~6 lane state (m_run, l_part, pos_q, qr / hh) =
// ~102. Phase peaks on top: S^T +16 (s0, s1) + 8 (one K fragment pair) ~126; exchange: s0 / s1 updated in place + 4 (one
// partner float4) ~122; V^T rounds: +8 (pb0, pb1) + 8 (2 x 16 B raw chunks) ~118; stage_k_grouped +16 ~118; wave-0 merge (W15
// verbatim, no new state) ~+20. Unlike W15 nothing is register-prefetched across a barrier, and every loop over q_reg / o_acc
// is fully unrolled (compile-time indices only: no private-memory arrays). Target <= 128 VGPRs, PRIV = VSP = SSP = 0: confirm
// in the ISA dump (.vgpr_count, .private_segment_fixed_size = 0, .vgpr_spill_count = .sgpr_spill_count = 0).
typedef float v4f32 __attribute__((ext_vector_type(4)));

constexpr uint32_t kP21Heads  = detail::kGqaSplitDP21HeadsPerBlock;  // 4 Q heads per workgroup
constexpr uint32_t kP21Waves  = 2u * kP21Heads;                     // x 2 D-halves = 8 waves (256 threads)
constexpr uint32_t kP21HalfD  = kHd / 2u;                           // 128 dims per wave
constexpr uint32_t kP21QFrags = kP21HalfD / 16u;                    // 8 WMMA K-steps = 8 resident Q fragments per wave
constexpr uint32_t kP21DTiles = kP21HalfD / 16u;                    // 8 O^T accumulator tiles per wave
static_assert(kP21Waves * 32u == 256u && kP21QFrags == 8u && kP21DTiles == 8u, "P21: 8 waves, 128 dims per wave");

// K tile | V^T tile | S^T partials. The partials live here only between BX (all K reads done) and B2 (all partner reads done).
union alignas(16) KVTileP21 {
    uint16_t k[kBK * kKStride];     // 16,896 B
    uint4    vt[kHd][4];            // 16,384 B (KVTileGrouped layout: k8 ^ ((d >> 3) & 3u))
    v4f32    sp[kP21Waves][4][32];  // 16,384 B: wave w, {s0[0..3], s0[4..7], s1[0..3], s1[4..7]}, lane (16 B lane stride)
};
static_assert(sizeof(KVTileP21) == sizeof(KVTileGrouped) && sizeof(v4f32) * kP21Waves * 4u * 32u <= kBK * kKStride * 2u,
              "P21 partials fit inside the K tile (no LDS beyond W15's)");

std::atomic<int>      g_gqa_p21_splitd_override{-1};
std::atomic<uint64_t> g_gqa_p21_splitd_launches{0};

// MAGNETO_Q4_GQA_SPLITD_P21 env value (default 0; "1" enables). Read once and cached (HipGraph-invariant).
bool gqa_p21_splitd_env_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GQA_SPLITD_P21");
        return e != nullptr && !std::string_view(e).empty() && std::string_view(e) != "0";
    }();
    return enabled;
}

// V^T staging round `rnd` (0 / 1) of this thread: key r = tid >> 3, 8-dim chunks cq = 2 rnd + i (i = 0, 1), c = cq * 8 + lc
// (vt_grouped_store's chunk -> dims mapping). Raw global loads only (FP8 / INT8 codes stay raw until vt_p21_store), so a round
// can be issued before a barrier and consumed after it with 8 (BF16) / 5 (1 B KV) staging VGPRs. kNoRow rows: zero code x
// zero scale = +0 (as vt_w15_load / vt_w15_store).
template <uint32_t kKvMode>
__device__ __forceinline__ void vt_p21_load(uint32_t rnd, [[maybe_unused]] uint4 (&vb)[2], [[maybe_unused]] uint2 (&vq)[2],
                                            [[maybe_unused]] float& vsc, const uint8_t* __restrict__ v_cache,
                                            [[maybe_unused]] const float* __restrict__ v_scales, const uint64_t* s_vptr,
                                            [[maybe_unused]] const uint32_t* s_sc, uint32_t tid) {
    const uint32_t r   = tid >> 3;
    const uint32_t lc  = tid & 7u;
    const uint64_t off = s_vptr[r];
    const bool     ok  = off != kNoRow;
    if constexpr (kKvMode != 0u) {
        vsc = ok ? v_scales[s_sc[r]] : 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t c = (2u * rnd + i) * 8u + lc;
            vq[i] = ok ? *reinterpret_cast<const uint2*>(v_cache + off + c * 8u) : make_uint2(0u, 0u);
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t c = (2u * rnd + i) * 8u + lc;
            vb[i] = ok ? *reinterpret_cast<const uint4*>(v_cache + off + c * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// Dequant (FP8 / INT8: kv_dequant8 / kv_dequant8_q8 RNE, as vt_w15_store) + vt_grouped_store's pair shuffle / transposed stores
// for this thread's 2 chunks of round `rnd`. Called by all 256 threads (xor-8 shuffles); the resulting V^T tile is
// bit-identical to stage_vt_grouped / vt_w15_store.
template <uint32_t kKvMode>
__device__ __forceinline__ void vt_p21_store(uint4 (*s_vt)[4], uint32_t tid, uint32_t rnd,
                                             [[maybe_unused]] const uint4 (&vb)[2], [[maybe_unused]] const uint2 (&vq)[2],
                                             [[maybe_unused]] float vsc) {
    const uint32_t r          = tid >> 3;
    const uint32_t lc         = tid & 7u;
    const bool     r_odd      = (r & 1u) != 0u;
    const uint32_t k8         = r >> 3;
    const uint32_t pair_in_k8 = (r >> 1) & 3u;
    const uint32_t k8_phys    = k8 ^ (lc & 3u);
    const uint32_t d_off      = r_odd ? 4u : 0u;
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        uint4 u;
        if constexpr (kKvMode == 2u) u = kv_dequant8_q8(vq[i], vsc);
        else if constexpr (kKvMode == 1u) u = kv_dequant8(vq[i], vsc);
        else u = vb[i];
        const uint32_t c      = (2u * rnd + i) * 8u + lc;
        const uint32_t s0     = r_odd ? u.z : u.x;
        const uint32_t s1     = r_odd ? u.w : u.y;
        const uint32_t send0  = r_odd ? u.x : u.z;
        const uint32_t send1  = r_odd ? u.y : u.w;
        const uint32_t recv0  = __shfl_xor(send0, 8, 32);
        const uint32_t recv1  = __shfl_xor(send1, 8, 32);
        const uint32_t e0     = r_odd ? recv0 : s0;
        const uint32_t o0     = r_odd ? s0 : recv0;
        const uint32_t e1     = r_odd ? recv1 : s1;
        const uint32_t o1     = r_odd ? s1 : recv1;
        const uint32_t d_base = c * 8u + d_off;
        reinterpret_cast<uint32_t*>(&s_vt[d_base + 0u][k8_phys])[pair_in_k8] = (e0 & 0xFFFFu) | (o0 << 16);
        reinterpret_cast<uint32_t*>(&s_vt[d_base + 1u][k8_phys])[pair_in_k8] = (e0 >> 16) | (o0 & 0xFFFF0000u);
        reinterpret_cast<uint32_t*>(&s_vt[d_base + 2u][k8_phys])[pair_in_k8] = (e1 & 0xFFFFu) | (o1 << 16);
        reinterpret_cast<uint32_t*>(&s_vt[d_base + 3u][k8_phys])[pair_in_k8] = (e1 >> 16) | (o1 & 0xFFFF0000u);
    }
}

// kW17: heaviest-first block order (W17's mapping, identical per-block arithmetic). Same kernel arguments as W15.
template <uint32_t kKvMode, bool kW17>
__global__ __launch_bounds__(256, 4) void k_gqa_sparse_wmma_grouped_p21(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTileP21 s_kv;
    __shared__ uint64_t  s_kptr[kBK];
    [[maybe_unused]] __shared__ uint32_t s_sc[kKvMode != 0u ? kBK : 1u];  // FP8 / INT8 only: per-slot scale index
    __shared__ __attribute__((aligned(16))) int32_t  s_sel_buf[kBQ * kSelWinW12];
    __shared__ __attribute__((aligned(16))) uint16_t s_mask[kBK];  // sparse blocks only
    __shared__ int32_t  s_idx[kBQ];
    __shared__ int32_t  s_last[kBQ];
    __shared__ int32_t  s_cnt[kBQ];
    __shared__ int32_t  s_qpos[kBQ];
    __shared__ int32_t  s_wbase[kBQ];
    __shared__ uint32_t s_nkeys;
    __shared__ uint32_t s_refill_mask;
    __shared__ uint32_t s_dense;
    __shared__ uint32_t s_max_qpos;
    static_assert(sizeof(KVTileP21) + kBK * 8u + (kKvMode != 0u ? kBK : 1u) * 4u + kBQ * kSelWinW12 * 4u + kBK * 2u +
                          5u * kBQ * 4u + 4u * 4u <= 28672u,
                  "P21 static LDS must stay <= 28 KiB (2 WGs / WGP with margin)");
    static_assert(kBK * 8u == 256u && 2u * 2u * 8u * 8u == kHd,
                  "P21 V^T staging: 256 threads = 32 keys x 8 lanes, 2 rounds x 2 x 8-dim chunks per thread");

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;
    const uint32_t dh    = w & 1u;  // D-half of this wave: dims dh * 128 .. + 127
    const uint32_t ratio = nq / nkv;
    const uint32_t bpk   = ratio / kP21Heads;  // workgroups per KV head (host guarantees ratio % 4 == 0, ratio >= 4)
    if (bpk == 0u) return;                     // block-uniform guard (never taken through the dispatch)
    const uint32_t kvh = blockIdx.y / bpk;
    if (kvh >= nkv) return;                    // block-uniform guard
    const uint32_t hq   = kvh * ratio + (blockIdx.y - kvh * bpk) * kP21Heads + (w >> 1u);
    uint16_t* const s_k = s_kv.k;

    // ---- W15 verbatim: block -> 16-token chunk (kW17: heaviest-first), slot, per-query state, refill, dense test ----
    uint32_t blk = blockIdx.x;
    if constexpr (kW17) {
        uint32_t total = 0u;
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            const int32_t b0 = cu_seqlens[s];
            const int32_t b1 = cu_seqlens[s + 1u];
            total += (b1 > b0) ? (uint32_t(b1 - b0) + kBQ - 1u) / kBQ : 0u;
        }
        if (blockIdx.x >= total) return;  // block-uniform
        blk = total - 1u - blockIdx.x;
    }
    uint32_t t0 = 0u, nrows = 0u, first = 0u;
    bool     found = false;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  b0  = cu_seqlens[s];
        const int32_t  b1  = cu_seqlens[s + 1u];
        const uint32_t len = (b1 > b0) ? uint32_t(b1 - b0) : 0u;
        const uint32_t nch = (len + kBQ - 1u) / kBQ;
        if (blk < first + nch) {
            t0    = uint32_t(b0) + (blk - first) * kBQ;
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
    // W12's coalesced, division-free refill of the 48-entry windows of the queries in `rmask`.
    auto refill = [&](uint32_t rmask) {
        if (tid < kBQ * (kSelWinW12 / 4u)) {
            uint32_t qq, j;
            if (tid < 128u) { qq = tid >> 3; j = tid & 7u; }
            else            { qq = (tid - 128u) >> 2; j = 8u + (tid & 3u); }
            if (((rmask >> qq) & 1u) == 0u) return;
            const uint32_t ucnt = uint32_t(s_cnt[qq]);
            const uint32_t base = uint32_t(s_idx[qq]) & ~3u;
            const uint32_t e0   = base + 4u * j;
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
            *reinterpret_cast<int4*>(&s_sel_buf[qq * kSelWinW12 + 4u * j]) = val;
            if (j == 0u) s_wbase[qq] = int32_t(base);
        }
    };
    q4_lds_barrier();
    if (w == 0u) {
        const bool     q_act    = (lane < nrows);
        const int32_t  qp       = q_act ? s_qpos[lane] : -1;
        const bool     dense_ok = !q_act || (qp >= 0 && qp <= 2050 && s_cnt[lane] == qp + 1);
        const uint32_t any_bad  = static_cast<uint32_t>(__ballot(!dense_ok));
        int32_t        mq       = q_act ? qp : -1;
        mq                      = max(mq, __shfl_xor(mq, 1, 32));
        mq                      = max(mq, __shfl_xor(mq, 2, 32));
        mq                      = max(mq, __shfl_xor(mq, 4, 32));
        mq                      = max(mq, __shfl_xor(mq, 8, 32));
        if (lane == 0u) {
            s_dense    = (slot >= 0 && mq >= 0 && any_bad == 0u) ? 1u : 0u;
            s_max_qpos = static_cast<uint32_t>(mq >= 0 ? mq : 0);
        }
    }
    q4_lds_barrier();
    const bool     dense_block = q4_uniform_u32(s_dense) != 0u;
    const uint32_t dense_end   = q4_uniform_u32(s_max_qpos) + 1u;  // wave 0, dense blocks only
    if (!dense_block) {  // block-uniform: dense blocks never touch s_sel_buf / s_wbase
        refill(0xFFFFu);
        q4_lds_barrier();
    }

    const uint32_t     qr        = lane & 15u;
    const uint32_t     hh        = lane >> 4;
    const bool         pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t     pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t     pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ? 1u : 2u);
    const bool         q_in   = qr < nrows;
    const int32_t      pos_q  = q_in ? s_qpos[qr] : -1;
    const int32_t*     pt_row = page_table + (slot >= 0 ? uint64_t(uint32_t(slot)) * max_pages : 0ull);

    // ---- P21: this wave's 128-dim Q fragment, loaded ONCE (B operand: column = query qr, K elements 8 hh .. + 7 of each
    // 16-dim K-step), resident for the whole key loop. Rows past nrows are zero (their scores are masked anyway).
    uint4 q_reg[kP21QFrags];
    {
        const uint16_t* qrow = q + (uint64_t(t0 + (q_in ? qr : 0u)) * nq + hq) * kHd + dh * kP21HalfD + hh * 8u;
#pragma unroll
        for (uint32_t ks = 0u; ks < kP21QFrags; ++ks) {
            q_reg[ks] = q_in ? *reinterpret_cast<const uint4*>(qrow + ks * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    v8f32 o_acc[kP21DTiles];  // O^T tiles of dims dh * 128 + 16 dt .. + 15 (W15's o_acc[8 dh + dt])
#pragma unroll
    for (uint32_t dt = 0u; dt < kP21DTiles; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float    m_run    = kNeg;  // dense blocks: natural-log units (W12); sparse blocks: log2 units
    float    l_part   = 0.0f;
    uint32_t dense_k0 = 0u;  // every wave: first key of the current / next dense tile (uniform register)

    while (true) {
        if (w == 0u) {  // ---- W15 verbatim: key table of the next 32-key tile ----
            if (dense_block) {
                const uint32_t k0  = dense_k0;
                const uint32_t r   = (k0 < dense_end) ? min(kBK, dense_end - k0) : 0u;
                uint64_t       off = kNoRow;
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 / INT8 scale float index of the row
                if (pt_pow2 && ((k0 & pt_mask) + kBK <= page_tokens)) {
                    const uint32_t p_idx = k0 >> pt_shift;
                    if (r > 0u && p_idx < max_pages) {
                        int32_t pg = 0;
                        if (lane == 0u) pg = pt_row[p_idx];
                        const int32_t page = __shfl(pg, 0, 32);
                        if (lane < r) {
                            const uint32_t row = (k0 & pt_mask) + lane;
                            off                = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                            if constexpr (kKvMode != 0u) {
                                sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                            }
                        }
                    }
                } else if (lane < r) {
                    const uint32_t upos  = k0 + lane;
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                if (lane == 0u) s_nkeys = r;
            } else {
                const bool     q_act = (lane < nrows);
                const uint32_t ucnt  = q_act ? uint32_t(s_cnt[lane]) : 0u;
                const int32_t  qlim  = q_act ? s_qpos[lane] : -1;
                uint32_t       idx   = q_act ? uint32_t(s_idx[lane]) : 0u;
                int32_t        last  = q_act ? s_last[lane] : -1;
                const uint32_t wbase = q_act ? uint32_t(s_wbase[lane]) : 0u;
                const int32_t* wbuf  = &s_sel_buf[(lane & 15u) * kSelWinW12];
                const int32_t* tselq = sel + uint64_t(t0 + (q_act ? lane : 0u)) * sel_stride;
                auto sel_at = [&](uint32_t i) -> int32_t {
                    const uint32_t o = i - wbase;
                    return (o < kSelWinW12) ? wbuf[o] : tselq[i];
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
                    if ((kmin & 3) == 0 && r + 4u <= kBK && kmin < 0x7FFFFFF0) {
                        uint32_t cand = ((kmin & 15) == 0 && r + 16u <= kBK) ? 16u
                                        : (((kmin & 7) == 0 && r + 8u <= kBK) ? 8u : 4u);
                        while (true) {
                            const int32_t kend = kmin + int32_t(cand) - 1;
                            bool          ok;
                            if (hit) {
                                ok = (idx + cand - 1u < ucnt) && (kend <= qlim) && (sel_at(idx + cand - 1u) == kend);
                            } else {
                                ok = (uint32_t(nk) - uint32_t(kmin)) >= cand;
                            }
                            if (static_cast<uint32_t>(__ballot(!ok)) == 0u) {
                                step = cand;
                                break;
                            }
                            if (cand == 4u) break;
                            cand >>= 1;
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
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 / INT8 scale float index of the row
                if (lane < r && my_key >= 0) {
                    const uint32_t upos  = uint32_t(my_key);
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                s_mask[lane] = static_cast<uint16_t>(lane < r ? my_mask : 0u);
                if (q_act) {
                    s_idx[lane]  = int32_t(idx);
                    s_last[lane] = last;
                }
                const bool     need = q_act && (idx - wbase > kSelWinW12 - kBK) && (wbase + kSelWinW12 < ucnt);
                const uint32_t rm   = static_cast<uint32_t>(__ballot(need)) & 0xFFFFu;
                if (lane == 0u) {
                    s_nkeys       = r;
                    s_refill_mask = rm;
                }
            }
        }
        q4_lds_barrier();  // B0
        const uint32_t n_keys = q4_uniform_u32(s_nkeys);
        if (n_keys == 0u) break;

        stage_k_grouped<kKvMode>(s_k, k_cache, k_scales, s_kptr, s_sc, w, lane);
        const uint32_t tile_k0 = dense_k0;
        if (dense_block) {
            dense_k0 += n_keys;
        } else {
            const uint32_t rm = q4_uniform_u32(s_refill_mask);
            if (rm != 0u) refill(rm);
        }
        q4_lds_barrier();  // B1

        // S^T partials of both 16-key sub-tiles over this wave's 128 dims (A = K fragment of LDS row key, B = resident Q).
        v8f32 s0, s1;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) { s0[v] = 0.0f; s1[v] = 0.0f; }
        {
            const uint16_t* ka_row = &s_k[qr * kKStride + dh * kP21HalfD + hh * 8u];
            const uint16_t* kb_row = ka_row + 16u * kKStride;
#pragma unroll
            for (uint32_t ks = 0u; ks < kP21QFrags; ++ks) {
                const uint4 ka = *reinterpret_cast<const uint4*>(ka_row + ks * 16u);
                const uint4 kb = *reinterpret_cast<const uint4*>(kb_row + ks * 16u);
                s0             = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(q_reg[ks]), s0);
                s1             = wmma_bf16(u4_to_v8bf16(kb), u4_to_v8bf16(q_reg[ks]), s1);
            }
        }
        q4_lds_barrier();  // BX: every wave is done reading the K tile (the partials alias it)
        s_kv.sp[w][0][lane] = __builtin_shufflevector(s0, s0, 0, 1, 2, 3);
        s_kv.sp[w][1][lane] = __builtin_shufflevector(s0, s0, 4, 5, 6, 7);
        s_kv.sp[w][2][lane] = __builtin_shufflevector(s1, s1, 0, 1, 2, 3);
        s_kv.sp[w][3][lane] = __builtin_shufflevector(s1, s1, 4, 5, 6, 7);
        q4_lds_barrier();  // BY: partials of both waves of every head are visible
        {
            // s = own + partner: commutative IEEE add -> bit-identical in both waves of the head (lo + hi == hi + lo).
            const uint32_t pw = w ^ 1u;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const v4f32 pv = s_kv.sp[pw][j][lane];
#pragma unroll
                for (uint32_t v = 0u; v < 4u; ++v) {
                    if (j < 2u) s0[(j & 1u) * 4u + v] += pv[v];
                    else        s1[(j & 1u) * 4u + v] += pv[v];
                }
            }
        }

        // ---- W15 verbatim softmax (masks, scale, running max, exp, rescale) ----
        float mt = kNeg;
        if (dense_block) {
            // W12 verbatim: natural-log scores (* 1 / 16).
            const int32_t dlim = pos_q - int32_t(tile_k0 + hh * 8u);
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                const bool v0 = int32_t(v) <= dlim;
                const bool v1 = int32_t(16u + v) <= dlim;
                s0[v]         = v0 ? s0[v] * 0.0625f : kNeg;
                s1[v]         = v1 ? s1[v] * 0.0625f : kNeg;
                mt            = fmaxf(mt, fmaxf(s0[v], s1[v]));
            }
        } else {
            // log2-domain scores: s * (1 / 16) * log2(e).
            const uint4    mk0    = *reinterpret_cast<const uint4*>(&s_mask[hh * 8u]);
            const uint4    mk1    = *reinterpret_cast<const uint4*>(&s_mask[16u + hh * 8u]);
            const uint32_t mw0[4] = {mk0.x, mk0.y, mk0.z, mk0.w};
            const uint32_t mw1[4] = {mk1.x, mk1.y, mk1.z, mk1.w};
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                const uint32_t m0 = (mw0[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
                const uint32_t m1 = (mw1[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
                const bool     v0 = q_in && (((m0 >> qr) & 1u) != 0u);
                const bool     v1 = q_in && (((m1 >> qr) & 1u) != 0u);
                s0[v]             = v0 ? s0[v] * kScoreLog2 : kNeg;
                s1[v]             = v1 ? s1[v] * kScoreLog2 : kNeg;
                mt                = fmaxf(mt, fmaxf(s0[v], s1[v]));
            }
        }
        mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
        const float m_new = fmaxf(m_run, mt);
        float       corr;
        float       psum = 0.0f;
        if (dense_block) {  // block-uniform: W12's expf softmax (natural-log units)
            corr = expf(m_run - m_new);
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                s0[v] = (s0[v] > kNegHalf) ? expf(s0[v] - m_new) : 0.0f;
                s1[v] = (s1[v] > kNegHalf) ? expf(s1[v] - m_new) : 0.0f;
                psum += s0[v] + s1[v];
            }
        } else {  // log2 units: v_exp_f32 directly, no range-reduction multiply
            corr = exp2f(m_run - m_new);
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                s0[v] = (s0[v] > kNegHalf) ? exp2f(s0[v] - m_new) : 0.0f;
                s1[v] = (s1[v] > kNegHalf) ? exp2f(s1[v] - m_new) : 0.0f;
                psum += s0[v] + s1[v];
            }
        }
        l_part = l_part * corr + psum;
        m_run  = m_new;
        if (__any(corr != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < kP21DTiles; ++dt) {
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] *= corr;
            }
        }
        const uint4 pb0 = make_uint4(bf_pack2(s0[0], s0[1]), bf_pack2(s0[2], s0[3]),
                                     bf_pack2(s0[4], s0[5]), bf_pack2(s0[6], s0[7]));
        const uint4 pb1 = make_uint4(bf_pack2(s1[0], s1[1]), bf_pack2(s1[2], s1[3]),
                                     bf_pack2(s1[4], s1[5]), bf_pack2(s1[6], s1[7]));

        // V^T: round-0 global loads issued before B2 (s_kptr / s_sc stay valid until wave 0 rewrites them after B3).
        uint4 vb[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        uint2 vq[2] = {make_uint2(0u, 0u), make_uint2(0u, 0u)};
        float vsc   = 0.0f;
        vt_p21_load<kKvMode>(0u, vb, vq, vsc, v_cache, v_scales, s_kptr, s_sc, tid);
        q4_lds_barrier();  // B2: every wave is done reading its partner's partials (V^T aliases them)
        vt_p21_store<kKvMode>(s_kv.vt, tid, 0u, vb, vq, vsc);
        vt_p21_load<kKvMode>(1u, vb, vq, vsc, v_cache, v_scales, s_kptr, s_sc, tid);
        vt_p21_store<kKvMode>(s_kv.vt, tid, 1u, vb, vq, vsc);
        q4_lds_barrier();  // B3

        // O^T[d, q] += V^T[d, key] . P^T[key, q] on this wave's 8 D-tiles (W15's per-tile WMMA order).
#pragma unroll
        for (uint32_t dt = 0u; dt < kP21DTiles; ++dt) {
            const uint32_t d  = dh * kP21HalfD + dt * 16u + qr;
            const uint32_t sw = (d >> 3) & 3u;
            const uint4    va = s_kv.vt[d][hh ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt]);
            const uint4 vbv   = s_kv.vt[d][(2u + hh) ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(vbv), u4_to_v8bf16(pb1), o_acc[dt]);
        }
    }

    if (!q_in) return;
    const float    l    = l_part + __shfl_xor(l_part, 16, 32);
    const float    inv  = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint64_t base = (uint64_t(t0 + qr) * nq + hq) * kHd;
#pragma unroll
    for (uint32_t dt = 0u; dt < kP21DTiles; ++dt) {
        const uint32_t d0    = dh * kP21HalfD + dt * 16u + hh * 8u;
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

// ==== [P20-W3] k_gqa_sparse_wmma_grouped_p20: 32-query grouped sparse QSA (one K / V tile per 32 tokens) ====================
// MAGNETO_Q4_GQA_SPARSE_BQ32_P20 (default 1; "0" = W15 / W17 exactly as before). BF16 WMMA + FP32 accumulation only (never FP8
// attention math; FP8 / INT8 KV codes are dequantized to BF16 on staging exactly like kv_load8 / vt_w15_store).
// Why 16 waves and not "2 strips per wave": one 16-row strip's o_acc[16] is 128 VGPRs (16 rows x 256 dims / 32 lanes); holding
// two strips' accumulators in one wave would need 256 VGPRs for o_acc alone (guaranteed spill; the W17 note records that even a
// branch split of that live range spilled). So the workgroup grows to 512 threads = 16 waves: wave w owns query head (w & 7) of
// KV head blockIdx.y and query strip (w >> 3) (tokens t0 + 16 strip .. + 15). Every wave runs W15's per-wave code unchanged
// (same S^T loop, same softmax / rescale / P V, same 128-VGPR o_acc), but the 32-key K tile and V^T tile staged in LDS are now
// shared by 16 waves (32 tokens x 8 heads) instead of 8: K / V global + LDS-store traffic per query halves, and each thread
// stages half as much (K: 2 rows, V: 2 x 8-dim chunks -> vb[2] / vq[2], 8 VGPRs less than W15's vb[4]).
//   * selection merge (wave 0): lane = query (all 32 lanes are real queries now, was lanes 0..15), 32-bit hit masks stored
//     per strip in s_mask[2][32] (16-bit each, read exactly like W15's s_mask); one more rung on W15's aligned-run ladder: a
//     32-key run (r == 0, kmin 32-aligned, every hitting lane holds kmin .. kmin + 31 next in its window) fills the whole tile
//     in ONE merge iteration (was 2 x step-16); the 48-entry windows still cover idx + 31 (refill threshold idx - wbase > 16).
//   * exact-dense blocks (all 32 rows pos <= 2050 with the full list [0 .. pos]): W12 / W15's `* 0.0625f` + expf math on tiles
//     [0, 32), [32, 64), ... from key 0 (identical tile boundaries). A tile past a row's position is fully masked for that row:
//     mt = kNeg -> m_new = m_run, corr = expf(0) = 1 exactly (o_acc * 1 == o_acc), psum += 0, P = 0 (BF16 0 x V adds exact 0),
//     so every token of a fully dense 32-row group is 0-bit-identical to W15 (and thus keeps the QSA exact-dense gate).
//   * sparse blocks: W15's log2-domain exp2f softmax. The key union is now taken over 32 tokens (tile partition differs from
//     W15's 16-token union), so sparse outputs differ from W15 only by the online-softmax tile grouping (BF16 P rounding).
//   * tails: nrows = 1..32; strip waves with rows >= nrows keep staging / barriers and exit only after the loop (q_in = false
//     rows are fully masked and never stored). Block order is heaviest-first (W17), padding blocks exit block-uniformly.
// Static LDS: 16,896 (K | V^T) + 256 (s_kptr) + 128 (FP8 / INT8 s_sc) + 6,144 (s_sel_buf 32 x 48) + 128 (s_mask) + 640 + 16
// = 24,208 B (BF16) / 24,336 B (FP8 / INT8) <= 32 KiB (2 WGs / WGP). VGPR: W15's per-wave set minus 8 (vb / vq halved); the
// workgroup is 16 waves (4 per SIMD in WGP mode), so the per-wave ceiling stays 256 (no new spill pressure vs W15); two
// resident WGs per WGP need <= 192 VGPRs -- confirm in the ISA dump (.vgpr_count, PRIV = VSP = SSP = 0) and A/B occupancy.
// Barriers: W15's B0..B3 per tile + 2 pre-loop (+1 on sparse blocks), all LDS-only (q4_lds_barrier), never inside a wave- or
// lane-dependent branch.
constexpr uint32_t kBQ32     = 32u;  // queries (tokens) per P20 workgroup
constexpr uint32_t kP20Waves = 16u;  // 8 query heads x 2 query strips
static_assert(kBQ32 == 2u * kBQ && kP20Waves * 32u == 512u, "P20: 2 strips of 16 rows, 16 waves");
static_assert(kBQ32 * (kSelWinW12 / 4u) == 384u && kSelWinW12 >= kBK + 16u,
              "P20 refill: 384 quad threads (12 per query); window covers one full tile + the step-16 probe");

std::atomic<int>      g_gqa_p20_bq32_override{-1};
std::atomic<uint64_t> g_gqa_p20_bq32_launches{0};

// MAGNETO_Q4_GQA_SPARSE_BQ32_P20 env value (pruned default 0; "1" enables). Read once and cached (HipGraph-invariant).
bool gqa_p20_bq32_env_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GQA_SPARSE_BQ32_P20");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

// K tile rows 0..31 on 16 waves: row r = it * 16 + w (it = 0, 1), 16 B column = lane (2 independent loads per thread).
template <uint32_t kKvMode>
__device__ __forceinline__ void stage_k_p20(uint16_t* s_k, const uint8_t* __restrict__ k_cache,
                                            [[maybe_unused]] const float* __restrict__ k_scales, const uint64_t* s_kptr,
                                            [[maybe_unused]] const uint32_t* s_sc, uint32_t w, uint32_t lane) {
    uint4 ku[2];
#pragma unroll
    for (uint32_t it = 0u; it < 2u; ++it) {
        const uint32_t r   = it * 16u + w;
        const uint64_t off = s_kptr[r];
        ku[it] = (off != kNoRow) ? kv_load8<kKvMode>(k_cache, off, lane, k_scales, sc_at<kKvMode>(s_sc, r))
                                 : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (uint32_t it = 0u; it < 2u; ++it) {
        const uint32_t r = it * 16u + w;
        *reinterpret_cast<uint4*>(&s_k[r * kKStride + lane * 8u]) = ku[it];
    }
}

// V^T staging on 512 threads: W15's mapping (key r = (tid & 255) >> 3, lc = tid & 7) with the 4 x 8-dim chunks of a key split
// between the two 256-thread halves: half = tid >> 8 owns chunks cq = 2 half + q (q = 0, 1), c = cq * 8 + lc. The pair shuffle
// partner (lane ^ 8 = key r ^ 1) is in the same wave and half, with the same c, so vt_grouped_store's transposed layout (and
// its (d >> 3) & 3 == lc & 3 read swizzle) is reproduced bit-for-bit.
template <uint32_t kKvMode>
__device__ __forceinline__ void vt_p20_load([[maybe_unused]] uint4 (&vb)[2], [[maybe_unused]] uint2 (&vq)[2],
                                            [[maybe_unused]] float& vsc, const uint8_t* __restrict__ v_cache,
                                            [[maybe_unused]] const float* __restrict__ v_scales, const uint64_t* s_vptr,
                                            [[maybe_unused]] const uint32_t* s_sc, uint32_t tid) {
    const uint32_t t    = tid & 255u;
    const uint32_t half = tid >> 8;
    const uint32_t r    = t >> 3;
    const uint32_t lc   = t & 7u;
    const uint64_t off  = s_vptr[r];
    const bool     ok   = off != kNoRow;
    if constexpr (kKvMode != 0u) {
        vsc = ok ? v_scales[s_sc[r]] : 0.0f;
#pragma unroll
        for (uint32_t qd = 0u; qd < 2u; ++qd) {
            const uint32_t c = (2u * half + qd) * 8u + lc;
            vq[qd] = ok ? *reinterpret_cast<const uint2*>(v_cache + off + c * 8u) : make_uint2(0u, 0u);
        }
    } else {
#pragma unroll
        for (uint32_t qd = 0u; qd < 2u; ++qd) {
            const uint32_t c = (2u * half + qd) * 8u + lc;
            vb[qd] = ok ? *reinterpret_cast<const uint4*>(v_cache + off + c * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// Dequant (FP8 / INT8: kv_dequant8 / kv_dequant8_q8 RNE, as vt_w15_store) + vt_grouped_store's pair shuffle / transposed stores
// for this thread's 2 chunks. Called by all 512 threads (shuffles).
template <uint32_t kKvMode>
__device__ __forceinline__ void vt_p20_store(uint4 (*s_vt)[4], uint32_t tid, [[maybe_unused]] const uint4 (&vb)[2],
                                             [[maybe_unused]] const uint2 (&vq)[2], [[maybe_unused]] float vsc) {
    const uint32_t t          = tid & 255u;
    const uint32_t half       = tid >> 8;
    const uint32_t r          = t >> 3;
    const uint32_t lc         = t & 7u;
    const bool     r_odd      = (r & 1u) != 0u;
    const uint32_t k8         = r >> 3;
    const uint32_t pair_in_k8 = (r >> 1) & 3u;
    const uint32_t k8_phys    = k8 ^ (lc & 3u);
    const uint32_t d_off      = r_odd ? 4u : 0u;
#pragma unroll
    for (uint32_t qd = 0u; qd < 2u; ++qd) {
        uint4 u;
        if constexpr (kKvMode == 2u) u = kv_dequant8_q8(vq[qd], vsc);
        else if constexpr (kKvMode == 1u) u = kv_dequant8(vq[qd], vsc);
        else u = vb[qd];
        const uint32_t c     = (2u * half + qd) * 8u + lc;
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

template <uint32_t kKvMode>
__global__ __launch_bounds__(512) void k_gqa_sparse_wmma_grouped_p20(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTileGrouped s_kv;
    __shared__ uint64_t      s_kptr[kBK];
    [[maybe_unused]] __shared__ uint32_t s_sc[kKvMode != 0u ? kBK : 1u];  // FP8 / INT8 only: per-slot scale index
    __shared__ __attribute__((aligned(16))) int32_t  s_sel_buf[kBQ32 * kSelWinW12];
    __shared__ __attribute__((aligned(16))) uint16_t s_mask[2u * kBK];  // [strip][key] 16-bit query masks (sparse only)
    __shared__ int32_t  s_idx[kBQ32];
    __shared__ int32_t  s_last[kBQ32];
    __shared__ int32_t  s_cnt[kBQ32];
    __shared__ int32_t  s_qpos[kBQ32];
    __shared__ int32_t  s_wbase[kBQ32];
    __shared__ uint32_t s_nkeys;
    __shared__ uint32_t s_refill_mask;
    __shared__ uint32_t s_dense;
    __shared__ uint32_t s_max_qpos;
    static_assert(sizeof(KVTileGrouped) + kBK * 8u + (kKvMode != 0u ? kBK : 1u) * 4u + kBQ32 * kSelWinW12 * 4u +
                          2u * kBK * 2u + 5u * kBQ32 * 4u + 4u * 4u <=
                      32768u,
                  "P20 static LDS must stay <= 32 KiB (2 WGs / WGP)");
    static_assert(kBK == 32u, "P20 merge: one key slot per lane");

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;   // 0..15
    const uint32_t head  = w & 7u;     // query head within the KV group
    const uint32_t strip = w >> 3;     // 0: rows 0..15, 1: rows 16..31
    const uint32_t kvh   = blockIdx.y;
    const uint32_t ratio = nq / nkv;  // == 8 (gqa_sparse_wmma_run checks nq == 8 * nkv)
    const uint32_t hq    = kvh * ratio + head;
    uint16_t* const s_k  = s_kv.k;

    // Heaviest-first block order (W17): blockIdx.x counts 32-token chunks from the END; padding blocks exit here.
    uint32_t total = 0u;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t b0 = cu_seqlens[s];
        const int32_t b1 = cu_seqlens[s + 1u];
        total += (b1 > b0) ? (uint32_t(b1 - b0) + kBQ32 - 1u) / kBQ32 : 0u;
    }
    if (blockIdx.x >= total) return;  // block-uniform
    const uint32_t blk = total - 1u - blockIdx.x;
    uint32_t t0 = 0u, nrows = 0u, first = 0u;
    bool     found = false;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  b0  = cu_seqlens[s];
        const int32_t  b1  = cu_seqlens[s + 1u];
        const uint32_t len = (b1 > b0) ? uint32_t(b1 - b0) : 0u;
        const uint32_t nch = (len + kBQ32 - 1u) / kBQ32;
        if (blk < first + nch) {
            t0    = uint32_t(b0) + (blk - first) * kBQ32;
            nrows = min(kBQ32, uint32_t(b1) - t0);
            found = true;
            break;
        }
        first += nch;
    }
    if (!found) return;  // block-uniform

    int32_t slot = -1;
    for (uint32_t r = 0u; r < nrows; ++r) {
        const int32_t sl = tok_slot[t0 + r];
        if (slot < 0 && sl >= 0 && tok_pos[t0 + r] >= 0) slot = sl;
    }

    if (tid < kBQ32) {
        const bool ok_q = (tid < nrows) && (slot >= 0) && (tok_slot[t0 + tid] == slot) && (tok_pos[t0 + tid] >= 0);
        s_cnt[tid]   = ok_q ? max(0, sel_count[t0 + tid]) : 0;
        s_qpos[tid]  = ok_q ? tok_pos[t0 + tid] : -1;
        s_idx[tid]   = 0;
        s_last[tid]  = -1;
        s_wbase[tid] = 0;
    }

    const bool sel_vec = ((reinterpret_cast<uintptr_t>(sel) & 15u) == 0u) && ((sel_stride & 3u) == 0u);
    // W12's coalesced, division-free refill of the 48-entry windows of the queries in `rmask`, on 384 threads:
    // threads 0..255 cover quads 0..7 (8 lanes = 128 B per query), threads 256..383 cover quads 8..11.
    auto refill = [&](uint32_t rmask) {
        if (tid < kBQ32 * (kSelWinW12 / 4u)) {
            uint32_t qq, j;
            if (tid < 256u) { qq = tid >> 3; j = tid & 7u; }
            else            { qq = (tid - 256u) >> 2; j = 8u + (tid & 3u); }
            if (((rmask >> qq) & 1u) == 0u) return;
            const uint32_t ucnt = uint32_t(s_cnt[qq]);
            const uint32_t base = uint32_t(s_idx[qq]) & ~3u;
            const uint32_t e0   = base + 4u * j;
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
            *reinterpret_cast<int4*>(&s_sel_buf[qq * kSelWinW12 + 4u * j]) = val;
            if (j == 0u) s_wbase[qq] = int32_t(base);
        }
    };
    q4_lds_barrier();
    if (w == 0u) {  // lane = query 0..31
        const bool     q_act    = (lane < nrows);
        const int32_t  qp       = q_act ? s_qpos[lane] : -1;
        const bool     dense_ok = !q_act || (qp >= 0 && qp <= 2050 && s_cnt[lane] == qp + 1);
        const uint32_t any_bad  = static_cast<uint32_t>(__ballot(!dense_ok));
        int32_t        mq       = q_act ? qp : -1;
        mq                      = max(mq, __shfl_xor(mq, 1, 32));
        mq                      = max(mq, __shfl_xor(mq, 2, 32));
        mq                      = max(mq, __shfl_xor(mq, 4, 32));
        mq                      = max(mq, __shfl_xor(mq, 8, 32));
        mq                      = max(mq, __shfl_xor(mq, 16, 32));  // both strips
        if (lane == 0u) {
            s_dense    = (slot >= 0 && mq >= 0 && any_bad == 0u) ? 1u : 0u;
            s_max_qpos = static_cast<uint32_t>(mq >= 0 ? mq : 0);
        }
    }
    q4_lds_barrier();
    const bool     dense_block = q4_uniform_u32(s_dense) != 0u;
    const uint32_t dense_end   = q4_uniform_u32(s_max_qpos) + 1u;  // wave 0, dense blocks only
    if (!dense_block) {  // block-uniform: dense blocks never touch s_sel_buf / s_wbase
        refill(0xFFFFFFFFu);
        q4_lds_barrier();
    }

    const uint32_t     qr        = lane & 15u;
    const uint32_t     hh        = lane >> 4;
    const uint32_t     qi        = strip * 16u + qr;  // query row of this lane within the 32-token block
    const bool         pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t     pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t     pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ? 1u : 2u);
    const bool         q_in   = qi < nrows;
    const int32_t      pos_q  = q_in ? s_qpos[qi] : -1;
    const uint16_t*    qrow   = q + (uint64_t(t0 + (q_in ? qi : 0u)) * nq + hq) * kHd;
    const int32_t*     pt_row = page_table + (slot >= 0 ? uint64_t(uint32_t(slot)) * max_pages : 0ull);
    const uint16_t*    s_mk   = &s_mask[strip * kBK];  // this wave's strip of the per-key query masks

    v8f32 o_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float    m_run    = kNeg;  // dense blocks: natural-log units (W12); sparse blocks: log2 units
    float    l_part   = 0.0f;
    uint32_t dense_k0 = 0u;  // every wave: first key of the current / next dense tile (uniform register)
    uint4    vb[2];          // V^T staging registers (BF16)
    uint2    vq[2];          // V^T staging registers (FP8 / INT8 raw codes)
    float    vsc = 0.0f;     // FP8 / INT8 row scale of this thread's V row
#pragma unroll
    for (uint32_t qd = 0u; qd < 2u; ++qd) {
        vb[qd] = make_uint4(0u, 0u, 0u, 0u);
        vq[qd] = make_uint2(0u, 0u);
    }

    while (true) {
        if (w == 0u) {
            if (dense_block) {  // W15 verbatim: lane = key slot of the tile
                const uint32_t k0  = dense_k0;
                const uint32_t r   = (k0 < dense_end) ? min(kBK, dense_end - k0) : 0u;
                uint64_t       off = kNoRow;
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 / INT8 scale float index of the row
                if (pt_pow2 && ((k0 & pt_mask) + kBK <= page_tokens)) {
                    const uint32_t p_idx = k0 >> pt_shift;
                    if (r > 0u && p_idx < max_pages) {
                        int32_t pg = 0;
                        if (lane == 0u) pg = pt_row[p_idx];
                        const int32_t page = __shfl(pg, 0, 32);
                        if (lane < r) {
                            const uint32_t row = (k0 & pt_mask) + lane;
                            off                = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                            if constexpr (kKvMode != 0u) {
                                sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                            }
                        }
                    }
                } else if (lane < r) {
                    const uint32_t upos  = k0 + lane;
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                if (lane == 0u) s_nkeys = r;
            } else {  // lane = query 0..31 (both strips)
                const bool     q_act = (lane < nrows);
                const uint32_t ucnt  = q_act ? uint32_t(s_cnt[lane]) : 0u;
                const int32_t  qlim  = q_act ? s_qpos[lane] : -1;
                uint32_t       idx   = q_act ? uint32_t(s_idx[lane]) : 0u;
                int32_t        last  = q_act ? s_last[lane] : -1;
                const uint32_t wbase = q_act ? uint32_t(s_wbase[lane]) : 0u;
                const int32_t* wbuf  = &s_sel_buf[lane * kSelWinW12];
                const int32_t* tselq = sel + uint64_t(t0 + (q_act ? lane : 0u)) * sel_stride;
                auto sel_at = [&](uint32_t i) -> int32_t {
                    const uint32_t o = i - wbase;
                    return (o < kSelWinW12) ? wbuf[o] : tselq[i];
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
                    const uint32_t mask = static_cast<uint32_t>(__ballot(hit));  // 32 query bits (strip 1 = bits 16..31)
                    uint32_t       step = 1u;
                    if ((kmin & 3) == 0 && r + 4u <= kBK && kmin < 0x7FFFFFE0) {
                        // Largest aligned run first (32 -> 16 -> 8 -> 4); kmin / r are wave-uniform so the probe loop is too.
                        uint32_t cand = ((kmin & 31) == 0 && r == 0u) ? 32u
                                        : (((kmin & 15) == 0 && r + 16u <= kBK) ? 16u
                                                                                : (((kmin & 7) == 0 && r + 8u <= kBK) ? 8u : 4u));
                        while (true) {
                            const int32_t kend = kmin + int32_t(cand) - 1;
                            bool          ok;
                            if (hit) {
                                ok = (idx + cand - 1u < ucnt) && (kend <= qlim) && (sel_at(idx + cand - 1u) == kend);
                            } else {
                                ok = (uint32_t(nk) - uint32_t(kmin)) >= cand;
                            }
                            if (static_cast<uint32_t>(__ballot(!ok)) == 0u) {
                                step = cand;
                                break;
                            }
                            if (cand == 4u) break;
                            cand >>= 1;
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
                [[maybe_unused]] uint32_t sidx = 0u;  // FP8 / INT8 scale float index of the row
                if (lane < r && my_key >= 0) {
                    const uint32_t upos  = uint32_t(my_key);
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                s_kptr[lane] = off;
                if constexpr (kKvMode != 0u) s_sc[lane] = sidx;
                const uint32_t mk = lane < r ? my_mask : 0u;
                s_mask[lane]       = static_cast<uint16_t>(mk & 0xFFFFu);  // strip 0 (queries 0..15)
                s_mask[kBK + lane] = static_cast<uint16_t>(mk >> 16);      // strip 1 (queries 16..31)
                if (q_act) {
                    s_idx[lane]  = int32_t(idx);
                    s_last[lane] = last;
                }
                const bool     need = q_act && (idx - wbase > kSelWinW12 - kBK) && (wbase + kSelWinW12 < ucnt);
                const uint32_t rm   = static_cast<uint32_t>(__ballot(need));
                if (lane == 0u) {
                    s_nkeys       = r;
                    s_refill_mask = rm;
                }
            }
        }
        q4_lds_barrier();  // B0
        const uint32_t n_keys = q4_uniform_u32(s_nkeys);
        if (n_keys == 0u) break;

        stage_k_p20<kKvMode>(s_k, k_cache, k_scales, s_kptr, s_sc, w, lane);
        const uint32_t tile_k0 = dense_k0;
        if (dense_block) {
            dense_k0 += n_keys;
        } else {
            const uint32_t rm = q4_uniform_u32(s_refill_mask);
            if (rm != 0u) refill(rm);
        }
        q4_lds_barrier();  // B1

        v8f32 s0, s1;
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

        // V^T global loads of this tile (2 chunks per thread), consumed only after B2 (W15's overlap).
        vt_p20_load<kKvMode>(vb, vq, vsc, v_cache, v_scales, s_kptr, s_sc, tid);

        float mt = kNeg;
        if (dense_block) {  // W12 / W15 verbatim: natural-log scores (* 1 / 16)
            const int32_t dlim = pos_q - int32_t(tile_k0 + hh * 8u);
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                const bool v0 = int32_t(v) <= dlim;
                const bool v1 = int32_t(16u + v) <= dlim;
                s0[v]         = v0 ? s0[v] * 0.0625f : kNeg;
                s1[v]         = v1 ? s1[v] * 0.0625f : kNeg;
                mt            = fmaxf(mt, fmaxf(s0[v], s1[v]));
            }
        } else {  // W15: log2-domain scores, this wave's strip of the query masks
            const uint4    mk0    = *reinterpret_cast<const uint4*>(&s_mk[hh * 8u]);
            const uint4    mk1    = *reinterpret_cast<const uint4*>(&s_mk[16u + hh * 8u]);
            const uint32_t mw0[4] = {mk0.x, mk0.y, mk0.z, mk0.w};
            const uint32_t mw1[4] = {mk1.x, mk1.y, mk1.z, mk1.w};
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                const uint32_t m0 = (mw0[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
                const uint32_t m1 = (mw1[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
                const bool     v0 = q_in && (((m0 >> qr) & 1u) != 0u);
                const bool     v1 = q_in && (((m1 >> qr) & 1u) != 0u);
                s0[v]             = v0 ? s0[v] * kScoreLog2 : kNeg;
                s1[v]             = v1 ? s1[v] * kScoreLog2 : kNeg;
                mt                = fmaxf(mt, fmaxf(s0[v], s1[v]));
            }
        }
        mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
        const float m_new = fmaxf(m_run, mt);
        float       corr;
        float       psum = 0.0f;
        if (dense_block) {  // block-uniform: W12's expf softmax (natural-log units)
            corr = expf(m_run - m_new);
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                s0[v] = (s0[v] > kNegHalf) ? expf(s0[v] - m_new) : 0.0f;
                s1[v] = (s1[v] > kNegHalf) ? expf(s1[v] - m_new) : 0.0f;
                psum += s0[v] + s1[v];
            }
        } else {  // log2 units: v_exp_f32 directly
            corr = exp2f(m_run - m_new);
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                s0[v] = (s0[v] > kNegHalf) ? exp2f(s0[v] - m_new) : 0.0f;
                s1[v] = (s1[v] > kNegHalf) ? exp2f(s1[v] - m_new) : 0.0f;
                psum += s0[v] + s1[v];
            }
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
        q4_lds_barrier();  // B2: every wave is done reading the K tile (V^T aliases it) and s_mask

        vt_p20_store<kKvMode>(s_kv.vt, tid, vb, vq, vsc);
        q4_lds_barrier();  // B3

#pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint32_t d  = dt * 16u + qr;
            const uint32_t sw = (d >> 3) & 3u;
            const uint4    va = s_kv.vt[d][hh ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt]);
            const uint4 vbv   = s_kv.vt[d][(2u + hh) ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(vbv), u4_to_v8bf16(pb1), o_acc[dt]);
        }
    }

    if (!q_in) return;  // after the loop: every wave took part in every barrier
    const float    l    = l_part + __shfl_xor(l_part, 16, 32);
    const float    inv  = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint64_t base = (uint64_t(t0 + qi) * nq + hq) * kHd;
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
// ==== [P20-W3] end of k_gqa_sparse_wmma_grouped_p20 ========================================================================

// ---- [P17-W17] k_gqa_attn_wmma_w17: dense (Class F) GQA prefill, 0-bit-identical to k_gqa_attn_wmma<kKvMode> ----------------
// MAGNETO_Q4_GQA_W17 (default 1, ratio == 8 only: 8 waves = 8 query heads of one KV head; every other ratio keeps the legacy
// kernel). Same S^T / softmax / P V arithmetic and accumulation order as k_gqa_attn_wmma; only the staging / scheduling changes:
//   * V^T: the 16 B global loads of the next P V operand are issued BEFORE the softmax (vt_w15_load, registers) and written
//     with the swizzled 16 B shuffled stores of the grouped kernels (vt_w15_store) instead of 8 scalar ds_store_b16 per
//     thread into an unswizzled [256][40] tile, so the V latency hides behind the softmax and the O rescale.
//   * K: stage_k_grouped (4 independent 16 B loads per thread, all issued before the stores).
//   * one row-offset table (s_kptr; K and V share the paged layout) instead of two identical ones.
//   * masked softmax in place on s0 / s1 (no sv[16] / p[16]; max order-independent, psum order s0[0..7] then s1[0..7] as legacy).
//   * O rescale only when some lane's corr != 1 (x * 1.0f == x, so bit-identical).
//   * heaviest-first block order (causal work grows with the position).
// LDS 16,896 + 256 (+ 128 FP8 / INT8) B; barriers: 4 per tile, LDS-only (the K tile and V^T tile alias, as before).
template <uint32_t kKvMode>
__global__ __launch_bounds__(256) void k_gqa_attn_wmma_w17(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, uint32_t num_seqs,
    uint16_t* __restrict__ out, uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTileGrouped s_kv;
    __shared__ uint64_t      s_kptr[kBK];
    [[maybe_unused]] __shared__ uint32_t s_sc[kKvMode != 0u ? kBK : 1u];
    static_assert(sizeof(KVTileGrouped) + kBK * 8u + (kKvMode != 0u ? kBK : 1u) * 4u <= 21504u,
                  "W17 dense LDS must stay <= 21504 B (3 WGs / WGP)");

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;
    const uint32_t kvh   = blockIdx.y;
    const uint32_t ratio = nq / nkv;  // == 8 (host-checked)
    const uint32_t hq    = kvh * ratio + w;
    uint16_t* const s_k  = s_kv.k;

    // ---- chunk slot -> (t0, nrows), heaviest chunk first ----
    uint32_t total = 0u;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t b0 = cu_seqlens[s];
        const int32_t b1 = cu_seqlens[s + 1u];
        total += (b1 > b0) ? (uint32_t(b1 - b0) + kBQ - 1u) / kBQ : 0u;
    }
    if (blockIdx.x >= total) return;  // block-uniform
    const uint32_t blk = total - 1u - blockIdx.x;
    uint32_t t0 = 0u, nrows = 0u, first = 0u;
    bool     found = false;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  b0  = cu_seqlens[s];
        const int32_t  b1  = cu_seqlens[s + 1u];
        const uint32_t len = (b1 > b0) ? uint32_t(b1 - b0) : 0u;
        const uint32_t nch = (len + kBQ - 1u) / kBQ;
        if (blk < first + nch) {
            t0    = uint32_t(b0) + (blk - first) * kBQ;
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
    int32_t kmax = -1;
    if (slot >= 0) {
        for (uint32_t r = 0u; r < nrows; ++r) {
            if (tok_slot[t0 + r] == slot) kmax = max(kmax, tok_pos[t0 + r]);
        }
    }

    const uint32_t qr    = lane & 15u;
    const uint32_t hh    = lane >> 4;
    const bool     q_in  = qr < nrows;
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
    uint4 vb[kW15VtChunks];
    uint2 vq[kW15VtChunks];
    float vsc = 0.0f;
#pragma unroll
    for (uint32_t cq = 0u; cq < kW15VtChunks; ++cq) {
        vb[cq] = make_uint4(0u, 0u, 0u, 0u);
        vq[cq] = make_uint2(0u, 0u);
    }

    auto key_ptrs = [&](int32_t kb) {
        if (tid < kBK) {
            const int32_t key = kb + int32_t(tid);
            [[maybe_unused]] uint32_t sidx = 0u;
            const uint64_t off =
                (key <= kmax)
                    ? kv_off_t<kKvMode>(page_table, max_pages, slot, uint32_t(key), page_tokens, page_stride,
                                       scale_stride, nkv, kvh, sidx)
                    : kNoRow;
            s_kptr[tid] = off;  // K and V caches share the paged layout: same offset
            if constexpr (kKvMode != 0u) s_sc[tid] = sidx;
        }
    };

    // s_kptr / s_sc readers: stage_k_grouped (before B1) and vt_w15_load (before B2); the next tile's tables are written
    // after B2 and are visible after B3 / B4 (the next stage_k_grouped only runs after B4).
    if (kmax >= 0) key_ptrs(0);
    q4_lds_barrier();

    for (int32_t k0 = 0; k0 <= kmax; k0 += int32_t(kBK)) {
        stage_k_grouped<kKvMode>(s_k, k_cache, k_scales, s_kptr, s_sc, w, lane);
        q4_lds_barrier();  // B1

        v8f32 s0, s1;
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

        // V^T global loads of this tile: issued after the Q loads, consumed only after B2 (latency hidden by the softmax).
        vt_w15_load<kKvMode>(vb, vq, vsc, v_cache, v_scales, s_kptr, s_sc, tid);

        // ---- masked online softmax, in place on s0 / s1 (no sv[16] / p[16]); max is order-independent, psum keeps the
        // legacy order s0[0..7] then s1[0..7] ----
        float         mt   = kNeg;
        const int32_t dlim = pos_q - (k0 + int32_t(hh * 8u));
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            s0[v] = (int32_t(v) <= dlim) ? s0[v] * 0.0625f : kNeg;
            s1[v] = (int32_t(16u + v) <= dlim) ? s1[v] * 0.0625f : kNeg;
            mt    = fmaxf(mt, fmaxf(s0[v], s1[v]));
        }
        mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
        const float m_new = fmaxf(m_run, mt);
        const float corr  = expf(m_run - m_new);
        float       psum  = 0.0f;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            s0[v] = (s0[v] > kNegHalf) ? expf(s0[v] - m_new) : 0.0f;
            psum += s0[v];
        }
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            s1[v] = (s1[v] > kNegHalf) ? expf(s1[v] - m_new) : 0.0f;
            psum += s1[v];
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
        const uint4 pb0 = make_uint4(bf_pack2(s0[0], s0[1]), bf_pack2(s0[2], s0[3]), bf_pack2(s0[4], s0[5]), bf_pack2(s0[6], s0[7]));
        const uint4 pb1 = make_uint4(bf_pack2(s1[0], s1[1]), bf_pack2(s1[2], s1[3]), bf_pack2(s1[4], s1[5]), bf_pack2(s1[6], s1[7]));
        q4_lds_barrier();  // B2: every wave is done reading s_kv.k and the pointer tables

        vt_w15_store<kKvMode>(s_kv.vt, tid, vb, vq, vsc);
        if (k0 + int32_t(kBK) <= kmax) key_ptrs(k0 + int32_t(kBK));  // all readers of the tables are past B2
        q4_lds_barrier();  // B3: V^T complete, next tables visible

#pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint32_t d  = dt * 16u + qr;
            const uint32_t sw = (d >> 3) & 3u;
            const uint4    va = s_kv.vt[d][hh ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt]);
            const uint4 vbv   = s_kv.vt[d][(2u + hh) ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(vbv), u4_to_v8bf16(pb1), o_acc[dt]);
        }
        q4_lds_barrier();  // B4: V^T reads done before the next K stage (aliased)
    }

    // ---- epilogue: verbatim k_gqa_attn_wmma ----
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

// ---- [P16-W16] k_gqa_sparse_wmma_grouped_w16: sparse-only grouped QSA on kBK = 64 key tiles ---------------------------------
// MAGNETO_Q4_GQA_W16 (default 1 on the unpinned production dispatch; "0" = W15). BF16 WMMA + FP32 accumulation only (never FP8
// attention math; FP8 / INT8 KV codes are dequantized to BF16 on staging exactly like kv_load8). Same 16-token grouped key union,
// same page lookup and sel-list merge as W12 / W15, but 64 keys per tile (W15: 32): Q is reloaded once per 64 keys, and the
// per-tile barrier set B0..B3 is paid once per 64 keys.
//   * SINGLE LAUNCH: exact-dense groups (W12 / W15's dense_block test, verbatim: all rows pos <= 2050, sel_count == pos + 1) run in
//     this kernel too, on consecutive 64-key tiles [0 .. max_qpos] with W12's `* 0.0625f` + expf math (block-uniform branch), so
//     the exact-dense gate vs dense attention keeps its tolerance; they differ from W12 only by the 64-key online-softmax rescale.
//   * LDS (static): s_kv union = K tile [64][264] BF16 (33,792 B) | V^T tile [256][8] x 16 B (32,768 B, 3-bit XOR swizzle on the
//     8-key chunk); s_kptr / s_sc / s_mask (64 keys), s_sel_buf [16][128] (8 KiB), small tables: <= 48 KiB, 1 WG / CU (the VGPR
//     budget already allowed one 256-thread WG per SIMD pair).
//   * wave 0 merge: each lane owns slots lane and lane + 32 of the tile (my_key0 / my_key1); the per-key 16-bit query mask table
//     s_mask has 64 entries; the sel window is 128 entries with the refill threshold idx - wbase > 128 - 64 - 16.
//   * VGPR plan (no compiler available when written; the ISA dump must confirm PRIV = VSP = SSP = 0): o_acc 128 + s0..s3 32 +
//     the S^T loop's transients (unroll 2: <= 40) = ~200 peak; V is NOT held in registers across the softmax (it is loaded after
//     B2 straight into the aliased V^T tile in two passes of 4 x 16 B), and each score tile is packed to BF16 right after its
//     exp2f so the F32 scores die early.
//   * barriers (all outside lane- / wave-dependent branches): B0 merge tables, B1 K tile + sel window visible, B2 every wave done
//     reading s_k (V^T aliases it) and s_mask, B3 V^T visible. Hazards: s_kptr / s_sc / s_mask / s_nkeys / s_refill_mask are
//     rewritten by wave 0 only after it passed B3 of the previous tile (every wave has read them before B3); s_sel_buf is written
//     between B0 and B1 and read by wave 0 only at the next tile's top (after B1..B3); s_k (t + 1) vs s_vt reads (t): B0(t + 1).
constexpr uint32_t kBK16      = 64u;   // keys per W16 tile
constexpr uint32_t kSelWinW16 = 128u;  // per-query sel window (entries)
constexpr uint32_t kRefillW16 = kSelWinW16 - kBK16 - 16u;  // refill when idx - wbase > 48: one full tile + the step-16 probe fit
static_assert(kSelWinW16 % 4u == 0u && kBQ * (kSelWinW16 / 4u) == 2u * 256u, "W16 refill: two 16 B quads per thread");

union alignas(16) KVTileW16 {
    uint16_t k[kBK16 * kKStride];  // 33,792 B
    uint4    vt[kHd][8];           // 32,768 B: vt[d][k8 ^ ((d >> 3) & 7)] = keys 8 k8 .. 8 k8 + 7 of dim d (2 keys / 32-bit pair)
};
static_assert(sizeof(KVTileW16) == kBK16 * kKStride * 2u && sizeof(KVTileW16) >= kHd * 8u * 16u, "KVTileW16 = max(K, V^T)");

std::atomic<int>      g_gqa_wmma_w16_override{-1};
std::atomic<uint64_t> g_gqa_w16_launches{0};

// MAGNETO_Q4_GQA_W16 env value (opt-in default 0; "1" enables; flipped after -520..-613 tok/s prefill regression in P16 Slot C14). Read once and cached (HipGraph-invariant).
bool gqa_w16_env_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GQA_W16");
        return e != nullptr && std::string_view(e) == "1";
    }();
    return enabled;
}

// K tile rows 0..63 (row r = it * 8 + w, 16 B column = lane): 1-at-a-time across all kKvMode so VGPRs stay <= 256.
template <uint32_t kKvMode>
__device__ __forceinline__ void stage_k_w16(uint16_t* s_k, const uint8_t* __restrict__ k_cache,
                                            [[maybe_unused]] const float* __restrict__ k_scales,
                                            const uint64_t* s_kptr, [[maybe_unused]] const uint32_t* s_sc, uint32_t w,
                                            uint32_t lane) {
#pragma unroll 1
    for (uint32_t it = 0u; it < 8u; ++it) {
        const uint32_t r   = it * 8u + w;
        const uint64_t off = s_kptr[r];
        const uint4    ku  = (off != kNoRow) ? kv_load8<kKvMode>(k_cache, off, lane, k_scales, sc_at<kKvMode>(s_sc, r))
                                             : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_k[r * kKStride + lane * 8u]) = ku;
    }
}

// V^T tile [256 dims][64 keys]: thread = key r = tid >> 2 (0..63), lc = tid & 3; 8-dim chunks c = 4 i + lc (i = 0..7):
// 1-at-a-time over 8 passes across all kKvMode so VGPRs stay < 256 (0 spills).
template <uint32_t kKvMode>
__device__ __forceinline__ void stage_vt_w16(uint4 (*s_vt)[8], const uint8_t* __restrict__ v_cache,
                                             [[maybe_unused]] const float* __restrict__ v_scales,
                                             const uint64_t* s_kptr, [[maybe_unused]] const uint32_t* s_sc,
                                             uint32_t tid) {
    const uint32_t r          = tid >> 2;
    const uint32_t lc         = tid & 3u;
    const bool     r_odd      = (r & 1u) != 0u;
    const uint32_t k8         = r >> 3;
    const uint32_t pair_in_k8 = (r >> 1) & 3u;
    const uint32_t d_off      = r_odd ? 4u : 0u;
    const uint64_t off        = s_kptr[r];
#pragma unroll 1
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t c = i * 4u + lc;
        const uint4    u = (off != kNoRow) ? kv_load8<kKvMode>(v_cache, off, c, v_scales, sc_at<kKvMode>(s_sc, r))
                                           : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t k8_phys = k8 ^ (c & 7u);
        const uint32_t s0      = r_odd ? u.z : u.x;
        const uint32_t s1      = r_odd ? u.w : u.y;
        const uint32_t send0   = r_odd ? u.x : u.z;
        const uint32_t send1   = r_odd ? u.y : u.w;
        const uint32_t recv0   = __shfl_xor(send0, 4, 32);
        const uint32_t recv1   = __shfl_xor(send1, 4, 32);
        const uint32_t e0      = r_odd ? recv0 : s0;
        const uint32_t o0      = r_odd ? s0 : recv0;
        const uint32_t e1      = r_odd ? recv1 : s1;
        const uint32_t o1      = r_odd ? s1 : recv1;
        const uint32_t d_base  = c * 8u + d_off;
        reinterpret_cast<uint32_t*>(&s_vt[d_base + 0u][k8_phys])[pair_in_k8] = (e0 & 0xFFFFu) | (o0 << 16);
        reinterpret_cast<uint32_t*>(&s_vt[d_base + 1u][k8_phys])[pair_in_k8] = (e0 >> 16) | (o0 & 0xFFFF0000u);
        reinterpret_cast<uint32_t*>(&s_vt[d_base + 2u][k8_phys])[pair_in_k8] = (e1 & 0xFFFFu) | (o1 << 16);
        reinterpret_cast<uint32_t*>(&s_vt[d_base + 3u][k8_phys])[pair_in_k8] = (e1 >> 16) | (o1 & 0xFFFF0000u);
    }
}

template <uint32_t kKvMode>
__global__ __launch_bounds__(256) void k_gqa_sparse_wmma_grouped_w16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ KVTileW16 s_kv;
    __shared__ uint64_t  s_kptr[kBK16];
    [[maybe_unused]] __shared__ uint32_t s_sc[kKvMode != 0u ? kBK16 : 1u];  // FP8 / INT8 only: per-slot scale index
    __shared__ __attribute__((aligned(16))) int32_t  s_sel_buf[kBQ * kSelWinW16];
    __shared__ __attribute__((aligned(16))) uint16_t s_mask[kBK16];
    __shared__ int32_t  s_idx[kBQ];
    __shared__ int32_t  s_last[kBQ];
    __shared__ int32_t  s_cnt[kBQ];
    __shared__ int32_t  s_qpos[kBQ];
    __shared__ int32_t  s_wbase[kBQ];
    __shared__ uint32_t s_nkeys;
    __shared__ uint32_t s_refill_mask;
    __shared__ uint32_t s_dense;
    __shared__ uint32_t s_max_qpos;
    __shared__ __attribute__((aligned(16))) uint4 s_pb_w16[8][4][32];  // 16,384 B: frees pb/score VGPRs across B2/vt/B3
    static_assert(sizeof(KVTileW16) + sizeof(s_pb_w16) + kBK16 * 8u + (kKvMode != 0u ? kBK16 : 1u) * 4u +
                          kBQ * kSelWinW16 * 4u + kBK16 * 2u + 5u * kBQ * 4u + 4u * 4u <= 65536u,
                  "W16 static LDS must stay <= 64 KiB");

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
    // Coalesced refill of the 128-entry windows of the queries in `rmask`: 512 quads = 2 per thread.
    auto refill = [&](uint32_t rmask) {
        constexpr uint32_t kQuads = kSelWinW16 / 4u;
#pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t item = tid + pass * 256u;
            const uint32_t qq   = item / kQuads;
            const uint32_t j    = item % kQuads;
            if (((rmask >> qq) & 1u) == 0u) continue;
            const uint32_t ucnt = uint32_t(s_cnt[qq]);
            const uint32_t base = uint32_t(s_idx[qq]) & ~3u;
            const uint32_t e0   = base + 4u * j;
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
            *reinterpret_cast<int4*>(&s_sel_buf[qq * kSelWinW16 + 4u * j]) = val;
            if (j == 0u) s_wbase[qq] = int32_t(base);
        }
    };
    q4_lds_barrier();
    if (w == 0u) {  // W12 / W15's exact-dense test, verbatim (s_max_qpos is not needed here)
        const bool     q_act    = (lane < nrows);
        const int32_t  qp       = q_act ? s_qpos[lane] : -1;
        const bool     dense_ok = !q_act || (qp >= 0 && qp <= 2050 && s_cnt[lane] == qp + 1);
        const uint32_t any_bad  = static_cast<uint32_t>(__ballot(!dense_ok));
        int32_t        mq       = q_act ? qp : -1;
        mq                      = max(mq, __shfl_xor(mq, 1, 32));
        mq                      = max(mq, __shfl_xor(mq, 2, 32));
        mq                      = max(mq, __shfl_xor(mq, 4, 32));
        mq                      = max(mq, __shfl_xor(mq, 8, 32));
        if (lane == 0u) {
            s_dense    = (slot >= 0 && mq >= 0 && any_bad == 0u) ? 1u : 0u;
            s_max_qpos = static_cast<uint32_t>(mq >= 0 ? mq : 0);
        }
    }
    q4_lds_barrier();
    const bool     dense_block = q4_uniform_u32(s_dense) != 0u;
    const uint32_t dense_end   = q4_uniform_u32(s_max_qpos) + 1u;  // dense blocks only
    if (!dense_block) {  // block-uniform: dense blocks never touch s_sel_buf / s_wbase
        refill(0xFFFFu);
        q4_lds_barrier();
    }

    const uint32_t     qr        = lane & 15u;
    const uint32_t     hh        = lane >> 4;
    const bool         pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t     pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t     pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ? 1u : 2u);
    const bool         q_in   = qr < nrows;
    const int32_t      pos_q  = q_in ? s_qpos[qr] : -1;
    const uint16_t*    qrow   = q + (uint64_t(t0 + (q_in ? qr : 0u)) * nq + hq) * kHd;
    const int32_t*     pt_row = page_table + (slot >= 0 ? uint64_t(uint32_t(slot)) * max_pages : 0ull);

    v8f32 o_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float    m_run    = kNeg;  // dense blocks: natural-log units (W12 math); sparse blocks: log2 units
    float    l_part   = 0.0f;
    uint32_t dense_k0 = 0u;    // first key of the current dense tile (uniform register)

    while (true) {
        if (w == 0u && dense_block) {
            // Consecutive keys k0 .. k0 + r - 1 (causal bound dense_end): lane owns slots lane and lane + 32.
            const uint32_t k0 = dense_k0;
            const uint32_t r  = (k0 < dense_end) ? min(kBK16, dense_end - k0) : 0u;
            uint64_t       off0 = kNoRow, off1 = kNoRow;
            [[maybe_unused]] uint32_t sidx0 = 0u, sidx1 = 0u;
            auto dense_off = [&](uint32_t slot_i, uint64_t& off, [[maybe_unused]] uint32_t& sidx) {
                if (slot_i < r) {
                    const uint32_t upos  = k0 + slot_i;
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
            };
            dense_off(lane, off0, sidx0);
            dense_off(lane + 32u, off1, sidx1);
            s_kptr[lane]       = off0;
            s_kptr[lane + 32u] = off1;
            if constexpr (kKvMode != 0u) {
                s_sc[lane]       = sidx0;
                s_sc[lane + 32u] = sidx1;
            }
            if (lane == 0u) s_nkeys = r;
        } else if (w == 0u) {
            const bool     q_act = (lane < nrows);
            const uint32_t ucnt  = q_act ? uint32_t(s_cnt[lane]) : 0u;
            const int32_t  qlim  = q_act ? s_qpos[lane] : -1;
            uint32_t       idx   = q_act ? uint32_t(s_idx[lane]) : 0u;
            int32_t        last  = q_act ? s_last[lane] : -1;
            const uint32_t wbase = q_act ? uint32_t(s_wbase[lane]) : 0u;
            const int32_t* wbuf  = &s_sel_buf[(lane & 15u) * kSelWinW16];
            const int32_t* tselq = sel + uint64_t(t0 + (q_act ? lane : 0u)) * sel_stride;
            auto sel_at = [&](uint32_t i) -> int32_t {
                const uint32_t o = i - wbase;
                return (o < kSelWinW16) ? wbuf[o] : tselq[i];
            };
            auto scan = [&]() -> int32_t {
                while (idx < ucnt) {
                    const int32_t v = sel_at(idx);
                    if (v > last && v < 0x7FFFFFFF) return v;
                    ++idx;
                }
                return 0x7FFFFFFF;
            };
            int32_t  nk       = scan();
            int32_t  my_key0  = -1, my_key1 = -1;  // tile slots lane / lane + 32
            uint32_t my_mask0 = 0u, my_mask1 = 0u;
            uint32_t r        = 0u;
            while (r < kBK16) {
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
                if ((kmin & 3) == 0 && r + 4u <= kBK16 && kmin < 0x7FFFFFF0) {
                    uint32_t cand = ((kmin & 15) == 0 && r + 16u <= kBK16) ? 16u
                                    : (((kmin & 7) == 0 && r + 8u <= kBK16) ? 8u : 4u);
                    while (true) {
                        const int32_t kend = kmin + int32_t(cand) - 1;
                        bool          ok;
                        if (hit) {
                            ok = (idx + cand - 1u < ucnt) && (kend <= qlim) && (sel_at(idx + cand - 1u) == kend);
                        } else {
                            ok = (uint32_t(nk) - uint32_t(kmin)) >= cand;
                        }
                        if (static_cast<uint32_t>(__ballot(!ok)) == 0u) {
                            step = cand;
                            break;
                        }
                        if (cand == 4u) break;
                        cand >>= 1;
                    }
                }
                if (lane - r < step) {  // unsigned: false for r > lane
                    my_key0  = kmin + int32_t(lane - r);
                    my_mask0 = mask;
                }
                if (lane + 32u - r < step) {  // r < 64 here; false for r > lane + 32
                    my_key1  = kmin + int32_t(lane + 32u - r);
                    my_mask1 = mask;
                }
                r += step;
                if (hit) {
                    last = kmin + int32_t(step) - 1;
                    idx += step;
                    nk = (r < kBK16) ? scan() : 0x7FFFFFFF;
                }
            }
            auto row_off = [&](bool act, int32_t key, [[maybe_unused]] uint32_t& sidx) -> uint64_t {
                uint64_t off = kNoRow;
                if (act && key >= 0) {
                    const uint32_t upos  = uint32_t(key);
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                return off;
            };
            [[maybe_unused]] uint32_t sidx0 = 0u, sidx1 = 0u;  // FP8 / INT8 scale float index of the rows
            const uint64_t off0 = row_off(lane < r, my_key0, sidx0);
            const uint64_t off1 = row_off(lane + 32u < r, my_key1, sidx1);
            s_kptr[lane]        = off0;
            s_kptr[lane + 32u]  = off1;
            if constexpr (kKvMode != 0u) {
                s_sc[lane]       = sidx0;
                s_sc[lane + 32u] = sidx1;
            }
            s_mask[lane]       = static_cast<uint16_t>(lane < r ? my_mask0 : 0u);
            s_mask[lane + 32u] = static_cast<uint16_t>(lane + 32u < r ? my_mask1 : 0u);
            if (q_act) {
                s_idx[lane]  = int32_t(idx);
                s_last[lane] = last;
            }
            const bool     need = q_act && (idx - wbase > kRefillW16) && (wbase + kSelWinW16 < ucnt);
            const uint32_t rm   = static_cast<uint32_t>(__ballot(need)) & 0xFFFFu;
            if (lane == 0u) {
                s_nkeys       = r;
                s_refill_mask = rm;
            }
        }
        q4_lds_barrier();  // B0
        const uint32_t n_keys = q4_uniform_u32(s_nkeys);
        if (n_keys == 0u) break;

        stage_k_w16<kKvMode>(s_k, k_cache, k_scales, s_kptr, s_sc, w, lane);
        const uint32_t tile_k0 = dense_k0;
        if (dense_block) {
            dense_k0 += n_keys;
        } else {
            const uint32_t rm = q4_uniform_u32(s_refill_mask);
            if (rm != 0u) refill(rm);
        }
        q4_lds_barrier();  // B1

        v8f32 sacc[4];
#pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) sacc[sub][v] = 0.0f;
        }
#pragma unroll 1
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            const uint4 qu = q_in ? *reinterpret_cast<const uint4*>(qrow + ks * 16u + hh * 8u)
                                  : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint4 ka = *reinterpret_cast<const uint4*>(&s_k[(sub * 16u + qr) * kKStride + ks * 16u + hh * 8u]);
                sacc[sub]      = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(qu), sacc[sub]);
            }
        }

        // log2-domain scores s * (1 / 16) * log2(e); key slot (16 sub + 8 hh + v) is valid for query qr iff bit qr of its mask.
        float mt = kNeg;
        if (dense_block) {
            // W12's natural-log scores (* 1 / 16): key (tile_k0 + 16 sub + 8 hh + v) is causal iff <= pos_q.
            const int32_t dlim = pos_q - int32_t(tile_k0 + hh * 8u);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    const bool ok = int32_t(sub * 16u + v) <= dlim;
                    sacc[sub][v]  = ok ? sacc[sub][v] * 0.0625f : kNeg;
                    mt            = fmaxf(mt, sacc[sub][v]);
                }
            }
        } else {
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint4    mk     = *reinterpret_cast<const uint4*>(&s_mask[sub * 16u + hh * 8u]);
                const uint32_t mwd[4] = {mk.x, mk.y, mk.z, mk.w};
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    const uint32_t m  = (mwd[v >> 1] >> ((v & 1u) * 16u)) & 0xFFFFu;
                    const bool     ok = q_in && (((m >> qr) & 1u) != 0u);
                    sacc[sub][v]      = ok ? sacc[sub][v] * kScoreLog2 : kNeg;
                    mt                = fmaxf(mt, sacc[sub][v]);
                }
            }
        }
        mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
        const float m_new = fmaxf(m_run, mt);
        const float corr  = dense_block ? expf(m_run - m_new) : exp2f(m_run - m_new);
        float       psum  = 0.0f;
#pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
#pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                const float sv = sacc[sub][v];
                sacc[sub][v]   = (sv > kNegHalf) ? (dense_block ? expf(sv - m_new) : exp2f(sv - m_new)) : 0.0f;
                psum += sacc[sub][v];
            }
            s_pb_w16[w][sub][lane] = make_uint4(bf_pack2(sacc[sub][0], sacc[sub][1]), bf_pack2(sacc[sub][2], sacc[sub][3]),
                                                bf_pack2(sacc[sub][4], sacc[sub][5]), bf_pack2(sacc[sub][6], sacc[sub][7]));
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
        q4_lds_barrier();  // B2: every wave is done reading the K tile and s_mask (V^T aliases the K tile)

        stage_vt_w16<kKvMode>(s_kv.vt, v_cache, v_scales, s_kptr, s_sc, tid);
        q4_lds_barrier();  // B3

#pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint4 pbs = s_pb_w16[w][sub][lane];
#pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
                const uint32_t d  = dt * 16u + qr;
                const uint32_t sw = (d >> 3) & 7u;
                const uint4    va = s_kv.vt[d][(2u * sub + hh) ^ sw];
                o_acc[dt]         = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pbs), o_acc[dt]);
            }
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

// ---- [P16-W14] k_gqa_sparse_wmma_qpack_w14: 2-token x 8-head (16 M-row) Q-packed grouped sparse QSA ----------------------
// MAGNETO_Q4_GQA_QPACK_W14 (default 1 for unpinned default dispatch with T > 64; "0" = W12 handles every block). Why: with kBQ = 16 tokens per block the union of
// 16 top-2048 key lists is ~3x one list's size (~6,000-7,500 keys) and o_acc[16] (128 VGPRs) is held while Q is reloaded
// from HBM per tile. Here ONE block = 2 consecutive tokens (t0, t0 + 1) of one sequence x the 8 Q heads of one KV head:
// M-row r = token (r >> 3), Q head kvh * 8 + (r & 7); the key set is the union of just 2 sorted lists (<= 2x work).
//   * Exact dense / sparse split: the enclosing 16-token aligned group (g0 = b0 + ((t0 - b0) & ~15)) is re-tested with
//     EXACTLY W12's dense_block condition; dense groups return here and are computed by k_gqa_sparse_wmma_grouped_w12
//     <0u, true> (0-bit-identical to W12), every other group by this kernel, so each token is written exactly once.
//   * 128 threads = 4 waves D-split: wave w owns D dims [64 w, 64 w + 64): Q_w[16, 64] stays in 16 VGPRs for the whole KV
//     loop (no Q reloads), o_acc[4] = 32 VGPRs. S^T partials of the 4 waves go to s_part[w][row][key] (FP32), and each
//     row's S is summed in the fixed order ((p0 + p1) + p2) + p3 (deterministic).
//   * Per tile barriers: B0 (merge tables), B1 (K visible), B2 (s_part visible, every wave done reading s_kv.k), B3 (V^T
//     + P visible). V^T aliases s_kv.k so V is staged in the SAME interval as the softmax (no 5th barrier).
//   * Wave 0 merges the 2 sorted sel lists (W12's step-16/8/4 fast-forward) with all merge state (idx / last / window
//     base) in registers of lanes 0..1; the 64-entry windows are only touched by wave 0, so refills need no barrier.
//   * BF16 WMMA + FP32 accumulation only; same `* 0.0625f` scores, expf online softmax, BF16-rounded P, sigmoid(gate).
// Static LDS ~28.4 KB (<= 32 KiB: 2 WGs / CU).
constexpr uint32_t kSelWinW14     = 64u;  // sel window entries per token (16 quads = one per lane of a 16-lane half-wave)
constexpr uint32_t kPartStrideW14 = 36u;  // floats per s_part row (144 B: 16 B aligned, staggers the b128 stores)
constexpr uint32_t kPStrideW14    = 40u;  // bf16 per s_p row (80 B: 16 B aligned)
static_assert(kSelWinW14 % 4u == 0u && kSelWinW14 >= kBK + 16u && 2u * (kSelWinW14 / 4u) == 32u,
              "W14 refill: one 16 B quad per lane of wave 0; window covers one full tile + the step-16 probe");

std::atomic<int>      g_gqa_wmma_qpack_w14_override{-1};
std::atomic<uint64_t> g_gqa_qpack_w14_launches{0};

// MAGNETO_Q4_GQA_QPACK_W14 (default 0, opt-in; "1" enables). Read once and cached; the test override (>= 0) wins. The default
// auto-activation is additionally gated in gqa_sparse_wmma_run_t / launch_7b (unpinned default dispatch, T > 64).
bool q4_gqa_qpack_w14_enabled() noexcept {
    const int ov = g_gqa_wmma_qpack_w14_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GQA_QPACK_W14");
        return (e != nullptr && std::string_view(e) == "1");
    }();
    return enabled;
}

// Wavefront-scope release / acquire fence: orders one wave's LDS stores (written by some lanes) before its later LDS
// loads (read by other lanes) when no workgroup barrier sits in between.
__device__ __forceinline__ void q4_wave_fence() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#endif
}

// K rows [32][256] for a 128-thread block: wave w loads rows it * 4 + w (8 coalesced 512 B rows per wave, 2 x 4 loads in
// flight). kNoRow -> zero row.
template <uint32_t kKvMode>
__device__ __forceinline__ void stage_k_grouped_128(uint16_t* s_k, const uint8_t* __restrict__ k_cache,
                                                    [[maybe_unused]] const float* __restrict__ k_scales,
                                                    const uint64_t* s_kptr, [[maybe_unused]] const uint32_t* s_sc,
                                                    uint32_t w, uint32_t lane) {
#pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
        uint4 ku[4];
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t r   = (half * 4u + it) * 4u + w;
            const uint64_t off = s_kptr[r];
            ku[it] = (off != kNoRow) ? kv_load8<kKvMode>(k_cache, off, lane, k_scales, sc_at<kKvMode>(s_sc, r))
                                     : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t r = (half * 4u + it) * 4u + w;
            *reinterpret_cast<uint4*>(&s_k[r * kKStride + lane * 8u]) = ku[it];
        }
    }
}

__global__ __launch_bounds__(128) void k_gqa_sparse_wmma_qpack_w14(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv) {
    __shared__ KVTileGrouped s_kv;                                                    // 16,896 B (K / V^T union)
    __shared__ __attribute__((aligned(16))) float    s_part[4][kBQ * kPartStrideW14]; // 9,216 B
    __shared__ __attribute__((aligned(16))) uint16_t s_p[kBQ * kPStrideW14];          // 1,280 B (BF16 P[row][key])
    __shared__ float    s_corr[kBQ];
    __shared__ float    s_lpart[kBQ];
    __shared__ uint64_t s_kptr[kBK];
    __shared__ __attribute__((aligned(16))) int32_t s_sel_buf[2u * kSelWinW14];
    __shared__ uint8_t  s_mask[kBK];  // bit i = token i of the pair has this key in its list
    __shared__ uint32_t s_nkeys;
    static_assert(sizeof(KVTileGrouped) + sizeof(s_part) + sizeof(s_p) + sizeof(s_corr) + sizeof(s_lpart) +
                          sizeof(s_kptr) + sizeof(s_sel_buf) + sizeof(s_mask) + 16u <= 32768u,
                  "W14 static LDS must stay <= 32 KiB (2 WGs / CU)");

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;  // 0..3
    const uint32_t kvh  = blockIdx.y;

    // ---- block -> (sequence, token pair): pairs are 2-aligned from b0, so a pair never straddles a 16-token group ----
    uint32_t t0 = 0u, ntok = 0u, g0 = 0u, gn = 0u, first = 0u;
    bool     found = false;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  b0  = cu_seqlens[s];
        const int32_t  b1  = cu_seqlens[s + 1u];
        const uint32_t len = (b1 > b0) ? uint32_t(b1 - b0) : 0u;
        const uint32_t np  = (len + 1u) >> 1;
        if (blockIdx.x < first + np) {
            const uint32_t off = (blockIdx.x - first) * 2u;
            t0    = uint32_t(b0) + off;
            ntok  = min(2u, uint32_t(b1) - t0);
            g0    = uint32_t(b0) + (off & ~15u);  // W12's 16-token group containing t0
            gn    = min(16u, uint32_t(b1) - g0);
            found = true;
            break;
        }
        first += np;
    }
    if (!found) return;  // stall-padding blocks

    // ---- the enclosing group's slot / dense_block: EXACTLY W12's logic (every wave redundantly; no LDS, no barrier) ----
    const bool    in_g = lane < gn;
    int32_t       gsl = -1, gtp = -1, gsc = 0;
    if (in_g) {
        gsl = tok_slot[g0 + lane];
        gtp = tok_pos[g0 + lane];
        gsc = sel_count[g0 + lane];
    }
    const uint32_t vmask   = static_cast<uint32_t>(__ballot(in_g && gsl >= 0 && gtp >= 0));
    const int32_t  sl_pick = __shfl(gsl, static_cast<int>(vmask != 0u ? __builtin_ctz(vmask) : 0), 32);
    const int32_t  slot    = (vmask != 0u) ? sl_pick : -1;  // first row with slot >= 0 && pos >= 0 (as W12)
    const bool     ok_g    = in_g && slot >= 0 && gsl == slot && gtp >= 0;
    const int32_t  cnt_g   = ok_g ? max(0, gsc) : 0;
    const int32_t  qp_g    = ok_g ? gtp : -1;
    const bool     dense_ok = !in_g || (qp_g >= 0 && qp_g <= 2050 && cnt_g == qp_g + 1);
    const uint32_t any_bad = static_cast<uint32_t>(__ballot(!dense_ok));
    const uint32_t any_pos = static_cast<uint32_t>(__ballot(in_g && qp_g >= 0));
    if (slot >= 0 && any_pos != 0u && any_bad == 0u) return;  // dense group: owned by w12<0u, true> (block-uniform)

    // This pair's per-token list length / position (lane i = token t0 + i, i = 0..1; other lanes inert).
    const uint32_t tokoff = t0 - g0;
    const uint32_t src    = min(tokoff + (lane & 1u), 31u);
    const int32_t  cnt_l  = __shfl(cnt_g, static_cast<int>(src), 32);
    const int32_t  qp_l   = __shfl(qp_g, static_cast<int>(src), 32);
    const bool     q_act  = lane < ntok;
    const uint32_t ucnt   = q_act ? uint32_t(cnt_l) : 0u;
    const int32_t  qlim   = q_act ? qp_l : -1;

    const uint32_t     qr        = lane & 15u;
    const uint32_t     hh        = lane >> 4;
    const bool         pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t     pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t     pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * 2u;
    const int32_t*     pt_row    = page_table + (slot >= 0 ? uint64_t(uint32_t(slot)) * max_pages : 0ull);

    // ---- Q_w[16, 64] -> registers ONCE: lane (qr, hh) = M-row qr (token qr >> 3, head kvh * 8 + (qr & 7)) ----
    const uint32_t trow = qr >> 3;
    const bool     q_in = trow < ntok;
    const uint32_t hq   = kvh * 8u + (qr & 7u);
    uint4          qf[4];
    {
        const uint16_t* qrow = q + (uint64_t(t0 + (q_in ? trow : 0u)) * nq + hq) * kHd + w * 64u + hh * 8u;
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            qf[ks] = q_in ? *reinterpret_cast<const uint4*>(qrow + ks * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    v8f32 o_acc[4];
#pragma unroll
    for (uint32_t dt = 0u; dt < 4u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    // Softmax state of the 4 rows this wave owns (rows 4 w .. 4 w + 3, all of token w >> 1): wave-uniform values.
    float m_run[4], l_run[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        m_run[j] = kNeg;
        l_run[j] = 0.0f;
    }
    if (lane == 0u) {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) s_lpart[w * 4u + j] = 0.0f;  // published by the first B0
    }

    // ---- wave-0 merge state (lanes 0..1) and the 64-entry sel windows (wave 0 only: no barrier needed) ----
    const bool     sel_vec = ((reinterpret_cast<uintptr_t>(sel) & 15u) == 0u) && ((sel_stride & 3u) == 0u);
    uint32_t       idx     = 0u;
    int32_t        last    = -1;
    uint32_t       wbase   = 0u;
    const int32_t* wbuf    = &s_sel_buf[(lane & 1u) * kSelWinW14];
    const int32_t* tselq   = sel + uint64_t(t0 + (q_act ? lane : 0u)) * sel_stride;
    // Wave 0, all 32 lanes converged: lane = (token qq = lane >> 4, quad j = lane & 15) refills token qq's window
    // (base = idx & ~3) when need_q (read from lane qq) is set. Every shuffle is issued before the divergent branch.
    auto fill_window = [&](bool need_q) {
        const uint32_t qq = lane >> 4;
        const uint32_t j  = lane & 15u;
        const bool     nd = __shfl(need_q ? 1 : 0, static_cast<int>(qq), 32) != 0;
        const uint32_t u  = static_cast<uint32_t>(__shfl(static_cast<int>(ucnt), static_cast<int>(qq), 32));
        const uint32_t i  = static_cast<uint32_t>(__shfl(static_cast<int>(idx), static_cast<int>(qq), 32));
        if (nd) {
            const uint32_t base = i & ~3u;
            const uint32_t e0   = base + 4u * j;
            int4           val  = make_int4(0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF);
            if (e0 < u) {
                const int32_t* row = sel + uint64_t(t0 + qq) * sel_stride;
                if (sel_vec && e0 + 4u <= u) {
                    val = *reinterpret_cast<const int4*>(row + e0);
                } else {
                    val.x = row[e0];
                    if (e0 + 1u < u) val.y = row[e0 + 1u];
                    if (e0 + 2u < u) val.z = row[e0 + 2u];
                    if (e0 + 3u < u) val.w = row[e0 + 3u];
                }
            }
            *reinterpret_cast<int4*>(&s_sel_buf[qq * kSelWinW14 + 4u * j]) = val;
        }
        if (need_q) wbase = idx & ~3u;
    };
    auto sel_at = [&](uint32_t i) -> int32_t {
        const uint32_t o = i - wbase;
        return (o < kSelWinW14) ? wbuf[o] : tselq[i];
    };
    // Same filter as W12: `v > last` (last starts at -1) skips -1 / negative sentinels and duplicate / non-ascending
    // entries, `v < 0x7FFFFFFF` skips the window padding, so a dirty list yields exactly W12's key sequence.
    auto scan = [&]() -> int32_t {
        while (idx < ucnt) {
            const int32_t v = sel_at(idx);
            if (v > last && v < 0x7FFFFFFF) return v;
            ++idx;
        }
        return 0x7FFFFFFF;
    };
    if (w == 0u) {
        fill_window(q_act);
        q4_wave_fence();  // the window quads written by other lanes must be visible to the first scan()
    }

    while (true) {
        if (w == 0u) {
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
                const uint32_t mask = static_cast<uint32_t>(__ballot(hit)) & 0x3u;
                uint32_t       step = 1u;
                if ((kmin & 3) == 0 && r + 4u <= kBK && kmin < 0x7FFFFFF0) {
                    // Largest aligned run first (16 -> 8 -> 4); kmin / r are wave-uniform so the probe loop is too.
                    uint32_t cand = ((kmin & 15) == 0 && r + 16u <= kBK) ? 16u
                                    : (((kmin & 7) == 0 && r + 8u <= kBK) ? 8u : 4u);
                    while (true) {
                        const int32_t kend = kmin + int32_t(cand) - 1;
                        bool          ok;
                        if (hit) {
                            ok = (idx + cand - 1u < ucnt) && (kend <= qlim) && (sel_at(idx + cand - 1u) == kend);
                        } else {
                            ok = (uint32_t(nk) - uint32_t(kmin)) >= cand;
                        }
                        if (static_cast<uint32_t>(__ballot(!ok)) == 0u) {
                            step = cand;
                            break;
                        }
                        if (cand == 4u) break;
                        cand >>= 1;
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
                const uint32_t upos  = uint32_t(my_key);
                const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                if (p_idx < max_pages) {
                    const int32_t  page = pt_row[p_idx];
                    const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                    off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                }
            }
            s_kptr[lane] = off;
            s_mask[lane] = static_cast<uint8_t>(lane < r ? my_mask : 0u);
            // Lazy refill (wave 0 only; the next merge is after B3, in program order): tokens whose window has < kBK
            // unread entries left AND more entries beyond it.
            const bool need = q_act && (idx - wbase > kSelWinW14 - kBK) && (wbase + kSelWinW14 < ucnt);
            if (__any(need)) fill_window(need);
            if (lane == 0u) s_nkeys = r;
        }
        q4_lds_barrier();  // B0
        const uint32_t n_keys = q4_uniform_u32(s_nkeys);
        if (n_keys == 0u) break;

        stage_k_grouped_128<0u>(s_kv.k, k_cache, nullptr, s_kptr, nullptr, w, lane);
        q4_lds_barrier();  // B1: K tile visible

        // ---- S^T partial over this wave's 64 D dims: S^T[key, row] = K[key, d] . Q[row, d] ----
        v8f32 s0, s1;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) { s0[v] = 0.0f; s1[v] = 0.0f; }
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint4 ka = *reinterpret_cast<const uint4*>(&s_kv.k[qr * kKStride + w * 64u + ks * 16u + hh * 8u]);
            const uint4 kb = *reinterpret_cast<const uint4*>(&s_kv.k[(16u + qr) * kKStride + w * 64u + ks * 16u + hh * 8u]);
            s0             = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(qf[ks]), s0);
            s1             = wmma_bf16(u4_to_v8bf16(kb), u4_to_v8bf16(qf[ks]), s1);
        }
        {
            // Lane (qr, hh) holds keys hh * 8 + v (s0) and 16 + hh * 8 + v (s1) of row qr.
            float* sp = &s_part[w][qr * kPartStrideW14 + hh * 8u];
            *reinterpret_cast<float4*>(sp)       = make_float4(s0[0], s0[1], s0[2], s0[3]);
            *reinterpret_cast<float4*>(sp + 4)   = make_float4(s0[4], s0[5], s0[6], s0[7]);
            *reinterpret_cast<float4*>(sp + 16)  = make_float4(s1[0], s1[1], s1[2], s1[3]);
            *reinterpret_cast<float4*>(sp + 20)  = make_float4(s1[4], s1[5], s1[6], s1[7]);
        }
        q4_lds_barrier();  // B2: s_part visible; every wave is done reading s_kv.k (V^T aliases it)

        // V^T staging (writes s_kv.vt over the dead K tile) shares this interval with the softmax below.
        stage_vt_grouped_128<0u>(s_kv.vt, v_cache, nullptr, s_kptr, nullptr, tid);

        // ---- softmax: wave w owns rows 4 w .. 4 w + 3 (token w >> 1); lane = key ----
        {
            const uint32_t trow_w = w >> 1;
            const bool     bit    = (trow_w < ntok) && (((static_cast<uint32_t>(s_mask[lane])) >> trow_w) & 1u) != 0u;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t r  = w * 4u + j;
                const uint32_t ix = r * kPartStrideW14 + lane;
                float          sc = ((s_part[0][ix] + s_part[1][ix]) + s_part[2][ix]) + s_part[3][ix];
                sc                = bit ? sc * 0.0625f : kNeg;
                float mt          = sc;
                mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
                mt = fmaxf(mt, __shfl_xor(mt, 8, 32));
                mt = fmaxf(mt, __shfl_xor(mt, 4, 32));
                mt = fmaxf(mt, __shfl_xor(mt, 2, 32));
                mt = fmaxf(mt, __shfl_xor(mt, 1, 32));
                const float m_new = fmaxf(m_run[j], mt);
                const float corr  = expf(m_run[j] - m_new);
                const float p     = (sc > kNegHalf) ? expf(sc - m_new) : 0.0f;
                float       ps    = p;
                ps += __shfl_xor(ps, 16, 32);
                ps += __shfl_xor(ps, 8, 32);
                ps += __shfl_xor(ps, 4, 32);
                ps += __shfl_xor(ps, 2, 32);
                ps += __shfl_xor(ps, 1, 32);
                l_run[j] = l_run[j] * corr + ps;
                m_run[j] = m_new;
                s_p[r * kPStrideW14 + lane] = static_cast<uint16_t>(bf_pack2(p, 0.0f) & 0xFFFFu);
                if (lane == 0u) {
                    s_corr[r]  = corr;
                    s_lpart[r] = l_run[j];  // read after the loop's final B0 (no extra barrier)
                }
            }
        }
        q4_lds_barrier();  // B3: V^T + P + corr visible

        const float cq = s_corr[qr];
        if (__any(cq != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 4u; ++dt) {
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] *= cq;
            }
        }
        const uint4 pb0 = *reinterpret_cast<const uint4*>(&s_p[qr * kPStrideW14 + hh * 8u]);
        const uint4 pb1 = *reinterpret_cast<const uint4*>(&s_p[qr * kPStrideW14 + 16u + hh * 8u]);
#pragma unroll
        for (uint32_t dt = 0u; dt < 4u; ++dt) {
            const uint32_t d  = (w * 4u + dt) * 16u + qr;
            const uint32_t sw = (d >> 3) & 3u;
            const uint4    va = s_kv.vt[d][hh ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt]);
            const uint4 vb    = s_kv.vt[d][(2u + hh) ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(vb), u4_to_v8bf16(pb1), o_acc[dt]);
        }
    }

    if (!q_in) return;
    const float    l    = s_lpart[qr];
    const float    inv  = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint64_t base = (uint64_t(t0 + trow) * nq + hq) * kHd;
#pragma unroll
    for (uint32_t dt = 0u; dt < 4u; ++dt) {
        const uint32_t d0    = (w * 4u + dt) * 16u + hh * 8u;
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

// ==== [P24-W2] Low-BQ grouped sparse QSA prefill: kBQ = 4 (mode 1) and kBQ = 8 (mode 2) =====================================
// MAGNETO_Q4_PF_QSA_BQ4_P24 (default 1 = bq4; 2 = bq8; 0 = fall through to P23 kBQ = 16).
// BF16 WMMA + FP32 accumulation ONLY (never FP8 attention math; FP8 / INT8 KV codes are dequantized to BF16 on staging
// identically to kv_load8 / stage_vt_grouped*). Single-launch HipGraph-invariant kernel covering BOTH exact-dense
// (pos <= 2050 && sel_count == pos + 1) AND sparse chunks.
//
// Why low-BQ beats kBQ = 16 on sparse QSA: merging 16 top-2048 lists inflates the union to ~3x a single list, and W15 / P23
// hold o_acc[16] (128 VGPRs) while reloading Q from HBM every 32-key tile. Packing (kBQ tokens x (16 / kBQ) Q-heads) into
// 16 M-rows per head-group, with 2 D-waves owning D = [0, 128) vs [128, 256):
//   * Mode 1 (kBQ = 4, 128T = 4 waves = 2 head-groups x 2 D-waves): all 8 Q-heads of kvh share ONE K/V tile load (zero K/V
//     duplication across grid.y). qf[8] (32 VGPRs) keeps Q 100% resident in VGPRs, o_acc[8] = 64 VGPRs -> <= 128 VGPRs,
//     PRIV = VSP = SSP = 0. Static LDS = 21,392 B (BF16) / 21,504 B (FP8 / INT8) <= 21,504 B (3 WGs / WGP).
//   * Mode 2 (kBQ = 8, 256T = 8 waves = 4 head-pairs x 2 D-waves): all 8 Q-heads of kvh share ONE K/V tile load, qf[8] +
//     o_acc[8], 8-way sel merge. Static LDS = 27,104 B (BF16) / 27,216 B (FP8 / INT8) <= 32 KiB (2 WGs / WGP).
//   * Only 4 LDS-only barriers per 32-key tile (B0 merge | B1 K + refill | B2 S^T + dh=1 partial write | B3 dh=0 softmax +
//     pb/corr publish + V^T stage): dh=1 writes its 16 score partials to smem.exch[hg][0..3][lane] before B2; between B2 and
//     B3, dh=0 adds own + partner (deterministic p0 + p1), runs W15/P23-class softmax (0.0625f + expf for dense, kScoreLog2 +
//     exp2f for sparse; D-split 2x8-step WMMA score reduction matches P21 SPLITD numerics: rel_l2 < 1e-4 on exact-dense vs
//     W15/P23, not 0-bit-diff), rescales its o_acc[8], and writes pb0, pb1, corr into its own lane's smem.exch[hg][0..2][lane]
//     while all waves stage V^T into smem.kv.vt; after B3, dh=1 reads pb0, pb1, corr, rescales o_acc[8], and all waves run P V.
constexpr uint32_t kBQ4       = 4u;
constexpr uint32_t kBQ8       = 8u;
constexpr uint32_t kSelWinBq4 = 32u;  // 4 * 32 * 4 B = 512 B (32 quads = 1 quad per lane of wave 0)
constexpr uint32_t kSelWinBq8 = 64u;  // 8 * 64 * 4 B = 2,048 B (128 quads = tid < 128)
static_assert(kBQ4 * (kSelWinBq4 / 4u) == 32u && kSelWinBq4 % 4u == 0u, "bq4 refill: 32 quads = wave 0");
static_assert(kBQ8 * (kSelWinBq8 / 4u) == 128u && kSelWinBq8 >= kBK + 16u && kSelWinBq8 % 4u == 0u,
              "bq8 refill: 128 quads, window covers tile + step-16 probe");

// Swizzled K tile [32][32] of uint4 (16,384 B) aliased with V^T [256][4] of uint4 (16,384 B).
// Row r, 8-elem chunk c (0..31) is stored at k[r][c ^ (r & 7u)]: conflict-free for both stage_k writes (wave-uniform r,
// c = lane) and WMMA S^T reads (r = qr or 16 + qr, c = 2*ks + hh; note (16 + qr) & 7 == qr & 7).
union alignas(16) KVTileP24 {
    uint4 k[kBK][32];  // 16,384 B
    uint4 vt[kHd][4];  // 16,384 B (stage_vt_grouped* layout: k8 ^ ((d >> 3) & 3u))
};
static_assert(sizeof(KVTileP24) == 16384u, "KVTileP24 must be exactly 16 KiB");

template <uint32_t kKvMode>
struct alignas(16) SharedBq4 {
    KVTileP24           kv;                            // 16,384 B
    v4f32               exch[2][4][32];                //  4,096 B (2 head-groups x 4 float4 x 32 lanes)
    int32_t             sel_buf[kBQ4 * kSelWinBq4];    //    512 B
    uint64_t            kptr[kBK];                     //    256 B
    uint32_t            sc[kKvMode != 0u ? kBK : 4u];  //    128 B (1 B KV) / 16 B (BF16)
    alignas(16) uint8_t mask[kBK];                     //     32 B (bits 0..3 = tokens 0..3)
    int32_t             qpos[kBQ4];                    //     16 B
    int32_t             cnt[kBQ4];                     //     16 B
    int32_t             idx[kBQ4];                     //     16 B
    int32_t             last[kBQ4];                    //     16 B
    int32_t             wbase[kBQ4];                   //     16 B
    uint32_t            nkeys;                         //      4 B
    uint32_t            refill_mask;                   //      4 B
    uint32_t            dense;                         //      4 B
    uint32_t            max_qpos;                      //      4 B
};
static_assert(sizeof(SharedBq4<0u>) <= 21504u && sizeof(SharedBq4<1u>) <= 21504u && sizeof(SharedBq4<2u>) <= 21504u,
              "P24 bq4 static LDS must stay <= 21504 B (3 WGs / WGP on gfx1201)");

template <uint32_t kKvMode>
struct alignas(16) SharedBq8 {
    KVTileP24           kv;                            // 16,384 B
    v4f32               exch[4][4][32];                //  8,192 B (4 head-pairs x 4 float4 x 32 lanes)
    int32_t             sel_buf[kBQ8 * kSelWinBq8];    //  2,048 B
    uint64_t            kptr[kBK];                     //    256 B
    uint32_t            sc[kKvMode != 0u ? kBK : 4u];  //    128 B (1 B KV) / 16 B (BF16)
    alignas(16) uint8_t mask[kBK];                     //     32 B (bits 0..7 = tokens 0..7)
    int32_t             qpos[kBQ8];                    //     32 B
    int32_t             cnt[kBQ8];                     //     32 B
    int32_t             idx[kBQ8];                     //     32 B
    int32_t             last[kBQ8];                    //     32 B
    int32_t             wbase[kBQ8];                   //     32 B
    uint32_t            nkeys;                         //      4 B
    uint32_t            refill_mask;                   //      4 B
    uint32_t            dense;                         //      4 B
    uint32_t            max_qpos;                      //      4 B
};
static_assert(sizeof(SharedBq8<0u>) <= 32768u && sizeof(SharedBq8<1u>) <= 32768u && sizeof(SharedBq8<2u>) <= 32768u,
              "P24 bq8 static LDS must stay <= 32 KiB (2 WGs / WGP on gfx1201)");

// Swizzled K staging for 128T (4 waves): 8 rows / wave, 2 loads in flight (8 temp VGPRs -> <= 128 total).
template <uint32_t kKvMode>
__device__ __forceinline__ void stage_k_swiz_128(uint4 (*s_k)[32], const uint8_t* __restrict__ k_cache,
                                                 [[maybe_unused]] const float* __restrict__ k_scales,
                                                 const uint64_t* s_kptr, [[maybe_unused]] const uint32_t* s_sc,
                                                 uint32_t w, uint32_t lane) {
#pragma unroll
    for (uint32_t grp = 0u; grp < 4u; ++grp) {
        uint4 ku[2];
#pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t r   = (grp * 2u + it) * 4u + w;
            const uint64_t off = s_kptr[r];
            ku[it] = (off != kNoRow) ? kv_load8<kKvMode>(k_cache, off, lane, k_scales, sc_at<kKvMode>(s_sc, r))
                                     : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t r        = (grp * 2u + it) * 4u + w;
            s_k[r][lane ^ (r & 7u)] = ku[it];
        }
    }
}

// Swizzled K staging for 256T (8 waves): 4 rows / wave, 2 loads in flight (8 temp VGPRs -> <= 128 total).
template <uint32_t kKvMode>
__device__ __forceinline__ void stage_k_swiz_256(uint4 (*s_k)[32], const uint8_t* __restrict__ k_cache,
                                                 [[maybe_unused]] const float* __restrict__ k_scales,
                                                 const uint64_t* s_kptr, [[maybe_unused]] const uint32_t* s_sc,
                                                 uint32_t w, uint32_t lane) {
#pragma unroll
    for (uint32_t grp = 0u; grp < 2u; ++grp) {
        uint4 ku[2];
#pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t r   = (grp * 2u + it) * 8u + w;
            const uint64_t off = s_kptr[r];
            ku[it] = (off != kNoRow) ? kv_load8<kKvMode>(k_cache, off, lane, k_scales, sc_at<kKvMode>(s_sc, r))
                                     : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t r        = (grp * 2u + it) * 8u + w;
            s_k[r][lane ^ (r & 7u)] = ku[it];
        }
    }
}

std::atomic<int>      g_gqa_pf_qsa_bq4_p24_override{-1};
std::atomic<uint64_t> g_gqa_pf_qsa_bq4_p24_launches{0};
std::atomic<uint64_t> g_gqa_pf_qsa_bq4_p24_mode1_launches{0};
std::atomic<uint64_t> g_gqa_pf_qsa_bq4_p24_mode2_launches{0};

// MAGNETO_Q4_PF_QSA_BQ4_P24 env mode (cached once, HipGraph-invariant): default 0 (P23 kBQ=16; pruned P24 A/B), 1 (bq4), 2 (bq8).
int gqa_pf_qsa_bq4_p24_env_mode() noexcept {
    static const int mode = []() {
        const char* e = std::getenv("MAGNETO_Q4_PF_QSA_BQ4_P24");
        if (e == nullptr || e[0] == '\0') return 0;
        const std::string_view sv(e);
        if (sv == "0") return 0;
        if (sv == "2") return 2;
        return 1;
    }();
    return mode;
}

// Mode 1 (kBQ = 4): 128T (4 waves = 2 head-groups x 2 D-waves), 4 tokens x 4 Q-heads = 16 M-rows per head-group.
template <uint32_t kKvMode, bool kW17 = false>
__global__ __launch_bounds__(128, 3) void k_gqa_sparse_wmma_bq4_p24(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ SharedBq4<kKvMode> smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;   // 0..3
    const uint32_t hg   = w >> 1;     // 0..1 (head-group: 4 Q-heads each)
    const uint32_t dh   = w & 1u;     // 0..1 (D-half: [0, 128) vs [128, 256))
    const uint32_t kvh  = blockIdx.y;
    if (kvh >= nkv) return;

    // ---- block -> 4-token chunk (kW17: heaviest-first block order) ----
    uint32_t blk = blockIdx.x;
    if constexpr (kW17) {
        uint32_t total = 0u;
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            const int32_t b0 = cu_seqlens[s];
            const int32_t b1 = cu_seqlens[s + 1u];
            total += (b1 > b0) ? (uint32_t(b1 - b0) + kBQ4 - 1u) / kBQ4 : 0u;
        }
        if (blockIdx.x >= total) return;  // block-uniform
        blk = total - 1u - blockIdx.x;
    }
    uint32_t t0 = 0u, nrows = 0u, first = 0u;
    bool     found = false;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  b0  = cu_seqlens[s];
        const int32_t  b1  = cu_seqlens[s + 1u];
        const uint32_t len = (b1 > b0) ? uint32_t(b1 - b0) : 0u;
        const uint32_t nch = (len + kBQ4 - 1u) / kBQ4;
        if (blk < first + nch) {
            t0    = uint32_t(b0) + (blk - first) * kBQ4;
            nrows = min(kBQ4, uint32_t(b1) - t0);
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

    if (tid < kBQ4) {
        const bool ok_q = (tid < nrows) && (slot >= 0) && (tok_slot[t0 + tid] == slot) && (tok_pos[t0 + tid] >= 0);
        smem.cnt[tid]   = ok_q ? max(0, sel_count[t0 + tid]) : 0;
        smem.qpos[tid]  = ok_q ? tok_pos[t0 + tid] : -1;
        smem.idx[tid]   = 0;
        smem.last[tid]  = -1;
        smem.wbase[tid] = 0;
    }

    const bool sel_vec = ((reinterpret_cast<uintptr_t>(sel) & 15u) == 0u) && ((sel_stride & 3u) == 0u);
    // Coalesced refill of the 32-entry sel windows of tokens in `rmask` (wave 0: 32 lanes = 4 tokens x 8 quads).
    auto refill = [&](uint32_t rmask) {
        if (tid < kBQ4 * (kSelWinBq4 / 4u)) {
            const uint32_t qq = tid >> 3;
            const uint32_t j  = tid & 7u;
            if (((rmask >> qq) & 1u) == 0u) return;
            const uint32_t ucnt = uint32_t(smem.cnt[qq]);
            const uint32_t base = uint32_t(smem.idx[qq]) & ~3u;
            const uint32_t e0   = base + 4u * j;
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
            *reinterpret_cast<int4*>(&smem.sel_buf[qq * kSelWinBq4 + 4u * j]) = val;
            if (j == 0u) smem.wbase[qq] = int32_t(base);
        }
    };
    q4_lds_barrier();
    if (w == 0u) {
        const bool     q_act    = (lane < nrows);
        const int32_t  qp       = q_act ? smem.qpos[lane] : -1;
        const bool     dense_ok = !q_act || (qp >= 0 && qp <= 2050 && smem.cnt[lane] == qp + 1);
        const uint32_t any_bad  = static_cast<uint32_t>(__ballot(!dense_ok));
        int32_t        mq       = q_act ? qp : -1;
        mq                      = max(mq, __shfl_xor(mq, 1, 32));
        mq                      = max(mq, __shfl_xor(mq, 2, 32));
        if (lane == 0u) {
            smem.dense    = (slot >= 0 && mq >= 0 && any_bad == 0u) ? 1u : 0u;
            smem.max_qpos = static_cast<uint32_t>(mq >= 0 ? mq : 0);
        }
    }
    q4_lds_barrier();
    const bool     dense_block = q4_uniform_u32(smem.dense) != 0u;
    const uint32_t dense_end   = q4_uniform_u32(smem.max_qpos) + 1u;
    if (!dense_block) {
        refill(0xFu);
        q4_lds_barrier();
    }

    const uint32_t     qr        = lane & 15u;
    const uint32_t     hh        = lane >> 4;
    const uint32_t     trow      = qr >> 2;                           // 0..3 (token offset in chunk)
    const uint32_t     hq        = kvh * 8u + hg * 4u + (qr & 3u);   // Q-head in kvh * 8 .. +7
    const bool         q_in      = trow < nrows;
    const int32_t      pos_q     = q_in ? smem.qpos[trow] : -1;
    const bool         pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t     pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t     pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ? 1u : 2u);
    const int32_t*     pt_row    = page_table + (slot >= 0 ? uint64_t(uint32_t(slot)) * max_pages : 0ull);

    // Load this wave's 128-dim Q fragment ONCE into 32 VGPRs (zero per-tile Q reloads).
    uint4 qf[8];
    {
        const uint16_t* qrow = q + (uint64_t(t0 + (q_in ? trow : 0u)) * nq + hq) * kHd + dh * 128u + hh * 8u;
#pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            qf[ks] = q_in ? *reinterpret_cast<const uint4*>(qrow + ks * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    v8f32 o_acc[8];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float    m_run    = kNeg;  // dh == 0 only (dense: natural-log; sparse: log2)
    float    l_part   = 0.0f;  // dh == 0 only
    uint32_t dense_k0 = 0u;

    while (true) {
        if (w == 0u) {
            if (dense_block) {
                const uint32_t k0  = dense_k0;
                const uint32_t r   = (k0 < dense_end) ? min(kBK, dense_end - k0) : 0u;
                uint64_t       off = kNoRow;
                [[maybe_unused]] uint32_t sidx = 0u;
                if (pt_pow2 && ((k0 & pt_mask) + kBK <= page_tokens)) {
                    const uint32_t p_idx = k0 >> pt_shift;
                    if (r > 0u && p_idx < max_pages) {
                        int32_t pg = 0;
                        if (lane == 0u) pg = pt_row[p_idx];
                        const int32_t page = __shfl(pg, 0, 32);
                        if (lane < r) {
                            const uint32_t row = (k0 & pt_mask) + lane;
                            off                = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                            if constexpr (kKvMode != 0u) {
                                sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                            }
                        }
                    }
                } else if (lane < r) {
                    const uint32_t upos  = k0 + lane;
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                smem.kptr[lane] = off;
                if constexpr (kKvMode != 0u) smem.sc[lane] = sidx;
                if (lane == 0u) smem.nkeys = r;
            } else {
                const bool     q_act = (lane < nrows);
                const uint32_t ucnt  = q_act ? uint32_t(smem.cnt[lane]) : 0u;
                const int32_t  qlim  = q_act ? smem.qpos[lane] : -1;
                uint32_t       idx   = q_act ? uint32_t(smem.idx[lane]) : 0u;
                int32_t        last  = q_act ? smem.last[lane] : -1;
                const uint32_t wbase = q_act ? uint32_t(smem.wbase[lane]) : 0u;
                const int32_t* wbuf  = &smem.sel_buf[(lane & (kBQ4 - 1u)) * kSelWinBq4];
                const int32_t* tselq = sel + uint64_t(t0 + (q_act ? lane : 0u)) * sel_stride;
                auto sel_at = [&](uint32_t i) -> int32_t {
                    const uint32_t o = i - wbase;
                    return (o < kSelWinBq4) ? wbuf[o] : tselq[i];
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
                    kmin         = min(kmin, __shfl_xor(kmin, 1, 32));
                    kmin         = min(kmin, __shfl_xor(kmin, 2, 32));
                    kmin         = __shfl(kmin, 0, 32);
                    if (kmin == 0x7FFFFFFF) break;
                    const bool     hit  = (nk == kmin);
                    const uint32_t mask = static_cast<uint32_t>(__ballot(hit)) & 0xFu;
                    uint32_t       step = 1u;
                    if ((kmin & 3) == 0 && r + 4u <= kBK && kmin < 0x7FFFFFF0) {
                        uint32_t cand = ((kmin & 15) == 0 && r + 16u <= kBK) ? 16u
                                        : (((kmin & 7) == 0 && r + 8u <= kBK) ? 8u : 4u);
                        while (true) {
                            const int32_t kend = kmin + int32_t(cand) - 1;
                            bool          ok;
                            if (hit) {
                                ok = (idx + cand - 1u < ucnt) && (kend <= qlim) && (sel_at(idx + cand - 1u) == kend);
                            } else {
                                ok = (uint32_t(nk) - uint32_t(kmin)) >= cand;
                            }
                            if (static_cast<uint32_t>(__ballot(!ok)) == 0u) {
                                step = cand;
                                break;
                            }
                            if (cand == 4u) break;
                            cand >>= 1;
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
                [[maybe_unused]] uint32_t sidx = 0u;
                if (lane < r && my_key >= 0) {
                    const uint32_t upos  = uint32_t(my_key);
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                smem.kptr[lane] = off;
                if constexpr (kKvMode != 0u) smem.sc[lane] = sidx;
                smem.mask[lane] = static_cast<uint8_t>(lane < r ? my_mask : 0u);
                if (q_act) {
                    smem.idx[lane]  = int32_t(idx);
                    smem.last[lane] = last;
                }
                const bool     need = q_act && (idx - wbase >= (kSelWinBq4 >> 1)) && (wbase + kSelWinBq4 < ucnt);
                const uint32_t rm   = static_cast<uint32_t>(__ballot(need)) & 0xFu;
                if (lane == 0u) {
                    smem.nkeys       = r;
                    smem.refill_mask = rm;
                }
            }
        }
        q4_lds_barrier();  // B0: all waves done reading V^T; key table published
        const uint32_t n_keys = q4_uniform_u32(smem.nkeys);
        if (n_keys == 0u) break;

        stage_k_swiz_128<kKvMode>(smem.kv.k, k_cache, k_scales, smem.kptr, smem.sc, w, lane);
        const uint32_t tile_k0 = dense_k0;
        if (dense_block) {
            dense_k0 += n_keys;
        } else {
            const uint32_t rm = q4_uniform_u32(smem.refill_mask);
            if (rm != 0u) refill(rm);
        }
        q4_lds_barrier();  // B1: K tile & sel refill visible

        // ---- S^T partials over this wave's 128 D-dims (8 WMMA K-steps x 2 sub-tiles) ----
        v8f32 s0, s1;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) { s0[v] = 0.0f; s1[v] = 0.0f; }
        {
            const uint32_t sw_a = qr & 7u;
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t c_phys = (dh * 16u + ks * 2u + hh) ^ sw_a;
                const uint4    ka     = smem.kv.k[qr][c_phys];
                const uint4    kb     = smem.kv.k[16u + qr][c_phys];
                s0                    = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(qf[ks]), s0);
                s1                    = wmma_bf16(u4_to_v8bf16(kb), u4_to_v8bf16(qf[ks]), s1);
            }
        }
        if (dh == 1u) {
            smem.exch[hg][0][lane] = __builtin_shufflevector(s0, s0, 0, 1, 2, 3);
            smem.exch[hg][1][lane] = __builtin_shufflevector(s0, s0, 4, 5, 6, 7);
            smem.exch[hg][2][lane] = __builtin_shufflevector(s1, s1, 0, 1, 2, 3);
            smem.exch[hg][3][lane] = __builtin_shufflevector(s1, s1, 4, 5, 6, 7);
        }
        q4_lds_barrier();  // B2: every wave done reading K (V^T aliases it); dh=1 partials visible

        // ---- dh == 0 sums p0 + p1 (deterministic D-split reduction), runs W15/P23-class softmax, publishes pb0/pb1/corr ----
        uint4 pb0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pb1 = pb0;
        if (dh == 0u) {
            const v4f32 p0 = smem.exch[hg][0][lane];
            const v4f32 p1 = smem.exch[hg][1][lane];
            const v4f32 p2 = smem.exch[hg][2][lane];
            const v4f32 p3 = smem.exch[hg][3][lane];
#pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) {
                s0[v] += p0[v];
                s0[4u + v] += p1[v];
                s1[v] += p2[v];
                s1[4u + v] += p3[v];
            }
            float mt = kNeg;
            if (dense_block) {
                const int32_t dlim = pos_q - int32_t(tile_k0 + hh * 8u);
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    const bool v0 = int32_t(v) <= dlim;
                    const bool v1 = int32_t(16u + v) <= dlim;
                    s0[v]         = v0 ? s0[v] * 0.0625f : kNeg;
                    s1[v]         = v1 ? s1[v] * 0.0625f : kNeg;
                    mt            = fmaxf(mt, fmaxf(s0[v], s1[v]));
                }
            } else {
                const uint2    mk0    = *reinterpret_cast<const uint2*>(&smem.mask[hh * 8u]);
                const uint2    mk1    = *reinterpret_cast<const uint2*>(&smem.mask[16u + hh * 8u]);
                const uint32_t mw0[2] = {mk0.x, mk0.y};
                const uint32_t mw1[2] = {mk1.x, mk1.y};
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    const uint32_t m0 = (mw0[v >> 2] >> ((v & 3u) * 8u)) & 0xFFu;
                    const uint32_t m1 = (mw1[v >> 2] >> ((v & 3u) * 8u)) & 0xFFu;
                    const bool     v0 = q_in && (((m0 >> trow) & 1u) != 0u);
                    const bool     v1 = q_in && (((m1 >> trow) & 1u) != 0u);
                    s0[v]             = v0 ? s0[v] * kScoreLog2 : kNeg;
                    s1[v]             = v1 ? s1[v] * kScoreLog2 : kNeg;
                    mt                = fmaxf(mt, fmaxf(s0[v], s1[v]));
                }
            }
            mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
            const float m_new = fmaxf(m_run, mt);
            float       corr;
            float       psum = 0.0f;
            if (dense_block) {
                corr = expf(m_run - m_new);
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    s0[v] = (s0[v] > kNegHalf) ? expf(s0[v] - m_new) : 0.0f;
                    s1[v] = (s1[v] > kNegHalf) ? expf(s1[v] - m_new) : 0.0f;
                    psum += s0[v] + s1[v];
                }
            } else {
                corr = exp2f(m_run - m_new);
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    s0[v] = (s0[v] > kNegHalf) ? exp2f(s0[v] - m_new) : 0.0f;
                    s1[v] = (s1[v] > kNegHalf) ? exp2f(s1[v] - m_new) : 0.0f;
                    psum += s0[v] + s1[v];
                }
            }
            l_part = l_part * corr + psum;
            m_run  = m_new;
            if (__any(corr != 1.0f)) {
#pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
#pragma unroll
                    for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] *= corr;
                }
            }
            pb0 = make_uint4(bf_pack2(s0[0], s0[1]), bf_pack2(s0[2], s0[3]),
                             bf_pack2(s0[4], s0[5]), bf_pack2(s0[6], s0[7]));
            pb1 = make_uint4(bf_pack2(s1[0], s1[1]), bf_pack2(s1[2], s1[3]),
                             bf_pack2(s1[4], s1[5]), bf_pack2(s1[6], s1[7]));
            smem.exch[hg][0][lane] = __builtin_bit_cast(v4f32, pb0);
            smem.exch[hg][1][lane] = __builtin_bit_cast(v4f32, pb1);
            smem.exch[hg][2][lane] = v4f32{corr, 0.0f, 0.0f, 0.0f};
        }

        // All 4 waves cooperatively stage V^T into smem.kv.vt (aliases the dead K tile).
        stage_vt_grouped_128<kKvMode>(smem.kv.vt, v_cache, v_scales, smem.kptr, smem.sc, tid);
        q4_lds_barrier();  // B3: V^T + dh=0 pb0/pb1/corr visible

        if (dh == 1u) {
            pb0              = __builtin_bit_cast(uint4, smem.exch[hg][0][lane]);
            pb1              = __builtin_bit_cast(uint4, smem.exch[hg][1][lane]);
            const float corr = smem.exch[hg][2][lane][0];
            if (__any(corr != 1.0f)) {
#pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
#pragma unroll
                    for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] *= corr;
                }
            }
        }
#pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            const uint32_t d  = (dh * 8u + dt) * 16u + qr;
            const uint32_t sw = (d >> 3) & 3u;
            const uint4    va = smem.kv.vt[d][hh ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt]);
            const uint4 vb    = smem.kv.vt[d][(2u + hh) ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(vb), u4_to_v8bf16(pb1), o_acc[dt]);
        }
    }

    // ---- epilogue: publish l from dh == 0 to dh == 1 before inactive-lane exit ----
    if (dh == 0u) {
        const float l_ep       = l_part + __shfl_xor(l_part, 16, 32);
        smem.exch[hg][0][lane] = v4f32{l_ep, 0.0f, 0.0f, 0.0f};
    }
    q4_lds_barrier();
    if (!q_in) return;
    const float    l    = smem.exch[hg][0][lane][0];
    const float    inv  = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint64_t base = (uint64_t(t0 + trow) * nq + hq) * kHd;
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0    = (dh * 8u + dt) * 16u + hh * 8u;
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

// Mode 2 (kBQ = 8): 256T (8 waves = 4 head-pairs x 2 D-waves), 8 tokens x 2 Q-heads = 16 M-rows per head-pair.
template <uint32_t kKvMode, bool kW17 = false>
__global__ __launch_bounds__(256, 2) void k_gqa_sparse_wmma_bq8_p24(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ page_table, uint32_t max_pages,
    uint32_t page_tokens, uint64_t page_stride, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ sel_count, uint32_t num_seqs, uint32_t sel_stride, uint16_t* __restrict__ out,
    uint32_t nq, uint32_t nkv, [[maybe_unused]] const float* __restrict__ k_scales,
    [[maybe_unused]] const float* __restrict__ v_scales, [[maybe_unused]] uint64_t scale_stride) {
    __shared__ SharedBq8<kKvMode> smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t w    = tid >> 5;   // 0..7
    const uint32_t hg   = w >> 1;     // 0..3 (head-pair: 2 Q-heads each)
    const uint32_t dh   = w & 1u;     // 0..1 (D-half: [0, 128) vs [128, 256))
    const uint32_t kvh  = blockIdx.y;
    if (kvh >= nkv) return;

    // ---- block -> 8-token chunk (kW17: heaviest-first block order) ----
    uint32_t blk = blockIdx.x;
    if constexpr (kW17) {
        uint32_t total = 0u;
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            const int32_t b0 = cu_seqlens[s];
            const int32_t b1 = cu_seqlens[s + 1u];
            total += (b1 > b0) ? (uint32_t(b1 - b0) + kBQ8 - 1u) / kBQ8 : 0u;
        }
        if (blockIdx.x >= total) return;  // block-uniform
        blk = total - 1u - blockIdx.x;
    }
    uint32_t t0 = 0u, nrows = 0u, first = 0u;
    bool     found = false;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  b0  = cu_seqlens[s];
        const int32_t  b1  = cu_seqlens[s + 1u];
        const uint32_t len = (b1 > b0) ? uint32_t(b1 - b0) : 0u;
        const uint32_t nch = (len + kBQ8 - 1u) / kBQ8;
        if (blk < first + nch) {
            t0    = uint32_t(b0) + (blk - first) * kBQ8;
            nrows = min(kBQ8, uint32_t(b1) - t0);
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

    if (tid < kBQ8) {
        const bool ok_q = (tid < nrows) && (slot >= 0) && (tok_slot[t0 + tid] == slot) && (tok_pos[t0 + tid] >= 0);
        smem.cnt[tid]   = ok_q ? max(0, sel_count[t0 + tid]) : 0;
        smem.qpos[tid]  = ok_q ? tok_pos[t0 + tid] : -1;
        smem.idx[tid]   = 0;
        smem.last[tid]  = -1;
        smem.wbase[tid] = 0;
    }

    const bool sel_vec = ((reinterpret_cast<uintptr_t>(sel) & 15u) == 0u) && ((sel_stride & 3u) == 0u);
    // Coalesced refill of the 64-entry sel windows of tokens in `rmask` (128 threads = 8 tokens x 16 quads).
    auto refill = [&](uint32_t rmask) {
        if (tid < kBQ8 * (kSelWinBq8 / 4u)) {
            const uint32_t qq = tid >> 4;
            const uint32_t j  = tid & 15u;
            if (((rmask >> qq) & 1u) == 0u) return;
            const uint32_t ucnt = uint32_t(smem.cnt[qq]);
            const uint32_t base = uint32_t(smem.idx[qq]) & ~3u;
            const uint32_t e0   = base + 4u * j;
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
            *reinterpret_cast<int4*>(&smem.sel_buf[qq * kSelWinBq8 + 4u * j]) = val;
            if (j == 0u) smem.wbase[qq] = int32_t(base);
        }
    };
    q4_lds_barrier();
    if (w == 0u) {
        const bool     q_act    = (lane < nrows);
        const int32_t  qp       = q_act ? smem.qpos[lane] : -1;
        const bool     dense_ok = !q_act || (qp >= 0 && qp <= 2050 && smem.cnt[lane] == qp + 1);
        const uint32_t any_bad  = static_cast<uint32_t>(__ballot(!dense_ok));
        int32_t        mq       = q_act ? qp : -1;
        mq                      = max(mq, __shfl_xor(mq, 1, 32));
        mq                      = max(mq, __shfl_xor(mq, 2, 32));
        mq                      = max(mq, __shfl_xor(mq, 4, 32));
        if (lane == 0u) {
            smem.dense    = (slot >= 0 && mq >= 0 && any_bad == 0u) ? 1u : 0u;
            smem.max_qpos = static_cast<uint32_t>(mq >= 0 ? mq : 0);
        }
    }
    q4_lds_barrier();
    const bool     dense_block = q4_uniform_u32(smem.dense) != 0u;
    const uint32_t dense_end   = q4_uniform_u32(smem.max_qpos) + 1u;
    if (!dense_block) {
        refill(0xFFu);
        q4_lds_barrier();
    }

    const uint32_t     qr        = lane & 15u;
    const uint32_t     hh        = lane >> 4;
    const uint32_t     trow      = qr >> 1;                           // 0..7 (token offset in chunk)
    const uint32_t     hq        = kvh * 8u + hg * 2u + (qr & 1u);   // Q-head in kvh * 8 .. +7
    const bool         q_in      = trow < nrows;
    const int32_t      pos_q     = q_in ? smem.qpos[trow] : -1;
    const bool         pt_pow2   = (page_tokens & (page_tokens - 1u)) == 0u;
    const uint32_t     pt_shift  = pt_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int32_t>(page_tokens)) - 1) : 0u;
    const uint32_t     pt_mask   = page_tokens - 1u;
    constexpr uint64_t kRowBytes = uint64_t(kHd) * (kKvMode != 0u ? 1u : 2u);
    const int32_t*     pt_row    = page_table + (slot >= 0 ? uint64_t(uint32_t(slot)) * max_pages : 0ull);

    // Load this wave's 128-dim Q fragment ONCE into 32 VGPRs (zero per-tile Q reloads).
    uint4 qf[8];
    {
        const uint16_t* qrow = q + (uint64_t(t0 + (q_in ? trow : 0u)) * nq + hq) * kHd + dh * 128u + hh * 8u;
#pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            qf[ks] = q_in ? *reinterpret_cast<const uint4*>(qrow + ks * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    v8f32 o_acc[8];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] = 0.0f;
    }
    float    m_run    = kNeg;  // dh == 0 only (dense: natural-log; sparse: log2)
    float    l_part   = 0.0f;  // dh == 0 only
    uint32_t dense_k0 = 0u;

    while (true) {
        if (w == 0u) {
            if (dense_block) {
                const uint32_t k0  = dense_k0;
                const uint32_t r   = (k0 < dense_end) ? min(kBK, dense_end - k0) : 0u;
                uint64_t       off = kNoRow;
                [[maybe_unused]] uint32_t sidx = 0u;
                if (pt_pow2 && ((k0 & pt_mask) + kBK <= page_tokens)) {
                    const uint32_t p_idx = k0 >> pt_shift;
                    if (r > 0u && p_idx < max_pages) {
                        int32_t pg = 0;
                        if (lane == 0u) pg = pt_row[p_idx];
                        const int32_t page = __shfl(pg, 0, 32);
                        if (lane < r) {
                            const uint32_t row = (k0 & pt_mask) + lane;
                            off                = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                            if constexpr (kKvMode != 0u) {
                                sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                            }
                        }
                    }
                } else if (lane < r) {
                    const uint32_t upos  = k0 + lane;
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                smem.kptr[lane] = off;
                if constexpr (kKvMode != 0u) smem.sc[lane] = sidx;
                if (lane == 0u) smem.nkeys = r;
            } else {
                const bool     q_act = (lane < nrows);
                const uint32_t ucnt  = q_act ? uint32_t(smem.cnt[lane]) : 0u;
                const int32_t  qlim  = q_act ? smem.qpos[lane] : -1;
                uint32_t       idx   = q_act ? uint32_t(smem.idx[lane]) : 0u;
                int32_t        last  = q_act ? smem.last[lane] : -1;
                const uint32_t wbase = q_act ? uint32_t(smem.wbase[lane]) : 0u;
                const int32_t* wbuf  = &smem.sel_buf[(lane & (kBQ8 - 1u)) * kSelWinBq8];
                const int32_t* tselq = sel + uint64_t(t0 + (q_act ? lane : 0u)) * sel_stride;
                auto sel_at = [&](uint32_t i) -> int32_t {
                    const uint32_t o = i - wbase;
                    return (o < kSelWinBq8) ? wbuf[o] : tselq[i];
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
                    kmin         = min(kmin, __shfl_xor(kmin, 1, 32));
                    kmin         = min(kmin, __shfl_xor(kmin, 2, 32));
                    kmin         = min(kmin, __shfl_xor(kmin, 4, 32));
                    kmin         = __shfl(kmin, 0, 32);
                    if (kmin == 0x7FFFFFFF) break;
                    const bool     hit  = (nk == kmin);
                    const uint32_t mask = static_cast<uint32_t>(__ballot(hit)) & 0xFFu;
                    uint32_t       step = 1u;
                    if ((kmin & 3) == 0 && r + 4u <= kBK && kmin < 0x7FFFFFF0) {
                        uint32_t cand = ((kmin & 15) == 0 && r + 16u <= kBK) ? 16u
                                        : (((kmin & 7) == 0 && r + 8u <= kBK) ? 8u : 4u);
                        while (true) {
                            const int32_t kend = kmin + int32_t(cand) - 1;
                            bool          ok;
                            if (hit) {
                                ok = (idx + cand - 1u < ucnt) && (kend <= qlim) && (sel_at(idx + cand - 1u) == kend);
                            } else {
                                ok = (uint32_t(nk) - uint32_t(kmin)) >= cand;
                            }
                            if (static_cast<uint32_t>(__ballot(!ok)) == 0u) {
                                step = cand;
                                break;
                            }
                            if (cand == 4u) break;
                            cand >>= 1;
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
                [[maybe_unused]] uint32_t sidx = 0u;
                if (lane < r && my_key >= 0) {
                    const uint32_t upos  = uint32_t(my_key);
                    const uint32_t p_idx = pt_pow2 ? (upos >> pt_shift) : (upos / page_tokens);
                    if (p_idx < max_pages) {
                        const int32_t  page = pt_row[p_idx];
                        const uint32_t row  = pt_pow2 ? (upos & pt_mask) : (upos % page_tokens);
                        off                 = uint64_t(page) * page_stride + (uint64_t(row) * nkv + kvh) * kRowBytes;
                        if constexpr (kKvMode != 0u) {
                            sidx = static_cast<uint32_t>(uint64_t(page) * scale_stride + uint64_t(row) * nkv + kvh);
                        }
                    }
                }
                smem.kptr[lane] = off;
                if constexpr (kKvMode != 0u) smem.sc[lane] = sidx;
                smem.mask[lane] = static_cast<uint8_t>(lane < r ? my_mask : 0u);
                if (q_act) {
                    smem.idx[lane]  = int32_t(idx);
                    smem.last[lane] = last;
                }
                const bool     need = q_act && (idx - wbase > kSelWinBq8 - kBK) && (wbase + kSelWinBq8 < ucnt);
                const uint32_t rm   = static_cast<uint32_t>(__ballot(need)) & 0xFFu;
                if (lane == 0u) {
                    smem.nkeys       = r;
                    smem.refill_mask = rm;
                }
            }
        }
        q4_lds_barrier();  // B0: all waves done reading V^T; key table published
        const uint32_t n_keys = q4_uniform_u32(smem.nkeys);
        if (n_keys == 0u) break;

        stage_k_swiz_256<kKvMode>(smem.kv.k, k_cache, k_scales, smem.kptr, smem.sc, w, lane);
        const uint32_t tile_k0 = dense_k0;
        if (dense_block) {
            dense_k0 += n_keys;
        } else {
            const uint32_t rm = q4_uniform_u32(smem.refill_mask);
            if (rm != 0u) refill(rm);
        }
        q4_lds_barrier();  // B1: K tile & sel refill visible

        // ---- S^T partials over this wave's 128 D-dims (8 WMMA K-steps x 2 sub-tiles) ----
        v8f32 s0, s1;
#pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) { s0[v] = 0.0f; s1[v] = 0.0f; }
        {
            const uint32_t sw_a = qr & 7u;
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t c_phys = (dh * 16u + ks * 2u + hh) ^ sw_a;
                const uint4    ka     = smem.kv.k[qr][c_phys];
                const uint4    kb     = smem.kv.k[16u + qr][c_phys];
                s0                    = wmma_bf16(u4_to_v8bf16(ka), u4_to_v8bf16(qf[ks]), s0);
                s1                    = wmma_bf16(u4_to_v8bf16(kb), u4_to_v8bf16(qf[ks]), s1);
            }
        }
        if (dh == 1u) {
            smem.exch[hg][0][lane] = __builtin_shufflevector(s0, s0, 0, 1, 2, 3);
            smem.exch[hg][1][lane] = __builtin_shufflevector(s0, s0, 4, 5, 6, 7);
            smem.exch[hg][2][lane] = __builtin_shufflevector(s1, s1, 0, 1, 2, 3);
            smem.exch[hg][3][lane] = __builtin_shufflevector(s1, s1, 4, 5, 6, 7);
        }
        q4_lds_barrier();  // B2: every wave done reading K (V^T aliases it); dh=1 partials visible

        // ---- dh == 0 sums p0 + p1 (deterministic D-split reduction), runs W15/P23-class softmax, publishes pb0/pb1/corr ----
        uint4 pb0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pb1 = pb0;
        if (dh == 0u) {
            const v4f32 p0 = smem.exch[hg][0][lane];
            const v4f32 p1 = smem.exch[hg][1][lane];
            const v4f32 p2 = smem.exch[hg][2][lane];
            const v4f32 p3 = smem.exch[hg][3][lane];
#pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) {
                s0[v] += p0[v];
                s0[4u + v] += p1[v];
                s1[v] += p2[v];
                s1[4u + v] += p3[v];
            }
            float mt = kNeg;
            if (dense_block) {
                const int32_t dlim = pos_q - int32_t(tile_k0 + hh * 8u);
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    const bool v0 = int32_t(v) <= dlim;
                    const bool v1 = int32_t(16u + v) <= dlim;
                    s0[v]         = v0 ? s0[v] * 0.0625f : kNeg;
                    s1[v]         = v1 ? s1[v] * 0.0625f : kNeg;
                    mt            = fmaxf(mt, fmaxf(s0[v], s1[v]));
                }
            } else {
                const uint2    mk0    = *reinterpret_cast<const uint2*>(&smem.mask[hh * 8u]);
                const uint2    mk1    = *reinterpret_cast<const uint2*>(&smem.mask[16u + hh * 8u]);
                const uint32_t mw0[2] = {mk0.x, mk0.y};
                const uint32_t mw1[2] = {mk1.x, mk1.y};
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    const uint32_t m0 = (mw0[v >> 2] >> ((v & 3u) * 8u)) & 0xFFu;
                    const uint32_t m1 = (mw1[v >> 2] >> ((v & 3u) * 8u)) & 0xFFu;
                    const bool     v0 = q_in && (((m0 >> trow) & 1u) != 0u);
                    const bool     v1 = q_in && (((m1 >> trow) & 1u) != 0u);
                    s0[v]             = v0 ? s0[v] * kScoreLog2 : kNeg;
                    s1[v]             = v1 ? s1[v] * kScoreLog2 : kNeg;
                    mt                = fmaxf(mt, fmaxf(s0[v], s1[v]));
                }
            }
            mt = fmaxf(mt, __shfl_xor(mt, 16, 32));
            const float m_new = fmaxf(m_run, mt);
            float       corr;
            float       psum = 0.0f;
            if (dense_block) {
                corr = expf(m_run - m_new);
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    s0[v] = (s0[v] > kNegHalf) ? expf(s0[v] - m_new) : 0.0f;
                    s1[v] = (s1[v] > kNegHalf) ? expf(s1[v] - m_new) : 0.0f;
                    psum += s0[v] + s1[v];
                }
            } else {
                corr = exp2f(m_run - m_new);
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    s0[v] = (s0[v] > kNegHalf) ? exp2f(s0[v] - m_new) : 0.0f;
                    s1[v] = (s1[v] > kNegHalf) ? exp2f(s1[v] - m_new) : 0.0f;
                    psum += s0[v] + s1[v];
                }
            }
            l_part = l_part * corr + psum;
            m_run  = m_new;
            if (__any(corr != 1.0f)) {
#pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
#pragma unroll
                    for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] *= corr;
                }
            }
            pb0 = make_uint4(bf_pack2(s0[0], s0[1]), bf_pack2(s0[2], s0[3]),
                             bf_pack2(s0[4], s0[5]), bf_pack2(s0[6], s0[7]));
            pb1 = make_uint4(bf_pack2(s1[0], s1[1]), bf_pack2(s1[2], s1[3]),
                             bf_pack2(s1[4], s1[5]), bf_pack2(s1[6], s1[7]));
            smem.exch[hg][0][lane] = __builtin_bit_cast(v4f32, pb0);
            smem.exch[hg][1][lane] = __builtin_bit_cast(v4f32, pb1);
            smem.exch[hg][2][lane] = v4f32{corr, 0.0f, 0.0f, 0.0f};
        }

        // All 8 waves cooperatively stage V^T into smem.kv.vt (aliases the dead K tile).
        stage_vt_grouped<kKvMode>(smem.kv.vt, v_cache, v_scales, smem.kptr, smem.sc, tid);
        q4_lds_barrier();  // B3: V^T + dh=0 pb0/pb1/corr visible

        if (dh == 1u) {
            pb0              = __builtin_bit_cast(uint4, smem.exch[hg][0][lane]);
            pb1              = __builtin_bit_cast(uint4, smem.exch[hg][1][lane]);
            const float corr = smem.exch[hg][2][lane][0];
            if (__any(corr != 1.0f)) {
#pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
#pragma unroll
                    for (uint32_t v = 0u; v < 8u; ++v) o_acc[dt][v] *= corr;
                }
            }
        }
#pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            const uint32_t d  = (dh * 8u + dt) * 16u + qr;
            const uint32_t sw = (d >> 3) & 3u;
            const uint4    va = smem.kv.vt[d][hh ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(va), u4_to_v8bf16(pb0), o_acc[dt]);
            const uint4 vb    = smem.kv.vt[d][(2u + hh) ^ sw];
            o_acc[dt]         = wmma_bf16(u4_to_v8bf16(vb), u4_to_v8bf16(pb1), o_acc[dt]);
        }
    }

    // ---- epilogue: publish l from dh == 0 to dh == 1 before inactive-lane exit ----
    if (dh == 0u) {
        const float l_ep       = l_part + __shfl_xor(l_part, 16, 32);
        smem.exch[hg][0][lane] = v4f32{l_ep, 0.0f, 0.0f, 0.0f};
    }
    q4_lds_barrier();
    if (!q_in) return;
    const float    l    = smem.exch[hg][0][lane][0];
    const float    inv  = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint64_t base = (uint64_t(t0 + trow) * nq + hq) * kHd;
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0    = (dh * 8u + dt) * 16u + hh * 8u;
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

// [P16-W14] test hook (MAGNETO_Q4_GQA_QPACK_W14): -1 = env / default (opt-in 0; MAGNETO_Q4_GQA_QPACK_W14=1 enables at T > 64),
// 0 = W12 handles every block, > 0 = qpack_w14 (also on the pinned W12 test path, any T).
void gqa_wmma_set_qpack_w14_override_for_test(int mode) {
    g_gqa_wmma_qpack_w14_override.store(mode, std::memory_order_relaxed);
}

// [P16-W14] number of k_gqa_sparse_wmma_qpack_w14 launches enqueued (counted at enqueue / capture time, not on replay).
uint64_t qwen4_gqa_qpack_w14_launches_for_test() {
    return g_gqa_qpack_w14_launches.load(std::memory_order_relaxed);
}

void qwen4_gqa_reset_w14_launches_for_test() {
    g_gqa_qpack_w14_launches.store(0u, std::memory_order_relaxed);
}

// [P16-W15] test hooks (MAGNETO_Q4_GQA_W15; declared in test_p16_w15_gqa_gdn.inc, the project header is not touched):
// -1 = env / default (on for the production default dispatch only: not on the pinned 7b test path, not with a W10 / W12
// test override), 0 = W12, > 0 = k_gqa_sparse_wmma_grouped_w15 wherever W12 would run (all KV modes). Host-side only: must
// not flip while a graph of the attention is alive.
void qwen4_gqa_set_w15_override_for_test(int mode) {
    g_gqa_wmma_w15_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// [P16-W15] number of k_gqa_sparse_wmma_grouped_w15 launches enqueued (counted at enqueue / capture time, not on replay).
uint64_t qwen4_gqa_w15_launches_for_test() {
    return g_gqa_w15_launches.load(std::memory_order_relaxed);
}

void qwen4_gqa_reset_w15_launches_for_test() {
    g_gqa_w15_launches.store(0u, std::memory_order_relaxed);
}

// [P16-W16] test hooks (MAGNETO_Q4_GQA_W16; declared in test_p16_w16_gqa_gdn.inc, the project header is not touched):
// -1 = env / default (on for the production default dispatch only: not on the pinned 7b test path, not with a W10 / W12 / W15
// test override), 0 = off (falls through to W15 / W12), > 0 = k_gqa_sparse_wmma_grouped_w16 (single launch)
// wherever W12 would run (all KV modes). Host-side only: must not flip while a graph of the attention is alive.
void qwen4_gqa_set_w16_override_for_test(int mode);
uint64_t qwen4_gqa_w16_launches_for_test();
void qwen4_gqa_reset_w16_launches_for_test();

void qwen4_gqa_set_w16_override_for_test(int mode) {
    g_gqa_wmma_w16_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// [P16-W16] number of k_gqa_sparse_wmma_grouped_w16 launches enqueued / captured, not replayed.
uint64_t qwen4_gqa_w16_launches_for_test() {
    return g_gqa_w16_launches.load(std::memory_order_relaxed);
}

void qwen4_gqa_reset_w16_launches_for_test() {
    g_gqa_w16_launches.store(0u, std::memory_order_relaxed);
}

// [P17-W17] test hooks (MAGNETO_Q4_GQA_W17; declared in test_p17_w2_attn_gdn.inc): -1 = env / default (on), 0 = W15 kernel,
// > 0 = W17 instantiation of the W15 kernel. Takes effect on the next launch (the dispatch re-reads it every call).
void qwen4_gqa_set_w17_override_for_test(int mode);
uint64_t qwen4_gqa_w17_launches_for_test();
void qwen4_gqa_reset_w17_launches_for_test();
uint64_t qwen4_gqa_w17_dense_launches_for_test();  // k_gqa_attn_wmma_w17 launches (dense Class F prefill)

uint64_t qwen4_gqa_w17_dense_launches_for_test() {
    return g_gqa_w17_dense_launches.load(std::memory_order_relaxed);
}

void qwen4_gqa_set_w17_override_for_test(int mode) {
    g_gqa_w17_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

uint64_t qwen4_gqa_w17_launches_for_test() {
    return g_gqa_w17_launches.load(std::memory_order_relaxed);
}

void qwen4_gqa_reset_w17_launches_for_test() {
    g_gqa_w17_launches.store(0u, std::memory_order_relaxed);
    g_gqa_w17_dense_launches.store(0u, std::memory_order_relaxed);
}

// [P23] test hooks (MAGNETO_Q4_PF_QSA_P23; declared in test_p23_w2_nonmoe.inc, no project header is touched): -1 = env / default
// (on), 0 = the W15 / W17 kernels, > 0 = k_gqa_sparse_wmma_grouped_p23 wherever the W15 slot is reached (pinned or production).
// Host-side only: must not flip while a graph of the attention is alive. The counter counts P23 enqueues / captures (not replays);
// the W15 / W17 counters keep counting the slot either way.
void     qwen4_gqa_set_pf_qsa_p23_override_for_test(int mode);
int      qwen4_gqa_get_pf_qsa_p23_override_for_test();
bool     qwen4_gqa_pf_qsa_p23_enabled_for_test();
uint64_t qwen4_gqa_pf_qsa_p23_launches_for_test();
void     qwen4_gqa_reset_pf_qsa_p23_launches_for_test();

void qwen4_gqa_set_pf_qsa_p23_override_for_test(int mode) {
    g_gqa_pf_qsa_p23_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int qwen4_gqa_get_pf_qsa_p23_override_for_test() { return g_gqa_pf_qsa_p23_override.load(std::memory_order_relaxed); }

bool qwen4_gqa_pf_qsa_p23_enabled_for_test() { return gqa_pf_qsa_p23_on(); }

uint64_t qwen4_gqa_pf_qsa_p23_launches_for_test() { return g_gqa_pf_qsa_p23_launches.load(std::memory_order_relaxed); }

void qwen4_gqa_reset_pf_qsa_p23_launches_for_test() { g_gqa_pf_qsa_p23_launches.store(0u, std::memory_order_relaxed); }

// [P27] MAGNETO_Q4_PF_QSA_P27 hooks (declared in qwen4_gqa_internal.hpp).
void qwen4_gqa_set_pf_qsa_p27_override_for_test(int mode) {
    g_gqa_pf_qsa_p27_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int      qwen4_gqa_get_pf_qsa_p27_override_for_test() { return g_gqa_pf_qsa_p27_override.load(std::memory_order_relaxed); }
bool     qwen4_gqa_pf_qsa_p27_env_enabled_for_test() { return gqa_pf_qsa_p27_env_enabled(); }
uint64_t qwen4_gqa_pf_qsa_p27_launches_for_test() { return g_gqa_pf_qsa_p27_launches.load(std::memory_order_relaxed); }
void     qwen4_gqa_reset_pf_qsa_p27_launches_for_test() { g_gqa_pf_qsa_p27_launches.store(0u, std::memory_order_relaxed); }

// [P30W2] MAGNETO_Q4_PF_QSA_P30W2 hooks (declared in qwen4_gqa_wmma.hpp).
void qwen4_gqa_set_pf_qsa_p30w2_override_for_test(int mode) {
    g_gqa_pf_qsa_p30w2_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
int qwen4_gqa_get_pf_qsa_p30w2_override_for_test() {
    return g_gqa_pf_qsa_p30w2_override.load(std::memory_order_relaxed);
}
bool qwen4_gqa_pf_qsa_p30w2_env_enabled_for_test() { return gqa_pf_qsa_p30w2_env_enabled(); }
uint64_t qwen4_gqa_pf_qsa_p30w2_launches_for_test() {
    return g_gqa_pf_qsa_p30w2_launches.load(std::memory_order_relaxed);
}
void qwen4_gqa_reset_pf_qsa_p30w2_launches_for_test() {
    g_gqa_pf_qsa_p30w2_launches.store(0u, std::memory_order_relaxed);
}

// [P24-W2] test hooks (MAGNETO_Q4_PF_QSA_BQ4_P24; declared in qwen4_gqa_internal.hpp):
// -1 = env / default (1 = bq4, 2 = bq8, 0 = P23 kBQ=16; unpinned production dispatch only), 0 = off (P23 / W15),
// 1 = bq4, 2 = bq8 (> 0 forces the chosen mode wherever the W15 slot is reached and geometry fits).
void qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(int mode) {
    const int norm = (mode < 0) ? -1 : ((mode == 2) ? 2 : ((mode != 0) ? 1 : 0));
    g_gqa_pf_qsa_bq4_p24_override.store(norm, std::memory_order_relaxed);
}

int qwen4_gqa_get_pf_qsa_bq4_p24_override_for_test() {
    return g_gqa_pf_qsa_bq4_p24_override.load(std::memory_order_relaxed);
}

int qwen4_gqa_pf_qsa_bq4_p24_env_mode_for_test() { return gqa_pf_qsa_bq4_p24_env_mode(); }

uint64_t qwen4_gqa_pf_qsa_bq4_p24_launches_for_test() {
    return g_gqa_pf_qsa_bq4_p24_launches.load(std::memory_order_relaxed);
}

uint64_t qwen4_gqa_pf_qsa_bq4_p24_mode_launches_for_test(int mode) {
    if (mode == 1) return g_gqa_pf_qsa_bq4_p24_mode1_launches.load(std::memory_order_relaxed);
    if (mode == 2) return g_gqa_pf_qsa_bq4_p24_mode2_launches.load(std::memory_order_relaxed);
    return 0u;
}

void qwen4_gqa_reset_pf_qsa_bq4_p24_launches_for_test() {
    g_gqa_pf_qsa_bq4_p24_launches.store(0u, std::memory_order_relaxed);
    g_gqa_pf_qsa_bq4_p24_mode1_launches.store(0u, std::memory_order_relaxed);
    g_gqa_pf_qsa_bq4_p24_mode2_launches.store(0u, std::memory_order_relaxed);
}

// [P20-W3] test hooks (MAGNETO_Q4_GQA_SPARSE_BQ32_P20; declared in test_p20_w3_gqa_gdn.inc): -1 = env / default (on, unpinned
// production dispatch only), 0 = off (W15 / W17 unchanged), > 0 = k_gqa_sparse_wmma_grouped_p20 wherever W15 would run (all KV
// modes). Host-side only: must not flip while a graph of the attention is alive. The counter counts enqueues / captures (not
// replays).
void     qwen4_gqa_set_sparse_bq32_p20_override_for_test(int mode);
uint64_t qwen4_gqa_sparse_bq32_p20_launches_for_test();
void     qwen4_gqa_reset_sparse_bq32_p20_launches_for_test();

void qwen4_gqa_set_sparse_bq32_p20_override_for_test(int mode) {
    g_gqa_p20_bq32_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

uint64_t qwen4_gqa_sparse_bq32_p20_launches_for_test() {
    return g_gqa_p20_bq32_launches.load(std::memory_order_relaxed);
}

void qwen4_gqa_reset_sparse_bq32_p20_launches_for_test() {
    g_gqa_p20_bq32_launches.store(0u, std::memory_order_relaxed);
}

// [P21-W1] test hooks (MAGNETO_Q4_GQA_SPLITD_P21; declared in qwen4_gqa_internal.hpp and test_p21_w1_gqa.inc): -1 = env /
// default (on, unpinned production dispatch only), 0 = off (W15 / W17 unchanged), > 0 = k_gqa_sparse_wmma_grouped_p21 wherever
// W15 / W17 would run and the geometry is supported (all KV modes). Host-side only: must not flip while a graph of the
// attention is alive. The counter counts enqueues / captures (not replays).
void qwen4_gqa_set_splitd_p21_override_for_test(int mode) {
    g_gqa_p21_splitd_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

uint64_t qwen4_gqa_splitd_p21_launches_for_test() {
    return g_gqa_p21_splitd_launches.load(std::memory_order_relaxed);
}

void qwen4_gqa_reset_splitd_p21_launches_for_test() {
    g_gqa_p21_splitd_launches.store(0u, std::memory_order_relaxed);
}

bool qwen4_gqa_splitd_p21_env_enabled_for_test() {
    return gqa_p21_splitd_env_enabled();
}

bool qwen4_gqa_splitd_p21_geometry_ok_for_test(uint32_t nq, uint32_t nkv) {
    return detail::gqa_splitd_p21_geometry_ok(nq, nkv);
}

// [P16-W12] test hook (MAGNETO_Q4_GQA_W12): -1 = env / default (on: W12 kernel), 0 = legacy 7b kernel, >0 = W12 kernel.
void gqa_wmma_set_w12_override_for_test(int mode) {
    g_gqa_wmma_w12_override.store(mode, std::memory_order_relaxed);
}

void gqa_wmma_set_7b_opt_override_for_test(int mode) {
    g_gqa_wmma_7b_opt_override.store(mode, std::memory_order_relaxed);
}

void gqa_wmma_set_9c_sq_lds_override_for_test(int mode) {
    g_gqa_wmma_9c_sq_lds_override.store(mode, std::memory_order_relaxed);
}

void gqa_wmma_set_9d_qcache_override_for_test(int mode) {
    g_gqa_wmma_9d_qcache_override.store(mode, std::memory_order_relaxed);
}

// [P16-W5] test hook (MAGNETO_Q4_GQA_W5_OPT): -1 = env / default (off: legacy 7b), 0 = legacy 7b kernel, >0 = W5 kernel.
void gqa_wmma_set_w5_opt_override_for_test(int mode) {
    g_gqa_wmma_w5_opt_override.store(mode, std::memory_order_relaxed);
}

// [P16-W10] test hook (MAGNETO_Q4_GQA_W10): -1 = env / default (off = 7b kernel), 0 = 7b kernel, >0 = W10 kernel.
void qwen4_gqa_set_w10_override_for_test(int mode) {
    g_gqa_wmma_w10_override.store(mode, std::memory_order_relaxed);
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
    if (a.kv_fp8 && a.kv_q8) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_gqa_wmma: kv_fp8 and kv_q8 are mutually exclusive");
    }
    if (ratio == 8u && gqa_w17_enabled()) {  // [P17-W17] 0-bit-identical dense kernel (8 waves = 8 query heads only)
#define MAGNETO_Q4_DENSE_W17(MODE)                                                                                    \
    hipLaunchKernelGGL(k_gqa_attn_wmma_w17<MODE>, dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate, a.k_cache,          \
                       a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot,     \
                       a.cu_seqlens, a.num_seqs, a.out, a.nq, a.nkv, a.k_scales, a.v_scales, a.scale_stride)
        if (a.kv_q8) {
            MAGNETO_Q4_DENSE_W17(2u);
        } else if (a.kv_fp8) {
            MAGNETO_Q4_DENSE_W17(1u);
        } else {
            MAGNETO_Q4_DENSE_W17(0u);
        }
#undef MAGNETO_Q4_DENSE_W17
        g_gqa_w17_dense_launches.fetch_add(1u, std::memory_order_relaxed);
    } else if (a.kv_q8) {
        hipLaunchKernelGGL(k_gqa_attn_wmma<2u>, dim3(gx, a.nkv), dim3(ratio * 32u), 0, st, a.q, a.gate, a.k_cache,
                           a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot,
                           a.cu_seqlens, a.num_seqs, a.out, a.nq, a.nkv, a.k_scales, a.v_scales, a.scale_stride);
    } else if (a.kv_fp8) {
        hipLaunchKernelGGL(k_gqa_attn_wmma<1u>, dim3(gx, a.nkv), dim3(ratio * 32u), 0, st, a.q, a.gate, a.k_cache,
                           a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot,
                           a.cu_seqlens, a.num_seqs, a.out, a.nq, a.nkv, a.k_scales, a.v_scales, a.scale_stride);
    } else {
        hipLaunchKernelGGL(k_gqa_attn_wmma<0u>, dim3(gx, a.nkv), dim3(ratio * 32u), 0, st, a.q, a.gate, a.k_cache,
                           a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot,
                           a.cu_seqlens, a.num_seqs, a.out, a.nq, a.nkv, a.k_scales, a.v_scales, a.scale_stride);
    }
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string("k_gqa_attn_wmma failed: ") + (name ? name : "unknown"));
}

namespace {

// The whole sparse-QSA dispatch tree, instantiated once per KV element type (kMode 0 = BF16, the pre-existing call
// sequence; 1 = FP8 E4M3; 2 = symmetric INT8). `Q4_SPARSE_LAUNCH` appends the scale arguments to every kernel launch.
template <uint32_t kMode>
Status gqa_sparse_wmma_run_t(const GqaSparseWmmaArgs& a) {
    const auto st = static_cast<hipStream_t>(a.stream);
    // Direct (template-id) kernel launches like every other launch in the repo; the FP8 scale args are appended last.
#define Q4_SPARSE_LAUNCH(kern, ...) hipLaunchKernelGGL(kern, __VA_ARGS__, a.k_scales, a.v_scales, a.scale_stride)
    if (a.cu_seqlens != nullptr && a.num_seqs > 0u) {
        const uint32_t chunks = (a.num_tokens + kBQ - 1u) / kBQ + a.num_seqs;
        const uint32_t gx     = moe_grid_avoid_stall(a.nkv, chunks, 8u);
        const int      ov_7b  = g_gqa_wmma_7b_opt_override.load(std::memory_order_relaxed);
        const int      ov_9c  = g_gqa_wmma_9c_sq_lds_override.load(std::memory_order_relaxed);
        const int      ov_9d  = g_gqa_wmma_9d_qcache_override.load(std::memory_order_relaxed);
        const int      ov_w10 = g_gqa_wmma_w10_override.load(std::memory_order_relaxed);
        const int      ov_w12 = g_gqa_wmma_w12_override.load(std::memory_order_relaxed);
        // [P16-W5] the 7b grouped sparse QSA launch: the unchanged 7b kernel (default) or the W5 kernel (opt-in: MAGNETO_Q4_GQA_W5_OPT=1).
        // `pinned` = reached through the explicit 7b test override (gqa_wmma_set_7b_opt_override_for_test): that path keeps the
        // legacy 7b kernel unless gqa_wmma_set_w5_opt_override_for_test(1) opts in, so the existing bitwise / 1e-4 comparisons of
        // 7b vs 9c / 9d (test_qwen4_kernels_gpu.cpp) keep comparing the same math. The production (env-default) path also uses the legacy 7b kernel unless W5 is opted in.
        const auto launch_7b = [&](bool pinned) {
            const bool use_w5 = pinned ? (g_gqa_wmma_w5_opt_override.load(std::memory_order_relaxed) > 0) : gqa_w5_opt_enabled();
            if (use_w5) {
                Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_w5<kMode>), dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate,
                                   a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride,
                                   a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride,
                                   a.out, a.nq, a.nkv);
            } else if (pinned ? (ov_w10 > 0) : gqa_w10_enabled()) {
                Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_w10<kMode>), dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate,
                                   a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride,
                                   a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride,
                                   a.out, a.nq, a.nkv);
            } else if (ov_w12 > 0 || (ov_w12 < 0 && gqa_w12_enabled())) {
                // [P16-W14] BF16 KV: exact-dense 16-token groups stay on W12 (kSkipSparse: sparse blocks exit right
                // after the s_dense broadcast); every sparse group goes to the 2-token Q-packed kernel. The two grids
                // write disjoint tokens, so the launch order is irrelevant. Activation: the test override (> 0) always;
                // otherwise ONLY the production default dispatch (not the pinned test path, no W10 / W12 test override)
                // with MAGNETO_Q4_GQA_QPACK_W14=1 (opt-in) and T > 64. Everything else is plain W12.
                if constexpr (kMode == 0u) {
                    const int  ov_qp      = g_gqa_wmma_qpack_w14_override.load(std::memory_order_relaxed);
                    const bool use_qpack  = (ov_qp > 0) ||
                                            (ov_qp < 0 && q4_gqa_qpack_w14_enabled() && !pinned && ov_w12 < 0 &&
                                             ov_w10 < 0 && a.num_tokens > 64u);
                    if (use_qpack && a.nq == kGqaSparseWmmaRatio * a.nkv && a.sel != nullptr &&
                        a.sel_count != nullptr) {
                        // Upper bound of sum_s ceil(len_s / 2) from host shapes only (HipGraph-invariant); the extra
                        // blocks (and the stall padding) walk past cu_seqlens and return immediately.
                        const uint32_t pairs    = (a.num_tokens + 1u) / 2u + a.num_seqs;
                        const uint32_t gx_qpack = moe_grid_avoid_stall(a.nkv, pairs, 4u);
                        Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_w12<kMode>), dim3(gx, a.nkv), dim3(256), 0, st,
                                         a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                         a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count,
                                         a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv, 1u);
                        hipLaunchKernelGGL(k_gqa_sparse_wmma_qpack_w14, dim3(gx_qpack, a.nkv), dim3(128), 0, st, a.q,
                                           a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                           a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count,
                                           a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                        g_gqa_qpack_w14_launches.fetch_add(1u, std::memory_order_relaxed);
                        return;
                    }
                }
                // [P16-W16] kBK = 64 kernel, one launch (exact-dense blocks handled inside). Activation: the test override (> 0) always; otherwise ONLY the
                // production default dispatch (not the pinned 7b path, no W10 / W12 / W15 test override) with
                // MAGNETO_Q4_GQA_W16 != "0"; override 0 / env "0" fall through to W15.
                const int  ov_w16  = g_gqa_wmma_w16_override.load(std::memory_order_relaxed);
                const bool use_w16 = (ov_w16 > 0) ||
                                     (ov_w16 < 0 && gqa_w16_env_enabled() && !pinned && ov_w12 < 0 && ov_w10 < 0 &&
                                      g_gqa_wmma_w15_override.load(std::memory_order_relaxed) < 0);
                if (use_w16) {
                    Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_w16<kMode>), dim3(gx, a.nkv), dim3(256), 0, st, a.q,
                                     a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                     a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs,
                                     a.sel_stride, a.out, a.nq, a.nkv);
                    g_gqa_w16_launches.fetch_add(1u, std::memory_order_relaxed);
                    return;
                }
                // [P16-W15] W12 + V^T register prefetch + log2-domain exp2f on sparse blocks (dense blocks: W12 bits).
                // Activation (the W14 rule): the test override (> 0) always; otherwise ONLY the production default
                // dispatch (not the pinned 7b test path, no W10 / W12 test override) with MAGNETO_Q4_GQA_W15 != "0".
                const int  ov_w15  = g_gqa_wmma_w15_override.load(std::memory_order_relaxed);
                const bool use_w15 = (ov_w15 > 0) ||
                                     (ov_w15 < 0 && gqa_w15_env_enabled() && !pinned && ov_w12 < 0 && ov_w10 < 0);
                if (use_w15) {
                    // [P20-W3] 32-token grouped kernel in the W15 slot (16 waves / 512 threads, one K / V tile per 32 tokens).
                    // Activation: the test override (> 0) always (also on a pinned / forced-W15 dispatch, so tests can flip
                    // ONLY P20); otherwise ONLY the production default dispatch (not the pinned 7b path, no W10 / W12 / W15 /
                    // W17 test override) with MAGNETO_Q4_GQA_SPARSE_BQ32_P20 != "0". Override 0 / env "0": W15 / W17 below,
                    // untouched (their launch counters included).
                    const int  ov_p20  = g_gqa_p20_bq32_override.load(std::memory_order_relaxed);
                    const bool use_p20 = (ov_p20 > 0) ||
                                         (ov_p20 < 0 && gqa_p20_bq32_env_enabled() && !pinned && ov_w12 < 0 && ov_w10 < 0 &&
                                          ov_w15 < 0 && g_gqa_w17_override.load(std::memory_order_relaxed) < 0);
                    if (use_p20) {
                        // Upper bound of sum_s ceil(len_s / 32) from host shapes only (HipGraph-invariant); 16 waves per block.
                        const uint32_t chunks32 = (a.num_tokens + kBQ32 - 1u) / kBQ32 + a.num_seqs;
                        const uint32_t gx32     = moe_grid_avoid_stall(a.nkv, chunks32, kP20Waves);
                        Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_p20<kMode>), dim3(gx32, a.nkv), dim3(kP20Waves * 32u), 0,
                                         st, a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                         a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count,
                                         a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                        g_gqa_p20_bq32_launches.fetch_add(1u, std::memory_order_relaxed);
                        return;
                    }
                    // [P21-W1] split-D kernel in the W15 slot (2 waves per Q head, Q resident in VGPRs; 4 heads / 8 waves per
                    // workgroup, grid y = nkv * ratio / 4). Activation (the P20 rule): the test override (> 0) always (also on
                    // a pinned / forced-W15 dispatch, so tests can flip ONLY P21); otherwise ONLY the production default
                    // dispatch (not the pinned 7b path, no W10 / W12 / W15 / W17 / P20 test override) with
                    // MAGNETO_Q4_GQA_SPLITD_P21 != "0". Unsupported geometry (ratio < 4, ratio % 4 != 0, grid y > 65535) and
                    // override 0 / env "0" fall through to W15 / W17 below, untouched (their launch counters included). An
                    // active P20 keeps precedence. kW17 (heaviest-first order) follows gqa_w17_enabled() exactly like W15.
                    const int  ov_p21  = g_gqa_p21_splitd_override.load(std::memory_order_relaxed);
                    const bool use_p21 = gqa_splitd_p21_geometry_ok(a.nq, a.nkv) &&
                                         ((ov_p21 > 0) ||
                                          (ov_p21 < 0 && gqa_p21_splitd_env_enabled() && !pinned && ov_w12 < 0 &&
                                           ov_w10 < 0 && ov_w15 < 0 && ov_p20 < 0 &&
                                           g_gqa_w17_override.load(std::memory_order_relaxed) < 0));
                    if (use_p21) {
                        // Fixed grid from host shapes only (HipGraph-invariant): nq / 4 = nkv * (ratio / 4) rows, the W15 chunk
                        // upper bound per row, stall-avoided for 8 waves per block; the extra blocks exit block-uniformly.
                        const uint32_t gy21 = a.nq / kP21Heads;
                        const uint32_t gx21 = moe_grid_avoid_stall(gy21, chunks, kP21Waves);
                        if (gqa_w17_enabled()) {
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_p21<kMode, true>), dim3(gx21, gy21),
                                             dim3(kP21Waves * 32u), 0, st, a.q, a.gate, a.k_cache, a.v_cache, a.page_table,
                                             a.max_pages, a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens,
                                             a.sel, a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                        } else {
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_p21<kMode, false>), dim3(gx21, gy21),
                                             dim3(kP21Waves * 32u), 0, st, a.q, a.gate, a.k_cache, a.v_cache, a.page_table,
                                             a.max_pages, a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens,
                                             a.sel, a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                        }
                        g_gqa_p21_splitd_launches.fetch_add(1u, std::memory_order_relaxed);
                        return;
                    }
                    // [P24-W2] Low-BQ grouped sparse QSA (MAGNETO_Q4_PF_QSA_BQ4_P24: default 1 = kBQ=4, 2 = kBQ=8, 0 = P23).
                    // Single-launch HipGraph-invariant kernel covering both exact-dense (pos <= 2050 && sel_count == pos + 1)
                    // and sparse blocks. Precedence: test override (> 0) always when geometry fits (nq == 8 * nkv, hd == 256,
                    // sel && sel_count != nullptr); otherwise ONLY on unpinned production default dispatch (no pinned 7b or
                    // W10 / W12 / W15 / W17 / P20 / P21 / P23 override).
                    const int  ov_p24   = g_gqa_pf_qsa_bq4_p24_override.load(std::memory_order_relaxed);
                    const bool p24_geom = (a.nq == kGqaSparseWmmaRatio * a.nkv) && (kHd == 256u) &&
                                          (a.sel != nullptr) && (a.sel_count != nullptr);
                    const int  p24_mode =
                        p24_geom
                            ? ((ov_p24 > 0)
                                   ? ov_p24
                                   : ((ov_p24 < 0 && !pinned && ov_w12 < 0 && ov_w10 < 0 && ov_w15 < 0 && ov_p20 < 0 &&
                                       ov_p21 < 0 && g_gqa_w17_override.load(std::memory_order_relaxed) < 0 &&
                                       g_gqa_pf_qsa_p23_override.load(std::memory_order_relaxed) < 0)
                                          ? gqa_pf_qsa_bq4_p24_env_mode()
                                          : 0))
                            : 0;
                    if (p24_mode == 1) {
                        const uint32_t chunks4 = (a.num_tokens + kBQ4 - 1u) / kBQ4 + a.num_seqs;
                        const uint32_t gx4     = moe_grid_avoid_stall(a.nkv, chunks4, 4u);
                        if (gqa_w17_enabled()) {
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_bq4_p24<kMode, true>), dim3(gx4, a.nkv), dim3(128), 0,
                                             st, a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages,
                                             a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel,
                                             a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                        } else {
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_bq4_p24<kMode, false>), dim3(gx4, a.nkv), dim3(128), 0,
                                             st, a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages,
                                             a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel,
                                             a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                        }
                        g_gqa_pf_qsa_bq4_p24_launches.fetch_add(1u, std::memory_order_relaxed);
                        g_gqa_pf_qsa_bq4_p24_mode1_launches.fetch_add(1u, std::memory_order_relaxed);
                        return;
                    }
                    if (p24_mode == 2) {
                        const uint32_t chunks8 = (a.num_tokens + kBQ8 - 1u) / kBQ8 + a.num_seqs;
                        const uint32_t gx8     = moe_grid_avoid_stall(a.nkv, chunks8, 8u);
                        if (gqa_w17_enabled()) {
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_bq8_p24<kMode, true>), dim3(gx8, a.nkv), dim3(256), 0,
                                             st, a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages,
                                             a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel,
                                             a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                        } else {
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_bq8_p24<kMode, false>), dim3(gx8, a.nkv), dim3(256), 0,
                                             st, a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages,
                                             a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel,
                                             a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                        }
                        g_gqa_pf_qsa_bq4_p24_launches.fetch_add(1u, std::memory_order_relaxed);
                        g_gqa_pf_qsa_bq4_p24_mode2_launches.fetch_add(1u, std::memory_order_relaxed);
                        return;
                    }
                    // [P27] MAGNETO_Q4_PF_QSA_P27: exact-dense 16-token blocks on P23<.., kDenseOnly> (bit-identical), sparse chunks
                    // on k_gqa_sparse_wmma_bq8_p27 (two 8-token union blocks each). Activation (the P24 rule): the test override
                    // (> 0) always when the geometry fits; otherwise ONLY the unpinned production default dispatch (no pinned 7b /
                    // W10 / W12 / W15 / W17 / P20 / P21 / P23 / BQ4_P24 test override). The W15 / W17 slot counters keep counting.
                    const int  ov_p27   = g_gqa_pf_qsa_p27_override.load(std::memory_order_relaxed);
                    const bool p27_geom = (a.nq == kGqaSparseWmmaRatio * a.nkv) && (a.sel != nullptr) && (a.sel_count != nullptr);
                    const bool use_p27  =
                        p27_geom && ((ov_p27 > 0) ||
                                     (ov_p27 < 0 && gqa_pf_qsa_p27_env_enabled() && !pinned && ov_w12 < 0 && ov_w10 < 0 &&
                                      ov_w15 < 0 && ov_p20 < 0 && ov_p21 < 0 && ov_p24 < 0 &&
                                      g_gqa_w17_override.load(std::memory_order_relaxed) < 0 &&
                                      g_gqa_pf_qsa_p23_override.load(std::memory_order_relaxed) < 0));
                    if (use_p27) {
                        // Upper bound of 2 x sum_s ceil(len_s / 16) from host shapes only (HipGraph-invariant); 8 waves per block.
                        const uint32_t gx27 = moe_grid_avoid_stall(a.nkv, 2u * chunks, 8u);
                        if (gqa_w17_enabled()) {
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_p23<kMode, true, true>), dim3(gx, a.nkv), dim3(256), 0,
                                             st, a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                             a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count,
                                             a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_bq8_p27<kMode, true>), dim3(gx27, a.nkv), dim3(256), 0, st,
                                             a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                             a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count,
                                             a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                            g_gqa_w17_launches.fetch_add(1u, std::memory_order_relaxed);
                        } else {
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_p23<kMode, false, true>), dim3(gx, a.nkv), dim3(256), 0,
                                             st, a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                             a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count,
                                             a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_bq8_p27<kMode, false>), dim3(gx27, a.nkv), dim3(256), 0, st,
                                             a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                             a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count,
                                             a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                        }
                        g_gqa_pf_qsa_p27_launches.fetch_add(1u, std::memory_order_relaxed);
                        g_gqa_w15_launches.fetch_add(1u, std::memory_order_relaxed);
                        return;
                    }
                    // [P30W2] MAGNETO_Q4_PF_QSA_P30W2 (default 1; exactly "0" disables): exact-dense 16-token chunks on
                    // P23<.., kDenseOnly> (bit-identical), sparse chunks on k_gqa_sparse_wmma_bq8_p30w2 (bitmap-union 8-token
                    // blocks). Activation: the test override (> 0) always when the geometry fits; otherwise ONLY the unpinned
                    // production default dispatch (no pinned 7b / W10 / W12 / W15 / W17 / P20 / P21 / BQ4_P24 / P23 / P27 test
                    // override). Same grids as P27 (HipGraph-invariant host shapes); the W15 / W17 slot counters keep counting.
                    const int  ov_p30w2  = g_gqa_pf_qsa_p30w2_override.load(std::memory_order_relaxed);
                    const bool use_p30w2 =
                        p27_geom && ((ov_p30w2 > 0) ||
                                     (ov_p30w2 < 0 && gqa_pf_qsa_p30w2_env_enabled() && !pinned && ov_w12 < 0 &&
                                      ov_w10 < 0 && ov_w15 < 0 && ov_p20 < 0 && ov_p21 < 0 && ov_p24 < 0 && ov_p27 < 0 &&
                                      g_gqa_w17_override.load(std::memory_order_relaxed) < 0 &&
                                      g_gqa_pf_qsa_p23_override.load(std::memory_order_relaxed) < 0));
                    if (use_p30w2) {
                        // Upper bound of 2 x sum_s ceil(len_s / 16) from host shapes only; 8 waves per block (stall-avoided).
                        const uint32_t gx30 = moe_grid_avoid_stall(a.nkv, 2u * chunks, 8u);
                        if (gqa_w17_enabled()) {
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_p23<kMode, true, true>), dim3(gx, a.nkv), dim3(256), 0,
                                             st, a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                             a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count,
                                             a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_bq8_p30w2<kMode, true>), dim3(gx30, a.nkv), dim3(256), 0, st,
                                             a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                             a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count,
                                             a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                            g_gqa_w17_launches.fetch_add(1u, std::memory_order_relaxed);
                        } else {
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_p23<kMode, false, true>), dim3(gx, a.nkv), dim3(256), 0,
                                             st, a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                             a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count,
                                             a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_bq8_p30w2<kMode, false>), dim3(gx30, a.nkv), dim3(256), 0, st,
                                             a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                             a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count,
                                             a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                        }
                        g_gqa_pf_qsa_p30w2_launches.fetch_add(1u, std::memory_order_relaxed);
                        g_gqa_w15_launches.fetch_add(1u, std::memory_order_relaxed);
                        return;
                    }
                    if (gqa_pf_qsa_p23_on()) {
                        // [P23] software-pipelined W15 / W17 in the same slot (0-bit-diff; next-tile key table + K registers
                        // prefetched during the current tile). The W15 / W17 counters keep counting the slot.
                        if (gqa_w17_enabled()) {
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_p23<kMode, true>), dim3(gx, a.nkv), dim3(256), 0, st,
                                             a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                             a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count,
                                             a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                            g_gqa_w17_launches.fetch_add(1u, std::memory_order_relaxed);
                        } else {
                            Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_p23<kMode, false>), dim3(gx, a.nkv), dim3(256), 0, st,
                                             a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                             a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count,
                                             a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                        }
                        g_gqa_pf_qsa_p23_launches.fetch_add(1u, std::memory_order_relaxed);
                        g_gqa_w15_launches.fetch_add(1u, std::memory_order_relaxed);
                        return;
                    }
                    if (gqa_w17_enabled()) {  // [P17-W17] bit-identical to W15, heaviest-first block order
                        Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_w15<kMode, true>), dim3(gx, a.nkv), dim3(256), 0, st,
                                         a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                         a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count,
                                         a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                        g_gqa_w17_launches.fetch_add(1u, std::memory_order_relaxed);
                    } else {
                        Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_w15<kMode, false>), dim3(gx, a.nkv), dim3(256), 0, st,
                                         a.q, a.gate, a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens,
                                         a.page_stride, a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count,
                                         a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
                    }
                    g_gqa_w15_launches.fetch_add(1u, std::memory_order_relaxed);
                    return;
                }
                // [P16-W12] default: 0-bit-identical to 7b (MAGNETO_Q4_GQA_W12=0 / override 0 = legacy 7b kernel).
                Q4_SPARSE_LAUNCH((k_gqa_sparse_wmma_grouped_w12<kMode>), dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate,
                                   a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride,
                                   a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride,
                                   a.out, a.nq, a.nkv, 0u);
            } else {
                Q4_SPARSE_LAUNCH(k_gqa_sparse_wmma_grouped_7b<kMode>, dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate,
                                   a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride,
                                   a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride,
                                   a.out, a.nq, a.nkv);
            }
        };
        if (ov_9d > 0) {
            Q4_SPARSE_LAUNCH(k_gqa_sparse_wmma_grouped_9d<kMode>, dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate,
                               a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos,
                               a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq,
                               a.nkv);
        } else if (ov_9c > 0) {
            const uint32_t gx_9c = moe_grid_avoid_stall(a.nkv * 2u, chunks, 4u);
            Q4_SPARSE_LAUNCH(k_gqa_sparse_wmma_grouped_9c<kMode>, dim3(gx_9c, a.nkv * 2u), dim3(128), 0, st, a.q, a.gate,
                               a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos,
                               a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq,
                               a.nkv);
        } else if (ov_7b >= 0) {
            if (ov_7b != 0) {
                launch_7b(true);
            } else {
                Q4_SPARSE_LAUNCH(k_gqa_sparse_wmma_grouped<kMode>, dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate,
                                   a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride,
                                   a.tok_pos, a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride,
                                   a.out, a.nq, a.nkv);
            }
        } else if ((ov_w10 >= 0 || ov_w12 >= 0) && ov_9d <= 0 && ov_9c <= 0 && ov_7b < 0) {
            launch_7b(false);
        } else if (ov_9d < 0 && ov_7b < 0 && ov_9c < 0 && gqa_qsa_9c_sq_lds_enabled()) {
            const uint32_t gx_9c = moe_grid_avoid_stall(a.nkv * 2u, chunks, 4u);
            Q4_SPARSE_LAUNCH(k_gqa_sparse_wmma_grouped_9c<kMode>, dim3(gx_9c, a.nkv * 2u), dim3(128), 0, st, a.q, a.gate,
                               a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos,
                               a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq,
                               a.nkv);
        } else if (ov_9d < 0 && ov_7b < 0 && ov_9c < 0 && gqa_qsa_9d_qcache_enabled()) {
            Q4_SPARSE_LAUNCH(k_gqa_sparse_wmma_grouped_9d<kMode>, dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate,
                               a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos,
                               a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq,
                               a.nkv);
        } else if (ov_9c != 0 && gqa_qsa_9c_sq_lds_enabled()) {
            const uint32_t gx_9c = moe_grid_avoid_stall(a.nkv * 2u, chunks, 4u);
            Q4_SPARSE_LAUNCH(k_gqa_sparse_wmma_grouped_9c<kMode>, dim3(gx_9c, a.nkv * 2u), dim3(128), 0, st, a.q, a.gate,
                               a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos,
                               a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq,
                               a.nkv);
        } else if (gqa_sparse_opt_enabled()) {
            Q4_SPARSE_LAUNCH(k_gqa_sparse_wmma_grouped_opt<kMode>, dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate,
                               a.k_cache, a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos,
                               a.tok_slot, a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq,
                               a.nkv);
        } else if (gqa_qsa_7b_opt_enabled()) {
            launch_7b(false);
        } else {
            Q4_SPARSE_LAUNCH(k_gqa_sparse_wmma_grouped<kMode>, dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate, a.k_cache,
                               a.v_cache, a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot,
                               a.cu_seqlens, a.sel, a.sel_count, a.num_seqs, a.sel_stride, a.out, a.nq, a.nkv);
        }
    } else {
        const uint32_t gx = moe_grid_avoid_stall(a.nkv, a.num_tokens, 8u);
        Q4_SPARSE_LAUNCH(k_gqa_sparse_wmma<kMode>, dim3(gx, a.nkv), dim3(256), 0, st, a.q, a.gate, a.k_cache, a.v_cache,
                           a.page_table, a.max_pages, a.page_tokens, a.page_stride, a.tok_pos, a.tok_slot, a.sel,
                           a.sel_count, a.num_tokens, a.sel_stride, a.out, a.nq, a.nkv);
    }
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string("k_gqa_sparse_wmma failed: ") + (name ? name : "unknown"));
}
#undef Q4_SPARSE_LAUNCH

} // namespace

Status gqa_sparse_wmma_run(const GqaSparseWmmaArgs& a) {
    if (a.num_tokens == 0u) return Status::Ok();
    if (a.nkv == 0u || a.nq != kGqaSparseWmmaRatio * a.nkv || a.nkv > 65535u) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_gqa_wmma: sparse WMMA requires nq == 8 * nkv");
    }
    if (a.kv_fp8 && a.kv_q8) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4_gqa_wmma: kv_fp8 and kv_q8 are mutually exclusive");
    }
    if (a.kv_q8) return gqa_sparse_wmma_run_t<2u>(a);
    return a.kv_fp8 ? gqa_sparse_wmma_run_t<1u>(a) : gqa_sparse_wmma_run_t<0u>(a);
}

} // namespace detail
} // namespace magneto::qwen4
