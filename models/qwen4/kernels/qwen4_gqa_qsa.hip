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
//   k_qsa_score_w12    : prefill (T >= 16) variant: 32-token x 64-group BF16 WMMA tiles over LDS-staged keys
//                        (MAGNETO_Q4_GQA_W12, default 1).
//   k_qsa_select       : deterministic top-k by (score desc, group asc) via a 4-pass 8-bit radix threshold select +
//                        index-bound tie search + ordered block-scan compaction (all LDS-only).
//
// 1-byte KV (opt-in, PagedKvView::kv_fp8 / kv_q8): k_gqa_qk_norm_rope / k_gqa_attn_split / k_gqa_attn_ref are
// templated on `kKvMode` (0 = BF16, 1 = FP8 E4M3, 2 = symmetric INT8). The write path quantizes K / V with one F32
// scale per (token, kv head) (wave32 amax, no LDS; FP8: OCP E4M3, scale = amax / 448; INT8: codes in [-127, 127],
// scale = amax / 127, non-finite -> 0); the read paths dequantize (code * scale -> BF16, RNE) into the unchanged BF16
// LDS / register layouts, so the FP32-accumulate math is identical. kKvMode == 0 instantiates exactly the original
// BF16 code; modes 1 and 2 share the row / scale layout (`kKvMode != 0u`), only the codec differs.
//
// Lane layouts: the norm/RoPE kernels give lane l the dims {l + 32 m} so each RoPE pair (i, i + 32) is
// lane-local; the attention/score kernels give lane l a contiguous dim slice for 16 B / 8 B loads.
// No kernel holds a dynamically indexed private array (PRIV = 0); block-level exchange is LDS-only.

#include "qwen4_gdn.hpp"  // [P25] tree descriptor layout (kQ4TreeOff*) + tree launcher declarations
#include "qwen4_gqa_internal.hpp"
#include "qwen4_gqa_qsa.hpp"  // [P29-W6] MAGNETO_Q4_GQA_QSA_T16_P29W6 hooks

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <type_traits>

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

// ---- FP8 (OCP E4M3) paged KV helpers ---------------------------------------------------------------------------
// FP8 K / V rows are kGqaHd bytes (1 B / element); each (page, row, kvh) has ONE F32 scale at float index
// page * scale_stride + row * nkv + kvh in the K / V scale slabs (scale_stride = scale_page_stride_bytes / 4).
// The BF16 helpers above are untouched, so kv_fp8 == false generates exactly the same code as before.
__device__ __forceinline__ void kv_loc_fp8(const int32_t* page_table, uint32_t max_pages, int32_t slot, int32_t pos,
                                           uint32_t page_tokens, uint64_t page_stride, uint64_t scale_stride,
                                           uint32_t nkv, uint32_t kvh, uint64_t& off, uint64_t& sidx) {
    const int32_t  page = page_table[uint64_t(slot) * max_pages + uint32_t(pos) / page_tokens];
    const uint32_t row  = uint32_t(pos) % page_tokens;
    const uint64_t ri   = uint64_t(row) * nkv + kvh;
    off                 = uint64_t(page) * page_stride + ri * kGqaHd;
    sidx                = uint64_t(page) * scale_stride + ri;
}

// 8 E4M3 bytes (byte j = element j) * scale -> 8 BF16 (RNE), packed exactly like a 16 B BF16 load of the same 8
// elements (lo half = element 2i). The fp32 product is rounded once to BF16, so the downstream FP32 math sees the
// same BF16 operands as the BF16 path.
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

// Per-(token, kv head) quantization scale: max(amax / 448, 1e-12). `amax` must already exclude non-finite values.
__device__ __forceinline__ float kv_fp8_scale(float amax) {
    return fmaxf(amax / detail::kKvE4m3Max, detail::kKvScaleMin);
}

// ---- Symmetric INT8 (Q8) paged KV helpers (same row / scale layout as FP8) ------------------------------------------
// Per-(token, kv head) scale: max(amax * (1 / 127), 1e-12). `amax` must already exclude non-finite values.
__device__ __forceinline__ float kv_q8_scale(float amax) { return fmaxf(amax * (1.0f / 127.0f), detail::kKvScaleMin); }

// Code of one element: x / scale rounded to nearest-even and clamped to [-127, 127], returned as the zero-extended
// int8 bit pattern. Non-finite x encodes to 0 (the caller's amax already ignored it). The clamp runs on the finite
// quotient BEFORE the int conversion, so the conversion never sees NaN / out-of-range values.
__device__ __forceinline__ uint32_t kv_q8_code(float x, float scale) {
    const float xf = kernels::ink_isfinite(x) ? x : 0.0f;
    const float r  = fminf(fmaxf(xf / scale, -127.0f), 127.0f);
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(r))));
}

// [P14b] (kv_q8_store_row, the strided-layout INT8 row store, is gone: k_gqa_qk_norm_rope now holds 8 contiguous
// dims per lane and stores each 1 B K / V row as one 8 B word per lane.)

// 8 codes (low byte of each, element j = byte j) packed into one little-endian uint2.
__device__ __forceinline__ uint2 kv_pack8_codes(const uint32_t (&c)[8]) {
    return make_uint2((c[0] & 0xFFu) | ((c[1] & 0xFFu) << 8) | ((c[2] & 0xFFu) << 16) | ((c[3] & 0xFFu) << 24),
                      (c[4] & 0xFFu) | ((c[5] & 0xFFu) << 8) | ((c[6] & 0xFFu) << 16) | ((c[7] & 0xFFu) << 24));
}

// 8 floats -> 8 BF16 (f2bf_rne each, element j = half j) as one uint4.
__device__ __forceinline__ uint4 bf_pack8_rne(const float (&x)[8]) {
    return make_uint4(uint32_t(f2bf_rne(x[0])) | (uint32_t(f2bf_rne(x[1])) << 16),
                      uint32_t(f2bf_rne(x[2])) | (uint32_t(f2bf_rne(x[3])) << 16),
                      uint32_t(f2bf_rne(x[4])) | (uint32_t(f2bf_rne(x[5])) << 16),
                      uint32_t(f2bf_rne(x[6])) | (uint32_t(f2bf_rne(x[7])) << 16));
}

// uint4 of 8 BF16 -> 8 floats (element j = half j).
__device__ __forceinline__ void bf_unpack8(uint4 u, float (&x)[8]) {
    x[0] = bf_lo(u.x);
    x[1] = bf_hi(u.x);
    x[2] = bf_lo(u.y);
    x[3] = bf_hi(u.y);
    x[4] = bf_lo(u.z);
    x[5] = bf_hi(u.z);
    x[6] = bf_lo(u.w);
    x[7] = bf_hi(u.w);
}

// 8 symmetric INT8 bytes (byte j = element j, two's complement) * scale -> 8 BF16 (RNE), packed exactly like
// kv_dequant8 (and like a 16 B BF16 load of the same 8 elements). int8 -> f32 is exact; the single fp32 product is
// rounded once to BF16 by the same bf_pack2 the FP8 path uses.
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

// Mode-dispatched 8-byte dequant (kKvMode: 1 = FP8 E4M3, 2 = symmetric INT8).
template <uint32_t kKvMode>
__device__ __forceinline__ uint4 kv_dequant8_m(uint2 raw, float scale) {
    if constexpr (kKvMode == 2u) {
        return kv_dequant8_q8(raw, scale);
    } else {
        return kv_dequant8(raw, scale);
    }
}

// ---- WHT-128 K8/V4 (`--kv-dtype wht-q4`, kKvMode == 3u; matches armature::cache::WhtKvCodec(K8V4) byte-for-byte) ----
// In-register normalized Sylvester Block-128 WHT (H_128 / sqrt(128)) simultaneously on both 128-element halves
// [0..127] (lanes 0..15) and [128..255] (lanes 16..31) of a 256-dim head (each lane owns 8 contiguous elements).
// Exact butterfly stage order (len = 1, 2, 4, 8, 16, 32, 64) matches `armature::cache::wht128`. Zero LDS, zero spills.
__device__ __forceinline__ void wht128_256_wave32(float (&x)[8], uint32_t lane) {
    {
        const float a0 = x[0] + x[1], a1 = x[0] - x[1];
        const float a2 = x[2] + x[3], a3 = x[2] - x[3];
        const float a4 = x[4] + x[5], a5 = x[4] - x[5];
        const float a6 = x[6] + x[7], a7 = x[6] - x[7];
        const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
        x[0] = b0 + b4;
        x[1] = b1 + b5;
        x[2] = b2 + b6;
        x[3] = b3 + b7;
        x[4] = b0 - b4;
        x[5] = b1 - b5;
        x[6] = b2 - b6;
        x[7] = b3 - b7;
    }
#pragma unroll
    for (uint32_t off = 1u; off <= 8u; off <<= 1u) {
        const bool hi = (lane & off) != 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float p = __shfl_xor(x[j], static_cast<int>(off), 32);
            x[j]          = hi ? (p - x[j]) : (x[j] + p);
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) x[j] *= kInvSqrt128;
}

__device__ __forceinline__ uint32_t kv_wht_k8_code(float x, float inv) {
    const float r = fminf(fmaxf(rintf(x * inv), -127.0f), 127.0f);
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int32_t>(r))));
}

// Packs 8 unrotated V elements into 4 bytes (low nibble even, high nibble odd, code = clamp(rint(v * inv), -8, 7) + 8).
__device__ __forceinline__ uint32_t kv_wht_v4_pack8(const float (&v)[8], float inv) {
    uint32_t q[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const float r = fminf(fmaxf(rintf(v[j] * inv), -8.0f), 7.0f);
        q[j]          = static_cast<uint32_t>(static_cast<int32_t>(r) + 8);
    }
    return (q[0] | (q[1] << 4)) | ((q[2] | (q[3] << 4)) << 8) | ((q[4] | (q[5] << 4)) << 16) |
           ((q[6] | (q[7] << 4)) << 24);
}

// 8 packed INT4 nibbles (code + 8, low nibble even) * scale -> 8 BF16 (RNE) packed as uint4.
__device__ __forceinline__ uint4 kv_dequant8_v4(uint32_t raw, float scale) {
    const int32_t q0 = static_cast<int32_t>(raw & 0xFu) - 8;
    const int32_t q1 = static_cast<int32_t>((raw >> 4) & 0xFu) - 8;
    const int32_t q2 = static_cast<int32_t>((raw >> 8) & 0xFu) - 8;
    const int32_t q3 = static_cast<int32_t>((raw >> 12) & 0xFu) - 8;
    const int32_t q4 = static_cast<int32_t>((raw >> 16) & 0xFu) - 8;
    const int32_t q5 = static_cast<int32_t>((raw >> 20) & 0xFu) - 8;
    const int32_t q6 = static_cast<int32_t>((raw >> 24) & 0xFu) - 8;
    const int32_t q7 = static_cast<int32_t>((raw >> 28) & 0xFu) - 8;
    return make_uint4(bf_pack2(static_cast<float>(q0) * scale, static_cast<float>(q1) * scale),
                      bf_pack2(static_cast<float>(q2) * scale, static_cast<float>(q3) * scale),
                      bf_pack2(static_cast<float>(q4) * scale, static_cast<float>(q5) * scale),
                      bf_pack2(static_cast<float>(q6) * scale, static_cast<float>(q7) * scale));
}

__device__ __forceinline__ float wave32_max_f(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    return v;
}

// ---------------------------------------------------------------------------------------------------------
// GQA q/k norm + RoPE + paged KV write. grid (T', ceil((nq + nkv) / W)), block 32 W (W = 1 wave for T <= 16, else 8;
// padded rows t >= T exit): wave -> head index w = W * blockIdx.y + wave; w < nq -> Q head w, else KV head w - nq.
// [P14b] vectorized: lane l owns the 8 CONTIGUOUS dims [8 l, 8 l + 8) of the 256-dim head -- one 16 B load of the
// source row and of the norm weights, one 16 B store of q / gate / BF16 K / V (8 B for FP8 / INT8 K / V codes) instead
// of 8 strided 2 B accesses each. RoPE-64 pairs (d, d + 32), d < 32, sit in lanes (l, l ^ 4) for l < 8 (the same slot j
// of both), exchanged with __shfl_xor(., 4); the angle of pair i is computed by lane i with rope_pair's exact
// expressions and broadcast with __shfl, so the rotated values are the old kernel's bit for bit GIVEN the same normed x.
// The only arithmetic change: the sum of squares is accumulated per lane over its 8 contiguous dims (was: dims
// l + 32 m) before the same wave32_sum, i.e. a different FP32 summation order of the RMS -> q / K may differ from the
// pre-P14b kernel by <= 1 BF16 ulp (row-local and T-independent: rows_exact is kept). FP8 / INT8 amax / scales / codes
// are the same functions of the K / V values (fmaxf is order-independent here). All views must be 16 B aligned.
// ---------------------------------------------------------------------------------------------------------
// [P18-W2] The body is a __device__ function (gqa_qk_norm_rope_body) shared by k_gqa_qk_norm_rope (below, unchanged contract) and the
// merged k_gqa_qk_norm_rope_qsa_update_p18; it reads blockIdx.{x,y} / blockDim.x / threadIdx.x exactly as the kernel did.
// [P25] kTree: RoPE at tok_pos[t] (the node's LOGICAL position pos0 + depth) but K / V written at kv_pos[t] (its PHYSICAL
// slot pos0 + i, -1 = skip). kTree == false is the unchanged body (kv position == tok_pos).
template <uint32_t kKvMode, bool kTree = false>
__device__ __forceinline__ void gqa_qk_norm_rope_body(const uint16_t* __restrict__ qg,
                                                           const uint16_t* __restrict__ k_raw,
                                                           const uint16_t* __restrict__ v_raw,
                                                           const uint16_t* __restrict__ q_norm_w,
                                                           const uint16_t* __restrict__ k_norm_w,
                                                           const int32_t* __restrict__ tok_pos,
                                                           const int32_t* __restrict__ tok_slot,
                                                           uint8_t* k_cache, uint8_t* v_cache,
                                                           [[maybe_unused]] float* k_scales,
                                                           [[maybe_unused]] float* v_scales,
                                                           [[maybe_unused]] uint64_t scale_stride,
                                                           const int32_t* __restrict__ page_table,
                                                           uint32_t max_pages, uint32_t page_tokens,
                                                           uint64_t page_stride,
                                                           uint16_t* __restrict__ q_out, uint16_t* __restrict__ gate_out,
                                                           uint32_t nq, uint32_t nkv, uint32_t rot, float theta,
                                                           float eps, uint32_t num_tokens,
                                                           [[maybe_unused]] const int32_t* __restrict__ kv_pos = nullptr,
                                                           [[maybe_unused]] uint64_t v_page_stride = 0u,
                                                           [[maybe_unused]] uint64_t v_scale_stride = 0u) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t w    = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t t    = blockIdx.x;
    if (t >= num_tokens || w >= nq + nkv) return;  // wave-uniform; no barriers in this kernel
    const int32_t  pos  = tok_pos[t];
    const bool     is_q = w < nq;
    const uint32_t hh   = is_q ? w : (w - nq);

    const uint16_t* src  = is_q ? (qg + (uint64_t(t) * nq + hh) * (2u * kGqaHd))
                                : (k_raw + (uint64_t(t) * nkv + hh) * kGqaHd);
    const uint16_t* nw   = is_q ? q_norm_w : k_norm_w;
    const uint32_t  d0   = lane * 8u;
    float x[8];
    float wn[8];
    bf_unpack8(*reinterpret_cast<const uint4*>(src + d0), x);
    bf_unpack8(*reinterpret_cast<const uint4*>(nw + d0), wn);
    float ss = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) ss = fmaf(x[j], x[j], ss);
    ss = wave32_sum(ss);
    const float r = 1.0f / sqrtf(ss / float(kGqaHd) + eps);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) x[j] = rA_f32((x[j] * r) * (1.0f + wn[j]));

    // ---- RoPE-64 (rot == 64, validated on the host): pair i = (dim i, dim i + 32), i < 32 ----
    // Lane i computes cos / sin of pair i with rope_pair's exact expressions; lane l < 8 owns dims 8 l + j, so pair
    // i = 8 (l & 3) + j has its lo half in lane l & 3 and its hi half in lane (l & 3) + 4, same slot j.
    const float inv = 1.0f / powf(theta, float(2u * lane) / float(rot));
    const float ang = float(pos) * inv;
    const float cs  = cosf(ang);
    const float sn  = sinf(ang);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const float    other = __shfl_xor(x[j], 4, 32);  // all lanes participate
        const int      i     = static_cast<int>(8u * (lane & 3u) + j);
        const float    c     = __shfl(cs, i, 32);
        const float    s     = __shfl(sn, i, 32);
        if (lane < 4u) {
            const float a = x[j], b = other;  // rope_pair(lo = x[i], hi = x[i + 32]): lo' = a cs - b sn
            x[j] = a * c - b * s;
        } else if (lane < 8u) {
            const float a = other, b = x[j];  // hi' = b cs + a sn
            x[j] = b * c + a * s;
        }
    }

    if (is_q) {
        uint16_t*       qo = q_out + (uint64_t(t) * nq + hh) * kGqaHd;
        uint16_t*       go = gate_out + (uint64_t(t) * nq + hh) * kGqaHd;
        const uint16_t* gi = src + kGqaHd;
        *reinterpret_cast<uint4*>(qo + d0) = bf_pack8_rne(x);
        *reinterpret_cast<uint4*>(go + d0) = *reinterpret_cast<const uint4*>(gi + d0);
        return;
    }
    const int32_t slot = tok_slot[t];
    int32_t       wpos = pos;  // KV write position
    if constexpr (kTree) wpos = kv_pos[t];
    if (slot < 0 || pos < 0 || wpos < 0) return;
    const uint16_t* vs = v_raw + (uint64_t(t) * nkv + hh) * kGqaHd;
    if constexpr (kKvMode == 3u) {
        // WHT-128 K8/V4 (`--kv-dtype wht-q4`): matches armature::cache::WhtKvCodec(K8V4) byte-for-byte.
        // K first (so K and V scratch registers never overlap): BF16-rounded post-RoPE K -> Block-128 WHT on
        // [0..127] and [128..255] -> INT8 per 16 elems (2 lanes) with saturated FP16 scale.
        const int32_t  page = page_table[uint64_t(slot) * max_pages + uint32_t(wpos) / page_tokens];
        const uint32_t row  = uint32_t(wpos) % page_tokens;
        const uint64_t ri   = uint64_t(row) * nkv + hh;
        {
            float kb[8];
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float v = rA_f32(x[j]);
                kb[j]         = kernels::ink_isfinite(v) ? v : 0.0f;
            }
            wht128_256_wave32(kb, lane);
            float ka = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) ka = fmaxf(ka, fabsf(kb[j]));
            ka = fmaxf(ka, __shfl_xor(ka, 1, 32));  // block-16 = 2 consecutive lanes
            const uint16_t ks_u16 = detail::q4_f32_to_f16_sat(ka / 127.0f);
            const float    ks_f   = detail::q4_f16_to_f32(ks_u16);
            const float    k_inv  = (ks_f > 0.0f) ? (1.0f / ks_f) : 0.0f;
            uint32_t       kc[8];
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) kc[j] = kv_wht_k8_code(kb[j], k_inv);
            const uint64_t koff = uint64_t(page) * page_stride + ri * kGqaHd;
            *reinterpret_cast<uint2*>(k_cache + koff + d0) = kv_pack8_codes(kc);
            if ((lane & 1u) == 0u) {
                reinterpret_cast<uint16_t*>(k_scales)[uint64_t(page) * scale_stride + ri * 16u + (lane >> 1)] = ks_u16;
            }
        }
        // V: unrotated raw BF16 -> symmetric INT4 per 32 elems (4 lanes) with saturated FP16 scale.
        {
            float vb[8];
            bf_unpack8(*reinterpret_cast<const uint4*>(vs + d0), vb);
            float va = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (!kernels::ink_isfinite(vb[j])) vb[j] = 0.0f;
                va = fmaxf(va, fabsf(vb[j]));
            }
            va = fmaxf(va, __shfl_xor(va, 1, 32));
            va = fmaxf(va, __shfl_xor(va, 2, 32));  // block-32 = 4 consecutive lanes
            const uint16_t vs_u16 = detail::q4_f32_to_f16_sat(va / 7.0f);
            const float    vs_f   = detail::q4_f16_to_f32(vs_u16);
            const float    v_inv  = (vs_f > 0.0f) ? (1.0f / vs_f) : 0.0f;
            const uint64_t voff   = uint64_t(page) * v_page_stride + ri * (kGqaHd / 2u);
            *reinterpret_cast<uint32_t*>(v_cache + voff + lane * 4u) = kv_wht_v4_pack8(vb, v_inv);
            if ((lane & 3u) == 0u) {
                reinterpret_cast<uint16_t*>(v_scales)[uint64_t(page) * v_scale_stride + ri * 8u + (lane >> 2)] = vs_u16;
            }
        }
    } else if constexpr (kKvMode == 2u) {
        // Symmetric INT8 write: same wave-owns-the-head amax scheme as the FP8 branch below (K quantized from the
        // BF16-rounded post-RoPE value, V from the raw BF16 input; non-finite values are excluded from amax and
        // encode to 0). scale = max(amax * (1 / 127), 1e-12); code = clamp(rne(x / scale), -127, 127).
        float kb[8], vb[8];
        bf_unpack8(*reinterpret_cast<const uint4*>(vs + d0), vb);
        float ka = 0.0f, va = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            kb[j] = rA_f32(x[j]);
            ka    = fmaxf(ka, kernels::ink_isfinite(kb[j]) ? fabsf(kb[j]) : 0.0f);
            va    = fmaxf(va, kernels::ink_isfinite(vb[j]) ? fabsf(vb[j]) : 0.0f);
        }
        const float ksc = kv_q8_scale(wave32_max_f(ka));
        const float vsc = kv_q8_scale(wave32_max_f(va));
        uint64_t    off, sidx;
        kv_loc_fp8(page_table, max_pages, slot, wpos, page_tokens, page_stride, scale_stride, nkv, hh, off, sidx);
        // K then V, so only one set of 8 code registers is live at a time (register parity with the FP8 branch).
        uint32_t kc[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) kc[j] = kv_q8_code(kb[j], ksc);
        *reinterpret_cast<uint2*>(k_cache + off + d0) = kv_pack8_codes(kc);
        uint32_t vc[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) vc[j] = kv_q8_code(vb[j], vsc);
        *reinterpret_cast<uint2*>(v_cache + off + d0) = kv_pack8_codes(vc);
        if (lane == 0u) {
            k_scales[sidx] = ksc;
            v_scales[sidx] = vsc;
        }
    } else if constexpr (kKvMode == 1u) {
        // FP8 E4M3 write: one wave owns the whole 256-dim head (lane holds dims lane + 32 m), so the per-(token, kv head)
        // amax is a single wave32 max (no LDS, no barrier). K is quantized from the BF16-rounded post-RoPE value (what
        // the BF16 cache would have stored), V from the raw BF16 input. Non-finite values are excluded from amax and
        // encode to 0 (NaN) / +-448 (Inf), never an E4M3 NaN byte.
        float kb[8], vb[8];
        bf_unpack8(*reinterpret_cast<const uint4*>(vs + d0), vb);
        float ka = 0.0f, va = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            kb[j] = rA_f32(x[j]);
            ka    = fmaxf(ka, kernels::ink_isfinite(kb[j]) ? fabsf(kb[j]) : 0.0f);
            va    = fmaxf(va, kernels::ink_isfinite(vb[j]) ? fabsf(vb[j]) : 0.0f);
        }
        const float ksc = kv_fp8_scale(wave32_max_f(ka));
        const float vsc = kv_fp8_scale(wave32_max_f(va));
        uint64_t    off, sidx;
        kv_loc_fp8(page_table, max_pages, slot, wpos, page_tokens, page_stride, scale_stride, nkv, hh, off, sidx);
        uint32_t kc[8], vc[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            kc[j] = detail::q4_f32_to_e4m3(kb[j] / ksc);
            vc[j] = detail::q4_f32_to_e4m3(vb[j] / vsc);
        }
        *reinterpret_cast<uint2*>(k_cache + off + d0) = kv_pack8_codes(kc);
        *reinterpret_cast<uint2*>(v_cache + off + d0) = kv_pack8_codes(vc);
        if (lane == 0u) {
            k_scales[sidx] = ksc;
            v_scales[sidx] = vsc;
        }
    } else {
        uint16_t* kd = const_cast<uint16_t*>(kv_row(k_cache, page_table, max_pages, slot, wpos, page_tokens, page_stride, nkv, hh));
        uint16_t* vd = const_cast<uint16_t*>(kv_row(v_cache, page_table, max_pages, slot, wpos, page_tokens, page_stride, nkv, hh));
        *reinterpret_cast<uint4*>(kd + d0) = bf_pack8_rne(x);
        *reinterpret_cast<uint4*>(vd + d0) = *reinterpret_cast<const uint4*>(vs + d0);
    }
}

template <uint32_t kKvMode>
__global__ __launch_bounds__(256) void k_gqa_qk_norm_rope(const uint16_t* __restrict__ qg,
                                                           const uint16_t* __restrict__ k_raw,
                                                           const uint16_t* __restrict__ v_raw,
                                                           const uint16_t* __restrict__ q_norm_w,
                                                           const uint16_t* __restrict__ k_norm_w,
                                                           const int32_t* __restrict__ tok_pos,
                                                           const int32_t* __restrict__ tok_slot,
                                                           uint8_t* k_cache, uint8_t* v_cache,
                                                           [[maybe_unused]] float* k_scales,
                                                           [[maybe_unused]] float* v_scales,
                                                           [[maybe_unused]] uint64_t scale_stride,
                                                           const int32_t* __restrict__ page_table,
                                                           uint32_t max_pages, uint32_t page_tokens,
                                                           uint64_t page_stride,
                                                           uint16_t* __restrict__ q_out, uint16_t* __restrict__ gate_out,
                                                           uint32_t nq, uint32_t nkv, uint32_t rot, float theta,
                                                           float eps, uint32_t num_tokens,
                                                           [[maybe_unused]] uint64_t v_page_stride = 0u,
                                                           [[maybe_unused]] uint64_t v_scale_stride = 0u) {
    gqa_qk_norm_rope_body<kKvMode>(qg, k_raw, v_raw, q_norm_w, k_norm_w, tok_pos, tok_slot, k_cache, v_cache, k_scales, v_scales,
                                   scale_stride, page_table, max_pages, page_tokens, page_stride, q_out, gate_out, nq, nkv, rot,
                                   theta, eps, num_tokens, nullptr, v_page_stride, v_scale_stride);
}

// ---------------------------------------------------------------------------------------------------------
// Paged attention * sigmoid(gate). grid (T, nkv), block (nq / nkv) * 32: wave -> Q head of this KV head.
// Lane owns dims [8 lane, 8 lane + 8). `sel == nullptr` => implicit dense list [0, pos].
// ---------------------------------------------------------------------------------------------------------
template <uint32_t kKvMode>
__global__ __launch_bounds__(256) void k_gqa_attn_ref(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                                                       const uint8_t* __restrict__ k_cache,
                                                       const uint8_t* __restrict__ v_cache,
                                                       [[maybe_unused]] const float* __restrict__ k_scales,
                                                       [[maybe_unused]] const float* __restrict__ v_scales,
                                                       [[maybe_unused]] uint64_t scale_stride,
                                                       const int32_t* __restrict__ page_table, uint32_t max_pages,
                                                       uint32_t page_tokens, uint64_t page_stride,
                                                       const int32_t* __restrict__ tok_pos,
                                                       const int32_t* __restrict__ tok_slot,
                                                       const int32_t* __restrict__ sel, const int32_t* __restrict__ sel_count,
                                                       uint32_t sel_stride, uint16_t* __restrict__ out,
                                                       uint32_t nq, uint32_t nkv,
                                                       [[maybe_unused]] uint64_t v_page_stride = 0u,
                                                       [[maybe_unused]] uint64_t v_scale_stride = 0u) {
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
    if constexpr (kKvMode == 3u) {
        wht128_256_wave32(qv, lane);
    }
    float acc[8];
#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) acc[m] = 0.0f;
    float mx = __uint_as_float(0xFF800000u);  // -inf
    float l  = 0.0f;

    for (int32_t i = 0; i < count; ++i) {
        const int32_t   j  = (sel != nullptr) ? sel[uint64_t(t) * sel_stride + uint32_t(i)] : i;
        [[maybe_unused]] const uint16_t* kr = nullptr;
        [[maybe_unused]] const uint16_t* vr = nullptr;
        [[maybe_unused]] uint64_t        foff = 0u, fsidx = 0u;
        [[maybe_unused]] int32_t         wpage = 0;
        [[maybe_unused]] uint64_t        wri   = 0u;
        uint4 ku;
        if constexpr (kKvMode == 3u) {
            wpage              = page_table[uint64_t(slot) * max_pages + uint32_t(j) / page_tokens];
            const uint32_t row = uint32_t(j) % page_tokens;
            wri                = uint64_t(row) * nkv + kvh;
            const uint64_t ko  = uint64_t(wpage) * page_stride + wri * kGqaHd;
            const uint16_t ks  = reinterpret_cast<const uint16_t*>(k_scales)[uint64_t(wpage) * scale_stride + wri * 16u + (lane >> 1)];
            ku                 = kv_dequant8_q8(*reinterpret_cast<const uint2*>(k_cache + ko + lane * 8u), detail::q4_f16_to_f32(ks));
        } else if constexpr (kKvMode != 0u) {
            kv_loc_fp8(page_table, max_pages, slot, j, page_tokens, page_stride, scale_stride, nkv, kvh, foff, fsidx);
            ku = kv_dequant8_m<kKvMode>(*reinterpret_cast<const uint2*>(k_cache + foff + lane * 8u), k_scales[fsidx]);
        } else {
            kr = kv_row(k_cache, page_table, max_pages, slot, j, page_tokens, page_stride, nkv, kvh);
            vr = kv_row(v_cache, page_table, max_pages, slot, j, page_tokens, page_stride, nkv, kvh);
            ku = *reinterpret_cast<const uint4*>(kr + lane * 8u);
        }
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
        uint4 vu;
        if constexpr (kKvMode == 3u) {
            const uint64_t vo = uint64_t(wpage) * v_page_stride + wri * (kGqaHd / 2u);
            const uint16_t vs = reinterpret_cast<const uint16_t*>(v_scales)[uint64_t(wpage) * v_scale_stride + wri * 8u + (lane >> 2)];
            vu                = kv_dequant8_v4(*reinterpret_cast<const uint32_t*>(v_cache + vo + lane * 4u), detail::q4_f16_to_f32(vs));
        } else if constexpr (kKvMode != 0u) {
            vu = kv_dequant8_m<kKvMode>(*reinterpret_cast<const uint2*>(v_cache + foff + lane * 8u), v_scales[fsidx]);
        } else {
            vu = *reinterpret_cast<const uint4*>(vr + lane * 8u);
        }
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
// (a pure function of `count`, never of T / R / the host). Split kernel: grid (T, nkv, 9), block 256 ([P14-W2]: 8
// waves for every ratio; waves < nq / nkv own the Q heads, all 8 stage K / V); the Q heads of one KV head share every
// 32-position K/V tile staged in LDS (one global read per KV head instead of per Q head). K and V time-share one LDS
// tile buffer (K -> scores -> barrier -> V -> PV; ~25 KB LDS total); [P14-W2] the next tile's K / V rows are prefetched
// into registers (page-table lookups two tiles ahead) while the current tile is computed.
// Within a tile lane r of wave w computes s_r = q_w . K[r] (fixed 4-chain FMA order, no cross-lane
// reduction), the tile softmax update is one wave32 max / sum, and P V walks the tile in ascending position with
// the lane owning dims [8 lane, 8 lane + 8). Combine kernel: grid (T, nq), block 32, merges splits in ascending order;
// [P14-W2] single-split rows (count <= 256) are finished by the split kernel itself (same arithmetic) and skipped here.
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

// [P14-W2] Register staging of the thread's 4 rows (r = wave + 8 k) of one K or V tile: BF16 = one 16 B chunk per row,
// 1 B KV = one 8 B chunk + the row's F32 scale (dequantized into the unchanged BF16 LDS layout at store time).
template <uint32_t kKvMode>
struct GqaRowData {
    uint2 c[4];
    float s[4];
};
template <>
struct GqaRowData<0u> {
    uint4 c[4];
};

// Per-row lookup context of one (token, kv head, split): position j of the list -> paged KV row.
struct GqaRowMap {
    const int32_t* page_table;
    const int32_t* selt;
    uint64_t       page_stride;
    uint64_t       scale_stride;
    uint64_t       v_page_stride;
    uint64_t       v_scale_stride;
    uint32_t       max_pages;
    uint32_t       page_tokens;
    uint32_t       pt_shift;
    uint32_t       pt_mask;
    uint32_t       nkv;
    uint32_t       kvh;
    int32_t        slot;
    bool           dense_pfx;
    bool           pt_pow2;
};

// Page-table lookups of the thread's rows w + 8 k (< n_t) of the tile starting at list index i0: row byte offset ro[k]
// (and F32 scale index rs[k] for 1 B KV; for kKvMode == 3u WHT-Q4, ro[k] packs `(page << 32) | ri` so zero extra VGPRs).
template <uint32_t kKvMode>
__device__ __forceinline__ void gqa_resolve_rows(const GqaRowMap& mp, uint32_t i0, uint32_t n_t, uint32_t w,
                                                 uint64_t (&ro)[4], uint32_t (&rs)[4]) {
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t r = w + 8u * k;
        ro[k]            = 0u;
        rs[k]            = 0u;
        if (r < n_t) {
            const uint32_t j     = uint32_t(mp.dense_pfx ? int32_t(i0 + r) : mp.selt[i0 + r]);
            const uint32_t p_idx = mp.pt_pow2 ? (j >> mp.pt_shift) : (j / mp.page_tokens);
            const uint32_t row   = mp.pt_pow2 ? (j & mp.pt_mask) : (j % mp.page_tokens);
            const int32_t  page  = mp.page_table[uint64_t(mp.slot) * mp.max_pages + p_idx];
            const uint64_t ri    = uint64_t(row) * mp.nkv + mp.kvh;
            if constexpr (kKvMode == 3u) {
                ro[k] = (uint64_t(static_cast<uint32_t>(page)) << 32) | static_cast<uint32_t>(ri);
            } else if constexpr (kKvMode != 0u) {
                ro[k] = uint64_t(page) * mp.page_stride + ri * kGqaHd;
                rs[k] = static_cast<uint32_t>(uint64_t(page) * mp.scale_stride + ri);
            } else {
                ro[k] = uint64_t(page) * mp.page_stride + ri * (kGqaHd * 2u);
            }
        }
    }
}

// Global -> registers: chunk `lane` of the thread's rows (< n_t) at the resolved offsets.
template <uint32_t kKvMode, bool kIsV = false>
__device__ __forceinline__ void gqa_load_rows(const uint8_t* __restrict__ cache, const float* __restrict__ scales,
                                              const uint64_t (&ro)[4], const uint32_t (&rs)[4], uint32_t w,
                                              uint32_t lane, uint32_t n_t, GqaRowData<kKvMode>& d,
                                              [[maybe_unused]] uint64_t page_stride = 0u,
                                              [[maybe_unused]] uint64_t scale_stride = 0u) {
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        if (w + 8u * k < n_t) {
            if constexpr (kKvMode == 3u) {
                (void)rs;
                const uint64_t page = ro[k] >> 32;
                const uint64_t ri   = static_cast<uint32_t>(ro[k]);
                if constexpr (!kIsV) {
                    const uint64_t koff = page * page_stride + ri * kGqaHd;
                    const uint16_t ks   = reinterpret_cast<const uint16_t*>(scales)[page * scale_stride + ri * 16u + (lane >> 1)];
                    d.c[k]              = *(reinterpret_cast<const uint2*>(cache + koff) + lane);
                    d.s[k]              = detail::q4_f16_to_f32(ks);
                } else {
                    const uint64_t voff = page * page_stride + ri * (kGqaHd / 2u);
                    const uint16_t vs   = reinterpret_cast<const uint16_t*>(scales)[page * scale_stride + ri * 8u + (lane >> 2)];
                    d.c[k]              = make_uint2(*(reinterpret_cast<const uint32_t*>(cache + voff) + lane), 0u);
                    d.s[k]              = detail::q4_f16_to_f32(vs);
                }
            } else if constexpr (kKvMode != 0u) {
                d.c[k] = *(reinterpret_cast<const uint2*>(cache + ro[k]) + lane);
                d.s[k] = scales[rs[k]];
            } else {
                (void)scales;
                (void)rs;
                d.c[k] = *(reinterpret_cast<const uint4*>(cache + ro[k]) + lane);
            }
        }
    }
}

// Registers -> LDS tile (rows >= n_t zero-filled exactly like the pre-P14 staging loop; never read).
template <uint32_t kKvMode, bool kIsV = false>
__device__ __forceinline__ void gqa_store_rows(uint16_t* s_kv, const GqaRowData<kKvMode>& d, uint32_t w, uint32_t lane,
                                               uint32_t n_t) {
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t r = w + 8u * k;
        uint4          u = make_uint4(0u, 0u, 0u, 0u);
        if (r < n_t) {
            if constexpr (kKvMode == 3u) {
                if constexpr (!kIsV) {
                    u = kv_dequant8_q8(d.c[k], d.s[k]);
                } else {
                    u = kv_dequant8_v4(d.c[k].x, d.s[k]);
                }
            } else if constexpr (kKvMode != 0u) {
                u = kv_dequant8_m<kKvMode>(d.c[k], d.s[k]);
            } else {
                u = d.c[k];
            }
        }
        *reinterpret_cast<uint4*>(&s_kv[r * kGqaRowLds + lane * 8u]) = u;
    }
}

// ---- [P22-W2] MAGNETO_Q4_GQA_DECODE_FUSE_P22 arrival counters (contract: qwen4_gqa_internal.hpp) ------------------------------
// Module-scope, one instance per device, zero at code-object load; word (t * nkv + kvh) is bumped once by each of the n_split
// split WGs of a multi-split row and reset to 0 by the last one (no other WG touches it again in that launch), so every launch /
// HipGraph replay starts from 0 without a memset. NEVER placed in the caller's workspace: the graph's attention scratch is union-
// aliased with the GDN / PLE / MoE phases and is not zero between layers (a dirty-workspace test pins this).
__device__ uint32_t g_q4_gqa_split_arrive_p22[detail::kGqaDecodeFuseP22MaxTokens * detail::kGqaDecodeFuseP22MaxKv] = {};

// Agent-scope relaxed 64-bit load (SCOPE_DEV: served by the device-coherent L2, never by a possibly stale per-CU L0 line) -- the
// zero-global_inv hand-off read used by the qwen4_router.hip tails. `p` must be 8 B aligned.
__device__ __forceinline__ uint64_t q4_ld_dev_u64(const float* p) {
    return __hip_atomic_load(reinterpret_cast<uint64_t*>(const_cast<float*>(p)), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// k_gqa_attn_combine's merge + gate + store of one (token t, Q head hq) row over splits 0 .. n_split - 1 (ascending), lane = 8
// contiguous dims; n_split == 0 = an empty row ((l > 0 ? acc / l : 0) * sigmoid(gate) with l = 0). kCoherent: the partial rows were
// written by OTHER workgroups of the same launch ([P22-W2] fused tail) -> agent-scope relaxed 64-bit atomic loads (identical
// values; part rows are 1032 B apart in a 16 B aligned workspace, so every (pair) offset used here is 8 B aligned).
template <bool kCoherent>
__device__ __forceinline__ void gqa_combine_row(const uint16_t* __restrict__ gate, const float* part, uint16_t* __restrict__ out,
                                                uint32_t t, uint32_t hq, uint32_t nq, uint32_t lane, uint32_t n_split) {
    const uint64_t qo = (uint64_t(t) * nq + hq) * kGqaHd + lane * 8u;
    float acc[8];
#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) acc[m] = 0.0f;
    float mx = __uint_as_float(0xFF800000u);  // -inf
    float l  = 0.0f;
    for (uint32_t s = 0u; s < n_split; ++s) {
        const float* row = part + ((uint64_t(t) * nq + hq) * kQ4GqaMaxSplits + s) * kGqaPartRow;
        float        ms, ls;
        float        rv[8];
        if constexpr (kCoherent) {
            const uint64_t ml = q4_ld_dev_u64(row + kGqaHd);  // (m, l): low word = m
            ms                = __uint_as_float(static_cast<uint32_t>(ml));
            ls                = __uint_as_float(static_cast<uint32_t>(ml >> 32));
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint64_t v = q4_ld_dev_u64(row + lane * 8u + 2u * i);
                rv[2u * i]       = __uint_as_float(static_cast<uint32_t>(v));
                rv[2u * i + 1u]  = __uint_as_float(static_cast<uint32_t>(v >> 32));
            }
        } else {
            ms = row[kGqaHd];
            ls = row[kGqaHd + 1u];
#pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) rv[m] = row[lane * 8u + m];
        }
        const float m_new = fmaxf(mx, ms);
        const float c0 = expf(mx - m_new), c1 = expf(ms - m_new);
        l = l * c0 + ls * c1;
#pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) acc[m] = acc[m] * c0 + c1 * rv[m];
        mx = m_new;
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

// Split kernel, block = 256 threads (8 waves) for EVERY ratio = nq / nkv <= 8: all 8 waves stage K / V (thread
// (wave w, lane c) owns the 16 B / 8 B chunk c of tile rows w, w + 8, w + 16, w + 24 -- the same (row, chunk) -> data
// map as before), waves w < ratio own Q head kvh * ratio + w and run the UNCHANGED per-tile arithmetic (scores,
// online softmax update, P V in ascending position). [P14-W2] latency changes (results bit-identical to before):
//   - K / V of tile i + 1 are loaded into registers while tile i is computed (the page-table lookups of a tile are
//     issued two tiles ahead), so a short split pays ~3 dependent global latencies instead of ~3 per 32-token tile;
//   - single-split rows (count <= 256, e.g. any context <= 256) write the gated BF16 output directly with the
//     combine's arithmetic verbatim (merge of one split into (m = -inf, l = 0, acc = 0), (l > 0 ? acc / l : 0) *
//     sigmoid(gate)), and k_gqa_attn_combine skips them: no partial round trip, the combine launch is a no-op.
// Everything stays a device-side function of (count, split): the grid / launches depend on T and nkv only
// (HipGraph-invariant), and a row's result never depends on T (rows_exact).
// [P22-W2] kFuse (MAGNETO_Q4_GQA_DECODE_FUSE_P22, T <= 16, nkv <= 64; no combine launch follows): identical up to the end of the
// main loop, then per (t, kvh) row (block-uniform branches):
//   - count <= 0  : split 0 writes the combine's empty-row output ((0) * sigmoid(gate), NaN gates propagate exactly as there);
//   - n_split == 1: the [P14-W2] in-place finish, unchanged;
//   - n_split > 1 : every split WG stores its partials (unchanged), agent RELEASE fence (s_wait_storecnt + write-back), LDS-only
//     barrier, thread 0 bumps g_q4_gqa_split_arrive_p22[t * nkv + kvh] (relaxed agent RMW), LDS-only barrier broadcast; the
//     n_split-th arriver resets the word to 0 and its waves < ratio run k_gqa_attn_combine's arithmetic verbatim (gqa_combine_row,
//     ascending split) reading the partials with agent-scope relaxed atomic loads: no acquire fence / buffer_inv / global_inv.
//   Splits >= n_split exit before arriving (the arrival limit is n_split, a device-side function of the row's count).
template <uint32_t kKvMode, bool kFuse = false>
__global__ __launch_bounds__(256) void k_gqa_attn_split(const uint16_t* __restrict__ q,
                                                         const uint8_t* __restrict__ k_cache,
                                                         const uint8_t* __restrict__ v_cache,
                                                         [[maybe_unused]] const float* __restrict__ k_scales,
                                                         [[maybe_unused]] const float* __restrict__ v_scales,
                                                         [[maybe_unused]] uint64_t scale_stride,
                                                         const int32_t* __restrict__ page_table, uint32_t max_pages,
                                                         uint32_t page_tokens, uint64_t page_stride,
                                                         const int32_t* __restrict__ tok_pos,
                                                         const int32_t* __restrict__ tok_slot,
                                                         const int32_t* __restrict__ sel,
                                                         const int32_t* __restrict__ sel_count, uint32_t sel_stride,
                                                         float* __restrict__ part, const uint16_t* __restrict__ gate,
                                                         uint16_t* __restrict__ out, uint32_t T, uint32_t nq,
                                                         uint32_t nkv,
                                                         [[maybe_unused]] uint64_t v_page_stride = 0u,
                                                         [[maybe_unused]] uint64_t v_scale_stride = 0u) {
    // K/V union: the tile's K rows live here until every wave has its scores, then the V rows overwrite them.
    __shared__ __attribute__((aligned(16))) uint16_t s_kv[kGqaTile * kGqaRowLds];
    __shared__ float    s_q[kGqaMaxR * kGqaHd];

    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t w     = tid >> 5;
    const uint32_t kvh   = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t ratio = nq / nkv;
    const bool     qw_ok = w < ratio;  // wave-uniform: waves >= ratio only stage K / V
    const uint32_t hq    = kvh * ratio + (qw_ok ? w : 0u);
    const int32_t  pos   = tok_pos[t];
    const int32_t  slot  = tok_slot[t];
    const int32_t  count = (slot < 0 || pos < 0) ? 0 : ((sel != nullptr) ? sel_count[t] : (pos + 1));
    float* const   prow  = part + ((uint64_t(t) * nq + hq) * kQ4GqaMaxSplits + split) * kGqaPartRow;

    if (count <= 0) {  // block-uniform
        if constexpr (kFuse) {
            // [P22-W2] no combine launch follows: split 0 writes the combine's empty-row output in place.
            if (split == 0u && qw_ok) gqa_combine_row<false>(gate, part, out, t, hq, nq, lane, 0u);
        } else {
            if (split == 0u && qw_ok) {
#pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) prow[lane * 8u + m] = 0.0f;
                if (lane == 0u) {
                    prow[kGqaHd]      = __uint_as_float(0xFF800000u);
                    prow[kGqaHd + 1u] = 0.0f;
                }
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

    // ---- register pipeline: ro / rs = row byte offsets / scale indices of the NEXT tile to load ----
    const GqaRowMap mp{page_table, selt,     page_stride, scale_stride, v_page_stride, v_scale_stride,
                       max_pages,  page_tokens, pt_shift, pt_mask,      nkv,           kvh,
                       slot,       dense_pfx,   pt_pow2};
    uint64_t             ro[4] = {};
    uint32_t             rs[4] = {};
    GqaRowData<kKvMode>  kd{};
    GqaRowData<kKvMode>  vd{};

    // Prologue: tile 0 in flight, tile 1 resolved.
    {
        const uint32_t n0 = min(kGqaTile, end - start);
        gqa_resolve_rows<kKvMode>(mp, start, n0, w, ro, rs);
        gqa_load_rows<kKvMode, false>(k_cache, k_scales, ro, rs, w, lane, n0, kd, mp.page_stride, mp.scale_stride);
        gqa_load_rows<kKvMode, true>(v_cache, v_scales, ro, rs, w, lane, n0, vd, mp.v_page_stride, mp.v_scale_stride);
        if (start + kGqaTile < end) {
            gqa_resolve_rows<kKvMode>(mp, start + kGqaTile, min(kGqaTile, end - (start + kGqaTile)), w, ro, rs);
        }
    }

    if constexpr (kKvMode == 3u) {
        if (qw_ok) {
            float qx[8];
            bf_unpack8(*reinterpret_cast<const uint4*>(q + (uint64_t(t) * nq + hq) * kGqaHd + lane * 8u), qx);
            wht128_256_wave32(qx, lane);
            float* const qdst = &s_q[w * kGqaHd + lane * 8u];
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) qdst[j] = qx[j];
        }
    } else {
        for (uint32_t i = tid; i < ratio * kGqaHd; i += blockDim.x) {
            s_q[i] = bf2f(q[(uint64_t(t) * nq + uint64_t(kvh) * ratio + (i >> 8)) * kGqaHd + (i & 255u)]);
        }
    }

    float acc[8];
#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) acc[m] = 0.0f;
    float mx = __uint_as_float(0xFF800000u);  // -inf
    float l  = 0.0f;
    const float* const qw = &s_q[(qw_ok ? w : 0u) * kGqaHd];

    for (uint32_t i0 = start; i0 < end; i0 += kGqaTile) {
        const uint32_t n_tile   = min(kGqaTile, end - i0);
        const uint32_t i1       = i0 + kGqaTile;
        const bool     has_next = i1 < end;
        const uint32_t n_next   = has_next ? min(kGqaTile, end - i1) : 0u;
        // ---- K of this tile -> LDS (the previous iteration's trailing barrier retired every read of s_kv); then the
        //      next tile's K loads go out (its offsets were resolved one iteration ago) ----
        gqa_store_rows<kKvMode, false>(s_kv, kd, w, lane, n_tile);
        if (has_next) {
            gqa_load_rows<kKvMode, false>(k_cache, k_scales, ro, rs, w, lane, n_next, kd, mp.page_stride, mp.scale_stride);
        }
        q4_lds_barrier();

        // ---- scores: lane r <-> position i0 + r ----
        float s = __uint_as_float(0xFF800000u);
        if (qw_ok && lane < n_tile) {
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
        float e = 0.0f;
        if (qw_ok) {  // wave-uniform; the update arithmetic is unchanged
            const float m_new = fmaxf(mx, wave32_max_f(s));
            const float corr  = expf(mx - m_new);
            e                 = (lane < n_tile) ? expf(s - m_new) : 0.0f;
            l  = l * corr + wave32_sum(e);
            mx = m_new;
#pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) acc[m] *= corr;
        }
        // ---- every wave is done with the K rows: V of this tile -> the same LDS buffer, then the next tile's V loads
        //      and (two tiles ahead) page-table lookups go out ----
        q4_lds_barrier();
        gqa_store_rows<kKvMode, true>(s_kv, vd, w, lane, n_tile);
        if (has_next) {
            gqa_load_rows<kKvMode, true>(v_cache, v_scales, ro, rs, w, lane, n_next, vd, mp.v_page_stride,
                                         mp.v_scale_stride);
            const uint32_t i2 = i1 + kGqaTile;
            if (i2 < end) gqa_resolve_rows<kKvMode>(mp, i2, min(kGqaTile, end - i2), w, ro, rs);
        }
        q4_lds_barrier();
        if (qw_ok) {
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
        }
        // Every wave's V reads retire before the next iteration's store_k overwrites s_kv.
        if (has_next) q4_lds_barrier();  // block-uniform
    }
    if constexpr (kFuse) {
        if (n_split > 1u) {  // block-uniform: partials -> arrival -> the last split WG combines (every thread takes the barriers)
            __shared__ uint32_t s_p22_last;
            if (qw_ok) {
#pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) prow[lane * 8u + m] = acc[m];
                if (lane == 0u) {
                    prow[kGqaHd]      = mx;
                    prow[kGqaHd + 1u] = l;
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");  // this thread's partial stores are device-visible ...
            q4_lds_barrier();                                    // ... for every thread of the WG before the arrival
            if (tid == 0u) {
                uint32_t* const ctr  = &g_q4_gqa_split_arrive_p22[t * nkv + kvh];  // t < 16, nkv <= 64 (host-checked)
                const uint32_t  prev = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const bool      last = (prev + 1u == n_split);
                if (last) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);  // self-reset
                s_p22_last = last ? 1u : 0u;
            }
            q4_lds_barrier();
            if (s_p22_last == 0u || !qw_ok) return;  // not the n_split-th arriver / staging-only wave
            gqa_combine_row<true>(gate, part, out, t, hq, nq, lane, n_split);
            return;
        }
    }
    if (!qw_ok) return;  // staging-only waves: no barrier follows

    if (n_split == 1u) {
        // ---- [P14-W2] single split: k_gqa_attn_combine's arithmetic for n_split == 1, verbatim (merge of (mx, l, acc)
        //      into the combine's initial (m = -inf, l = 0, acc = 0); the stored / reloaded F32 values are exact copies),
        //      so the output is bit-identical to split + combine. The combine kernel skips these rows. ----
        const uint64_t qo  = (uint64_t(t) * nq + hq) * kGqaHd + lane * 8u;
        const float    cm  = __uint_as_float(0xFF800000u);  // the combine's initial running max (-inf)
        float          cl  = 0.0f;
        float          ca[8];
#pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) ca[m] = 0.0f;
        {
            const float ms = mx, ls = l;
            const float m_new = fmaxf(cm, ms);
            const float c0 = expf(cm - m_new), c1 = expf(ms - m_new);
            cl = cl * c0 + ls * c1;
#pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) ca[m] = ca[m] * c0 + c1 * acc[m];
        }
        const uint4 gu = *reinterpret_cast<const uint4*>(gate + qo);
        float gv[8];
        gv[0] = bf_lo(gu.x); gv[1] = bf_hi(gu.x); gv[2] = bf_lo(gu.y); gv[3] = bf_hi(gu.y);
        gv[4] = bf_lo(gu.z); gv[5] = bf_hi(gu.z); gv[6] = bf_lo(gu.w); gv[7] = bf_hi(gu.w);
        float o[8];
#pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) o[m] = ((cl > 0.0f) ? (ca[m] / cl) : 0.0f) * sigmoid_f32(gv[m]);
        *reinterpret_cast<uint4*>(out + qo) =
            make_uint4(bf_pack2(o[0], o[1]), bf_pack2(o[2], o[3]), bf_pack2(o[4], o[5]), bf_pack2(o[6], o[7]));
        return;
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

    uint32_t n_merge = 0u;  // 0 = empty row (count <= 0)
    if (count > 0) {
        uint32_t kS, n_split;
        gqa_split_geometry(uint32_t(count), kS, n_split);
        if (n_split == 1u) return;  // [P14-W2] k_gqa_attn_split wrote this row directly (bit-identical)
        n_merge = n_split;
    }
    // [P22-W2] the pre-P22 merge / gate / store body, moved verbatim into gqa_combine_row (shared with the fused split tail).
    gqa_combine_row<false>(gate, part, out, t, hq, nq, lane, n_merge);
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

// [P16-W16] k_qsa_norm_rope + k_qsa_compress + k_qsa_pending in ONE launch for T <= 16 (MAGNETO_Q4_QSA_FUSE_W16).
// grid (1), block 256 (8 waves). Phase 1: the 8 waves stride over the 5 * T (token, head) rows with the EXACT lane map and
// FP32 expression order of k_qsa_norm_rope (iq -> iq_out, ik -> ik_out AND the LDS copy s_ik, bit-identical to ik_out).
// ONE LDS barrier, then WAVE 0 ALONE runs compress for t = 0..T-1 and THEN pending for t = 0..T-1 (exactly the 3-kernel
// order). A single wave is required: with kRing == 16 a pending store of token t (pos % 4 != 3, pos + 16 outside the batch)
// can hit the very ring slot that compress of an EARLIER token reads from the previous batch (T = 16 starting at 4g + 1),
// and q4_lds_barrier() orders only LDS, not a global read in wave A before a global write in wave B. Within one wave every
// lane touches only its own elements (lane + 32 m) of each ring row, so program order is the dependence order.
// In-batch rows are read from s_ik instead of ik_out (same bits). No thread leaves before the barrier.
// [P18-W2] The body is a __device__ function (qsa_update_fused_w16_body) shared by k_qsa_update_fused_w16 and the merged
// k_gqa_qk_norm_rope_qsa_update_p18 (where the whole 256-thread block (0, gy) takes this role; it contains the block's only barrier).
__device__ __forceinline__ void qsa_update_fused_w16_body(
    const uint16_t* __restrict__ iqk, const uint16_t* __restrict__ q_ln_w, const uint16_t* __restrict__ k_ln_w,
    const int32_t* __restrict__ tok_pos, const int32_t* __restrict__ tok_slot, uint16_t* __restrict__ iq_out,
    uint16_t* __restrict__ ik_out, uint8_t* pending, uint64_t pending_stride, uint8_t* groups, uint64_t groups_stride,
    uint32_t max_groups, uint32_t T, uint32_t rot, float theta, float eps) {
    __shared__ uint16_t s_ik[16][kQsaHd];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;

    for (uint32_t idx = wid; idx < (kQsaNh + 1u) * T; idx += 8u) {
        const uint32_t t    = idx / (kQsaNh + 1u);
        const uint32_t w    = idx - t * (kQsaNh + 1u);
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
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint16_t b = f2bf_rne(x[m]);
                dst[lane + 32u * m]       = b;
                s_ik[t][lane + 32u * m] = b;
            }
        }
    }
    q4_lds_barrier();
    if (wid != 0u) return;  // wave-uniform; no barrier below

    for (uint32_t t = 0u; t < T; ++t) {  // compress (reads the PRE-batch pending ring)
        const int32_t pos  = tok_pos[t];
        const int32_t slot = tok_slot[t];
        if (slot < 0 || pos < 0 || (uint32_t(pos) % kCmp) != kCmp - 1u) continue;
        const uint32_t g = uint32_t(pos) / kCmp;
        if (g >= max_groups) continue;
        const auto* pend = reinterpret_cast<const uint16_t*>(pending + uint64_t(slot) * pending_stride);
        float x[4];
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) x[m] = 0.0f;
        for (uint32_t qq = 0u; qq < kCmp; ++qq) {
            const int32_t pq  = int32_t(g * kCmp + qq);
            const int32_t row = batch_row_of(tok_slot, tok_pos, T, t, slot, pos, pq);
            if (row >= 0) {
#pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) x[m] += bf2f(s_ik[uint32_t(row)][lane + 32u * m]);
            } else {
                const uint16_t* src = pend + uint64_t((g * kCmp + qq) & (kRing - 1u)) * kQsaHd;
#pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) x[m] += bf2f(src[lane + 32u * m]);
            }
        }
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) x[m] = rA_f32(x[m] * 0.25f);
        rope_pair(x[0], x[1], lane, rot, theta, int32_t(g * kCmp));
        auto* dst = reinterpret_cast<uint16_t*>(groups + uint64_t(slot) * groups_stride) + uint64_t(g) * kQsaHd;
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) dst[lane + 32u * m] = f2bf_rne(x[m]);
    }
    for (uint32_t t = 0u; t < T; ++t) {  // pending (after every compress read)
        const int32_t pos  = tok_pos[t];
        const int32_t slot = tok_slot[t];
        if (slot < 0 || pos < 0 || (uint32_t(pos) % kCmp) == kCmp - 1u) continue;
        if (batch_row_of(tok_slot, tok_pos, T, t, slot, pos, pos + int32_t(kRing)) >= 0) continue;
        auto* dst = reinterpret_cast<uint16_t*>(pending + uint64_t(slot) * pending_stride) +
                    uint64_t(uint32_t(pos) & (kRing - 1u)) * kQsaHd;
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) dst[lane + 32u * m] = s_ik[t][lane + 32u * m];
    }
}

__global__ __launch_bounds__(256) void k_qsa_update_fused_w16(
    const uint16_t* __restrict__ iqk, const uint16_t* __restrict__ q_ln_w, const uint16_t* __restrict__ k_ln_w,
    const int32_t* __restrict__ tok_pos, const int32_t* __restrict__ tok_slot, uint16_t* __restrict__ iq_out,
    uint16_t* __restrict__ ik_out, uint8_t* pending, uint64_t pending_stride, uint8_t* groups, uint64_t groups_stride,
    uint32_t max_groups, uint32_t T, uint32_t rot, float theta, float eps) {
    qsa_update_fused_w16_body(iqk, q_ln_w, k_ln_w, tok_pos, tok_slot, iq_out, ik_out, pending, pending_stride, groups,
                              groups_stride, max_groups, T, rot, theta, eps);
}

// [P18-W2] k_gqa_qk_norm_rope_qsa_update_p18: k_gqa_qk_norm_rope<kKvMode> + k_qsa_update_fused_w16 in ONE launch (T <= 16). The two
// stages are data-independent (GQA writes q / gate / the paged KV cache from qg / k_raw / v_raw; the QSA update reads iqk and writes
// iq / ik / the pending ring / the compressed groups), so they run as disjoint block roles of one grid, 256 threads each:
//   blockIdx.y <  gqa_gy : GQA q/k norm + RoPE + KV write (W = 8 waves per block: head w = 8 blockIdx.y + wave), verbatim body;
//   blockIdx.y == gqa_gy : QSA update, ONLY block x == 0 (the other T - 1 + padding blocks of that row exit at once, before any
//                          barrier); verbatim body (single-wave compress / pending tail, one LDS barrier).
// Every arithmetic expression is the unmerged kernels' => 0-bit-diff on q, gate, KV cache + scales, iq, ik, pending ring, groups.
template <uint32_t kKvMode>
__global__ __launch_bounds__(256) void k_gqa_qk_norm_rope_qsa_update_p18(
    const uint16_t* __restrict__ qg, const uint16_t* __restrict__ k_raw, const uint16_t* __restrict__ v_raw,
    const uint16_t* __restrict__ q_norm_w, const uint16_t* __restrict__ k_norm_w, const int32_t* __restrict__ tok_pos,
    const int32_t* __restrict__ tok_slot, uint8_t* k_cache, uint8_t* v_cache, [[maybe_unused]] float* k_scales,
    [[maybe_unused]] float* v_scales, [[maybe_unused]] uint64_t scale_stride, const int32_t* __restrict__ page_table,
    uint32_t max_pages, uint32_t page_tokens, uint64_t page_stride, uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ gate_out, uint32_t nq, uint32_t nkv, uint32_t rot, float theta, float eps,
    uint32_t num_tokens,
    // QSA role
    uint32_t gqa_gy, const uint16_t* __restrict__ iqk, const uint16_t* __restrict__ iq_q_ln_w,
    const uint16_t* __restrict__ iq_k_ln_w, uint16_t* __restrict__ iq_out, uint16_t* __restrict__ ik_out,
    uint8_t* pending, uint64_t pending_stride, uint8_t* groups, uint64_t groups_stride, uint32_t max_groups,
    uint32_t qsa_rot, float qsa_theta, float qsa_eps,
    [[maybe_unused]] uint64_t v_page_stride = 0u, [[maybe_unused]] uint64_t v_scale_stride = 0u) {
    if (blockIdx.y == gqa_gy) {  // block-uniform
        if (blockIdx.x != 0u) return;
        qsa_update_fused_w16_body(iqk, iq_q_ln_w, iq_k_ln_w, tok_pos, tok_slot, iq_out, ik_out, pending, pending_stride,
                                  groups, groups_stride, max_groups, num_tokens, qsa_rot, qsa_theta, qsa_eps);
        return;
    }
    gqa_qk_norm_rope_body<kKvMode>(qg, k_raw, v_raw, q_norm_w, k_norm_w, tok_pos, tok_slot, k_cache, v_cache, k_scales, v_scales,
                                   scale_stride, page_table, max_pages, page_tokens, page_stride, q_out, gate_out, nq, nkv, rot,
                                   theta, eps, num_tokens, nullptr, v_page_stride, v_scale_stride);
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

// ---------------------------------------------------------------------------------------------------------
// Phase 16 W12 QSA score (MAGNETO_Q4_GQA_W12, default 1; prefill T >= 16 only): 32-token x 64-group BF16 WMMA tile.
//   grid (min(ceil(gbound / 64), 240), >= ceil(T / 32)), block 256 = 8 waves.
//   - Block entry: tid < 32 classifies tokens t0 + tid (active iff L > kSelCap); a tile with no active token exits
//     uniformly before staging (t <= 2050 at 4K: 32x fewer empty workgroups than k_qsa_score_opt).
//   - Distinct active slots in the tile are deduplicated by thread 0 (normally 1; 2+ across a sequence boundary).
//   - Per (slot, 64-group chunk): the 64 x 128 BF16 keys are staged once into LDS (coalesced uint4, zero rows past
//     the slot's max limit) and shared by all 32 tokens; wave w owns tokens [16 (w >> 2), +16) x groups
//     [16 (w & 3), +16): S = iq_h * K^T per indexer head h via v_wmma_f32_16x16x16_bf16 (FP32 accumulation),
//     score = sum_h relu(S_h) / sqrt(128). Lane l holds group column (l & 15) and token rows 8 (l >> 4) + v, so each
//     score row store is 16 consecutive floats.
//   - ik = 0 => every S_h is exactly +0 => relu -> +0.0f literal => score bits 0u (all-ties invariant).
// LDS: s_k 64 x 136 x 2 B = 17,408 B + 32 x 4 x 2 (slot / limit) + 32 x 4 x 3 (uniq slot / max limit / half mask)
//      + 4 = 18,052 B static (3 WGs / CU). PRIV = 0: acc[] / kb[] are fully unrolled constant-indexed registers.
// ---------------------------------------------------------------------------------------------------------
typedef float  q4_v8f32 __attribute__((ext_vector_type(8)));
typedef __bf16 q4_v8bf16 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ q4_v8bf16 u4_as_v8bf16(uint4 u) { return __builtin_bit_cast(q4_v8bf16, u); }

__device__ __forceinline__ q4_v8f32 qsa_wmma_bf16(q4_v8bf16 a, q4_v8bf16 b, q4_v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

constexpr uint32_t kW12Tok     = 32u;              // tokens per tile (gridDim.y)
constexpr uint32_t kW12Grp     = 64u;              // groups per LDS chunk
constexpr uint32_t kW12KStride = kQsaHd + 8u;      // 136 bf16 = 272 B rows: 16 B aligned, conflict-free b128 reads
constexpr uint32_t kW12KSteps  = kQsaHd / 16u;     // 8 WMMA K-steps over head_dim 128
constexpr uint32_t kW12MinT    = 16u;              // dispatch threshold (decode / verify keep k_qsa_score_opt); [P29-W6] 17 in effect
                                                   // while MAGNETO_Q4_GQA_QSA_T16_P29W6 + the fused P22 tail apply (T == 16 fused)
static_assert(kQsaHd == 128u && kQsaHd % 16u == 0u, "k_qsa_score_w12 sized for indexer head_dim 128");
static_assert(kW12Grp * (kQsaHd / 8u) == 4u * 256u, "4 uint4 staging loads per thread");
static_assert((kW12KStride * 2u) % 16u == 0u, "s_k rows must stay 16 B aligned");

__global__ __launch_bounds__(256) void k_qsa_score_w12(const int32_t* __restrict__ tok_pos,
                                                       const int32_t* __restrict__ tok_slot,
                                                       const uint16_t* __restrict__ iq_out,
                                                       const uint8_t* __restrict__ groups, uint64_t groups_stride,
                                                       float* __restrict__ scores, uint32_t max_groups, uint32_t T) {
    __shared__ __attribute__((aligned(16))) uint16_t s_k[kW12Grp][kW12KStride];  // 17,408 B
    __shared__ int32_t  s_slot[kW12Tok];
    __shared__ uint32_t s_limit[kW12Tok];
    __shared__ int32_t  s_uniq_slot[kW12Tok];
    __shared__ uint32_t s_slot_max_limit[kW12Tok];
    __shared__ uint32_t s_uniq_half[kW12Tok];  // bit h set: the slot has an active token in rows [16 h, 16 h + 16)
    __shared__ uint32_t s_n_slots;

    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t w       = tid >> 5;
    const uint32_t qr      = lane & 15u;
    const uint32_t hh_lane = lane >> 4;
    const uint32_t t_half  = w >> 2;
    const uint32_t g_qtr   = w & 3u;
    const uint32_t t0      = blockIdx.y * kW12Tok;

    if (tid < kW12Tok) {
        const uint32_t t     = t0 + tid;
        int32_t        slot  = -1;
        uint32_t       limit = 0u;
        if (t < T) {
            const int32_t pos = tok_pos[t];
            const int32_t sl  = tok_slot[t];
            if (sl >= 0 && pos >= 0) {
                const uint32_t L = uint32_t(pos) + 1u;
                if (L > kSelCap) {
                    const uint32_t n_c = L / kCmp;
                    slot  = sl;
                    limit = (n_c < max_groups) ? n_c : max_groups;
                }
            }
        }
        s_slot[tid]  = slot;
        s_limit[tid] = limit;
    }
    q4_lds_barrier();
    if (tid == 0u) {
        uint32_t n = 0u;
        for (uint32_t i = 0u; i < kW12Tok; ++i) {
            const int32_t sl = s_slot[i];
            if (sl < 0) continue;
            const uint32_t lim  = s_limit[i];
            const uint32_t hbit = 1u << (i >> 4);
            uint32_t       j    = 0u;
            while (j < n && s_uniq_slot[j] != sl) ++j;
            if (j == n) {
                s_uniq_slot[n]      = sl;
                s_slot_max_limit[n] = lim;
                s_uniq_half[n]      = hbit;
                ++n;
            } else {
                if (lim > s_slot_max_limit[j]) s_slot_max_limit[j] = lim;
                s_uniq_half[j] |= hbit;
            }
        }
        s_n_slots = n;
    }
    q4_lds_barrier();
    const uint32_t n_slots = s_n_slots;
    if (n_slots == 0u) return;  // block-uniform: no active token in [t0, t0 + 32)

    // Loop-invariant per-lane state: this lane's A row (token) and its store rows.
    const uint32_t a_loc    = t_half * 16u + qr;
    const uint32_t a_t      = t0 + a_loc;
    const int32_t  a_slot   = s_slot[a_loc];  // -1 when t >= T / inactive
    const uint16_t* a_row   = iq_out + uint64_t(a_t < T ? a_t : 0u) * (kQsaNh * kQsaHd) + hh_lane * 8u;
    const float    sqrt_hd  = sqrtf(float(kQsaHd));

    for (uint32_t si = 0u; si < n_slots; ++si) {
        const int32_t  act_slot = s_uniq_slot[si];
        const uint32_t smax     = s_slot_max_limit[si];
        const bool     half_on  = ((s_uniq_half[si] >> t_half) & 1u) != 0u;  // wave-uniform
        const bool     a_on     = (a_slot == act_slot);
        const auto*    keys     = reinterpret_cast<const uint4*>(groups + uint64_t(act_slot) * groups_stride);

        for (uint32_t g0 = blockIdx.x * kW12Grp; g0 < smax; g0 += gridDim.x * kW12Grp) {
            // ---- stage K[g0 .. g0 + 63][0 .. 127] (16 uint4 per 256 B row, 16 consecutive threads per row) ----
#pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t idx = it * 256u + tid;
                const uint32_t r   = idx >> 4;
                const uint32_t c   = idx & 15u;
                const uint32_t g   = g0 + r;
                uint4          v   = make_uint4(0u, 0u, 0u, 0u);
                if (g < smax) v = keys[uint64_t(g) * (kQsaHd / 8u) + c];
                *reinterpret_cast<uint4*>(&s_k[r][c * 8u]) = v;
            }
            q4_lds_barrier();

            const uint32_t g_base = g0 + g_qtr * 16u;
            if (half_on && g_base < smax) {  // wave-uniform: EXEC is all-ones around every WMMA
                // B operand (keys, column = group g_base + qr) is shared by all indexer heads: hoist it.
                uint4 kb[kW12KSteps];
#pragma unroll
                for (uint32_t ks = 0u; ks < kW12KSteps; ++ks) {
                    kb[ks] = *reinterpret_cast<const uint4*>(&s_k[g_qtr * 16u + qr][ks * 16u + hh_lane * 8u]);
                }
                q4_v8f32 tot;
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) tot[v] = 0.0f;
#pragma unroll
                for (uint32_t hh = 0u; hh < kQsaNh; ++hh) {
                    q4_v8f32 acc;
#pragma unroll
                    for (uint32_t v = 0u; v < 8u; ++v) acc[v] = 0.0f;
                    const uint16_t* qrow = a_row + hh * kQsaHd;
#pragma unroll
                    for (uint32_t ks = 0u; ks < kW12KSteps; ++ks) {
                        const uint4 qa = a_on ? *reinterpret_cast<const uint4*>(qrow + ks * 16u)
                                              : make_uint4(0u, 0u, 0u, 0u);
                        // A = iq (row = token), B = K (column = group) -> C[token row][group column].
                        acc = qsa_wmma_bf16(u4_as_v8bf16(qa), u4_as_v8bf16(kb[ks]), acc);
                    }
#pragma unroll
                    for (uint32_t v = 0u; v < 8u; ++v) tot[v] += (acc[v] > 0.0f) ? acc[v] : 0.0f;
                }
                const uint32_t g = g_base + qr;
#pragma unroll
                for (uint32_t v = 0u; v < 8u; ++v) {
                    const uint32_t t_loc = t_half * 16u + hh_lane * 8u + v;
                    if (s_slot[t_loc] == act_slot && g < s_limit[t_loc]) {
                        scores[uint64_t(t0 + t_loc) * max_groups + g] = tot[v] / sqrt_hd;
                    }
                }
            }
            q4_lds_barrier();  // s_k reads (this chunk) vs s_k writes (next chunk / next slot)
        }
    }
}

// Optimized deterministic QSA select (MAGNETO_Q4_QSA_7B_OPT, default 1):
//   - Preserves L <= 2051 exact-dense invariant verbatim.
//   - Caches score_key(sc[g]) in 16 KiB LDS s_keys[4096] for n_c <= 4096 (up to 16K ctx) -> 1 global pass instead of 17+.
//   - Clears s_hist during read-out (13 radix barriers vs 17), counts cgt + ceq together and skips binary search
//     when m_ties == 0 or m_ties >= ceq (0 barriers instead of 24), uses 1-pass LDS chunk scan for 0 < m_ties < ceq,
//     and ping-pongs wtot[2][8] in compaction (1 barrier/chunk instead of 2). Bit-identical to k_qsa_select.
constexpr uint32_t kSelLdsCap = 4096u;

// [P22-W2] One select_opt row (token t) on a 256-thread block. The body of k_qsa_select_opt, verbatim, moved into a force-inlined
// device function shared with k_qsa_score_select_fused_p22 (LDS arrays are the calling kernel's). kCoherent: the score row was
// written by OTHER workgroups of the same launch (the fused kernel) -> every `sc[g]` read (LDS key cache fill, the n_c > 4096
// direct key_at path and the binary-search fallback) is an agent-scope relaxed atomic load (L2-coherent, no global_inv); same
// values, so the selection is bit-identical. kCoherent == false is exactly the pre-P22 k_qsa_select_opt code.
template <bool kCoherent>
__device__ __forceinline__ float qsa_ld_score(const float* p) {
    if constexpr (kCoherent) {
        return __uint_as_float(__hip_atomic_load(const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(p)), __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_AGENT));
    } else {
        return *p;
    }
}

template <bool kCoherent>
__device__ __forceinline__ void qsa_select_opt_row(uint32_t t, const int32_t* __restrict__ tok_pos,
                                                   const int32_t* __restrict__ tok_slot, const float* scores,
                                                   uint32_t max_groups, int32_t* __restrict__ sel,
                                                   int32_t* __restrict__ sel_count, uint32_t (&s_keys)[kSelLdsCap],
                                                   uint32_t (&red)[kSelWaves], uint32_t (&wtot)[2][kSelWaves],
                                                   uint32_t (&s_hist)[256], uint32_t (&s_rsel)[2], uint32_t& s_tie_bound) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;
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
        for (uint32_t g = tid; g < n_c; g += kSelThreads) s_keys[g] = score_key(qsa_ld_score<kCoherent>(sc + g));
    }
    s_hist[tid] = 0u;
    if (tid == 0u) s_tie_bound = n_c;
    q4_lds_barrier();

    auto key_at = [&](uint32_t g) -> uint32_t {
        return use_lds ? s_keys[g] : score_key(qsa_ld_score<kCoherent>(sc + g));
    };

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
            for (uint32_t g = tid; g < mid; g += kSelThreads) {
                c += (g != forced && score_key(qsa_ld_score<kCoherent>(sc + g)) == thr) ? 1u : 0u;
            }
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
    qsa_select_opt_row<false>(blockIdx.x, tok_pos, tok_slot, scores, max_groups, sel, sel_count, s_keys, red, wtot, s_hist,
                              s_rsel, s_tie_bound);
}

// ---------------------------------------------------------------------------------------------------------
// 1-pass sampled QSA block top-k cutoff (`MAGNETO_Q4_QSA_CUTOFF_1PASS`, default 1):
//   - Preserves `L <= 2051` exact-dense invariant verbatim.
//   - For `n_c <= 131072`: samples `min(n_c / 8, 4096)` scores when `n_c > 2048` (else `guess = 0`), finds a 4.5-sigma
//     cutoff `guess`, runs ONE 4x-unrolled global scan with wave32 ballot compaction (`v >= guess`, `g != forced`) into
//     LDS `VALUES[2048] + IDS[2048]`. If `K <= count <= 2048`, runs exact 4-pass radix select on the candidates in LDS and
//     reconstructs the exact ascending-group selection (`> thr`, lowest `m_ties` ties at `== thr`, plus `forced`) via a
//     position bitmap in LDS — 0-bit-diff vs `k_qsa_select`.
//   - Whenever `count < K || count > 2048 || n_c > 131072 || K == 0`: falls back seamlessly to `qsa_select_opt_row<false>`,
//     reusing `s_pool[0..4095]` as `s_keys`. LDS-only barriers (`q4_lds_barrier`, `g_inv=0`), `PRIV=0, VSP=0, SSP=0`.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kSelCutoffCap      = 2048u;
constexpr uint32_t kSelCutoffBitWords = 4096u;  // covers n_c <= 131,072 groups (524K ctx)
constexpr uint32_t kSelCutoffPoolVals = 4096u;
constexpr uint32_t kSelCutoffPoolIds  = 6144u;
constexpr uint32_t kSelCutoffPoolSize = 8192u;
static_assert(kSelCutoffPoolSize >= kSelLdsCap, "s_pool must fit fallback s_keys[kSelLdsCap]");

// 4-pass MSB-first 8-bit descending radix select over `vals[0..count)` in LDS (returns 1-based `k_rank`-th largest).
// Precondition & postcondition: `s_hist[0..255]` is all zeros (cleared on read-out before each barrier).
__device__ __forceinline__ uint32_t qsa_lds_radix_select_desc(const uint32_t* vals, uint32_t count, uint32_t k_rank,
                                                              uint32_t (&s_hist)[256], uint32_t (&wtot)[kSelWaves],
                                                              uint32_t (&s_rsel)[2]) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;
    uint32_t       prefix = 0u;
    uint32_t       mask   = 0u;
    uint32_t       k_rem  = k_rank;
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        for (uint32_t i = tid; i < count; i += kSelThreads) {
            const uint32_t v = vals[i];
            if ((v & mask) == prefix) atomicAdd(&s_hist[(v >> shift) & 0xFFu], 1u);
        }
        q4_lds_barrier();
        const uint32_t digit = 255u - tid;
        const uint32_t h     = s_hist[digit];
        s_hist[digit]        = 0u;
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
        const uint32_t cum_excl = before + excl;
        if (cum_excl < k_rem && k_rem <= cum_excl + h) {
            s_rsel[0] = digit;
            s_rsel[1] = k_rem - cum_excl;
        }
        q4_lds_barrier();
        if (total < k_rem) return 0u;
        prefix |= s_rsel[0] << shift;
        mask   |= 0xFFu << shift;
        k_rem   = s_rsel[1];
    }
    return prefix;
}

__device__ __forceinline__ uint32_t qsa_block_excl_scan(uint32_t val, uint32_t (&wtot)[kSelWaves], uint32_t& out_total) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t excl = wave32_excl_scan_u32(val, lane);
    if (lane == 31u) wtot[wid] = excl + val;
    q4_lds_barrier();
    uint32_t before = 0u;
    uint32_t total  = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kSelWaves; ++i) {
        before += (i < wid) ? wtot[i] : 0u;
        total  += wtot[i];
    }
    q4_lds_barrier();
    out_total = total;
    return before + excl;
}

__global__ __launch_bounds__(kSelThreads) void k_qsa_select_cutoff(const int32_t* __restrict__ tok_pos,
                                                                   const int32_t* __restrict__ tok_slot,
                                                                   const float* __restrict__ scores, uint32_t max_groups,
                                                                   int32_t* __restrict__ sel,
                                                                   int32_t* __restrict__ sel_count) {
    static_assert(kSelThreads == 256u, "radix select: one histogram bin per thread");
    __shared__ uint32_t s_pool[kSelCutoffPoolSize];  // 32,768 B (samples/bitmap/fallback s_keys | vals[2048] | ids[2048])
    __shared__ uint32_t red[kSelWaves];              //     32 B
    __shared__ uint32_t wtot[2][kSelWaves];          //     64 B
    __shared__ uint32_t s_hist[256];                 //  1,024 B
    __shared__ uint32_t s_rsel[2];                   //      8 B
    __shared__ uint32_t s_tail;                      //      4 B
    __shared__ uint32_t s_tie_bound;                 //      4 B

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t t    = blockIdx.x;
    const int32_t  pos  = tok_pos[t];
    const int32_t  slot = tok_slot[t];
    int32_t*       out  = sel + uint64_t(t) * kSelCap;
    if (slot < 0 || pos < 0) {
        if (tid == 0u) sel_count[t] = 0;
        return;
    }
    const uint32_t L = uint32_t(pos) + 1u;
    if (L <= kSelCap) {  // exact dense: every causal token (invariant preserved verbatim)
        for (uint32_t i = tid; i < L; i += kSelThreads) out[i] = int32_t(i);
        if (tid == 0u) sel_count[t] = int32_t(L);
        return;
    }
    const uint32_t n_c_raw = L / kCmp;
    const uint32_t n_c     = n_c_raw < max_groups ? n_c_raw : max_groups;
    const uint32_t forced  = ((L % kCmp) == 0u) ? (n_c_raw - 1u) : 0xFFFFFFFFu;
    const uint32_t K       = kQ4QsaTopkGroups - ((forced != 0xFFFFFFFFu) ? 1u : 0u);
    const float*   sc      = scores + uint64_t(t) * max_groups;

    if (K > 0u && n_c <= kSelCutoffBitWords * 32u) {
        s_hist[tid] = 0u;
        if (tid == 0u) s_tail = 0u;
        q4_lds_barrier();

        uint32_t guess = 0u;
        if (n_c > kSelCutoffCap) {
            const uint32_t samples = ((n_c >> 3) < kSelCutoffBitWords) ? (n_c >> 3) : kSelCutoffBitWords;
            for (uint32_t base = 0u; base < samples; base += 4u * kSelThreads) {
                const uint32_t i0 = base + tid;
                const uint32_t i1 = i0 + kSelThreads;
                const uint32_t i2 = i1 + kSelThreads;
                const uint32_t i3 = i2 + kSelThreads;
                const float    f0 = (i0 < samples) ? sc[(i0 * n_c) / samples] : 0.0f;
                const float    f1 = (i1 < samples) ? sc[(i1 * n_c) / samples] : 0.0f;
                const float    f2 = (i2 < samples) ? sc[(i2 * n_c) / samples] : 0.0f;
                const float    f3 = (i3 < samples) ? sc[(i3 * n_c) / samples] : 0.0f;
                if (i0 < samples) s_pool[i0] = score_key(f0);
                if (i1 < samples) s_pool[i1] = score_key(f1);
                if (i2 < samples) s_pool[i2] = score_key(f2);
                if (i3 < samples) s_pool[i3] = score_key(f3);
            }
            q4_lds_barrier();
            const float expected = float(K) * float(samples) / float(n_c);
            uint32_t    aim      = static_cast<uint32_t>(expected + 4.5f * sqrtf(expected) + 2.0f);
            if (aim < 1u) aim = 1u;
            if (aim > samples) aim = samples;
            guess = qsa_lds_radix_select_desc(s_pool, samples, aim, s_hist, wtot[0], s_rsel);
        }

        const uint32_t lane_mask_lt = (1u << lane) - 1u;
        auto           compact_one  = [&](uint32_t g, uint32_t key) __attribute__((always_inline)) {
            const bool     member  = (g < n_c) && (g != forced) && (key >= guess);
            const uint32_t mask32  = static_cast<uint32_t>(__ballot(member));
            const uint32_t matches = __popc(mask32);
            if (matches != 0u) {
                uint32_t start = 0u;
                if (lane == 0u) start = atomicAdd(&s_tail, matches);
                start = static_cast<uint32_t>(__shfl(static_cast<int>(start), 0)) + __popc(mask32 & lane_mask_lt);
                if (member && start < kSelCutoffCap) {
                    s_pool[kSelCutoffPoolVals + start] = key;
                    s_pool[kSelCutoffPoolIds + start]  = g;
                }
            }
        };
        for (uint32_t base = 0u; base < n_c; base += 4u * kSelThreads) {
            const uint32_t g0 = base + tid;
            const uint32_t g1 = g0 + kSelThreads;
            const uint32_t g2 = g1 + kSelThreads;
            const uint32_t g3 = g2 + kSelThreads;
            const float    f0 = (g0 < n_c) ? sc[g0] : 0.0f;
            const float    f1 = (g1 < n_c) ? sc[g1] : 0.0f;
            const float    f2 = (g2 < n_c) ? sc[g2] : 0.0f;
            const float    f3 = (g3 < n_c) ? sc[g3] : 0.0f;
            compact_one(g0, score_key(f0));
            compact_one(g1, score_key(f1));
            compact_one(g2, score_key(f2));
            compact_one(g3, score_key(f3));
        }
        q4_lds_barrier();

        const uint32_t count = s_tail;
        if (count >= K && count <= kSelCutoffCap) {
            const uint32_t thr = qsa_lds_radix_select_desc(s_pool + kSelCutoffPoolVals, count, K, s_hist, wtot[0], s_rsel);
            uint32_t       cgt = 0u;
            for (uint32_t i = tid; i < count; i += kSelThreads) {
                cgt += (s_pool[kSelCutoffPoolVals + i] > thr) ? 1u : 0u;
            }
            const uint32_t total_gt = block_count(cgt, red);
            const uint32_t m_ties   = (K > total_gt) ? (K - total_gt) : 0u;
            const uint32_t words    = (n_c + 31u) >> 5;
            const uint32_t a        = (words * tid) >> 8;
            const uint32_t b        = (words * (tid + 1u)) >> 8;
            for (uint32_t w = tid; w < words; w += kSelThreads) s_pool[w] = 0u;
            q4_lds_barrier();

            if (m_ties > 0u) {
                for (uint32_t i = tid; i < count; i += kSelThreads) {
                    if (s_pool[kSelCutoffPoolVals + i] == thr) {
                        const uint32_t id = s_pool[kSelCutoffPoolIds + i];
                        atomicOr(&s_pool[id >> 5], 1u << (id & 31u));
                    }
                }
                q4_lds_barrier();
                uint32_t here = 0u;
                for (uint32_t w = a; w < b; ++w) here += __popc(s_pool[w]);
                uint32_t       tie_tot = 0u;
                const uint32_t before  = qsa_block_excl_scan(here, wtot[0], tie_tot);
                (void)tie_tot;
                if (before >= m_ties) {
                    for (uint32_t w = a; w < b; ++w) s_pool[w] = 0u;
                } else if (before + here > m_ties) {
                    uint32_t rem = m_ties - before;
                    for (uint32_t w = a; w < b; ++w) {
                        uint32_t word = s_pool[w];
                        if (rem == 0u) {
                            s_pool[w] = 0u;
                        } else {
                            const uint32_t pc = __popc(word);
                            if (pc <= rem) {
                                rem -= pc;
                            } else {
                                uint32_t kept = 0u;
                                while (rem > 0u) {
                                    const uint32_t lsb = word & (~word + 1u);
                                    kept |= lsb;
                                    word ^= lsb;
                                    --rem;
                                }
                                s_pool[w] = kept;
                            }
                        }
                    }
                }
                q4_lds_barrier();
            }

            for (uint32_t i = tid; i < count; i += kSelThreads) {
                if (s_pool[kSelCutoffPoolVals + i] > thr) {
                    const uint32_t id = s_pool[kSelCutoffPoolIds + i];
                    atomicOr(&s_pool[id >> 5], 1u << (id & 31u));
                }
            }
            if (tid == 0u && forced < n_c) {
                atomicOr(&s_pool[forced >> 5], 1u << (forced & 31u));
            }
            q4_lds_barrier();

            uint32_t here = 0u;
            for (uint32_t w = a; w < b; ++w) here += __popc(s_pool[w]);
            uint32_t out_groups = 0u;
            uint32_t at         = qsa_block_excl_scan(here, wtot[0], out_groups);
            for (uint32_t w = a; w < b; ++w) {
                uint32_t word = s_pool[w];
                while (word != 0u) {
                    const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(word)) - 1);
                    const uint32_t g   = (w << 5) + bit;
                    const uint32_t si  = at++;
#pragma unroll
                    for (uint32_t qq = 0u; qq < kCmp; ++qq) out[si * kCmp + qq] = int32_t(g * kCmp + qq);
                    word &= word - 1u;
                }
            }
            const uint32_t tail0 = n_c_raw * kCmp;
            const uint32_t ntail = L - tail0;
            if (tid < ntail) out[out_groups * kCmp + tid] = int32_t(tail0 + tid);
            if (tid == 0u) sel_count[t] = int32_t(out_groups * kCmp + ntail);
            return;
        }
        q4_lds_barrier();
    }

    // Fallback: exact `qsa_select_opt_row<false>`, reusing `s_pool[0..kSelLdsCap)` as `s_keys`.
    qsa_select_opt_row<false>(t, tok_pos, tok_slot, scores, max_groups, sel, sel_count,
                              *reinterpret_cast<uint32_t (*)[kSelLdsCap]>(s_pool), red, wtot, s_hist, s_rsel, s_tie_bound);
}

// ---------------------------------------------------------------------------------------------------------
// [P22-W2] k_qsa_score_select_fused_p22 (MAGNETO_Q4_GQA_DECODE_FUSE_P22, T <= 16): k_qsa_score_opt + k_qsa_select_opt in ONE launch.
//   Grid = k_qsa_score_opt's (gx = min(ceil(gbound / 16), 240) x-blocks per row, gy = stall-padded T rows; padding rows t >= T
//   exit), block 256 = k_qsa_select_opt's 8 waves, LDS = k_qsa_select_opt's 17.5 KB. Per row t (block-uniform branches):
//   - slot < 0 / pos < 0 / L <= 2051 (k_qsa_select_opt's early rows: count 0 / exact dense [0, pos]): x-block 0 runs the select row,
//     every other x-block exits at once; the arrival counter is never touched (the unfused score kernel skips these rows too).
//   - L > 2051: every x-block runs k_qsa_score_opt's group loop verbatim (16 lanes per group, same FMA order, same store;
//     half-waves with g >= limit simply skip it instead of returning) -> agent RELEASE fence -> LDS-only barrier -> thread 0
//     bumps g_q4_qsa_arrive_p22[t] (relaxed agent RMW; skipped when gx == 1) -> LDS-only barrier broadcast. The gx-th arriver
//     resets the word to 0 and runs qsa_select_opt_row<true> for row t: every score read is an agent-scope relaxed atomic load
//     (no acquire fence / buffer_inv / global_inv), every LDS barrier is q4_lds_barrier.
//   0-bit-diff vs k_qsa_score_opt + k_qsa_select_opt (same scores bits, same selection code, same `scores` buffer contents) and
//   rows_exact (row t's work never depends on T). The arrival limit gx = gridDim.x is a launch constant (HipGraph-invariant).
// ---------------------------------------------------------------------------------------------------------
__device__ uint32_t g_q4_qsa_arrive_p22[detail::kGqaDecodeFuseP22MaxTokens] = {};

__global__ __launch_bounds__(kSelThreads) void k_qsa_score_select_fused_p22(const int32_t* __restrict__ tok_pos,
                                                                            const int32_t* __restrict__ tok_slot,
                                                                            const uint16_t* __restrict__ iq_out,
                                                                            const uint8_t* __restrict__ groups,
                                                                            uint64_t groups_stride, float* scores,
                                                                            uint32_t max_groups, uint32_t T,
                                                                            int32_t* __restrict__ sel,
                                                                            int32_t* __restrict__ sel_count) {
    static_assert(kSelThreads == 256u, "score blocks are 8 waves (k_qsa_score_opt) = the select block (k_qsa_select_opt)");
    __shared__ uint32_t s_keys[kSelLdsCap];  // 16,384 B  (k_qsa_select_opt's LDS, verbatim)
    __shared__ uint32_t red[kSelWaves];
    __shared__ uint32_t wtot[2][kSelWaves];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_rsel[2];
    __shared__ uint32_t s_tie_bound;
    __shared__ uint32_t s_last;

    const uint32_t t = blockIdx.y;
    if (t >= T) return;  // stall-avoidance padding row (block-uniform)
    const int32_t pos  = tok_pos[t];
    const int32_t slot = tok_slot[t];
    if (slot < 0 || pos < 0 || uint32_t(pos) + 1u <= kSelCap) {  // block-uniform: no score for this row
        if (blockIdx.x == 0u) {
            qsa_select_opt_row<true>(t, tok_pos, tok_slot, scores, max_groups, sel, sel_count, s_keys, red, wtot, s_hist,
                                     s_rsel, s_tie_bound);
        }
        return;
    }

    // ---- scores: k_qsa_score_opt's body (its per-half-wave `return`s become a skipped loop: all threads reach the hand-off) ----
    {
        const uint32_t lane   = threadIdx.x & 31u;
        const uint32_t sub    = lane & 15u;
        const uint32_t half   = lane >> 4;
        const uint32_t L      = uint32_t(pos) + 1u;
        const uint32_t n_c    = L / kCmp;
        const uint32_t limit  = (n_c < max_groups) ? n_c : max_groups;
        const uint32_t stride = gridDim.x * 16u;
        uint32_t       g      = (blockIdx.x * 8u + (threadIdx.x >> 5)) * 2u + half;
        if (g < limit) {  // half-wave uniform (group16_sum never crosses a 16-lane boundary)
            static_assert(kQsaNh <= 8u, "k_qsa_score_select_fused_p22 iq register hoist sized for <= 8 indexer heads");
            uint4 qu[kQsaNh];
#pragma unroll
            for (uint32_t hh = 0u; hh < kQsaNh; ++hh) {
                qu[hh] = *reinterpret_cast<const uint4*>(iq_out + (uint64_t(t) * kQsaNh + hh) * kQsaHd + sub * 8u);
            }
            const auto* keys = reinterpret_cast<const uint16_t*>(groups + uint64_t(slot) * groups_stride) + sub * 8u;
            uint4       ku   = *reinterpret_cast<const uint4*>(keys + uint64_t(g) * kQsaHd);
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
    }

    // ---- hand-off: release this block's score stores, then the gx-th arriver of row t selects ----
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");  // this thread's score stores are device-visible ...
    q4_lds_barrier();                                    // ... for every thread of the block before the arrival
    if (gridDim.x > 1u) {                               // launch-uniform
        if (threadIdx.x == 0u) {
            const uint32_t prev = __hip_atomic_fetch_add(&g_q4_qsa_arrive_p22[t], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const bool     last = (prev + 1u == gridDim.x);
            if (last) __hip_atomic_store(&g_q4_qsa_arrive_p22[t], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);  // self-reset
            s_last = last ? 1u : 0u;
        }
        q4_lds_barrier();
        if (s_last == 0u) return;  // block-uniform: not the last x-block of row t
    }
    qsa_select_opt_row<true>(t, tok_pos, tok_slot, scores, max_groups, sel, sel_count, s_keys, red, wtot, s_hist, s_rsel,
                             s_tie_bound);
}

// MAGNETO_Q4_QSA_CUTOFF_1PASS (default 1, "0" disables): 1-pass sampled QSA block top-k cutoff (`k_qsa_select_cutoff`)
// when `ctx > kSelCutoffCap * kCmp` (n_c > 2048). Read ONCE per process (HipGraph-invariant).
std::atomic<int>      g_qsa_cutoff_1pass_override{-1};
std::atomic<uint64_t> g_qsa_cutoff_1pass_launches{0};

bool qsa_cutoff_1pass_on() noexcept {
    const int ov = g_qsa_cutoff_1pass_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_QSA_CUTOFF_1PASS");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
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

// MAGNETO_Q4_GQA_W12 (default 1, "0" disables): k_qsa_score_w12 for prefill (T >= 16) under the 7B-opt path.
// Test override: -1 = env / default, 0 = legacy k_qsa_score_opt, > 0 = k_qsa_score_w12.
std::atomic<int> g_qsa_w12_override{-1};

bool qsa_w12_enabled() noexcept {
    const int ov = g_qsa_w12_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GQA_W12");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P29-W6] MAGNETO_Q4_GQA_QSA_T16_P29W6 (default 0, opt-in: non-empty and != "0" enables; pruned after A/B #19894; public hooks in
// qwen4_gqa_qsa.hpp). Read ONCE per process
// (HipGraph-invariant). Test override: -1 = env / default, 0 = off, else on (stored 1). Counter: k_qsa_score_select_fused_p22 enqueues at
// T >= kW12MinT taken through the P29W6 slot (knob on; host enqueues / captures, not replays). The P22 QSA counter counts them too.
std::atomic<int>      g_qsa_t16_p29w6_override{-1};
std::atomic<uint64_t> g_qsa_t16_p29w6_launches{0};

// Knob value (override / env), no yield rule.
bool qsa_t16_p29w6_knob() noexcept {
    const int ov = g_qsa_t16_p29w6_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GQA_QSA_T16_P29W6");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0"; // [P29-W6 pruned to opt-in 0 after A/B (#19894)]
    }();
    return enabled;
}

// Dispatch: an override >= 0 is final; at -1 the knob yields to an explicitly pinned W12 override (the P16-W12 / P22-W2 suites keep
// their exact pre-P29W6 routes).
bool qsa_t16_p29w6_dispatch() noexcept {
    const int ov = g_qsa_t16_p29w6_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (g_qsa_w12_override.load(std::memory_order_relaxed) >= 0) return false;
    return qsa_t16_p29w6_knob();
}

// [P16-W16] MAGNETO_Q4_QSA_FUSE_W16 (default 1, "0" disables): k_qsa_update_fused_w16 (norm_rope + compress + pending in
// ONE launch) for T <= 16. Read ONCE per process (HipGraph-invariant). Test override: -1 = env / default, 0 = off, else on.
std::atomic<int>      g_qsa_fuse_w16_override{-1};
std::atomic<uint64_t> g_qsa_fuse_w16_launches{0};

bool qsa_fuse_w16_on() noexcept {
    const int ov = g_qsa_fuse_w16_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_QSA_FUSE_W16");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

// [P22-W2] MAGNETO_Q4_GQA_DECODE_FUSE_P22 (default 1, "0" disables; public hooks at the end of this file). Read ONCE per process
// (HipGraph-invariant). Test override: -1 = env / default, 0 = off, else on. Counters: fused enqueues / captures (not replays).
std::atomic<int>      g_gqa_decode_fuse_p22_override{-1};
std::atomic<uint64_t> g_gqa_decode_fuse_p22_qsa_launches{0};
std::atomic<uint64_t> g_gqa_decode_fuse_p22_attn_launches{0};

// =========================================================================================================
// [P25] Tree verify kernels (descriptor layout: qwen4_gdn.hpp "[P25]"). The batch is ONE sequence whose row t is tree node t:
// tok_pos[t] = pos0 + depth[t] (logical), the descriptor's path[t][d] = physical position (pos0 + node) of t's depth-d
// ancestor. Every arithmetic expression below is copied from the sequential kernel it stands in for.
// =========================================================================================================

// q / k norm + RoPE at the LOGICAL position, K / V written at the PHYSICAL slot (gqa_qk_norm_rope_body<kKvMode, true>).
template <uint32_t kKvMode>
__global__ __launch_bounds__(256) void k_gqa_qk_norm_rope_tree_p25(const uint16_t* __restrict__ qg,
                                                                   const uint16_t* __restrict__ k_raw,
                                                                   const uint16_t* __restrict__ v_raw,
                                                                   const uint16_t* __restrict__ q_norm_w,
                                                                   const uint16_t* __restrict__ k_norm_w,
                                                                   const int32_t* __restrict__ tok_pos,
                                                                   const int32_t* __restrict__ tok_slot,
                                                                   uint8_t* k_cache, uint8_t* v_cache,
                                                                   [[maybe_unused]] float* k_scales,
                                                                   [[maybe_unused]] float* v_scales,
                                                                   [[maybe_unused]] uint64_t scale_stride,
                                                                   const int32_t* __restrict__ page_table,
                                                                   uint32_t max_pages, uint32_t page_tokens,
                                                                   uint64_t page_stride,
                                                                   uint16_t* __restrict__ q_out, uint16_t* __restrict__ gate_out,
                                                                   uint32_t nq, uint32_t nkv, uint32_t rot, float theta,
                                                                   float eps, uint32_t num_tokens,
                                                                   const int32_t* __restrict__ tree,
                                                                   [[maybe_unused]] uint64_t v_page_stride = 0u,
                                                                   [[maybe_unused]] uint64_t v_scale_stride = 0u) {
    gqa_qk_norm_rope_body<kKvMode, true>(qg, k_raw, v_raw, q_norm_w, k_norm_w, tok_pos, tok_slot, k_cache, v_cache, k_scales,
                                         v_scales, scale_stride, page_table, max_pages, page_tokens, page_stride, q_out, gate_out,
                                         nq, nkv, rot, theta, eps, num_tokens, tree + kQ4TreeOffKvPos, v_page_stride,
                                         v_scale_stride);
}

// Per-node QSA scores (L > 2051 rows only), score[t][g] for every complete group g < (pos + 1) / 4 of node t's LOGICAL
// sequence: groups g < pos0 / 4 are complete before the window (their compressed key is in ik_groups); a group that
// completes inside the window (4 g + 3 >= pos0) is a VIRTUAL key built from node t's own path exactly like k_qsa_compress
// builds it in sequential decode: positions q < pos0 from the committed pending ring entry q & 15 (untouched by a tree
// forward), q >= pos0 from ik_tree[path node], summed in ascending q, rA(x * 0.25), RoPE-64 at 4 g, BF16. Scoring copies
//   kOpt == true : k_qsa_score_opt (16 lanes x 8 dims per group, group16_sum)  [MAGNETO_Q4_QSA_7B_OPT, default]
//   kOpt == false: k_qsa_score     (32 lanes x 4 dims per group, wave32_sum)
// grid (gx, >= T), block 256 (8 waves); groups grid-stride. Rows t >= T, dummy rows and L <= 2051 rows exit at once.
template <bool kOpt>
__global__ __launch_bounds__(256) void k_qsa_tree_score_p25(const int32_t* __restrict__ tok_pos,
                                                            const int32_t* __restrict__ tok_slot,
                                                            const uint16_t* __restrict__ iq_out,
                                                            const uint8_t* __restrict__ groups, uint64_t groups_stride,
                                                            const uint8_t* __restrict__ pending, uint64_t pending_stride,
                                                            const uint16_t* __restrict__ ik_tree,
                                                            const int32_t* __restrict__ tree, float* __restrict__ scores,
                                                            uint32_t max_groups, uint32_t T, uint32_t rot, float theta) {
    constexpr uint32_t kE      = kOpt ? 8u : 4u;    // dims per lane
    constexpr uint32_t kLanes  = kOpt ? 16u : 32u;  // lanes per group
    constexpr uint32_t kGpw    = 32u / kLanes;      // groups per wave
    constexpr uint32_t kPartX  = kOpt ? 4u : 8u;    // lane xor of the RoPE partner (dim d <-> d + 32)
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub  = lane & (kLanes - 1u);
    const uint32_t half = kOpt ? (lane >> 4) : 0u;
    const uint32_t t    = blockIdx.y;
    if (t >= T) return;
    const int32_t pos  = tok_pos[t];
    const int32_t slot = tok_slot[t];
    if (slot < 0 || pos < 0) return;
    const uint32_t L = uint32_t(pos) + 1u;
    if (L <= kSelCap) return;
    const uint32_t n_c    = L / kCmp;
    const uint32_t limit  = (n_c < max_groups) ? n_c : max_groups;
    const uint32_t stride = gridDim.x * 8u * kGpw;
    uint32_t       g      = (blockIdx.x * 8u + (threadIdx.x >> 5)) * kGpw + half;
    if (g >= limit) return;  // (half-)wave uniform
    const int32_t  pos0   = tree[kQ4TreeOffPos0];
    const uint32_t n_hist = pos0 > 0 ? uint32_t(pos0) / kCmp : 0u;  // groups complete before the window
    const int32_t* path   = tree + kQ4TreeOffPath + t * kQ4TreeMaxNodes;
    const uint32_t d0     = sub * kE;                                 // first dim of this lane
    const auto*    keys   = reinterpret_cast<const uint16_t*>(groups + uint64_t(slot) * groups_stride);
    const auto*    pend   = reinterpret_cast<const uint16_t*>(pending + uint64_t(slot) * pending_stride);

    float qf[kQsaNh][kE];
#pragma unroll
    for (uint32_t hh = 0u; hh < kQsaNh; ++hh) {
        const uint16_t* qp = iq_out + (uint64_t(t) * kQsaNh + hh) * kQsaHd + d0;
#pragma unroll
        for (uint32_t e = 0u; e < kE; ++e) qf[hh][e] = bf2f(qp[e]);
    }
    for (;;) {
        float kf[kE];
        if (g < n_hist) {
            const uint16_t* kp = keys + uint64_t(g) * kQsaHd + d0;
#pragma unroll
            for (uint32_t e = 0u; e < kE; ++e) kf[e] = bf2f(kp[e]);
        } else {
            // virtual key of a group completed along node t's path (k_qsa_compress arithmetic, lane-permuted dims)
            float x[kE];
#pragma unroll
            for (uint32_t e = 0u; e < kE; ++e) x[e] = 0.0f;
            for (uint32_t qq = 0u; qq < kCmp; ++qq) {
                const int32_t   q   = int32_t(g * kCmp + qq);
                const int32_t   pq  = (q >= pos0) ? path[q - pos0] : -1;
                const uint16_t* src = (q < pos0) ? (pend + uint64_t(uint32_t(q) & (kRing - 1u)) * kQsaHd)
                                                 : (ik_tree + uint64_t(pq >= pos0 ? uint32_t(pq - pos0) : 0u) * kQsaHd);
#pragma unroll
                for (uint32_t e = 0u; e < kE; ++e) x[e] += bf2f(src[d0 + e]);
            }
#pragma unroll
            for (uint32_t e = 0u; e < kE; ++e) x[e] = rA_f32(x[e] * 0.25f);
            // RoPE-64 pairs (i, i + 32): lo half in lanes with d0 < 32, hi half in d0 in [32, 64), partner = lane ^ kPartX
            // (same group of kLanes lanes); rope_pair's exact expressions at position 4 g.
#pragma unroll
            for (uint32_t e = 0u; e < kE; ++e) {
                const float other = __shfl_xor(x[e], int(kPartX), 32);  // every lane of the group participates
                const uint32_t d  = d0 + e;
                if (d < 64u) {
                    const uint32_t i   = d & 31u;
                    const float    inv = 1.0f / powf(theta, float(2u * i) / float(rot));
                    const float    ang = float(int32_t(g * kCmp)) * inv;
                    const float    cs  = cosf(ang);
                    const float    sn  = sinf(ang);
                    if (d < 32u) {
                        const float a = x[e], b = other;  // lo' = a cs - b sn
                        x[e]          = a * cs - b * sn;
                    } else {
                        const float a = other, b = x[e];  // hi' = b cs + a sn
                        x[e]          = b * cs + a * sn;
                    }
                }
            }
#pragma unroll
            for (uint32_t e = 0u; e < kE; ++e) kf[e] = bf2f(f2bf_rne(x[e]));
        }
        float sc = 0.0f;
#pragma unroll
        for (uint32_t hh = 0u; hh < kQsaNh; ++hh) {
            float p = qf[hh][0] * kf[0];
#pragma unroll
            for (uint32_t e = 1u; e < kE; ++e) p = fmaf(qf[hh][e], kf[e], p);
            const float dsum = kOpt ? group16_sum(p) : wave32_sum(p);
            sc += (dsum > 0.0f) ? dsum : 0.0f;
        }
        if (sub == 0u) scores[uint64_t(t) * max_groups + g] = sc / sqrtf(float(kQsaHd));
        g += stride;
        if (g >= limit) break;  // (half-)wave uniform
    }
}

// Logical selection -> PHYSICAL positions: entries >= pos0 (the node's own path, the list's ascending tail) become
// path[t][q - pos0]. Ascending logical order == ascending physical order (topological tree), so the attention walks the
// same positions in the same order as sequential decode. grid (T), block 256.
__global__ __launch_bounds__(256) void k_qsa_tree_list_p25(const int32_t* __restrict__ tok_pos,
                                                           const int32_t* __restrict__ tok_slot,
                                                           const int32_t* __restrict__ tree, int32_t* __restrict__ sel,
                                                           const int32_t* __restrict__ sel_count, uint32_t T) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    if (tok_slot[t] < 0 || tok_pos[t] < 0) return;
    const int32_t  pos0  = tree[kQ4TreeOffPos0];
    const int32_t* path  = tree + kQ4TreeOffPath + t * kQ4TreeMaxNodes;
    const int32_t  count = sel_count[t];
    int32_t*       out   = sel + uint64_t(t) * kSelCap;
    for (int32_t i = int32_t(threadIdx.x); i < count; i += int32_t(blockDim.x)) {
        const int32_t v = out[i];
        if (v >= pos0) out[i] = path[v - pos0];
    }
}

// Post-commit compaction, one launch per rank. grid (num_layers, nkv + 1), block 256 (8 waves).
//   blockIdx.y < nkv  : K / V (+ 1 B scales) rows of KV head y: every source row pos0 + win[j] (j = 1 .. L - 1, win[j] != j)
//                       is staged in LDS first, ONE LDS barrier, then written to pos0 + j (alias-safe for any order).
//   blockIdx.y == nkv : QSA replay of positions pos0 .. pos0 + L - 1 by wave 0 alone, in order, exactly L sequential T = 1
//                       updates: p % 4 == 3 -> k_qsa_compress of group p / 4 (ring entries + the row itself), else the
//                       k_qsa_pending ring write (lane-local elements: program order is the dependence order).
// PRIV = 0: the kernel argument is NEVER dynamically indexed. win[0 .. L) (validated in 0 .. 15 on the host) is nibble-packed
// Per-layer compact params: NO 16-element arrays -> tiny by-value struct (~140 B) and SSP=0!
struct TreeCompactDev {
    const int32_t*  page_table     = nullptr;
    uint64_t        page_stride    = 0;
    uint64_t        scale_stride   = 0;  // F32 elements (kv_mode==1) or U16 elements (kv_mode==2) per K scale page
    uint64_t        v_page_stride  = 0;  // kv_mode==2: V data page stride
    uint64_t        v_scale_stride = 0;  // kv_mode==2: U16 elements per V scale page
    uint64_t        pend_stride    = 0;
    uint64_t        grp_stride     = 0;
    uint64_t        win_pack       = 0;  // win[j] = (win_pack >> 4 j) & 0xF for j < num_kept (win[0] = 0)
    uint32_t        max_pages      = 0;
    uint32_t        page_tokens    = 0;
    uint32_t        nkv            = 0;
    uint32_t        kv_mode        = 0;  // 0 = BF16, 1 = 1B (fp8/q8), 2 = WHT-128 K8/V4
    int32_t         slot           = -1;
    int32_t         pos0           = 0;
    uint32_t        num_kept       = 0;
    uint32_t        move_kv        = 0;
    uint32_t        replay_qsa     = 0;
    uint32_t        rot            = 64;
    float           theta          = 0.0f;
    uint32_t        max_groups     = 0;
    uint8_t*        k              = nullptr;
    uint8_t*        v              = nullptr;
    float*          ks             = nullptr;
    float*          vs             = nullptr;
    uint8_t*        pend           = nullptr;
    uint8_t*        grp            = nullptr;
    const uint16_t* ik             = nullptr;
};
static_assert(kQ4TreeMaxNodes * 4u <= 64u, "win_pack holds 16 nibbles");

__device__ __forceinline__ uint32_t tree_win(const TreeCompactDev& a, uint32_t j) {
    return static_cast<uint32_t>((a.win_pack >> (4u * j)) & 0xFu);
}

__device__ __forceinline__ void tree_kv_loc(const TreeCompactDev& a, int32_t pos, uint32_t kvh, uint64_t& off, uint64_t& sidx) {
    const int32_t  page = a.page_table[uint64_t(a.slot) * a.max_pages + uint32_t(pos) / a.page_tokens];
    const uint32_t row  = uint32_t(pos) % a.page_tokens;
    const uint64_t ri   = uint64_t(row) * a.nkv + kvh;
    off                 = uint64_t(page) * a.page_stride + ri * (a.kv_mode != 0u ? kGqaHd : kGqaHd * 2u);
    sidx                = uint64_t(page) * a.scale_stride + ri;
}

__global__ __launch_bounds__(256) void k_gqa_compact_tree_kv_p25(const TreeCompactDev a) {
    __shared__ uint4 s_k[kQ4TreeMaxNodes][32];
    __shared__ uint4 s_v[kQ4TreeMaxNodes][32];
    __shared__ float s_ks[kQ4TreeMaxNodes];
    __shared__ float s_vs[kQ4TreeMaxNodes];
    const uint32_t y    = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t w    = threadIdx.x >> 5;
    const uint32_t L    = a.num_kept < kQ4TreeMaxNodes ? a.num_kept : kQ4TreeMaxNodes;
    if (a.slot < 0) return;  // block-uniform
    if (y < a.nkv) {
        if (a.move_kv == 0u || a.k == nullptr || a.v == nullptr) return;  // block-uniform, before the barrier
        const uint32_t kvh = y;
        // (1) stage every moving source row (wave w: rows j = 1 + w, 9 + w)
        for (uint32_t j = 1u + w; j < L; j += 8u) {
            const uint32_t src = tree_win(a, j);
            if (src == j) continue;
            if (a.kv_mode == 2u) {
                const int32_t  spos = a.pos0 + int32_t(src);
                const int32_t  page = a.page_table[uint64_t(a.slot) * a.max_pages + uint32_t(spos) / a.page_tokens];
                const uint32_t row  = uint32_t(spos) % a.page_tokens;
                const uint64_t ri   = uint64_t(row) * a.nkv + kvh;
                const uint64_t koff = uint64_t(page) * a.page_stride + ri * kGqaHd;
                const uint64_t voff = uint64_t(page) * a.v_page_stride + ri * (kGqaHd / 2u);
                const uint2    kk   = *(reinterpret_cast<const uint2*>(a.k + koff) + lane);
                const uint32_t vv   = *(reinterpret_cast<const uint32_t*>(a.v + voff) + lane);
                const uint32_t ksc  = (lane < 16u) ? reinterpret_cast<const uint16_t*>(a.ks)[uint64_t(page) * a.scale_stride + ri * 16u + lane] : 0u;
                const uint32_t vsc  = (lane < 8u) ? reinterpret_cast<const uint16_t*>(a.vs)[uint64_t(page) * a.v_scale_stride + ri * 8u + lane] : 0u;
                s_k[j][lane]        = make_uint4(kk.x, kk.y, ksc, 0u);
                s_v[j][lane]        = make_uint4(vv, 0u, vsc, 0u);
            } else {
                uint64_t off = 0u, sidx = 0u;
                tree_kv_loc(a, a.pos0 + int32_t(src), kvh, off, sidx);
                if (a.kv_mode == 1u) {
                    const uint2 kk = *(reinterpret_cast<const uint2*>(a.k + off) + lane);
                    const uint2 vv = *(reinterpret_cast<const uint2*>(a.v + off) + lane);
                    s_k[j][lane]   = make_uint4(kk.x, kk.y, 0u, 0u);
                    s_v[j][lane]   = make_uint4(vv.x, vv.y, 0u, 0u);
                    if (lane == 0u) {
                        s_ks[j] = a.ks[sidx];
                        s_vs[j] = a.vs[sidx];
                    }
                } else {
                    s_k[j][lane] = *(reinterpret_cast<const uint4*>(a.k + off) + lane);
                    s_v[j][lane] = *(reinterpret_cast<const uint4*>(a.v + off) + lane);
                }
            }
        }
        q4_lds_barrier();
        // (2) write them to their committed slots
        for (uint32_t j = 1u + w; j < L; j += 8u) {
            if (tree_win(a, j) == j) continue;
            if (a.kv_mode == 2u) {
                const int32_t  dpos = a.pos0 + int32_t(j);
                const int32_t  page = a.page_table[uint64_t(a.slot) * a.max_pages + uint32_t(dpos) / a.page_tokens];
                const uint32_t row  = uint32_t(dpos) % a.page_tokens;
                const uint64_t ri   = uint64_t(row) * a.nkv + kvh;
                const uint64_t koff = uint64_t(page) * a.page_stride + ri * kGqaHd;
                const uint64_t voff = uint64_t(page) * a.v_page_stride + ri * (kGqaHd / 2u);
                const uint4    kk   = s_k[j][lane];
                const uint4    vv   = s_v[j][lane];
                *(reinterpret_cast<uint2*>(a.k + koff) + lane)    = make_uint2(kk.x, kk.y);
                *(reinterpret_cast<uint32_t*>(a.v + voff) + lane) = vv.x;
                if (lane < 16u) {
                    reinterpret_cast<uint16_t*>(a.ks)[uint64_t(page) * a.scale_stride + ri * 16u + lane] =
                        static_cast<uint16_t>(kk.z);
                }
                if (lane < 8u) {
                    reinterpret_cast<uint16_t*>(a.vs)[uint64_t(page) * a.v_scale_stride + ri * 8u + lane] =
                        static_cast<uint16_t>(vv.z);
                }
            } else {
                uint64_t off = 0u, sidx = 0u;
                tree_kv_loc(a, a.pos0 + int32_t(j), kvh, off, sidx);
                if (a.kv_mode == 1u) {
                    const uint4 kk = s_k[j][lane];
                    const uint4 vv = s_v[j][lane];
                    *(reinterpret_cast<uint2*>(a.k + off) + lane) = make_uint2(kk.x, kk.y);
                    *(reinterpret_cast<uint2*>(a.v + off) + lane) = make_uint2(vv.x, vv.y);
                    if (lane == 0u) {
                        a.ks[sidx] = s_ks[j];
                        a.vs[sidx] = s_vs[j];
                    }
                } else {
                    *(reinterpret_cast<uint4*>(a.k + off) + lane) = s_k[j][lane];
                    *(reinterpret_cast<uint4*>(a.v + off) + lane) = s_v[j][lane];
                }
            }
        }
        return;
    }
    // ---- QSA replay (wave 0 only; no barrier on this path) ----
    if (a.replay_qsa == 0u || w != 0u || a.pend == nullptr || a.grp == nullptr || a.ik == nullptr) return;
    auto* pend = reinterpret_cast<uint16_t*>(a.pend + uint64_t(a.slot) * a.pend_stride);
    auto* grp  = reinterpret_cast<uint16_t*>(a.grp + uint64_t(a.slot) * a.grp_stride);
    for (uint32_t j = 0u; j < L; ++j) {
        const int32_t   p   = a.pos0 + int32_t(j);
        const uint16_t* src = a.ik + uint64_t(tree_win(a, j)) * kQsaHd;
        if ((uint32_t(p) % kCmp) == kCmp - 1u) {
            const uint32_t g = uint32_t(p) / kCmp;
            if (g >= a.max_groups) continue;
            float x[4];
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) x[m] = 0.0f;
            for (uint32_t qq = 0u; qq < kCmp; ++qq) {
                const int32_t   pq = int32_t(g * kCmp + qq);
                const uint16_t* s  = (pq == p) ? src : (pend + uint64_t(uint32_t(pq) & (kRing - 1u)) * kQsaHd);
#pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) x[m] += bf2f(s[lane + 32u * m]);
            }
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) x[m] = rA_f32(x[m] * 0.25f);
            rope_pair(x[0], x[1], lane, a.rot, a.theta, int32_t(g * kCmp));
            uint16_t* dst = grp + uint64_t(g) * kQsaHd;
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) dst[lane + 32u * m] = f2bf_rne(x[m]);
        } else {
            uint16_t* dst = pend + uint64_t(uint32_t(p) & (kRing - 1u)) * kQsaHd;
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) dst[lane + 32u * m] = src[lane + 32u * m];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------------------
Status hip_err(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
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

uint64_t kv_eff_v_page_stride(const PagedKvView& kv) noexcept {
    if (!kv.kv_wht_q4) return kv.page_stride_bytes;
    return kv.v_page_stride_bytes != 0u ? kv.v_page_stride_bytes : (kv.page_stride_bytes / 2u);
}

uint64_t kv_eff_k_scale_stride(const PagedKvView& kv) noexcept {
    return kv.kv_wht_q4 ? (kv.scale_page_stride_bytes / 2u) : (kv.scale_page_stride_bytes / 4u);
}

uint64_t kv_eff_v_scale_stride(const PagedKvView& kv) noexcept {
    if (!kv.kv_wht_q4) return kv.scale_page_stride_bytes / 4u;
    const uint64_t sb = kv.v_scale_page_stride_bytes != 0u ? kv.v_scale_page_stride_bytes
                                                           : (kv.scale_page_stride_bytes / 2u);
    return sb / 2u;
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
    if ((kv.kv_fp8 ? 1 : 0) + (kv.kv_q8 ? 1 : 0) + (kv.kv_wht_q4 ? 1 : 0) > 1) {
        return bad("KV view: kv_fp8, kv_q8, and kv_wht_q4 are mutually exclusive");
    }
    if (kv.kv_wht_q4) {
        const uint64_t v_ps   = kv_eff_v_page_stride(kv);
        const uint64_t v_sc_b = kv.v_scale_page_stride_bytes != 0u ? kv.v_scale_page_stride_bytes
                                                                   : (kv.scale_page_stride_bytes / 2u);
        if (kv.page_stride_bytes < uint64_t(kv.page_tokens) * d.num_kv_heads * kGqaHd ||
            (kv.page_stride_bytes % 16u) != 0u || !aligned16(kv.k)) {
            return bad("WHT-Q4 KV K page stride too small / unaligned");
        }
        if (v_ps < uint64_t(kv.page_tokens) * d.num_kv_heads * (kGqaHd / 2u) || (v_ps % 16u) != 0u || !aligned16(kv.v)) {
            return bad("WHT-Q4 KV V page stride too small / unaligned");
        }
        if (kv.k_scales.dev_ptr == nullptr || kv.v_scales.dev_ptr == nullptr) return bad("WHT-Q4 KV scale views null");
        if (kv.scale_page_stride_bytes < uint64_t(kv.page_tokens) * d.num_kv_heads * (kGqaHd / 16u) * 2u ||
            (kv.scale_page_stride_bytes % 16u) != 0u || !aligned16(kv.k_scales)) {
            return bad("WHT-Q4 KV K scale page stride too small / unaligned");
        }
        if (v_sc_b < uint64_t(kv.page_tokens) * d.num_kv_heads * (kGqaHd / 32u) * 2u ||
            (v_sc_b % 16u) != 0u || !aligned16(kv.v_scales)) {
            return bad("WHT-Q4 KV V scale page stride too small / unaligned");
        }
        if (kv.k_scales.size / 2u > 0xFFFFFFFFull || kv.v_scales.size / 2u > 0xFFFFFFFFull) {
            return bad("WHT-Q4 KV scale slab exceeds 2^32 FP16 entries");
        }
        return Status::Ok();
    }
    // BF16 rows are 2 B / element, FP8 (E4M3) and symmetric INT8 rows 1 B / element.
    const bool     kv_1byte      = kv.kv_fp8 || kv.kv_q8;
    const uint64_t kv_elem_bytes = kv_1byte ? 1u : 2u;
    if (kv.page_stride_bytes < uint64_t(kv.page_tokens) * d.num_kv_heads * kGqaHd * kv_elem_bytes ||
        (kv.page_stride_bytes % 16u) != 0u || !aligned16(kv.k) || !aligned16(kv.v)) {
        return bad("KV page stride too small / unaligned");
    }
    if (kv_1byte) {
        // Scales: F32 [page][scale_page_stride_bytes / 4]; the kernels index them with a 32-bit float index.
        if (kv.k_scales.dev_ptr == nullptr || kv.v_scales.dev_ptr == nullptr) return bad("1 B KV scale views null");
        if (kv.scale_page_stride_bytes < uint64_t(kv.page_tokens) * d.num_kv_heads * 4u ||
            (kv.scale_page_stride_bytes % 16u) != 0u || !aligned16(kv.k_scales) || !aligned16(kv.v_scales)) {
            return bad("1 B KV scale page stride too small / unaligned");
        }
        if (kv.k_scales.size / 4u > 0xFFFFFFFFull || kv.v_scales.size / 4u > 0xFFFFFFFFull) {
            return bad("1 B KV scale slab exceeds 2^32 floats");
        }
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
    const auto     st    = static_cast<hipStream_t>(stream.native_handle());
    const auto*    pos   = static_cast<const int32_t*>(batch.tok_pos.dev_ptr);
    const auto*    slot  = static_cast<const int32_t*>(batch.tok_slot.dev_ptr);
    auto*          part  = static_cast<float*>(workspace.dev_ptr);
    // [P14-W2] Block = 8 waves for every ratio (all stage K / V; waves < ratio own a Q head). Padded rows (x) avoid the
    // 2048*k +- 64 wave stall windows; they exit on the device (t >= T). Grid / block depend on (T, nkv) only.
    const uint32_t gx    = detail::moe_grid_avoid_stall(uint64_t(dims.num_kv_heads) * kQ4GqaMaxSplits, T, kGqaMaxR);
    const auto*    k_sc  = static_cast<const float*>(kv.k_scales.dev_ptr);  // nullptr when BF16
    const auto*    v_sc  = static_cast<const float*>(kv.v_scales.dev_ptr);
    const uint64_t sc_st = kv_eff_k_scale_stride(kv);
    const uint64_t v_ps  = kv_eff_v_page_stride(kv);
    const uint64_t v_ss  = kv_eff_v_scale_stride(kv);
    // [P22-W2] MAGNETO_Q4_GQA_DECODE_FUSE_P22: split + combine in ONE launch (k_gqa_attn_split<kMode, true>, same grid / block /
    // arguments; no combine launch). Host-shape predicate only (HipGraph-invariant).
    const bool     fuse  = q4_gqa_decode_fuse_p22_enabled() && detail::gqa_decode_fuse_p22_attn_geometry_ok(T, dims.num_kv_heads);
    auto           go    = [&](auto mode_tag) {
        constexpr uint32_t kMode = decltype(mode_tag)::value;
        const dim3         grid(gx, dims.num_kv_heads, kQ4GqaMaxSplits);
        const dim3         block(kGqaMaxR * 32u);
        if (fuse) {
            hipLaunchKernelGGL((k_gqa_attn_split<kMode, true>), grid, block, 0, st, static_cast<const uint16_t*>(q.dev_ptr),
                               static_cast<const uint8_t*>(kv.k.dev_ptr), static_cast<const uint8_t*>(kv.v.dev_ptr), k_sc, v_sc,
                               sc_st, static_cast<const int32_t*>(kv.page_table.dev_ptr), kv.max_pages, kv.page_tokens,
                               kv.page_stride_bytes, pos, slot, sel, sel_count, sel_stride, part,
                               static_cast<const uint16_t*>(gate.dev_ptr), static_cast<uint16_t*>(out.dev_ptr), T,
                               dims.num_q_heads, dims.num_kv_heads, v_ps, v_ss);
        } else {
            hipLaunchKernelGGL((k_gqa_attn_split<kMode, false>), grid, block, 0, st, static_cast<const uint16_t*>(q.dev_ptr),
                               static_cast<const uint8_t*>(kv.k.dev_ptr), static_cast<const uint8_t*>(kv.v.dev_ptr), k_sc, v_sc,
                               sc_st, static_cast<const int32_t*>(kv.page_table.dev_ptr), kv.max_pages, kv.page_tokens,
                               kv.page_stride_bytes, pos, slot, sel, sel_count, sel_stride, part,
                               static_cast<const uint16_t*>(gate.dev_ptr), static_cast<uint16_t*>(out.dev_ptr), T,
                               dims.num_q_heads, dims.num_kv_heads, v_ps, v_ss);
        }
    };
    if (kv.kv_wht_q4) go(std::integral_constant<uint32_t, 3u>{});    // WHT-128 K8/V4
    else if (kv.kv_q8) go(std::integral_constant<uint32_t, 2u>{});   // symmetric INT8
    else if (kv.kv_fp8) go(std::integral_constant<uint32_t, 1u>{});  // FP8 E4M3
    else go(std::integral_constant<uint32_t, 0u>{});                 // BF16
    s = hip_err(hipGetLastError(), fuse ? "k_gqa_attn_split(fused_p22)" : "k_gqa_attn_split");
    if (!s.ok()) return s;
    if (fuse) {
        g_gqa_decode_fuse_p22_attn_launches.fetch_add(1u, std::memory_order_relaxed);
        return s;
    }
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
    const auto     st    = static_cast<hipStream_t>(stream.native_handle());
    const auto*    k_sc  = static_cast<const float*>(kv.k_scales.dev_ptr);  // nullptr when BF16
    const auto*    v_sc  = static_cast<const float*>(kv.v_scales.dev_ptr);
    const uint64_t sc_st = kv_eff_k_scale_stride(kv);
    const uint64_t v_ps  = kv_eff_v_page_stride(kv);
    const uint64_t v_ss  = kv_eff_v_scale_stride(kv);
    auto           go    = [&](auto mode_tag) {
        constexpr uint32_t kMode = decltype(mode_tag)::value;
        hipLaunchKernelGGL(k_gqa_attn_ref<kMode>, dim3(batch.num_tokens, dims.num_kv_heads),
                           dim3((dims.num_q_heads / dims.num_kv_heads) * 32u), 0, st,
                           static_cast<const uint16_t*>(q.dev_ptr), static_cast<const uint16_t*>(gate.dev_ptr),
                           static_cast<const uint8_t*>(kv.k.dev_ptr), static_cast<const uint8_t*>(kv.v.dev_ptr), k_sc,
                           v_sc, sc_st, static_cast<const int32_t*>(kv.page_table.dev_ptr), kv.max_pages,
                           kv.page_tokens, kv.page_stride_bytes, static_cast<const int32_t*>(batch.tok_pos.dev_ptr),
                           static_cast<const int32_t*>(batch.tok_slot.dev_ptr), sel, sel_count, sel_stride,
                           static_cast<uint16_t*>(out.dev_ptr), dims.num_q_heads, dims.num_kv_heads, v_ps, v_ss);
    };
    if (kv.kv_wht_q4) go(std::integral_constant<uint32_t, 3u>{});    // WHT-128 K8/V4
    else if (kv.kv_q8) go(std::integral_constant<uint32_t, 2u>{});   // symmetric INT8
    else if (kv.kv_fp8) go(std::integral_constant<uint32_t, 1u>{});  // FP8 E4M3
    else go(std::integral_constant<uint32_t, 0u>{});                 // BF16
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
    // [P14b] 16 B vector loads / stores (lane = 8 contiguous dims): every row view must be 16 B aligned (rows are 512 /
    // 1024 B, KV rows 512 B / 256 B at a 16 B page stride, validated by check_gqa).
    if (!aligned16(qg) || !aligned16(k_raw) || !aligned16(v_raw) || !aligned16(q_norm_w) || !aligned16(k_norm_w) ||
        !aligned16(q_out) || !aligned16(gate_out)) {
        return bad("split_q_gate_rope: qg / k_raw / v_raw / norm weights / q_out / gate_out must be 16 B aligned");
    }
    if (batch.num_tokens > 0x7FFFFFFFu) return bad("num_tokens too large");
    const auto     st    = static_cast<hipStream_t>(stream.native_handle());
    auto*          k_sc  = static_cast<float*>(kv.k_scales.dev_ptr);  // nullptr when BF16
    auto*          v_sc  = static_cast<float*>(kv.v_scales.dev_ptr);
    const uint64_t sc_st = kv_eff_k_scale_stride(kv);
    const uint64_t v_ps  = kv_eff_v_page_stride(kv);
    const uint64_t v_ss  = kv_eff_v_scale_stride(kv);
    // [P14b] Decode / verify (T <= 16): one wave per workgroup, so the nq + nkv (= 9 at TP = 2) head waves of a token
    // spread over 9 WGPs instead of 2 workgroups of 8 mostly-idle waves; prefill keeps 8-wave workgroups. The token
    // grid is padded out of the 2048 * k +- 64 wave windows (padding rows exit). Pure function of (T, nq, nkv).
    const uint32_t heads = dims.num_q_heads + dims.num_kv_heads;
    const uint32_t wpb   = (batch.num_tokens <= 16u) ? 1u : 8u;
    const uint32_t gy    = (heads + wpb - 1u) / wpb;
    const uint32_t gx    = detail::moe_grid_avoid_stall(gy, batch.num_tokens, wpb);
    auto           go    = [&](auto mode_tag) {
        constexpr uint32_t kMode = decltype(mode_tag)::value;
        hipLaunchKernelGGL(k_gqa_qk_norm_rope<kMode>, dim3(gx, gy), dim3(wpb * 32u), 0, st,
                           static_cast<const uint16_t*>(qg.dev_ptr), static_cast<const uint16_t*>(k_raw.dev_ptr),
                           static_cast<const uint16_t*>(v_raw.dev_ptr), static_cast<const uint16_t*>(q_norm_w.dev_ptr),
                           static_cast<const uint16_t*>(k_norm_w.dev_ptr),
                           static_cast<const int32_t*>(batch.tok_pos.dev_ptr),
                           static_cast<const int32_t*>(batch.tok_slot.dev_ptr), static_cast<uint8_t*>(kv.k.dev_ptr),
                           static_cast<uint8_t*>(kv.v.dev_ptr), k_sc, v_sc, sc_st,
                           static_cast<const int32_t*>(kv.page_table.dev_ptr), kv.max_pages, kv.page_tokens,
                           kv.page_stride_bytes, static_cast<uint16_t*>(q_out.dev_ptr),
                           static_cast<uint16_t*>(gate_out.dev_ptr), dims.num_q_heads, dims.num_kv_heads,
                           dims.rotary_dim, dims.rope_theta, eps, batch.num_tokens, v_ps, v_ss);
    };
    if (kv.kv_wht_q4) go(std::integral_constant<uint32_t, 3u>{});    // WHT-128 K8/V4
    else if (kv.kv_q8) go(std::integral_constant<uint32_t, 2u>{});   // symmetric INT8
    else if (kv.kv_fp8) go(std::integral_constant<uint32_t, 1u>{});  // FP8 E4M3
    else go(std::integral_constant<uint32_t, 0u>{});                 // BF16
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
    if (!kv.kv_wht_q4 && !rows_exact && batch.num_tokens >= detail::kGqaSparseWmmaMinTokens &&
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
        a.kv_fp8       = kv.kv_fp8;
        a.kv_q8        = kv.kv_q8;
        a.k_scales     = static_cast<const float*>(kv.k_scales.dev_ptr);
        a.v_scales     = static_cast<const float*>(kv.v_scales.dev_ptr);
        a.scale_stride = kv.scale_page_stride_bytes / 4u;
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
    if (!kv.kv_wht_q4 && !rows_exact && batch.num_seqs > 0u &&
        fits(batch.cu_seqlens, uint64_t(batch.num_seqs + 1u) * 4u)) {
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
        a.kv_fp8       = kv.kv_fp8;
        a.kv_q8        = kv.kv_q8;
        a.k_scales     = static_cast<const float*>(kv.k_scales.dev_ptr);
        a.v_scales     = static_cast<const float*>(kv.v_scales.dev_ptr);
        a.scale_stride = kv.scale_page_stride_bytes / 4u;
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

// [P18-W2] The score (> kSelCap contexts only) + select launches of launch_qsa_index_and_select_ex, verbatim, shared with
// launch_qsa_score_select_p18. `iq` / `grp` are the already-updated indexer queries / compressed groups.
static Status qsa_score_select_tail(hipStream_t st, const Q4Batch& batch, const QsaBuffers& bufs, const int32_t* pos,
                                    const int32_t* slot, const uint16_t* iq, const uint8_t* grp, const DeviceView& scores,
                                    const DeviceView& sel_idx, const DeviceView& sel_count, uint64_t ctx) {
    Status         s      = Status::Ok();
    const bool     use_7b = qsa_7b_opt_enabled();
    if (ctx > kSelCap) {
        const uint64_t gb     = (ctx + kCmp - 1u) / kCmp;
        const uint32_t gbound = static_cast<uint32_t>(gb < bufs.max_groups ? gb : bufs.max_groups);
        // [P29-W6] MAGNETO_Q4_GQA_QSA_T16_P29W6: a T == 16 verify window (<= kGqaDecodeFuseP22MaxTokens) whose fused P22 tail applies
        // skips the W12 prefill pair (k_qsa_score_w12 + k_qsa_select_opt: 2 launches) for the 1-launch k_qsa_score_select_fused_p22 of
        // the `use_7b` branch below. Row-local, T-agnostic (stall-padded grid.y, g_q4_qsa_arrive_p22[16], s_keys[kSelLdsCap] per row);
        // scores are k_qsa_score_opt's exact bits (SIMT FMA): 0-bit-diff vs score_opt + select_opt and rows_exact across T = 1..16, but
        // rel_l2 <= 1e-5 vs the W12 route (k_qsa_score_w12 is BF16 WMMA, not bit-identical). Effectively kW12MinT = 17 while it applies.
        const bool t16_fused = use_7b && batch.num_tokens >= kW12MinT && q4_gqa_decode_fuse_p22_enabled() &&
                               detail::gqa_decode_fuse_p22_qsa_geometry_ok(batch.num_tokens) && qsa_t16_p29w6_dispatch();
        if (use_7b && batch.num_tokens >= kW12MinT && qsa_w12_enabled() && !t16_fused) {
            // 32-token x 64-group WMMA tiles; padded tile rows (t0 >= T) exit uniformly at block entry.
            const uint32_t gx      = std::min<uint32_t>((gbound + kW12Grp - 1u) / kW12Grp, kScoreMaxBlocksX);
            const uint32_t t_tiles = (batch.num_tokens + kW12Tok - 1u) / kW12Tok;
            const uint32_t gy      = detail::moe_grid_avoid_stall(gx, t_tiles, 8u);
            if (gy > 65535u) return bad("score grid.y exceeds 65535");
            hipLaunchKernelGGL(k_qsa_score_w12, dim3(gx, gy), dim3(256), 0, st, pos, slot, iq, grp,
                               bufs.ik_groups.stride_bytes, static_cast<float*>(scores.dev_ptr), bufs.max_groups,
                               batch.num_tokens);
        } else if (use_7b) {
            const uint32_t gx = std::min<uint32_t>((gbound + 15u) / 16u, kScoreMaxBlocksX);
            const uint32_t gy = detail::moe_grid_avoid_stall(gx, batch.num_tokens, 8u);
            if (gy > 65535u) return bad("score grid.y exceeds 65535");
            // [P22-W2] MAGNETO_Q4_GQA_DECODE_FUSE_P22: this branch is exactly "unfused = k_qsa_score_opt + k_qsa_select_opt", so the
            // fused kernel (same grid / block, select in the last-arriving x-block of each row) replaces both, 0-bit-diff.
            if (q4_gqa_decode_fuse_p22_enabled() && detail::gqa_decode_fuse_p22_qsa_geometry_ok(batch.num_tokens)) {
                hipLaunchKernelGGL(k_qsa_score_select_fused_p22, dim3(gx, gy), dim3(kSelThreads), 0, st, pos, slot, iq, grp,
                                   bufs.ik_groups.stride_bytes, static_cast<float*>(scores.dev_ptr), bufs.max_groups,
                                   batch.num_tokens, static_cast<int32_t*>(sel_idx.dev_ptr),
                                   static_cast<int32_t*>(sel_count.dev_ptr));
                s = hip_err(hipGetLastError(), "launch_qsa_index_and_select(score_select_fused_p22)");
                if (s.ok()) g_gqa_decode_fuse_p22_qsa_launches.fetch_add(1u, std::memory_order_relaxed);
                if (s.ok() && t16_fused) g_qsa_t16_p29w6_launches.fetch_add(1u, std::memory_order_relaxed);
                return s;
            }
            hipLaunchKernelGGL(k_qsa_score_opt, dim3(gx, gy), dim3(256), 0, st, pos, slot, iq, grp,
                               bufs.ik_groups.stride_bytes, static_cast<float*>(scores.dev_ptr), bufs.max_groups,
                               batch.num_tokens);
        } else {
            const uint32_t gx = std::min<uint32_t>((gbound + 7u) / 8u, kScoreMaxBlocksX);
            // Pad grid.y (rows) away from the 2048*k +- 64 wave stall windows; padded rows exit on `t >= T`.
            const uint32_t gy = detail::moe_grid_avoid_stall(gx, batch.num_tokens, 8u);
            if (gy > 65535u) return bad("score grid.y exceeds 65535");
            hipLaunchKernelGGL(k_qsa_score, dim3(gx, gy), dim3(256), 0, st, pos, slot, iq, grp,
                               bufs.ik_groups.stride_bytes, static_cast<float*>(scores.dev_ptr), bufs.max_groups,
                               batch.num_tokens);
        }
        s = hip_err(hipGetLastError(), "launch_qsa_index_and_select(score)");
        if (!s.ok()) return s;
    }
    if (use_7b) {
        if (qsa_cutoff_1pass_on() && ctx > uint64_t(kSelCutoffCap) * kCmp) {
            hipLaunchKernelGGL(k_qsa_select_cutoff, dim3(batch.num_tokens), dim3(kSelThreads), 0, st, pos, slot,
                               static_cast<const float*>(scores.dev_ptr), bufs.max_groups,
                               static_cast<int32_t*>(sel_idx.dev_ptr), static_cast<int32_t*>(sel_count.dev_ptr));
            g_qsa_cutoff_1pass_launches.fetch_add(1u, std::memory_order_relaxed);
        } else {
            hipLaunchKernelGGL(k_qsa_select_opt, dim3(batch.num_tokens), dim3(kSelThreads), 0, st, pos, slot,
                               static_cast<const float*>(scores.dev_ptr), bufs.max_groups,
                               static_cast<int32_t*>(sel_idx.dev_ptr), static_cast<int32_t*>(sel_count.dev_ptr));
        }
    } else {
        hipLaunchKernelGGL(k_qsa_select, dim3(batch.num_tokens), dim3(kSelThreads), 0, st, pos, slot,
                           static_cast<const float*>(scores.dev_ptr), bufs.max_groups,
                           static_cast<int32_t*>(sel_idx.dev_ptr), static_cast<int32_t*>(sel_count.dev_ptr));
    }
    return hip_err(hipGetLastError(), "launch_qsa_index_and_select(select)");
}

// [P16-W16] `skip_select`: when the caller runs dense GQA and max ctx <= kSelCap (2051) the selection is never read, so the
// score + select launches (and the scores / sel_idx / sel_count arguments) are skipped. ctx > kSelCap always scores + selects.
// Not declared in qwen4_kernels.hpp: callers / tests forward-declare it in namespace magneto::qwen4.
Status launch_qsa_index_and_select_ex(HipStream& stream, const Q4Batch& batch, const QsaDims& dims,
                                      const DeviceView& iqk_raw, const DeviceView& q_ln_w, const DeviceView& k_ln_w,
                                      const QsaBuffers& bufs, const DeviceView& iq_out, const DeviceView& ik_out,
                                      const DeviceView& scores, const DeviceView& sel_idx,
                                      const DeviceView& sel_count, uint32_t max_ctx_tokens, float eps,
                                      bool skip_select);
bool     qsa_fuse_w16_enabled() noexcept;
void     qsa_set_fuse_w16_override_for_test(int mode);
uint64_t qsa_fuse_w16_launches_for_test();
void     qsa_reset_fuse_w16_launches_for_test();

Status launch_qsa_index_and_select_ex(HipStream& stream, const Q4Batch& batch, const QsaDims& dims,
                                      const DeviceView& iqk_raw, const DeviceView& q_ln_w, const DeviceView& k_ln_w,
                                      const QsaBuffers& bufs, const DeviceView& iq_out, const DeviceView& ik_out,
                                      const DeviceView& scores, const DeviceView& sel_idx,
                                      const DeviceView& sel_count, uint32_t max_ctx_tokens, float eps,
                                      bool skip_select) {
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
    const uint64_t ctx       = (max_ctx_tokens != 0u) ? max_ctx_tokens : uint64_t(bufs.max_groups) * kCmp;
    const bool     no_select = skip_select && ctx <= kSelCap;
    if (!no_select) {
        if (!fits(scores, T * bufs.max_groups * 4u)) return bad("scores too small");
        if (!fits(sel_idx, T * kSelCap * 4u) || !fits(sel_count, T * 4u)) return bad("sel_idx / sel_count too small");
    }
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

    if (batch.num_tokens <= 16u && qsa_fuse_w16_on()) {
        hipLaunchKernelGGL(k_qsa_update_fused_w16, dim3(1u), dim3(256u), 0, st,
                           static_cast<const uint16_t*>(iqk_raw.dev_ptr), static_cast<const uint16_t*>(q_ln_w.dev_ptr),
                           static_cast<const uint16_t*>(k_ln_w.dev_ptr), pos, slot, iq, ik, pend,
                           bufs.ik_pending.stride_bytes, grp, bufs.ik_groups.stride_bytes, bufs.max_groups,
                           batch.num_tokens, dims.rotary_dim, dims.rope_theta, eps);
        s = hip_err(hipGetLastError(), "launch_qsa_index_and_select(fused_w16)");
        if (!s.ok()) return s;
        g_qsa_fuse_w16_launches.fetch_add(1u, std::memory_order_relaxed);
    } else {
        hipLaunchKernelGGL(k_qsa_norm_rope, dim3(batch.num_tokens), dim3((kQsaNh + 1u) * 32u), 0, st,
                           static_cast<const uint16_t*>(iqk_raw.dev_ptr), static_cast<const uint16_t*>(q_ln_w.dev_ptr),
                           static_cast<const uint16_t*>(k_ln_w.dev_ptr), pos, iq, ik, dims.rotary_dim, dims.rope_theta,
                           eps);
        s = hip_err(hipGetLastError(), "launch_qsa_index_and_select(norm_rope)");
        if (!s.ok()) return s;
        hipLaunchKernelGGL(k_qsa_compress, dim3(tb), dim3(256), 0, st, pos, slot, static_cast<const uint16_t*>(ik),
                           static_cast<const uint8_t*>(pend), bufs.ik_pending.stride_bytes, grp,
                           bufs.ik_groups.stride_bytes, bufs.max_groups, batch.num_tokens, dims.rotary_dim,
                           dims.rope_theta);
        s = hip_err(hipGetLastError(), "launch_qsa_index_and_select(compress)");
        if (!s.ok()) return s;
        hipLaunchKernelGGL(k_qsa_pending, dim3(tb), dim3(256), 0, st, pos, slot, static_cast<const uint16_t*>(ik), pend,
                           bufs.ik_pending.stride_bytes, batch.num_tokens);
        s = hip_err(hipGetLastError(), "launch_qsa_index_and_select(pending)");
        if (!s.ok()) return s;
    }
    if (no_select) return Status::Ok();
    return qsa_score_select_tail(st, batch, bufs, pos, slot, iq, grp, scores, sel_idx, sel_count, ctx);
}

Status launch_qsa_index_and_select(HipStream& stream, const Q4Batch& batch, const QsaDims& dims,
                                   const DeviceView& iqk_raw, const DeviceView& q_ln_w, const DeviceView& k_ln_w,
                                   const QsaBuffers& bufs, const DeviceView& iq_out, const DeviceView& ik_out,
                                   const DeviceView& scores, const DeviceView& sel_idx,
                                   const DeviceView& sel_count, uint32_t max_ctx_tokens, float eps) {
    return launch_qsa_index_and_select_ex(stream, batch, dims, iqk_raw, q_ln_w, k_ln_w, bufs, iq_out, ik_out, scores,
                                          sel_idx, sel_count, max_ctx_tokens, eps, false);
}

// [P16-W16] test / observability hooks (not declared in qwen4_kernels.hpp: tests forward-declare them).
bool qsa_fuse_w16_enabled() noexcept { return qsa_fuse_w16_on(); }
void qsa_set_fuse_w16_override_for_test(int mode) {
    g_qsa_fuse_w16_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
uint64_t qsa_fuse_w16_launches_for_test() { return g_qsa_fuse_w16_launches.load(std::memory_order_relaxed); }
void qsa_reset_fuse_w16_launches_for_test() { g_qsa_fuse_w16_launches.store(0u, std::memory_order_relaxed); }

// ---- [P18-W2] MAGNETO_Q4_GQA_FUSE_P18 (default 1; "0" disables): k_gqa_qk_norm_rope + k_qsa_update_fused_w16 in ONE launch ----------
// Env read once per process (HipGraph-capture invariant); test override -1 env / default, 0 off, else on.
namespace {
std::atomic<int>      g_gqa_fuse_p18_override{-1};
std::atomic<uint64_t> g_gqa_fuse_p18_launches{0};
} // namespace

void gqa_set_fuse_p18_override_for_test(int mode) {
    g_gqa_fuse_p18_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_gqa_fuse_p18_enabled() noexcept {
    const int ov = g_gqa_fuse_p18_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GQA_FUSE_P18");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

uint64_t q4_gqa_fuse_p18_launches_for_test() noexcept { return g_gqa_fuse_p18_launches.load(std::memory_order_relaxed); }

void q4_gqa_fuse_p18_reset_launches_for_test() noexcept { g_gqa_fuse_p18_launches.store(0u, std::memory_order_relaxed); }

// True when launch_gqa_rope_qsa_update_p18 may replace launch_gqa_split_q_gate_rope + the update half of
// launch_qsa_index_and_select_ex (knob on, 1 <= T <= 16, and the W16 fused QSA update is the one the unmerged path would run).
bool gqa_rope_qsa_update_p18_supported(const Q4Batch& batch) noexcept {
    return q4_gqa_fuse_p18_enabled() && batch.num_tokens >= 1u && batch.num_tokens <= 16u && qsa_fuse_w16_on();
}

Status launch_gqa_rope_qsa_update_p18(HipStream& stream, const Q4Batch& batch, const GqaDims& dims, const DeviceView& qg,
                                      const DeviceView& k_raw, const DeviceView& v_raw, const DeviceView& q_norm_w,
                                      const DeviceView& k_norm_w, const PagedKvView& kv, const DeviceView& q_out,
                                      const DeviceView& gate_out, float eps, const QsaDims& qdims,
                                      const DeviceView& iqk_raw, const DeviceView& idx_q_ln, const DeviceView& idx_k_ln,
                                      const QsaBuffers& bufs, const DeviceView& iq_out, const DeviceView& ik_out) {
    if (batch.num_tokens == 0u) return Status::Ok();
    if (!gqa_rope_qsa_update_p18_supported(batch)) {
        return bad("launch_gqa_rope_qsa_update_p18: unsupported (knob off, num_tokens not in [1, 16], or QSA_FUSE_W16 off)");
    }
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
    if (!aligned16(qg) || !aligned16(k_raw) || !aligned16(v_raw) || !aligned16(q_norm_w) || !aligned16(k_norm_w) ||
        !aligned16(q_out) || !aligned16(gate_out)) {
        return bad("rope_qsa_update_p18: qg / k_raw / v_raw / norm weights / q_out / gate_out must be 16 B aligned");
    }
    if (qdims.num_heads != kQsaNh || qdims.head_dim != kQsaHd || qdims.rotary_dim != kQ4RotaryDim) {
        return bad("QSA dims must be 4 heads x 128, rotary 64");
    }
    if (bufs.max_groups == 0u) return bad("max_groups must be non-zero");
    if (!fits(iqk_raw, T * kQsaRow * 2u)) return bad("iqk_raw too small");
    if (!fits(idx_q_ln, kQsaHd * 2u) || !fits(idx_k_ln, kQsaHd * 2u)) return bad("layernorm weights too small");
    if (!fits(iq_out, T * kQsaNh * kQsaHd * 2u) || !aligned16(iq_out)) return bad("iq_out too small / unaligned");
    if (!fits(ik_out, T * kQsaHd * 2u)) return bad("ik_out too small");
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

    const auto     st    = static_cast<hipStream_t>(stream.native_handle());
    auto*          k_sc  = static_cast<float*>(kv.k_scales.dev_ptr);  // nullptr when BF16
    auto*          v_sc  = static_cast<float*>(kv.v_scales.dev_ptr);
    const uint64_t sc_st = kv_eff_k_scale_stride(kv);
    const uint64_t v_ps  = kv_eff_v_page_stride(kv);
    const uint64_t v_ss  = kv_eff_v_scale_stride(kv);
    // 8-wave blocks: grid (tokens [stall-padded], gqa_gy + 1): rows 0 .. gqa_gy - 1 are GQA head groups, row gqa_gy is the QSA block.
    const uint32_t heads = dims.num_q_heads + dims.num_kv_heads;
    const uint32_t gy    = (heads + 7u) / 8u;
    const uint32_t gx    = detail::moe_grid_avoid_stall(gy + 1u, batch.num_tokens, 8u);
    const auto*    pos   = static_cast<const int32_t*>(batch.tok_pos.dev_ptr);
    const auto*    slot  = static_cast<const int32_t*>(batch.tok_slot.dev_ptr);
    auto           go    = [&](auto mode_tag) {
        constexpr uint32_t kMode = decltype(mode_tag)::value;
        hipLaunchKernelGGL(k_gqa_qk_norm_rope_qsa_update_p18<kMode>, dim3(gx, gy + 1u), dim3(256u), 0, st,
                           static_cast<const uint16_t*>(qg.dev_ptr), static_cast<const uint16_t*>(k_raw.dev_ptr),
                           static_cast<const uint16_t*>(v_raw.dev_ptr), static_cast<const uint16_t*>(q_norm_w.dev_ptr),
                           static_cast<const uint16_t*>(k_norm_w.dev_ptr), pos, slot, static_cast<uint8_t*>(kv.k.dev_ptr),
                           static_cast<uint8_t*>(kv.v.dev_ptr), k_sc, v_sc, sc_st,
                           static_cast<const int32_t*>(kv.page_table.dev_ptr), kv.max_pages, kv.page_tokens,
                           kv.page_stride_bytes, static_cast<uint16_t*>(q_out.dev_ptr),
                           static_cast<uint16_t*>(gate_out.dev_ptr), dims.num_q_heads, dims.num_kv_heads, dims.rotary_dim,
                           dims.rope_theta, eps, batch.num_tokens, gy, static_cast<const uint16_t*>(iqk_raw.dev_ptr),
                           static_cast<const uint16_t*>(idx_q_ln.dev_ptr), static_cast<const uint16_t*>(idx_k_ln.dev_ptr),
                           static_cast<uint16_t*>(iq_out.dev_ptr), static_cast<uint16_t*>(ik_out.dev_ptr),
                           static_cast<uint8_t*>(bufs.ik_pending.base.dev_ptr), bufs.ik_pending.stride_bytes,
                           static_cast<uint8_t*>(bufs.ik_groups.base.dev_ptr), bufs.ik_groups.stride_bytes,
                           bufs.max_groups, qdims.rotary_dim, qdims.rope_theta, eps, v_ps, v_ss);
    };
    if (kv.kv_wht_q4) go(std::integral_constant<uint32_t, 3u>{});
    else if (kv.kv_q8) go(std::integral_constant<uint32_t, 2u>{});
    else if (kv.kv_fp8) go(std::integral_constant<uint32_t, 1u>{});
    else go(std::integral_constant<uint32_t, 0u>{});
    s = hip_err(hipGetLastError(), "launch_gqa_rope_qsa_update_p18");
    if (s.ok()) g_gqa_fuse_p18_launches.fetch_add(1u, std::memory_order_relaxed);
    return s;
}

// The score + select half of launch_qsa_index_and_select_ex for a QSA update already done by launch_gqa_rope_qsa_update_p18 (same
// skip_select / max_ctx_tokens contract; Ok without launching when the selection is never read).
Status launch_qsa_score_select_p18(HipStream& stream, const Q4Batch& batch, const QsaBuffers& bufs, const DeviceView& iq_out,
                                   const DeviceView& scores, const DeviceView& sel_idx, const DeviceView& sel_count,
                                   uint32_t max_ctx_tokens, bool skip_select) {
    if (batch.num_tokens == 0u) return Status::Ok();
    Status s = check_tokens(batch);
    if (!s.ok()) return s;
    if (bufs.max_groups == 0u) return bad("max_groups must be non-zero");
    if (batch.num_tokens > 65535u) return bad("num_tokens exceeds grid.y (65535)");
    const uint64_t T         = batch.num_tokens;
    const uint64_t ctx       = (max_ctx_tokens != 0u) ? max_ctx_tokens : uint64_t(bufs.max_groups) * kCmp;
    const bool     no_select = skip_select && ctx <= kSelCap;
    if (no_select) return Status::Ok();
    if (!fits(iq_out, T * kQsaNh * kQsaHd * 2u) || !aligned16(iq_out)) return bad("iq_out too small / unaligned");
    if (!fits(scores, T * bufs.max_groups * 4u)) return bad("scores too small");
    if (!fits(sel_idx, T * kSelCap * 4u) || !fits(sel_count, T * 4u)) return bad("sel_idx / sel_count too small");
    if (bufs.ik_groups.base.dev_ptr == nullptr || !aligned16(bufs.ik_groups.base)) return bad("ik_groups null / unaligned");
    return qsa_score_select_tail(static_cast<hipStream_t>(stream.native_handle()), batch, bufs,
                                 static_cast<const int32_t*>(batch.tok_pos.dev_ptr),
                                 static_cast<const int32_t*>(batch.tok_slot.dev_ptr),
                                 static_cast<const uint16_t*>(iq_out.dev_ptr),
                                 static_cast<const uint8_t*>(bufs.ik_groups.base.dev_ptr), scores, sel_idx, sel_count, ctx);
}

void qsa_set_7b_opt_override_for_test(int mode) {
    g_qsa_7b_opt_override.store(mode, std::memory_order_relaxed);
}

// Not declared in qwen4_kernels.hpp yet: tests forward-declare it in namespace magneto::qwen4.
void qsa_set_w12_override_for_test(int mode);
void qsa_set_w12_override_for_test(int mode) {
    g_qsa_w12_override.store(mode, std::memory_order_relaxed);
}

// ---- [P29-W6] MAGNETO_Q4_GQA_QSA_T16_P29W6 hooks (declared in qwen4_gqa_qsa.hpp) ----------------------------------------------------
void qwen4_gqa_set_qsa_t16_p29w6_override_for_test(int mode) noexcept {
    g_qsa_t16_p29w6_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int qwen4_gqa_get_qsa_t16_p29w6_override_for_test() noexcept {
    return g_qsa_t16_p29w6_override.load(std::memory_order_relaxed);
}

bool qwen4_gqa_qsa_t16_p29w6_enabled() noexcept { return qsa_t16_p29w6_knob(); }

uint64_t qwen4_gqa_qsa_t16_p29w6_launches_for_test() noexcept {
    return g_qsa_t16_p29w6_launches.load(std::memory_order_relaxed);
}

void qwen4_gqa_reset_qsa_t16_p29w6_launches_for_test() noexcept {
    g_qsa_t16_p29w6_launches.store(0u, std::memory_order_relaxed);
}

// ---- MAGNETO_Q4_QSA_CUTOFF_1PASS hooks (declared in qwen4_gqa_qsa.hpp) -----------------------------------------------------------
bool qwen4_qsa_cutoff_1pass_enabled() noexcept { return qsa_cutoff_1pass_on(); }

void qwen4_qsa_set_cutoff_1pass_override_for_test(int mode) noexcept {
    g_qsa_cutoff_1pass_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

int qwen4_qsa_get_cutoff_1pass_override_for_test() noexcept {
    return g_qsa_cutoff_1pass_override.load(std::memory_order_relaxed);
}

uint64_t qwen4_qsa_cutoff_1pass_launches_for_test() noexcept {
    return g_qsa_cutoff_1pass_launches.load(std::memory_order_relaxed);
}

void qwen4_qsa_reset_cutoff_1pass_launches_for_test() noexcept {
    g_qsa_cutoff_1pass_launches.store(0u, std::memory_order_relaxed);
}

int qwen4_launch_qsa_select_ref_for_test(void* stream, const void* tok_pos, const void* tok_slot, const void* scores,
                                         uint32_t max_groups, void* sel, void* sel_count, uint32_t T) noexcept {
    if (T == 0u) return 0;
    hipLaunchKernelGGL(k_qsa_select, dim3(T), dim3(kSelThreads), 0, static_cast<hipStream_t>(stream),
                       static_cast<const int32_t*>(tok_pos), static_cast<const int32_t*>(tok_slot),
                       static_cast<const float*>(scores), max_groups, static_cast<int32_t*>(sel),
                       static_cast<int32_t*>(sel_count));
    return static_cast<int>(hipGetLastError());
}

int qwen4_launch_qsa_select_cutoff_for_test(void* stream, const void* tok_pos, const void* tok_slot, const void* scores,
                                            uint32_t max_groups, void* sel, void* sel_count, uint32_t T) noexcept {
    if (T == 0u) return 0;
    hipLaunchKernelGGL(k_qsa_select_cutoff, dim3(T), dim3(kSelThreads), 0, static_cast<hipStream_t>(stream),
                       static_cast<const int32_t*>(tok_pos), static_cast<const int32_t*>(tok_slot),
                       static_cast<const float*>(scores), max_groups, static_cast<int32_t*>(sel),
                       static_cast<int32_t*>(sel_count));
    g_qsa_cutoff_1pass_launches.fetch_add(1u, std::memory_order_relaxed);
    return static_cast<int>(hipGetLastError());
}

// ---- [P22-W2] MAGNETO_Q4_GQA_DECODE_FUSE_P22 hooks (declared in qwen4_gqa_internal.hpp) ----------------------------------------
void qwen4_gqa_set_decode_fuse_p22_override_for_test(int mode) {
    g_gqa_decode_fuse_p22_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool q4_gqa_decode_fuse_p22_enabled() noexcept {
    const int ov = g_gqa_decode_fuse_p22_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_GQA_DECODE_FUSE_P22");
        return !(e != nullptr && std::string_view(e) == "0");
    }();
    return enabled;
}

uint64_t qwen4_gqa_decode_fuse_p22_qsa_launches_for_test() noexcept {
    return g_gqa_decode_fuse_p22_qsa_launches.load(std::memory_order_relaxed);
}

uint64_t qwen4_gqa_decode_fuse_p22_attn_launches_for_test() noexcept {
    return g_gqa_decode_fuse_p22_attn_launches.load(std::memory_order_relaxed);
}

void qwen4_gqa_reset_decode_fuse_p22_launches_for_test() noexcept {
    g_gqa_decode_fuse_p22_qsa_launches.store(0u, std::memory_order_relaxed);
    g_gqa_decode_fuse_p22_attn_launches.store(0u, std::memory_order_relaxed);
}

// =================================================================================================================================
// [P25] Tree verify launchers (declared in qwen4_gdn.hpp). The batch is ONE sequence of M <= 16 rows, row t = tree node t;
// `tree` = the I32 [kQ4TreeDescInts] device descriptor (q4_tree_fill_desc). Every grid / block is a function of host shapes
// only (T, nq, nkv, max_ctx_tokens, num_layers): the descriptor contents never change a launch (HipGraph-invariant).
// =================================================================================================================================
namespace {
Status check_tree_batch(const Q4Batch& batch, const DeviceView& tree) {
    if (batch.num_tokens > kQ4TreeMaxNodes) return bad("tree launch: more than 16 tree rows");
    if (!fits(tree, uint64_t(kQ4TreeDescInts) * 4u)) return bad("tree launch: tree descriptor too small");
    return check_tokens(batch);
}
} // namespace

Status launch_gqa_tree_q_gate_rope_p25(HipStream& stream, const Q4Batch& batch, const GqaDims& dims, const DeviceView& tree,
                                       const DeviceView& qg, const DeviceView& k_raw, const DeviceView& v_raw,
                                       const DeviceView& q_norm_w, const DeviceView& k_norm_w, const PagedKvView& kv,
                                       const DeviceView& q_out, const DeviceView& gate_out, float eps) {
    if (batch.num_tokens == 0u) return Status::Ok();
    Status s = check_tree_batch(batch, tree);
    if (!s.ok()) return s;
    s = check_gqa(dims, kv);
    if (!s.ok()) return s;
    const uint64_t T = batch.num_tokens;
    if (!fits(qg, T * dims.num_q_heads * 2u * kGqaHd * 2u)) return bad("tree q_gate_rope: qg too small");
    if (!fits(k_raw, T * dims.num_kv_heads * kGqaHd * 2u) || !fits(v_raw, T * dims.num_kv_heads * kGqaHd * 2u)) {
        return bad("tree q_gate_rope: k_raw / v_raw too small");
    }
    if (!fits(q_norm_w, kGqaHd * 2u) || !fits(k_norm_w, kGqaHd * 2u)) return bad("tree q_gate_rope: norm weights too small");
    if (!fits(q_out, T * dims.num_q_heads * kGqaHd * 2u) || !fits(gate_out, T * dims.num_q_heads * kGqaHd * 2u)) {
        return bad("tree q_gate_rope: q_out / gate_out too small");
    }
    if (!aligned16(qg) || !aligned16(k_raw) || !aligned16(v_raw) || !aligned16(q_norm_w) || !aligned16(k_norm_w) ||
        !aligned16(q_out) || !aligned16(gate_out)) {
        return bad("tree q_gate_rope: views must be 16 B aligned");
    }
    const auto     st    = static_cast<hipStream_t>(stream.native_handle());
    auto*          k_sc  = static_cast<float*>(kv.k_scales.dev_ptr);
    auto*          v_sc  = static_cast<float*>(kv.v_scales.dev_ptr);
    const uint64_t sc_st = kv_eff_k_scale_stride(kv);
    const uint64_t v_ps  = kv_eff_v_page_stride(kv);
    const uint64_t v_ss  = kv_eff_v_scale_stride(kv);
    // launch_gqa_split_q_gate_rope's T <= 16 geometry: one wave per workgroup (rows are row-local; the geometry never
    // changes a value).
    const uint32_t heads = dims.num_q_heads + dims.num_kv_heads;
    const uint32_t gx    = detail::moe_grid_avoid_stall(heads, batch.num_tokens, 1u);
    auto           go    = [&](auto mode_tag) {
        constexpr uint32_t kMode = decltype(mode_tag)::value;
        hipLaunchKernelGGL(k_gqa_qk_norm_rope_tree_p25<kMode>, dim3(gx, heads), dim3(32u), 0, st,
                           static_cast<const uint16_t*>(qg.dev_ptr), static_cast<const uint16_t*>(k_raw.dev_ptr),
                           static_cast<const uint16_t*>(v_raw.dev_ptr), static_cast<const uint16_t*>(q_norm_w.dev_ptr),
                           static_cast<const uint16_t*>(k_norm_w.dev_ptr),
                           static_cast<const int32_t*>(batch.tok_pos.dev_ptr),
                           static_cast<const int32_t*>(batch.tok_slot.dev_ptr), static_cast<uint8_t*>(kv.k.dev_ptr),
                           static_cast<uint8_t*>(kv.v.dev_ptr), k_sc, v_sc, sc_st,
                           static_cast<const int32_t*>(kv.page_table.dev_ptr), kv.max_pages, kv.page_tokens,
                           kv.page_stride_bytes, static_cast<uint16_t*>(q_out.dev_ptr),
                           static_cast<uint16_t*>(gate_out.dev_ptr), dims.num_q_heads, dims.num_kv_heads,
                           dims.rotary_dim, dims.rope_theta, eps, batch.num_tokens,
                           static_cast<const int32_t*>(tree.dev_ptr), v_ps, v_ss);
    };
    if (kv.kv_wht_q4) go(std::integral_constant<uint32_t, 3u>{});
    else if (kv.kv_q8) go(std::integral_constant<uint32_t, 2u>{});
    else if (kv.kv_fp8) go(std::integral_constant<uint32_t, 1u>{});
    else go(std::integral_constant<uint32_t, 0u>{});
    return hip_err(hipGetLastError(), "launch_gqa_tree_q_gate_rope_p25");
}

Status launch_qsa_tree_index_select_p25(HipStream& stream, const Q4Batch& batch, const QsaDims& dims, const DeviceView& tree,
                                        const DeviceView& iqk_raw, const DeviceView& q_ln_w, const DeviceView& k_ln_w,
                                        const QsaBuffers& bufs, const DeviceView& iq_out, const DeviceView& ik_tree,
                                        const DeviceView& scores, const DeviceView& sel_idx, const DeviceView& sel_count,
                                        uint32_t max_ctx_tokens, float eps) {
    if (batch.num_tokens == 0u) return Status::Ok();
    Status s = check_tree_batch(batch, tree);
    if (!s.ok()) return s;
    if (dims.num_heads != kQsaNh || dims.head_dim != kQsaHd || dims.rotary_dim != kQ4RotaryDim) {
        return bad("tree qsa: QSA dims must be 4 heads x 128, rotary 64");
    }
    if (bufs.max_groups == 0u) return bad("tree qsa: max_groups must be non-zero");
    const uint64_t T = batch.num_tokens;
    if (!fits(iqk_raw, T * kQsaRow * 2u)) return bad("tree qsa: iqk_raw too small");
    if (!fits(q_ln_w, kQsaHd * 2u) || !fits(k_ln_w, kQsaHd * 2u)) return bad("tree qsa: layernorm weights too small");
    if (!fits(iq_out, T * kQsaNh * kQsaHd * 2u) || !aligned16(iq_out)) return bad("tree qsa: iq_out too small / unaligned");
    if (!fits(ik_tree, uint64_t(kQ4TreeMaxNodes) * kQsaHd * 2u)) return bad("tree qsa: ik_tree must hold 16 rows");
    if (!fits(sel_idx, T * kSelCap * 4u) || !fits(sel_count, T * 4u)) return bad("tree qsa: sel_idx / sel_count too small");
    const uint64_t ctx = (max_ctx_tokens != 0u) ? max_ctx_tokens : uint64_t(bufs.max_groups) * kCmp;
    if (ctx > kSelCap) {
        if (!fits(scores, T * bufs.max_groups * 4u)) return bad("tree qsa: scores too small");
        const uint64_t pend_bytes = uint64_t(kRing) * kQsaHd * 2u;
        const uint64_t grp_bytes  = uint64_t(bufs.max_groups) * kQsaHd * 2u;
        if (bufs.ik_pending.base.dev_ptr == nullptr || bufs.ik_pending.stride_bytes < pend_bytes ||
            bufs.ik_pending.base.size < pend_bytes) {
            return bad("tree qsa: ik_pending too small");
        }
        if (bufs.ik_groups.base.dev_ptr == nullptr || bufs.ik_groups.stride_bytes < grp_bytes ||
            bufs.ik_groups.base.size < grp_bytes) {
            return bad("tree qsa: ik_groups too small");
        }
    }
    const auto* pos  = static_cast<const int32_t*>(batch.tok_pos.dev_ptr);
    const auto* slot = static_cast<const int32_t*>(batch.tok_slot.dev_ptr);
    const auto* tr   = static_cast<const int32_t*>(tree.dev_ptr);
    auto*       iq   = static_cast<uint16_t*>(iq_out.dev_ptr);
    auto*       ik   = static_cast<uint16_t*>(ik_tree.dev_ptr);
    const auto  st   = static_cast<hipStream_t>(stream.native_handle());

    // (1) iq (RoPE at the LOGICAL position) / ik (unrotated) per node: k_qsa_norm_rope verbatim (== the fused W16 / P18 update's
    //     phase 1). ik -> the persistent ik_tree rows; NO compress / pending write (the winners are replayed after the commit).
    hipLaunchKernelGGL(k_qsa_norm_rope, dim3(batch.num_tokens), dim3((kQsaNh + 1u) * 32u), 0, st,
                       static_cast<const uint16_t*>(iqk_raw.dev_ptr), static_cast<const uint16_t*>(q_ln_w.dev_ptr),
                       static_cast<const uint16_t*>(k_ln_w.dev_ptr), pos, iq, ik, dims.rotary_dim, dims.rope_theta, eps);
    s = hip_err(hipGetLastError(), "launch_qsa_tree_index_select_p25(norm_rope)");
    if (!s.ok()) return s;

    // (2) per-node scores (rows with L > 2051 only), same score arithmetic as the sequential T = 1 kernel of the active mode.
    const bool use_7b = qsa_7b_opt_enabled();
    if (ctx > kSelCap) {
        const uint64_t gb     = (ctx + kCmp - 1u) / kCmp;
        const uint32_t gbound = static_cast<uint32_t>(gb < bufs.max_groups ? gb : bufs.max_groups);
        const auto*    grp    = static_cast<const uint8_t*>(bufs.ik_groups.base.dev_ptr);
        const auto*    pend   = static_cast<const uint8_t*>(bufs.ik_pending.base.dev_ptr);
        auto*          sc     = static_cast<float*>(scores.dev_ptr);
        if (use_7b) {
            const uint32_t gx = std::min<uint32_t>((gbound + 15u) / 16u, kScoreMaxBlocksX);
            const uint32_t gy = detail::moe_grid_avoid_stall(gx, batch.num_tokens, 8u);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_qsa_tree_score_p25<true>), dim3(gx, gy), dim3(256), 0, st, pos, slot,
                               static_cast<const uint16_t*>(iq), grp, bufs.ik_groups.stride_bytes, pend,
                               bufs.ik_pending.stride_bytes, static_cast<const uint16_t*>(ik), tr, sc, bufs.max_groups,
                               batch.num_tokens, dims.rotary_dim, dims.rope_theta);
        } else {
            const uint32_t gx = std::min<uint32_t>((gbound + 7u) / 8u, kScoreMaxBlocksX);
            const uint32_t gy = detail::moe_grid_avoid_stall(gx, batch.num_tokens, 8u);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_qsa_tree_score_p25<false>), dim3(gx, gy), dim3(256), 0, st, pos, slot,
                               static_cast<const uint16_t*>(iq), grp, bufs.ik_groups.stride_bytes, pend,
                               bufs.ik_pending.stride_bytes, static_cast<const uint16_t*>(ik), tr, sc, bufs.max_groups,
                               batch.num_tokens, dims.rotary_dim, dims.rope_theta);
        }
        s = hip_err(hipGetLastError(), "launch_qsa_tree_index_select_p25(score)");
        if (!s.ok()) return s;
    }

    // (3) the unchanged selection on the LOGICAL position (dense [0, pos] for L <= 2051), then (4) logical -> physical.
    auto* sel = static_cast<int32_t*>(sel_idx.dev_ptr);
    auto* cnt = static_cast<int32_t*>(sel_count.dev_ptr);
    if (use_7b) {
        hipLaunchKernelGGL(k_qsa_select_opt, dim3(batch.num_tokens), dim3(kSelThreads), 0, st, pos, slot,
                           static_cast<const float*>(scores.dev_ptr), bufs.max_groups, sel, cnt);
    } else {
        hipLaunchKernelGGL(k_qsa_select, dim3(batch.num_tokens), dim3(kSelThreads), 0, st, pos, slot,
                           static_cast<const float*>(scores.dev_ptr), bufs.max_groups, sel, cnt);
    }
    s = hip_err(hipGetLastError(), "launch_qsa_tree_index_select_p25(select)");
    if (!s.ok()) return s;
    hipLaunchKernelGGL(k_qsa_tree_list_p25, dim3(batch.num_tokens), dim3(256), 0, st, pos, slot, tr, sel,
                       static_cast<const int32_t*>(cnt), batch.num_tokens);
    return hip_err(hipGetLastError(), "launch_qsa_tree_index_select_p25(list)");
}

Status launch_gqa_tree_attn_gate_p25(HipStream& stream, const Q4Batch& batch, const GqaDims& dims, const DeviceView& tree,
                                     const DeviceView& q, const DeviceView& gate, const PagedKvView& kv,
                                     const DeviceView& sel_idx, const DeviceView& sel_count, const DeviceView& out,
                                     const DeviceView& workspace) {
    if (batch.num_tokens == 0u) return Status::Ok();
    Status s = check_tree_batch(batch, tree);
    if (!s.ok()) return s;
    s = check_sel(batch, sel_idx, sel_count, kSelCap);
    if (!s.ok()) return s;
    // The attention's "position" word comes from the descriptor (kQ4TreeAttnPosList, or -1 for dummy rows), NOT the logical
    // tok_pos: with the logical position every L <= 2051 row would satisfy count == pos + 1 and take the dense [0, pos]
    // shortcut, ignoring the PHYSICAL list. The split geometry depends on the count only (== sequential decode).
    Q4Batch b = batch;
    b.tok_pos = tree.slice(uint64_t(kQ4TreeOffAttnPos) * 4u, uint64_t(kQ4TreeMaxNodes) * 4u);
    return launch_attn_split(stream, b, dims, q, gate, kv, static_cast<const int32_t*>(sel_idx.dev_ptr),
                             static_cast<const int32_t*>(sel_count.dev_ptr), kSelCap, out, workspace);
}

Status launch_gqa_compact_tree_kv_p25(HipStream& stream, const Q4TreeCompactArgs& args) {
    if (args.num_layers == 0u) return Status::Ok();
    if (args.num_layers > kQ4TreeMaxKvLayers) return bad("tree compact: too many kv layers");
    if (args.nkv == 0u || args.nkv > 64u) return bad("tree compact: nkv must be in [1, 64]");
    if (args.slot < 0) return bad("tree compact: slot must be >= 0");
    if (args.num_kept == 0u || args.num_kept > kQ4TreeMaxNodes) return bad("tree compact: num_kept must be in [1, 16]");
    if (args.win[0] != 0) return bad("tree compact: win[0] must be the anchor (0)");
    for (uint32_t j = 1u; j < args.num_kept; ++j) {
        if (args.win[j] < int32_t(j) || args.win[j] <= args.win[j - 1u] || args.win[j] >= int32_t(kQ4TreeMaxNodes)) {
            return bad("tree compact: win must be strictly increasing with win[j] >= j");
        }
    }
    if (!args.move_kv && !args.replay_qsa) return Status::Ok();
    TreeCompactDev base;
    base.nkv      = args.nkv;
    base.slot     = args.slot;
    base.pos0     = int32_t(args.pos0);
    base.num_kept = args.num_kept;
    base.rot      = args.qsa_rot;
    base.theta    = args.qsa_theta;
    // win[j] in [0, 15] (validated above) -> 4-bit entries; entries j >= num_kept stay 0 and are never read.
    for (uint32_t j = 0u; j < args.num_kept; ++j) base.win_pack |= (uint64_t(uint32_t(args.win[j])) & 0xFull) << (4u * j);
    bool have_kv = false, have_qsa = false;
    TreeCompactDev devs[kQ4TreeMaxKvLayers]{};
    bool           active[kQ4TreeMaxKvLayers]{};
    for (uint32_t l = 0u; l < args.num_layers; ++l) {
        const Q4TreeCompactLayer& L = args.layers[l];
        TreeCompactDev dl = base;
        if (args.move_kv && L.kv.k.valid() && L.kv.v.valid()) {
            const bool k1 = L.kv.kv_fp8 || L.kv.kv_q8;
            const bool kw = L.kv.kv_wht_q4;
            if ((L.kv.kv_fp8 ? 1 : 0) + (L.kv.kv_q8 ? 1 : 0) + (kw ? 1 : 0) > 1) {
                return bad("tree compact: kv_fp8, kv_q8, and kv_wht_q4 are mutually exclusive");
            }
            if (L.kv.page_table.dev_ptr == nullptr || L.kv.page_tokens == 0u || L.kv.max_pages == 0u) {
                return bad("tree compact: KV page table missing");
            }
            if ((k1 || kw) && (L.kv.k_scales.dev_ptr == nullptr || L.kv.v_scales.dev_ptr == nullptr)) {
                return bad("tree compact: quantized KV scales missing");
            }
            const uint32_t km    = kw ? 2u : (k1 ? 1u : 0u);
            const uint64_t k_ss  = kv_eff_k_scale_stride(L.kv);
            const uint64_t v_ps  = kv_eff_v_page_stride(L.kv);
            const uint64_t v_ss  = kv_eff_v_scale_stride(L.kv);
            if (!aligned16(L.kv.k) || !aligned16(L.kv.v) || (L.kv.page_stride_bytes % 16u) != 0u || (v_ps % 16u) != 0u) {
                return bad("tree compact: KV rows must be 16 B aligned");
            }
            if (!have_kv) {
                base.page_table     = static_cast<const int32_t*>(L.kv.page_table.dev_ptr);
                base.page_stride    = L.kv.page_stride_bytes;
                base.scale_stride   = k_ss;
                base.v_page_stride  = v_ps;
                base.v_scale_stride = v_ss;
                base.max_pages      = L.kv.max_pages;
                base.page_tokens    = L.kv.page_tokens;
                base.kv_mode        = km;
                have_kv             = true;
            } else if (base.page_table != L.kv.page_table.dev_ptr || base.page_stride != L.kv.page_stride_bytes ||
                       base.v_page_stride != v_ps || base.max_pages != L.kv.max_pages ||
                       base.page_tokens != L.kv.page_tokens || base.kv_mode != km ||
                       base.scale_stride != k_ss || base.v_scale_stride != v_ss) {
                return bad("tree compact: every kv layer must share the page table / page geometry / KV format");
            }
            dl.page_table     = base.page_table;
            dl.page_stride    = base.page_stride;
            dl.scale_stride   = base.scale_stride;
            dl.v_page_stride  = base.v_page_stride;
            dl.v_scale_stride = base.v_scale_stride;
            dl.max_pages      = base.max_pages;
            dl.page_tokens    = base.page_tokens;
            dl.kv_mode        = base.kv_mode;
            dl.move_kv        = 1u;
            dl.k              = static_cast<uint8_t*>(L.kv.k.dev_ptr);
            dl.v              = static_cast<uint8_t*>(L.kv.v.dev_ptr);
            if (km != 0u) {
                dl.ks = static_cast<float*>(L.kv.k_scales.dev_ptr);
                dl.vs = static_cast<float*>(L.kv.v_scales.dev_ptr);
            }
            active[l] = true;
        }
        if (args.replay_qsa && L.qsa.ik_pending.base.valid() && L.qsa.ik_groups.base.valid() && L.ik_tree.valid()) {
            if (L.qsa.max_groups == 0u) return bad("tree compact: QSA max_groups must be non-zero");
            if (!fits(L.ik_tree, uint64_t(kQ4TreeMaxNodes) * kQsaHd * 2u)) return bad("tree compact: ik_tree must hold 16 rows");
            if (!have_qsa) {
                base.pend_stride = L.qsa.ik_pending.stride_bytes;
                base.grp_stride  = L.qsa.ik_groups.stride_bytes;
                base.max_groups  = L.qsa.max_groups;
                have_qsa         = true;
            } else if (base.pend_stride != L.qsa.ik_pending.stride_bytes || base.grp_stride != L.qsa.ik_groups.stride_bytes ||
                       base.max_groups != L.qsa.max_groups) {
                return bad("tree compact: every kv layer must share the QSA buffer geometry");
            }
            dl.pend_stride = base.pend_stride;
            dl.grp_stride  = base.grp_stride;
            dl.max_groups  = base.max_groups;
            dl.replay_qsa  = 1u;
            dl.pend        = static_cast<uint8_t*>(L.qsa.ik_pending.base.dev_ptr);
            dl.grp         = static_cast<uint8_t*>(L.qsa.ik_groups.base.dev_ptr);
            dl.ik          = static_cast<const uint16_t*>(L.ik_tree.dev_ptr);
            active[l]      = true;
        }
        devs[l] = dl;
    }
    if (!have_kv && !have_qsa) return Status::Ok();
    hipStream_t hs = static_cast<hipStream_t>(stream.native_handle());
    for (uint32_t l = 0u; l < args.num_layers; ++l) {
        if (!active[l]) continue;
        hipLaunchKernelGGL(k_gqa_compact_tree_kv_p25, dim3(1u, args.nkv + 1u), dim3(256), 0, hs, devs[l]);
        const Status kst = hip_err(hipGetLastError(), "launch_gqa_compact_tree_kv_p25");
        if (!kst.ok()) return kst;
    }
    return Status::Ok();
}

} // namespace magneto::qwen4
