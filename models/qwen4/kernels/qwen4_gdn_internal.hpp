#pragma once

// models/qwen4/kernels/qwen4_gdn_internal.hpp — private glue between the IEEE-strict GDN TU (`qwen4_gdn.hip`:
// conv / qk-norm / recurrent step / chunk-64 reference) and the fast-math chunk-64 prefill TU
// (`qwen4_gdn_wmma.hip`: BF16 hi/lo WMMA prep + scan). Pure C++20 (NO HIP headers); included only by those two
// `.hip` TUs.

#include "qwen4_kernels.hpp"

#include <cstdint>
#include <string>

namespace magneto::qwen4::detail::gdn {

inline constexpr uint32_t kHeadDim = kQ4GdnHeadDim;  // 128
inline constexpr uint32_t kChunk   = kQ4GdnChunk;    // 64

inline Status bad(const char* what) {
    return Status::Err(ErrorCode::InvalidArgument, std::string("qwen4_gdn: ") + what);
}

inline bool fits(const DeviceView& v, uint64_t bytes) { return v.dev_ptr != nullptr && v.size >= bytes; }

inline bool aligned16(const DeviceView& v) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & 15u) == 0u; }

inline Status check_batch(const Q4Batch& b) {
    if (b.num_seqs == 0u || b.num_seqs > 65535u) return bad("num_seqs must be in [1, 65535]");
    if (b.num_tokens > 65535u) return bad("num_tokens exceeds grid.y (65535)");
    if (!fits(b.cu_seqlens, uint64_t(b.num_seqs + 1u) * 4u)) return bad("cu_seqlens too small");
    if (!fits(b.seq_state_in, uint64_t(b.num_seqs) * 4u)) return bad("seq_state_in too small");
    if (!fits(b.tok_state_out, uint64_t(b.num_tokens) * 4u)) return bad("tok_state_out too small");
    return Status::Ok();
}

inline Status check_dims(const GdnDims& d) {
    if (d.head_dim != kHeadDim) return bad("head_dim must be 128");
    if (d.num_k_heads == 0u || d.num_v_heads == 0u || (d.num_v_heads % d.num_k_heads) != 0u) {
        return bad("num_v_heads must be a non-zero multiple of num_k_heads");
    }
    return Status::Ok();
}

inline Status check_qkvbg(const Q4Batch& b, const GdnDims& d, const DeviceView& q, const DeviceView& k,
                          const DeviceView& v, const DeviceView& beta, const DeviceView& g) {
    const uint64_t vec = uint64_t(b.num_tokens) * d.v_dim() * 4u;
    const uint64_t sca = uint64_t(b.num_tokens) * d.num_v_heads * 4u;
    if (!fits(q, vec) || !fits(k, vec) || !fits(v, vec)) return bad("q/k/v too small");
    if (!aligned16(q) || !aligned16(k) || !aligned16(v)) return bad("q/k/v must be 16 B aligned");
    if (!fits(beta, sca) || !fits(g, sca)) return bad("beta/g too small");
    return Status::Ok();
}

inline Status check_state(const SlotStateView& sv, uint64_t rec_bytes) {
    if (sv.base.dev_ptr == nullptr) return bad("state base is null");
    if (sv.stride_bytes < rec_bytes || (sv.stride_bytes % 4u) != 0u) return bad("state stride too small / unaligned");
    if (sv.base.size < rec_bytes) return bad("state view too small");
    return Status::Ok();
}

// ---- MAGNETO_Q4_GDN_FAST_PREFILL >= 1: compact per-row-scaled FP16 W / U / P chunk-64 workspace ----
//
// A "head-row" is one (token, v-head) pair; a launch covering `tokens` tokens has rows = tokens * num_v_heads.
// Each head-row stores its W row (128), U row (128) and P row (64) as _Float16 times ONE F32 power-of-two scale per
// row and array (x = half * scale exactly; the row max lands in [2^14, 2^15), so no element overflows and nothing
// above 2^-28 of the row max is subnormal):
//
//   w_h : rows * 128 * 2 B   at 0
//   u_h : rows * 128 * 2 B   at rows * 256
//   p_h : rows *  64 * 2 B   at rows * 512
//   w_s : rows * 4 B (F32)   at rows * 640                       (16 B aligned: 640 = 40 * 16)
//   u_s : rows * 4 B (F32)   at w_s + align16(rows * 4)
//   p_s : rows * 4 B (F32)   at u_s + align16(rows * 4)
//   bytes = rows * 640 + 3 * align16(rows * 4) <= rows * 652 + 45
//
// versus the F32 layout gdn_chunk64_workspace_bytes = align256(rows * 1280): bytes <= rows * 1280 for every rows >= 1
// (628 * rows >= 45), so the compact layout never overruns a workspace sized for the F32 path (rows = 1: 688 <= 1280).
// Per token at nv = 32: 20,864 B (+ <= 45 B) versus 40,960 B. Every sub-array offset is a multiple of 16 B, so 16 B
// vector loads of W / P fragments (8 halves at d = 16 kk + 8 hh) stay aligned when the base is 16 B aligned.
struct GdnCompactLayout {
    uint64_t w_h = 0, u_h = 0, p_h = 0, w_s = 0, u_s = 0, p_s = 0, bytes = 0;
};

inline constexpr uint64_t gdn_align16(uint64_t x) noexcept { return (x + 15u) & ~uint64_t(15u); }

inline constexpr GdnCompactLayout gdn_compact_layout(uint64_t rows) noexcept {
    GdnCompactLayout l;
    l.w_h   = 0u;
    l.u_h   = rows * kHeadDim * 2u;
    l.p_h   = l.u_h + rows * kHeadDim * 2u;
    l.w_s   = l.p_h + rows * kChunk * 2u;
    l.u_s   = l.w_s + gdn_align16(rows * 4u);
    l.p_s   = l.u_s + gdn_align16(rows * 4u);
    l.bytes = l.p_s + gdn_align16(rows * 4u);
    return l;
}

static_assert(gdn_compact_layout(1u).bytes == 688u, "compact GDN layout: rows = 1");
static_assert(gdn_compact_layout(1u).bytes <= 1280u, "compact GDN layout must fit the F32 layout (rows = 1)");
static_assert(gdn_compact_layout(32u * 192u).bytes <= 32u * 192u * 1280u, "compact GDN layout (T = 192, nv = 32)");
static_assert((gdn_compact_layout(7u).w_s % 16u) == 0u && (gdn_compact_layout(7u).u_s % 16u) == 0u &&
                  (gdn_compact_layout(7u).p_s % 16u) == 0u && (gdn_compact_layout(7u).p_h % 16u) == 0u,
              "compact GDN layout sub-arrays must be 16 B aligned");

} // namespace magneto::qwen4::detail::gdn

namespace magneto::qwen4 {

// Test hooks (defined in qwen4_gdn_wmma.hip; NOT HipGraph-safe to flip while a graph that contains a prefill is
// being captured -- tests only):
//   gdn_wmma_set_fast_prefill_override_for_test(mode): -1 = MAGNETO_Q4_GDN_FAST_PREFILL env / default (0),
//     0 = exact legacy path, 1 = compact scaled-FP16 W/U/P + FP16 prep, 2 = mode 1 + FP16 scan matmuls.
//   gdn_wmma_set_subchunk_override_for_test(tokens): -1 = MAGNETO_Q4_GDN_PREFILL_SUBCHUNK env / default (512),
//     0 = no sub-chunking, otherwise clamped to [64, 4096] and rounded down to a multiple of 64.
void gdn_wmma_set_fast_prefill_override_for_test(int mode);
void gdn_wmma_set_subchunk_override_for_test(int tokens);

} // namespace magneto::qwen4
