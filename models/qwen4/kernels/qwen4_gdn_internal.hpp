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

} // namespace magneto::qwen4::detail::gdn
