// models/nemochonk/kernels/nemochonk_mtp_ops.hip -- [nc-w4-mtp-chain] device-side MTP draft chaining (IEEE-strict TU: NOT
// `*_wmma*`, so cmake/HipR9700.cmake compiles it with `-fno-fast-math -ffp-contract=off`; the only float operations are
// exact compares and exact int <-> float conversions of ids < 2^24).
//
// Contract: nemochonk_mtp_ops.hpp. gfx1201 wave32 discipline: __launch_bounds__ on every kernel, no barriers at all (every
// block owns disjoint outputs, so there is neither an LDS barrier nor a `global_inv`), no atomics, no local arrays (PRIV = 0),
// kernel descriptors passed by value with only scalar members (no dynamic indexing of the kernel argument).

#include "nemochonk_mtp_ops.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace magneto::nemochonk {
namespace {

constexpr uint32_t kMtpThreads  = 256u;   // row-copy blocks (8 waves)
constexpr uint32_t kMtpWave     = 32u;
constexpr uint32_t kMtpPackThr  = 64u;    // >= kNcMtpChainMaxSeqs
constexpr uint32_t kMtpNone     = 0xFFFFFFFFu;
constexpr uint32_t kMtpMaxRows  = 65536u;

static_assert(kMtpPackThr >= kNcMtpChainMaxSeqs, "pack kernel: one thread per sequence");

// =====================================================================================================================
// Device helpers
// =====================================================================================================================
// Copies one BF16 row of `dim` elements src -> dst with the block's threads (src == nullptr: writes a zero row).
// kVec: dim % 8 == 0 and both rows 16 B aligned (uint4 = 8 BF16 per access).
template <bool kVec>
__device__ __forceinline__ void mtp_copy_row(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, uint32_t dim) {
    if constexpr (kVec) {
        const uint32_t n = dim >> 3;
        uint4*         d = reinterpret_cast<uint4*>(dst);
        if (src != nullptr) {
            const uint4* s = reinterpret_cast<const uint4*>(src);
            for (uint32_t k = threadIdx.x; k < n; k += kMtpThreads) d[k] = s[k];
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (uint32_t k = threadIdx.x; k < n; k += kMtpThreads) d[k] = z;
        }
    } else {
        if (src != nullptr) {
            for (uint32_t k = threadIdx.x; k < dim; k += kMtpThreads) dst[k] = src[k];
        } else {
            for (uint32_t k = threadIdx.x; k < dim; k += kMtpThreads) dst[k] = uint16_t(0u);
        }
    }
}

// =====================================================================================================================
// (a) h-row gather: block t copies destination row t from the source selected by code[t].
// =====================================================================================================================
template <bool kVec>
__global__ __launch_bounds__(kMtpThreads) void k_nc_mtp_gather_h(const uint16_t* __restrict__ hn, uint32_t hn_rows,
                                                                  const uint16_t* __restrict__ hnext, uint32_t hnext_rows,
                                                                  const int32_t* __restrict__ code,
                                                                  uint16_t* __restrict__ dst, uint32_t rows, uint32_t dim) {
    const uint32_t t = blockIdx.x;
    if (t >= rows) return;   // surplus blocks of the 2048-wave grid bump
    const int32_t   c   = code[t];
    const uint16_t* src = nullptr;
    if (c >= 0) {
        if (static_cast<uint32_t>(c) < hn_rows) src = hn + uint64_t(static_cast<uint32_t>(c)) * dim;
    } else {
        const uint32_t r = static_cast<uint32_t>(-(c + 1));   // c = -r - 1 (no overflow for INT32_MIN)
        if (r < hnext_rows) src = hnext + uint64_t(r) * dim;
    }
    mtp_copy_row<kVec>(src, dst + uint64_t(t) * dim, dim);
}

// =====================================================================================================================
// (b) TP = 2 argmax exchange pack: thread i < S writes (val, float(global id)) into this rank's slab, zeros elsewhere.
// =====================================================================================================================
__global__ __launch_bounds__(kMtpPackThr) void k_nc_mtp_argmax_pack(const int32_t* __restrict__ ids,
                                                                     const float* __restrict__ vals, uint32_t S,
                                                                     uint32_t rank, uint32_t n_ranks, uint32_t vocab_begin,
                                                                     float2* __restrict__ xchg) {
    const uint32_t i = threadIdx.x;
    if (i >= S) return;
    const float2 mine = make_float2(vals[i], static_cast<float>(static_cast<int32_t>(vocab_begin) + ids[i]));
    const float2 zero = make_float2(0.0f, 0.0f);
    for (uint32_t r = 0u; r < n_ranks; ++r) xchg[uint64_t(r) * S + i] = r == rank ? mine : zero;
}

// =====================================================================================================================
// (c) chain advance: block i = sequence i.
// =====================================================================================================================
struct NcMtpChainDev {
    const int32_t*  am_ids;        // single-rank mode (xchg == nullptr)
    const float*    xchg;          // merge mode: [n_ranks][S][2]
    int32_t*        out_drafts;    // [chain_depth * S]
    int32_t*        tok_ids_next;  // [S]                     (advance only)
    const int32_t*  tok_pos;       // [prev_rows]             (advance, depth 0)
    int32_t*        tok_pos_next;  // [S]                     (advance)
    const int32_t*  cu;            // [S + 1] or nullptr      (advance, depth 0)
    const uint16_t* hnext;         // [prev_rows, dim]        (advance)
    uint16_t*       hin;           // [S, dim]                (advance)
    uint32_t        vocab_begin;
    uint32_t        n_ranks;
    uint32_t        S;
    uint32_t        dim;
    uint32_t        prev_rows;
    uint32_t        depth;
    uint32_t        advance;       // depth + 1 < chain_depth
};

// Global draft id of sequence i: the host merge rule of mtp_forward (rank 0 first, a later rank wins only on a strictly
// greater value) over the all-reduced candidates, or vocab_begin + local id at TP = 1.
__device__ __forceinline__ int32_t mtp_draft_id(const NcMtpChainDev& p, uint32_t i) {
    if (p.xchg != nullptr) {
        float best = p.xchg[uint64_t(i) * 2u];
        float bid  = p.xchg[uint64_t(i) * 2u + 1u];
        for (uint32_t r = 1u; r < p.n_ranks; ++r) {
            const uint64_t o = (uint64_t(r) * p.S + i) * 2u;
            const float    v = p.xchg[o];
            if (v > best) {
                best = v;
                bid  = p.xchg[o + 1u];
            }
        }
        return static_cast<int32_t>(bid);
    }
    return static_cast<int32_t>(p.vocab_begin) + p.am_ids[i];
}

template <bool kVec>
__global__ __launch_bounds__(kMtpThreads) void k_nc_mtp_chain_advance(NcMtpChainDev p) {
    const uint32_t i = blockIdx.x;
    if (threadIdx.x == 0u) {
        const int32_t gid                       = mtp_draft_id(p, i);
        p.out_drafts[uint64_t(p.depth) * p.S + i] = gid;
        if (p.advance != 0u) p.tok_ids_next[i] = gid;
    }
    if (p.advance == 0u) return;
    // Last row (of the step just run) of sequence i: depth 0 -> cu[i + 1] - 1 (catch-up), depth >= 1 -> i.
    uint32_t last = i;
    if (p.depth == 0u && p.cu != nullptr) {
        const int32_t e = p.cu[i + 1u];
        last            = e >= 1 ? static_cast<uint32_t>(e - 1) : kMtpNone;
    }
    const bool in_range = last < p.prev_rows;
    if (threadIdx.x == 0u) {
        int32_t pos = 0;
        if (p.depth == 0u) {
            pos = in_range ? p.tok_pos[last] + 1 : 0;
        } else {
            pos = p.tok_pos_next[i] + 1;   // in place: this block is the only reader / writer of entry i
        }
        p.tok_pos_next[i] = pos;
    }
    mtp_copy_row<kVec>(in_range ? p.hnext + uint64_t(last) * p.dim : nullptr, p.hin + uint64_t(i) * p.dim, p.dim);
}

// =====================================================================================================================
// Host helpers (distinct names: nemochonk_linear.hip has its own nc_* helpers in its anonymous namespace)
// =====================================================================================================================
Status mtp_hip(hipError_t err, const char* op) {
    if (err == hipSuccess) return Status::Ok();
    const char* name = hipGetErrorName(err);
    return Status::Err(err == hipErrorOutOfMemory ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + (name ? name : "unknown"));
}

Status mtp_bad(const char* fn, const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + msg);
}

bool mtp_aligned(const DeviceView& v, uintptr_t a) { return (reinterpret_cast<uintptr_t>(v.dev_ptr) & (a - 1u)) == 0u; }
bool mtp_holds(const DeviceView& v, uint64_t bytes) { return v.valid() && v.size >= bytes; }
hipStream_t mtp_stream(HipStream& stream) { return static_cast<hipStream_t>(stream.native_handle()); }

// Byte ranges [a, a + na) and [b, b + nb) overlap (host pointer arithmetic only; never dereferenced). Empty / invalid
// views never overlap.
bool mtp_overlap(const DeviceView& a, uint64_t na, const DeviceView& b, uint64_t nb) {
    if (!a.valid() || !b.valid() || na == 0u || nb == 0u) return false;
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a.dev_ptr), pb = reinterpret_cast<uintptr_t>(b.dev_ptr);
    return pa < pb + nb && pb < pa + na;
}

// gfx1201 2048-wave dispatch stall (ROCm/TheRock#8634): bump a 1-D grid out of `2048 k +- 64` total waves (surplus blocks
// early-exit).
uint32_t mtp_avoid_2048(uint32_t gx, uint32_t waves_per_block) {
    if (gx == 0u || waves_per_block == 0u) return gx;
    for (uint32_t attempt = 0u; attempt < 16u; ++attempt) {
        const uint64_t total = uint64_t(gx) * waves_per_block;
        if (total < 1984u) return gx;
        const uint64_t rem = total & 2047u;
        if (rem > 64u && rem < 1984u) return gx;
        const uint64_t need = rem <= 64u ? (65u - rem) : (2048u - rem + 65u);
        gx += static_cast<uint32_t>((need + waves_per_block - 1u) / waves_per_block);
    }
    return gx;
}

} // namespace

// =====================================================================================================================
// Launchers
// =====================================================================================================================
Status launch_nc_mtp_gather_h(HipStream& stream, DeviceView hn_bf16, uint32_t hn_rows, DeviceView hnext_bf16,
                              uint32_t hnext_rows, DeviceView src_code_i32, DeviceView dst_bf16, uint32_t rows,
                              uint32_t dim) {
    constexpr const char* fn = "launch_nc_mtp_gather_h";
    if (rows == 0u) return Status::Ok();
    if (dim == 0u) return mtp_bad(fn, "dim must be > 0");
    if (rows > kMtpMaxRows) return mtp_bad(fn, "rows must be <= 65536");
    const uint64_t rb = uint64_t(dim) * 2u;
    if (!hn_bf16.valid()) hn_rows = 0u;
    if (!hnext_bf16.valid()) hnext_rows = 0u;
    if (hn_rows == 0u && hnext_rows == 0u) return mtp_bad(fn, "no source rows (hn and hnext both empty)");
    if (hn_rows > 0u && !mtp_holds(hn_bf16, uint64_t(hn_rows) * rb)) return mtp_bad(fn, "hn smaller than hn_rows rows");
    if (hnext_rows > 0u && !mtp_holds(hnext_bf16, uint64_t(hnext_rows) * rb)) {
        return mtp_bad(fn, "hnext smaller than hnext_rows rows");
    }
    if (!mtp_holds(src_code_i32, uint64_t(rows) * 4u) || !mtp_aligned(src_code_i32, 4u)) {
        return mtp_bad(fn, "src_code too small / not 4 B aligned");
    }
    if (!mtp_holds(dst_bf16, uint64_t(rows) * rb)) return mtp_bad(fn, "dst too small");
    if (!mtp_aligned(dst_bf16, 2u) || (hn_rows > 0u && !mtp_aligned(hn_bf16, 2u)) ||
        (hnext_rows > 0u && !mtp_aligned(hnext_bf16, 2u))) {
        return mtp_bad(fn, "BF16 views must be 2 B aligned");
    }
    if (mtp_overlap(dst_bf16, uint64_t(rows) * rb, hn_bf16, uint64_t(hn_rows) * rb) ||
        mtp_overlap(dst_bf16, uint64_t(rows) * rb, hnext_bf16, uint64_t(hnext_rows) * rb) ||
        mtp_overlap(dst_bf16, uint64_t(rows) * rb, src_code_i32, uint64_t(rows) * 4u)) {
        return mtp_bad(fn, "dst overlaps a source");
    }
    const bool vec = dim % 8u == 0u && mtp_aligned(dst_bf16, 16u) && (hn_rows == 0u || mtp_aligned(hn_bf16, 16u)) &&
                     (hnext_rows == 0u || mtp_aligned(hnext_bf16, 16u));
    const uint32_t gx  = mtp_avoid_2048(rows, kMtpThreads / kMtpWave);
    const auto*    hn  = hn_rows > 0u ? static_cast<const uint16_t*>(hn_bf16.dev_ptr) : nullptr;
    const auto*    hx  = hnext_rows > 0u ? static_cast<const uint16_t*>(hnext_bf16.dev_ptr) : nullptr;
    const auto*    cd  = static_cast<const int32_t*>(src_code_i32.dev_ptr);
    auto*          dst = static_cast<uint16_t*>(dst_bf16.dev_ptr);
    if (vec) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_mtp_gather_h<true>), dim3(gx), dim3(kMtpThreads), 0, mtp_stream(stream), hn,
                           hn_rows, hx, hnext_rows, cd, dst, rows, dim);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_mtp_gather_h<false>), dim3(gx), dim3(kMtpThreads), 0, mtp_stream(stream), hn,
                           hn_rows, hx, hnext_rows, cd, dst, rows, dim);
    }
    return mtp_hip(hipGetLastError(), fn);
}

Status launch_nc_mtp_argmax_pack(HipStream& stream, DeviceView am_ids_i32, DeviceView am_vals_f32, uint32_t S,
                                 uint32_t rank, uint32_t n_ranks, uint32_t vocab_begin, DeviceView xchg_f32) {
    constexpr const char* fn = "launch_nc_mtp_argmax_pack";
    if (S == 0u) return Status::Ok();
    if (S > kNcMtpChainMaxSeqs) return mtp_bad(fn, "S must be <= 64");
    if (n_ranks == 0u || n_ranks > kNcMtpChainMaxRanks || rank >= n_ranks) return mtp_bad(fn, "need rank < n_ranks <= 2");
    if (vocab_begin >= (1u << 24)) return mtp_bad(fn, "vocab_begin must be < 2^24 (ids travel as exact F32)");
    if (!mtp_holds(am_ids_i32, uint64_t(S) * 4u) || !mtp_holds(am_vals_f32, uint64_t(S) * 4u) ||
        !mtp_aligned(am_ids_i32, 4u) || !mtp_aligned(am_vals_f32, 4u)) {
        return mtp_bad(fn, "am_ids / am_vals too small / not 4 B aligned");
    }
    const uint64_t xb = uint64_t(n_ranks) * S * 8u;
    if (!mtp_holds(xchg_f32, xb) || !mtp_aligned(xchg_f32, 8u)) return mtp_bad(fn, "xchg too small / not 8 B aligned");
    if (mtp_overlap(xchg_f32, xb, am_ids_i32, uint64_t(S) * 4u) || mtp_overlap(xchg_f32, xb, am_vals_f32, uint64_t(S) * 4u)) {
        return mtp_bad(fn, "xchg overlaps am_ids / am_vals");
    }
    hipLaunchKernelGGL(k_nc_mtp_argmax_pack, dim3(1), dim3(kMtpPackThr), 0, mtp_stream(stream),
                       static_cast<const int32_t*>(am_ids_i32.dev_ptr), static_cast<const float*>(am_vals_f32.dev_ptr), S,
                       rank, n_ranks, vocab_begin, static_cast<float2*>(xchg_f32.dev_ptr));
    return mtp_hip(hipGetLastError(), fn);
}

Status launch_nc_mtp_chain_advance(HipStream& stream, const NcMtpChainArgs& a) {
    constexpr const char* fn = "launch_nc_mtp_chain_advance";
    const uint32_t        S  = a.S;
    if (S == 0u) return Status::Ok();
    if (S > kNcMtpChainMaxSeqs) return mtp_bad(fn, "S must be <= 64");
    if (a.chain_depth == 0u || a.depth >= a.chain_depth) return mtp_bad(fn, "need depth < chain_depth");
    const uint64_t sb = uint64_t(S) * 4u;
    // Draft-id source.
    const bool merge = a.xchg.valid();
    if (merge) {
        if (a.n_ranks == 0u || a.n_ranks > kNcMtpChainMaxRanks) return mtp_bad(fn, "merge mode: n_ranks must be 1..2");
        if (!mtp_holds(a.xchg, uint64_t(a.n_ranks) * S * 8u) || !mtp_aligned(a.xchg, 4u)) {
            return mtp_bad(fn, "xchg too small / not 4 B aligned");
        }
    } else if (!mtp_holds(a.am_ids, sb) || !mtp_aligned(a.am_ids, 4u)) {
        return mtp_bad(fn, "am_ids too small / not 4 B aligned (or pass xchg)");
    }
    const uint64_t ob = uint64_t(a.chain_depth) * sb;
    if (!mtp_holds(a.out_drafts, ob) || !mtp_aligned(a.out_drafts, 4u)) {
        return mtp_bad(fn, "out_drafts must hold chain_depth * S I32 (4 B aligned)");
    }
    const bool advance = a.depth + 1u < a.chain_depth;
    bool       vec     = false;
    if (advance) {
        if (a.dim == 0u) return mtp_bad(fn, "dim must be > 0");
        if (a.prev_rows == 0u || a.prev_rows > kMtpMaxRows) return mtp_bad(fn, "prev_rows must be 1..65536");
        if (a.depth >= 1u && a.prev_rows < S) return mtp_bad(fn, "depth >= 1: prev_rows must be >= S (one row per seq)");
        const uint64_t rb = uint64_t(a.dim) * 2u;
        if (!mtp_holds(a.tok_ids_next, sb) || !mtp_holds(a.tok_pos_next, sb) || !mtp_aligned(a.tok_ids_next, 4u) ||
            !mtp_aligned(a.tok_pos_next, 4u)) {
            return mtp_bad(fn, "tok_ids_next / tok_pos_next must hold S I32 (4 B aligned)");
        }
        if (!mtp_holds(a.hnext, uint64_t(a.prev_rows) * rb) || !mtp_holds(a.hin, uint64_t(S) * rb) ||
            !mtp_aligned(a.hnext, 2u) || !mtp_aligned(a.hin, 2u)) {
            return mtp_bad(fn, "hnext must hold prev_rows rows / hin S rows (BF16, 2 B aligned)");
        }
        if (mtp_overlap(a.hin, uint64_t(S) * rb, a.hnext, uint64_t(a.prev_rows) * rb)) {
            return mtp_bad(fn, "hin overlaps hnext");
        }
        if (mtp_overlap(a.tok_ids_next, sb, a.tok_pos_next, sb) || mtp_overlap(a.out_drafts, ob, a.tok_ids_next, sb) ||
            mtp_overlap(a.out_drafts, ob, a.tok_pos_next, sb)) {
            return mtp_bad(fn, "out_drafts / tok_ids_next / tok_pos_next overlap");
        }
        if (a.depth == 0u) {
            const uint64_t pb = uint64_t(a.prev_rows) * 4u;
            if (!mtp_holds(a.tok_pos, pb) || !mtp_aligned(a.tok_pos, 4u)) {
                return mtp_bad(fn, "depth 0: tok_pos must hold prev_rows I32 (4 B aligned)");
            }
            if (a.cu_seqlens.valid() && (!mtp_holds(a.cu_seqlens, sb + 4u) || !mtp_aligned(a.cu_seqlens, 4u))) {
                return mtp_bad(fn, "depth 0: cu_seqlens must hold S + 1 I32 (4 B aligned)");
            }
            const uint64_t cb = a.cu_seqlens.valid() ? sb + 4u : 0u;
            if (mtp_overlap(a.tok_pos_next, sb, a.tok_pos, pb) || mtp_overlap(a.tok_ids_next, sb, a.tok_pos, pb) ||
                mtp_overlap(a.tok_pos_next, sb, a.cu_seqlens, cb) || mtp_overlap(a.tok_ids_next, sb, a.cu_seqlens, cb) ||
                mtp_overlap(a.out_drafts, ob, a.tok_pos, pb) || mtp_overlap(a.out_drafts, ob, a.cu_seqlens, cb)) {
                return mtp_bad(fn, "depth 0: the next-step descriptor (tok_*_next / out_drafts) must not overlap the "
                                   "catch-up descriptor (tok_pos / cu_seqlens)");
            }
        }
        vec = a.dim % 8u == 0u && mtp_aligned(a.hnext, 16u) && mtp_aligned(a.hin, 16u);
    }
    NcMtpChainDev p{};
    p.am_ids       = merge ? nullptr : static_cast<const int32_t*>(a.am_ids.dev_ptr);
    p.xchg         = merge ? static_cast<const float*>(a.xchg.dev_ptr) : nullptr;
    p.out_drafts   = static_cast<int32_t*>(a.out_drafts.dev_ptr);
    p.tok_ids_next = advance ? static_cast<int32_t*>(a.tok_ids_next.dev_ptr) : nullptr;
    p.tok_pos      = advance && a.depth == 0u ? static_cast<const int32_t*>(a.tok_pos.dev_ptr) : nullptr;
    p.tok_pos_next = advance ? static_cast<int32_t*>(a.tok_pos_next.dev_ptr) : nullptr;
    p.cu           = advance && a.depth == 0u && a.cu_seqlens.valid() ? static_cast<const int32_t*>(a.cu_seqlens.dev_ptr)
                                                                      : nullptr;
    p.hnext        = advance ? static_cast<const uint16_t*>(a.hnext.dev_ptr) : nullptr;
    p.hin          = advance ? static_cast<uint16_t*>(a.hin.dev_ptr) : nullptr;
    p.vocab_begin  = a.vocab_begin;
    p.n_ranks      = merge ? a.n_ranks : 1u;
    p.S            = S;
    p.dim          = a.dim;
    p.prev_rows    = a.prev_rows;
    p.depth        = a.depth;
    p.advance      = advance ? 1u : 0u;
    // Fixed grid: S blocks (<= 64 x 8 waves: far below the 2048-wave stall band).
    if (vec) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_mtp_chain_advance<true>), dim3(S), dim3(kMtpThreads), 0, mtp_stream(stream),
                           p);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_nc_mtp_chain_advance<false>), dim3(S), dim3(kMtpThreads), 0,
                           mtp_stream(stream), p);
    }
    return mtp_hip(hipGetLastError(), fn);
}

} // namespace magneto::nemochonk
