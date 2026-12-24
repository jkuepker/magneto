// models/inkling2/src/attn_dispatch.cpp — Pure-C++20 Host Dispatch Implementation for Module 2b
//
// ZERO <hip/hip_runtime.h> inclusion! Dispatches to compiled HIP kernels in `kernels/*.hip`
// via `kernels/attn_launchers.hpp` and uses `HipDevice::blaslt()` for prefill (`T >= 17`)
// dense GEMMs when `!exact_rows`.

#include "attn_dispatch.hpp"
#include "attn_launchers.hpp"
#include "inkling2/constants.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace magneto {
using namespace magneto::inkling2;

namespace {

constexpr uint64_t align_up(uint64_t n, uint64_t align = kDeviceArenaAlign) noexcept {
    return (n + align - 1ULL) & ~(align - 1ULL);
}

#ifdef MAGNETO_ENABLE_HIP
constexpr uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}
#endif

constexpr uint32_t kSConvRingRows = kSConvHistory + kRingMargin; // 3 + 16 = 19
#ifdef MAGNETO_ENABLE_HIP
constexpr float    kSConvInvSqrt5 = 0.44721359549995793f;        // 5^-0.5
#endif
constexpr uint32_t kSamplerChunks = 64u;
constexpr uint32_t kPlpMaxTopK    = 64u;

constexpr uint64_t kv_visit_tok_bytes(KVDtype dt) noexcept {
    switch (dt) {
        case KVDtype::BF16:              return kKVDim * 2ULL + kKVDim * 2ULL;                                     // 4096
        case KVDtype::Q8_B32:            return kKVDim + kKVDim + (kKVDim / 32ULL) * 2ULL * 2ULL;                  // 2176
        case KVDtype::WHT_KQ8B16_VQ8B32: return kKVDim + kKVDim + (kKVDim / 16ULL) * 2ULL + (kKVDim / 32ULL) * 2ULL; // 2240
        case KVDtype::WHT_KQ8B16_VQ4B32: return kKVDim + (kKVDim / 2ULL) + (kKVDim / 16ULL) * 2ULL + (kKVDim / 32ULL) * 2ULL; // 1728
    }
    return kKVDim * 4ULL;
}

#ifdef MAGNETO_ENABLE_HIP
constexpr uint64_t kv_k_tok_bytes(KVDtype dt) noexcept {
    return (dt == KVDtype::BF16) ? (kKVDim * 2ULL) : static_cast<uint64_t>(kKVDim);
}

constexpr uint64_t kv_v_tok_bytes(KVDtype dt) noexcept {
    switch (dt) {
        case KVDtype::BF16:              return kKVDim * 2ULL;
        case KVDtype::Q8_B32:            return kKVDim;
        case KVDtype::WHT_KQ8B16_VQ8B32: return kKVDim;
        case KVDtype::WHT_KQ8B16_VQ4B32: return kKVDim / 2ULL;
    }
    return kKVDim * 2ULL;
}
#endif

#ifdef MAGNETO_ENABLE_HIP
// Avoid `ROCm/TheRock#8634` 2048-wave dispatch stall band (`2048 * k +/- 64`).
inline bool hits_2048_wave_stall(uint32_t total_waves) noexcept {
    if (total_waves < 1984u) return false;
    const uint32_t rem = total_waves & 2047u;
    return (rem <= 64u) || (rem >= 1984u);
}

struct DecodeSplitPlan {
    uint32_t num_splits = 1u;
    uint32_t shared_rb  = 0u; // 0=exact_s1, 1/2/4=lean 1-head/wave GQA-shared (3/6/12 waves)
};

inline DecodeSplitPlan choose_decode_splits(const AttnDecodeFusedDispatch& p,
                                            uint32_t max_splits,
                                            bool has_tree = false) noexcept {
    const uint32_t R = std::clamp(p.num_rows, 1u, AttnDispatcher::kMaxDecodeRows);
    uint32_t sp = 1u;

    if (p.step_params.valid()) {
        // Match InklingGraph::split_k_bucket_for_pos (`<512`, `<2048`, `<8192`, `>=8192`).
        // Bucket 0 (`pos0 < 512`) uses `sp = 1` with exact outer `sp_stride` group merge + fused
        // sink/sigmoid(gate) epilogue -> skips all 48 `k_attn_decode_combine` launches/step with 0-bit-diff!
        if (p.pos0 < 512u) {
            sp = 1u;
        } else if (!p.is_full_visit) {
            sp = std::min(max_splits, 4u); // 4 * 256 = 1024 covers full SWA window
        } else if (p.pos0 < 2048u) {
            sp = std::min(max_splits, (R == 1u) ? 8u : 9u);
        } else if (p.pos0 < 8192u) {
            sp = std::min(max_splits, (R == 1u) ? 32u : 33u);
        } else {
            sp = max_splits;
        }
    } else {
        uint32_t max_pos = p.pos0 + R - 1u;
        for (uint32_t r = 0u; r < R; ++r) {
            const uint32_t pr = (p.pos_lane[r] != 0u) ? p.pos_lane[r] : (p.pos0 + r);
            if (pr > max_pos) max_pos = pr;
        }
        const uint32_t max_vis = p.is_full_visit ? (max_pos + 1u) : std::min(kSlidingWindow, max_pos + 1u);
        sp = (max_vis <= 512u) ? 1u : std::clamp(ceil_div_u32(max_vis, 256u), 1u, max_splits);
    }

    // Phase 7 lean 1-head/wave GQA-shared exact Split-K (`74-86 VGPRs`, `3-6 KB` LDS, `PRIV=0, g_inv=0`!):
    //   - Strictly for BF16 (`kv_dtype == BF16`), where it propelled 4K DFlash2 to 178.3 tok/s (+18.2%)!
    //   - Keep quantized KV (`WHT-Q4`/`Q8`) on Phase 6's 4-key-unrolled 64B-scale `decode_cold_quant_range`
    //     (`shared_rb = 0`, 4 barriers/split vs 22) which already hits 127.3+ tok/s at 32K WHT-Q4!
    uint32_t shared_rb = 0u;
    if (p.exact_rows && !has_tree && p.kv_dtype == KVDtype::BF16) {
        if (R >= 3u && sp >= 8u) {
            shared_rb = 4u;
        } else if (R == 2u && sp >= 8u) {
            shared_rb = 2u;
        } else if (R == 1u && sp >= 16u) {
            shared_rb = 1u;
        }
    }

    uint32_t waves_per_split = kNumKVHeads * 4u;
    if (p.exact_rows) {
        if (shared_rb == 4u)      waves_per_split = ceil_div_u32(R, 4u) * kNumKVHeads * 12u;
        else if (shared_rb == 2u) waves_per_split = ceil_div_u32(R, 2u) * kNumKVHeads * 6u;
        else if (shared_rb == 1u) waves_per_split = R * kNumKVHeads * 3u;
        else                      waves_per_split = kNumQHeads * 4u * R;
    }
    if (hits_2048_wave_stall(sp * waves_per_split)) {
        // Nudging UP keeps exact_rows 100% 0-bit-diff (extra splits are no-ops).
        for (uint32_t d = 1u; d <= 3u && sp + d <= max_splits; ++d) {
            if (!hits_2048_wave_stall((sp + d) * waves_per_split)) {
                return {sp + d, shared_rb};
            }
        }
        if (!p.exact_rows) {
            for (uint32_t d = 1u; d <= 3u && sp > d; ++d) {
                if (!hits_2048_wave_stall((sp - d) * waves_per_split)) {
                    return {sp - d, shared_rb};
                }
            }
        } else if (sp > 58u) {
            // `decode_exact_split_stride` guarantees <= 58 active splits for ALL n_vis, so
            // nudging down to 59 or 58 keeps exact_rows 100% 0-bit-diff (dodges R=16, sp=60 stall!).
            for (uint32_t d = 1u; d <= 2u && sp - d >= 58u; ++d) {
                if (!hits_2048_wave_stall((sp - d) * waves_per_split)) {
                    return {sp - d, shared_rb};
                }
            }
        }
    }
    return {sp, shared_rb};
}
#endif

// Compute the unified transient work_buf_ layout offsets for a given `T` (<= max_rows_).
struct WorkLayout {
    uint64_t dest_f32_off;
    uint64_t dest_f32_bytes;
    uint64_t tmp_x_off;          // [3, T, D] BF16 (or [T, 3072] gated scratch for wo_proj)
    uint64_t tmp_x_bytes;
    uint64_t h_bf16_off;         // [3, T, 64] BF16 (supports batched S=3 LoopBlend!)
    uint64_t h_bf16_bytes;
    uint64_t router_logits_off;  // [T, 256] F32 (64-CU parallel router Stage 1 -> Stage 2)
    uint64_t router_logits_bytes;
    uint64_t part_ss_off;        // [3, T, 64] F32 (deterministic LoopBlend partial sum-of-squares)
    uint64_t part_ss_bytes;
    uint64_t deq_bf16_off;       // [3072, 2304] BF16 (largest dense sub-slice or wo_proj)
    uint64_t deq_bf16_bytes;
    uint64_t phase_off;          // Non-overlapping phases: pair [3, T, 4608] BF16 == y_f32 [3, T, D] F32 OR gn+fg
    uint64_t gn_bytes;
    uint64_t fg_bytes;
    uint64_t pair_bytes;
    uint64_t total_bytes;
};

WorkLayout compute_work_layout(uint32_t T) noexcept {
    WorkLayout l{};
    uint64_t off = 0ULL;

    l.dest_f32_off   = off;
    l.dest_f32_bytes = 3ULL * T * kHiddenSize * sizeof(float);
    off = align_up(off + l.dest_f32_bytes);

    l.tmp_x_off   = off;
    l.tmp_x_bytes = std::max<uint64_t>(uint64_t{3} * T * kHiddenSize * sizeof(uint16_t),
                                       static_cast<uint64_t>(T) * kQDim * sizeof(uint16_t));
    off = align_up(off + l.tmp_x_bytes);

    l.h_bf16_off   = off;
    l.h_bf16_bytes = 3ULL * T * kGateRank * sizeof(uint16_t);
    off = align_up(off + l.h_bf16_bytes);

    l.router_logits_off   = off;
    l.router_logits_bytes = static_cast<uint64_t>(T) * 256ULL * sizeof(float);
    off = align_up(off + l.router_logits_bytes);

    l.part_ss_off   = off;
    l.part_ss_bytes = 3ULL * T * 64ULL * sizeof(float);
    off = align_up(off + l.part_ss_bytes);

    l.deq_bf16_off   = off;
    l.deq_bf16_bytes = static_cast<uint64_t>(kQDim) * kHiddenSize * sizeof(uint16_t); // 3072*2304*2 = 14.16 MB
    off = align_up(off + l.deq_bf16_bytes);

    l.phase_off  = off;
    l.pair_bytes = 3ULL * T * (2ULL * kHiddenSize) * sizeof(uint16_t); // also exact size of y_f32 [3, T, D] F32!
    l.gn_bytes   = static_cast<uint64_t>(T) * kHiddenSize * sizeof(float);
    l.fg_bytes   = static_cast<uint64_t>(T) * kHiddenSize * sizeof(float);
    const uint64_t phase_bytes = std::max(l.pair_bytes, align_up(l.gn_bytes) + l.fg_bytes);
    off = align_up(off + phase_bytes);

    l.total_bytes = off;
    return l;
}

struct SamplerLayout {
    uint64_t work_logits_off;
    uint64_t part_max_off;
    uint64_t part_sum_off;
    uint64_t row_max_off;
    uint64_t row_sum_off;
    uint64_t part_vals_off;
    uint64_t part_ids_off;
    uint64_t sampled_ids_off;
    uint64_t total_bytes;
};

SamplerLayout compute_sampler_layout(uint32_t max_rows) noexcept {
    SamplerLayout l{};
    uint64_t off = 0ULL;

    l.work_logits_off = off;
    off = align_up(off + static_cast<uint64_t>(max_rows) * kVocabSizeReal * sizeof(float));

    l.part_max_off = off;
    off = align_up(off + static_cast<uint64_t>(max_rows) * kSamplerChunks * sizeof(float));

    l.part_sum_off = off;
    off = align_up(off + static_cast<uint64_t>(max_rows) * kSamplerChunks * sizeof(float));

    l.row_max_off = off;
    off = align_up(off + static_cast<uint64_t>(max_rows) * sizeof(float));

    l.row_sum_off = off;
    off = align_up(off + static_cast<uint64_t>(max_rows) * sizeof(float));

    l.part_vals_off = off;
    off = align_up(off + static_cast<uint64_t>(max_rows) * kSamplerChunks * sizeof(float));

    l.part_ids_off = off;
    off = align_up(off + static_cast<uint64_t>(max_rows) * kSamplerChunks * sizeof(int32_t));

    l.sampled_ids_off = off;
    off = align_up(off + static_cast<uint64_t>(max_rows) * sizeof(int32_t));

    l.total_bytes = off;
    return l;
}

struct PlpLayout {
    uint64_t s1_ids_off;
    uint64_t s1_vals_off;
    uint64_t s1_max_off;
    uint64_t s1_sum_off;
    uint64_t s1_better_off;
    uint64_t total_bytes;
};

PlpLayout compute_plp_layout(uint32_t chunk_tokens) noexcept {
    PlpLayout l{};
    uint64_t off = 0ULL;

    l.s1_ids_off = off;
    off = align_up(off + static_cast<uint64_t>(chunk_tokens) * kSamplerChunks * kPlpMaxTopK * sizeof(int32_t));

    l.s1_vals_off = off;
    off = align_up(off + static_cast<uint64_t>(chunk_tokens) * kSamplerChunks * kPlpMaxTopK * sizeof(float));

    l.s1_max_off = off;
    off = align_up(off + static_cast<uint64_t>(chunk_tokens) * kSamplerChunks * sizeof(float));

    l.s1_sum_off = off;
    off = align_up(off + static_cast<uint64_t>(chunk_tokens) * kSamplerChunks * sizeof(float));

    l.s1_better_off = off;
    off = align_up(off + static_cast<uint64_t>(chunk_tokens) * kSamplerChunks * sizeof(uint32_t));

    l.total_bytes = off;
    return l;
}

struct DecodeScratchLayout {
    uint64_t q_off;
    uint64_t qwht_off;
    uint64_t k_proc_off;
    uint64_t v_proc_off;
    uint64_t rel_off;
    uint64_t ml_off;
    uint64_t acc_off;
    uint64_t total_bytes;
};

DecodeScratchLayout compute_decode_layout(uint32_t max_rows, uint32_t max_splits) noexcept {
    DecodeScratchLayout l{};
    uint64_t off = 0ULL;

    l.q_off = off;
    off = align_up(off + static_cast<uint64_t>(max_rows) * kNumQHeads * kHeadDim * sizeof(uint16_t));

    l.qwht_off = off;
    off = align_up(off + static_cast<uint64_t>(max_rows) * kNumQHeads * kHeadDim * sizeof(float));

    l.k_proc_off = off;
    off = align_up(off + static_cast<uint64_t>(max_rows) * kNumKVHeads * kHeadDim * sizeof(uint16_t));

    l.v_proc_off = off;
    off = align_up(off + static_cast<uint64_t>(max_rows) * kNumKVHeads * kHeadDim * sizeof(uint16_t));

    l.rel_off = off;
    off = align_up(off + static_cast<uint64_t>(max_rows) * kNumQHeads * kRelExtent * sizeof(uint16_t));

    l.ml_off = off;
    off = align_up(off + static_cast<uint64_t>(max_rows) * kNumQHeads * max_splits * (2ULL * sizeof(float)));

    l.acc_off = off;
    off = align_up(off + static_cast<uint64_t>(max_rows) * kNumQHeads * max_splits * kHeadDim * sizeof(float));

    l.total_bytes = off;
    return l;
}

struct PrefillScratchLayout {
    uint64_t q_off;
    uint64_t r_off;
    uint64_t k_off;
    uint64_t v_off;
    uint64_t rel_off;
    uint64_t total_bytes;
};

PrefillScratchLayout compute_prefill_layout(uint32_t num_tokens, bool rel_on_the_fly) noexcept {
    PrefillScratchLayout l{};
    const uint32_t T_pad = (num_tokens + 31u) & ~31u;
    uint64_t off = 0ULL;

    l.q_off = off;
    off = align_up(off + static_cast<uint64_t>(kNumQHeads) * T_pad * kHeadDim * sizeof(uint16_t));

    l.r_off = off;
    off = align_up(off + static_cast<uint64_t>(kNumQHeads) * T_pad * kDRel * sizeof(uint16_t));

    l.k_off = off;
    off = align_up(off + static_cast<uint64_t>(kNumKVHeads) * T_pad * kHeadDim * sizeof(uint16_t));

    l.v_off = off;
    off = align_up(off + static_cast<uint64_t>(kNumKVHeads) * T_pad * kHeadDim * sizeof(uint16_t));

    l.rel_off = off;
    if (!rel_on_the_fly) {
        off = align_up(off + static_cast<uint64_t>(num_tokens) * kNumQHeads * kRelExtent * sizeof(uint16_t));
    }

    l.total_bytes = off;
    return l;
}

} // namespace

// ============================================================================
// Static Sizing Helpers
// ============================================================================
uint64_t AttnDispatcher::compute_ring_snapshot_bytes(uint32_t prompt_len,
                                                     uint32_t ring_capacity,
                                                     KVDtype kv_dtype,
                                                     bool include_dflash) noexcept {
    if (prompt_len == 0u) return 0ULL;
    const uint32_t swa_rows = std::min(prompt_len, ring_capacity);
    uint64_t total = static_cast<uint64_t>(kNumLocalVisits) * swa_rows * kv_visit_tok_bytes(kv_dtype);

    // 48 visits x 19 conv rows x (1024 + 1024 + 2304 + 2304) BF16
    total += static_cast<uint64_t>(kNumVisits) * kSConvRingRows *
             (kKVDim + kKVDim + kHiddenSize + kHiddenSize) * sizeof(uint16_t);

    if (include_dflash) {
        const uint32_t df_cap  = kDFlashSlidingWindow + 64u; // 2112 (matches cache::kDFlashKvRingCap)
        const uint32_t df_rows = std::min(prompt_len, df_cap);
        total += static_cast<uint64_t>(kDFlashNumLayers) * 2ULL * df_rows * kKVDim * sizeof(uint16_t);
    }

    // 8 full visits x (4 + 64) hot BF16 x (K + V)
    total += static_cast<uint64_t>(kNumFullVisits) * (kSinkAnchorTokens + kHotTailTokens) *
             (2ULL * kKVDim * sizeof(uint16_t));
    return total;
}

uint64_t AttnDispatcher::compute_prefill_scratch_bytes(uint32_t num_tokens, bool rel_on_the_fly) noexcept {
    return compute_prefill_layout(num_tokens, rel_on_the_fly).total_bytes;
}

uint64_t AttnDispatcher::compute_decode_scratch_bytes(uint32_t max_rows, uint32_t max_splits) noexcept {
    return compute_decode_layout(max_rows, max_splits).total_bytes;
}

// ============================================================================
// Initialization (Pre-Allocates All Internal Device Scratch Once)
// ============================================================================
Status AttnDispatcher::init(HipDevice& device,
                            uint32_t max_rows,
                            uint32_t max_verify_rows,
                            uint32_t max_plp_chunk) {
    if (max_rows == 0u || max_verify_rows == 0u || max_plp_chunk == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "AttnDispatcher::init: dimensions must be > 0");
    }

    const WorkLayout          wl = compute_work_layout(max_rows);
    const PrefillScratchLayout pl = compute_prefill_layout(max_rows, /*rel_on_the_fly=*/true);
    const uint64_t work_bytes     = std::max(wl.total_bytes, pl.total_bytes);
    // Size decode_buf_ to support BOTH single-seq decode/verify (16 x 60 splits) AND multi-slot
    // batched DFlash2 verify (`B * R_s <= 128` rows, up to 3840 row-splits = 64 x 60 splits, ~57 MiB)!
    constexpr uint32_t kMaxDecodeBatchRows    = 128u;
    constexpr uint32_t kMaxDecodeRowSplits    = 3840u;
    const DecodeScratchLayout dl_batch_rows   = compute_decode_layout(kMaxDecodeBatchRows, 1u);
    const uint64_t batch_split_bytes          = align_up(static_cast<uint64_t>(kMaxDecodeRowSplits) * kNumQHeads * (2ULL * sizeof(float))) +
                                                align_up(static_cast<uint64_t>(kMaxDecodeRowSplits) * kNumQHeads * kHeadDim * sizeof(float));
    const uint64_t decode_bytes = std::max(
        compute_decode_scratch_bytes(kMaxDecodeRows, kMaxDecodeSplits),
        align_up(dl_batch_rows.ml_off) + batch_split_bytes);
    const uint64_t sampler_bytes  = compute_sampler_layout(max_verify_rows).total_bytes;
    const uint64_t plp_bytes      = compute_plp_layout(max_plp_chunk).total_bytes;

    DeviceBuffer work_tmp, decode_tmp, sampler_tmp, plp_tmp;
    Status st = device.alloc_device(work_bytes, &work_tmp);
    if (!st.ok()) return st;
    st = device.alloc_device(decode_bytes, &decode_tmp);
    if (!st.ok()) return st;
    st = device.alloc_device(sampler_bytes, &sampler_tmp);
    if (!st.ok()) return st;
    st = device.alloc_device(plp_bytes, &plp_tmp);
    if (!st.ok()) return st;

    device_          = &device;
    max_rows_        = max_rows;
    max_verify_rows_ = max_verify_rows;
    max_plp_chunk_   = max_plp_chunk;
    work_buf_        = std::move(work_tmp);
    decode_buf_      = std::move(decode_tmp);
    sampler_buf_     = std::move(sampler_tmp);
    plp_buf_         = std::move(plp_tmp);
    clear_tree_topology();
    return Status::Ok();
}

void AttnDispatcher::set_tree_topology(const int8_t parent[16], uint32_t num_rows) {
    tree_active_ = (num_rows >= 2u && num_rows <= 16u && parent != nullptr);
    tree_rows_   = tree_active_ ? num_rows : 0u;
    std::memset(tree_parent_pk_, 0, sizeof(tree_parent_pk_));
    if (tree_active_) {
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t byte_val = static_cast<uint8_t>(parent[i]);
            tree_parent_pk_[i >> 2u] |= (byte_val << ((i & 3u) * 8u));
        }
    }
}

void AttnDispatcher::clear_tree_topology() noexcept {
    tree_active_ = false;
    tree_rows_   = 0u;
    std::memset(tree_parent_pk_, 0, sizeof(tree_parent_pk_));
}

// ============================================================================
// Internal Helpers: hipBLASLt Dense GEMM + LoopBlend
// ============================================================================
bool AttnDispatcher::run_dense_gemm_bf16(HipStream& s,
                                         const DeviceView& x_bf16,
                                         const QuantWeightView& w,
                                         uint32_t row_start,
                                         uint32_t out_rows,
                                         uint32_t in_cols,
                                         const DeviceView& out_bf16,
                                         uint32_t num_rows,
                                         const DeviceView& deq_ws) {
    if (!device_ || !x_bf16.valid() || !w.data.valid() || !out_bf16.valid()) return false;
    DeviceView b_mat{};
    if (w.quant_kind == QuantKind::None) {
        const uint64_t byte_off = static_cast<uint64_t>(row_start) * in_cols * sizeof(uint16_t);
        const uint64_t byte_len = static_cast<uint64_t>(out_rows) * in_cols * sizeof(uint16_t);
        b_mat = w.data.slice(byte_off, byte_len);
    } else {
        const uint64_t need = static_cast<uint64_t>(out_rows) * in_cols * sizeof(uint16_t);
        if (!deq_ws.valid() || deq_ws.size < need) return false;
#ifdef MAGNETO_ENABLE_HIP
        k_attn::hip_launch_dequant_weight_bf16(
            s.native_handle(), k_attn::to_qw_args(w), deq_ws.dev_ptr, row_start, out_rows);
#endif
        b_mat = deq_ws.slice(0ULL, need);
    }
    const Status st = device_->blaslt().gemm_bf16_to_bf16(
        s, x_bf16, b_mat, out_bf16,
        num_rows, out_rows, in_cols,
        /*trans_a=*/false, /*trans_b=*/true,
        1.0f, 0.0f);
    return st.ok();
}

bool AttnDispatcher::run_dense_gemm_f32(HipStream& s,
                                        const DeviceView& x_bf16,
                                        const QuantWeightView& w,
                                        uint32_t out_rows,
                                        uint32_t in_cols,
                                        const DeviceView& out_f32,
                                        uint32_t num_rows,
                                        const DeviceView& deq_ws) {
    if (!device_ || !x_bf16.valid() || !w.data.valid() || !out_f32.valid()) return false;
    DeviceView b_mat{};
    if (w.quant_kind == QuantKind::None) {
        b_mat = w.data;
    } else {
        const uint64_t need = static_cast<uint64_t>(out_rows) * in_cols * sizeof(uint16_t);
        if (!deq_ws.valid() || deq_ws.size < need) return false;
#ifdef MAGNETO_ENABLE_HIP
        k_attn::hip_launch_dequant_weight_bf16(
            s.native_handle(), k_attn::to_qw_args(w), deq_ws.dev_ptr, 0u, out_rows);
#endif
        b_mat = deq_ws.slice(0ULL, need);
    }
    const Status st = device_->blaslt().gemm_bf16_to_f32(
        s, x_bf16, b_mat, out_f32,
        num_rows, out_rows, in_cols,
        /*trans_a=*/false, /*trans_b=*/true,
        1.0f, 0.0f);
    return st.ok();
}

void AttnDispatcher::run_loop_blend(HipStream& s,
                                    const DeviceView& dest_f32,
                                    const DeviceView& msgs_f32,
                                    const QuantWeightView* ctrl_down,
                                    const QuantWeightView* ctrl_gain,
                                    const QuantWeightView* ctrl_forget,
                                    const DeviceView* norm_w,
                                    const DeviceView* out_x,
                                    uint32_t num_rows,
                                    uint32_t S,
                                    uint32_t Sd,
                                    bool exact_rows,
                                    bool pair_already_built,
                                    const DeviceView& pair_ws,
                                    const DeviceView& h_ws,
                                    const DeviceView& gn_ws,
                                    const DeviceView& fg_ws,
                                    const DeviceView& part_ss_ws,
                                    const DeviceView& deq_ws) {
#ifdef MAGNETO_ENABLE_HIP
    void* st = s.native_handle();
    if (num_rows == 0u || S == 0u) return;

    // Build pair [S, T, 2*D] BF16 only if not already fused into AttnResMix!
    if (!pair_already_built) {
        k_attn::hip_launch_loop_blend_pair(
            st, dest_f32.dev_ptr, msgs_f32.dev_ptr, pair_ws.dev_ptr,
            num_rows, kHiddenSize, S, Sd, kSrcEps);
    }

    const bool try_blaslt = (!exact_rows) && (num_rows >= 17u) && (device_ != nullptr) &&
                            gn_ws.valid() && fg_ws.valid();
    if (try_blaslt) {
        const uint64_t pair_stream_bytes = static_cast<uint64_t>(num_rows) * (2ULL * kHiddenSize) * sizeof(uint16_t);
        const uint64_t h_stream_bytes    = static_cast<uint64_t>(num_rows) * kGateRank * sizeof(uint16_t);
        const uint64_t f32_stream_bytes  = static_cast<uint64_t>(num_rows) * kHiddenSize * sizeof(float);

        // Pass 1: Run all S down projections BEFORE writing gn_ws/fg_ws (which alias pair_ws)!
        bool ok_down_all = true;
        for (uint32_t si = 0u; si < S; ++si) {
            if (!out_x[si].valid()) continue;
            const DeviceView pair_s = pair_ws.slice(si * pair_stream_bytes, pair_stream_bytes);
            const DeviceView h_s    = h_ws.slice(si * h_stream_bytes, h_stream_bytes);
            if (!run_dense_gemm_bf16(s, pair_s, ctrl_down[si], 0u, kGateRank, 2u * kHiddenSize,
                                     h_s, num_rows, deq_ws)) {
                ok_down_all = false;
                break;
            }
        }
        // Pass 2: pair_ws is now dead across all streams; run Phase 6 fused BF16-WMMA LoopBlend
        // (eliminating 72 MB/call of F32 gn/fg DRAM roundtrips & 192 launches), with clean fallback!
        if (ok_down_all) {
            constexpr uint64_t kWgBytes    = static_cast<uint64_t>(kHiddenSize) * kGateRank * sizeof(uint16_t);
            const uint64_t     kWgAligned  = align_up(kWgBytes);
            const bool         can_wmma_gf = (kHiddenSize == 2304u) && (kGateRank == 64u) &&
                                             gn_ws.valid() && (gn_ws.size >= f32_stream_bytes);
            for (uint32_t si = 0u; si < S; ++si) {
                if (!out_x[si].valid()) continue;
                const uint32_t   ds     = (Sd == 1u) ? 0u : si;
                const DeviceView dest_s = dest_f32.slice(ds * f32_stream_bytes, f32_stream_bytes);
                const DeviceView msg_s  = msgs_f32.slice(si * f32_stream_bytes, f32_stream_bytes);
                const DeviceView h_s    = h_ws.slice(si * h_stream_bytes, h_stream_bytes);
                const DeviceView nw_s   = norm_w[si].valid() ? norm_w[si] : norm_w[0];

                const bool need_deq_g = (ctrl_gain[si].quant_kind != QuantKind::None);
                const bool need_deq_f = (ctrl_forget[si].quant_kind != QuantKind::None);
                const uint64_t deq_need = (need_deq_g && need_deq_f) ? (2ULL * kWgAligned)
                                        : ((need_deq_g || need_deq_f) ? kWgBytes : 0ULL);
                const bool wmma_ok = can_wmma_gf &&
                                     ctrl_gain[si].data.valid() && ctrl_forget[si].data.valid() &&
                                     (ctrl_gain[si].rows == kHiddenSize) && (ctrl_gain[si].cols == kGateRank) &&
                                     (ctrl_forget[si].rows == kHiddenSize) && (ctrl_forget[si].cols == kGateRank) &&
                                     (deq_need == 0ULL || (deq_ws.valid() && deq_ws.size >= deq_need));
                if (wmma_ok) {
                    const void* wg_ptr = ctrl_gain[si].data.dev_ptr;
                    const void* wf_ptr = ctrl_forget[si].data.dev_ptr;
                    if (need_deq_g) {
                        const DeviceView g_buf = deq_ws.slice(0ULL, kWgBytes);
                        k_attn::hip_launch_dequant_weight_bf16(
                            st, k_attn::to_qw_args(ctrl_gain[si]), g_buf.dev_ptr, 0u, kHiddenSize);
                        wg_ptr = g_buf.dev_ptr;
                    }
                    if (need_deq_f) {
                        const DeviceView f_buf = deq_ws.slice(need_deq_g ? kWgAligned : 0ULL, kWgBytes);
                        k_attn::hip_launch_dequant_weight_bf16(
                            st, k_attn::to_qw_args(ctrl_forget[si]), f_buf.dev_ptr, 0u, kHiddenSize);
                        wf_ptr = f_buf.dev_ptr;
                    }
                    k_attn::hip_launch_loop_blend_gf_wmma_norm(
                        st, dest_s.dev_ptr, msg_s.dev_ptr, h_s.dev_ptr,
                        wg_ptr, wf_ptr, nw_s.dev_ptr, gn_ws.dev_ptr, out_x[si].dev_ptr,
                        num_rows, kHiddenSize, 0u, 1u, kRmsNormEps);
                    continue;
                }

                const bool ok_gn = run_dense_gemm_f32(
                    s, h_s, ctrl_gain[si], kHiddenSize, kGateRank, gn_ws, num_rows, deq_ws);
                const bool ok_fg = ok_gn && run_dense_gemm_f32(
                    s, h_s, ctrl_forget[si], kHiddenSize, kGateRank, fg_ws, num_rows, deq_ws);
                if (ok_fg) {
                    k_attn::hip_launch_loop_blend_apply_f32_gf_norm(
                        st, dest_s.dev_ptr, msg_s.dev_ptr, gn_ws.dev_ptr, fg_ws.dev_ptr,
                        nw_s.dev_ptr, out_x[si].dev_ptr,
                        num_rows, kHiddenSize, 0u, 1u, kRmsNormEps);
                } else {
                    k_attn::hip_launch_loop_blend_gf_norm(
                        st, dest_s.dev_ptr, msg_s.dev_ptr, h_s.dev_ptr,
                        k_attn::to_qw_args(ctrl_gain[si]), k_attn::to_qw_args(ctrl_forget[si]),
                        nw_s.dev_ptr, out_x[si].dev_ptr,
                        num_rows, kHiddenSize, kGateRank, 0u, 1u, kRmsNormEps);
                }
            }
            return;
        }
    }

    // Batched multi-stream SIMT path (decode/verify/exact_rows):
    // 64-CU down_batched -> 128B-coalesced 8-lanes/row gf_blend_batched -> 1-pass deterministic norm_batched!
    // Note: `y_f32` safely aliases `pair_ws` (identical byte size `S * T * 9216`, strictly non-overlapping stages!).
    k_attn::LoopBlendBatchArgs ba{};
    ba.dest_f32    = dest_f32.dev_ptr;
    ba.msgs_f32    = msgs_f32.dev_ptr;
    ba.pair_bf16   = pair_ws.dev_ptr;
    ba.h_bf16      = h_ws.dev_ptr;
    ba.y_f32       = pair_ws.dev_ptr;
    ba.part_ss_f32 = part_ss_ws.dev_ptr;
    ba.num_rows    = num_rows;
    ba.hidden_size = kHiddenSize;
    ba.gate_rank   = kGateRank;
    ba.S           = S;
    ba.Sd          = Sd;
    ba.eps         = kRmsNormEps;
    for (uint32_t si = 0u; si < S && si < 3u; ++si) {
        ba.ctrl_down[si]   = k_attn::to_qw_args(ctrl_down[si]);
        ba.ctrl_gain[si]   = k_attn::to_qw_args(ctrl_gain[si]);
        ba.ctrl_forget[si] = k_attn::to_qw_args(ctrl_forget[si]);
        ba.norm_w[si]      = (norm_w[si].valid() ? norm_w[si] : norm_w[0]).dev_ptr;
        ba.out_x[si]       = out_x[si].dev_ptr;
    }
    k_attn::hip_launch_loop_blend_batched(st, ba);
#else
    (void)s; (void)dest_f32; (void)msgs_f32; (void)ctrl_down; (void)ctrl_gain;
    (void)ctrl_forget; (void)norm_w; (void)out_x; (void)num_rows; (void)S; (void)Sd;
    (void)exact_rows; (void)pair_already_built; (void)pair_ws; (void)h_ws;
    (void)gn_ws; (void)fg_ws; (void)part_ss_ws; (void)deq_ws;
#endif
}

// ============================================================================
// 1. Embedding, RMSNorm, Loop/AttnRes, Short-Conv, Router & Dense Visit Ops
// ============================================================================
void AttnDispatcher::launch_embed_norm(HipStream& s, const EmbedNormDispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.num_tokens == 0u) return;
    k_attn::hip_launch_embed_norm(
        s.native_handle(),
        p.token_ids.dev_ptr, p.embed_w.dev_ptr, p.embed_norm_w.dev_ptr,
        p.out_x0.dev_ptr, p.step_params.dev_ptr,
        p.num_tokens, p.vocab_size, p.hidden_size, p.eps);
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_rmsnorm(HipStream& s, const RmsNormDispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.num_rows == 0u) return;
    k_attn::hip_launch_rmsnorm(
        s.native_handle(),
        p.x_bf16.dev_ptr, p.norm_w.dev_ptr, p.out_bf16.dev_ptr,
        p.num_rows, p.hidden_size, p.eps);
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_loop_msg_pre(HipStream& s, const LoopMsgPreDispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.num_rows == 0u) return;
    k_attn::hip_launch_loop_msg_pre(
        s.native_handle(),
        p.bank0.dev_ptr, p.bank1.dev_ptr, p.loop_msg_q.dev_ptr, p.out_msgs.dev_ptr,
        p.num_rows, kHiddenSize, kSrcEps);
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_in_proj(HipStream& s, const InProjDispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.num_rows == 0u) return;
    void* st = s.native_handle();

    const DeviceView xq = p.x_q;
    const DeviceView xk = p.x_k.valid() ? p.x_k : xq;
    const DeviceView xv = p.x_v.valid() ? p.x_v : xq;

    const bool use_blaslt = (!p.exact_rows) && (p.num_rows >= 17u) && (device_ != nullptr);
    if (use_blaslt) {
        const WorkLayout wl     = compute_work_layout(std::min(p.num_rows, max_rows_));
        const DeviceView deq_ws = (p.scratch_deq.valid() && p.scratch_deq.size >= wl.deq_bf16_bytes)
                                    ? p.scratch_deq
                                    : work_buf_.view(wl.deq_bf16_off, wl.deq_bf16_bytes);

        bool ok = true;
        if (!p.split_sensitive) {
            // Canonical w_unified [8600|8664, 2304] order: q|r|gate|sink|k|v[|k_taps|v_taps]
            ok = ok && run_dense_gemm_bf16(s, xq, p.w_unified,    0u, 3072u, kHiddenSize, p.out_q,    p.num_rows, deq_ws);
            ok = ok && run_dense_gemm_bf16(s, xq, p.w_unified, 3072u,  384u, kHiddenSize, p.out_r,    p.num_rows, deq_ws);
            ok = ok && run_dense_gemm_bf16(s, xq, p.w_unified, 3456u, 3072u, kHiddenSize, p.out_gate, p.num_rows, deq_ws);
            ok = ok && run_dense_gemm_bf16(s, xq, p.w_unified, 6528u,   24u, kHiddenSize, p.out_sink, p.num_rows, deq_ws);
            ok = ok && run_dense_gemm_bf16(s, xk, p.w_unified, 6552u, 1024u, kHiddenSize, p.out_k,    p.num_rows, deq_ws);
            ok = ok && run_dense_gemm_bf16(s, xv, p.w_unified, 7576u, 1024u, kHiddenSize, p.out_v,    p.num_rows, deq_ws);
            if (p.is_full_layer) {
                ok = ok && run_dense_gemm_bf16(s, xk, p.w_unified, 8600u, 32u, kHiddenSize, p.out_k_taps, p.num_rows, deq_ws);
                ok = ok && run_dense_gemm_bf16(s, xv, p.w_unified, 8632u, 32u, kHiddenSize, p.out_v_taps, p.num_rows, deq_ws);
            }
        } else {
            // Tier 2a/2b split: w_main [8192] = q|gate|k|v, plus w_r, w_sink, w_kv_taps
            ok = ok && run_dense_gemm_bf16(s, xq, p.w_main,    0u, 3072u, kHiddenSize, p.out_q,    p.num_rows, deq_ws);
            ok = ok && run_dense_gemm_bf16(s, xq, p.w_main, 3072u, 3072u, kHiddenSize, p.out_gate, p.num_rows, deq_ws);
            ok = ok && run_dense_gemm_bf16(s, xk, p.w_main, 6144u, 1024u, kHiddenSize, p.out_k,    p.num_rows, deq_ws);
            ok = ok && run_dense_gemm_bf16(s, xv, p.w_main, 7168u, 1024u, kHiddenSize, p.out_v,    p.num_rows, deq_ws);
            ok = ok && run_dense_gemm_bf16(s, xq, p.w_r,       0u,  384u, kHiddenSize, p.out_r,    p.num_rows, deq_ws);
            ok = ok && run_dense_gemm_bf16(s, xq, p.w_sink,    0u,   24u, kHiddenSize, p.out_sink, p.num_rows, deq_ws);
            if (p.is_full_layer) {
                ok = ok && run_dense_gemm_bf16(s, xk, p.w_kv_taps,  0u, 32u, kHiddenSize, p.out_k_taps, p.num_rows, deq_ws);
                ok = ok && run_dense_gemm_bf16(s, xv, p.w_kv_taps, 32u, 32u, kHiddenSize, p.out_v_taps, p.num_rows, deq_ws);
            }
        }
        if (ok) return;
    }

    k_attn::hip_launch_in_proj_simt(
        st,
        xq.dev_ptr, xk.dev_ptr, xv.dev_ptr,
        k_attn::to_qw_args(p.w_unified),
        k_attn::to_qw_args(p.w_main),
        k_attn::to_qw_args(p.w_r),
        k_attn::to_qw_args(p.w_sink),
        k_attn::to_qw_args(p.w_kv_taps),
        p.out_q.dev_ptr, p.out_r.dev_ptr, p.out_gate.dev_ptr, p.out_sink.dev_ptr,
        p.out_k.dev_ptr, p.out_v.dev_ptr, p.out_k_taps.dev_ptr, p.out_v_taps.dev_ptr,
        p.num_rows, kHiddenSize, p.is_full_layer, p.split_sensitive);
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_wo_proj(HipStream& s, const WoProjDispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.num_rows == 0u) return;
    void* st = s.native_handle();

    const bool use_blaslt = (!p.exact_rows) && (p.num_rows >= 17u) && (device_ != nullptr);
    if (use_blaslt) {
        const uint32_t   T      = std::min(p.num_rows, max_rows_);
        const WorkLayout wl     = compute_work_layout(T);
        const DeviceView deq_ws = (p.scratch_deq.valid() && p.scratch_deq.size >= wl.deq_bf16_bytes)
                                    ? p.scratch_deq
                                    : work_buf_.view(wl.deq_bf16_off, wl.deq_bf16_bytes);

        DeviceView x_in = p.attn_out;
        if (p.fuse_gate && p.gate.valid()) {
            const uint64_t gbytes = static_cast<uint64_t>(p.num_rows) * kQDim * sizeof(uint16_t);
            if (gbytes <= wl.tmp_x_bytes) {
                DeviceView gated_ws = work_buf_.view(wl.tmp_x_off, gbytes);
                k_attn::hip_launch_apply_sigmoid_gate_bf16(
                    st, p.attn_out.dev_ptr, p.gate.dev_ptr, gated_ws.dev_ptr,
                    static_cast<uint64_t>(p.num_rows) * kQDim);
                x_in = gated_ws;
            }
        }
        if (!p.fuse_gate || x_in.dev_ptr != p.attn_out.dev_ptr) {
            if (run_dense_gemm_bf16(s, x_in, p.w_o, 0u, kHiddenSize, kQDim, p.out_proj, p.num_rows, deq_ws)) {
                return;
            }
        }
    }

    k_attn::hip_launch_wo_proj_simt(
        st,
        p.attn_out.dev_ptr, p.gate.dev_ptr,
        k_attn::to_qw_args(p.w_o), p.out_proj.dev_ptr,
        p.num_rows, kHiddenSize, kQDim, p.fuse_gate);
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_sconv_static_batch(HipStream& s, const SconvStaticBatchArgs& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.batch_size == 0u || p.channels == 0u) return;
    const uint32_t B = std::min(p.batch_size, kMaxDecodeRows);
    if (!p.slots_dev.valid() && p.slots_host == nullptr) return;

    k_attn::SconvBatchLaunchArgs a{};
    a.x_bf16                   = p.x_bf16.dev_ptr;
    a.w_bf16                   = p.sconv_w.dev_ptr;
    a.out_bf16                 = p.out_bf16.dev_ptr;
    a.attn_out_bf16            = p.attn_out_bf16.dev_ptr;
    a.blocks_bf16              = p.blocks_bf16.dev_ptr;
    a.partial_bf16             = p.partial_bf16.dev_ptr;
    a.slots_dev                = p.slots_dev.dev_ptr;
    a.batch_size               = B;
    a.rows_per_slot            = std::clamp(p.rows_per_slot, 1u, 16u);
    a.C                        = p.channels;
    a.Rr                       = (p.ring_rows > 0u) ? p.ring_rows : kSConvRingRows;
    a.num_blocks               = p.num_blocks;
    a.blocks_slot_stride_elems = p.blocks_slot_stride_elems;
    a.cscale                   = (p.cscale > 0.0f) ? p.cscale : kSConvInvSqrt5;
    a.open_verify              = p.open_verify;
    a.flags                    = (p.write_ring ? 1u : 0u) |
                                 (p.update_residual ? (p.is_block_first ? 4u : 8u) : 0u) |
                                 (p.use_mlp_ring ? 16u : 0u);
    if (!p.slots_dev.valid()) {
        for (uint32_t b = 0u; b < B; ++b) {
            a.inline_slots[b].ring_ptr = p.use_mlp_ring ? p.slots_host[b].mlp_conv_ring_ptr
                                                        : p.slots_host[b].attn_conv_ring_ptr;
            a.inline_slots[b].pos      = p.slots_host[b].pos;
            a.inline_slots[b].pad      = 0u;
        }
    }
    k_attn::hip_launch_sconv_static_batch(s.native_handle(), a);
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_mix_route_fused(HipStream& s, const MixRouteFusedDispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.num_rows == 0u) return;
    void* st = s.native_handle();
    const uint32_t T = p.num_rows;

    // 1+2. Attention output static K=4 short-conv + MLP AttnResMix (+ optional fused LoopBlend Pair RMSNorm)
    const bool in_kernel_ring = (T <= kRingMargin);
    k_attn::SconvTreeParent tp{};
    if (tree_active_ && T == tree_rows_) {
        tp.active = true;
        for (uint32_t i = 0u; i < 4u; ++i) tp.pk[i] = tree_parent_pk_[i];
    }
    const WorkLayout wl         = compute_work_layout(std::min(T, max_rows_));
    const uint32_t   base_flags = p.is_block_first ? 4u : 1u; // bit2=is_block_first, bit0=has_addend (unrounded F32)

    if (p.num_blocks <= 4u) {
        // Phase 6 Zero-`global_inv` 1-WG-per-Row Vertical Fusion A: sconv + attnres (+ norm or pair) in 1 launch!
        k_attn::SconvAttnResLaunchArgs fa{};
        fa.sconv_x     = p.attn_proj.dev_ptr;
        fa.sconv_w     = p.attn_sconv_w.dev_ptr;
        fa.sconv_ring  = p.attn_conv_ring.dev_ptr;
        fa.sconv_out   = p.out_attn_conv.dev_ptr;
        fa.step_params = p.step_params.dev_ptr;
        fa.tree_parent = tp;
        fa.Rr          = kSConvRingRows;
        fa.pos0        = p.pos0;
        fa.sconv_flags = in_kernel_ring ? 1u : 0u;
        fa.cscale      = kSConvInvSqrt5;
        fa.blocks      = p.blocks.dev_ptr;
        fa.partial     = p.partial.dev_ptr;
        fa.queries     = p.mlp_query.dev_ptr;
        fa.num_rows    = T;
        fa.hidden_size = kHiddenSize;
        fa.num_blocks  = p.num_blocks;
        fa.Q           = 1u;
        fa.eps         = kRmsNormEps;
        fa.src_eps     = kSrcEps;

        if (!p.looped_pass) {
            fa.norm_w0   = p.mlp_norm_w.dev_ptr;
            fa.out_x0    = p.out_mlp_in.dev_ptr;
            fa.mix_flags = base_flags | 2u; // bit1 = has_norm
            k_attn::hip_launch_sconv_attnres_mix(st, fa);
            if (!in_kernel_ring && p.attn_conv_ring.valid()) {
                k_attn::hip_launch_sconv_ring_write(
                    st, p.attn_proj.dev_ptr, p.attn_conv_ring.dev_ptr,
                    p.step_params.dev_ptr, T, kHiddenSize, kSConvRingRows, p.pos0);
            }
        } else {
            const DeviceView dest_ws    = work_buf_.view(wl.dest_f32_off, static_cast<uint64_t>(T) * kHiddenSize * sizeof(float));
            const DeviceView pair_ws    = work_buf_.view(wl.phase_off, wl.pair_bytes);
            const DeviceView h_ws       = work_buf_.view(wl.h_bf16_off, wl.h_bf16_bytes);
            const DeviceView gn_ws      = work_buf_.view(wl.phase_off, wl.gn_bytes);
            const DeviceView fg_ws      = work_buf_.view(wl.phase_off + align_up(wl.gn_bytes), wl.fg_bytes);
            const DeviceView part_ss_ws = work_buf_.view(wl.part_ss_off, wl.part_ss_bytes);
            const DeviceView deq_ws     = work_buf_.view(wl.deq_bf16_off, wl.deq_bf16_bytes);

            fa.msgs_f32      = p.msg_mlp.dev_ptr;
            fa.out_f32       = dest_ws.dev_ptr;
            fa.out_pair_bf16 = pair_ws.dev_ptr;
            fa.S_pair        = 1u;
            fa.mix_flags     = base_flags;
            k_attn::hip_launch_sconv_attnres_mix(st, fa);
            if (!in_kernel_ring && p.attn_conv_ring.valid()) {
                k_attn::hip_launch_sconv_ring_write(
                    st, p.attn_proj.dev_ptr, p.attn_conv_ring.dev_ptr,
                    p.step_params.dev_ptr, T, kHiddenSize, kSConvRingRows, p.pos0);
            }

            run_loop_blend(s, dest_ws, p.msg_mlp,
                           &p.ctrl_down, &p.ctrl_gain, &p.ctrl_forget,
                           &p.mlp_norm_w, &p.out_mlp_in,
                           T, /*S=*/1u, /*Sd=*/1u, p.exact_rows, /*pair_already_built=*/true,
                           pair_ws, h_ws, gn_ws, fg_ws, part_ss_ws, deq_ws);
        }
    } else {
        k_attn::hip_launch_sconv_static(
            st,
            p.attn_proj.dev_ptr, p.attn_sconv_w.dev_ptr, p.attn_conv_ring.dev_ptr,
            p.out_attn_conv.dev_ptr,
            nullptr, nullptr, nullptr,
            p.step_params.dev_ptr,
            T, kHiddenSize, kSConvRingRows, p.pos0, 0u,
            in_kernel_ring ? 1u : 0u, kSConvInvSqrt5,
            tp.active ? &tp : nullptr);
        if (!in_kernel_ring && p.attn_conv_ring.valid()) {
            k_attn::hip_launch_sconv_ring_write(
                st, p.attn_proj.dev_ptr, p.attn_conv_ring.dev_ptr,
                p.step_params.dev_ptr, T, kHiddenSize, kSConvRingRows, p.pos0);
        }

        if (!p.looped_pass) {
            k_attn::hip_launch_attnres_mix(
                st,
                p.blocks.dev_ptr, p.partial.dev_ptr, p.out_attn_conv.dev_ptr,
                p.mlp_query.dev_ptr,
                p.mlp_norm_w.dev_ptr, nullptr, nullptr,
                p.out_mlp_in.dev_ptr, nullptr, nullptr,
                nullptr, nullptr,
                T, kHiddenSize, p.num_blocks, 1u,
                base_flags | 2u, // bit1 = has_norm
                kRmsNormEps, kSrcEps);
        } else {
            const DeviceView dest_ws    = work_buf_.view(wl.dest_f32_off, static_cast<uint64_t>(T) * kHiddenSize * sizeof(float));
            const DeviceView pair_ws    = work_buf_.view(wl.phase_off, wl.pair_bytes);
            const DeviceView h_ws       = work_buf_.view(wl.h_bf16_off, wl.h_bf16_bytes);
            const DeviceView gn_ws      = work_buf_.view(wl.phase_off, wl.gn_bytes);
            const DeviceView fg_ws      = work_buf_.view(wl.phase_off + align_up(wl.gn_bytes), wl.fg_bytes);
            const DeviceView part_ss_ws = work_buf_.view(wl.part_ss_off, wl.part_ss_bytes);
            const DeviceView deq_ws     = work_buf_.view(wl.deq_bf16_off, wl.deq_bf16_bytes);

            k_attn::hip_launch_attnres_mix_pair(
                st,
                p.blocks.dev_ptr, p.partial.dev_ptr, p.out_attn_conv.dev_ptr,
                p.mlp_query.dev_ptr, p.msg_mlp.dev_ptr,
                dest_ws.dev_ptr, pair_ws.dev_ptr, nullptr,
                T, kHiddenSize, p.num_blocks, /*Q=*/1u, /*S_pair=*/1u,
                base_flags, kSrcEps);

            run_loop_blend(s, dest_ws, p.msg_mlp,
                           &p.ctrl_down, &p.ctrl_gain, &p.ctrl_forget,
                           &p.mlp_norm_w, &p.out_mlp_in,
                           T, /*S=*/1u, /*Sd=*/1u, p.exact_rows, /*pair_already_built=*/true,
                           pair_ws, h_ws, gn_ws, fg_ws, part_ss_ws, deq_ws);
        }
    }

    // 3. MoE Router Top-8: use lossless hipBLASLt BF16->F32 GEMM + fast Top-8 select for prefill (T >= 32, !exact_rows)
    bool routed_via_blaslt = false;
    if (!p.exact_rows && T >= 32u && device_ != nullptr && work_buf_.valid() && T <= max_rows_ &&
        p.out_mlp_in.valid() && p.router_w.valid()) {
        const uint64_t   logits_bytes = static_cast<uint64_t>(T) * kNumExperts * sizeof(float);
        const DeviceView logits_view  = work_buf_.view(wl.router_logits_off, logits_bytes);
        const Status st_gemm = device_->blaslt().gemm_bf16_to_f32(
            s, p.out_mlp_in, p.router_w, logits_view,
            T, kNumExperts, kHiddenSize,
            /*trans_a=*/false, /*trans_b=*/true,
            1.0f, 0.0f);
        if (st_gemm.ok()) {
            k_attn::hip_launch_router_select_only(
                st,
                logits_view.dev_ptr, p.router_bias.dev_ptr,
                p.out_expert_ids.dev_ptr, p.out_expert_wts.dev_ptr,
                T, kNumExperts, kTopKExperts, kRouteScale);
            routed_via_blaslt = true;
        }
    }
    if (!routed_via_blaslt) {
        void* router_logits_ptr = (work_buf_.valid() && T <= max_rows_)
                                    ? work_buf_.view(wl.router_logits_off, wl.router_logits_bytes).dev_ptr
                                    : nullptr;
        k_attn::hip_launch_router_top8_fast(
            st,
            p.out_mlp_in.dev_ptr, p.router_w.dev_ptr, p.router_bias.dev_ptr,
            router_logits_ptr,
            p.out_expert_ids.dev_ptr, p.out_expert_wts.dev_ptr,
            nullptr, nullptr,
            T, kHiddenSize, kNumExperts, kTopKExperts, kRouteScale);
    }
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_conv_next_mix_fused(HipStream& s, const ConvNextMixFusedDispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.num_rows == 0u) return;
    void* st = s.native_handle();
    const uint32_t T = p.num_rows;

    // 1+2. MLP static K=4 short-conv + residual update + Next-visit AttnResMix (+ tap + norm/mirror or pair)
    const bool     in_kernel_ring = (T <= kRingMargin);
    const uint32_t res_flag       = p.is_block_first ? 4u : 8u; // bit2=res_first, bit3=res_non_first
    k_attn::SconvTreeParent tp{};
    if (tree_active_ && T == tree_rows_) {
        tp.active = true;
        for (uint32_t i = 0u; i < 4u; ++i) tp.pk[i] = tree_parent_pk_[i];
    }

    const uint32_t next_blocks = p.num_blocks + (p.is_block_first ? 1u : 0u);
    if (p.next_attn_q.valid() && next_blocks <= 4u) {
        // Phase 6 Zero-`global_inv` 1-WG-per-Row Vertical Fusion A:
        // Fuses MLP sconv + residual update + next-visit AttnResMix (+ Q=1 KV mirror or Pair) in ONE launch!
        const uint32_t Q        = (!p.is_final_visit && p.next_is_full) ? 3u : 1u;
        const uint32_t tap_flag = (p.export_tap && p.out_tap.valid()) ? 16u : 0u;

        k_attn::SconvAttnResLaunchArgs fa{};
        fa.sconv_x     = p.moe_out.dev_ptr;
        fa.sconv_w     = p.mlp_sconv_w.dev_ptr;
        fa.sconv_ring  = p.mlp_conv_ring.dev_ptr;
        fa.sconv_out   = nullptr;
        fa.attn_out    = p.attn_out.dev_ptr;
        fa.step_params = p.step_params.dev_ptr;
        fa.tree_parent = tp;
        fa.Rr          = kSConvRingRows;
        fa.pos0        = p.pos0;
        fa.sconv_flags = (in_kernel_ring ? 1u : 0u) | res_flag;
        fa.cscale      = kSConvInvSqrt5;
        fa.blocks      = p.blocks.dev_ptr;
        fa.partial     = p.partial.dev_ptr;
        fa.queries     = p.next_attn_q.dev_ptr;
        fa.out_tap     = p.out_tap.dev_ptr;
        fa.num_rows    = T;
        fa.hidden_size = kHiddenSize;
        fa.num_blocks  = p.num_blocks;
        fa.Q           = Q;
        fa.eps         = kRmsNormEps;
        fa.src_eps     = kSrcEps;

        if (!p.next_is_looped || p.is_final_visit) {
            const uint32_t mirror_flag = (Q == 1u && !p.is_final_visit) ? 32u : 0u;
            fa.norm_w0   = p.next_norm_w[0].dev_ptr;
            fa.norm_w1   = p.next_norm_w[1].dev_ptr;
            fa.norm_w2   = p.next_norm_w[2].dev_ptr;
            fa.out_x0    = p.out_x_q.dev_ptr;
            fa.out_x1    = p.out_x_k.dev_ptr;
            fa.out_x2    = p.out_x_v.dev_ptr;
            fa.mix_flags = 2u | tap_flag | mirror_flag;
            k_attn::hip_launch_sconv_attnres_mix(st, fa);
            if (!in_kernel_ring && p.mlp_conv_ring.valid()) {
                k_attn::hip_launch_sconv_ring_write(
                    st, p.moe_out.dev_ptr, p.mlp_conv_ring.dev_ptr,
                    p.step_params.dev_ptr, T, kHiddenSize, kSConvRingRows, p.pos0);
            }
        } else {
            const WorkLayout wl         = compute_work_layout(std::min(T, max_rows_));
            const DeviceView dest_ws    = work_buf_.view(wl.dest_f32_off, static_cast<uint64_t>(Q) * T * kHiddenSize * sizeof(float));
            const DeviceView pair_ws    = work_buf_.view(wl.phase_off, wl.pair_bytes);
            const DeviceView h_ws       = work_buf_.view(wl.h_bf16_off, wl.h_bf16_bytes);
            const DeviceView gn_ws      = work_buf_.view(wl.phase_off, wl.gn_bytes);
            const DeviceView fg_ws      = work_buf_.view(wl.phase_off + align_up(wl.gn_bytes), wl.fg_bytes);
            const DeviceView part_ss_ws = work_buf_.view(wl.part_ss_off, wl.part_ss_bytes);
            const DeviceView deq_ws     = work_buf_.view(wl.deq_bf16_off, wl.deq_bf16_bytes);

            fa.msgs_f32      = p.next_msgs_qkv.dev_ptr;
            fa.out_f32       = dest_ws.dev_ptr;
            fa.out_pair_bf16 = pair_ws.dev_ptr;
            fa.S_pair        = 3u;
            fa.mix_flags     = tap_flag;
            k_attn::hip_launch_sconv_attnres_mix(st, fa);
            if (!in_kernel_ring && p.mlp_conv_ring.valid()) {
                k_attn::hip_launch_sconv_ring_write(
                    st, p.moe_out.dev_ptr, p.mlp_conv_ring.dev_ptr,
                    p.step_params.dev_ptr, T, kHiddenSize, kSConvRingRows, p.pos0);
            }

            const DeviceView outs[3] = {p.out_x_q, p.out_x_k, p.out_x_v};
            run_loop_blend(s, dest_ws, p.next_msgs_qkv,
                           p.ctrl_down, p.ctrl_gain, p.ctrl_forget,
                           p.next_norm_w, outs,
                           T, /*S=*/3u, /*Sd=*/Q, p.exact_rows, /*pair_already_built=*/true,
                           pair_ws, h_ws, gn_ws, fg_ws, part_ss_ws, deq_ws);
        }
        return;
    }

    k_attn::hip_launch_sconv_static(
        st,
        p.moe_out.dev_ptr, p.mlp_sconv_w.dev_ptr, p.mlp_conv_ring.dev_ptr,
        nullptr,
        p.attn_out.dev_ptr, p.blocks.dev_ptr, p.partial.dev_ptr,
        p.step_params.dev_ptr,
        T, kHiddenSize, kSConvRingRows, p.pos0, p.num_blocks,
        (in_kernel_ring ? 1u : 0u) | res_flag, kSConvInvSqrt5,
        tp.active ? &tp : nullptr);
    if (!in_kernel_ring && p.mlp_conv_ring.valid()) {
        k_attn::hip_launch_sconv_ring_write(
            st, p.moe_out.dev_ptr, p.mlp_conv_ring.dev_ptr,
            p.step_params.dev_ptr, T, kHiddenSize, kSConvRingRows, p.pos0);
    }

    if (!p.next_attn_q.valid()) return;

    // 2. Fallback Next-visit AttnResMix for next_blocks > 4
    const uint32_t Q        = (!p.is_final_visit && p.next_is_full) ? 3u : 1u;
    const uint32_t tap_flag = (p.export_tap && p.out_tap.valid()) ? 16u : 0u;

    if (!p.next_is_looped || p.is_final_visit) {
        k_attn::hip_launch_attnres_mix(
            st,
            p.blocks.dev_ptr, p.partial.dev_ptr, nullptr,
            p.next_attn_q.dev_ptr,
            p.next_norm_w[0].dev_ptr, p.next_norm_w[1].dev_ptr, p.next_norm_w[2].dev_ptr,
            p.out_x_q.dev_ptr, p.out_x_k.dev_ptr, p.out_x_v.dev_ptr,
            nullptr, p.out_tap.dev_ptr,
            T, kHiddenSize, next_blocks, Q,
            2u | tap_flag, // bit1 = has_norm
            kRmsNormEps, kSrcEps);

        // If Q == 1 and caller supplied distinct out_x_k / out_x_v buffers, mirror out_x_q cleanly.
        if (Q == 1u && !p.is_final_visit) {
            const uint64_t n_elems = static_cast<uint64_t>(T) * kHiddenSize;
            if (p.out_x_k.valid() && p.out_x_k.dev_ptr != p.out_x_q.dev_ptr) {
                k_attn::hip_launch_copy_bf16(st, p.out_x_q.dev_ptr, p.out_x_k.dev_ptr, n_elems);
            }
            if (p.out_x_v.valid() && p.out_x_v.dev_ptr != p.out_x_q.dev_ptr) {
                k_attn::hip_launch_copy_bf16(st, p.out_x_q.dev_ptr, p.out_x_v.dev_ptr, n_elems);
            }
        }
    } else {
        const WorkLayout wl         = compute_work_layout(std::min(T, max_rows_));
        const DeviceView dest_ws    = work_buf_.view(wl.dest_f32_off, static_cast<uint64_t>(Q) * T * kHiddenSize * sizeof(float));
        const DeviceView pair_ws    = work_buf_.view(wl.phase_off, wl.pair_bytes);
        const DeviceView h_ws       = work_buf_.view(wl.h_bf16_off, wl.h_bf16_bytes);
        const DeviceView gn_ws      = work_buf_.view(wl.phase_off, wl.gn_bytes);
        const DeviceView fg_ws      = work_buf_.view(wl.phase_off + align_up(wl.gn_bytes), wl.fg_bytes);
        const DeviceView part_ss_ws = work_buf_.view(wl.part_ss_off, wl.part_ss_bytes);
        const DeviceView deq_ws     = work_buf_.view(wl.deq_bf16_off, wl.deq_bf16_bytes);

        k_attn::hip_launch_attnres_mix_pair(
            st,
            p.blocks.dev_ptr, p.partial.dev_ptr, nullptr,
            p.next_attn_q.dev_ptr, p.next_msgs_qkv.dev_ptr,
            dest_ws.dev_ptr, pair_ws.dev_ptr, p.out_tap.dev_ptr,
            T, kHiddenSize, next_blocks, Q, /*S_pair=*/3u,
            tap_flag, kSrcEps);

        const DeviceView outs[3] = {p.out_x_q, p.out_x_k, p.out_x_v};
        run_loop_blend(s, dest_ws, p.next_msgs_qkv,
                       p.ctrl_down, p.ctrl_gain, p.ctrl_forget,
                       p.next_norm_w, outs,
                       T, /*S=*/3u, /*Sd=*/Q, p.exact_rows, /*pair_already_built=*/true,
                       pair_ws, h_ws, gn_ws, fg_ws, part_ss_ws, deq_ws);
    }
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_visit_prep_inproj(HipStream& s, const VisitPrepInProjDispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    const uint32_t T = p.in_proj.num_rows;
    if (T == 0u) return;
    void* st = s.native_handle();

    const WorkLayout wl       = compute_work_layout(std::min(T, max_rows_));
    const uint64_t   x_bytes  = static_cast<uint64_t>(T) * kHiddenSize * sizeof(uint16_t);
    const uint32_t   Q        = (!p.is_layer0 && p.in_proj.is_full_layer) ? 3u : 1u;
    const bool       need_3x  = p.in_proj.is_full_layer || p.looped_pass;
    const uint32_t   tap_flag = (p.export_tap && p.out_tap.valid()) ? 16u : 0u;

    // Resolve intermediate x_q, x_k, x_v buffers (use caller's if provided, else work_buf_.tmp_x).
    DeviceView xq = p.in_proj.x_q.valid() ? p.in_proj.x_q : work_buf_.view(wl.tmp_x_off, x_bytes);
    DeviceView xk = p.in_proj.x_k.valid()
                      ? p.in_proj.x_k
                      : (need_3x ? work_buf_.view(wl.tmp_x_off + x_bytes, x_bytes) : xq);
    DeviceView xv = p.in_proj.x_v.valid()
                      ? p.in_proj.x_v
                      : (need_3x ? work_buf_.view(wl.tmp_x_off + 2ULL * x_bytes, x_bytes) : xq);

    if (p.is_layer0) {
        k_attn::hip_launch_attnres_mix(
            st,
            nullptr, p.partial.dev_ptr, nullptr,
            nullptr,
            p.norm_w[0].dev_ptr, nullptr, nullptr,
            xq.dev_ptr, nullptr, nullptr,
            nullptr, p.out_tap.dev_ptr,
            T, kHiddenSize, 0u, 1u,
            2u | 8u | tap_flag, // bit1=has_norm, bit3=is_layer0
            kRmsNormEps, kSrcEps);
        xk = xq;
        xv = xq;
    } else if (!p.looped_pass) {
        k_attn::hip_launch_attnres_mix(
            st,
            p.blocks.dev_ptr, p.partial.dev_ptr, nullptr,
            p.attn_q.dev_ptr,
            p.norm_w[0].dev_ptr, p.norm_w[1].dev_ptr, p.norm_w[2].dev_ptr,
            xq.dev_ptr, (Q > 1u ? xk.dev_ptr : nullptr), (Q > 2u ? xv.dev_ptr : nullptr),
            nullptr, p.out_tap.dev_ptr,
            T, kHiddenSize, p.num_blocks, Q,
            2u | tap_flag,
            kRmsNormEps, kSrcEps);
        if (Q == 1u) {
            xk = xq;
            xv = xq;
        }
    } else {
        const DeviceView dest_ws    = work_buf_.view(wl.dest_f32_off, static_cast<uint64_t>(Q) * T * kHiddenSize * sizeof(float));
        const DeviceView pair_ws    = work_buf_.view(wl.phase_off, wl.pair_bytes);
        const DeviceView h_ws       = work_buf_.view(wl.h_bf16_off, wl.h_bf16_bytes);
        const DeviceView gn_ws      = work_buf_.view(wl.phase_off, wl.gn_bytes);
        const DeviceView fg_ws      = work_buf_.view(wl.phase_off + align_up(wl.gn_bytes), wl.fg_bytes);
        const DeviceView part_ss_ws = work_buf_.view(wl.part_ss_off, wl.part_ss_bytes);
        const DeviceView deq_ws     = work_buf_.view(wl.deq_bf16_off, wl.deq_bf16_bytes);

        k_attn::hip_launch_attnres_mix_pair(
            st,
            p.blocks.dev_ptr, p.partial.dev_ptr, nullptr,
            p.attn_q.dev_ptr, p.msgs_qkv.dev_ptr,
            dest_ws.dev_ptr, pair_ws.dev_ptr, p.out_tap.dev_ptr,
            T, kHiddenSize, p.num_blocks, Q, /*S_pair=*/3u,
            tap_flag, kSrcEps);

        const DeviceView outs[3] = {xq, xk, xv};
        run_loop_blend(s, dest_ws, p.msgs_qkv,
                       p.ctrl_down, p.ctrl_gain, p.ctrl_forget,
                       p.norm_w, outs,
                       T, /*S=*/3u, /*Sd=*/Q, p.in_proj.exact_rows, /*pair_already_built=*/true,
                       pair_ws, h_ws, gn_ws, fg_ws, part_ss_ws, deq_ws);
    }

    InProjDispatch ip = p.in_proj;
    ip.x_q = xq;
    ip.x_k = xk;
    ip.x_v = xv;
    launch_in_proj(s, ip);
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_wo_postnorm_route(HipStream& s, const WoPostNormRouteDispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    const uint32_t T = p.wo.num_rows;
    if (T == 0u) return;
    void* st = s.native_handle();

    // 1. Wo projection (+ optional fused sigmoid output gate)
    const WorkLayout wl       = compute_work_layout(std::min(T, max_rows_));
    const uint64_t   wo_bytes = static_cast<uint64_t>(T) * kHiddenSize * sizeof(uint16_t);
    WoProjDispatch   wo_cmd   = p.wo;
    if (!wo_cmd.out_proj.valid()) {
        // Place temporary wo output in tmp_x_off when looped & !fuse_gate so it NEVER aliases dest_f32_off
        // during Phase 6 Fusion A (when fuse_gate is set, keep dest_f32_off and guard Fusion A below).
        const uint64_t wo_off = (p.looped_pass && !p.wo.fuse_gate) ? wl.tmp_x_off : wl.dest_f32_off;
        wo_cmd.out_proj = work_buf_.view(wo_off, wo_bytes);
    }
    launch_wo_proj(s, wo_cmd);

    // 2+3. Attention short-conv + MLP AttnResMix (+ optional fused LoopBlend Pair RMSNorm) -> out_mlp_in
    const bool in_kernel_ring = (T <= kRingMargin);
    k_attn::SconvTreeParent tp{};
    if (tree_active_ && T == tree_rows_) {
        tp.active = true;
        for (uint32_t i = 0u; i < 4u; ++i) tp.pk[i] = tree_parent_pk_[i];
    }
    const uint32_t   base_flags = p.is_block_first ? 4u : 1u;
    const DeviceView dest_ws    = work_buf_.view(wl.dest_f32_off, static_cast<uint64_t>(T) * kHiddenSize * sizeof(float));
    const bool       can_fuse   = (p.num_blocks <= 4u) &&
                                  (!p.looped_pass || wo_cmd.out_proj.dev_ptr != dest_ws.dev_ptr);

    if (can_fuse) {
        // Phase 6 Zero-`global_inv` 1-WG-per-Row Vertical Fusion A (all 48 visits, 0-bit-diff!)
        k_attn::SconvAttnResLaunchArgs fa{};
        fa.sconv_x     = wo_cmd.out_proj.dev_ptr;
        fa.sconv_w     = p.attn_sconv_w.dev_ptr;
        fa.sconv_ring  = p.attn_conv_ring.dev_ptr;
        fa.sconv_out   = p.out_attn_conv.dev_ptr;
        fa.step_params = p.step_params.dev_ptr;
        fa.tree_parent = tp;
        fa.Rr          = kSConvRingRows;
        fa.pos0        = p.pos0;
        fa.sconv_flags = in_kernel_ring ? 1u : 0u;
        fa.cscale      = kSConvInvSqrt5;
        fa.blocks      = p.blocks.dev_ptr;
        fa.partial     = p.partial.dev_ptr;
        fa.queries     = p.mlp_query.dev_ptr;
        fa.num_rows    = T;
        fa.hidden_size = kHiddenSize;
        fa.num_blocks  = p.num_blocks;
        fa.Q           = 1u;
        fa.eps         = kRmsNormEps;
        fa.src_eps     = kSrcEps;

        if (!p.looped_pass) {
            fa.norm_w0   = p.mlp_norm_w.dev_ptr;
            fa.out_x0    = p.out_mlp_in.dev_ptr;
            fa.mix_flags = base_flags | 2u;
            k_attn::hip_launch_sconv_attnres_mix(st, fa);
            if (!in_kernel_ring && p.attn_conv_ring.valid()) {
                k_attn::hip_launch_sconv_ring_write(
                    st, wo_cmd.out_proj.dev_ptr, p.attn_conv_ring.dev_ptr,
                    p.step_params.dev_ptr, T, kHiddenSize, kSConvRingRows, p.pos0);
            }
        } else {
            const DeviceView pair_ws    = work_buf_.view(wl.phase_off, wl.pair_bytes);
            const DeviceView h_ws       = work_buf_.view(wl.h_bf16_off, wl.h_bf16_bytes);
            const DeviceView gn_ws      = work_buf_.view(wl.phase_off, wl.gn_bytes);
            const DeviceView fg_ws      = work_buf_.view(wl.phase_off + align_up(wl.gn_bytes), wl.fg_bytes);
            const DeviceView part_ss_ws = work_buf_.view(wl.part_ss_off, wl.part_ss_bytes);
            const DeviceView deq_ws     = work_buf_.view(wl.deq_bf16_off, wl.deq_bf16_bytes);

            fa.msgs_f32      = p.msg_mlp.dev_ptr;
            fa.out_f32       = dest_ws.dev_ptr;
            fa.out_pair_bf16 = pair_ws.dev_ptr;
            fa.S_pair        = 1u;
            fa.mix_flags     = base_flags;
            k_attn::hip_launch_sconv_attnres_mix(st, fa);
            if (!in_kernel_ring && p.attn_conv_ring.valid()) {
                k_attn::hip_launch_sconv_ring_write(
                    st, wo_cmd.out_proj.dev_ptr, p.attn_conv_ring.dev_ptr,
                    p.step_params.dev_ptr, T, kHiddenSize, kSConvRingRows, p.pos0);
            }

            run_loop_blend(s, dest_ws, p.msg_mlp,
                           &p.ctrl_down, &p.ctrl_gain, &p.ctrl_forget,
                           &p.mlp_norm_w, &p.out_mlp_in,
                           T, /*S=*/1u, /*Sd=*/1u, p.wo.exact_rows, /*pair_already_built=*/true,
                           pair_ws, h_ws, gn_ws, fg_ws, part_ss_ws, deq_ws);
        }
    } else {
        k_attn::hip_launch_sconv_static(
            st,
            wo_cmd.out_proj.dev_ptr, p.attn_sconv_w.dev_ptr, p.attn_conv_ring.dev_ptr,
            p.out_attn_conv.dev_ptr,
            nullptr, nullptr, nullptr,
            p.step_params.dev_ptr,
            T, kHiddenSize, kSConvRingRows, p.pos0, 0u,
            in_kernel_ring ? 1u : 0u, kSConvInvSqrt5,
            tp.active ? &tp : nullptr);
        if (!in_kernel_ring && p.attn_conv_ring.valid()) {
            k_attn::hip_launch_sconv_ring_write(
                st, wo_cmd.out_proj.dev_ptr, p.attn_conv_ring.dev_ptr,
                p.step_params.dev_ptr, T, kHiddenSize, kSConvRingRows, p.pos0);
        }

        if (!p.looped_pass) {
            k_attn::hip_launch_attnres_mix(
                st,
                p.blocks.dev_ptr, p.partial.dev_ptr, p.out_attn_conv.dev_ptr,
                p.mlp_query.dev_ptr,
                p.mlp_norm_w.dev_ptr, nullptr, nullptr,
                p.out_mlp_in.dev_ptr, nullptr, nullptr,
                nullptr, nullptr,
                T, kHiddenSize, p.num_blocks, 1u,
                base_flags | 2u,
                kRmsNormEps, kSrcEps);
        } else {
            const DeviceView pair_ws    = work_buf_.view(wl.phase_off, wl.pair_bytes);
            const DeviceView h_ws       = work_buf_.view(wl.h_bf16_off, wl.h_bf16_bytes);
            const DeviceView gn_ws      = work_buf_.view(wl.phase_off, wl.gn_bytes);
            const DeviceView fg_ws      = work_buf_.view(wl.phase_off + align_up(wl.gn_bytes), wl.fg_bytes);
            const DeviceView part_ss_ws = work_buf_.view(wl.part_ss_off, wl.part_ss_bytes);
            const DeviceView deq_ws     = work_buf_.view(wl.deq_bf16_off, wl.deq_bf16_bytes);

            k_attn::hip_launch_attnres_mix_pair(
                st,
                p.blocks.dev_ptr, p.partial.dev_ptr, p.out_attn_conv.dev_ptr,
                p.mlp_query.dev_ptr, p.msg_mlp.dev_ptr,
                dest_ws.dev_ptr, pair_ws.dev_ptr, nullptr,
                T, kHiddenSize, p.num_blocks, /*Q=*/1u, /*S_pair=*/1u,
                base_flags, kSrcEps);

            run_loop_blend(s, dest_ws, p.msg_mlp,
                           &p.ctrl_down, &p.ctrl_gain, &p.ctrl_forget,
                           &p.mlp_norm_w, &p.out_mlp_in,
                           T, /*S=*/1u, /*Sd=*/1u, p.wo.exact_rows, /*pair_already_built=*/true,
                           pair_ws, h_ws, gn_ws, fg_ws, part_ss_ws, deq_ws);
        }
    }

    // 4+5. MoE Router Top-8 (+ Fused Option A GPU Expert Union Builder for T <= 16)
    // For prefill (T >= 32, !exact_rows), use lossless hipBLASLt BF16->F32 GEMM + fast Top-8 select!
    const bool build_union = (T <= kMaxDecodeRows) && (p.out_union_table.valid() || p.out_u_count.valid());
    bool routed_via_blaslt = false;
    if (!p.wo.exact_rows && !build_union && T >= 32u && device_ != nullptr && work_buf_.valid() &&
        T <= max_rows_ && p.out_mlp_in.valid() && p.router_w.valid()) {
        const uint64_t   logits_bytes = static_cast<uint64_t>(T) * kNumExperts * sizeof(float);
        const DeviceView logits_view  = work_buf_.view(wl.router_logits_off, logits_bytes);
        const Status st_gemm = device_->blaslt().gemm_bf16_to_f32(
            s, p.out_mlp_in, p.router_w, logits_view,
            T, kNumExperts, kHiddenSize,
            /*trans_a=*/false, /*trans_b=*/true,
            1.0f, 0.0f);
        if (st_gemm.ok()) {
            k_attn::hip_launch_router_select_only(
                st,
                logits_view.dev_ptr, p.router_bias.dev_ptr,
                p.out_expert_ids.dev_ptr, p.out_expert_wts.dev_ptr,
                T, kNumExperts, kTopKExperts, kRouteScale);
            routed_via_blaslt = true;
        }
    }
    if (!routed_via_blaslt) {
        void* router_logits_ptr = (work_buf_.valid() && T <= max_rows_)
                                    ? work_buf_.view(wl.router_logits_off, wl.router_logits_bytes).dev_ptr
                                    : nullptr;
        k_attn::hip_launch_router_top8_fast(
            st,
            p.out_mlp_in.dev_ptr, p.router_w.dev_ptr, p.router_bias.dev_ptr,
            router_logits_ptr,
            p.out_expert_ids.dev_ptr, p.out_expert_wts.dev_ptr,
            build_union ? p.out_union_table.dev_ptr : nullptr,
            build_union ? p.out_u_count.dev_ptr : nullptr,
            T, kHiddenSize, kNumExperts, kTopKExperts, kRouteScale);
    }
#else
    (void)s; (void)p;
#endif
}

// ============================================================================
// 2. Attention Decode/Verify & Chunked Prefill
// ============================================================================
void AttnDispatcher::launch_attn_decode_fused(HipStream& s, const AttnDecodeFusedDispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.num_rows == 0u) return;
    const uint32_t R = std::clamp(p.num_rows, 1u, kMaxDecodeRows);
    bool has_tree = tree_active_ && (tree_rows_ == R);
    for (uint32_t r = 0u; r < R && !has_tree; ++r) {
        if (p.ancestor_mask[r] != 0u || p.pos_lane[r] != 0u) has_tree = true;
    }
    const DecodeSplitPlan plan = choose_decode_splits(p, kMaxDecodeSplits, has_tree);
    const uint32_t num_splits  = plan.num_splits;

    const DecodeScratchLayout dl = compute_decode_layout(R, num_splits);
    const DeviceView ws = (p.scratch_split_kv.valid() && p.scratch_split_kv.size >= dl.total_bytes)
                            ? p.scratch_split_kv
                            : decode_buf_.view();

    k_attn::AttnDecodeLaunchArgs a{};
    a.q_raw          = p.q_raw.dev_ptr;
    a.r_raw          = p.r_raw.dev_ptr;
    a.gate           = p.gate.dev_ptr;
    a.sink           = p.sink.dev_ptr;
    a.k_raw          = p.k_raw.dev_ptr;
    a.v_raw          = p.v_raw.dev_ptr;
    a.k_taps         = p.k_taps.dev_ptr;
    a.v_taps         = p.v_taps.dev_ptr;
    a.q_l2_scale     = p.q_l2_scale.dev_ptr;
    a.rel_l2_scale   = p.rel_l2_scale.dev_ptr;
    a.rel_proj_t     = p.rel_proj_t.dev_ptr;
    a.k_sconv_w      = p.k_sconv_w.dev_ptr;
    a.v_sconv_w      = p.v_sconv_w.dev_ptr;
    a.conv_ring_k    = p.conv_ring_k.dev_ptr;
    a.conv_ring_v    = p.conv_ring_v.dev_ptr;
    a.kv_cache_k     = p.kv_cache_k.dev_ptr;
    a.kv_cache_v     = p.kv_cache_v.dev_ptr;
    a.kv_scales_k    = p.kv_scales_k.dev_ptr;
    a.kv_scales_v    = p.kv_scales_v.dev_ptr;
    a.kv_hot_bf16    = p.kv_hot_bf16.dev_ptr;
    a.page_table     = p.page_table.dev_ptr;
    a.out_gated      = p.out_gated.dev_ptr;
    a.scratch_q      = ws.slice(dl.q_off,      ws.size - dl.q_off).dev_ptr;
    a.scratch_qwht   = ws.slice(dl.qwht_off,   ws.size - dl.qwht_off).dev_ptr;
    a.scratch_k_proc = ws.slice(dl.k_proc_off, ws.size - dl.k_proc_off).dev_ptr;
    a.scratch_v_proc = ws.slice(dl.v_proc_off, ws.size - dl.v_proc_off).dev_ptr;
    a.scratch_rel    = ws.slice(dl.rel_off,    ws.size - dl.rel_off).dev_ptr;
    a.scratch_ml     = ws.slice(dl.ml_off,     ws.size - dl.ml_off).dev_ptr;
    a.scratch_acc    = ws.slice(dl.acc_off,    ws.size - dl.acc_off).dev_ptr;
    a.step_params    = p.step_params.dev_ptr;
    a.pos0           = p.pos0;
    a.num_rows       = R;
    a.ring_capacity  = p.ring_capacity;
    a.page_tokens    = p.page_tokens;
    a.kv_dtype       = static_cast<uint32_t>(p.kv_dtype);
    a.num_splits     = num_splits;
    for (uint32_t r = 0u; r < kMaxDecodeRows; ++r) {
        a.ancestor_mask[r] = p.ancestor_mask[r];
        a.pos_lane[r]      = p.pos_lane[r];
    }
    a.is_full_visit  = p.is_full_visit;
    a.open_verify    = p.open_verify;
    a.exact_rows     = p.exact_rows;
    a.has_hot_bf16   = p.kv_hot_bf16.valid();
    a.shared_rb      = plan.shared_rb;

    k_attn::hip_launch_attn_decode_fused(s.native_handle(), a);
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_attn_decode_batch(HipStream& s, const AttnDecodeBatchArgs& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.batch_size == 0u) return;
    const uint32_t B   = std::min(p.batch_size, kMaxDecodeRows);
    const uint32_t R_s = std::clamp(p.rows_per_slot, 1u, 16u);
    const uint32_t M   = B * R_s;
    if (!p.slots_dev.valid() && p.slots_host == nullptr) return;

    uint32_t max_pos = p.max_pos;
    if (p.slots_host != nullptr) {
        max_pos = 0u;
        for (uint32_t b = 0u; b < B; ++b) {
            if (p.slots_host[b].pos > max_pos) max_pos = p.slots_host[b].pos;
        }
    }
    const uint32_t max_pos_eff = max_pos + (R_s - 1u);

    uint32_t num_splits = 1u;
    if (!p.slots_dev.valid() || p.max_pos > 0u) {
        const uint32_t max_vis = p.is_full_visit ? (max_pos_eff + 1u) : std::min(kSlidingWindow, max_pos_eff + 1u);
        if (R_s == 1u && (max_vis <= 256u || (B >= 8u && !p.is_full_visit))) {
            // Single-split fast path: 24 WGs/slot = 192 (B=8) / 384 (B=16) WGs with fused inline combine!
            num_splits = 1u;
        } else {
            num_splits = std::clamp(ceil_div_u32(max_vis, 256u), 1u, kMaxDecodeSplits);
        }
    } else {
        num_splits = p.is_full_visit ? kMaxDecodeSplits : ((B >= 8u && R_s == 1u) ? 1u : std::min(kMaxDecodeSplits, 4u));
    }

    // Clamp `num_splits` so `compute_decode_layout(M, num_splits)` fits cleanly inside scratch!
    const uint64_t avail_bytes = p.scratch_split_kv.valid()
                                   ? std::max(p.scratch_split_kv.size, decode_buf_.size())
                                   : decode_buf_.size();
    while (num_splits > 1u && compute_decode_layout(M, num_splits).total_bytes > avail_bytes) {
        --num_splits;
    }

    // Keep 24-WG/slot 4-key-unrolled `k_attn_decode_batch_exact_s1` for `R_s == 1` (`B = 1..16`),
    // avoiding extra LDS barriers & combine launches on B=4/8/16; `R_s >= 2` uses lean `RB=4` shared!
    const bool use_gqa_shared = false;

    const uint32_t waves_per_split = (R_s == 1u)
        ? (use_gqa_shared ? (kNumKVHeads * 3u * B) : (kNumQHeads * 4u * B))
        : (kNumKVHeads * 12u * B * ceil_div_u32(R_s, 4u));
    if (hits_2048_wave_stall(num_splits * waves_per_split)) {
        bool fixed = false;
        for (uint32_t d = 1u; d <= 3u && num_splits + d <= kMaxDecodeSplits; ++d) {
            if (!hits_2048_wave_stall((num_splits + d) * waves_per_split) &&
                compute_decode_layout(M, num_splits + d).total_bytes <= avail_bytes) {
                num_splits += d;
                fixed = true;
                break;
            }
        }
        if (!fixed && num_splits > 58u) {
            for (uint32_t d = 1u; d <= 2u && num_splits - d >= 58u; ++d) {
                if (!hits_2048_wave_stall((num_splits - d) * waves_per_split)) {
                    num_splits -= d;
                    break;
                }
            }
        }
    }

    const DecodeScratchLayout dl = compute_decode_layout(M, num_splits);
    const DeviceView ws = (p.scratch_split_kv.valid() && p.scratch_split_kv.size >= dl.total_bytes)
                            ? p.scratch_split_kv
                            : decode_buf_.view();

    k_attn::AttnDecodeBatchLaunchArgs a{};
    a.q_raw          = p.q_raw.dev_ptr;
    a.r_raw          = p.r_raw.dev_ptr;
    a.gate           = p.gate.dev_ptr;
    a.sink           = p.sink.dev_ptr;
    a.k_raw          = p.k_raw.dev_ptr;
    a.v_raw          = p.v_raw.dev_ptr;
    a.k_taps         = p.k_taps.dev_ptr;
    a.v_taps         = p.v_taps.dev_ptr;
    a.q_l2_scale     = p.q_l2_scale.dev_ptr;
    a.rel_l2_scale   = p.rel_l2_scale.dev_ptr;
    a.rel_proj_t     = p.rel_proj_t.dev_ptr;
    a.k_sconv_w      = p.k_sconv_w.dev_ptr;
    a.v_sconv_w      = p.v_sconv_w.dev_ptr;
    a.out_gated      = p.out_gated.dev_ptr;
    a.scratch_q      = ws.slice(dl.q_off,      ws.size - dl.q_off).dev_ptr;
    a.scratch_qwht   = ws.slice(dl.qwht_off,   ws.size - dl.qwht_off).dev_ptr;
    a.scratch_k_proc = ws.slice(dl.k_proc_off, ws.size - dl.k_proc_off).dev_ptr;
    a.scratch_v_proc = ws.slice(dl.v_proc_off, ws.size - dl.v_proc_off).dev_ptr;
    a.scratch_rel    = ws.slice(dl.rel_off,    ws.size - dl.rel_off).dev_ptr;
    a.scratch_ml     = ws.slice(dl.ml_off,     ws.size - dl.ml_off).dev_ptr;
    a.scratch_acc    = ws.slice(dl.acc_off,    ws.size - dl.acc_off).dev_ptr;
    a.slots_dev      = p.slots_dev.dev_ptr;
    a.batch_size     = B;
    a.rows_per_slot  = R_s;
    a.kv_dtype       = static_cast<uint32_t>(p.kv_dtype);
    a.num_splits     = num_splits;
    a.is_full_visit  = p.is_full_visit;
    a.exact_rows     = p.exact_rows;
    a.open_verify    = p.open_verify;
    a.use_gqa_shared = use_gqa_shared;

    if (!p.slots_dev.valid()) {
        for (uint32_t b = 0u; b < B; ++b) {
            const BatchSlotDesc& src = p.slots_host[b];
            k_attn::BatchSlotDescDev& dst = a.inline_slots[b];
            dst.swa_k_ptr          = src.swa_k_ptr;
            dst.swa_v_ptr          = src.swa_v_ptr;
            dst.conv_k_ptr         = src.conv_k_ptr;
            dst.conv_v_ptr         = src.conv_v_ptr;
            dst.hot_ptr            = src.hot_ptr;
            dst.scales_k_ptr       = src.scales_k_ptr;
            dst.scales_v_ptr       = src.scales_v_ptr;
            dst.page_table_ptr     = src.page_table_ptr;
            dst.attn_conv_ring_ptr = src.attn_conv_ring_ptr;
            dst.mlp_conv_ring_ptr  = src.mlp_conv_ring_ptr;
            dst.pos                = src.pos;
            dst.ring_cap           = src.ring_cap;
            dst.page_tokens        = src.page_tokens;
            dst.pad                = src.pad;
        }
    }

    k_attn::hip_launch_attn_decode_batch(s.native_handle(), a);
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_attn_prefill(HipStream& s, const AttnPrefillDispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.num_tokens == 0u) return;

    bool rel_otf = p.rel_on_the_fly;
    PrefillScratchLayout pl = compute_prefill_layout(p.num_tokens, rel_otf);
    DeviceView ws{};
    if (p.scratch.valid() && p.scratch.size >= pl.total_bytes) {
        ws = p.scratch;
    } else if (work_buf_.valid() && work_buf_.size() >= pl.total_bytes) {
        ws = work_buf_.view();
    } else if (!rel_otf) {
        // Gracefully switch to zero-buffer on-the-fly rank-16 rel-pos bias if scratch is too small!
        rel_otf = true;
        pl      = compute_prefill_layout(p.num_tokens, true);
        ws      = (p.scratch.valid() && p.scratch.size >= pl.total_bytes) ? p.scratch : work_buf_.view();
    } else {
        ws = work_buf_.view();
    }

    k_attn::AttnPrefillLaunchArgs a{};
    a.q_raw          = p.q_raw.dev_ptr;
    a.r_raw          = p.r_raw.dev_ptr;
    a.gate           = p.gate.dev_ptr;
    a.sink           = p.sink.dev_ptr;
    a.k_raw          = p.k_raw.dev_ptr;
    a.v_raw          = p.v_raw.dev_ptr;
    a.k_taps         = p.k_taps.dev_ptr;
    a.v_taps         = p.v_taps.dev_ptr;
    a.q_l2_scale     = p.q_l2_scale.dev_ptr;
    a.rel_l2_scale   = p.rel_l2_scale.dev_ptr;
    a.rel_proj_t     = p.rel_proj_t.dev_ptr;
    a.k_sconv_w      = p.k_sconv_w.dev_ptr;
    a.v_sconv_w      = p.v_sconv_w.dev_ptr;
    a.conv_ring_k    = p.conv_ring_k.dev_ptr;
    a.conv_ring_v    = p.conv_ring_v.dev_ptr;
    a.kv_cache_k     = p.kv_cache_k.dev_ptr;
    a.kv_cache_v     = p.kv_cache_v.dev_ptr;
    a.kv_scales_k    = p.kv_scales_k.dev_ptr;
    a.kv_scales_v    = p.kv_scales_v.dev_ptr;
    a.kv_hot_bf16    = p.kv_hot_bf16.dev_ptr;
    a.page_table     = p.page_table.dev_ptr;
    a.out_gated      = p.out_gated.dev_ptr;
    a.scratch_q      = ws.slice(pl.q_off, ws.size - pl.q_off).dev_ptr;
    a.scratch_r      = ws.slice(pl.r_off, ws.size - pl.r_off).dev_ptr;
    a.scratch_k      = ws.slice(pl.k_off, ws.size - pl.k_off).dev_ptr;
    a.scratch_v      = ws.slice(pl.v_off, ws.size - pl.v_off).dev_ptr;
    a.scratch_rel    = rel_otf ? nullptr : ws.slice(pl.rel_off, ws.size - pl.rel_off).dev_ptr;
    a.pos0           = p.pos0;
    a.num_tokens     = p.num_tokens;
    a.ring_capacity  = p.ring_capacity;
    a.page_tokens    = p.page_tokens;
    a.kv_dtype       = static_cast<uint32_t>(p.kv_dtype);
    a.is_full_visit  = p.is_full_visit;
    a.use_wmma_bf16  = p.use_wmma_bf16;
    a.rel_on_the_fly = rel_otf;
    a.has_hot_bf16   = p.kv_hot_bf16.valid();

    k_attn::hip_launch_attn_prefill(s.native_handle(), a);
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_attn_prefill_packed(HipStream& s, const AttnPrefillPackedArgs& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.num_seqs == 0u || p.seqs == nullptr) return;

    // Collect non-empty sequences and compute padded scratch & Q-tile counts.
    uint32_t active_idx[AttnPrefillPackedArgs::kMaxPackedSeqs];
    uint32_t n_active     = 0u;
    uint32_t total_t_pad  = 0u;
    uint32_t max_tok_end  = p.total_tokens;
    bool     can_pack     = (p.num_seqs <= AttnPrefillPackedArgs::kMaxPackedSeqs);

    for (uint32_t i = 0u; i < p.num_seqs; ++i) {
        const uint32_t tl = p.seqs[i].tok_len;
        if (tl == 0u) continue;
        if (n_active >= AttnPrefillPackedArgs::kMaxPackedSeqs) {
            can_pack = false;
            break;
        }
        active_idx[n_active++] = i;
        total_t_pad += (tl + 31u) & ~31u;
        const uint32_t end_tok = p.seqs[i].tok_offset + tl;
        if (end_tok > max_tok_end) max_tok_end = end_tok;
    }
    if (n_active == 0u) return;

    const uint32_t num_tiles = total_t_pad >> 5u;
    if (num_tiles > k_attn::AttnPrefillPackedLaunchArgs::kMaxPackedTiles) {
        can_pack = false;
    }

    auto fallback_sequential = [&]() {
        auto make_raw_view = [](uint64_t addr) noexcept -> DeviceView {
            return (addr != 0ULL) ? DeviceView{reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), 1ULL}
                                  : DeviceView{};
        };
        for (uint32_t i = 0u; i < p.num_seqs; ++i) {
            const PackedPrefillSeqDesc& sd = p.seqs[i];
            if (sd.tok_len == 0u) continue;
            const uint64_t off = static_cast<uint64_t>(sd.tok_offset);
            const uint64_t len = static_cast<uint64_t>(sd.tok_len);

            AttnPrefillDispatch sub{};
            sub.q_raw          = p.q_raw.slice(off * kQDim * sizeof(uint16_t), len * kQDim * sizeof(uint16_t));
            sub.r_raw          = p.r_raw.slice(off * kNumQHeads * kDRel * sizeof(uint16_t),
                                               len * kNumQHeads * kDRel * sizeof(uint16_t));
            sub.gate           = p.gate.slice(off * kQDim * sizeof(uint16_t), len * kQDim * sizeof(uint16_t));
            sub.sink           = p.sink.slice(off * kNumQHeads * sizeof(uint16_t), len * kNumQHeads * sizeof(uint16_t));
            sub.k_raw          = p.k_raw.slice(off * kKVDim * sizeof(uint16_t), len * kKVDim * sizeof(uint16_t));
            sub.v_raw          = p.v_raw.slice(off * kKVDim * sizeof(uint16_t), len * kKVDim * sizeof(uint16_t));
            if (p.k_taps.valid()) {
                sub.k_taps     = p.k_taps.slice(off * kNumKVHeads * kSConvKernel * sizeof(uint16_t),
                                                len * kNumKVHeads * kSConvKernel * sizeof(uint16_t));
            }
            if (p.v_taps.valid()) {
                sub.v_taps     = p.v_taps.slice(off * kNumKVHeads * kSConvKernel * sizeof(uint16_t),
                                                len * kNumKVHeads * kSConvKernel * sizeof(uint16_t));
            }
            sub.q_l2_scale     = p.q_l2_scale;
            sub.rel_l2_scale   = p.rel_l2_scale;
            sub.rel_proj_t     = p.rel_proj_t;
            sub.k_sconv_w      = p.k_sconv_w;
            sub.v_sconv_w      = p.v_sconv_w;
            sub.conv_ring_k    = make_raw_view(sd.conv_ring_k_ptr);
            sub.conv_ring_v    = make_raw_view(sd.conv_ring_v_ptr);
            sub.kv_cache_k     = make_raw_view(sd.kv_cache_k_ptr);
            sub.kv_cache_v     = make_raw_view(sd.kv_cache_v_ptr);
            sub.kv_scales_k    = make_raw_view(sd.kv_scales_k_ptr);
            sub.kv_scales_v    = make_raw_view(sd.kv_scales_v_ptr);
            sub.kv_hot_bf16    = make_raw_view(sd.kv_hot_bf16_ptr);
            sub.page_table     = make_raw_view(sd.page_table_ptr);
            sub.out_gated      = p.out_gated.slice(off * kQDim * sizeof(uint16_t), len * kQDim * sizeof(uint16_t));
            sub.scratch        = p.scratch;
            sub.pos0           = sd.pos0;
            sub.num_tokens     = sd.tok_len;
            sub.ring_capacity  = sd.ring_capacity;
            sub.page_tokens    = sd.page_tokens;
            sub.kv_dtype       = p.kv_dtype;
            sub.is_full_visit  = p.is_full_visit;
            sub.use_wmma_bf16  = p.use_wmma_bf16;
            sub.rel_on_the_fly = p.rel_on_the_fly;
            launch_attn_prefill(s, sub);
        }
    };

    if (!can_pack) {
        fallback_sequential();
        return;
    }

    // Compute packed scratch layout (head-major [H, total_t_pad, ...], plus optional [max_tok_end, 24, 1024]).
    bool rel_otf = p.rel_on_the_fly;
    auto calc_packed_layout = [&](bool otf) noexcept {
        PrefillScratchLayout l = compute_prefill_layout(total_t_pad, true);
        l.rel_off = l.total_bytes;
        if (!otf) {
            l.total_bytes = align_up(l.rel_off + static_cast<uint64_t>(max_tok_end) * kNumQHeads * kRelExtent * sizeof(uint16_t));
        }
        return l;
    };

    PrefillScratchLayout pl = calc_packed_layout(rel_otf);
    DeviceView ws{};
    if (p.scratch.valid() && p.scratch.size >= pl.total_bytes) {
        ws = p.scratch;
    } else if (work_buf_.valid() && work_buf_.size() >= pl.total_bytes) {
        ws = work_buf_.view();
    } else if (!rel_otf) {
        rel_otf = true;
        pl      = calc_packed_layout(true);
        if (p.scratch.valid() && p.scratch.size >= pl.total_bytes) {
            ws = p.scratch;
        } else if (work_buf_.valid() && work_buf_.size() >= pl.total_bytes) {
            ws = work_buf_.view();
        }
    }
    if (!ws.valid() || ws.size < pl.total_bytes) {
        fallback_sequential();
        return;
    }

    k_attn::AttnPrefillPackedLaunchArgs a{};
    a.q_raw          = p.q_raw.dev_ptr;
    a.r_raw          = p.r_raw.dev_ptr;
    a.gate           = p.gate.dev_ptr;
    a.sink           = p.sink.dev_ptr;
    a.k_raw          = p.k_raw.dev_ptr;
    a.v_raw          = p.v_raw.dev_ptr;
    a.k_taps         = p.k_taps.dev_ptr;
    a.v_taps         = p.v_taps.dev_ptr;
    a.q_l2_scale     = p.q_l2_scale.dev_ptr;
    a.rel_l2_scale   = p.rel_l2_scale.dev_ptr;
    a.rel_proj_t     = p.rel_proj_t.dev_ptr;
    a.k_sconv_w      = p.k_sconv_w.dev_ptr;
    a.v_sconv_w      = p.v_sconv_w.dev_ptr;
    a.out_gated      = p.out_gated.dev_ptr;
    a.scratch_q      = ws.slice(pl.q_off, ws.size - pl.q_off).dev_ptr;
    a.scratch_r      = ws.slice(pl.r_off, ws.size - pl.r_off).dev_ptr;
    a.scratch_k      = ws.slice(pl.k_off, ws.size - pl.k_off).dev_ptr;
    a.scratch_v      = ws.slice(pl.v_off, ws.size - pl.v_off).dev_ptr;
    a.scratch_rel    = rel_otf ? nullptr : ws.slice(pl.rel_off, ws.size - pl.rel_off).dev_ptr;
    a.num_seqs       = n_active;
    a.num_tiles      = num_tiles;
    a.total_t_pad    = total_t_pad;
    a.kv_dtype       = static_cast<uint32_t>(p.kv_dtype);
    a.is_full_visit  = p.is_full_visit;
    a.use_wmma_bf16  = p.use_wmma_bf16;
    a.rel_on_the_fly = rel_otf;

    struct TileWork {
        uint8_t  seq;
        uint8_t  qb;
        uint32_t work;
    };
    TileWork tiles[k_attn::AttnPrefillPackedLaunchArgs::kMaxPackedTiles];
    uint32_t cur_pad  = 0u;
    uint32_t tile_cnt = 0u;

    for (uint32_t s_i = 0u; s_i < n_active; ++s_i) {
        const PackedPrefillSeqDesc& src = p.seqs[active_idx[s_i]];
        k_attn::PackedPrefillSeqDescDev& dst = a.seqs[s_i];
        dst.conv_ring_k_ptr = src.conv_ring_k_ptr;
        dst.conv_ring_v_ptr = src.conv_ring_v_ptr;
        dst.kv_cache_k_ptr  = src.kv_cache_k_ptr;
        dst.kv_cache_v_ptr  = src.kv_cache_v_ptr;
        dst.kv_scales_k_ptr = src.kv_scales_k_ptr;
        dst.kv_scales_v_ptr = src.kv_scales_v_ptr;
        dst.kv_hot_bf16_ptr = src.kv_hot_bf16_ptr;
        dst.page_table_ptr  = src.page_table_ptr;
        dst.tok_offset      = src.tok_offset;
        dst.tok_len         = src.tok_len;
        dst.pos0            = src.pos0;
        dst.ring_capacity   = src.ring_capacity;
        dst.page_tokens     = src.page_tokens;
        dst.pad[0]          = 0u;
        dst.pad[1]          = 0u;
        dst.pad[2]          = 0u;

        a.pad_off[s_i] = cur_pad;
        const uint32_t n_qb = (src.tok_len + 31u) >> 5u;
        for (uint32_t qb = 0u; qb < n_qb; ++qb) {
            const uint32_t last_abs = src.pos0 + std::min(src.tok_len, (qb + 1u) * 32u) - 1u;
            const uint32_t w_keys   = p.is_full_visit ? (last_abs + 1u) : std::min(kSlidingWindow, last_abs + 1u);
            tiles[tile_cnt++] = TileWork{static_cast<uint8_t>(s_i), static_cast<uint8_t>(qb), w_keys};
        }
        cur_pad += n_qb * 32u;
    }

    // Schedule longest-causal-scan tiles first across all packed requests to eliminate CU tail imbalance.
    std::stable_sort(tiles, tiles + tile_cnt, [](const TileWork& lhs, const TileWork& rhs) {
        return lhs.work > rhs.work;
    });
    for (uint32_t i = 0u; i < tile_cnt; ++i) {
        a.tile_seq[i] = tiles[i].seq;
        a.tile_qb[i]  = tiles[i].qb;
    }

    k_attn::hip_launch_attn_prefill_packed(s.native_handle(), a);
#else
    (void)s; (void)p;
#endif
}

// ============================================================================
// 3. Discrete-VRAM KV Ring Unroll/Reroll, Tree Compaction & WHT-128
// ============================================================================
void AttnDispatcher::launch_kv_ring_unroll(HipStream& s, const KvRingSnapshotDispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.prompt_len == 0u || !p.flat_snapshot.valid()) return;
    k_attn::hip_launch_kv_ring_unroll(
        s.native_handle(),
        p.swa_kv_rings.dev_ptr, p.conv_rings.dev_ptr, p.full_hot_bf16.dev_ptr,
        p.dflash_kv_rings.dev_ptr, p.flat_snapshot.dev_ptr,
        p.prompt_len, p.ring_capacity, static_cast<uint32_t>(p.kv_dtype), p.include_dflash);
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_kv_ring_reroll(HipStream& s, const KvRingSnapshotDispatch& p, uint32_t resume_len) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.prompt_len == 0u || !p.flat_snapshot.valid()) return;
    k_attn::hip_launch_kv_ring_reroll(
        s.native_handle(),
        p.swa_kv_rings.dev_ptr, p.conv_rings.dev_ptr, p.full_hot_bf16.dev_ptr,
        p.dflash_kv_rings.dev_ptr, p.flat_snapshot.dev_ptr,
        p.prompt_len, resume_len, p.ring_capacity, static_cast<uint32_t>(p.kv_dtype), p.include_dflash);
#else
    (void)s; (void)p; (void)resume_len;
#endif
}

void AttnDispatcher::launch_kv_tree_compact(HipStream& s, const KvTreeCompactDispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.win_len == 0u || !p.win_lanes.valid()) return;
    uint32_t num_full_pages = 0u;
    if (p.page_tokens > 0u) {
        if (p.full_kv_slab_k.valid()) {
            const uint64_t denom = static_cast<uint64_t>(kNumFullVisits) * p.page_tokens * kv_k_tok_bytes(p.kv_dtype);
            if (denom > 0ULL) num_full_pages = static_cast<uint32_t>(p.full_kv_slab_k.size / denom);
        } else if (p.full_kv_slab_v.valid()) {
            const uint64_t denom = static_cast<uint64_t>(kNumFullVisits) * p.page_tokens * kv_v_tok_bytes(p.kv_dtype);
            if (denom > 0ULL) num_full_pages = static_cast<uint32_t>(p.full_kv_slab_v.size / denom);
        }
    }
    k_attn::hip_launch_kv_tree_compact(
        s.native_handle(),
        p.swa_kv_rings.dev_ptr, p.conv_rings.dev_ptr,
        p.full_kv_slab_k.dev_ptr, p.full_kv_slab_v.dev_ptr,
        p.page_table.dev_ptr, p.win_lanes.dev_ptr,
        p.pos0, p.win_len, p.ring_capacity, p.page_tokens,
        static_cast<uint32_t>(p.kv_dtype), num_full_pages);
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_wht128(HipStream& s, const Wht128Dispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.num_vecs == 0u) return;
    k_attn::hip_launch_wht128(s.native_handle(), p.in_f32.dev_ptr, p.out_f32.dev_ptr, p.num_vecs);
#else
    (void)s; (void)p;
#endif
}

// ============================================================================
// 4. GPU Sampler / Rejection Verification & Prompt Logprobs Top-K
// ============================================================================
void AttnDispatcher::launch_sample_or_verify(HipStream& s, const SamplerDispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.num_rows == 0u || !sampler_buf_.valid()) return;
    const uint32_t R = std::min(p.num_rows, max_verify_rows_);
    const SamplerLayout sl = compute_sampler_layout(max_verify_rows_);
    const DeviceView    sb = sampler_buf_.view();

    k_attn::SamplerLaunchArgs a{};
    a.logits           = p.logits.dev_ptr;
    a.logit_bias_ids   = p.logit_bias_ids.dev_ptr;
    a.logit_bias_vals  = p.logit_bias_vals.dev_ptr;
    a.grammar_mask     = p.grammar_mask.dev_ptr;
    a.draft_ids        = p.draft_ids.dev_ptr;
    a.draft_probs      = p.draft_probs.dev_ptr;
    a.cand_ids         = p.cand_ids.dev_ptr;
    a.cand_probs       = p.cand_probs.dev_ptr;
    a.step_params      = p.step_params.dev_ptr;
    a.out_feedback_dev = p.out_feedback_dev.dev_ptr;
    a.work_logits      = sb.slice(sl.work_logits_off, sb.size - sl.work_logits_off).dev_ptr;
    a.part_max         = sb.slice(sl.part_max_off,    sb.size - sl.part_max_off).dev_ptr;
    a.part_sum         = sb.slice(sl.part_sum_off,    sb.size - sl.part_sum_off).dev_ptr;
    a.row_max          = sb.slice(sl.row_max_off,     sb.size - sl.row_max_off).dev_ptr;
    a.row_sum          = sb.slice(sl.row_sum_off,     sb.size - sl.row_sum_off).dev_ptr;
    a.part_vals        = sb.slice(sl.part_vals_off,   sb.size - sl.part_vals_off).dev_ptr;
    a.part_ids         = sb.slice(sl.part_ids_off,    sb.size - sl.part_ids_off).dev_ptr;
    a.sampled_ids      = sb.slice(sl.sampled_ids_off, sb.size - sl.sampled_ids_off).dev_ptr;
    a.num_rows         = R;
    a.vocab_size       = kVocabSizeReal;
    a.bias_count       = p.bias_count;
    a.cand_stride      = p.cand_stride;
    a.pos0             = p.pos0;
    a.temperature      = p.temperature;
    a.top_p            = p.top_p;
    a.top_k            = p.top_k;
    a.min_p            = p.min_p;
    // Mandatory final logit softcap (30.0 * tanh(x / 30.0)) before any T > 0 sampling!
    a.softcap          = (p.softcap > 0.0f) ? p.softcap : kFinalLogitSoftcap;
    a.philox_seed      = p.philox_seed;
    a.ignore_eos       = p.ignore_eos;
    a.is_verify_step   = p.is_verify_step;
    a.use_mode_b       = p.use_mode_b;

    k_attn::hip_launch_sample_or_verify(s.native_handle(), a);
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_prompt_logprobs(HipStream& s, const PromptLogprobsTopKDispatch& p) {
#ifdef MAGNETO_ENABLE_HIP
    if (p.num_tokens == 0u || !plp_buf_.valid()) return;
    const uint32_t   K  = std::clamp(p.top_k, 1u, kPlpMaxTopK);
    const PlpLayout  pl = compute_plp_layout(max_plp_chunk_);
    const DeviceView pb = plp_buf_.view();

    const uint64_t logits_row_bytes = static_cast<uint64_t>(kVocabSizeReal) * sizeof(float);
    const uint64_t out_row_elems    = static_cast<uint64_t>(K) + 1ULL;

    for (uint32_t off = 0u; off < p.num_tokens; off += max_plp_chunk_) {
        const uint32_t chunk = std::min(max_plp_chunk_, p.num_tokens - off);

        k_attn::PromptLogprobsLaunchArgs a{};
        a.logits            = p.logits.slice(off * logits_row_bytes, chunk * logits_row_bytes).dev_ptr;
        a.prompt_ids        = p.prompt_ids.slice(off * sizeof(int32_t), chunk * sizeof(int32_t)).dev_ptr;
        a.out_topk_ids      = p.out_topk_ids.slice(off * out_row_elems * sizeof(int32_t),
                                                   chunk * out_row_elems * sizeof(int32_t)).dev_ptr;
        a.out_topk_logprobs = p.out_topk_logprobs.slice(off * out_row_elems * sizeof(float),
                                                        chunk * out_row_elems * sizeof(float)).dev_ptr;
        a.out_topk_ranks    = p.out_topk_ranks.slice(off * out_row_elems * sizeof(int32_t),
                                                     chunk * out_row_elems * sizeof(int32_t)).dev_ptr;
        a.s1_ids            = pb.slice(pl.s1_ids_off,    pb.size - pl.s1_ids_off).dev_ptr;
        a.s1_vals           = pb.slice(pl.s1_vals_off,   pb.size - pl.s1_vals_off).dev_ptr;
        a.s1_max            = pb.slice(pl.s1_max_off,    pb.size - pl.s1_max_off).dev_ptr;
        a.s1_sum            = pb.slice(pl.s1_sum_off,    pb.size - pl.s1_sum_off).dev_ptr;
        a.s1_better         = pb.slice(pl.s1_better_off, pb.size - pl.s1_better_off).dev_ptr;
        a.num_tokens        = chunk;
        a.vocab_size        = kVocabSizeReal;
        a.top_k             = K;
        a.softcap           = kFinalLogitSoftcap;

        k_attn::hip_launch_prompt_logprobs(s.native_handle(), a);
    }
#else
    (void)s; (void)p;
#endif
}

void AttnDispatcher::launch_sample_batch_greedy(HipStream& s,
                                                const DeviceView& logits,
                                                const DeviceView& out_feedback_slots,
                                                uint32_t batch_size,
                                                uint32_t vocab_size,
                                                uint32_t ignore_eos_bits) {
#ifdef MAGNETO_ENABLE_HIP
    if (batch_size == 0u || vocab_size == 0u || !logits.valid() || !out_feedback_slots.valid()) return;
    if (!sampler_buf_.valid()) return;

    const SamplerLayout sl = compute_sampler_layout(max_verify_rows_);
    const DeviceView    sb = sampler_buf_.view();
    const uint32_t max_b   = std::max<uint32_t>(1u, max_verify_rows_);
    const uint64_t row_bytes = static_cast<uint64_t>(vocab_size) * sizeof(float);

    for (uint32_t b0 = 0u; b0 < batch_size; b0 += max_b) {
        const uint32_t cur_b = std::min(max_b, batch_size - b0);
        // Choose chunk count in [1..64] saturating 64 CUs while dodging 2048-wave stall (`chunks * cur_b * 8`).
        uint32_t chunks = (cur_b <= 3u) ? 64u : ((cur_b <= 7u) ? 48u : ((cur_b <= 12u) ? 36u : 28u));
        while (chunks > 8u && hits_2048_wave_stall(chunks * cur_b * 8u)) {
            chunks -= 4u;
        }
        if (hits_2048_wave_stall(chunks * cur_b * 8u)) {
            chunks = (chunks < 60u) ? (chunks + 4u) : (chunks - 2u);
        }

        k_attn::SampleBatchGreedyLaunchArgs a{};
        a.logits             = logits.slice(static_cast<uint64_t>(b0) * row_bytes,
                                            static_cast<uint64_t>(cur_b) * row_bytes).dev_ptr;
        a.out_feedback_slots = out_feedback_slots.slice(static_cast<uint64_t>(b0) * sizeof(TokenFeedbackSlot),
                                                        static_cast<uint64_t>(cur_b) * sizeof(TokenFeedbackSlot)).dev_ptr;
        a.part_vals          = sb.slice(sl.part_vals_off, sb.size - sl.part_vals_off).dev_ptr;
        a.part_ids           = sb.slice(sl.part_ids_off,  sb.size - sl.part_ids_off).dev_ptr;
        a.batch_size         = cur_b;
        a.vocab_size         = vocab_size;
        a.ignore_eos_bits    = (b0 < 32u) ? (ignore_eos_bits >> b0) : 0u;
        a.num_chunks         = chunks;

        k_attn::hip_launch_sample_batch_greedy(s.native_handle(), a);
    }
#else
    (void)s; (void)logits; (void)out_feedback_slots; (void)batch_size; (void)vocab_size; (void)ignore_eos_bits;
#endif
}

void AttnDispatcher::launch_verify_from_argmax_ids(HipStream& s,
                                                   const DeviceView& argmax_ids,
                                                   const DeviceView& draft_ids,
                                                   const DeviceView& step_params,
                                                   const DeviceView& out_feedback_dev,
                                                   uint32_t num_rows,
                                                   bool ignore_eos,
                                                   int32_t eos_token_id) {
#ifdef MAGNETO_ENABLE_HIP
    if (!argmax_ids.valid() || !out_feedback_dev.valid() || num_rows == 0u) return;
    k_attn::VerifyFromArgmaxLaunchArgs a{};
    a.argmax_ids       = argmax_ids.dev_ptr;
    a.draft_ids        = draft_ids.dev_ptr;
    a.step_params      = step_params.dev_ptr;
    a.out_feedback_dev = out_feedback_dev.dev_ptr;
    a.num_rows         = num_rows;
    a.ignore_eos       = ignore_eos;
    a.eos_token_id     = eos_token_id;
    k_attn::hip_launch_verify_from_argmax_ids(s.native_handle(), a);
#else
    (void)s; (void)argmax_ids; (void)draft_ids; (void)step_params;
    (void)out_feedback_dev; (void)num_rows; (void)ignore_eos; (void)eos_token_id;
#endif
}

} // namespace magneto
