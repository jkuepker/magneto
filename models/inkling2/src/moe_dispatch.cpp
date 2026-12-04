// models/inkling2/src/moe_dispatch.cpp — Module 2a Pure-C++20 Dense & MoE HIP Kernel Dispatcher
//
// Zero `<hip/hip_runtime.h>` leakage: calls HIP launchers in `kernels/{dense_gemv,moe_nvfp4,moe_mxfp8,moe_exl3}.hip`
// and `HipBlasLtContext` / fused grouped `gfx1201` WMMA kernels for prefill (`T >= 17`).

#include "moe_dispatch.hpp"

#include "common.cuh"
#include "exl3_launchers.hpp"
#include "inkling2/constants.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <cstring>

namespace magneto {
using namespace magneto::inkling2;

namespace kernels {

// Phase 3/4 zero-host-sync flat tile schedule & fused grouped gfx1201 WMMA launchers
// (defined in `kernels/{dense_gemv,moe_nvfp4,moe_mxfp8,moe_exl3}.hip`; forward-declared here to keep frozen headers untouched).
void launch_moe_group_pairs_tiles(void* stream, const void* expert_ids,
                                  void* pairs_out, void* off_out,
                                  void* tile_map_out, void* d_num_tiles_out,
                                  uint32_t num_rows, uint32_t num_experts, uint32_t topk,
                                  uint32_t bm, uint32_t max_tiles);

void launch_nv_moe_wmma_w13_situ(void* stream,
                                 const void* mlp_in, const void* expert_wts,
                                 const void* pairs, const void* tile_map, const void* d_num_tiles,
                                 const void* w13, const void* s13, const void* amax13,
                                 void* mid_sorted,
                                 uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                 uint32_t topk, bool amax_pair, float outer_denom,
                                 float gate_cap, float up_cap, bool use_fp8_wmma,
                                 uint32_t bm);

void launch_nv_moe_wmma_w2_scatter(void* stream,
                                   const void* mid_sorted, const void* pairs,
                                   const void* tile_map, const void* d_num_tiles,
                                   const void* w2, const void* s2, const void* amax2,
                                   void* y_pair,
                                   uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                   float outer_denom, bool use_fp8_wmma,
                                   uint32_t bm);

void launch_mx_moe_wmma_w13_situ(void* stream,
                                 const void* mlp_in, const void* expert_wts,
                                 const void* pairs, const void* tile_map, const void* d_num_tiles,
                                 const void* w13, const void* s13,
                                 void* mid_sorted,
                                 uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                 uint32_t topk, float gate_cap, float up_cap,
                                 uint32_t bm, bool use_fp8);

void launch_mx_moe_wmma_w2_scatter(void* stream,
                                   const void* mid_sorted, const void* pairs,
                                   const void* tile_map, const void* d_num_tiles,
                                   const void* w2, const void* s2,
                                   void* y_pair,
                                   uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                   uint32_t bm, bool use_fp8);

// Phase 6: Zero-Waste `union_r64` SIMT MoE Launchers (`R = 17..64`, HipGraph-safe!)
void launch_moe_build_union64(void* stream, const void* expert_ids, void* union64_buf, void* d_u_count,
                              uint32_t num_rows, uint32_t num_experts, uint32_t topk);

void launch_nv_moe_w13_union64(void* stream, const void* x, const void* expert_wts,
                               const void* union64_buf, const void* d_u_count,
                               const void* w13, const void* s13, const void* amax13,
                               void* mid_out, uint32_t u_max, const MoeSimtParams& p);

void launch_nv_moe_w2_union64(void* stream, const void* mid_in,
                              const void* union64_buf, const void* d_u_count,
                              const void* w2, const void* s2, const void* amax2,
                              void* y_pair, uint32_t u_max, const MoeSimtParams& p);

void launch_mx_moe_w13_union64(void* stream, const void* x, const void* expert_wts,
                               const void* union64_buf, const void* d_u_count,
                               const void* w13, const void* s13,
                               void* mid_out, uint32_t u_max, const MoeSimtParams& p);

void launch_mx_moe_w2_union64(void* stream, const void* mid_in,
                              const void* union64_buf, const void* d_u_count,
                              const void* w2, const void* s2,
                              void* y_pair, uint32_t u_max, const MoeSimtParams& p);

// Phase 4: 1-Launch HipGraph-Safe Register-Direct `BM=16` BF16 WMMA Dense Launchers (`B >= 8 && !exact_rows`)
void launch_dense_wmma_bm16_bf16(void* stream, const void* w_bf16, const void* x, const void* gate,
                                 void* y, bool f32_out, const DenseGemvParams& p);

void launch_dense_wmma_bm16_p12(void* stream, const void* w_codes, const void* p12_aux,
                                const void* x, const void* gate, void* y, bool f32_out,
                                const DenseGemvParams& p);

void launch_dense_wmma_bm16_fp8(void* stream, const void* w_fp8, const void* scales,
                                const void* x, const void* gate, void* y, bool f32_out,
                                const DenseGemvParams& p);

void launch_dense_wmma_bm16_nvfp4(void* stream, const void* w_nv, const void* s_e4m3, const void* amax,
                                  const void* x, const void* gate, void* y, bool f32_out,
                                  const DenseGemvParams& p);

void launch_inproj_main_wmma_bm16(void* stream, uint32_t quant_kind,
                                  const void* w_data, const void* w_scales, const void* w_amax,
                                  const void* x_q, const void* x_k, const void* x_v,
                                  void* out_q, void* out_gate, void* out_k, void* out_v,
                                  const InProjParams& p);

void launch_inproj_unified_wmma_bm16(void* stream, uint32_t quant_kind,
                                     const void* w_data, const void* w_scales, const void* w_amax,
                                     const void* x_q, const void* x_k, const void* x_v,
                                     void* out_q, void* out_r, void* out_gate, void* out_sink,
                                     void* out_k, void* out_v, void* out_kt, void* out_vt,
                                     const InProjParams& p);

void launch_inproj_aux_simt(void* stream, QuantKind qk,
                            const void* wr_data, const void* wr_scales, const void* wr_amax, uint32_t wr_flags, float wr_denom,
                            const void* ws_data, const void* ws_scales, const void* ws_amax, uint32_t ws_flags, float ws_denom,
                            const void* wt_data, const void* wt_scales, const void* wt_amax, uint32_t wt_flags, float wt_denom, bool has_taps,
                            const void* x_q, const void* x_k, const void* x_v,
                            void* out_r, void* out_sink, void* out_kt, void* out_vt,
                            uint32_t num_rows, uint32_t in_cols, uint32_t x_flags);

void launch_inproj_r_sink_wmma(void* stream, uint32_t quant_kind,
                               const void* wr_data, const void* wr_scales, const void* wr_amax,
                               uint32_t wr_flags, float wr_denom,
                               const void* ws_data, const void* ws_scales, const void* ws_amax,
                               uint32_t ws_flags, float ws_denom,
                               const void* wt_data, const void* wt_scales, const void* wt_amax,
                               uint32_t wt_flags, float wt_denom, bool has_taps,
                               const void* x_q, const void* x_k, const void* x_v,
                               void* out_r, void* out_sink, void* out_kt, void* out_vt,
                               uint32_t num_rows, uint32_t in_cols, uint32_t x_flags);

// Phase 7: Exact 0-Bit-Diff Multi-Row NVFP4 HeadScreen (`R = 1..16`)
uint64_t nvhs_workspace_bytes() noexcept;

void launch_nvhs_build(void* stream,
                       QuantKind exact_qk,
                       const void* exact_data,
                       const void* exact_scales,
                       bool scale_per_row,
                       void* out_nv_data,
                       void* out_nv_scales,
                       void* out_row_gs,
                       void* out_beta,
                       uint32_t vocab_size,
                       uint32_t hidden_size);

void launch_nvhs_multi_pipeline(void* stream,
                                const void* hidden,
                                const void* nv_data,
                                const void* nv_scales,
                                const void* row_gs,
                                const void* beta,
                                QuantKind   exact_qk,
                                const void* exact_data,
                                const void* exact_scales,
                                bool        exact_scale_per_row,
                                void*       scratch_a_bits,
                                void*       scratch_ws,
                                void*       out_argmax_ids,
                                void*       out_max_logits,
                                uint32_t    num_rows,
                                uint32_t    vocab_size,
                                uint32_t    hidden_size,
                                bool        ignore_eos,
                                int32_t     eos_token_id,
                                bool        force_exact_fallback);

void launch_quantize_bf16_to_fp8_per_row(void* stream, const void* x_bf16,
                                         void* out_fp8, void* out_scales_f32,
                                         uint32_t num_rows, uint32_t cols);

void launch_apply_gate_quant_fp8_per_row(void* stream, const void* x_bf16, const void* gate_bf16,
                                         void* out_fp8, void* out_scales_f32,
                                         uint32_t num_rows, uint32_t cols);

} // namespace kernels

namespace {

inline constexpr uint64_t kAuxUnionRingBase    = 0ULL;             // 8 x 4 KiB = 32 KiB
inline constexpr uint64_t kAuxHsWsRingBase     = 32ULL << 10;      // 4 x 32 KiB = 128 KiB
inline constexpr uint64_t kAuxYpairSimtBase    = 160ULL << 10;     // 864 KiB (>= 16*8*2304*2 = 576 KiB)
inline constexpr uint64_t kAuxExl3XrotSimtBase = 1024ULL << 10;    // 256 KiB (>= 2*16*2304*2 = 144 KiB)
inline constexpr uint64_t kAuxPrefillMeta      = 1280ULL << 10;    // 2816 KiB [1280 KiB .. 4 MiB) for prefill/batched meta
inline constexpr uint64_t kAuxPrefillMetaBytes = (4ULL << 20) - kAuxPrefillMeta;
inline constexpr uint64_t kAuxExl3SplitKBase   = 4ULL << 20;       // 2 MiB [4 MiB .. 6 MiB) for EXL3 r1 Split-K float partials
inline constexpr uint64_t kAuxBufBytes         = 6ULL << 20;       // 6 MiB total
inline constexpr uint64_t kDeqFallbackBytes    = 264ULL << 20;     // 264 MiB: single-pass T<=4224 WMMA prefill (NVFP4/MXFP8/EXL3)
inline constexpr uint32_t kBatchedWmmaMinRows  = 8u;               // Phase 5: B>=8 && !exact_rows -> coalesced BM=16/32/64 WMMA
inline constexpr uint32_t kDenseWmmaMaxRows    = 64u;              // Phase 5: 1-launch compressed dense WMMA for R=8..64 (batched DFlash2!)
inline constexpr uint32_t kPrefillMinRows      = 17u;              // Strict SIMT R=1..16 vs grouped WMMA / hipBLASLt prefill T>=17

inline uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

inline bool is_aligned16(const DeviceView& v) noexcept {
    return !v.valid() || ((v.gpu_addr() & 15ULL) == 0ULL);
}

inline bool is_nvfp4(QuantKind q) noexcept {
    return q == QuantKind::NVFP4_G16 || q == QuantKind::NVFP4_AWQ_GPTQ;
}

inline bool is_exl3(QuantKind q) noexcept {
    return q == QuantKind::EXL3_MCG_K2 || q == QuantKind::EXL3_MCG_K3;
}

inline uint32_t exl3_k_bits(QuantKind q) noexcept {
    return (q == QuantKind::EXL3_MCG_K3) ? 3u : 2u;
}

inline bool dense_wmma_quant_supported(QuantKind q, uint32_t in_cols, uint32_t& qk_code) noexcept {
    if (q == QuantKind::None)         { qk_code = 0u; return (in_cols & 7u) == 0u; }
    if (q == QuantKind::P12_Lossless) { qk_code = 1u; return (in_cols & 7u) == 0u; }
    if (q == QuantKind::FP8_PerRow)   { qk_code = 2u; return (in_cols & 7u) == 0u; }
    if (is_nvfp4(q))                  { qk_code = 3u; return (in_cols & 15u) == 0u; }
    return false;
}

inline const void* ptr_or_dummy(const DeviceView& v, const DeviceView& dummy) noexcept {
    return v.valid() ? v.dev_ptr : dummy.dev_ptr;
}

inline void* mut_ptr_or_dummy(const DeviceView& v, const DeviceView& dummy) noexcept {
    return v.valid() ? v.dev_ptr : dummy.dev_ptr;
}

inline float effective_outer_denom(const QuantWeightView& w) noexcept {
    return (w.outer_denom > 0.0f) ? w.outer_denom : kNvfp4OuterDenom;
}

// Phase 7: Opt-in FP8_E4M3 x FP8_E4M3 -> BF16 hipBLASLt (`OUTER_VEC_32F`) for FP8_PerRow prefill.
// Default-off until G3 KL21 <= 1.05e-2 & speedup verified!
inline bool env_blaslt_fp8_enabled() noexcept {
    const char* v = std::getenv("MAGNETO_BLASLT_FP8");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline void infer_moe_dims(const QuantWeightView& w13, const QuantWeightView& w2,
                           uint32_t& out_E, uint32_t& out_H, uint32_t& out_I) noexcept {
    if (is_exl3(w13.quant_kind) || is_exl3(w2.quant_kind)) {
        // EXL3 `.dynamo` weights use 6D tile shapes, so derive logical (E, H, I) directly from
        // canonical FP16 scale/rotation tensors:
        //   w13.amax = suh_13 [2, H] FP16, w2.scales = svh_dn [E, H] FP16, w2.amax = suh_dn [E, I] FP16.
        out_H = (w13.amax.valid() && w13.amax.size >= 4ULL * 128ULL && (w13.amax.size % 4ULL) == 0ULL)
              ? static_cast<uint32_t>(w13.amax.size / 4ULL)
              : kHiddenSize;
        if (w2.scales.valid() && out_H > 0u && w2.scales.size >= static_cast<uint64_t>(out_H) * 2ULL) {
            const uint64_t inferred_e = w2.scales.size / (static_cast<uint64_t>(out_H) * 2ULL);
            out_E = (inferred_e >= 1ULL && inferred_e <= kNumExperts)
                  ? static_cast<uint32_t>(inferred_e)
                  : kNumExperts;
        } else {
            out_E = kNumExperts;
        }
        if (w2.amax.valid() && out_E > 0u && w2.amax.size >= static_cast<uint64_t>(out_E) * 2ULL * 128ULL) {
            out_I = static_cast<uint32_t>(w2.amax.size / (static_cast<uint64_t>(out_E) * 2ULL));
        } else if (w13.scales.valid() && out_E > 0u && w13.scales.size >= static_cast<uint64_t>(out_E) * 4ULL * 128ULL) {
            out_I = static_cast<uint32_t>(w13.scales.size / (static_cast<uint64_t>(out_E) * 4ULL));
        } else {
            out_I = kIntermediateSize;
        }
        return;
    }

    out_H = (w13.cols > 0u) ? w13.cols : ((w2.rows > 0u && w2.rows <= 8192u) ? w2.rows : kHiddenSize);
    out_I = (w2.cols  > 0u) ? w2.cols  : ((w13.rows > 0u && w13.rows <= 8192u) ? (w13.rows / 2u) : kIntermediateSize);
    out_E = kNumExperts;
    if (w2.data.valid() && out_H > 0u && out_I > 0u) {
        const uint64_t row_bytes = (w2.quant_kind == QuantKind::MXFP8_G32)
                                 ? static_cast<uint64_t>(out_I)
                                 : static_cast<uint64_t>(out_I / 2u);
        const uint64_t exp_bytes = static_cast<uint64_t>(out_H) * row_bytes;
        if (exp_bytes > 0ULL && w2.data.size >= exp_bytes) {
            const uint64_t inferred = w2.data.size / exp_bytes;
            if (inferred >= 1ULL && inferred <= kNumExperts) {
                out_E = static_cast<uint32_t>(inferred);
            }
        }
    }
}

} // namespace

Status MoeDispatcher::init(HipDevice& device) {
    device_ = &device;

    Status st = device.alloc_device(static_cast<uint64_t>(kVocabSizeReal) * sizeof(float), &screen_logits_buf_);
    if (!st.ok()) return st;

    st = device.alloc_device(kAuxBufBytes, &aux_buf_);
    if (!st.ok()) return st;

    st = device.alloc_device(kDeqFallbackBytes, &deq_scratch_buf_);
    if (!st.ok()) st = device.alloc_device(228ULL << 20, &deq_scratch_buf_);
    if (!st.ok()) st = device.alloc_device(144ULL << 20, &deq_scratch_buf_);
    if (!st.ok()) st = device.alloc_device(112ULL << 20, &deq_scratch_buf_);
    if (!st.ok()) st = device.alloc_device(64ULL << 20, &deq_scratch_buf_);
    if (!st.ok()) return st;

    st = device.alloc_device(256ULL, &dummy_buf_);
    if (!st.ok()) return st;

    st = device.compute_stream().memset_async(dummy_buf_.view(), 0u, 256ULL);
    if (!st.ok()) return st;

    st = device.compute_stream().synchronize();
    if (!st.ok()) return st;

    ring_idx_    = 0u;
    tree_active_ = false;
    tree_rows_   = 0u;
    std::memset(tree_parent_pk_, 0, sizeof(tree_parent_pk_));
    initialized_ = true;
    return Status::Ok();
}

void MoeDispatcher::set_tree_topology(const int8_t parent[16], uint32_t num_rows) {
    tree_active_ = (num_rows >= 2u && num_rows <= 16u);
    tree_rows_   = num_rows;
    std::memset(tree_parent_pk_, 0, sizeof(tree_parent_pk_));
    if (tree_active_ && parent != nullptr) {
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t byte_val = static_cast<uint8_t>(parent[i]);
            tree_parent_pk_[i >> 2] |= (byte_val << ((i & 3u) * 8u));
        }
    }
}

void MoeDispatcher::clear_tree_topology() noexcept {
    tree_active_ = false;
    tree_rows_   = 0u;
    std::memset(tree_parent_pk_, 0, sizeof(tree_parent_pk_));
}

// ============================================================================
// 1. `launch_dequant_to_bf16`
// ============================================================================
void MoeDispatcher::launch_dequant_to_bf16(HipStream& s, const QuantWeightView& w, const DeviceView& out_bf16) {
    if (w.rows == 0u || w.cols == 0u || !w.data.valid() || !out_bf16.valid()) return;
    void* hs = s.native_handle();
    const DeviceView dummy = dummy_buf_.view();

    if (w.quant_kind == QuantKind::None) {
        const uint64_t bytes = static_cast<uint64_t>(w.rows) * w.cols * sizeof(uint16_t);
        (void)s.copy_d2d_async(w.data, out_bf16, bytes);
        return;
    }
    if (w.quant_kind == QuantKind::P12_Lossless) {
        kernels::launch_dequant_p12_to_bf16(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                            w.rows, 0u, w.rows, w.cols, out_bf16.dev_ptr);
        return;
    }
    if (w.quant_kind == QuantKind::FP8_PerRow) {
        const bool spr = (w.scales.size >= static_cast<uint64_t>(w.rows) * sizeof(float));
        kernels::launch_dequant_fp8_to_bf16(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                            spr, /*apply_scale=*/true, 0u, w.rows, w.cols, out_bf16.dev_ptr);
        return;
    }
    if (is_nvfp4(w.quant_kind)) {
        uint32_t amax_mode = 0u;
        if (w.amax.size >= static_cast<uint64_t>(w.rows) * sizeof(float)) {
            amax_mode = 2u;
        } else if (w.rows == kInProjMainRows && w.amax.size >= 4ULL * sizeof(float)) {
            amax_mode = 1u;
        }
        kernels::launch_dequant_nvfp4_to_bf16(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                              ptr_or_dummy(w.amax, dummy), amax_mode,
                                              /*apply_global_scale=*/true, effective_outer_denom(w),
                                              0u, w.rows, w.cols, out_bf16.dev_ptr);
        return;
    }
    if (w.quant_kind == QuantKind::MXFP8_G32) {
        kernels::launch_dequant_mxfp8_to_bf16(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                              0u, w.rows, w.cols, out_bf16.dev_ptr);
        return;
    }
}

// ============================================================================
// 2. Reusable Single-Matrix Dense Projection (`launch_dense_linear`)
// ============================================================================
void MoeDispatcher::launch_dense_linear(HipStream& s,
                                        const QuantWeightView& w,
                                        const DeviceView& x,
                                        const DeviceView& gate,
                                        const DeviceView& y,
                                        const DeviceView& scratch_deq,
                                        uint32_t num_rows,
                                        bool f32_out,
                                        bool fuse_gate,
                                        bool exact_rows) {
    if (num_rows == 0u || w.rows == 0u || w.cols == 0u) return;
    void* hs = s.native_handle();
    const DeviceView dummy = dummy_buf_.view();
    const bool do_gate     = fuse_gate && gate.valid();

    uint32_t dl_wmma_qk = 0u;
    const bool can_quant_wmma = !exact_rows && (w.quant_kind != QuantKind::None) &&
                                (num_rows >= kBatchedWmmaMinRows) && (num_rows <= kDenseWmmaMaxRows) &&
                                dense_wmma_quant_supported(w.quant_kind, w.cols, dl_wmma_qk);
    const bool use_blaslt_bf16 = !exact_rows && (w.quant_kind == QuantKind::None) && !do_gate &&
                                 (num_rows >= kBatchedWmmaMinRows) && (device_ != nullptr) && !s.is_capturing();
    const bool use_blaslt = use_blaslt_bf16 ||
                            (!exact_rows && !can_quant_wmma && (num_rows >= kPrefillMinRows) &&
                             (device_ != nullptr) && !s.is_capturing());

    if (use_blaslt) {
        const DeviceView pool = (scratch_deq.size >= deq_scratch_buf_.size())
                              ? scratch_deq
                              : deq_scratch_buf_.view();
        HipBlasLtContext& blas = device_->blaslt();

        // Direct BF16 path (zero weight dequant!)
        if (w.quant_kind == QuantKind::None) {
            if (!do_gate) {
                if (f32_out) {
                    (void)blas.gemm_bf16_to_f32(s, x, w.data, y, num_rows, w.rows, w.cols, false, true);
                } else {
                    (void)blas.gemm_bf16_to_bf16(s, x, w.data, y, num_rows, w.rows, w.cols, false, true);
                }
                return;
            }
            const uint64_t row_x_b = static_cast<uint64_t>(w.cols) * sizeof(uint16_t);
            const uint32_t m_chunk = std::max<uint32_t>(1u, static_cast<uint32_t>(
                std::min<uint64_t>(num_rows, pool.size / std::max<uint64_t>(row_x_b, 1ULL))));
            const uint64_t out_elem_b = f32_out ? sizeof(float) : sizeof(uint16_t);
            for (uint32_t m0 = 0u; m0 < num_rows; m0 += m_chunk) {
                const uint32_t m_cur = std::min(m_chunk, num_rows - m0);
                DeviceView x_sub = x.slice(static_cast<uint64_t>(m0) * row_x_b, static_cast<uint64_t>(m_cur) * row_x_b);
                DeviceView g_sub = gate.slice(static_cast<uint64_t>(m0) * row_x_b, static_cast<uint64_t>(m_cur) * row_x_b);
                DeviceView y_sub = y.slice(static_cast<uint64_t>(m0) * w.rows * out_elem_b,
                                           static_cast<uint64_t>(m_cur) * w.rows * out_elem_b);
                DeviceView x_g   = pool.slice(0ULL, static_cast<uint64_t>(m_cur) * row_x_b);
                kernels::launch_apply_gate_bf16(hs, x_sub.dev_ptr, g_sub.dev_ptr, x_g.dev_ptr, m_cur, w.cols);
                if (f32_out) {
                    (void)blas.gemm_bf16_to_f32(s, x_g, w.data, y_sub, m_cur, w.rows, w.cols, false, true);
                } else {
                    (void)blas.gemm_bf16_to_bf16(s, x_g, w.data, y_sub, m_cur, w.rows, w.cols, false, true);
                }
            }
            return;
        }

        // Quantized weight prefill (P12 / FP8_PerRow / NVFP4 / MXFP8):
        //   - Phase 7 opt-in `MAGNETO_BLASLT_FP8=1`: direct FP8_E4M3 x FP8_E4M3 -> BF16 (`OUTER_VEC_32F`)
        //     with zero weight dequantization & fused `apply_gate_quant_fp8` on `wo_proj`!
        //   - Default: dequantize N-slab to BF16 + hipBLASLt BF16 -> BF16/F32.
        const bool is_p12 = (w.quant_kind == QuantKind::P12_Lossless);
        const bool is_fp8 = (w.quant_kind == QuantKind::FP8_PerRow);
        const bool is_nv  = is_nvfp4(w.quant_kind);
        const bool is_mx  = (w.quant_kind == QuantKind::MXFP8_G32);

        if (is_fp8 && !f32_out && env_blaslt_fp8_enabled() && ((w.cols & 15u) == 0u) && w.scales.valid()) {
            const uint64_t x_fp8_b = align_up(static_cast<uint64_t>(num_rows) * w.cols, kDeviceArenaAlign);
            const uint64_t x_sc_b  = align_up(static_cast<uint64_t>(num_rows) * sizeof(float), kDeviceArenaAlign);
            if (x_fp8_b + x_sc_b <= pool.size) {
                DeviceView x_fp8 = pool.slice(0ULL, static_cast<uint64_t>(num_rows) * w.cols);
                DeviceView x_sc  = pool.slice(x_fp8_b, static_cast<uint64_t>(num_rows) * sizeof(float));
                const bool spr   = (w.scales.size >= static_cast<uint64_t>(w.rows) * sizeof(float));
                DeviceView w_sc  = spr ? w.scales.slice(0ULL, static_cast<uint64_t>(w.rows) * sizeof(float))
                                       : w.scales.slice(0ULL, sizeof(float));
                if (do_gate) {
                    kernels::launch_apply_gate_quant_fp8_per_row(hs, x.dev_ptr, gate.dev_ptr,
                                                                 x_fp8.dev_ptr, x_sc.dev_ptr,
                                                                 num_rows, w.cols);
                } else {
                    kernels::launch_quantize_bf16_to_fp8_per_row(hs, x.dev_ptr,
                                                                 x_fp8.dev_ptr, x_sc.dev_ptr,
                                                                 num_rows, w.cols);
                }
                if (blas.gemm_fp8_to_bf16(s, x_fp8, w.data, x_sc, w_sc, y,
                                          num_rows, w.rows, w.cols, false, true).ok()) {
                    return;
                }
            }
        }

        uint32_t scale_mode = 0u;
        const void* scale_ptr = dummy.dev_ptr;
        if (is_fp8) {
            const bool spr = (w.scales.size >= static_cast<uint64_t>(w.rows) * sizeof(float));
            scale_mode = spr ? 2u : 1u;
            scale_ptr  = ptr_or_dummy(w.scales, dummy);
        } else if (is_nv) {
            const bool apr = (w.amax.size >= static_cast<uint64_t>(w.rows) * sizeof(float));
            scale_mode = apr ? 5u : 3u;
            scale_ptr  = ptr_or_dummy(w.amax, dummy);
        }

        // Reserve up to half of `pool` for weight slab (at least 1 row, capped to 4096 rows for large V).
        const uint64_t row_w_b = static_cast<uint64_t>(w.cols) * sizeof(uint16_t);
        const uint64_t half_pool = pool.size / 2ULL;
        const uint32_t max_n_slab = std::max<uint32_t>(1u, static_cast<uint32_t>(
            std::min<uint64_t>(4096ULL, std::min<uint64_t>(w.rows, half_pool / std::max<uint64_t>(row_w_b, 1ULL)))));
        const uint64_t w_slab_bytes = align_up(static_cast<uint64_t>(max_n_slab) * row_w_b, kDeviceArenaAlign);
        const uint64_t rem_pool     = (pool.size > w_slab_bytes) ? (pool.size - w_slab_bytes) : 0ULL;

        const bool fold_scale_bf16 = !f32_out && (max_n_slab == w.rows) && (is_fp8 || is_nv);
        const bool direct_single_gemm = (max_n_slab == w.rows) && (is_p12 || is_mx || fold_scale_bf16);
        const uint64_t x_row_need = do_gate ? row_w_b : 0ULL;
        const uint64_t y_row_need = direct_single_gemm ? 0ULL : (static_cast<uint64_t>(max_n_slab) * sizeof(float));
        const uint64_t per_m_bytes = x_row_need + y_row_need;
        const uint32_t m_chunk = (per_m_bytes == 0ULL)
                               ? num_rows
                               : std::max<uint32_t>(1u, static_cast<uint32_t>(
                                     std::min<uint64_t>(num_rows, rem_pool / per_m_bytes)));

        DeviceView w_slab = pool.slice(0ULL, w_slab_bytes);
        const uint64_t out_elem_b = f32_out ? sizeof(float) : sizeof(uint16_t);
        const float denom = effective_outer_denom(w);

        for (uint32_t n0 = 0u; n0 < w.rows; n0 += max_n_slab) {
            const uint32_t n_cur = std::min(max_n_slab, w.rows - n0);
            if (is_p12) {
                kernels::launch_dequant_p12_to_bf16(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                                    w.rows, n0, n_cur, w.cols, w_slab.dev_ptr);
            } else if (is_fp8) {
                kernels::launch_dequant_fp8_to_bf16(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                                    (scale_mode == 2u), /*apply_scale=*/fold_scale_bf16,
                                                    n0, n_cur, w.cols, w_slab.dev_ptr);
            } else if (is_nv) {
                const uint32_t nv_amax_mode = (scale_mode == 5u) ? 2u : 0u;
                kernels::launch_dequant_nvfp4_to_bf16(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                                      ptr_or_dummy(w.amax, dummy), nv_amax_mode,
                                                      /*apply_global_scale=*/fold_scale_bf16, denom,
                                                      n0, n_cur, w.cols, w_slab.dev_ptr);
            } else if (is_mx) {
                kernels::launch_dequant_mxfp8_to_bf16(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                                      n0, n_cur, w.cols, w_slab.dev_ptr);
            }

            for (uint32_t m0 = 0u; m0 < num_rows; m0 += m_chunk) {
                const uint32_t m_cur = std::min(m_chunk, num_rows - m0);
                uint64_t cur_off = w_slab_bytes;

                DeviceView x_in = x.slice(static_cast<uint64_t>(m0) * row_w_b, static_cast<uint64_t>(m_cur) * row_w_b);
                if (do_gate) {
                    const uint64_t xg_bytes = align_up(static_cast<uint64_t>(m_cur) * row_w_b, kDeviceArenaAlign);
                    DeviceView g_sub = gate.slice(static_cast<uint64_t>(m0) * row_w_b, static_cast<uint64_t>(m_cur) * row_w_b);
                    DeviceView x_g   = pool.slice(cur_off, static_cast<uint64_t>(m_cur) * row_w_b);
                    cur_off += xg_bytes;
                    kernels::launch_apply_gate_bf16(hs, x_in.dev_ptr, g_sub.dev_ptr, x_g.dev_ptr, m_cur, w.cols);
                    x_in = x_g;
                }

                DeviceView y_m = y.slice(static_cast<uint64_t>(m0) * w.rows * out_elem_b,
                                         static_cast<uint64_t>(m_cur) * w.rows * out_elem_b);
                if (direct_single_gemm) {
                    if (f32_out) {
                        (void)blas.gemm_bf16_to_f32(s, x_in, w_slab, y_m, m_cur, n_cur, w.cols, false, true);
                    } else {
                        (void)blas.gemm_bf16_to_bf16(s, x_in, w_slab, y_m, m_cur, n_cur, w.cols, false, true);
                    }
                } else {
                    DeviceView slab_f32 = pool.slice(cur_off, static_cast<uint64_t>(m_cur) * n_cur * sizeof(float));
                    (void)blas.gemm_bf16_to_f32(s, x_in, w_slab, slab_f32, m_cur, n_cur, w.cols, false, true);
                    if (f32_out) {
                        kernels::launch_copy_scale_slab_f32(hs, slab_f32.dev_ptr, scale_ptr, scale_mode, denom,
                                                            m_cur, n_cur, w.rows, n0, y_m.dev_ptr);
                    } else {
                        kernels::launch_scale_f32_to_bf16(hs, slab_f32.dev_ptr, scale_ptr, scale_mode, denom,
                                                          m_cur, n_cur, w.rows, n0, n0, y_m.dev_ptr);
                    }
                }
            }
        }
        return;
    }

    // Wave32 IEEE-strict SIMT GEMV path (R = 1..16 or exact_rows = true -> 0-bit-diff rows_exact!)
    kernels::DenseGemvParams gp{};
    gp.num_rows    = num_rows;
    gp.out_rows    = w.rows;
    gp.in_cols     = w.cols;
    gp.cand_cap    = 0u;
    gp.outer_denom = effective_outer_denom(w);
    gp.flags       = (do_gate ? 1u : 0u)
                   | (is_aligned16(x) ? 2u : 0u)
                   | (is_aligned16(w.data) ? 4u : 0u)
                   | (is_aligned16(gate) ? 8u : 0u)
                   | ((w.amax.size >= static_cast<uint64_t>(w.rows) * sizeof(float)) ? 16u : 0u)
                   | ((w.scales.size >= static_cast<uint64_t>(w.rows) * sizeof(float)) ? 32u : 0u);

    const void* g_ptr = do_gate ? gate.dev_ptr : nullptr;

    // Phase 4: 1-Launch HipGraph-Safe Register-Direct `BM=16` BF16 WMMA for `B >= 8 && !exact_rows`
    // (covers batched decode `wo_proj`, `lm_head`, `w_r`, `w_sink` both eager and under HipGraph capture!).
    uint32_t wmma_qk = 0u;
    if (!exact_rows && (num_rows >= kBatchedWmmaMinRows) &&
        dense_wmma_quant_supported(w.quant_kind, w.cols, wmma_qk)) {
        if (wmma_qk == 3u) {
            kernels::launch_dense_wmma_bm16_nvfp4(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                                  ptr_or_dummy(w.amax, dummy), x.dev_ptr, g_ptr, y.dev_ptr, f32_out, gp);
        } else if (wmma_qk == 2u) {
            kernels::launch_dense_wmma_bm16_fp8(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                                x.dev_ptr, g_ptr, y.dev_ptr, f32_out, gp);
        } else if (wmma_qk == 1u) {
            kernels::launch_dense_wmma_bm16_p12(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                                x.dev_ptr, g_ptr, y.dev_ptr, f32_out, gp);
        } else {
            kernels::launch_dense_wmma_bm16_bf16(hs, w.data.dev_ptr, x.dev_ptr, g_ptr, y.dev_ptr, f32_out, gp);
        }
        return;
    }

    if (is_nvfp4(w.quant_kind)) {
        kernels::launch_dense_gemv_nvfp4(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                         ptr_or_dummy(w.amax, dummy), x.dev_ptr, g_ptr, y.dev_ptr, f32_out, gp);
    } else if (w.quant_kind == QuantKind::FP8_PerRow) {
        kernels::launch_dense_gemv_fp8(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                       x.dev_ptr, g_ptr, y.dev_ptr, f32_out, gp);
    } else if (w.quant_kind == QuantKind::P12_Lossless) {
        kernels::launch_dense_gemv_p12(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                       x.dev_ptr, g_ptr, y.dev_ptr, f32_out, gp);
    } else {
        kernels::launch_dense_gemv_bf16(hs, w.data.dev_ptr, x.dev_ptr, g_ptr, y.dev_ptr, f32_out, gp);
    }
}

// ============================================================================
// 3. `launch_in_proj` (Unified & Split Sensitive, SIMT + hipBLASLt Prefill)
// ============================================================================
void MoeDispatcher::launch_in_proj_prefill(HipStream& s, const InProjDispatch& p) {
    void* hs = s.native_handle();
    const DeviceView dummy = dummy_buf_.view();
    const DeviceView xk    = p.x_k.valid() ? p.x_k : p.x_q;
    const DeviceView xv    = p.x_v.valid() ? p.x_v : p.x_q;
    const DeviceView pool  = (p.scratch_deq.size >= deq_scratch_buf_.size())
                           ? p.scratch_deq
                           : deq_scratch_buf_.view();
    HipBlasLtContext& blas = device_->blaslt();

    struct Seg {
        uint32_t   row_off;
        uint32_t   rows;
        DeviceView x;
        DeviceView out;
    };

    auto run_deq_segments = [&](const QuantWeightView& w, uint32_t total_rows,
                                uint32_t amax_mode, const Seg* segs, uint32_t nsegs) {
        const uint32_t K = (w.cols > 0u) ? w.cols : kHiddenSize;
        const bool is_bf16 = (w.quant_kind == QuantKind::None);
        const bool is_p12  = (w.quant_kind == QuantKind::P12_Lossless);
        const bool is_fp8  = (w.quant_kind == QuantKind::FP8_PerRow);
        const bool is_nv   = is_nvfp4(w.quant_kind);
        const float denom  = effective_outer_denom(w);

        // Phase 6 (P0): Fold FP8 per-row/scalar scale & NVFP4 global scale directly into `dequant_*_to_bf16`
        // so ALL `in_proj` segments output BF16 directly via fast `gemm_bf16_to_bf16` (zero `scale_f32_to_bf16`,
        // zero F32 `tmp_f32` slab, zero `MT16x16x32` F32 hipBLASLt!).
        const bool spr = is_fp8 && (w.scales.size >= static_cast<uint64_t>(total_rows) * sizeof(float));

        // Phase 7: Opt-in `MAGNETO_BLASLT_FP8=1` direct FP8_E4M3 x FP8_E4M3 -> BF16 (`OUTER_VEC_32F`).
        // Quantizes each distinct input (`x_q`, `x_k`, `x_v`) ONCE and falls back seamlessly per-segment
        // if hipBLASLt declines a small N (e.g. N=24 sink).
        if (is_fp8 && env_blaslt_fp8_enabled() && ((K & 15u) == 0u) && w.scales.valid()) {
            const uint64_t x_fp8_b = align_up(static_cast<uint64_t>(p.num_rows) * K, kDeviceArenaAlign);
            const uint64_t x_sc_b  = align_up(static_cast<uint64_t>(p.num_rows) * sizeof(float), kDeviceArenaAlign);
            const uint64_t slot_b  = x_fp8_b + x_sc_b;
            if (3ULL * slot_b <= pool.size) {
                const void* q_src[3] = {nullptr, nullptr, nullptr};
                DeviceView  q_fp8[3]{};
                DeviceView  q_sc[3]{};
                uint32_t    q_cnt = 0u;

                auto get_quant_x = [&](const DeviceView& x_v, DeviceView& out_xf8, DeviceView& out_xsc) {
                    for (uint32_t j = 0u; j < q_cnt; ++j) {
                        if (q_src[j] == x_v.dev_ptr) {
                            out_xf8 = q_fp8[j];
                            out_xsc = q_sc[j];
                            return;
                        }
                    }
                    const uint64_t base = static_cast<uint64_t>(q_cnt) * slot_b;
                    q_src[q_cnt] = x_v.dev_ptr;
                    q_fp8[q_cnt] = pool.slice(base, static_cast<uint64_t>(p.num_rows) * K);
                    q_sc[q_cnt]  = pool.slice(base + x_fp8_b, static_cast<uint64_t>(p.num_rows) * sizeof(float));
                    kernels::launch_quantize_bf16_to_fp8_per_row(hs, x_v.dev_ptr,
                                                                 q_fp8[q_cnt].dev_ptr, q_sc[q_cnt].dev_ptr,
                                                                 p.num_rows, K);
                    out_xf8 = q_fp8[q_cnt];
                    out_xsc = q_sc[q_cnt];
                    ++q_cnt;
                };

                const uint64_t fb_base = 3ULL * slot_b;
                for (uint32_t i = 0u; i < nsegs; ++i) {
                    const Seg& sg = segs[i];
                    if (sg.rows == 0u || !sg.out.valid()) continue;
                    DeviceView xf8, xsc;
                    get_quant_x(sg.x, xf8, xsc);
                    DeviceView w_seg  = w.data.slice(static_cast<uint64_t>(sg.row_off) * K,
                                                     static_cast<uint64_t>(sg.rows) * K);
                    DeviceView ws_seg = spr
                                      ? w.scales.slice(static_cast<uint64_t>(sg.row_off) * sizeof(float),
                                                       static_cast<uint64_t>(sg.rows) * sizeof(float))
                                      : w.scales.slice(0ULL, sizeof(float));
                    if (!blas.gemm_fp8_to_bf16(s, xf8, w_seg, xsc, ws_seg, sg.out,
                                               p.num_rows, sg.rows, K, false, true).ok()) {
                        // Seamless BF16 fallback for small/unaligned segment (e.g. N=24 sink).
                        const uint64_t seg_bf_b = static_cast<uint64_t>(sg.rows) * K * sizeof(uint16_t);
                        DeviceView w_fb = pool.slice(fb_base, seg_bf_b);
                        kernels::launch_dequant_fp8_to_bf16(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                                            spr, /*apply_scale=*/true,
                                                            sg.row_off, sg.rows, K, w_fb.dev_ptr);
                        (void)blas.gemm_bf16_to_bf16(s, sg.x, w_fb, sg.out, p.num_rows, sg.rows, K, false, true);
                    }
                }
                return;
            }
        }

        DeviceView w_bf16 = w.data;
        if (!is_bf16) {
            w_bf16 = pool.slice(0ULL, static_cast<uint64_t>(total_rows) * K * sizeof(uint16_t));
            if (is_p12) {
                kernels::launch_dequant_p12_to_bf16(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                                    total_rows, 0u, total_rows, K, w_bf16.dev_ptr);
            } else if (is_fp8) {
                kernels::launch_dequant_fp8_to_bf16(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                                    spr, /*apply_scale=*/true,
                                                    0u, total_rows, K, w_bf16.dev_ptr);
            } else if (is_nv) {
                kernels::launch_dequant_nvfp4_to_bf16(hs, w.data.dev_ptr, ptr_or_dummy(w.scales, dummy),
                                                      ptr_or_dummy(w.amax, dummy), amax_mode,
                                                      /*apply_global_scale=*/true, denom,
                                                      0u, total_rows, K, w_bf16.dev_ptr);
            }
        }

        const uint64_t x_row_b = static_cast<uint64_t>(K) * sizeof(uint16_t);
        for (uint32_t i = 0u; i < nsegs; ++i) {
            const Seg& sg = segs[i];
            if (sg.rows == 0u || !sg.out.valid()) continue;
            DeviceView w_seg = w_bf16.slice(static_cast<uint64_t>(sg.row_off) * x_row_b,
                                            static_cast<uint64_t>(sg.rows) * x_row_b);
            (void)blas.gemm_bf16_to_bf16(s, sg.x, w_seg, sg.out, p.num_rows, sg.rows, K, false, true);
        }
    };

    if (!p.split_sensitive) {
        const uint32_t total_rows = p.is_full_layer ? kInProjGlobalRows : kInProjLocalRows;
        uint32_t amax_mode = 0u;
        if (p.w_unified.amax.size >= static_cast<uint64_t>(total_rows) * sizeof(float)) amax_mode = 2u;
        const Seg segs[8] = {
            {0u,    3072u, p.x_q, p.out_q},
            {3072u,  384u, p.x_q, p.out_r},
            {3456u, 3072u, p.x_q, p.out_gate},
            {6528u,   24u, p.x_q, p.out_sink},
            {6552u, 1024u, xk,    p.out_k},
            {7576u, 1024u, xv,    p.out_v},
            {8600u,   32u, xk,    p.out_k_taps},
            {8632u,   32u, xv,    p.out_v_taps},
        };
        run_deq_segments(p.w_unified, total_rows, amax_mode, segs, p.is_full_layer ? 8u : 6u);
        return;
    }

    // Split sensitive path: w_main [8192] + w_r [384] + w_sink [24] [+ w_kv_taps [64]]
    if (p.w_main.data.valid()) {
        uint32_t amax_mode = 0u;
        if (p.w_main.amax.size >= static_cast<uint64_t>(kInProjMainRows) * sizeof(float)) amax_mode = 2u;
        else if (p.w_main.amax.size >= 4ULL * sizeof(float)) amax_mode = 1u;
        const Seg main_segs[4] = {
            {0u,    3072u, p.x_q, p.out_q},
            {3072u, 3072u, p.x_q, p.out_gate},
            {6144u, 1024u, xk,    p.out_k},
            {7168u, 1024u, xv,    p.out_v},
        };
        run_deq_segments(p.w_main, kInProjMainRows, amax_mode, main_segs, 4u);
    }

    if (p.w_r.data.valid() && p.out_r.valid()) {
        QuantWeightView wr = p.w_r;
        if (wr.rows == 0u) wr.rows = kRDim;
        if (wr.cols == 0u) wr.cols = kHiddenSize;
        launch_dense_linear(s, wr, p.x_q, DeviceView{}, p.out_r, p.scratch_deq, p.num_rows, false, false, false);
    }
    if (p.w_sink.data.valid() && p.out_sink.valid()) {
        QuantWeightView ws = p.w_sink;
        if (ws.rows == 0u) ws.rows = kNumQHeads;
        if (ws.cols == 0u) ws.cols = kHiddenSize;
        launch_dense_linear(s, ws, p.x_q, DeviceView{}, p.out_sink, p.scratch_deq, p.num_rows, false, false, false);
    }
    if (p.is_full_layer && p.w_kv_taps.data.valid()) {
        uint32_t amax_mode = (p.w_kv_taps.amax.size >= 64ULL * sizeof(float)) ? 2u : 0u;
        const Seg tap_segs[2] = {
            {0u,  32u, xk, p.out_k_taps},
            {32u, 32u, xv, p.out_v_taps},
        };
        run_deq_segments(p.w_kv_taps, 64u, amax_mode, tap_segs, 2u);
    }
}

void MoeDispatcher::launch_in_proj(HipStream& s, const InProjDispatch& p) {
    if (p.num_rows == 0u) return;

    uint32_t ip_wmma_qk = 0u;
    const QuantWeightView& ip_w0 = p.split_sensitive ? (p.w_main.data.valid() ? p.w_main : p.w_r) : p.w_unified;
    const uint32_t ip_cols0      = (ip_w0.cols > 0u) ? ip_w0.cols : kHiddenSize;
    const bool can_ip_wmma = !p.exact_rows && (ip_w0.quant_kind != QuantKind::None) &&
                             (p.num_rows >= kBatchedWmmaMinRows) && (p.num_rows <= kDenseWmmaMaxRows) &&
                             dense_wmma_quant_supported(ip_w0.quant_kind, ip_cols0, ip_wmma_qk);
    const bool use_blaslt = !p.exact_rows && !can_ip_wmma && (p.num_rows >= kPrefillMinRows) &&
                            (device_ != nullptr) && !s.is_capturing();
    if (use_blaslt) {
        launch_in_proj_prefill(s, p);
        return;
    }

    void* hs = s.native_handle();
    const DeviceView dummy = dummy_buf_.view();
    const DeviceView xk    = p.x_k.valid() ? p.x_k : p.x_q;
    const DeviceView xv    = p.x_v.valid() ? p.x_v : p.x_q;

    if (!p.split_sensitive) {
        const uint32_t total_rows = p.is_full_layer ? kInProjGlobalRows : kInProjLocalRows;
        const uint32_t in_cols    = (p.w_unified.cols > 0u) ? p.w_unified.cols : kHiddenSize;
        const uint32_t amax_mode  = (p.w_unified.amax.size >= static_cast<uint64_t>(total_rows) * sizeof(float)) ? 2u : 0u;
        const bool spr            = (p.w_unified.scales.size >= static_cast<uint64_t>(total_rows) * sizeof(float));

        kernels::InProjParams ip{};
        ip.num_rows       = p.num_rows;
        ip.in_cols        = in_cols;
        ip.total_out_rows = total_rows;
        ip.outer_denom    = effective_outer_denom(p.w_unified);
        ip.flags          = (p.is_full_layer ? 1u : 0u)
                          | (is_aligned16(p.x_q) ? 2u : 0u)
                          | (is_aligned16(xk) ? 4u : 0u)
                          | (is_aligned16(xv) ? 8u : 0u)
                          | (is_aligned16(p.w_unified.data) ? 16u : 0u)
                          | (amax_mode << 5)
                          | (spr ? 128u : 0u);

        uint32_t qk_code = 0u;
        if (!p.exact_rows && (p.num_rows >= kBatchedWmmaMinRows) &&
            dense_wmma_quant_supported(p.w_unified.quant_kind, in_cols, qk_code)) {
            kernels::launch_inproj_unified_wmma_bm16(
                hs, qk_code,
                p.w_unified.data.dev_ptr,
                ptr_or_dummy(p.w_unified.scales, dummy),
                ptr_or_dummy(p.w_unified.amax, dummy),
                p.x_q.dev_ptr, xk.dev_ptr, xv.dev_ptr,
                mut_ptr_or_dummy(p.out_q, dummy),
                mut_ptr_or_dummy(p.out_r, dummy),
                mut_ptr_or_dummy(p.out_gate, dummy),
                mut_ptr_or_dummy(p.out_sink, dummy),
                mut_ptr_or_dummy(p.out_k, dummy),
                mut_ptr_or_dummy(p.out_v, dummy),
                mut_ptr_or_dummy(p.out_k_taps, dummy),
                mut_ptr_or_dummy(p.out_v_taps, dummy),
                ip);
            return;
        }

        kernels::launch_inproj_unified_simt(
            hs, p.w_unified.quant_kind,
            p.w_unified.data.dev_ptr,
            ptr_or_dummy(p.w_unified.scales, dummy),
            ptr_or_dummy(p.w_unified.amax, dummy),
            p.x_q.dev_ptr, xk.dev_ptr, xv.dev_ptr,
            mut_ptr_or_dummy(p.out_q, dummy),
            mut_ptr_or_dummy(p.out_r, dummy),
            mut_ptr_or_dummy(p.out_gate, dummy),
            mut_ptr_or_dummy(p.out_sink, dummy),
            mut_ptr_or_dummy(p.out_k, dummy),
            mut_ptr_or_dummy(p.out_v, dummy),
            mut_ptr_or_dummy(p.out_k_taps, dummy),
            mut_ptr_or_dummy(p.out_v_taps, dummy),
            ip);
        return;
    }

    // Split sensitive path (BM=16 WMMA when `B >= 8 && !exact_rows`, else strict 0-bit-diff SIMT)
    if (p.w_main.data.valid()) {
        const uint32_t in_cols = (p.w_main.cols > 0u) ? p.w_main.cols : kHiddenSize;
        uint32_t amax_mode = 0u;
        if (p.w_main.amax.size >= static_cast<uint64_t>(kInProjMainRows) * sizeof(float)) amax_mode = 2u;
        else if (p.w_main.amax.size >= 4ULL * sizeof(float)) amax_mode = 1u;
        const bool spr = (p.w_main.scales.size >= static_cast<uint64_t>(kInProjMainRows) * sizeof(float));

        kernels::InProjParams ip{};
        ip.num_rows       = p.num_rows;
        ip.in_cols        = in_cols;
        ip.total_out_rows = kInProjMainRows;
        ip.outer_denom    = effective_outer_denom(p.w_main);
        ip.flags          = (p.is_full_layer ? 1u : 0u)
                          | (is_aligned16(p.x_q) ? 2u : 0u)
                          | (is_aligned16(xk) ? 4u : 0u)
                          | (is_aligned16(xv) ? 8u : 0u)
                          | (is_aligned16(p.w_main.data) ? 16u : 0u)
                          | (amax_mode << 5)
                          | (spr ? 128u : 0u);

        uint32_t qk_code = 0u;
        if (!p.exact_rows && (p.num_rows >= kBatchedWmmaMinRows) &&
            dense_wmma_quant_supported(p.w_main.quant_kind, in_cols, qk_code)) {
            kernels::launch_inproj_main_wmma_bm16(
                hs, qk_code,
                p.w_main.data.dev_ptr,
                ptr_or_dummy(p.w_main.scales, dummy),
                ptr_or_dummy(p.w_main.amax, dummy),
                p.x_q.dev_ptr, xk.dev_ptr, xv.dev_ptr,
                mut_ptr_or_dummy(p.out_q, dummy),
                mut_ptr_or_dummy(p.out_gate, dummy),
                mut_ptr_or_dummy(p.out_k, dummy),
                mut_ptr_or_dummy(p.out_v, dummy),
                ip);
        } else {
            kernels::launch_inproj_main_simt(
                hs, p.w_main.quant_kind,
                p.w_main.data.dev_ptr,
                ptr_or_dummy(p.w_main.scales, dummy),
                ptr_or_dummy(p.w_main.amax, dummy),
                p.x_q.dev_ptr, xk.dev_ptr, xv.dev_ptr,
                mut_ptr_or_dummy(p.out_q, dummy),
                mut_ptr_or_dummy(p.out_gate, dummy),
                mut_ptr_or_dummy(p.out_k, dummy),
                mut_ptr_or_dummy(p.out_v, dummy),
                ip);
        }
    }

    bool rsink_fused = false;
    bool taps_fused  = false;
    if (p.w_r.data.valid() && p.out_r.valid() && p.w_sink.data.valid() && p.out_sink.valid() &&
        (p.w_r.quant_kind == p.w_sink.quant_kind)) {
        const uint32_t wr_rows = (p.w_r.rows > 0u) ? p.w_r.rows : kRDim;
        const uint32_t ws_rows = (p.w_sink.rows > 0u) ? p.w_sink.rows : kNumQHeads;
        const uint32_t wr_cols = (p.w_r.cols > 0u) ? p.w_r.cols : kHiddenSize;
        const uint32_t ws_cols = (p.w_sink.cols > 0u) ? p.w_sink.cols : kHiddenSize;
        const bool can_fuse_taps = p.is_full_layer && p.w_kv_taps.data.valid() &&
                                   p.out_k_taps.valid() && p.out_v_taps.valid() &&
                                   (p.w_kv_taps.quant_kind == p.w_r.quant_kind) &&
                                   ((p.w_kv_taps.rows == 0u) || (p.w_kv_taps.rows == 64u)) &&
                                   ((p.w_kv_taps.cols == 0u) || (p.w_kv_taps.cols == wr_cols));
        const uint32_t x_flags = (is_aligned16(p.x_q) ? 2u : 0u)
                               | (is_aligned16(xk) ? 4u : 0u)
                               | (is_aligned16(xv) ? 8u : 0u);
        const uint32_t wr_flags = (is_aligned16(p.w_r.data) ? 4u : 0u)
                                | ((p.w_r.amax.size >= static_cast<uint64_t>(wr_rows) * sizeof(float)) ? 16u : 0u)
                                | ((p.w_r.scales.size >= static_cast<uint64_t>(wr_rows) * sizeof(float)) ? 32u : 0u);
        const uint32_t ws_flags = (is_aligned16(p.w_sink.data) ? 4u : 0u)
                                | ((p.w_sink.amax.size >= static_cast<uint64_t>(ws_rows) * sizeof(float)) ? 16u : 0u)
                                | ((p.w_sink.scales.size >= static_cast<uint64_t>(ws_rows) * sizeof(float)) ? 32u : 0u);
        const uint32_t wt_flags = can_fuse_taps
                                ? ((is_aligned16(p.w_kv_taps.data) ? 4u : 0u)
                                   | ((p.w_kv_taps.amax.size >= 64ULL * sizeof(float)) ? 16u : 0u)
                                   | ((p.w_kv_taps.scales.size >= 64ULL * sizeof(float)) ? 32u : 0u))
                                : 0u;
        const float wt_denom = can_fuse_taps ? effective_outer_denom(p.w_kv_taps) : 1.0f;

        uint32_t rs_qk = 0u;
        if (wr_rows == kRDim && ws_rows == kNumQHeads && wr_cols == ws_cols) {
            if (!p.exact_rows && (p.num_rows >= kBatchedWmmaMinRows) && (p.num_rows <= kDenseWmmaMaxRows) &&
                dense_wmma_quant_supported(p.w_r.quant_kind, wr_cols, rs_qk)) {
                kernels::launch_inproj_r_sink_wmma(
                    hs, rs_qk,
                    p.w_r.data.dev_ptr, ptr_or_dummy(p.w_r.scales, dummy), ptr_or_dummy(p.w_r.amax, dummy),
                    wr_flags, effective_outer_denom(p.w_r),
                    p.w_sink.data.dev_ptr, ptr_or_dummy(p.w_sink.scales, dummy), ptr_or_dummy(p.w_sink.amax, dummy),
                    ws_flags, effective_outer_denom(p.w_sink),
                    can_fuse_taps ? p.w_kv_taps.data.dev_ptr : dummy.dev_ptr,
                    can_fuse_taps ? ptr_or_dummy(p.w_kv_taps.scales, dummy) : dummy.dev_ptr,
                    can_fuse_taps ? ptr_or_dummy(p.w_kv_taps.amax, dummy) : dummy.dev_ptr,
                    wt_flags, wt_denom, can_fuse_taps,
                    p.x_q.dev_ptr, xk.dev_ptr, xv.dev_ptr,
                    p.out_r.dev_ptr, p.out_sink.dev_ptr,
                    mut_ptr_or_dummy(p.out_k_taps, dummy),
                    mut_ptr_or_dummy(p.out_v_taps, dummy),
                    p.num_rows, wr_cols, x_flags);
                rsink_fused = true;
                taps_fused  = can_fuse_taps;
            } else if ((p.num_rows <= kDenseWmmaMaxRows) &&
                       (p.w_r.quant_kind == QuantKind::None ||
                        p.w_r.quant_kind == QuantKind::P12_Lossless ||
                        p.w_r.quant_kind == QuantKind::FP8_PerRow ||
                        p.w_r.quant_kind == QuantKind::NVFP4_G16 ||
                        p.w_r.quant_kind == QuantKind::NVFP4_AWQ_GPTQ)) {
                // Phase 6: Fuse c=1/R<=64 exact SIMT `w_r + w_sink [+ w_kv_taps]` into ONE launch!
                // Eliminates 56-104 kernel launches/step with guaranteed 0-bit-diff `rows_exact`.
                kernels::launch_inproj_aux_simt(
                    hs, p.w_r.quant_kind,
                    p.w_r.data.dev_ptr, ptr_or_dummy(p.w_r.scales, dummy), ptr_or_dummy(p.w_r.amax, dummy),
                    wr_flags, effective_outer_denom(p.w_r),
                    p.w_sink.data.dev_ptr, ptr_or_dummy(p.w_sink.scales, dummy), ptr_or_dummy(p.w_sink.amax, dummy),
                    ws_flags, effective_outer_denom(p.w_sink),
                    can_fuse_taps ? p.w_kv_taps.data.dev_ptr : dummy.dev_ptr,
                    can_fuse_taps ? ptr_or_dummy(p.w_kv_taps.scales, dummy) : dummy.dev_ptr,
                    can_fuse_taps ? ptr_or_dummy(p.w_kv_taps.amax, dummy) : dummy.dev_ptr,
                    wt_flags, wt_denom, can_fuse_taps,
                    p.x_q.dev_ptr, xk.dev_ptr, xv.dev_ptr,
                    p.out_r.dev_ptr, p.out_sink.dev_ptr,
                    mut_ptr_or_dummy(p.out_k_taps, dummy),
                    mut_ptr_or_dummy(p.out_v_taps, dummy),
                    p.num_rows, wr_cols, x_flags);
                rsink_fused = true;
                taps_fused  = can_fuse_taps;
            }
        }
    }
    if (!rsink_fused) {
        if (p.w_r.data.valid() && p.out_r.valid()) {
            QuantWeightView wr = p.w_r;
            if (wr.rows == 0u) wr.rows = kRDim;
            if (wr.cols == 0u) wr.cols = kHiddenSize;
            launch_dense_linear(s, wr, p.x_q, DeviceView{}, p.out_r, DeviceView{}, p.num_rows, false, false, p.exact_rows);
        }
        if (p.w_sink.data.valid() && p.out_sink.valid()) {
            QuantWeightView ws = p.w_sink;
            if (ws.rows == 0u) ws.rows = kNumQHeads;
            if (ws.cols == 0u) ws.cols = kHiddenSize;
            launch_dense_linear(s, ws, p.x_q, DeviceView{}, p.out_sink, DeviceView{}, p.num_rows, false, false, p.exact_rows);
        }
    }
    if (!taps_fused && p.is_full_layer && p.w_kv_taps.data.valid()) {
        const uint32_t in_cols   = (p.w_kv_taps.cols > 0u) ? p.w_kv_taps.cols : kHiddenSize;
        const uint32_t amax_mode = (p.w_kv_taps.amax.size >= 64ULL * sizeof(float)) ? 2u : 0u;
        const bool spr           = (p.w_kv_taps.scales.size >= 64ULL * sizeof(float));

        kernels::InProjParams tp{};
        tp.num_rows       = p.num_rows;
        tp.in_cols        = in_cols;
        tp.total_out_rows = 64u;
        tp.outer_denom    = effective_outer_denom(p.w_kv_taps);
        tp.flags          = 1u
                          | (is_aligned16(xk) ? 4u : 0u)
                          | (is_aligned16(xv) ? 8u : 0u)
                          | (is_aligned16(p.w_kv_taps.data) ? 16u : 0u)
                          | (amax_mode << 5)
                          | (spr ? 128u : 0u);

        kernels::launch_kv_taps_simt(
            hs, p.w_kv_taps.quant_kind,
            p.w_kv_taps.data.dev_ptr,
            ptr_or_dummy(p.w_kv_taps.scales, dummy),
            ptr_or_dummy(p.w_kv_taps.amax, dummy),
            xk.dev_ptr, xv.dev_ptr,
            mut_ptr_or_dummy(p.out_k_taps, dummy),
            mut_ptr_or_dummy(p.out_v_taps, dummy),
            tp);
    }
}

// ============================================================================
// 4. `launch_wo_proj`
// ============================================================================
void MoeDispatcher::launch_wo_proj(HipStream& s, const WoProjDispatch& p) {
    if (p.num_rows == 0u) return;
    QuantWeightView wo = p.w_o;
    if (wo.rows == 0u) wo.rows = kHiddenSize;
    if (wo.cols == 0u) wo.cols = kQDim;
    launch_dense_linear(s, wo, p.attn_out, p.gate, p.out_proj, p.scratch_deq,
                        p.num_rows, /*f32_out=*/false, p.fuse_gate, p.exact_rows);
}

// ============================================================================
// 5. MoE Experts (`launch_moe` & `launch_moe_fused_tail`)
// ============================================================================
void MoeDispatcher::launch_moe_simt_slice(HipStream& s,
                                          const DeviceView& mlp_in,
                                          const DeviceView& expert_ids,
                                          const DeviceView& expert_wts,
                                          const QuantWeightView& w13,
                                          const QuantWeightView& w2,
                                          const DeviceView& union_table_in,
                                          const DeviceView& d_u_count_in,
                                          const DeviceView& scratch_mid,
                                          const DeviceView& out_moe,
                                          const DeviceView& mlp_sconv_w,
                                          const DeviceView& mlp_conv_ring,
                                          const DeviceView& attn_out,
                                          const DeviceView& blocks,
                                          const DeviceView& partial,
                                          const DeviceView& step_params,
                                          uint32_t num_rows,
                                          uint32_t num_experts,
                                          uint32_t topk,
                                          uint32_t hidden_size,
                                          uint32_t inter_size,
                                          uint32_t pos0,
                                          uint32_t ring_rows,
                                          uint32_t num_blocks,
                                          bool is_block_first,
                                          bool fuse_tail,
                                          bool union_has_header) {
    void* hs = s.native_handle();
    const DeviceView dummy = dummy_buf_.view();
    const bool is_exl3_m   = is_exl3(w13.quant_kind) || is_exl3(w2.quant_kind);
    const bool is_mx       = (w13.quant_kind == QuantKind::MXFP8_G32);
    const uint32_t R       = std::min(num_rows, 16u);

    const uint64_t mid_bytes   = static_cast<uint64_t>(R) * topk * inter_size * sizeof(uint16_t);
    const uint64_t ypair_bytes = static_cast<uint64_t>(R) * topk * hidden_size * sizeof(uint16_t);

    DeviceView mid_view = scratch_mid.valid()
                        ? scratch_mid.slice(0ULL, std::min(scratch_mid.size, mid_bytes))
                        : deq_scratch_buf_.view(0ULL, mid_bytes);
    DeviceView yp_view  = (scratch_mid.size >= mid_bytes + ypair_bytes)
                        ? scratch_mid.slice(mid_bytes, ypair_bytes)
                        : ((ypair_bytes <= (kAuxExl3XrotSimtBase - kAuxYpairSimtBase))
                               ? aux_buf_.view(kAuxYpairSimtBase, ypair_bytes)
                               : deq_scratch_buf_.view(align_up(mid_bytes, kDeviceArenaAlign), ypair_bytes));

    const bool has_tree_conv = fuse_tail && tree_active_ && (R == tree_rows_) && (R >= 2u) && (R <= 16u);
    const uint32_t base_tail_flags = (fuse_tail ? 1u : 0u)
                                   | (is_block_first ? 2u : 0u)
                                   | (has_tree_conv ? 32u : 0u)
                                   | (union_has_header ? 64u : 0u);

    if (is_exl3_m) {
        const uint32_t k_w13 = exl3_k_bits(w13.quant_kind);
        const uint32_t k_w2  = exl3_k_bits(w2.quant_kind);

        kernels::Exl3SimtParams ep{};
        ep.num_rows    = R;
        ep.num_experts = num_experts;
        ep.topk        = topk;
        ep.hidden_size = hidden_size;
        ep.inter_size  = inter_size;
        ep.pos0        = pos0;
        ep.ring_rows   = ring_rows;
        ep.num_blocks  = num_blocks;
        ep.gate_cap    = kMlpGateSoftcap;
        ep.up_cap      = kMlpUpSoftcap;
        if (has_tree_conv) {
            for (uint32_t i = 0u; i < 4u; ++i) ep.tree_parent[i] = tree_parent_pk_[i];
        }

        if (R == 1u) {
            ep.flags = base_tail_flags;
            const uint64_t xrot_bytes = 2ULL * static_cast<uint64_t>(hidden_size) * sizeof(uint16_t);
            const uint64_t sk_elems   = std::max<uint64_t>(
                static_cast<uint64_t>(topk) * 2ULL * inter_size,
                static_cast<uint64_t>(topk) * hidden_size);
            const uint64_t sk_bytes   = sk_elems * 4ULL * sizeof(float);
            const bool use_prerot_sk  = ((hidden_size & 127u) == 0u) && ((inter_size & 127u) == 0u) &&
                                        (xrot_bytes <= (kAuxPrefillMeta - kAuxExl3XrotSimtBase)) &&
                                        (sk_bytes <= (kAuxBufBytes - kAuxExl3SplitKBase));
            if (use_prerot_sk) {
                DeviceView xrot_view = aux_buf_.view(kAuxExl3XrotSimtBase, xrot_bytes);
                DeviceView sk_view   = aux_buf_.view(kAuxExl3SplitKBase, sk_bytes);
                // Phase 4: Rotate x ONCE (~1.5 us, 1 wave/WG) + SK=4 zero-LDS Split-K (576 WGs = 9.0/CU exact, 0-bit-diff!)
                kernels::launch_exl3_had128_in_dual_f16(
                    hs, mlp_in.dev_ptr, ptr_or_dummy(w13.amax, dummy), xrot_view.dev_ptr, 1u, hidden_size);
                kernels::launch_exl3_moe_w13_r1_prerot(
                    hs, xrot_view.dev_ptr, expert_ids.dev_ptr, expert_wts.dev_ptr,
                    w13.data.dev_ptr, ptr_or_dummy(w13.scales, dummy), ptr_or_dummy(w2.amax, dummy),
                    sk_view.dev_ptr, mid_view.dev_ptr, k_w13, ep);
                kernels::launch_exl3_moe_w2_r1_splitk(
                    hs, mid_view.dev_ptr, expert_ids.dev_ptr,
                    w2.data.dev_ptr, ptr_or_dummy(w2.scales, dummy),
                    sk_view.dev_ptr, yp_view.dev_ptr, k_w2, ep);
            } else {
                kernels::launch_exl3_moe_w13_r1(
                    hs, mlp_in.dev_ptr, ptr_or_dummy(w13.amax, dummy),
                    expert_ids.dev_ptr, expert_wts.dev_ptr,
                    w13.data.dev_ptr, ptr_or_dummy(w13.scales, dummy),
                    ptr_or_dummy(w2.amax, dummy), mid_view.dev_ptr, k_w13, ep);
                kernels::launch_exl3_moe_w2_r1(
                    hs, mid_view.dev_ptr, expert_ids.dev_ptr,
                    w2.data.dev_ptr, ptr_or_dummy(w2.scales, dummy),
                    yp_view.dev_ptr, k_w2, ep);
            }
        } else {
            DeviceView u_tbl = union_table_in;
            DeviceView u_cnt = d_u_count_in;
            bool u_has_hdr   = union_has_header;
            if (!u_tbl.valid()) {
                const uint32_t slot = (ring_idx_++) & 7u;
                const uint64_t base = kAuxUnionRingBase + static_cast<uint64_t>(slot) * 4096ULL;
                u_tbl     = aux_buf_.view(base, 3088ULL);
                u_cnt     = aux_buf_.view(base + 3104ULL, sizeof(uint32_t));
                u_has_hdr = true;
                kernels::launch_moe_build_union(hs, expert_ids.dev_ptr, u_tbl.dev_ptr, u_cnt.dev_ptr,
                                                R, num_experts, topk);
            }
            const uint32_t u_max    = std::min<uint32_t>(128u, R * topk);
            const uint32_t hdr_flag = u_has_hdr ? 64u : 0u;
            ep.flags = (base_tail_flags & ~64u) | hdr_flag;

            const uint64_t xrot_bytes = 2ULL * static_cast<uint64_t>(R) * hidden_size * sizeof(uint16_t);
            DeviceView xrot_view = (xrot_bytes <= (kAuxPrefillMeta - kAuxExl3XrotSimtBase))
                                 ? aux_buf_.view(kAuxExl3XrotSimtBase, xrot_bytes)
                                 : deq_scratch_buf_.view(
                                       align_up(mid_bytes, kDeviceArenaAlign) + align_up(ypair_bytes, kDeviceArenaAlign),
                                       xrot_bytes);

            kernels::launch_exl3_had128_in_dual_f16(
                hs, mlp_in.dev_ptr, ptr_or_dummy(w13.amax, dummy), xrot_view.dev_ptr, R, hidden_size);
            kernels::launch_exl3_moe_w13_union(
                hs, xrot_view.dev_ptr, expert_wts.dev_ptr,
                u_tbl.dev_ptr, u_cnt.valid() ? u_cnt.dev_ptr : nullptr,
                w13.data.dev_ptr, ptr_or_dummy(w13.scales, dummy),
                ptr_or_dummy(w2.amax, dummy), mid_view.dev_ptr, k_w13, u_max, ep);
            kernels::launch_exl3_moe_w2_union(
                hs, mid_view.dev_ptr,
                u_tbl.dev_ptr, u_cnt.valid() ? u_cnt.dev_ptr : nullptr,
                w2.data.dev_ptr, ptr_or_dummy(w2.scales, dummy),
                yp_view.dev_ptr, k_w2, u_max, ep);
        }

        kernels::launch_exl3_moe_gather_tail(
            hs, yp_view.dev_ptr, expert_ids.dev_ptr,
            mut_ptr_or_dummy(out_moe, dummy),
            ptr_or_dummy(mlp_sconv_w, dummy),
            mut_ptr_or_dummy(mlp_conv_ring, dummy),
            ptr_or_dummy(attn_out, dummy),
            mut_ptr_or_dummy(blocks, dummy),
            mut_ptr_or_dummy(partial, dummy),
            step_params.valid() ? step_params.dev_ptr : nullptr,
            ep);
        return;
    }

    kernels::MoeSimtParams sp{};
    sp.num_rows    = R;
    sp.num_experts = num_experts;
    sp.topk        = topk;
    sp.hidden_size = hidden_size;
    sp.inter_size  = inter_size;
    sp.pos0        = pos0;
    sp.ring_rows   = ring_rows;
    sp.num_blocks  = num_blocks;
    sp.outer_denom = effective_outer_denom(w13);
    sp.gate_cap    = kMlpGateSoftcap;
    sp.up_cap      = kMlpUpSoftcap;
    if (has_tree_conv) {
        for (uint32_t i = 0u; i < 4u; ++i) sp.tree_parent[i] = tree_parent_pk_[i];
    }

    const bool amax_pair = (!is_mx) && (w13.amax.size >= static_cast<uint64_t>(num_experts) * 2ULL * sizeof(float));

    if (R == 1u) {
        sp.flags = base_tail_flags
                 | (is_aligned16(mlp_in) ? 4u : 0u)
                 | (is_aligned16(w13.data) ? 8u : 0u)
                 | (amax_pair ? 16u : 0u);
        if (is_mx) {
            kernels::launch_mx_moe_w13_r1(hs, mlp_in.dev_ptr, expert_ids.dev_ptr, expert_wts.dev_ptr,
                                          w13.data.dev_ptr, ptr_or_dummy(w13.scales, dummy), mid_view.dev_ptr, sp);
        } else {
            kernels::launch_nv_moe_w13_r1(hs, mlp_in.dev_ptr, expert_ids.dev_ptr, expert_wts.dev_ptr,
                                          w13.data.dev_ptr, ptr_or_dummy(w13.scales, dummy),
                                          ptr_or_dummy(w13.amax, dummy), mid_view.dev_ptr, sp);
        }

        sp.flags       = base_tail_flags | (is_aligned16(mid_view) ? 4u : 0u) | (is_aligned16(w2.data) ? 8u : 0u);
        sp.outer_denom = effective_outer_denom(w2);
        if (is_mx) {
            kernels::launch_mx_moe_w2_r1(hs, mid_view.dev_ptr, expert_ids.dev_ptr,
                                         w2.data.dev_ptr, ptr_or_dummy(w2.scales, dummy), yp_view.dev_ptr, sp);
        } else {
            kernels::launch_nv_moe_w2_r1(hs, mid_view.dev_ptr, expert_ids.dev_ptr,
                                         w2.data.dev_ptr, ptr_or_dummy(w2.scales, dummy),
                                         ptr_or_dummy(w2.amax, dummy), yp_view.dev_ptr, sp);
        }
    } else {
        DeviceView u_tbl  = union_table_in;
        DeviceView u_cnt  = d_u_count_in;
        bool u_has_hdr    = union_has_header;
        if (!u_tbl.valid()) {
            const uint32_t slot = (ring_idx_++) & 7u;
            const uint64_t base = kAuxUnionRingBase + static_cast<uint64_t>(slot) * 4096ULL;
            u_tbl     = aux_buf_.view(base, 3088ULL);
            u_cnt     = aux_buf_.view(base + 3104ULL, sizeof(uint32_t));
            u_has_hdr = true;
            kernels::launch_moe_build_union(hs, expert_ids.dev_ptr, u_tbl.dev_ptr, u_cnt.dev_ptr,
                                            R, num_experts, topk);
        }
        // Note: `moe_build_union_kernel` emits duplicate-expert overflow entries beyond `num_experts`
        // (up to `min(128, R * topk)` total entries), so `u_max` MUST NOT clamp to `num_experts`!
        const uint32_t u_max = std::min<uint32_t>(128u, R * topk);
        const uint32_t hdr_flag = u_has_hdr ? 64u : 0u;

        sp.flags = (base_tail_flags & ~64u) | hdr_flag
                 | (is_aligned16(mlp_in) ? 4u : 0u)
                 | (is_aligned16(w13.data) ? 8u : 0u)
                 | (amax_pair ? 16u : 0u);
        if (is_mx) {
            kernels::launch_mx_moe_w13_union(hs, mlp_in.dev_ptr, expert_wts.dev_ptr,
                                             u_tbl.dev_ptr, u_cnt.valid() ? u_cnt.dev_ptr : nullptr,
                                             w13.data.dev_ptr, ptr_or_dummy(w13.scales, dummy),
                                             mid_view.dev_ptr, u_max, sp);
        } else {
            kernels::launch_nv_moe_w13_union(hs, mlp_in.dev_ptr, expert_wts.dev_ptr,
                                             u_tbl.dev_ptr, u_cnt.valid() ? u_cnt.dev_ptr : nullptr,
                                             w13.data.dev_ptr, ptr_or_dummy(w13.scales, dummy),
                                             ptr_or_dummy(w13.amax, dummy), mid_view.dev_ptr, u_max, sp);
        }

        sp.flags       = (base_tail_flags & ~64u) | hdr_flag
                       | (is_aligned16(mid_view) ? 4u : 0u)
                       | (is_aligned16(w2.data) ? 8u : 0u);
        sp.outer_denom = effective_outer_denom(w2);
        if (is_mx) {
            kernels::launch_mx_moe_w2_union(hs, mid_view.dev_ptr,
                                            u_tbl.dev_ptr, u_cnt.valid() ? u_cnt.dev_ptr : nullptr,
                                            w2.data.dev_ptr, ptr_or_dummy(w2.scales, dummy),
                                            yp_view.dev_ptr, u_max, sp);
        } else {
            kernels::launch_nv_moe_w2_union(hs, mid_view.dev_ptr,
                                            u_tbl.dev_ptr, u_cnt.valid() ? u_cnt.dev_ptr : nullptr,
                                            w2.data.dev_ptr, ptr_or_dummy(w2.scales, dummy),
                                            ptr_or_dummy(w2.amax, dummy), yp_view.dev_ptr, u_max, sp);
        }
    }

    // Strictly ascending k = 0..topk-1 FP32 combine + optional TAIL=1 mlp_sconv & residual update
    kernels::launch_moe_gather_tail(
        hs, yp_view.dev_ptr, expert_ids.dev_ptr,
        mut_ptr_or_dummy(out_moe, dummy),
        ptr_or_dummy(mlp_sconv_w, dummy),
        mut_ptr_or_dummy(mlp_conv_ring, dummy),
        ptr_or_dummy(attn_out, dummy),
        mut_ptr_or_dummy(blocks, dummy),
        mut_ptr_or_dummy(partial, dummy),
        step_params.valid() ? step_params.dev_ptr : nullptr,
        sp);
}

void MoeDispatcher::launch_moe_union64(HipStream& s, const MoeExpertDispatch& p,
                                       uint32_t num_experts, uint32_t topk,
                                       uint32_t hidden_size, uint32_t inter_size) {
    void* hs = s.native_handle();
    const DeviceView dummy = dummy_buf_.view();
    const bool is_mx       = (p.w13.quant_kind == QuantKind::MXFP8_G32);
    const uint32_t R       = p.num_rows;
    const uint32_t u_max   = std::min<uint32_t>(num_experts, std::min<uint32_t>(128u, R * topk));

    // Compact 2,576 B Union64Table + d_u_count in an 8-slot ring inside `kAuxPrefillMeta` (32 KiB total, HipGraph-safe!)
    const uint32_t slot = (ring_idx_++) & 7u;
    const uint64_t base = kAuxPrefillMeta + static_cast<uint64_t>(slot) * 4096ULL;
    DeviceView u_tbl    = aux_buf_.view(base, 2576ULL);
    DeviceView u_cnt    = aux_buf_.view(base + 2592ULL, sizeof(uint32_t));

    const DeviceView pool = (p.scratch_deq.size >= deq_scratch_buf_.size())
                          ? p.scratch_deq
                          : deq_scratch_buf_.view();
    const uint64_t mid_bytes   = static_cast<uint64_t>(R) * topk * inter_size * sizeof(uint16_t);
    const uint64_t ypair_bytes = static_cast<uint64_t>(R) * topk * hidden_size * sizeof(uint16_t);
    DeviceView mid_view = pool.slice(0ULL, mid_bytes);
    DeviceView yp_view  = pool.slice(align_up(mid_bytes, kDeviceArenaAlign), ypair_bytes);

    kernels::launch_moe_build_union64(hs, p.expert_ids.dev_ptr, u_tbl.dev_ptr, u_cnt.dev_ptr,
                                      R, num_experts, topk);

    kernels::MoeSimtParams sp{};
    sp.num_rows    = R;
    sp.num_experts = num_experts;
    sp.topk        = topk;
    sp.hidden_size = hidden_size;
    sp.inter_size  = inter_size;
    sp.outer_denom = effective_outer_denom(p.w13);
    sp.gate_cap    = kMlpGateSoftcap;
    sp.up_cap      = kMlpUpSoftcap;

    const bool amax_pair = (!is_mx) && (p.w13.amax.size >= static_cast<uint64_t>(num_experts) * 2ULL * sizeof(float));
    sp.flags = (is_aligned16(p.mlp_in) ? 4u : 0u)
             | (is_aligned16(p.w13.data) ? 8u : 0u)
             | (amax_pair ? 16u : 0u);
    if (is_mx) {
        kernels::launch_mx_moe_w13_union64(hs, p.mlp_in.dev_ptr, p.expert_wts.dev_ptr,
                                           u_tbl.dev_ptr, u_cnt.dev_ptr,
                                           p.w13.data.dev_ptr, ptr_or_dummy(p.w13.scales, dummy),
                                           mid_view.dev_ptr, u_max, sp);
    } else {
        kernels::launch_nv_moe_w13_union64(hs, p.mlp_in.dev_ptr, p.expert_wts.dev_ptr,
                                           u_tbl.dev_ptr, u_cnt.dev_ptr,
                                           p.w13.data.dev_ptr, ptr_or_dummy(p.w13.scales, dummy),
                                           ptr_or_dummy(p.w13.amax, dummy), mid_view.dev_ptr, u_max, sp);
    }

    sp.flags       = (is_aligned16(mid_view) ? 4u : 0u) | (is_aligned16(p.w2.data) ? 8u : 0u);
    sp.outer_denom = effective_outer_denom(p.w2);
    if (is_mx) {
        kernels::launch_mx_moe_w2_union64(hs, mid_view.dev_ptr,
                                          u_tbl.dev_ptr, u_cnt.dev_ptr,
                                          p.w2.data.dev_ptr, ptr_or_dummy(p.w2.scales, dummy),
                                          yp_view.dev_ptr, u_max, sp);
    } else {
        kernels::launch_nv_moe_w2_union64(hs, mid_view.dev_ptr,
                                          u_tbl.dev_ptr, u_cnt.dev_ptr,
                                          p.w2.data.dev_ptr, ptr_or_dummy(p.w2.scales, dummy),
                                          ptr_or_dummy(p.w2.amax, dummy), yp_view.dev_ptr, u_max, sp);
    }

    kernels::launch_moe_combine_prefill(hs, yp_view.dev_ptr, p.expert_ids.dev_ptr, p.out_moe.dev_ptr,
                                        R, hidden_size, num_experts, topk);
}

void MoeDispatcher::launch_moe_prefill_wmma(HipStream& s, const MoeExpertDispatch& p,
                                            uint32_t num_experts, uint32_t topk,
                                            uint32_t hidden_size, uint32_t inter_size) {
    void* hs = s.native_handle();
    const DeviceView dummy = dummy_buf_.view();
    const bool is_exl3_m   = is_exl3(p.w13.quant_kind) || is_exl3(p.w2.quant_kind);
    const bool is_mx       = (p.w13.quant_kind == QuantKind::MXFP8_G32);
    const bool amax_pair   = (!is_mx && !is_exl3_m) &&
                             (p.w13.amax.size >= static_cast<uint64_t>(num_experts) * 2ULL * sizeof(float));
    const float denom13    = effective_outer_denom(p.w13);
    const float denom2     = effective_outer_denom(p.w2);

    const DeviceView pool = (p.scratch_deq.size >= deq_scratch_buf_.size())
                          ? p.scratch_deq
                          : deq_scratch_buf_.view();

    const uint64_t per_tok_b = is_exl3_m
                             ? (2ULL * hidden_size + static_cast<uint64_t>(topk) * (inter_size + hidden_size)) * sizeof(uint16_t)
                             : static_cast<uint64_t>(topk) * (inter_size + hidden_size) * sizeof(uint16_t);
    const uint64_t pool_usable  = (pool.size > 4ULL * kDeviceArenaAlign) ? (pool.size - 4ULL * kDeviceArenaAlign) : 0ULL;
    const uint64_t max_tok_pool = std::max<uint64_t>(1ULL, pool_usable / std::max<uint64_t>(per_tok_b, 1ULL));
    const uint64_t max_tok_meta = std::max<uint64_t>(1ULL, (kAuxPrefillMetaBytes - 8192ULL) / (static_cast<uint64_t>(topk) * 8ULL));
    const uint32_t t_chunk      = std::max<uint32_t>(1u, static_cast<uint32_t>(
        std::min<uint64_t>(p.num_rows, std::min(max_tok_pool, max_tok_meta))));

    // Phase 5: Opt-in FP8 WMMA MoE gate (`p.use_wmma_fp8` OR env `MAGNETO_MOE_FP8=1`, default-off!)
    static const bool kEnvMoeFp8 = []() {
        const char* v = std::getenv("MAGNETO_MOE_FP8");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    const bool use_fp8 = p.use_wmma_fp8 || kEnvMoeFp8;

    // Phase 5: Adaptive `BM` selection across ALL coalesced BF16 & FP8 WMMA kernels:
    //   - Batched DFlash2 / decode (`R <= 64`, avg 1..4 tok/expert): `BM = 16` (zero excess M-padding, HipGraph-safe!)
    //   - Small prefill (`65..256`, e.g. `T=136`):                   `BM = 32` (NVFP4/MXFP8), `BM = 64` (EXL3)
    //   - Medium prefill (`257..1024`, e.g. `1K`):                   `BM = 64` (2x4 coalesced)
    //   - Large/full chunk (`> 1024`, e.g. single-pass `T<=4224`):   `BM = 128` (4x4 coalesced, 32 waves/CU!)
    uint32_t bm = 64u;
    if (is_exl3_m) {
        if (p.num_rows <= 64u)       bm = 16u;
        else if (p.num_rows <= 256u) bm = 64u;
        else                         bm = 128u;
    } else {
        if (p.num_rows <= 64u)        bm = 16u;
        else if (p.num_rows <= 256u)  bm = 32u;
        else if (p.num_rows <= 1024u) bm = 64u;
        else                          bm = 128u;
    }

    for (uint32_t t0 = 0u; t0 < p.num_rows; t0 += t_chunk) {
        const uint32_t t_cur     = std::min(t_chunk, p.num_rows - t0);
        const uint32_t P         = t_cur * topk;
        const uint32_t max_tiles = (P / bm) + std::min<uint32_t>(num_experts, P);

        const uint64_t off_bytes   = align_up(static_cast<uint64_t>(num_experts + 1u) * sizeof(int32_t), kDeviceArenaAlign);
        const uint64_t pairs_bytes = align_up(static_cast<uint64_t>(P) * sizeof(int32_t), kDeviceArenaAlign);
        const uint64_t tmap_bytes  = align_up(static_cast<uint64_t>(max_tiles) * 2ULL * sizeof(uint32_t), kDeviceArenaAlign);

        uint64_t m_off = kAuxPrefillMeta;
        DeviceView off_v        = aux_buf_.view(m_off, static_cast<uint64_t>(num_experts + 1u) * sizeof(int32_t));
        m_off += off_bytes;
        DeviceView pairs_v      = aux_buf_.view(m_off, static_cast<uint64_t>(P) * sizeof(int32_t));
        m_off += pairs_bytes;
        DeviceView tile_map_v   = aux_buf_.view(m_off, static_cast<uint64_t>(max_tiles) * 2ULL * sizeof(uint32_t));
        m_off += tmap_bytes;
        DeviceView d_numtiles_v = aux_buf_.view(m_off, sizeof(uint32_t));

        DeviceView x_chunk   = p.mlp_in.slice(static_cast<uint64_t>(t0) * hidden_size * sizeof(uint16_t),
                                              static_cast<uint64_t>(t_cur) * hidden_size * sizeof(uint16_t));
        DeviceView ids_chunk = p.expert_ids.slice(static_cast<uint64_t>(t0) * topk * sizeof(int32_t),
                                                  static_cast<uint64_t>(P) * sizeof(int32_t));
        DeviceView wts_chunk = p.expert_wts.slice(static_cast<uint64_t>(t0) * topk * sizeof(float),
                                                  static_cast<uint64_t>(P) * sizeof(float));
        DeviceView out_chunk = p.out_moe.slice(static_cast<uint64_t>(t0) * hidden_size * sizeof(uint16_t),
                                               static_cast<uint64_t>(t_cur) * hidden_size * sizeof(uint16_t));

        // 1. Deterministic pair sort + flat tile schedule on device (ZERO host sync, HipGraph-safe!)
        kernels::launch_moe_group_pairs_tiles(hs, ids_chunk.dev_ptr, pairs_v.dev_ptr, off_v.dev_ptr,
                                              tile_map_v.dev_ptr, d_numtiles_v.dev_ptr,
                                              t_cur, num_experts, topk, bm, max_tiles);

        uint64_t p_off = 0ULL;
        const uint64_t mid_bytes   = static_cast<uint64_t>(P) * inter_size * sizeof(uint16_t);
        const uint64_t ypair_bytes = static_cast<uint64_t>(P) * hidden_size * sizeof(uint16_t);

        if (is_exl3_m) {
            const uint64_t xrot_bytes = 2ULL * static_cast<uint64_t>(t_cur) * hidden_size * sizeof(uint16_t);
            DeviceView x_rot_v   = pool.slice(p_off, xrot_bytes);
            p_off += align_up(xrot_bytes, kDeviceArenaAlign);
            DeviceView mid_rot_v = pool.slice(p_off, mid_bytes);
            p_off += align_up(mid_bytes, kDeviceArenaAlign);
            DeviceView y_pair_v  = pool.slice(p_off, ypair_bytes);

            kernels::launch_exl3_had128_in_dual_f16(
                hs, x_chunk.dev_ptr, ptr_or_dummy(p.w13.amax, dummy), x_rot_v.dev_ptr, t_cur, hidden_size);
            kernels::launch_exl3_moe_wmma_w13_situ(
                hs, x_rot_v.dev_ptr, wts_chunk.dev_ptr,
                pairs_v.dev_ptr, tile_map_v.dev_ptr, d_numtiles_v.dev_ptr,
                p.w13.data.dev_ptr, ptr_or_dummy(p.w13.scales, dummy), ptr_or_dummy(p.w2.amax, dummy),
                mid_rot_v.dev_ptr, exl3_k_bits(p.w13.quant_kind),
                max_tiles, t_cur, hidden_size, inter_size, topk, kMlpGateSoftcap, kMlpUpSoftcap, bm);
            kernels::launch_exl3_moe_wmma_w2_scatter(
                hs, mid_rot_v.dev_ptr, pairs_v.dev_ptr, tile_map_v.dev_ptr, d_numtiles_v.dev_ptr,
                p.w2.data.dev_ptr, ptr_or_dummy(p.w2.scales, dummy), y_pair_v.dev_ptr,
                exl3_k_bits(p.w2.quant_kind), max_tiles, hidden_size, inter_size, bm);
            kernels::launch_moe_combine_prefill(
                hs, y_pair_v.dev_ptr, ids_chunk.dev_ptr, out_chunk.dev_ptr,
                t_cur, hidden_size, num_experts, topk);
        } else {
            DeviceView mid_sorted_v = pool.slice(p_off, mid_bytes);
            p_off += align_up(mid_bytes, kDeviceArenaAlign);
            DeviceView y_pair_v     = pool.slice(p_off, ypair_bytes);

            if (is_mx) {
                kernels::launch_mx_moe_wmma_w13_situ(
                    hs, x_chunk.dev_ptr, wts_chunk.dev_ptr,
                    pairs_v.dev_ptr, tile_map_v.dev_ptr, d_numtiles_v.dev_ptr,
                    p.w13.data.dev_ptr, ptr_or_dummy(p.w13.scales, dummy),
                    mid_sorted_v.dev_ptr, max_tiles, hidden_size, inter_size, topk,
                    kMlpGateSoftcap, kMlpUpSoftcap, bm, use_fp8);
                kernels::launch_mx_moe_wmma_w2_scatter(
                    hs, mid_sorted_v.dev_ptr, pairs_v.dev_ptr, tile_map_v.dev_ptr, d_numtiles_v.dev_ptr,
                    p.w2.data.dev_ptr, ptr_or_dummy(p.w2.scales, dummy), y_pair_v.dev_ptr,
                    max_tiles, hidden_size, inter_size, bm, use_fp8);
            } else {
                kernels::launch_nv_moe_wmma_w13_situ(
                    hs, x_chunk.dev_ptr, wts_chunk.dev_ptr,
                    pairs_v.dev_ptr, tile_map_v.dev_ptr, d_numtiles_v.dev_ptr,
                    p.w13.data.dev_ptr, ptr_or_dummy(p.w13.scales, dummy), ptr_or_dummy(p.w13.amax, dummy),
                    mid_sorted_v.dev_ptr, max_tiles, hidden_size, inter_size, topk,
                    amax_pair, denom13, kMlpGateSoftcap, kMlpUpSoftcap, use_fp8, bm);
                kernels::launch_nv_moe_wmma_w2_scatter(
                    hs, mid_sorted_v.dev_ptr, pairs_v.dev_ptr, tile_map_v.dev_ptr, d_numtiles_v.dev_ptr,
                    p.w2.data.dev_ptr, ptr_or_dummy(p.w2.scales, dummy), ptr_or_dummy(p.w2.amax, dummy),
                    y_pair_v.dev_ptr, max_tiles, hidden_size, inter_size, denom2, use_fp8, bm);
            }
            kernels::launch_moe_combine_prefill(
                hs, y_pair_v.dev_ptr, ids_chunk.dev_ptr, out_chunk.dev_ptr,
                t_cur, hidden_size, num_experts, topk);
        }
    }
}

void MoeDispatcher::launch_moe_prefill_blaslt(HipStream& s, const MoeExpertDispatch& p,
                                              uint32_t num_experts, uint32_t topk,
                                              uint32_t hidden_size, uint32_t inter_size) {
    void* hs = s.native_handle();
    const DeviceView dummy = dummy_buf_.view();
    const bool is_exl3_m   = is_exl3(p.w13.quant_kind) || is_exl3(p.w2.quant_kind);
    const bool is_mx       = (p.w13.quant_kind == QuantKind::MXFP8_G32);
    const bool amax_pair   = (!is_mx && !is_exl3_m) &&
                             (p.w13.amax.size >= static_cast<uint64_t>(num_experts) * 2ULL * sizeof(float));
    const float denom13    = effective_outer_denom(p.w13);
    const float denom2     = effective_outer_denom(p.w2);
    HipBlasLtContext& blas = device_->blaslt();

    const DeviceView pool = (p.scratch_deq.size >= deq_scratch_buf_.size())
                          ? p.scratch_deq
                          : deq_scratch_buf_.view();

    const uint32_t max_dim     = std::max(2u * inter_size, hidden_size);
    const uint64_t w_buf_bytes = align_up(static_cast<uint64_t>(2u * inter_size) * hidden_size * sizeof(uint16_t), kDeviceArenaAlign);
    const uint32_t sub_cap     = 512u;
    const uint64_t f32_bytes   = align_up(static_cast<uint64_t>(sub_cap) * max_dim * sizeof(float), kDeviceArenaAlign);
    const uint64_t mid_e_bytes = align_up(static_cast<uint64_t>(sub_cap) * inter_size * sizeof(uint16_t), kDeviceArenaAlign);
    const uint64_t xrot_bytes  = is_exl3_m
                               ? align_up(2ULL * static_cast<uint64_t>(sub_cap) * hidden_size * sizeof(uint16_t), kDeviceArenaAlign)
                               : 0ULL;
    const uint64_t fixed_bytes = w_buf_bytes + f32_bytes + mid_e_bytes + xrot_bytes;

    const uint64_t rem_bytes    = (pool.size > fixed_bytes) ? (pool.size - fixed_bytes) : 0ULL;
    const uint64_t per_tok_b    = 2ULL * static_cast<uint64_t>(topk) * hidden_size * sizeof(uint16_t);
    const uint32_t max_tok_meta = static_cast<uint32_t>((kAuxPrefillMetaBytes - 4096ULL) / (3ULL * topk * sizeof(uint32_t) + 1ULL));
    const uint32_t t_chunk      = std::max<uint32_t>(1u, static_cast<uint32_t>(
        std::min<uint64_t>(p.num_rows,
            std::min<uint64_t>(max_tok_meta, rem_bytes / std::max<uint64_t>(per_tok_b, 1ULL)))));

    DeviceView w_buf  = pool.slice(0ULL, w_buf_bytes);
    DeviceView gu_f32 = pool.slice(w_buf_bytes, f32_bytes);
    DeviceView mid_e  = pool.slice(w_buf_bytes + f32_bytes, mid_e_bytes);
    DeviceView xrot_e = is_exl3_m ? pool.slice(w_buf_bytes + f32_bytes + mid_e_bytes, xrot_bytes) : DeviceView{};

    std::array<int32_t, kNumExperts + 1> h_off{};

    for (uint32_t t0 = 0u; t0 < p.num_rows; t0 += t_chunk) {
        const uint32_t t_cur = std::min(t_chunk, p.num_rows - t0);
        const uint32_t P     = t_cur * topk;

        const uint64_t off_bytes   = align_up(static_cast<uint64_t>(num_experts + 1u) * sizeof(int32_t), kDeviceArenaAlign);
        const uint64_t pairs_bytes = align_up(static_cast<uint64_t>(P) * sizeof(int32_t), kDeviceArenaAlign);
        const uint64_t wts_bytes   = align_up(static_cast<uint64_t>(P) * sizeof(float), kDeviceArenaAlign);

        DeviceView off_v   = aux_buf_.view(kAuxPrefillMeta, static_cast<uint64_t>(num_experts + 1u) * sizeof(int32_t));
        DeviceView pairs_v = aux_buf_.view(kAuxPrefillMeta + off_bytes, static_cast<uint64_t>(P) * sizeof(int32_t));
        DeviceView inv_v   = aux_buf_.view(kAuxPrefillMeta + off_bytes + pairs_bytes, static_cast<uint64_t>(P) * sizeof(int32_t));
        DeviceView wts_v   = aux_buf_.view(kAuxPrefillMeta + off_bytes + 2ULL * pairs_bytes, wts_bytes);

        const uint64_t xy_bytes = align_up(static_cast<uint64_t>(P) * hidden_size * sizeof(uint16_t), kDeviceArenaAlign);
        DeviceView x_sorted = pool.slice(fixed_bytes, static_cast<uint64_t>(P) * hidden_size * sizeof(uint16_t));
        DeviceView y_pair   = pool.slice(fixed_bytes + xy_bytes, static_cast<uint64_t>(P) * hidden_size * sizeof(uint16_t));

        DeviceView x_chunk   = p.mlp_in.slice(static_cast<uint64_t>(t0) * hidden_size * sizeof(uint16_t),
                                              static_cast<uint64_t>(t_cur) * hidden_size * sizeof(uint16_t));
        DeviceView ids_chunk = p.expert_ids.slice(static_cast<uint64_t>(t0) * topk * sizeof(int32_t),
                                                  static_cast<uint64_t>(P) * sizeof(int32_t));
        DeviceView wts_chunk = p.expert_wts.slice(static_cast<uint64_t>(t0) * topk * sizeof(float),
                                                  static_cast<uint64_t>(P) * sizeof(float));
        DeviceView out_chunk = p.out_moe.slice(static_cast<uint64_t>(t0) * hidden_size * sizeof(uint16_t),
                                               static_cast<uint64_t>(t_cur) * hidden_size * sizeof(uint16_t));

        kernels::launch_moe_group_pairs(hs, ids_chunk.dev_ptr, pairs_v.dev_ptr, inv_v.dev_ptr, off_v.dev_ptr,
                                        t_cur, num_experts, topk);

        Status st = s.download_sync(off_v, h_off.data(), static_cast<uint64_t>(num_experts + 1u) * sizeof(int32_t));
        if (!st.ok()) return;

        const uint32_t total_pairs = static_cast<uint32_t>(h_off[num_experts]);
        if (total_pairs == 0u) {
            (void)s.memset_async(out_chunk, 0u, static_cast<uint64_t>(t_cur) * hidden_size * sizeof(uint16_t));
            continue;
        }

        kernels::launch_moe_gather_x_wts(hs, x_chunk.dev_ptr, wts_chunk.dev_ptr, pairs_v.dev_ptr,
                                         x_sorted.dev_ptr, wts_v.dev_ptr, total_pairs, hidden_size, topk);

        for (uint32_t e = 0u; e < num_experts; ++e) {
            const uint32_t start = static_cast<uint32_t>(h_off[e]);
            const uint32_t cnt   = static_cast<uint32_t>(h_off[e + 1u] - h_off[e]);
            if (cnt == 0u) continue;

            for (uint32_t sub0 = 0u; sub0 < cnt; sub0 += sub_cap) {
                const uint32_t sub = std::min(sub_cap, cnt - sub0);
                const uint32_t g0  = start + sub0;

                DeviceView x_e     = x_sorted.slice(static_cast<uint64_t>(g0) * hidden_size * sizeof(uint16_t),
                                                    static_cast<uint64_t>(sub) * hidden_size * sizeof(uint16_t));
                DeviceView wts_e   = wts_v.slice(static_cast<uint64_t>(g0) * sizeof(float),
                                                 static_cast<uint64_t>(sub) * sizeof(float));
                DeviceView pairs_e = pairs_v.slice(static_cast<uint64_t>(g0) * sizeof(int32_t),
                                                   static_cast<uint64_t>(sub) * sizeof(int32_t));

                if (is_exl3_m) {
                    const uint32_t k_w13 = exl3_k_bits(p.w13.quant_kind);
                    const uint32_t k_w2  = exl3_k_bits(p.w2.quant_kind);
                    kernels::launch_exl3_had128_in_dual_bf16(
                        hs, x_e.dev_ptr, ptr_or_dummy(p.w13.amax, dummy), xrot_e.dev_ptr, sub, hidden_size);
                    DeviceView xrg = xrot_e.slice(0ULL, static_cast<uint64_t>(sub) * hidden_size * sizeof(uint16_t));
                    DeviceView xru = xrot_e.slice(static_cast<uint64_t>(sub) * hidden_size * sizeof(uint16_t),
                                                  static_cast<uint64_t>(sub) * hidden_size * sizeof(uint16_t));
                    kernels::launch_exl3_dequant_w13_trellis_bf16(
                        hs, p.w13.data.dev_ptr, e, k_w13, inter_size, hidden_size, w_buf.dev_ptr);
                    DeviceView wdg = w_buf.slice(0ULL, static_cast<uint64_t>(inter_size) * hidden_size * sizeof(uint16_t));
                    DeviceView wdu = w_buf.slice(static_cast<uint64_t>(inter_size) * hidden_size * sizeof(uint16_t),
                                                 static_cast<uint64_t>(inter_size) * hidden_size * sizeof(uint16_t));
                    const uint64_t z_bytes = static_cast<uint64_t>(sub) * inter_size * sizeof(float);
                    DeviceView zg = gu_f32.slice(0ULL, z_bytes);
                    DeviceView zu = gu_f32.slice(z_bytes, z_bytes);
                    (void)blas.gemm_bf16_to_f32(s, xrg, wdg, zg, sub, inter_size, hidden_size, false, true);
                    (void)blas.gemm_bf16_to_f32(s, xru, wdu, zu, sub, inter_size, hidden_size, false, true);
                    kernels::launch_exl3_prefill_situ_had128_bf16(
                        hs, zg.dev_ptr, zu.dev_ptr, wts_e.dev_ptr,
                        ptr_or_dummy(p.w13.scales, dummy), ptr_or_dummy(p.w2.amax, dummy),
                        mid_e.dev_ptr, e, sub, inter_size, kMlpGateSoftcap, kMlpUpSoftcap);
                    kernels::launch_exl3_dequant_w2_trellis_bf16(
                        hs, p.w2.data.dev_ptr, e, k_w2, hidden_size, inter_size, w_buf.dev_ptr);
                    (void)blas.gemm_bf16_to_f32(s, mid_e, w_buf, gu_f32, sub, hidden_size, inter_size, false, true);
                    kernels::launch_exl3_prefill_post_had128_scatter(
                        hs, gu_f32.dev_ptr, pairs_e.dev_ptr,
                        ptr_or_dummy(p.w2.scales, dummy), y_pair.dev_ptr, e, sub, hidden_size);
                } else {
                    // 1. Dequant active expert w13 -> BF16 scratch -> hipBLASLt F32 GEMM -> fused SiTU + gamma
                    if (is_mx) {
                        kernels::launch_mx_moe_dequant_expert(hs, p.w13.data.dev_ptr, ptr_or_dummy(p.w13.scales, dummy),
                                                              e, 2u * inter_size, hidden_size, w_buf.dev_ptr);
                    } else {
                        kernels::launch_nv_moe_dequant_expert_unscaled(hs, p.w13.data.dev_ptr, ptr_or_dummy(p.w13.scales, dummy),
                                                                       e, 2u * inter_size, hidden_size, w_buf.dev_ptr);
                    }
                    (void)blas.gemm_bf16_to_f32(s, x_e, w_buf, gu_f32, sub, 2u * inter_size, hidden_size, false, true);
                    if (is_mx) {
                        kernels::launch_mx_moe_prefill_situ(hs, gu_f32.dev_ptr, wts_e.dev_ptr,
                                                            sub, inter_size, kMlpGateSoftcap, kMlpUpSoftcap, mid_e.dev_ptr);
                    } else {
                        kernels::launch_nv_moe_prefill_situ(hs, gu_f32.dev_ptr, wts_e.dev_ptr,
                                                            ptr_or_dummy(p.w13.amax, dummy), amax_pair, denom13,
                                                            e, sub, inter_size, kMlpGateSoftcap, kMlpUpSoftcap, mid_e.dev_ptr);
                    }

                    // 2. Dequant active expert w2 -> BF16 scratch -> hipBLASLt F32 GEMM -> scatter BF16 y_pair
                    if (is_mx) {
                        kernels::launch_mx_moe_dequant_expert(hs, p.w2.data.dev_ptr, ptr_or_dummy(p.w2.scales, dummy),
                                                              e, hidden_size, inter_size, w_buf.dev_ptr);
                    } else {
                        kernels::launch_nv_moe_dequant_expert_unscaled(hs, p.w2.data.dev_ptr, ptr_or_dummy(p.w2.scales, dummy),
                                                                       e, hidden_size, inter_size, w_buf.dev_ptr);
                    }
                    (void)blas.gemm_bf16_to_f32(s, mid_e, w_buf, gu_f32, sub, hidden_size, inter_size, false, true);
                    if (is_mx) {
                        kernels::launch_mx_moe_prefill_scatter_y(hs, gu_f32.dev_ptr, pairs_e.dev_ptr,
                                                                 sub, hidden_size, y_pair.dev_ptr);
                    } else {
                        kernels::launch_nv_moe_prefill_scatter_y(hs, gu_f32.dev_ptr, pairs_e.dev_ptr,
                                                                 ptr_or_dummy(p.w2.amax, dummy), denom2,
                                                                 e, sub, hidden_size, y_pair.dev_ptr);
                    }
                }
            }
        }

        // 3. Strictly ascending k = 0..topk-1 FP32 combine -> single final BF16 round!
        kernels::launch_moe_combine_prefill(hs, y_pair.dev_ptr, ids_chunk.dev_ptr, out_chunk.dev_ptr,
                                            t_cur, hidden_size, num_experts, topk);
    }
}

void MoeDispatcher::launch_moe(HipStream& s, const MoeExpertDispatch& p) {
    if (p.num_rows == 0u) return;
    uint32_t E = kNumExperts, H = kHiddenSize, I = kIntermediateSize;
    infer_moe_dims(p.w13, p.w2, E, H, I);
    const uint32_t K = kTopKExperts;

    // Phase 6:
    //   - EXL3 MoE (`num_rows >= 8 && !exact_rows`): `BM=16` FP16 WMMA (`409 tok/s` @ c=16!) & `BM=64` prefill!
    //   - NVFP4 / MXFP8 MoE:
    //     * `num_rows <= 16`: zero-LDS `<=92`-VGPR coalesced SIMT `union` (100% HipGraph-safe via `*d_u_count`)
    //     * `num_rows in [17..64]` (`!exact_rows && !use_fp8`): zero-waste SIMT `union_r64` (1x GDDR6 weight read
    //       up to 8 rows/expert, 0% M-padding waste, 100% HipGraph-safe!)
    //     * `num_rows >= 65` (or explicit FP8 WMMA): grouped BF16/FP8 WMMA (`BM=32/64/128`, single-pass `T<=4224`!)
    const bool     is_exl3_m     = is_exl3(p.w13.quant_kind) || is_exl3(p.w2.quant_kind);
    const uint32_t wmma_min_rows = is_exl3_m ? kBatchedWmmaMinRows : kPrefillMinRows;
    if (!p.exact_rows && (p.num_rows >= wmma_min_rows) && (device_ != nullptr)) {
        static const bool kForceBlasLt = []() {
            const char* v = std::getenv("MAGNETO_MOE_FORCE_BLASLT");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        static const bool kEnvMoeFp8 = []() {
            const char* v = std::getenv("MAGNETO_MOE_FP8");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        const bool use_fp8 = p.use_wmma_fp8 || kEnvMoeFp8;
        if (!is_exl3_m && !kForceBlasLt && !use_fp8 &&
            p.num_rows >= 17u && p.num_rows <= 64u &&
            (p.num_rows * K <= 512u) && (E <= 128u)) {
            launch_moe_union64(s, p, E, K, H, I);
            return;
        }
        const bool align_ok  = is_exl3_m
                             ? (((H & 127u) == 0u) && ((I & 127u) == 0u))
                             : (((H & 31u) == 0u) && ((I & 31u) == 0u));
        if (!kForceBlasLt && align_ok) {
            launch_moe_prefill_wmma(s, p, E, K, H, I);
            return;
        }
        if (!s.is_capturing() && (p.num_rows >= kPrefillMinRows)) {
            launch_moe_prefill_blaslt(s, p, E, K, H, I);
            return;
        }
    }

    // SIMT rows-exact path (tiles into <=16 row slices if caller passes exact_rows=true with num_rows > 16)
    for (uint32_t r0 = 0u; r0 < p.num_rows; r0 += 16u) {
        const uint32_t r_cur = std::min(16u, p.num_rows - r0);
        DeviceView x_sub   = p.mlp_in.slice(static_cast<uint64_t>(r0) * H * sizeof(uint16_t),
                                            static_cast<uint64_t>(r_cur) * H * sizeof(uint16_t));
        DeviceView ids_sub = p.expert_ids.slice(static_cast<uint64_t>(r0) * K * sizeof(int32_t),
                                                static_cast<uint64_t>(r_cur) * K * sizeof(int32_t));
        DeviceView wts_sub = p.expert_wts.slice(static_cast<uint64_t>(r0) * K * sizeof(float),
                                                static_cast<uint64_t>(r_cur) * K * sizeof(float));
        DeviceView out_sub = p.out_moe.slice(static_cast<uint64_t>(r0) * H * sizeof(uint16_t),
                                             static_cast<uint64_t>(r_cur) * H * sizeof(uint16_t));

        launch_moe_simt_slice(
            s, x_sub, ids_sub, wts_sub, p.w13, p.w2,
            /*union_table_in=*/DeviceView{}, /*d_u_count_in=*/DeviceView{},
            p.scratch_mid, out_sub,
            DeviceView{}, DeviceView{}, DeviceView{}, DeviceView{}, DeviceView{}, DeviceView{},
            r_cur, E, K, H, I, 0u, 19u, 0u, false, /*fuse_tail=*/false, /*union_has_header=*/true);
    }
}

void MoeDispatcher::launch_moe_fused_tail(HipStream& s, const MoeFusedTailDispatch& p) {
    if (p.num_rows == 0u) return;
    uint32_t E = kNumExperts, H = kHiddenSize, I = kIntermediateSize;
    infer_moe_dims(p.w13, p.w2, E, H, I);
    const uint32_t K = kTopKExperts;
    const uint32_t R = std::min(p.num_rows, 16u);
    const uint32_t ring_rows = (p.mlp_conv_ring.size >= 4ULL * H * sizeof(uint16_t))
                             ? static_cast<uint32_t>(p.mlp_conv_ring.size / (H * sizeof(uint16_t)))
                             : std::max(19u, R + 3u);

    // Per #15 ABI lock with `kernels-attn-loop`: `union_table` begins with 16 B `UnionTableHeader`
    // followed by `UnionEntry[128]`, AND `d_u_count` holds `u_count`.
    launch_moe_simt_slice(
        s, p.mlp_in, p.expert_ids, p.expert_wts, p.w13, p.w2,
        p.union_table, p.d_u_count,
        p.scratch_mid, /*out_moe=*/p.partial,
        p.mlp_sconv_w, p.mlp_conv_ring, p.attn_out, p.blocks, p.partial, p.step_params,
        R, E, K, H, I, p.pos0, ring_rows, p.num_blocks, p.is_block_first, p.fuse_tail,
        /*union_has_header=*/true);
}

// ============================================================================
// 6. Exact FP8 `HeadScreen` (`launch_head_screen_greedy`) & `launch_lm_head_full`
// ============================================================================
void MoeDispatcher::launch_head_screen_greedy(HipStream& s, const HeadScreenDispatch& p) {
    const uint32_t V = (p.unembed_exact.rows > 0u) ? p.unembed_exact.rows : kVocabSizeReal;
    const uint32_t D = (p.unembed_exact.cols > 0u) ? p.unembed_exact.cols : kHiddenSize;
    const uint32_t C = (p.max_candidates > 0u) ? p.max_candidates : 64u;
    if (V == 0u || D == 0u) return;

    // Phase 7: If startup NVFP4 HeadScreen was built for this exact `unembed` (e.g. `p12` R=1),
    // route through the 2x faster exact NVFP4 HeadScreen automatically!
    if (has_nvfp4_head_screen_ &&
        p.unembed_exact.data.dev_ptr == nvhs_unembed_ptr_ &&
        V == nvhs_vocab_ && D == nvhs_hidden_) {
        launch_head_screen_nvfp4_multi(s, p.hidden, p.unembed_exact,
                                       p.out_token_id, p.out_max_logit,
                                       /*num_rows=*/1u, /*ignore_eos=*/false, /*eos_token_id=*/-1);
        return;
    }

    void* hs = s.native_handle();
    const DeviceView dummy = dummy_buf_.view();

    const uint64_t cand_bytes = static_cast<uint64_t>(C) * sizeof(int32_t);
    DeviceView cand_view = p.scratch_cands.slice(0ULL, cand_bytes);
    DeviceView cnt_view  = p.scratch_cands.slice(cand_bytes, sizeof(int32_t));

    // Use `screen_logits_buf_` for V <= kVocabSizeReal (else deq_scratch_buf_).
    const uint64_t logits_bytes = static_cast<uint64_t>(V) * sizeof(float);
    DeviceView logits_v = (logits_bytes <= screen_logits_buf_.size())
                        ? screen_logits_buf_.view(0ULL, logits_bytes)
                        : deq_scratch_buf_.view(0ULL, logits_bytes);

    const uint32_t ws_slot = (ring_idx_++) & 3u;
    DeviceView ws_v = aux_buf_.view(kAuxHsWsRingBase + static_cast<uint64_t>(ws_slot) * 32768ULL, 20480ULL);

    const bool screen_spr = (p.screen_scale.size >= static_cast<uint64_t>(V) * sizeof(float));
    const bool exact_spr  = (p.unembed_exact.scales.size >= static_cast<uint64_t>(V) * sizeof(float));
    const bool exact_apr  = (p.unembed_exact.amax.size >= static_cast<uint64_t>(V) * sizeof(float));

    kernels::launch_head_screen_pipeline(
        hs,
        p.hidden.dev_ptr,
        p.screen_fp8.dev_ptr,
        p.screen_scale.dev_ptr, screen_spr,
        p.screen_err_l2.dev_ptr,
        p.unembed_exact.quant_kind,
        p.unembed_exact.data.dev_ptr,
        ptr_or_dummy(p.unembed_exact.scales, dummy),
        ptr_or_dummy(p.unembed_exact.amax, dummy),
        exact_spr, exact_apr, effective_outer_denom(p.unembed_exact),
        logits_v.dev_ptr, ws_v.dev_ptr,
        cand_view.dev_ptr, cnt_view.dev_ptr,
        p.out_token_id.dev_ptr,
        p.out_max_logit.valid() ? p.out_max_logit.dev_ptr : nullptr,
        V, D, C);
}

void MoeDispatcher::launch_lm_head_full(HipStream& s, const LmHeadFullDispatch& p) {
    if (p.num_rows == 0u) return;
    QuantWeightView u = p.unembed;
    if (u.rows == 0u) u.rows = kVocabSizeReal;
    if (u.cols == 0u) u.cols = kHiddenSize;
    launch_dense_linear(s, u, p.hidden, DeviceView{}, p.out_logits, p.scratch_deq,
                        p.num_rows, /*f32_out=*/true, /*fuse_gate=*/false, p.exact_rows);
}

void MoeDispatcher::launch_quant_lut_verify(HipStream& s,
                                            const DeviceView& out_e2m1_f32_16,
                                            const DeviceView& out_e4m3_f32_256,
                                            const DeviceView& out_ue8m0_f32_256) {
    kernels::launch_quant_lut_verify(s.native_handle(),
                                     out_e2m1_f32_16.dev_ptr,
                                     out_e4m3_f32_256.dev_ptr,
                                     out_ue8m0_f32_256.dev_ptr);
}

Status MoeDispatcher::build_nvfp4_head_screen(HipStream& s, const QuantWeightView& unembed) {
    has_nvfp4_head_screen_ = false;
    nvhs_weights_buf_.reset();
    nvhs_scratch_buf_.reset();
    nvhs_unembed_ptr_ = nullptr;
    nvhs_vocab_       = 0u;
    nvhs_hidden_      = 0u;

    if (!initialized_ || device_ == nullptr || !unembed.data.valid()) {
        return Status::Ok();
    }
    const uint32_t V = (unembed.rows > 0u) ? unembed.rows : kVocabSizeReal;
    const uint32_t D = (unembed.cols > 0u) ? unembed.cols : kHiddenSize;
    if (V == 0u || D == 0u || (D & 15u) != 0u) {
        return Status::Ok();
    }
    const bool qk_ok = (unembed.quant_kind == QuantKind::FP8_PerRow) ||
                       (unembed.quant_kind == QuantKind::P12_Lossless) ||
                       (unembed.quant_kind == QuantKind::None);
    if (!qk_ok) {
        return Status::Ok();
    }

    const uint64_t data_bytes   = align_up(static_cast<uint64_t>(V) * (D >> 1), kDeviceArenaAlign);
    const uint64_t scales_bytes = align_up(static_cast<uint64_t>(V) * (D >> 4), kDeviceArenaAlign);
    const uint64_t gs_bytes     = align_up(static_cast<uint64_t>(V) * sizeof(float), kDeviceArenaAlign);
    const uint64_t beta_bytes   = align_up(static_cast<uint64_t>(V) * sizeof(float), kDeviceArenaAlign);
    const uint64_t total_w_b    = data_bytes + scales_bytes + gs_bytes + beta_bytes;

    const uint64_t logits_bytes = align_up(16ULL * static_cast<uint64_t>(V) * sizeof(float), kDeviceArenaAlign);
    const uint64_t ws_bytes     = align_up(kernels::nvhs_workspace_bytes(), kDeviceArenaAlign);
    const uint64_t total_s_b    = logits_bytes + ws_bytes;

    // Gracefully skip (return Ok with has_nvfp4_head_screen_ = false) if free VRAM is tight!
    HipMemInfo mi{};
    if (device_->mem_info(&mi).ok()) {
        constexpr uint64_t kHeadroomBytes = 128ULL << 20;
        if (mi.free_bytes < total_w_b + total_s_b + kHeadroomBytes) {
            return Status::Ok();
        }
    }

    Status st = device_->alloc_device(total_w_b, &nvhs_weights_buf_);
    if (!st.ok()) {
        nvhs_weights_buf_.reset();
        return Status::Ok();
    }
    st = device_->alloc_device(total_s_b, &nvhs_scratch_buf_);
    if (!st.ok()) {
        nvhs_weights_buf_.reset();
        nvhs_scratch_buf_.reset();
        return Status::Ok();
    }

    nvhs_scales_off_ = data_bytes;
    nvhs_row_gs_off_ = data_bytes + scales_bytes;
    nvhs_beta_off_   = data_bytes + scales_bytes + gs_bytes;
    nvhs_ws_off_     = logits_bytes;

    const DeviceView dummy = dummy_buf_.view();
    const bool spr = (unembed.quant_kind == QuantKind::FP8_PerRow) &&
                     (unembed.scales.size >= static_cast<uint64_t>(V) * sizeof(float));

    kernels::launch_nvhs_build(
        s.native_handle(),
        unembed.quant_kind,
        unembed.data.dev_ptr,
        ptr_or_dummy(unembed.scales, dummy),
        spr,
        nvhs_weights_buf_.view(0ULL, data_bytes).dev_ptr,
        nvhs_weights_buf_.view(nvhs_scales_off_, scales_bytes).dev_ptr,
        nvhs_weights_buf_.view(nvhs_row_gs_off_, gs_bytes).dev_ptr,
        nvhs_weights_buf_.view(nvhs_beta_off_, beta_bytes).dev_ptr,
        V, D);

    st = s.synchronize();
    if (!st.ok()) {
        nvhs_weights_buf_.reset();
        nvhs_scratch_buf_.reset();
        return st;
    }

    nvhs_unembed_ptr_      = unembed.data.dev_ptr;
    nvhs_vocab_            = V;
    nvhs_hidden_           = D;
    has_nvfp4_head_screen_ = true;
    return Status::Ok();
}

void MoeDispatcher::launch_head_screen_nvfp4_multi(HipStream& s,
                                                   const DeviceView& hidden,
                                                   const QuantWeightView& unembed_exact,
                                                   const DeviceView& out_argmax_ids,
                                                   const DeviceView& out_max_logits,
                                                   uint32_t num_rows,
                                                   bool ignore_eos,
                                                   int32_t eos_token_id) {
    if (num_rows == 0u || !hidden.valid() || !unembed_exact.data.valid() || !out_argmax_ids.valid()) return;
    const uint32_t V = (unembed_exact.rows > 0u) ? unembed_exact.rows : kVocabSizeReal;
    const uint32_t D = (unembed_exact.cols > 0u) ? unembed_exact.cols : kHiddenSize;
    if (V == 0u || D == 0u) return;

    const DeviceView dummy = dummy_buf_.view();
    const bool spr = (unembed_exact.quant_kind == QuantKind::FP8_PerRow) &&
                     (unembed_exact.scales.size >= static_cast<uint64_t>(V) * sizeof(float));

    const bool screen_ready = has_nvfp4_head_screen_ &&
                              nvhs_weights_buf_.valid() &&
                              nvhs_scratch_buf_.valid() &&
                              (unembed_exact.data.dev_ptr == nvhs_unembed_ptr_) &&
                              (V == nvhs_vocab_) && (D == nvhs_hidden_);

    const void* nv_d   = screen_ready ? nvhs_weights_buf_.view(0ULL).dev_ptr : dummy.dev_ptr;
    const void* nv_s   = screen_ready ? nvhs_weights_buf_.view(nvhs_scales_off_).dev_ptr : dummy.dev_ptr;
    const void* nv_gs  = screen_ready ? nvhs_weights_buf_.view(nvhs_row_gs_off_).dev_ptr : dummy.dev_ptr;
    const void* nv_b   = screen_ready ? nvhs_weights_buf_.view(nvhs_beta_off_).dev_ptr : dummy.dev_ptr;
    void*       a_buf  = screen_ready ? nvhs_scratch_buf_.view(0ULL).dev_ptr : dummy.dev_ptr;
    void*       ws_buf = screen_ready
                       ? nvhs_scratch_buf_.view(nvhs_ws_off_).dev_ptr
                       : aux_buf_.view(kAuxHsWsRingBase, align_up(kernels::nvhs_workspace_bytes(), kDeviceArenaAlign)).dev_ptr;

    for (uint32_t r0 = 0u; r0 < num_rows; r0 += 16u) {
        const uint32_t r_cur = std::min(16u, num_rows - r0);
        DeviceView h_sub   = hidden.slice(static_cast<uint64_t>(r0) * D * sizeof(uint16_t),
                                          static_cast<uint64_t>(r_cur) * D * sizeof(uint16_t));
        DeviceView id_sub  = out_argmax_ids.slice(static_cast<uint64_t>(r0) * sizeof(int32_t),
                                                  static_cast<uint64_t>(r_cur) * sizeof(int32_t));
        DeviceView max_sub = out_max_logits.valid()
                           ? out_max_logits.slice(static_cast<uint64_t>(r0) * sizeof(float),
                                                  static_cast<uint64_t>(r_cur) * sizeof(float))
                           : DeviceView{};

        kernels::launch_nvhs_multi_pipeline(
            s.native_handle(),
            h_sub.dev_ptr,
            nv_d, nv_s, nv_gs, nv_b,
            unembed_exact.quant_kind,
            unembed_exact.data.dev_ptr,
            ptr_or_dummy(unembed_exact.scales, dummy),
            spr,
            a_buf, ws_buf,
            id_sub.dev_ptr,
            max_sub.valid() ? max_sub.dev_ptr : nullptr,
            r_cur, V, D,
            ignore_eos, eos_token_id,
            /*force_exact_fallback=*/!screen_ready);
    }
}

} // namespace magneto
