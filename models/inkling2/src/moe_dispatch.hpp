#pragma once

// models/inkling2/src/moe_dispatch.hpp — Module 2a Pure-C++20 Dense & MoE HIP Kernel Dispatcher
//
// Zero `<hip/hip_runtime.h>` leakage: safe to include from all host `.cpp` translation units.
// Composed into the unified `KernelRegistry` by Module 4 (`magneto_model`).

#include "magneto/hip_ctx.hpp"
#include "magneto/kernels.hpp"
#include "magneto/types.hpp"

#include <cstdint>

namespace magneto {

class MoeDispatcher {
public:
    MoeDispatcher() = default;
    ~MoeDispatcher() = default;

    MoeDispatcher(const MoeDispatcher&) = delete;
    MoeDispatcher& operator=(const MoeDispatcher&) = delete;

    // Pre-allocates all internal VRAM scratch slabs once (zero runtime allocations in serving).
    Status init(HipDevice& device);

    bool initialized() const noexcept { return initialized_; }

    // Optional speculative tree conv topology for `launch_moe_fused_tail` (`R = 2..16`).
    void set_tree_topology(const int8_t parent[16], uint32_t num_rows);
    void clear_tree_topology() noexcept;

    // Core `KernelRegistry` dense & MoE entrypoints:
    void launch_in_proj(HipStream& s, const InProjDispatch& p);
    void launch_wo_proj(HipStream& s, const WoProjDispatch& p);
    void launch_moe(HipStream& s, const MoeExpertDispatch& p);
    void launch_moe_fused_tail(HipStream& s, const MoeFusedTailDispatch& p);
    void launch_head_screen_greedy(HipStream& s, const HeadScreenDispatch& p);
    void launch_lm_head_full(HipStream& s, const LmHeadFullDispatch& p);

    // Phase 7: Startup GPU-built exact NVFP4 HeadScreen (0-bit-diff greedy argmax for R=1..16).
    Status build_nvfp4_head_screen(HipStream& s, const QuantWeightView& unembed);
    bool   has_nvfp4_head_screen() const noexcept { return has_nvfp4_head_screen_; }
    void   launch_head_screen_nvfp4_multi(HipStream& s,
                                          const DeviceView& hidden,
                                          const QuantWeightView& unembed_exact,
                                          const DeviceView& out_argmax_ids,
                                          const DeviceView& out_max_logits,
                                          uint32_t num_rows,
                                          bool ignore_eos = false,
                                          int32_t eos_token_id = -1);

    // Load-time / prefill helper: dequantizes BF16, P12_Lossless, FP8_PerRow, NVFP4, or MXFP8 -> BF16.
    void launch_dequant_to_bf16(HipStream& s, const QuantWeightView& w, const DeviceView& out_bf16);

    // Reusable single-matrix dense projection (`wo_ud`, `wr`, `sink`, `lm_head`, loop controllers).
    void launch_dense_linear(HipStream& s,
                             const QuantWeightView& w,
                             const DeviceView& x,
                             const DeviceView& gate,
                             const DeviceView& y,
                             const DeviceView& scratch_deq,
                             uint32_t num_rows,
                             bool f32_out,
                             bool fuse_gate,
                             bool exact_rows);

    // G0 diagnostic helper: writes device-computed E2M1[16], E4M3FN[256], UE8M0[256] FP32 tables.
    void launch_quant_lut_verify(HipStream& s,
                                 const DeviceView& out_e2m1_f32_16,
                                 const DeviceView& out_e4m3_f32_256,
                                 const DeviceView& out_ue8m0_f32_256);

private:
    void launch_in_proj_prefill(HipStream& s, const InProjDispatch& p);
    void launch_moe_simt_slice(HipStream& s,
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
                               bool union_has_header);
    void launch_moe_union64(HipStream& s, const MoeExpertDispatch& p,
                            uint32_t num_experts, uint32_t topk,
                            uint32_t hidden_size, uint32_t inter_size);
    void launch_moe_prefill_wmma(HipStream& s, const MoeExpertDispatch& p,
                                 uint32_t num_experts, uint32_t topk,
                                 uint32_t hidden_size, uint32_t inter_size);
    void launch_moe_prefill_blaslt(HipStream& s, const MoeExpertDispatch& p,
                                   uint32_t num_experts, uint32_t topk,
                                   uint32_t hidden_size, uint32_t inter_size);

    HipDevice*   device_      = nullptr;
    bool         initialized_           = false;
    bool         has_nvfp4_head_screen_ = false;
    uint32_t     ring_idx_              = 0u;

    bool         tree_active_       = false;
    uint32_t     tree_rows_         = 0u;
    uint32_t     tree_parent_pk_[4] = {};

    // Pre-allocated discrete VRAM scratch slabs (allocated once in `init()`, zero runtime hipMalloc):
    DeviceBuffer screen_logits_buf_; // [200058] F32 (~0.76 MiB) for HeadScreen
    DeviceBuffer aux_buf_;           // 6 MiB: union ring + HeadScreen ws + SIMT y_pair/x_rot + prefill meta + EXL3 Split-K
    DeviceBuffer deq_scratch_buf_;   // 264 MiB: single-pass T<=4224 grouped WMMA prefill (NVFP4/MXFP8/EXL3) / dequant scratch
    DeviceBuffer dummy_buf_;         // 256 B zeroed device buffer for optional bindings

    // Phase 7: Startup GPU-built exact NVFP4 HeadScreen (~261 MiB for V=200058, D=2304; optional on tight VRAM).
    DeviceBuffer nvhs_weights_buf_;      // Packed: data[V,D/2] | scales[V,D/16] | row_gs[V] | beta[V]
    DeviceBuffer nvhs_scratch_buf_;      // Packed: a_bits[16,V] | NvhsWorkspace (~16.25 KiB)
    uint64_t     nvhs_scales_off_  = 0u;
    uint64_t     nvhs_row_gs_off_  = 0u;
    uint64_t     nvhs_beta_off_    = 0u;
    uint64_t     nvhs_ws_off_      = 0u;
    const void*  nvhs_unembed_ptr_ = nullptr;
    uint32_t     nvhs_vocab_       = 0u;
    uint32_t     nvhs_hidden_      = 0u;
};

} // namespace magneto
