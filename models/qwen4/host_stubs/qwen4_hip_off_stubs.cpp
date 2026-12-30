// models/qwen4/host_stubs/qwen4_hip_off_stubs.cpp
// Link-only stand-ins for the HIP kernel launchers, compiled ONLY when `MAGNETO_ENABLE_HIP` is OFF
// (host C++20 builds, e.g. macOS). Calling any of them is a bug in a CPU build and aborts with its name.
// A launcher added or re-signed in the headers below needs the same change here.

#include "../kernels/qwen4_dflash.hpp"
#include "../kernels/qwen4_dflash_q8.hpp"
#include "../kernels/qwen4_gdn.hpp"
#include "../kernels/qwen4_kernels.hpp"
#include "../kernels/qwen4_mhc.hpp"
#include "../kernels/qwen4_router.hpp"
#include "../src/qwen4_dflash.hpp"

#include <cstdio>
#include <cstdlib>

#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunused-private-field" // no-op RAII scope stubs
#endif

namespace {
[[noreturn]] void hip_off(const char* symbol) noexcept {
    std::fprintf(stderr, "%s: built without MAGNETO_ENABLE_HIP\n", symbol);
    std::abort();
}
} // namespace

namespace magneto::qwen4 {
bool     q4_dflash_fuse_p22_enabled() noexcept { hip_off("qwen4::q4_dflash_fuse_p22_enabled"); }
} // namespace magneto::qwen4

namespace magneto::qwen4::k_dflash_p22 {
int32_t launch_dflash_qkv_rope_ring_q8_p22(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w_qkv,
                                           const void* w_qkv_scales_f16, uint32_t w_bits, const void* q_norm_w_bf16,
                                           const void* k_norm_w_bf16, void* qkv_out_bf16, void* q_out_bf16, void* kv_k_ring,
                                           void* kv_v_ring, uint32_t M, uint32_t K, uint32_t num_q_heads,
                                           uint32_t num_kv_heads, uint32_t head_dim, uint32_t ring_cap, uint32_t pos0, float eps,
                                           float rope_theta, const void* d_step_params) { hip_off("qwen4::k_dflash_p22::launch_dflash_qkv_rope_ring_q8_p22"); }
int32_t launch_dflash_ingest_kv_rope_ring_layers_q8_p22(void* hip_stream, const void* a8, const void* a_scales_f32,
                                                        uint32_t w_bits, const IngestKvLayersP22& layers, uint32_t num_layers,
                                                        uint32_t M, uint32_t K, uint32_t num_q_heads, uint32_t num_kv_heads,
                                                        uint32_t head_dim, uint32_t ring_cap, uint32_t pos0, float eps,
                                                        float rope_theta, const void* d_step_params) { hip_off("qwen4::k_dflash_p22::launch_dflash_ingest_kv_rope_ring_layers_q8_p22"); }
} // namespace magneto::qwen4::k_dflash_p22

namespace magneto::qwen4::k_dflash_q8 {
int32_t launch_dflash_block_attn_q8_p29w4(void* hip_stream, const void* q_rot_bf16, const void* kv_k_ring,
                                          const void* kv_v_ring, void* scratch_ml, void* scratch_acc,
                                          void* out_attn_bf16_or_null, void* a8, void* a_scales_f32, uint32_t T,
                                          uint32_t pos0, uint32_t valid_pos_lo, uint32_t num_q_heads, uint32_t num_kv_heads,
                                          uint32_t head_dim, uint32_t ring_cap, uint32_t window, uint32_t num_splits,
                                          const void* d_step_params, bool is_causal, void* counters_u32,
                                          uint32_t counters_cap) { hip_off("qwen4::k_dflash_q8::launch_dflash_block_attn_q8_p29w4"); }
} // namespace magneto::qwen4::k_dflash_q8

namespace magneto::qwen4::k_dflash_short {
int32_t launch_exl3_q4_short_logits_f32(void* hip_stream, const void* x_rot_f16, const void* q4_data,
                                        const void* gscale_u16, const void* srow_f32, void* out_logits_f32,
                                        uint32_t M, uint32_t V_short, uint32_t K) { hip_off("qwen4::k_dflash_short::launch_exl3_q4_short_logits_f32"); }
} // namespace magneto::qwen4::k_dflash_short

namespace magneto::qwen4 {
bool     q4_dflash_fuse_p21_enabled() noexcept { hip_off("qwen4::q4_dflash_fuse_p21_enabled"); }
bool     q4_dflash_mega_p23_enabled() noexcept { hip_off("qwen4::q4_dflash_mega_p23_enabled"); }
bool     q4_dflash_q4_opt_p29_enabled() noexcept { hip_off("qwen4::q4_dflash_q4_opt_p29_enabled"); }
int      qwen4_df_head_greedy_p29w2_mode() noexcept { hip_off("qwen4::qwen4_df_head_greedy_p29w2_mode"); }
bool     qwen4_df_sel_fast_p29w4_enabled() noexcept { hip_off("qwen4::qwen4_df_sel_fast_p29w4_enabled"); }
bool     qwen4_df_tp2_fuse_ar_p29w6_enabled() noexcept { hip_off("qwen4::qwen4_df_tp2_fuse_ar_p29w6_enabled"); }
bool     qwen4_df_tp2_f32_ar_p32_enabled() noexcept { hip_off("qwen4::qwen4_df_tp2_f32_ar_p32_enabled"); }
} // namespace magneto::qwen4

namespace magneto::qwen4::k_dflash_p21 {
int32_t launch_dflash_kp_dyn_conv_q8_p21(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w_kp,
                                         const void* w_kp_scales_f16, uint32_t w_bits, const void* x_bf16,
                                         const void* base_k_bf16, void* dyn_out_bf16, void* c_out_bf16, void* a8_out,
                                         void* a_scales_out_f32, uint32_t T, uint32_t H, uint32_t G, uint32_t K_conv,
                                         uint32_t seq_len) { hip_off("qwen4::k_dflash_p21::launch_dflash_kp_dyn_conv_q8_p21"); }
} // namespace magneto::qwen4::k_dflash_p21

namespace magneto::qwen4::k_dflash_p23 {
int32_t launch_dflash_res_norm_kp_dyn_conv_q8_p23(void* hip_stream, const void* rn_x_bf16, const void* rn_dyn_bf16,
                                                  const void* rn_base_k_bf16, const void* rn_residual_bf16,
                                                  const void* rn_norm_w_bf16, void* rn_out_res_bf16, void* rn_out_norm_bf16,
                                                  float eps, const void* w_kp, const void* w_kp_scales_f16, uint32_t w_bits,
                                                  const void* base_k_bf16, void* dyn_out_bf16, void* c_out_bf16, void* a8_out,
                                                  void* a_scales_out_f32, uint32_t T, uint32_t H, uint32_t G, uint32_t K_conv,
                                                  uint32_t seq_len) { hip_off("qwen4::k_dflash_p23::launch_dflash_res_norm_kp_dyn_conv_q8_p23"); }
} // namespace magneto::qwen4::k_dflash_p23

namespace magneto::qwen4::k_dflash_p29 {
int32_t launch_linear_q4_0_p29(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4,
                               const void* w_scales_f16, void* out_bf16, uint32_t M, uint32_t N, uint32_t K) { hip_off("qwen4::k_dflash_p29::launch_linear_q4_0_p29"); }
int32_t launch_swiglu_gu_q4_0_to_q8_p29(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4_gu,
                                        const void* w_scales_gu_f16, void* out_mid_q8, void* out_mid_q8_scales, uint32_t M,
                                        uint32_t I, uint32_t K) { hip_off("qwen4::k_dflash_p29::launch_swiglu_gu_q4_0_to_q8_p29"); }
int32_t launch_linear_q4_0_f32_p32(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4,
                                   const void* w_scales_f16, void* out_f32, uint32_t M, uint32_t N, uint32_t K) { hip_off("qwen4::k_dflash_p29::launch_linear_q4_0_f32_p32"); }
} // namespace magneto::qwen4::k_dflash_p29

namespace magneto::qwen4::k_dflash_p29w2 {
int32_t launch_dflash_greedy_finalize_p29w2(void* hip_stream, const void* ids0_i32, const void* vals0_f32, int32_t id_offset0,
                                            float output_multiplier, float softcap, uint32_t vocab, int32_t eos_token_id,
                                            uint32_t ignore_eos, uint32_t M, void* out_k_u32, void* out_ids_i32,
                                            void* out_probs_f32) { hip_off("qwen4::k_dflash_p29w2::launch_dflash_greedy_finalize_p29w2"); }
int32_t launch_dflash_p2p_push_argmax_p29w2(void* hip_stream, const void* ids_i32, const void* vals_f32, uint32_t M,
                                            void* peer_recv, void* ctrl_u64) { hip_off("qwen4::k_dflash_p29w2::launch_dflash_p2p_push_argmax_p29w2"); }
int32_t launch_dflash_p2p_merge_argmax_p29w2(void* hip_stream, const void* ids0_i32, const void* vals0_f32, int32_t id_offset0,
                                             const void* local_recv, int32_t id_offset1, void* ctrl_u64, uint64_t spin_limit,
                                             uint32_t relax, float output_multiplier, float softcap, uint32_t vocab,
                                             int32_t eos_token_id, uint32_t ignore_eos, uint32_t M, void* out_k_u32,
                                             void* out_ids_i32, void* out_probs_f32) { hip_off("qwen4::k_dflash_p29w2::launch_dflash_p2p_merge_argmax_p29w2"); }
int32_t launch_dflash_p2p_wait_merge_top16_p29w2(void* hip_stream, const void* local_flag_u64, void* ctrl_u64, uint64_t spin_limit,
                                                 uint32_t relax, const void* ids0_i32, const void* vals0_f32, int32_t base0,
                                                 const void* ids1_i32, const void* vals1_f32, int32_t base1, uint32_t n_remote,
                                                 float output_multiplier, void* out_ids_i32, void* out_vals_f32, uint32_t k) { hip_off("qwen4::k_dflash_p29w2::launch_dflash_p2p_wait_merge_top16_p29w2"); }
} // namespace magneto::qwen4::k_dflash_p29w2

namespace magneto::qwen4::k_dflash_p29w4 {
int32_t launch_dflash_p2p_wait_merge_select_p29w4(void* hip_stream, const void* local_flag_u64, void* ctrl_u64, uint64_t spin_limit,
                                                  uint32_t relax, const void* ids0_i32, const void* vals0_f32, int32_t base0,
                                                  const void* ids1_i32, const void* vals1_f32, int32_t base1, uint32_t n_remote,
                                                  float output_multiplier, void* out_ids_i32, void* out_vals_f32, uint32_t k,
                                                  const DfSelArgsP29W4& sel) { hip_off("qwen4::k_dflash_p29w4::launch_dflash_p2p_wait_merge_select_p29w4"); }
} // namespace magneto::qwen4::k_dflash_p29w4

namespace magneto::qwen4::k_dflash_p29w5 {
int32_t launch_dflash_tp2_copy_rows_p29w5(void* hip_stream, const Tp2CopyRowsP29W5& a) { hip_off("qwen4::k_dflash_p29w5::launch_dflash_tp2_copy_rows_p29w5"); }
} // namespace magneto::qwen4::k_dflash_p29w5

namespace magneto::qwen4::k_dflash_q8 {
int32_t launch_linear_q8_0_f32_p32(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w8,
                                   const void* w_scales_f16, void* out_f32, uint32_t M, uint32_t N, uint32_t K) { hip_off("qwen4::k_dflash_q8::launch_linear_q8_0_f32_p32"); }
} // namespace magneto::qwen4::k_dflash_q8

namespace magneto::qwen4::k_dflash_p29w6 {
int32_t launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6(void* hip_stream, const DfArP29W6& ar, const DfArResNormP29W6& a) { hip_off("qwen4::k_dflash_p29w6::launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6"); }
} // namespace magneto::qwen4::k_dflash_p29w6

namespace magneto::qwen4 {
Status launch_ple_tree_conv_add_p25(HipStream& stream, const Q4Batch& batch, const DeviceView& tree, const DeviceView& h,
                                    const DeviceView& gv, const DeviceView& norm_conv_w, const DeviceView& conv_w,
                                    const SlotStateView& conv_state, const DeviceView& workspace, uint32_t hidden,
                                    uint32_t hc, float eps) { hip_off("qwen4::launch_ple_tree_conv_add_p25"); }
Status launch_gdn_tree_mt_step_p25(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& tree,
                                   const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw,
                                   const DeviceView& ab_x, const DeviceView& ab_wa, const DeviceView& ab_wb, uint32_t hidden,
                                   const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                   const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out) { hip_off("qwen4::launch_gdn_tree_mt_step_p25"); }
Status launch_gqa_tree_q_gate_rope_p25(HipStream& stream, const Q4Batch& batch, const GqaDims& dims, const DeviceView& tree,
                                       const DeviceView& qg, const DeviceView& k_raw, const DeviceView& v_raw,
                                       const DeviceView& q_norm_w, const DeviceView& k_norm_w, const PagedKvView& kv,
                                       const DeviceView& q_out, const DeviceView& gate_out, float eps) { hip_off("qwen4::launch_gqa_tree_q_gate_rope_p25"); }
Status launch_qsa_tree_index_select_p25(HipStream& stream, const Q4Batch& batch, const QsaDims& dims, const DeviceView& tree,
                                        const DeviceView& iqk_raw, const DeviceView& q_ln_w, const DeviceView& k_ln_w,
                                        const QsaBuffers& bufs, const DeviceView& iq_out, const DeviceView& ik_tree,
                                        const DeviceView& scores, const DeviceView& sel_idx, const DeviceView& sel_count,
                                        uint32_t max_ctx_tokens, float eps) { hip_off("qwen4::launch_qsa_tree_index_select_p25"); }
Status launch_gqa_tree_attn_gate_p25(HipStream& stream, const Q4Batch& batch, const GqaDims& dims, const DeviceView& tree,
                                     const DeviceView& q, const DeviceView& gate, const PagedKvView& kv,
                                     const DeviceView& sel_idx, const DeviceView& sel_count, const DeviceView& out,
                                     const DeviceView& workspace) { hip_off("qwen4::launch_gqa_tree_attn_gate_p25"); }
Status launch_gqa_compact_tree_kv_p25(HipStream& stream, const Q4TreeCompactArgs& args) { hip_off("qwen4::launch_gqa_compact_tree_kv_p25"); }
Status launch_gdn_fused_t1_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                                const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w, const DeviceView& A_log,
                                const DeviceView& dt_bias, const SlotStateView& conv_state, const SlotStateView& state,
                                const DeviceView& o_out, const Q4GdnPreqOut& preq) { hip_off("qwen4::launch_gdn_fused_t1_step"); }
Status launch_gdn_ab_t1_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                 const Q4GdnPreqOut& preq) { hip_off("qwen4::launch_gdn_ab_t1_step_p18"); }
Status launch_gdn_chunk64_prefill(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& q,
                                  const DeviceView& k, const DeviceView& v, const DeviceView& beta, const DeviceView& g,
                                  const SlotStateView& state, const DeviceView& o_out, const DeviceView& workspace,
                                  const Q4GdnPreqOut& preq) { hip_off("qwen4::launch_gdn_chunk64_prefill"); }
bool     qwen4_gdn_p28_enabled() noexcept { hip_off("qwen4::qwen4_gdn_p28_enabled"); }
Status launch_gdn_fused_mt_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                                const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w, const DeviceView& A_log,
                                const DeviceView& dt_bias, const SlotStateView& conv_state, const SlotStateView& state,
                                const DeviceView& o_out, const DeviceView& workspace, const Q4GdnPreqOut& preq) { hip_off("qwen4::launch_gdn_fused_mt_step"); }
Status launch_gdn_ab_mt_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                 const Q4GdnPreqOut& preq) { hip_off("qwen4::launch_gdn_ab_mt_step_p18"); }
bool     qwen4_gdn_mt_preq_p29_enabled() noexcept { hip_off("qwen4::qwen4_gdn_mt_preq_p29_enabled"); }
Status launch_gdn_fused_t1_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                                const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w,
                                const DeviceView& A_log, const DeviceView& dt_bias, const SlotStateView& conv_state,
                                const SlotStateView& state, const DeviceView& o_out,
                                const Q4GdnFitq2PreqOut& preq) { hip_off("qwen4::launch_gdn_fused_t1_step(fitq2)"); }
Status launch_gdn_ab_t1_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                 const Q4GdnFitq2PreqOut& preq) { hip_off("qwen4::launch_gdn_ab_t1_step_p18(fitq2)"); }
Status launch_gdn_fused_mt_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                                const DeviceView& a_raw, const DeviceView& b_raw, const DeviceView& conv_w,
                                const DeviceView& A_log, const DeviceView& dt_bias, const SlotStateView& conv_state,
                                const SlotStateView& state, const DeviceView& o_out, const DeviceView& workspace,
                                const Q4GdnFitq2PreqOut& preq) { hip_off("qwen4::launch_gdn_fused_mt_step(fitq2)"); }
Status launch_gdn_ab_mt_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                 const Q4GdnFitq2PreqOut& preq) { hip_off("qwen4::launch_gdn_ab_mt_step_p18(fitq2)"); }
void     qwen4_gdn_set_w10_opt_override_for_test(int) { hip_off("qwen4::qwen4_gdn_set_w10_opt_override_for_test"); }
uint64_t qwen4_gdn_w10_engaged_for_test() noexcept { hip_off("qwen4::qwen4_gdn_w10_engaged_for_test"); }
void     qwen4_gdn_set_w9_fitq2_fuse_override_for_test(int mode) { hip_off("qwen4::qwen4_gdn_set_w9_fitq2_fuse_override_for_test"); }
bool     qwen4_gdn_w9_fitq2_fuse_enabled() noexcept { hip_off("qwen4::qwen4_gdn_w9_fitq2_fuse_enabled"); }
uint64_t qwen4_gdn_w9_fitq2_fuse_launches_for_test() noexcept { hip_off("qwen4::qwen4_gdn_w9_fitq2_fuse_launches_for_test"); }
void     qwen4_gdn_reset_w9_fitq2_fuse_launches_for_test() noexcept { hip_off("qwen4::qwen4_gdn_reset_w9_fitq2_fuse_launches_for_test"); }
} // namespace magneto::qwen4

namespace magneto::qwen4 {
Status launch_zero_centered_rmsnorm_bf16(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                         const DeviceView& y, uint32_t num_groups, uint32_t group_size,
                                         float eps, uint32_t weight_groups) { hip_off("qwen4::launch_zero_centered_rmsnorm_bf16"); }
Status launch_gated_rmsnorm_bf16(HipStream& stream, const DeviceView& x, const DeviceView& z,
                                 const DeviceView& w, const DeviceView& y, uint32_t num_groups,
                                 uint32_t group_size, float eps) { hip_off("qwen4::launch_gated_rmsnorm_bf16"); }
bool q4_gated_rms_hadq_w14_enabled() noexcept { hip_off("qwen4::q4_gated_rms_hadq_w14_enabled"); }
Status launch_gated_rmsnorm_had_quant_w14(HipStream& stream, const DeviceView& x, const DeviceView& z,
                                          const DeviceView& w, const DeviceView& suh_f16, const DeviceView& dense_ws,
                                          uint32_t T, uint32_t nv, float eps, uint64_t a_i8_off,
                                          uint64_t a_scale_off, uint64_t done_off, uint64_t done_bytes) { hip_off("qwen4::launch_gated_rmsnorm_had_quant_w14"); }
bool q4_gdn_rms_fitq_p17_enabled() noexcept { hip_off("qwen4::q4_gdn_rms_fitq_p17_enabled"); }
Status launch_q4_gdn_gated_rmsnorm_fitq_quant_p17(HipStream& stream, const DeviceView& o, const DeviceView& z,
                                                  const DeviceView& norm_w, const DeviceView& sign_in_u32,
                                                  const DeviceView& a_i8_out, const DeviceView& amax_out,
                                                  const DeviceView& suma_out, uint32_t T, uint32_t nv, float eps) { hip_off("qwen4::launch_q4_gdn_gated_rmsnorm_fitq_quant_p17"); }
Status launch_q4_gdn_gated_rmsnorm_fitq2_quant(HipStream& stream, const DeviceView& o, const DeviceView& z,
                                               const DeviceView& norm_w, const DeviceView& sign_in_u32,
                                               const DeviceView& a_i8_out, const DeviceView& scale_blk_out,
                                               const DeviceView& wsuma_out, uint32_t T, uint32_t nv, float eps) { hip_off("qwen4::launch_q4_gdn_gated_rmsnorm_fitq2_quant"); }
Status launch_q4_argmax_f32(HipStream& stream, const DeviceView& logits_f32, const DeviceView& out_ids,
                            const DeviceView& out_vals, uint32_t num_rows, uint32_t vocab_local) { hip_off("qwen4::launch_q4_argmax_f32"); }
Status launch_q4_capture_tap_bf16(HipStream& stream, const DeviceView& src, const DeviceView& dst, uint32_t num_tokens,
                                  uint32_t hidden, uint32_t hc, uint32_t num_taps, uint32_t tap_idx, Q4TapSrc mode) { hip_off("qwen4::launch_q4_capture_tap_bf16"); }
Status launch_q4_multi_linear_bf16(HipStream& stream, const DeviceView& x, const MultiLinearTarget* targets,
                                   uint32_t count, uint32_t T, uint32_t K, bool f32_out) { hip_off("qwen4::launch_q4_multi_linear_bf16"); }
Status launch_q4_gdn_ab_bf16(HipStream& stream, const DeviceView& x, const DeviceView& w_a, const DeviceView& w_b,
                             const DeviceView& y_a, const DeviceView& y_b, uint32_t T, uint32_t N, uint32_t K) { hip_off("qwen4::launch_q4_gdn_ab_bf16"); }
bool q4_gdn_ab_hadq_w14_enabled() noexcept { hip_off("qwen4::q4_gdn_ab_hadq_w14_enabled"); }
Status launch_q4_gdn_ab_had_quant_w14(HipStream& stream, const DeviceView& x, const DeviceView& w_a,
                                      const DeviceView& w_b, const DeviceView& suh_f16, const DeviceView& y_a,
                                      const DeviceView& y_b, const DeviceView& dense_ws, uint32_t T, uint32_t N,
                                      uint32_t K, uint64_t a_i8_off, uint64_t a_scale_off, uint64_t done_off,
                                      uint64_t done_bytes) { hip_off("qwen4::launch_q4_gdn_ab_had_quant_w14"); }
Status launch_q4_router_bf16_wmma(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& y_f32,
                                  uint32_t m, uint32_t n, uint32_t k, uint32_t split_k) { hip_off("qwen4::launch_q4_router_bf16_wmma"); }
bool q4_router_wmma_enabled() noexcept { hip_off("qwen4::q4_router_wmma_enabled"); }
Status launch_q4_router_bf16_fast(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& y_f32,
                                  uint32_t m, uint32_t n, uint32_t k) { hip_off("qwen4::launch_q4_router_bf16_fast"); }
bool q4_router_fast_enabled() noexcept { hip_off("qwen4::q4_router_fast_enabled"); }
Status launch_q4_topk_softmax_fast(HipStream& stream, const DeviceView& logits, const DeviceView& topk_ids,
                                   const DeviceView& topk_w, uint32_t num_tokens, uint32_t num_experts,
                                   uint32_t topk, bool norm_topk_prob) { hip_off("qwen4::launch_q4_topk_softmax_fast"); }
bool q4_topk_fast_enabled() noexcept { hip_off("qwen4::q4_topk_fast_enabled"); }
Status launch_q4_router_bf16_exact_fast(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                        const DeviceView& y_f32, uint32_t m, uint32_t n, uint32_t k) { hip_off("qwen4::launch_q4_router_bf16_exact_fast"); }
bool q4_router_exact_fast_enabled() noexcept { hip_off("qwen4::q4_router_exact_fast_enabled"); }
Status launch_q4_router_topk_bf16_exact(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                        const DeviceView& logits_f32, const DeviceView& topk_ids,
                                        const DeviceView& topk_w, uint32_t m, uint32_t n, uint32_t k,
                                        uint32_t topk, bool norm_topk_prob) { hip_off("qwen4::launch_q4_router_topk_bf16_exact"); }
bool q4_router_topk_fused_enabled() noexcept { hip_off("qwen4::q4_router_topk_fused_enabled"); }
bool     q4_router_wmma_fused_w15_enabled() noexcept { hip_off("qwen4::q4_router_wmma_fused_w15_enabled"); }
uint64_t q4_router_wmma_fused_w15_ws_bytes() noexcept { hip_off("qwen4::q4_router_wmma_fused_w15_ws_bytes"); }
Status   launch_q4_router_topk_bf16_wmma_w15(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                             const DeviceView& lg, const DeviceView& ids, const DeviceView& wts,
                                             const DeviceView& wmma_ws, uint32_t m, uint32_t n,
                                             uint32_t k, uint32_t topk, bool renorm) { hip_off("qwen4::launch_q4_router_topk_bf16_wmma_w15"); }
Status launch_q4_linear_bf16_wmma_bm16(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                       const DeviceView& y, const DeviceView& workspace, uint32_t m, uint32_t n,
                                       uint32_t k, bool f32_out) { hip_off("qwen4::launch_q4_linear_bf16_wmma_bm16"); }
Status launch_hc_quantize_i8(HipStream& stream, const DeviceView& w_bf16, const DeviceView& w_i8,
                             const DeviceView& w_scale_f32, uint32_t rows, uint32_t cols) { hip_off("qwen4::launch_hc_quantize_i8"); }
Status launch_hc_quantize_w32(HipStream& stream, const DeviceView& w_bf16, const DeviceView& w_q,
                              const DeviceView& w_scale_f16, uint32_t rows, uint32_t cols) { hip_off("qwen4::launch_hc_quantize_w32"); }
bool hc_int8_direct_enabled() noexcept { hip_off("qwen4::hc_int8_direct_enabled"); }
bool hc_quant_q8_enabled() noexcept { hip_off("qwen4::hc_quant_q8_enabled"); }
bool hc_w32_supported(const HcWeights& w, bool with_inj) noexcept { hip_off("qwen4::hc_w32_supported"); }
Status launch_hc_enter(HipStream& stream, const DeviceView& x, const DeviceView& h,
                       uint32_t num_tokens, uint32_t hidden, uint32_t hc) { hip_off("qwen4::launch_hc_enter"); }
Status launch_embed_gather(HipStream& stream, const DeviceView& table, const DeviceView& token_ids,
                           const DeviceView& x_out, uint32_t num_tokens, uint32_t hidden) { hip_off("qwen4::launch_embed_gather"); }
Status launch_hc_enter_embed(HipStream& stream, const DeviceView& table, const DeviceView& token_ids,
                             const DeviceView& x_out, const DeviceView& h_out, uint32_t num_tokens,
                             uint32_t hidden, uint32_t hc) { hip_off("qwen4::launch_hc_enter_embed"); }
Status launch_hc_read(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                      const DeviceView& inj_out, const DeviceView& workspace, uint32_t num_tokens,
                      float eps) { hip_off("qwen4::launch_hc_read"); }
Status launch_hc_write(HipStream& stream, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                       const DeviceView& inj, uint32_t num_tokens, uint32_t hidden,
                       uint32_t hc) { hip_off("qwen4::launch_hc_write"); }
Status launch_hc_mixer(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                       const DeviceView& workspace, uint32_t num_tokens, float eps) { hip_off("qwen4::launch_hc_mixer"); }
bool hc_fuse_write_norm_enabled() noexcept { hip_off("qwen4::hc_fuse_write_norm_enabled"); }
bool hc_wmma_exact_enabled() noexcept { hip_off("qwen4::hc_wmma_exact_enabled"); }
bool hc_p2p_write_norm_supported(const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                                 uint32_t num_tokens) noexcept { hip_off("qwen4::hc_p2p_write_norm_supported"); }
uint64_t hc_wmma_done_offset_bytes(uint32_t num_tokens, uint32_t hidden, uint32_t hc,
                                   uint32_t lowrank) noexcept { hip_off("qwen4::hc_wmma_done_offset_bytes"); }
Status launch_hc_read_from_hn(HipStream& stream, const HcWeights& w, const DeviceView& x_out, const DeviceView& inj_out,
                              const DeviceView& workspace, uint32_t num_tokens) { hip_off("qwen4::launch_hc_read_from_hn"); }
bool q4_pf_hc_sp_p17_enabled() noexcept { hip_off("qwen4::q4_pf_hc_sp_p17_enabled"); }
bool hc_sp_rows_supported_p17(const HcWeights& w, uint32_t full_tokens, uint32_t row_off, uint32_t row_cnt) noexcept { hip_off("qwen4::hc_sp_rows_supported_p17"); }
Status launch_hc_read_f_rows_p17(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                                 const DeviceView& x_out, const DeviceView* inj_out, const DeviceView& workspace,
                                 uint32_t full_tokens, uint32_t row_off, uint32_t row_cnt, float eps) { hip_off("qwen4::launch_hc_read_f_rows_p17"); }
Status launch_hc_write_read_f_rows_p17(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                                       const DeviceView& y, Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                                       const DeviceView& workspace, uint32_t full_tokens, uint32_t row_off, uint32_t row_cnt,
                                       float eps) { hip_off("qwen4::launch_hc_write_read_f_rows_p17"); }
Status launch_hc_write_read(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& y,
                            Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                            const DeviceView& workspace, uint32_t num_tokens, float eps) { hip_off("qwen4::launch_hc_write_read"); }
Status launch_hc_read_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                        const DeviceView& x_out, const DeviceView& inj_out, const DeviceView& workspace,
                        uint32_t num_tokens, float eps) { hip_off("qwen4::launch_hc_read_f"); }
bool q4_hc_write_down_w14_enabled() noexcept { hip_off("qwen4::q4_hc_write_down_w14_enabled"); }
Status launch_hc_write_read_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                              const DeviceView& y, Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                              const DeviceView& workspace, uint32_t num_tokens, float eps) { hip_off("qwen4::launch_hc_write_read_f"); }
Status launch_hc_mixer_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                         const DeviceView& x_out, const DeviceView& workspace, uint32_t num_tokens,
                         float eps) { hip_off("qwen4::launch_hc_mixer_f"); }
Status launch_ple_fp8_to_bf16(HipStream& stream, const DeviceView& e_fp8, const DeviceView& e_bf16,
                              uint64_t num_elems, float weight_scale) { hip_off("qwen4::launch_ple_fp8_to_bf16"); }
Status launch_ple_gate_gv(HipStream& stream, const DeviceView& k_proj, const DeviceView& h,
                          const DeviceView& v, const DeviceView& norm_key_w, const DeviceView& norm_query_w,
                          const DeviceView& gv_out, uint32_t num_tokens, uint32_t hidden,
                          uint32_t hc, float eps) { hip_off("qwen4::launch_ple_gate_gv"); }
Status launch_ple_dilated_conv_add(HipStream& stream, const Q4Batch& batch, const DeviceView& h,
                                   const DeviceView& gv, const DeviceView& norm_conv_w, const DeviceView& conv_w,
                                   const SlotStateView& conv_state, const DeviceView& workspace,
                                   uint32_t hidden, uint32_t hc, float eps) { hip_off("qwen4::launch_ple_dilated_conv_add"); }
Status launch_gdn_conv_qk_beta_g(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                 const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state,
                                 const DeviceView& q_out, const DeviceView& k_out, const DeviceView& v_out,
                                 const DeviceView& beta_out, const DeviceView& g_out, const DeviceView& workspace) { hip_off("qwen4::launch_gdn_conv_qk_beta_g"); }
Status launch_gdn_recurrent_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                 const DeviceView& q, const DeviceView& k, const DeviceView& v,
                                 const DeviceView& beta, const DeviceView& g,
                                 const SlotStateView& state, const DeviceView& o_out) { hip_off("qwen4::launch_gdn_recurrent_step"); }
Status launch_gdn_fused_t1_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw,
                                const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out) { hip_off("qwen4::launch_gdn_fused_t1_step"); }
Status launch_gdn_conv_only(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                            const DeviceView& conv_w, const SlotStateView& conv_state, const DeviceView& workspace) { hip_off("qwen4::launch_gdn_conv_only"); }
Status launch_gdn_recurrent_step_from_conv(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                           const DeviceView& conv_out, const DeviceView& a_raw,
                                           const DeviceView& b_raw, const DeviceView& A_log,
                                           const DeviceView& dt_bias, const SlotStateView& state,
                                           const DeviceView& o_out) { hip_off("qwen4::launch_gdn_recurrent_step_from_conv"); }
bool q4_gdn_fuse_qknorm_enabled() noexcept { hip_off("qwen4::q4_gdn_fuse_qknorm_enabled"); }
bool gdn_fused_mt_step_supported(const Q4Batch& batch, const GdnDims& dims) noexcept { hip_off("qwen4::gdn_fused_mt_step_supported"); }
Status launch_gdn_fused_mt_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw,
                                const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                const DeviceView& workspace) { hip_off("qwen4::launch_gdn_fused_mt_step"); }
bool q4_gdn_fuse_conv_mt_enabled() noexcept { hip_off("qwen4::q4_gdn_fuse_conv_mt_enabled"); }
Status launch_gdn_chunk64_prefill(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                  const DeviceView& q, const DeviceView& k, const DeviceView& v,
                                  const DeviceView& beta, const DeviceView& g,
                                  const SlotStateView& state, const DeviceView& o_out,
                                  const DeviceView& workspace) { hip_off("qwen4::launch_gdn_chunk64_prefill"); }
Status launch_gqa_split_q_gate_rope(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                    const DeviceView& qg, const DeviceView& k_raw, const DeviceView& v_raw,
                                    const DeviceView& q_norm_w, const DeviceView& k_norm_w,
                                    const PagedKvView& kv, const DeviceView& q_out, const DeviceView& gate_out,
                                    float eps) { hip_off("qwen4::launch_gqa_split_q_gate_rope"); }
Status launch_gqa_paged_attn_gate(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                  const DeviceView& q, const DeviceView& gate, const PagedKvView& kv,
                                  const DeviceView& sel_idx, const DeviceView& sel_count, uint32_t sel_stride,
                                  const DeviceView& out, const DeviceView& workspace, bool rows_exact) { hip_off("qwen4::launch_gqa_paged_attn_gate"); }
Status launch_gqa_dense_attn_gate(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                  const DeviceView& q, const DeviceView& gate, const PagedKvView& kv,
                                  const DeviceView& out, const DeviceView& workspace, bool rows_exact) { hip_off("qwen4::launch_gqa_dense_attn_gate"); }
Status launch_qsa_index_and_select_ex(HipStream& stream, const Q4Batch& batch, const QsaDims& dims,
                                      const DeviceView& iqk_raw, const DeviceView& q_ln_w, const DeviceView& k_ln_w,
                                      const QsaBuffers& bufs, const DeviceView& iq_out, const DeviceView& ik_out,
                                      const DeviceView& scores, const DeviceView& sel_idx,
                                      const DeviceView& sel_count, uint32_t max_ctx_tokens, float eps,
                                      bool skip_select) { hip_off("qwen4::launch_qsa_index_and_select_ex"); }
Status launch_moe_topk_softmax(HipStream& stream, const DeviceView& logits, const DeviceView& topk_ids,
                               const DeviceView& topk_w, uint32_t num_tokens, uint32_t num_experts,
                               uint32_t topk, bool norm_topk_prob) { hip_off("qwen4::launch_moe_topk_softmax"); }
Status launch_moe_topk_and_bucket(HipStream& stream, const DeviceView& logits, const DeviceView& topk_ids,
                                  const DeviceView& topk_w, const DeviceView& workspace, uint32_t num_tokens,
                                  uint32_t num_experts, uint32_t topk,
                                  bool norm_topk_prob) { hip_off("qwen4::launch_moe_topk_and_bucket"); }
Status launch_moe_fp8_routed(HipStream& stream, const DeviceView& x, const DeviceView& topk_ids,
                             const DeviceView& topk_w, const MoeFp8Experts& experts, const DeviceView& out_f32,
                             const DeviceView& workspace, uint32_t num_tokens, uint32_t topk,
                             bool rows_exact, bool prebucketed) { hip_off("qwen4::launch_moe_fp8_routed"); }
void   moe_routed_ws_offs_and_mid(uint32_t num_tokens, uint32_t topk, uint32_t inter, uint32_t hidden,
                                  uint64_t* off_offs, uint64_t* off_sorted, uint64_t* off_mid) noexcept { hip_off("qwen4::moe_routed_ws_offs_and_mid"); }
Status launch_q4_calib_gram_bf16(HipStream& stream, const DeviceView& x_bf16, const DeviceView& out_h_f32,
                                 uint32_t rows, uint32_t dim) { hip_off("qwen4::launch_q4_calib_gram_bf16"); }
Status launch_q4_calib_moe_down_gram_bf16(HipStream& stream, const DeviceView& mid0_bf16,
                                          const DeviceView& mid1_bf16, const DeviceView& offs_u32,
                                          const DeviceView& sorted_u32, const DeviceView& out_h_f32,
                                          const DeviceView& out_counts_u64, uint32_t num_experts,
                                          uint32_t inter_local) { hip_off("qwen4::launch_q4_calib_moe_down_gram_bf16"); }
Status launch_moe_shared_combine(HipStream& stream, const DeviceView& x, const MoeSharedExpert& shared,
                                 const DeviceView& routed_f32, const DeviceView& out, Q4DType out_dtype,
                                 const DeviceView& workspace, uint32_t num_tokens, bool rows_exact) { hip_off("qwen4::launch_moe_shared_combine"); }
Status launch_moe_shared_act(HipStream& stream, const DeviceView& gate_f32, const DeviceView& up_f32,
                             const DeviceView& x, const DeviceView& gate_inp, const DeviceView& mid,
                             const DeviceView& sgate, uint32_t num_tokens, uint32_t hidden, uint32_t inter) { hip_off("qwen4::launch_moe_shared_act"); }
Status launch_moe_shared_scale_add(HipStream& stream, const DeviceView& routed_f32, const DeviceView& shared_f32,
                                   const DeviceView& sgate, const DeviceView& out, Q4DType out_dtype,
                                   uint32_t num_tokens, uint32_t hidden) { hip_off("qwen4::launch_moe_shared_scale_add"); }
bool     q4_gdn_ab_mt_p18_enabled() noexcept { hip_off("qwen4::q4_gdn_ab_mt_p18_enabled"); }
bool gdn_ab_t1_step_p18_supported(const Q4Batch& batch, const GdnDims& dims, const DeviceView& x, const DeviceView& w_a,
                                  const DeviceView& w_b, uint32_t hidden) noexcept { hip_off("qwen4::gdn_ab_t1_step_p18_supported"); }
bool gdn_ab_mt_step_p18_supported(const Q4Batch& batch, const GdnDims& dims, const DeviceView& x, const DeviceView& w_a,
                                  const DeviceView& w_b, uint32_t hidden) noexcept { hip_off("qwen4::gdn_ab_mt_step_p18_supported"); }
Status launch_gdn_ab_t1_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out) { hip_off("qwen4::launch_gdn_ab_t1_step_p18"); }
Status launch_gdn_ab_mt_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out) { hip_off("qwen4::launch_gdn_ab_mt_step_p18"); }
bool     q4_gqa_fuse_p18_enabled() noexcept { hip_off("qwen4::q4_gqa_fuse_p18_enabled"); }
bool     gqa_rope_qsa_update_p18_supported(const Q4Batch& batch) noexcept { hip_off("qwen4::gqa_rope_qsa_update_p18_supported"); }
Status launch_gqa_rope_qsa_update_p18(HipStream& stream, const Q4Batch& batch, const GqaDims& dims, const DeviceView& qg,
                                      const DeviceView& k_raw, const DeviceView& v_raw, const DeviceView& q_norm_w,
                                      const DeviceView& k_norm_w, const PagedKvView& kv, const DeviceView& q_out,
                                      const DeviceView& gate_out, float eps, const QsaDims& qdims,
                                      const DeviceView& iqk_raw, const DeviceView& idx_q_ln, const DeviceView& idx_k_ln,
                                      const QsaBuffers& bufs, const DeviceView& iq_out, const DeviceView& ik_out) { hip_off("qwen4::launch_gqa_rope_qsa_update_p18"); }
Status launch_qsa_score_select_p18(HipStream& stream, const Q4Batch& batch, const QsaBuffers& bufs, const DeviceView& iq_out,
                                   const DeviceView& scores, const DeviceView& sel_idx, const DeviceView& sel_count,
                                   uint32_t max_ctx_tokens, bool skip_select) { hip_off("qwen4::launch_qsa_score_select_p18"); }
} // namespace magneto::qwen4

namespace magneto::qwen4 {
bool   hc_write_read_f_tokens_p21_supported(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                                            const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                                            uint32_t full_tokens, uint32_t tok_offset, uint32_t tok_count) noexcept { hip_off("qwen4::hc_write_read_f_tokens_p21_supported"); }
uint32_t q4_w10_mhc_slice_tokens() noexcept { hip_off("qwen4::q4_w10_mhc_slice_tokens"); }
void     qwen4_set_w10_mhc_slice_override_for_test(int, int) noexcept { hip_off("qwen4::qwen4_set_w10_mhc_slice_override_for_test"); }
uint64_t qwen4_w10_mhc_slice_launches_for_test() noexcept { hip_off("qwen4::qwen4_w10_mhc_slice_launches_for_test"); }
void     qwen4_reset_w10_mhc_slice_launches_for_test() noexcept { hip_off("qwen4::qwen4_reset_w10_mhc_slice_launches_for_test"); }
Status   launch_hc_write_read_f_w10(HipStream&, HipBlasLtContext&, const HcWeights&, const DeviceView&, const DeviceView&, Q4DType,
                                    const DeviceView&, const DeviceView&, const DeviceView&, uint32_t, float) {
    hip_off("qwen4::launch_hc_write_read_f_w10");
}
Status   launch_hc_collapse_f_w10(HipStream&, HipBlasLtContext&, const HcWeights&, const DeviceView&, const DeviceView&,
                                  const DeviceView*, const DeviceView&, uint32_t, float) {
    hip_off("qwen4::launch_hc_collapse_f_w10");
}
Status   launch_hc_write_read_f_tokens_w10(HipStream&, const HcWeights&, const DeviceView&, const DeviceView&, Q4DType,
                                           const DeviceView&, const DeviceView&, const DeviceView&, uint32_t, uint32_t, uint32_t,
                                           float) { hip_off("qwen4::launch_hc_write_read_f_tokens_w10"); }
Status launch_hc_write_read_f_tokens_p21(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& y,
                                         Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                                         const DeviceView& workspace, uint32_t full_tokens, uint32_t tok_offset,
                                         uint32_t tok_count, float eps) { hip_off("qwen4::launch_hc_write_read_f_tokens_p21"); }
Q4HcRouterP28Scope::Q4HcRouterP28Scope(Q4HcRouterP28Tail& tail) noexcept {}
Q4HcRouterP28Scope::~Q4HcRouterP28Scope() {}
uint64_t q4_hc_router_p28_ws_bytes(uint32_t max_tokens) noexcept { hip_off("qwen4::q4_hc_router_p28_ws_bytes"); }
bool     q4_hc_router_p28_supported(const Q4HcRouterP28Args& a) noexcept { hip_off("qwen4::q4_hc_router_p28_supported"); }
Status   launch_q4_hc_router_shared_p28(HipStream& stream, const Q4HcRouterP28Args& a, bool* out_dedup_done) { hip_off("qwen4::launch_q4_hc_router_shared_p28"); }
bool     qwen4_hc_router_fuse_p28_enabled() noexcept { hip_off("qwen4::qwen4_hc_router_fuse_p28_enabled"); }
bool     qwen4_fitq_hc_router_p30_enabled() noexcept { hip_off("qwen4::qwen4_fitq_hc_router_p30_enabled"); }
Status   launch_q4_fitq_router_finish_p30(HipStream& stream, const Q4HcRouterP28Tail& tail, const Q4FitqRotQuantP30* rq) { hip_off("qwen4::launch_q4_fitq_router_finish_p30"); }
bool     q4_pf_hc_sp_p30_enabled() noexcept { hip_off("qwen4::q4_pf_hc_sp_p30_enabled"); }
bool     hc_read_f_sp_p30_supported(const HcWeights& w, const DeviceView& h, const DeviceView& x_out, const DeviceView* inj_out,
                                    const DeviceView& workspace, uint32_t full_tokens, uint32_t row_off, uint32_t row_cnt) noexcept { hip_off("qwen4::hc_read_f_sp_p30_supported"); }
bool     hc_write_read_f_sp_p30_supported(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                                          const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                                          uint32_t full_tokens, uint32_t row_off, uint32_t row_cnt) noexcept { hip_off("qwen4::hc_write_read_f_sp_p30_supported"); }
Status   launch_hc_read_f_sp_p30(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                                 const DeviceView* inj_out, const DeviceView& workspace, uint32_t full_tokens, uint32_t row_off,
                                 uint32_t row_cnt, float eps) { hip_off("qwen4::launch_hc_read_f_sp_p30"); }
Status   launch_hc_write_read_f_sp_p30(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& y,
                                       Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                                       uint32_t full_tokens, uint32_t row_off, uint32_t row_cnt, float eps) { hip_off("qwen4::launch_hc_write_read_f_sp_p30"); }
uint64_t q4_hc_quant1_p30w2_ws_bytes() noexcept { hip_off("qwen4::q4_hc_quant1_p30w2_ws_bytes"); }
Q4HcQuant1P30W2Scope::Q4HcQuant1P30W2Scope(Q4HcQuant1P30W2Tail& tail) noexcept {}
Q4HcQuant1P30W2Scope::~Q4HcQuant1P30W2Scope() {}
} // namespace magneto::qwen4

namespace magneto::qwen4 {
Status launch_q4_router_topk_dedup_p22(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                       const DeviceView& ids, const DeviceView& wts, const DeviceView& router_ws, uint32_t m,
                                       uint32_t n, uint32_t k, uint32_t topk, bool renorm, const Q4RouterDedupP22Moe& moe,
                                       bool* out_dedup_done) { hip_off("qwen4::launch_q4_router_topk_dedup_p22"); }
bool     q4_router_dedup_fuse_p22_enabled() noexcept { hip_off("qwen4::q4_router_dedup_fuse_p22_enabled"); }
} // namespace magneto::qwen4

namespace magneto::qwen4 {
bool     q4_dflash_fuse_p19_enabled() noexcept { hip_off("qwen4::q4_dflash_fuse_p19_enabled"); }
bool q4_dflash_fuse_q8_w14_enabled() noexcept { hip_off("qwen4::q4_dflash_fuse_q8_w14_enabled"); }
bool     q4_dflash_fuse_actq8_w15_enabled() noexcept { hip_off("qwen4::q4_dflash_fuse_actq8_w15_enabled"); }
bool     q4_dflash_fuse_w16_enabled() noexcept { hip_off("qwen4::q4_dflash_fuse_w16_enabled"); }
} // namespace magneto::qwen4

namespace magneto::qwen4::k_dflash_q8 {
int32_t launch_quantize_weight_q8_0(void* hip_stream, const void* bf16, void* q8, void* scales_f16, uint32_t rows, uint32_t K) { hip_off("qwen4::k_dflash_q8::launch_quantize_weight_q8_0"); }
int32_t launch_quantize_act_q8_0(void* hip_stream, const void* x_bf16, void* a8, void* a_scales_f32, uint32_t M, uint32_t K) { hip_off("qwen4::k_dflash_q8::launch_quantize_act_q8_0"); }
int32_t launch_linear_q8_0(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w8,
                           const void* w_scales_f16, void* out_bf16, uint32_t M, uint32_t N, uint32_t K) { hip_off("qwen4::k_dflash_q8::launch_linear_q8_0"); }
int32_t launch_swiglu_gu_q8_0(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w8_gu,
                              const void* w_scales_gu_f16, void* out_mid_bf16, uint32_t M, uint32_t I, uint32_t K) { hip_off("qwen4::k_dflash_q8::launch_swiglu_gu_q8_0"); }
int32_t launch_quantize_weight_q4_0(void* hip_stream, const void* bf16, void* q4, void* scales_f16, uint32_t rows, uint32_t K) { hip_off("qwen4::k_dflash_q8::launch_quantize_weight_q4_0"); }
int32_t launch_swiglu_gu_q4_0(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4_gu,
                              const void* w_scales_gu_f16, void* out_mid_bf16, uint32_t M, uint32_t I, uint32_t K) { hip_off("qwen4::k_dflash_q8::launch_swiglu_gu_q4_0"); }
int32_t launch_dflash_rmsnorm_q8(void* hip_stream, const void* src_bf16, const void* norm_w, void* dst_bf16, void* a8,
                                 void* a_scales_f32, uint32_t T, uint32_t dim, float eps) { hip_off("qwen4::k_dflash_q8::launch_dflash_rmsnorm_q8"); }
int32_t launch_dflash_dyn_conv_q8(void* hip_stream, const void* x_bf16, const void* dyn_kp_bf16, const void* base_k_bf16,
                                  void* out_bf16, void* a8, void* a_scales_f32, uint32_t T, uint32_t H, uint32_t G,
                                  uint32_t K_conv, uint32_t branch_idx, uint32_t seq_len) { hip_off("qwen4::k_dflash_q8::launch_dflash_dyn_conv_q8"); }
int32_t launch_dflash_dyn_conv_res_norm_q8(void* hip_stream, const void* x_bf16, const void* dyn_kp_bf16,
                                           const void* base_k_bf16, const void* residual_bf16, const void* norm_w_bf16,
                                           void* out_res_bf16, void* out_norm_bf16, void* a8, void* a_scales_f32,
                                           uint32_t T, uint32_t H, uint32_t G, uint32_t K_conv, uint32_t branch_idx,
                                           uint32_t seq_len, float eps) { hip_off("qwen4::k_dflash_q8::launch_dflash_dyn_conv_res_norm_q8"); }
int32_t launch_dflash_rmsnorm_q8_w16(void* hip_stream, const void* src_bf16, const void* norm_w, void* dst_bf16, void* a8,
                                     void* a_scales_f32, uint32_t T, uint32_t dim, float eps) { hip_off("qwen4::k_dflash_q8::launch_dflash_rmsnorm_q8_w16"); }
} // namespace magneto::qwen4::k_dflash_q8

namespace magneto::qwen4::k_dflash_p2p {
int32_t launch_dflash_p2p_push_bf16(void* hip_stream, const void* src, void* peer_dst, uint64_t bytes, void* peer_flag_u64,
                                    void* ctrl_u64) { hip_off("qwen4::k_dflash_p2p::launch_dflash_p2p_push_bf16"); }
int32_t launch_dflash_p2p_wait_flag(void* hip_stream, const void* local_flag_u64, void* ctrl_u64, uint64_t spin_limit,
                                    uint32_t relax) { hip_off("qwen4::k_dflash_p2p::launch_dflash_p2p_wait_flag"); }
int32_t launch_dflash_p2p_push_top16(void* hip_stream, const void* ids_i32, const void* vals_f32, void* peer_ids_i32,
                                     void* peer_vals_f32, uint32_t k, void* peer_flag_u64, void* ctrl_u64) { hip_off("qwen4::k_dflash_p2p::launch_dflash_p2p_push_top16"); }
int32_t launch_dflash_p2p_merge_top16(void* hip_stream, const void* ids0_i32, const void* vals0_f32, int32_t base0,
                                      const void* ids1_i32, const void* vals1_f32, int32_t base1, uint32_t n_remote,
                                      float output_multiplier, void* out_ids_i32, void* out_vals_f32, uint32_t k) { hip_off("qwen4::k_dflash_p2p::launch_dflash_p2p_merge_top16"); }
} // namespace magneto::qwen4::k_dflash_p2p

namespace magneto::qwen4::k_dflash_p19 {
int32_t launch_dflash_chain2_prep_p19(void* hip_stream, const void* step_r1, const void* out_pack, void* step_r2,
                                      uint32_t block_size, int32_t mask_id, uint32_t vocab, uint32_t ignore_eos,
                                      int32_t stop0, int32_t stop1, int32_t stop2) { hip_off("qwen4::k_dflash_p19::launch_dflash_chain2_prep_p19"); }
int32_t launch_dflash_chain2_merge_p19(void* hip_stream, const void* step_r2, void* out_pack, const void* out_r2,
                                       uint32_t k1, uint32_t k_total) { hip_off("qwen4::k_dflash_p19::launch_dflash_chain2_merge_p19"); }
int32_t launch_dflash_kv_rope_ring_layers_p19(void* hip_stream, const void* kv_in_bf16, uint64_t layer_stride_elems,
                                              const KvRopeLayersP19& layers, uint32_t num_layers, uint32_t M, uint32_t pos0,
                                              uint32_t num_kv_heads, uint32_t head_dim, uint32_t ring_cap, float eps,
                                              float rope_theta, const void* d_step_params) { hip_off("qwen4::k_dflash_p19::launch_dflash_kv_rope_ring_layers_p19"); }
} // namespace magneto::qwen4::k_dflash_p19
