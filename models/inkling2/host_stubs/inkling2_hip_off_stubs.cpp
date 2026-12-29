// models/inkling2/host_stubs/inkling2_hip_off_stubs.cpp
// Link-only stand-ins for the HIP kernel launchers, compiled ONLY when `MAGNETO_ENABLE_HIP` is OFF
// (host C++20 builds, e.g. macOS). Calling any of them is a bug in a CPU build and aborts with its name.
// A launcher added or re-signed in the headers below needs the same change here.

#include "../../../core/kernels/common.cuh"
#include "../kernels/exl3_launchers.hpp"
#include "../src/moe_dispatch.hpp"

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

namespace magneto::kernels {
void launch_exl3_had128_in_dual_f16(void* stream,
                                    const void* x_bf16,
                                    const void* suh_13_f16,
                                    void* out_x_rot_f16,
                                    uint32_t num_rows,
                                    uint32_t hidden_size) { hip_off("kernels::launch_exl3_had128_in_dual_f16"); }
void launch_exl3_had128_in_dual_bf16(void* stream,
                                     const void* x_bf16,
                                     const void* suh_13_f16,
                                     void* out_x_rot_bf16,
                                     uint32_t num_rows,
                                     uint32_t hidden_size) { hip_off("kernels::launch_exl3_had128_in_dual_bf16"); }
void launch_exl3_moe_w13_r1(void* stream,
                            const void* x_bf16,
                            const void* suh_13_f16,
                            const void* expert_ids_i32,
                            const void* expert_wts_f32,
                            const void* w13_u32,
                            const void* svh_13_f16,
                            const void* suh_dn_f16,
                            void* mid_rot_f16,
                            uint32_t k_bits,
                            const Exl3SimtParams& p) { hip_off("kernels::launch_exl3_moe_w13_r1"); }
void launch_exl3_moe_w2_r1(void* stream,
                           const void* mid_rot_f16,
                           const void* expert_ids_i32,
                           const void* w2_u32,
                           const void* svh_dn_f16,
                           void* y_pair_bf16,
                           uint32_t k_bits,
                           const Exl3SimtParams& p) { hip_off("kernels::launch_exl3_moe_w2_r1"); }
void launch_exl3_moe_w13_r1_prerot(void* stream,
                                   const void* x_rot_f16,
                                   const void* expert_ids_i32,
                                   const void* expert_wts_f32,
                                   const void* w13_u32,
                                   const void* svh_13_f16,
                                   const void* suh_dn_f16,
                                   void* splitk_partials_f32,
                                   void* mid_rot_f16,
                                   uint32_t k_bits,
                                   const Exl3SimtParams& p) { hip_off("kernels::launch_exl3_moe_w13_r1_prerot"); }
void launch_exl3_moe_w2_r1_splitk(void* stream,
                                  const void* mid_rot_f16,
                                  const void* expert_ids_i32,
                                  const void* w2_u32,
                                  const void* svh_dn_f16,
                                  void* splitk_partials_f32,
                                  void* y_pair_bf16,
                                  uint32_t k_bits,
                                  const Exl3SimtParams& p) { hip_off("kernels::launch_exl3_moe_w2_r1_splitk"); }
void launch_exl3_moe_w13_union(void* stream,
                               const void* x_rot_f16,
                               const void* expert_wts_f32,
                               const void* union_buf,
                               const void* d_u_count_u32,
                               const void* w13_u32,
                               const void* svh_13_f16,
                               const void* suh_dn_f16,
                               void* mid_rot_f16,
                               uint32_t k_bits,
                               uint32_t u_max,
                               const Exl3SimtParams& p) { hip_off("kernels::launch_exl3_moe_w13_union"); }
void launch_exl3_moe_w2_union(void* stream,
                              const void* mid_rot_f16,
                              const void* union_buf,
                              const void* d_u_count_u32,
                              const void* w2_u32,
                              const void* svh_dn_f16,
                              void* y_pair_bf16,
                              uint32_t k_bits,
                              uint32_t u_max,
                              const Exl3SimtParams& p) { hip_off("kernels::launch_exl3_moe_w2_union"); }
void launch_exl3_moe_gather_tail(void* stream,
                                 const void* y_pair_bf16,
                                 const void* expert_ids_i32,
                                 void* out_moe_bf16,
                                 const void* sconv_w_bf16,
                                 void* conv_ring_bf16,
                                 const void* attn_out_bf16,
                                 void* blocks_bf16,
                                 void* partial_bf16,
                                 const void* step_params_opt,
                                 const Exl3SimtParams& p) { hip_off("kernels::launch_exl3_moe_gather_tail"); }
void launch_exl3_dequant_w13_trellis_bf16(void* stream,
                                          const void* w13_u32,
                                          uint32_t expert_id,
                                          uint32_t k_bits,
                                          uint32_t inter_size,
                                          uint32_t hidden_size,
                                          void* out_w13_bf16) { hip_off("kernels::launch_exl3_dequant_w13_trellis_bf16"); }
void launch_exl3_dequant_w2_trellis_bf16(void* stream,
                                         const void* w2_u32,
                                         uint32_t expert_id,
                                         uint32_t k_bits,
                                         uint32_t hidden_size,
                                         uint32_t inter_size,
                                         void* out_w2_bf16) { hip_off("kernels::launch_exl3_dequant_w2_trellis_bf16"); }
void launch_exl3_prefill_situ_had128_bf16(void* stream,
                                          const void* z_g_f32,
                                          const void* z_u_f32,
                                          const void* wts_sorted_f32,
                                          const void* svh_13_f16,
                                          const void* suh_dn_f16,
                                          void* out_mid_rot_bf16,
                                          uint32_t expert_id,
                                          uint32_t num_rows,
                                          uint32_t inter_size,
                                          float gate_cap,
                                          float up_cap) { hip_off("kernels::launch_exl3_prefill_situ_had128_bf16"); }
void launch_exl3_prefill_post_had128_scatter(void* stream,
                                             const void* z_dn_f32,
                                             const void* pairs_i32,
                                             const void* svh_dn_f16,
                                             void* out_y_pair_bf16,
                                             uint32_t expert_id,
                                             uint32_t num_rows,
                                             uint32_t hidden_size) { hip_off("kernels::launch_exl3_prefill_post_had128_scatter"); }
void launch_exl3_moe_wmma_w13_situ(void* stream,
                                   const void* x_rot_f16,
                                   const void* expert_wts_f32,
                                   const void* pairs_i32,
                                   const void* tile_map_u2,
                                   const void* d_num_tiles_u32,
                                   const void* w13_u32,
                                   const void* svh_13_f16,
                                   const void* suh_dn_f16,
                                   void* mid_rot_f16,
                                   uint32_t k_bits,
                                   uint32_t max_tiles,
                                   uint32_t num_tokens,
                                   uint32_t hidden_size,
                                   uint32_t inter_size,
                                   uint32_t topk,
                                   float gate_cap,
                                   float up_cap,
                                   uint32_t bm) { hip_off("kernels::launch_exl3_moe_wmma_w13_situ"); }
void launch_exl3_moe_wmma_w2_scatter(void* stream,
                                     const void* mid_rot_f16,
                                     const void* pairs_i32,
                                     const void* tile_map_u2,
                                     const void* d_num_tiles_u32,
                                     const void* w2_u32,
                                     const void* svh_dn_f16,
                                     void* y_pair_bf16,
                                     uint32_t k_bits,
                                     uint32_t max_tiles,
                                     uint32_t hidden_size,
                                     uint32_t inter_size,
                                     uint32_t bm) { hip_off("kernels::launch_exl3_moe_wmma_w2_scatter"); }
} // namespace magneto::kernels

namespace magneto::kernels {
void launch_moe_group_pairs_tiles(void* stream, const void* expert_ids,
                                  void* pairs_out, void* off_out,
                                  void* tile_map_out, void* d_num_tiles_out,
                                  uint32_t num_rows, uint32_t num_experts, uint32_t topk,
                                  uint32_t bm, uint32_t max_tiles) { hip_off("kernels::launch_moe_group_pairs_tiles"); }
void launch_nv_moe_wmma_w13_situ(void* stream,
                                 const void* mlp_in, const void* expert_wts,
                                 const void* pairs, const void* tile_map, const void* d_num_tiles,
                                 const void* w13, const void* s13, const void* amax13,
                                 void* mid_sorted,
                                 uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                 uint32_t topk, bool amax_pair, float outer_denom,
                                 float gate_cap, float up_cap, bool use_fp8_wmma,
                                 uint32_t bm) { hip_off("kernels::launch_nv_moe_wmma_w13_situ"); }
void launch_nv_moe_wmma_w2_scatter(void* stream,
                                   const void* mid_sorted, const void* pairs,
                                   const void* tile_map, const void* d_num_tiles,
                                   const void* w2, const void* s2, const void* amax2,
                                   void* y_pair,
                                   uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                   float outer_denom, bool use_fp8_wmma,
                                   uint32_t bm) { hip_off("kernels::launch_nv_moe_wmma_w2_scatter"); }
void launch_mx_moe_wmma_w13_situ(void* stream,
                                 const void* mlp_in, const void* expert_wts,
                                 const void* pairs, const void* tile_map, const void* d_num_tiles,
                                 const void* w13, const void* s13,
                                 void* mid_sorted,
                                 uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                 uint32_t topk, float gate_cap, float up_cap,
                                 uint32_t bm, bool use_fp8) { hip_off("kernels::launch_mx_moe_wmma_w13_situ"); }
void launch_mx_moe_wmma_w2_scatter(void* stream,
                                   const void* mid_sorted, const void* pairs,
                                   const void* tile_map, const void* d_num_tiles,
                                   const void* w2, const void* s2,
                                   void* y_pair,
                                   uint32_t max_tiles, uint32_t hidden_size, uint32_t inter_size,
                                   uint32_t bm, bool use_fp8) { hip_off("kernels::launch_mx_moe_wmma_w2_scatter"); }
void launch_moe_build_union64(void* stream, const void* expert_ids, void* union64_buf, void* d_u_count,
                              uint32_t num_rows, uint32_t num_experts, uint32_t topk) { hip_off("kernels::launch_moe_build_union64"); }
void launch_nv_moe_w13_union64(void* stream, const void* x, const void* expert_wts,
                               const void* union64_buf, const void* d_u_count,
                               const void* w13, const void* s13, const void* amax13,
                               void* mid_out, uint32_t u_max, const MoeSimtParams& p) { hip_off("kernels::launch_nv_moe_w13_union64"); }
void launch_nv_moe_w2_union64(void* stream, const void* mid_in,
                              const void* union64_buf, const void* d_u_count,
                              const void* w2, const void* s2, const void* amax2,
                              void* y_pair, uint32_t u_max, const MoeSimtParams& p) { hip_off("kernels::launch_nv_moe_w2_union64"); }
void launch_mx_moe_w13_union64(void* stream, const void* x, const void* expert_wts,
                               const void* union64_buf, const void* d_u_count,
                               const void* w13, const void* s13,
                               void* mid_out, uint32_t u_max, const MoeSimtParams& p) { hip_off("kernels::launch_mx_moe_w13_union64"); }
void launch_mx_moe_w2_union64(void* stream, const void* mid_in,
                              const void* union64_buf, const void* d_u_count,
                              const void* w2, const void* s2,
                              void* y_pair, uint32_t u_max, const MoeSimtParams& p) { hip_off("kernels::launch_mx_moe_w2_union64"); }
void launch_dense_wmma_bm16_p12(void* stream, const void* w_codes, const void* p12_aux,
                                const void* x, const void* gate, void* y, bool f32_out,
                                const DenseGemvParams& p) { hip_off("kernels::launch_dense_wmma_bm16_p12"); }
void launch_dense_wmma_bm16_fp8(void* stream, const void* w_fp8, const void* scales,
                                const void* x, const void* gate, void* y, bool f32_out,
                                const DenseGemvParams& p) { hip_off("kernels::launch_dense_wmma_bm16_fp8"); }
void launch_dense_wmma_bm16_nvfp4(void* stream, const void* w_nv, const void* s_e4m3, const void* amax,
                                  const void* x, const void* gate, void* y, bool f32_out,
                                  const DenseGemvParams& p) { hip_off("kernels::launch_dense_wmma_bm16_nvfp4"); }
void launch_inproj_main_wmma_bm16(void* stream, uint32_t quant_kind,
                                  const void* w_data, const void* w_scales, const void* w_amax,
                                  const void* x_q, const void* x_k, const void* x_v,
                                  void* out_q, void* out_gate, void* out_k, void* out_v,
                                  const InProjParams& p) { hip_off("kernels::launch_inproj_main_wmma_bm16"); }
void launch_inproj_unified_wmma_bm16(void* stream, uint32_t quant_kind,
                                     const void* w_data, const void* w_scales, const void* w_amax,
                                     const void* x_q, const void* x_k, const void* x_v,
                                     void* out_q, void* out_r, void* out_gate, void* out_sink,
                                     void* out_k, void* out_v, void* out_kt, void* out_vt,
                                     const InProjParams& p) { hip_off("kernels::launch_inproj_unified_wmma_bm16"); }
void launch_inproj_aux_simt(void* stream, QuantKind qk,
                            const void* wr_data, const void* wr_scales, const void* wr_amax, uint32_t wr_flags, float wr_denom,
                            const void* ws_data, const void* ws_scales, const void* ws_amax, uint32_t ws_flags, float ws_denom,
                            const void* wt_data, const void* wt_scales, const void* wt_amax, uint32_t wt_flags, float wt_denom, bool has_taps,
                            const void* x_q, const void* x_k, const void* x_v,
                            void* out_r, void* out_sink, void* out_kt, void* out_vt,
                            uint32_t num_rows, uint32_t in_cols, uint32_t x_flags) { hip_off("kernels::launch_inproj_aux_simt"); }
void launch_inproj_r_sink_wmma(void* stream, uint32_t quant_kind,
                               const void* wr_data, const void* wr_scales, const void* wr_amax,
                               uint32_t wr_flags, float wr_denom,
                               const void* ws_data, const void* ws_scales, const void* ws_amax,
                               uint32_t ws_flags, float ws_denom,
                               const void* wt_data, const void* wt_scales, const void* wt_amax,
                               uint32_t wt_flags, float wt_denom, bool has_taps,
                               const void* x_q, const void* x_k, const void* x_v,
                               void* out_r, void* out_sink, void* out_kt, void* out_vt,
                               uint32_t num_rows, uint32_t in_cols, uint32_t x_flags) { hip_off("kernels::launch_inproj_r_sink_wmma"); }
void launch_quantize_bf16_to_fp8_per_row(void* stream, const void* x_bf16,
                                         void* out_fp8, void* out_scales_f32,
                                         uint32_t num_rows, uint32_t cols) { hip_off("kernels::launch_quantize_bf16_to_fp8_per_row"); }
void launch_apply_gate_quant_fp8_per_row(void* stream, const void* x_bf16, const void* gate_bf16,
                                         void* out_fp8, void* out_scales_f32,
                                         uint32_t num_rows, uint32_t cols) { hip_off("kernels::launch_apply_gate_quant_fp8_per_row"); }
} // namespace magneto::kernels
