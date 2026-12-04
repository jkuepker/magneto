#pragma once

// kernels/exl3_launchers.hpp — Pure-C++20 Host-Callable Launchers for EXL3 (`mcg` K2/K3 + H128) MoE Kernels
//
// ZERO `<hip/hip_runtime.h>` or `<hip/hip_fp16.h>` leakage: safe to include from any host `.cpp` TU.
// Implemented in `kernels/moe_exl3.hip` (compiled IEEE-strict `-fno-fast-math -ffp-contract=off` for `gfx1201`).
//
// Matches `.dynamo` v1 EXL3 packed layouts (`tools/pack_weights.py --tier exl3` & `src/model/weights_vram.cpp`):
//   - w13.data   : [E, nb_gu = I/128, 2 (0=gate, 1=up), kt_gu = H/16, 8, 8*K_BITS] uint32_t
//   - w13.scales : [E, 2, I] fp16  (svh_gate, svh_up)
//   - w13.amax   : [2, H] fp16     (shared suh_gate, suh_up across all experts)
//   - w2.data    : [E, nb_dn = H/128, kt_dn = I/16, 8, 8*K_BITS] uint32_t
//   - w2.scales  : [E, H] fp16     (svh_down)
//   - w2.amax    : [E, I] fp16     (per-expert suh_down; fused into w13 epilogue -> mid_rot!)
//
// Mathematical formula per projection:
//   W_eff[K, N] = diag(suh[K]) * (H128_K / sqrt(128)) * W_trellis[K, N] * (H128_N / sqrt(128)) * diag(svh[N])
//
// Independent `k_bits_w13` / `k_bits_w2` in {2, 3} are supported per layer (e.g. mixed K2/K3 2.5 bpw layers).

#include "magneto/types.hpp"
#include "inkling2/constants.hpp"

#include <cstdint>

namespace magneto::kernels {
using namespace magneto::inkling2;

// POD kernel parameter block for EXL3 SIMT decode/verify and TAIL=1 epilogue.
// Bit layout of `flags`:
//   bit 0 (1):  fuse_tail      (1 = apply mlp_sconv + residual update into blocks/partial; 0 = write out_moe)
//   bit 1 (2):  is_block_first (1 = commit old partial -> blocks[num_blocks], partial = bf(attn_out + mc))
//   bit 5 (32): has_tree_conv  (1 = use packed int8_t tree_parent[16] for causal sconv lags)
//   bit 6 (64): union_has_header (1 = union_buf starts with 16 B UnionTableHeader; 0 = raw UnionEntry[128])
struct Exl3SimtParams {
    uint32_t num_rows       = 1;
    uint32_t num_experts    = kNumExperts;
    uint32_t topk           = kTopKExperts;
    uint32_t hidden_size    = kHiddenSize;
    uint32_t inter_size     = kIntermediateSize;
    uint32_t pos0           = 0;
    uint32_t ring_rows      = 19;
    uint32_t num_blocks     = 0;
    uint32_t flags          = 0;
    float    gate_cap       = kMlpGateSoftcap;
    float    up_cap         = kMlpUpSoftcap;
    uint32_t tree_parent[4] = {};
};

// G0 diagnostic: decodes ALL 65,536 uint16_t `mcg` codebook states on device into F32 (`out_mcg_f32[65536]`).
void launch_exl3_decode_mcg_verify(void* stream, void* out_mcg_f32_65536);

// Graph-safe Option A union table builder: writes 16 B UnionTableHeader + UnionEntry[128] into `union_buf`
// AND writes `u_count` to `*d_u_count` (if non-null).
void launch_exl3_build_union(void* stream,
                             const void* expert_ids_i32,
                             void* union_buf,
                             void* d_u_count_u32,
                             uint32_t num_rows,
                             uint32_t num_experts,
                             uint32_t topk);

// Deterministic prefill pair grouper (preserves strictly ascending pair index per expert).
void launch_exl3_group_pairs(void* stream,
                             const void* expert_ids_i32,
                             void* pairs_i32,
                             void* inv_perm_i32,
                             void* off_i32,
                             uint32_t num_rows,
                             uint32_t num_experts,
                             uint32_t topk);

void launch_exl3_gather_x_wts(void* stream,
                              const void* mlp_in_bf16,
                              const void* expert_wts_f32,
                              const void* pairs_i32,
                              void* x_sorted_bf16,
                              void* wts_sorted_f32,
                              uint32_t total_pairs,
                              uint32_t hidden_size,
                              uint32_t topk);

void launch_exl3_combine_prefill(void* stream,
                                 const void* y_pair_bf16,
                                 const void* expert_ids_i32,
                                 void* out_moe_bf16,
                                 uint32_t num_rows,
                                 uint32_t hidden_size,
                                 uint32_t num_experts,
                                 uint32_t topk);

// Dual-stream input pre-rotation: `x [R, H]` BF16 * `suh_13 [2, H]` FP16 -> H128/sqrt(128) -> `x_rot [2, R, H]`
void launch_exl3_had128_in_dual_f16(void* stream,
                                    const void* x_bf16,
                                    const void* suh_13_f16,
                                    void* out_x_rot_f16,
                                    uint32_t num_rows,
                                    uint32_t hidden_size);

void launch_exl3_had128_in_dual_bf16(void* stream,
                                     const void* x_bf16,
                                     const void* suh_13_f16,
                                     void* out_x_rot_bf16,
                                     uint32_t num_rows,
                                     uint32_t hidden_size);

// R = 1 Decode (Fused-Had128 w13 + w2; strict 0-bit-diff vs R = 2..16 union!)
// `k_bits` MUST be 2 (`EXL3_MCG_K2`) or 3 (`EXL3_MCG_K3`).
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
                            const Exl3SimtParams& p);

void launch_exl3_moe_w2_r1(void* stream,
                           const void* mid_rot_f16,
                           const void* expert_ids_i32,
                           const void* w2_u32,
                           const void* svh_dn_f16,
                           void* y_pair_bf16,
                           uint32_t k_bits,
                           const Exl3SimtParams& p);

// Phase 4: High-Throughput Pre-Rotated Split-K (`SK=4`, 576 WGs = 9.0/CU exact, ZERO LDS in GEMV)
// R = 1 Decode (`w13_r1_prerot` consumes `x_rot_f16` from `launch_exl3_had128_in_dual_f16`).
// `splitk_partials_f32` must hold at least `max(topk * 2 * I * 4, topk * H * 4) * sizeof(float)` bytes (~288 KiB).
// STRICT 0-BIT-DIFF vs `launch_exl3_moe_{w13,w2}_r1` and `launch_exl3_moe_{w13,w2}_union`!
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
                                   const Exl3SimtParams& p);

void launch_exl3_moe_w2_r1_splitk(void* stream,
                                  const void* mid_rot_f16,
                                  const void* expert_ids_i32,
                                  const void* w2_u32,
                                  const void* svh_dn_f16,
                                  void* splitk_partials_f32,
                                  void* y_pair_bf16,
                                  uint32_t k_bits,
                                  const Exl3SimtParams& p);

// Graph-safe Multi-Row Union Decode / Verify (`R = 1..16`, fixed `u_max` grid with `if (bx >= u_cnt) return;`,
// strict 0-bit-diff vs R = 1!). Expects `x_rot_f16 [2, R, H]` from `launch_exl3_had128_in_dual_f16`.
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
                               const Exl3SimtParams& p);

void launch_exl3_moe_w2_union(void* stream,
                              const void* mid_rot_f16,
                              const void* union_buf,
                              const void* d_u_count_u32,
                              const void* w2_u32,
                              const void* svh_dn_f16,
                              void* y_pair_bf16,
                              uint32_t k_bits,
                              uint32_t u_max,
                              const Exl3SimtParams& p);

// Strictly ascending `k = 0..topk-1` FP32 combine + optional `TAIL=1` (`mlp_sconv` + residual parenthesization
// + optional `StepParams` `pos0` override + linear/tree conv topology).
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
                                 const Exl3SimtParams& p);

// Grouped Prefill Helpers (`T >= 17`, paired with `HipBlasLtContext::gemm_bf16_to_f32`):
//   1. `launch_exl3_dequant_w13_trellis_bf16`: decodes expert `e` trellis -> `[2, I, H]` row-major BF16
//      (`out_w13_bf16[0 .. I*H)` = gate `W_trellis^T`, `out_w13_bf16[I*H .. 2*I*H)` = up `W_trellis^T`).
void launch_exl3_dequant_w13_trellis_bf16(void* stream,
                                          const void* w13_u32,
                                          uint32_t expert_id,
                                          uint32_t k_bits,
                                          uint32_t inter_size,
                                          uint32_t hidden_size,
                                          void* out_w13_bf16);

//   2. `launch_exl3_dequant_w2_trellis_bf16`: decodes expert `e` trellis -> `[H, I]` row-major BF16 (`W2_trellis^T`).
void launch_exl3_dequant_w2_trellis_bf16(void* stream,
                                         const void* w2_u32,
                                         uint32_t expert_id,
                                         uint32_t k_bits,
                                         uint32_t hidden_size,
                                         uint32_t inter_size,
                                         void* out_w2_bf16);

//   3. `launch_exl3_prefill_situ_had128_bf16`: `z_g [M, I]` F32 & `z_u [M, I]` F32 ->
//      `H128(z_g)*svh_g`, `H128(z_u)*svh_u` -> exact SiTU * `wts` * `suh_dn` -> `H128` -> `mid_rot [M, I]` BF16.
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
                                          float up_cap);

//   4. `launch_exl3_prefill_post_had128_scatter`: `z_dn [M, H]` F32 -> `H128(z_dn)*svh_dn` -> `f2bf_rne` ->
//      scatter into `y_pair[pairs[m], h]` BF16.
void launch_exl3_prefill_post_had128_scatter(void* stream,
                                             const void* z_dn_f32,
                                             const void* pairs_i32,
                                             const void* svh_dn_f16,
                                             void* out_y_pair_bf16,
                                             uint32_t expert_id,
                                             uint32_t num_rows,
                                             uint32_t hidden_size);

// Phase 3/4/7 Fused Grouped `gfx1201` FP16 WMMA EXL3 (`bm = 16` for B=8..64, `bm = 64` for T<=256, `bm = 128` for T>256).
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
                                   uint32_t bm = 64u);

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
                                     uint32_t bm = 64u);

} // namespace magneto::kernels
