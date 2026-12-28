#pragma once

// core/kernels/fitq2_prefill_wmma.hpp — Host launchers for the FITQ 2.0 `gfx1201` PREFILL INT8 WMMA kernels
// (`fitq2_prefill_wmma.hip`, fast-math TU). Pure C++20, zero `<hip/hip_runtime.h>`; streams are `void*`.
//
// Every launcher returns `false` WITHOUT launching anything when the shape is ineligible or its env gate is "0";
// the caller then runs the `fitq2_launchers.hpp` path. All launches are HipGraph-capture safe (no host syncs,
// no allocations).
//
// Numerics: integer WMMA accumulation is identical to the `*_a8_wmma` kernels; the FP32 epilogue is fast-math
// (`v_fma_f32`, `__expf`) with zero global atomics in the primary dense + MoE (`w13`, `w2_pf_fast`) paths.

#include "fitq2_launchers.hpp"

#include <cstdint>

namespace magneto::kernels {

// Startup GPU dequantization of a FITQ 2.0 weight `[N, K]` (Packed `CT=0..14` or Plain8) into its un-rotated
// original BF16 matrix `W_orig = diag(sign_out) * H_out * (diag(s_row * unit) * (W_q - c)) * H_in * diag(sign_in)`
// for high-TFLOPS `hipBLASLt` BF16 prefill (`M >= 128`). Caller provides a reusable `tmp_f32` scratch of `N*K*4` B.
bool launch_fitq2_dequant_orig_bf16(void* stream,
                                    const void* w_payload,
                                    const void* s_row_f32,
                                    const void* sign_in_u32,
                                    const void* out_signs_u32,
                                    void* tmp_f32,
                                    void* w_orig_bf16_out,
                                    uint32_t N,
                                    uint32_t K,
                                    uint32_t rot_in,
                                    uint32_t rot_out,
                                    float unit,
                                    FitqStorageKind kind,
                                    Fitq2CodeType code);

// Startup GPU dequantization of a FITQ 2.0 weight `[N, K]` into un-rotated FP8 E4M3FN `W_orig_fp8[N, K]`
// + per-row `w_scale_f32[N]` (`amax[n] / 448.0f`) for 383 TFLOPS `hipBLASLt` FP8 prefill (`M >= 128`).
bool launch_fitq2_dequant_orig_fp8(void* stream,
                                   const void* w_payload,
                                   const void* s_row_f32,
                                   const void* sign_in_u32,
                                   const void* out_signs_u32,
                                   void* tmp_f32,
                                   void* w_orig_fp8_out,
                                   void* w_scale_f32_out,
                                   uint32_t N,
                                   uint32_t K,
                                   uint32_t rot_in,
                                   uint32_t rot_out,
                                   float unit,
                                   FitqStorageKind kind,
                                   Fitq2CodeType code);

// Fast row-wise BF16 `[M, K]` -> FP8 E4M3FN `[M, K]` + per-row `a_scale_f32[M]` (`amax[m] / 448.0f`).
void launch_fitq2_bf16_to_fp8_rowwise(void* stream,
                                      const void* x_bf16,
                                      void* x_fp8_out,
                                      void* a_scale_f32_out,
                                      uint32_t M,
                                      uint32_t K);

// Coalesced in-place outer-product F32 scale: `y[m, n] *= a_scale[m] * w_scale[n]` (for `gemm_fp8_to_f32` scalar-scale outputs).
void launch_fitq2_scale_f32_outer_inplace(void* stream,
                                          void* y_f32,
                                          const void* a_scale_f32,
                                          const void* w_scale_f32,
                                          uint32_t M,
                                          uint32_t N);

// Dense prefill, `BM = 128` or `64` x `BN = 128` x `BK = 64`, 256 threads (opt-in `MAGNETO_FITQ2_DENSE_PF_W2=1`).
bool launch_fitq2_dense_pf_w2(void* stream,
                              const void* a_i8,            // [M, K]
                              const void* scale_blk_f32,   // [M, K / b_a8]
                              const void* wsuma_f32,       // [M]
                              const void* w_payload,       // input_major u32 (Packed) or [N, K] u8 (Plain8)
                              const void* s_row_f32,       // [N]
                              const void* out_signs_u32,   // nullptr iff rot_out == 1
                              void* y_out,                 // [M, N] bf16 / fp32 (+ out_stride, y_out2 / split_n)
                              const Fitq2DenseParams& p);

// Test / tuning hook for the minimum workgroup count threshold (0 restores the default of 16).
void set_fitq2_dense_pf_w2_min_blocks(uint32_t min_blocks) noexcept;

// MoE prefill `w13` (gather mode), `BM = 64 x BN = 128 x BK = 64`, 256T (`2 WGs/CU`, zero `s_sc` LDS,
// compile-time hot codes `fq2p5..fq5` + compact cold fallback, zero global atomics).
// When `I <= 256`, `w2_rot_in` is 1 or 128, `a8_block_size` resolves to 128, and `mid_bf16_tmp != nullptr`,
// `R_in` + A8 quant of `mid` is fused into the epilogue (using `mid_bf16_tmp` as zero-atomic partial wsuma
// scratch followed by a 1-launch deterministic sum into `mid_wsuma_out`).
// Gate: `MAGNETO_FITQ2_MOE_PF_FAST` (default ON).
bool launch_fitq2_moe_w13_pf_fast(void* stream,
                                  const void* a_i8,                 // [T, H]
                                  const void* scale_blk_f32,        // [T, H / b_a8]
                                  const void* wsuma_f32,            // [T]
                                  const void* wts_f32,              // [P]
                                  const void* src_pair_i32,         // [P] sorted slot -> pair
                                  const void* exp_off_i32,          // [E + 1]
                                  const void* w13_streams,
                                  const Fitq2ExpertDesc* w13_desc,  // [E]
                                  const void* w13_srow_f32,         // [E, 2*I]
                                  const void* w13_osigns_u32,       // [E, ceil(2*I/32)] or nullptr
                                  const void* w2_sign_in_u32,       // [E, ceil(I/32)] or nullptr
                                  uint32_t w2_rot_in,
                                  void* tile_ws,
                                  void* mid_bf16_tmp,               // [P, I]
                                  void* mid_a8_out,                 // [P, I]
                                  void* mid_scale_blk_out,          // [P, I / b_a8_mid]
                                  void* mid_wsuma_out,              // [P]
                                  uint32_t P,
                                  uint32_t T,
                                  const Fitq2MoeParams& p);

// MoE prefill `w2` (non-atomic `y_pair` BF16 output), `BM = 64 x BN = 128 x BK = 64`, 256T (`3-4 WGs/CU`,
// 64 acc VGPRs, zero `s_sc` LDS, compile-time hot codes `fq2p5..fq5`, zero global atomics, 100% deterministic).
// Reuses `tile_ws` built by `launch_fitq2_moe_w13_pf_fast` when `p.reuse_tiles == true`.
// Caller follows with `launch_fitq_moe_scatter_combine_bf16`. Gate: `MAGNETO_FITQ2_MOE_PF_FAST`.
bool launch_fitq2_moe_w2_pf_fast(void* stream,
                                 const void* mid_a8,                // [P, I]
                                 const void* mid_scale_blk_f32,     // [P, I / b_a8_mid]
                                 const void* mid_wsuma_f32,         // [P]
                                 const void* exp_off_i32,           // [E + 1]
                                 const void* w2_streams,
                                 const Fitq2ExpertDesc* w2_desc,    // [E]
                                 const void* w2_srow_f32,           // [E, H]
                                 const void* w2_osigns_u32,         // [E, ceil(H/32)] or nullptr
                                 void* tile_ws,
                                 void* y_pair_bf16,                 // [P, H]
                                 uint32_t P,
                                 uint32_t T,
                                 const Fitq2MoeParams& p);

// Legacy atomic scatter-combine variant (retained for unit tests; production uses non-atomic `w2_pf_fast` + combine).
bool launch_fitq2_moe_w2_pf_atomic_fast(void* stream,
                                        const void* mid_a8,             // [P, I]
                                        const void* mid_scale_blk_f32,  // [P, I / b_a8_mid]
                                        const void* mid_wsuma_f32,      // [P]
                                        const void* src_pair_i32,       // [P] sorted slot -> pair
                                        const void* exp_off_i32,        // [E + 1]
                                        const void* w2_streams,
                                        const Fitq2ExpertDesc* w2_desc, // [E]
                                        const void* w2_srow_f32,        // [E, H]
                                        const void* w2_osigns_u32,      // [E, ceil(H/32)] or nullptr
                                        void* tile_ws,
                                        void* dst_f32,                  // [T, H]
                                        uint32_t P,
                                        uint32_t T,
                                        const Fitq2MoeParams& p,
                                        bool dst_pre_seeded = false);

} // namespace magneto::kernels
