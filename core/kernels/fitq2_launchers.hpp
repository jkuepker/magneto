#pragma once

// core/kernels/fitq2_launchers.hpp — Pure-C++20 Host-Callable Launchers for FITQ 2.0 `gfx1201` Kernels
//
// ZERO `<hip/hip_runtime.h>` leakage: safe to include from any pure C++20 host TU.
// Implemented across:
//   - `core/kernels/fitq2_simt.hip` (IEEE-strict `-O3 -fno-fast-math -ffp-contract=off`):
//       G0 ring/tile conformance (all 15 codes `fq0p5..fq6`), fused `R_in` + block-128 dynamic A8
//       quantizer, SIMT A8 (`v_dot4_i32_iu8`) dense & heterogeneous MoE decode/verify (`rows_exact`
//       0-bit-diff, FP32 `s_row`, native `input_major` `[K/16, N/16, W]` tiles, fused `R_out^{-1}`).
//   - `core/kernels/fitq2_wmma.hip` (IEEE-strict integer `v_wmma_i32_16x16x16_iu8` mainloop, `g_inv=0`):
//       High-throughput 383 TOPS INT8 WMMA dense & grouped MoE prefill / batched decode with direct
//       register-decoded FITQ 2.0 weight tiles (`input_major`), block-128 A8 scaling every 8 K-tiles,
//       FP32 `s_row`, and fused `R_out^{-1}`.

#include "fitq_launchers.hpp" // FitqMoeActivation, FitqBf16SharedArgs, kFitqDenseSplitkScratchBytes
#include "magneto/fitq2.hpp"
#include "magneto/types.hpp"

#include <cstdint>

namespace magneto::kernels {

struct Fitq2DenseParams {
    uint32_t        M              = 1;    // token rows
    uint32_t        N              = 0;    // output features (multiple of 16 for Packed)
    uint32_t        K              = 0;    // input features (multiple of 16)
    uint32_t        rot_in         = 128;  // power of 2 in [1..4096]
    uint32_t        rot_out        = 128;  // power of 2 in [1..128]
    uint32_t        a8_block_size  = 128;  // block-128 A8 width (0 => whole-token K)
    float           unit           = 1.0f; // per-record fp32 unit (ignored for Plain8)
    FitqStorageKind kind           = FitqStorageKind::Packed;
    Fitq2CodeType   code           = Fitq2CodeType::FQ4;
    bool            out_is_f32     = false; // true -> float[M, N] (lm_head), false -> bf16[M, N]
    uint32_t        out_stride     = 0u;    // row stride in elements (0 => N)
    void*           y_out2         = nullptr; // optional second BF16 output for exact split_n split
    uint32_t        split_n        = 0u;      // column boundary where output switches to y_out2
};

// Per-expert descriptor for heterogeneous-code-type FITQ 2.0 MoE slabs (16 B aligned).
struct alignas(16) Fitq2ExpertDesc {
    uint64_t payload_offset_u32 = 0; // word offset from slab base (`streams` u32)
    float    unit               = 1.0f;
    uint32_t code_type          = 10u; // 0..14 = Fitq2CodeType::FQ0P5..FQ6
};
static_assert(sizeof(Fitq2ExpertDesc) == 16u, "Fitq2ExpertDesc must be 16 B");

struct Fitq2MoeParams {
    uint32_t          num_rows      = 1;
    uint32_t          num_experts   = 0;
    uint32_t          topk          = 0;
    uint32_t          hidden_size   = 0;
    uint32_t          inter_size    = 0;
    uint32_t          rot_in        = 128;
    uint32_t          rot_out       = 128;
    uint32_t          a8_block_size = 128;
    float             gate_cap      = 0.0f;
    float             up_cap        = 0.0f;
    FitqMoeActivation activation    = FitqMoeActivation::SiluSwiglu;
    // Bit `ct` (0..14) set iff some expert of THIS projection uses Fitq2CodeType(ct).
    uint32_t          code_mask     = 0x7FFFu;
    // When true, `w2` reuses `tile_ws` already built by `w13` (identical BM & expert offsets).
    bool              reuse_tiles   = false;
};

// One output target of a fused multi-projection FITQ 2.0 dense launch (all targets share `a_i8`, `K`,
// `a8_block_size`, `kind`, and `code`; e.g., `gdn_qkv + gdn_z + gdn_a + gdn_b` or `q + k + v + idx_qk`).
// Each target may specify its own `rot_out` (0 => inherit launch `rot_out`; else power-of-2 in `[1, rot_out]`).
struct Fitq2DenseMultiTarget {
    const void* w_payload     = nullptr;
    const void* s_row_f32     = nullptr;
    const void* out_signs_u32 = nullptr; // nullptr if effective rot_out == 1
    void*       y_out         = nullptr; // [M, N] bf16 (or fp32 if out_is_f32)
    uint32_t    N             = 0u;      // output features (multiple of 128 when rot_out == 128)
    float       unit          = 1.0f;
    bool        out_is_f32    = false;
    uint32_t    rot_out       = 0u;      // 0 => inherit launch `rot_out`; else per-target power-of-2 in [1, rot_out]
};

// Fused 2-launch FITQ 2.0 shared-expert MLP (`Packed` any `fq*` code OR `Plain8`, `rot_in == 128`, `rot_out in {1, 128}`,
// `Is in {256, 512}`, `T <= 8`, `rows_exact` 0-bit-diff):
//   Launch 1: `gate` + `up` (consuming pre-quantized `a_i8/scale_blk/wsuma` shared with routed experts) ->
//             `R_out^{-1}` -> `mid = bf16(silu(g) * u)` -> in-kernel `rot_in=128` block-128 A8 quant of `mid` + `sg`.
//   Launch 2: `down` -> `R_out^{-1}` -> `out = rt + sg * down` (F32 in-place for TP=2, BF16 for TP=1).
struct Fitq2SharedMlpArgs {
    const void*     x_bf16         = nullptr; // [T, H] BF16 (for `sg = sigmoid(gate_inp . x)` + fallback quant)
    const void*     a_i8           = nullptr; // [T, H] int8 (already quantized with gate/up sign_in)
    const void*     scale_blk_f32  = nullptr; // [T, H / b_a8] fp32
    const void*     wsuma_f32      = nullptr; // [T] fp32
    const void*     gate_payload   = nullptr;
    const void*     gate_srow_f32  = nullptr;
    const void*     gate_osigns    = nullptr;
    FitqStorageKind gate_kind      = FitqStorageKind::Packed;
    Fitq2CodeType   gate_code      = Fitq2CodeType::FQ6;
    float           gate_unit      = 1.0f;
    uint32_t        gate_rot_out   = 128u;
    const void*     up_payload     = nullptr;
    const void*     up_srow_f32    = nullptr;
    const void*     up_osigns      = nullptr;
    FitqStorageKind up_kind        = FitqStorageKind::Packed;
    Fitq2CodeType   up_code        = Fitq2CodeType::FQ6;
    float           up_unit        = 1.0f;
    uint32_t        up_rot_out     = 128u;
    const void*     down_payload   = nullptr;
    const void*     down_srow_f32  = nullptr;
    const void*     down_sign_in   = nullptr; // [Is / 32] u32 (rot_in == 128)
    const void*     down_osigns    = nullptr;
    FitqStorageKind down_kind      = FitqStorageKind::Packed;
    Fitq2CodeType   down_code      = Fitq2CodeType::FQ6;
    float           down_unit      = 1.0f;
    uint32_t        down_rot_in    = 128u;
    uint32_t        down_rot_out   = 128u;
    const void*     gate_inp_bf16  = nullptr; // [H] BF16
    void*           mid_bf16       = nullptr; // [T, Is] BF16 scratch
    void*           sg_f32         = nullptr; // [T] F32 scratch
    void*           splitk_ws      = nullptr; // >= 2 MiB dense/MoE split-K workspace (zero-initialized ticket tail)
    uint64_t        splitk_bytes   = 0u;
    const void*     rt_f32         = nullptr; // [T, H] F32 routed partial (may alias `out` when `out_is_f32`)
    void*           out            = nullptr; // [T, H] F32 or BF16
    uint32_t        Is             = 0u;
    uint32_t        a8_block_size  = 128u;
    bool            out_is_f32     = false;
};

// 1. G0 GPU Conformance: decode `num_rings` rings of `nvals` values on GPU (all 15 codes `fq0p5..fq6`).
void launch_fitq2_decode_rings(void* stream,
                               const void* streams_u32,
                               void* q_out_u8,
                               Fitq2CodeType code,
                               uint32_t nvals,
                               uint32_t num_rings);

// 2. Fused Input Rotation `R_in` (`rot_in` in 1..4096) + Block-128 Dynamic A8 Quantization (FORMAT.md §4):
//    `x_bf16 [M, K]` -> `a_i8 [M, K]`, `scale_blk_f32 [M, K / b_a8]`, `weighted_suma_f32 [M]`.
//    `b_a8 = fitq2_effective_a8_block(K, a8_block_size)`.
void launch_fitq2_rotate_quant_a8_b128(void* stream,
                                       const void* x_bf16,
                                       const void* sign_in_u32, // nullptr if rot_in == 1
                                       void* a_i8_out,
                                       void* scale_blk_f32_out,
                                       void* weighted_suma_f32_out,
                                       uint32_t M,
                                       uint32_t K,
                                       uint32_t rot_in,
                                       uint32_t a8_block_size = 128u);

// 3. SIMT Dense A8 Block-128 Decode / Verify (`M = 1..16`, `v_dot4_i32_iu8`, IEEE-strict `rows_exact`,
//    FP32 `s_row [N]`, native `input_major` `[K/16, N/16, W]` tiles for Packed or `[N, K]` u8 for Plain8,
//    fused `R_out^{-1}`). Supports optional `splitk_f32_scratch` for low-M Split-K acceleration.
void launch_fitq2_dense_a8_simt(void* stream,
                                const void* a_i8,
                                const void* scale_blk_f32,     // [M, K / b_a8]
                                const void* weighted_suma_f32, // [M]
                                const void* w_payload,         // input_major u32 (Packed) or [N, K] u8 (Plain8)
                                const void* s_row_f32,         // [N] fp32
                                const void* out_signs_u32,     // nullptr if rot_out == 1
                                void* y_out,                   // [M, N] bf16 (or fp32 if p.out_is_f32)
                                const Fitq2DenseParams& p,
                                void* splitk_f32_scratch = nullptr,
                                uint64_t splitk_scratch_bytes = 0u);

// 3b. Fused 1-Launch Multi-Projection Dense A8 SIMT (`M <= 8`, up to 4 targets sharing `a_i8`, `K`, `rot_out`,
//     `kind`, `code`, e.g. `gdn_qkv + gdn_z` or `q + k + v + idx_qk`, `rows_exact` 0-bit-diff!).
//     Returns true iff launched fused; false => caller runs per-target `launch_fitq2_dense_a8_simt`.
bool launch_fitq2_dense_multi_a8_simt(void* stream,
                                      const void* a_i8,
                                      const void* scale_blk_f32,
                                      const void* weighted_suma_f32,
                                      const Fitq2DenseMultiTarget* targets,
                                      uint32_t num_targets,
                                      uint32_t M,
                                      uint32_t K,
                                      uint32_t rot_out,
                                      uint32_t a8_block_size,
                                      FitqStorageKind kind,
                                      Fitq2CodeType code,
                                      void* splitk_f32_scratch = nullptr,
                                      uint64_t splitk_scratch_bytes = 0u);

// 3c. Fused 1-Launch Plain8 `rot_in == 128` Decode Squeeze (`M <= 8`, `K % 128 == 0`, `K <= 4096`):
//     In-WG `rot_in=128` block-128 A8 quant + Plain8 GEMV + `R_out^{-1}` (and writes `a_i8/scale_blk/wsuma`
//     so a following `reuse_quant` projection can consume them!).
//     Returns true iff launched fused; false => caller runs `rotate_quant` + `dense_a8_simt`.
bool launch_fitq2_dense_p8_r128_dec(void* stream,
                                    const void* x_bf16,
                                    const void* sign_in_u32,
                                    void* a_i8_ws,
                                    void* scale_blk_ws,
                                    void* wsuma_ws,
                                    const void* w_payload,
                                    const void* s_row_f32,
                                    const void* out_signs_u32,
                                    void* y_out,
                                    const Fitq2DenseParams& p,
                                    void* splitk_f32_scratch = nullptr,
                                    uint64_t splitk_scratch_bytes = 0u);

// 3d. Fused 2-Launch FITQ 2.0 Shared-Expert MLP (`T <= 8`, `Is in {256, 512}`, `Packed` or `Plain8`, `rows_exact`).
//     Returns true iff launched fused; false => caller runs sequential gate/up/act/down/scale_add.
bool launch_fitq2_shared_mlp_add_simt(void* stream, const Fitq2SharedMlpArgs& a, uint32_t T, uint32_t H);

// 4. High-Throughput `gfx1201` INT8 WMMA Dense GEMM (`v_wmma_i32_16x16x16_iu8`, 383 TOPS, `g_inv=0`,
//    direct register-decoded FITQ 2.0 `input_major` tiles, block-128 A8, FP32 `s_row`, fused `R_out^{-1}`).
void launch_fitq2_dense_a8_wmma(void* stream,
                                const void* a_i8,
                                const void* scale_blk_f32,
                                const void* weighted_suma_f32,
                                const void* w_payload,
                                const void* s_row_f32,
                                const void* out_signs_u32,
                                void* y_out, // [M, N] bf16 (or fp32 if p.out_is_f32)
                                const Fitq2DenseParams& p,
                                void* splitk_ws = nullptr,
                                uint64_t splitk_ws_bytes = 0u);

// 4b. Fused 1-Launch Multi-Projection Dense A8 WMMA (`M <= 16`, up to 4 targets sharing `a_i8`, `K`, `rot_out`,
//     `kind`, `code`, e.g. `gdn_qkv + gdn_z`, `q + k + v + idx_qk`, `shared_gate + shared_up`).
//     Uses BM=16 fast-path + NT weight loads + optional fused Split-K when `total_nb` is small.
//     Returns true iff launched fused; false => caller runs per-target `launch_fitq2_dense_a8_wmma`.
bool launch_fitq2_dense_multi_a8_wmma(void* stream,
                                      const void* a_i8,
                                      const void* scale_blk_f32,
                                      const void* weighted_suma_f32,
                                      const Fitq2DenseMultiTarget* targets,
                                      uint32_t num_targets,
                                      uint32_t M,
                                      uint32_t K,
                                      uint32_t rot_out,
                                      uint32_t a8_block_size,
                                      FitqStorageKind kind,
                                      Fitq2CodeType code,
                                      void* splitk_ws = nullptr,
                                      uint64_t splitk_ws_bytes = 0u);

// 5. Heterogeneous MoE SIMT Decode / Verify (`R = 1..16`, all 15 `fq0p5..fq6` codes, FP32 `s_row`,
//    block-128 A8, `input_major` `[K/16, N/16, W]` per-expert tiles, strict `rows_exact` 0-bit-diff):
//    - `w13`: `[E, 2*I, H]` -> `R_out^{-1}` + activation (SiLU-SwiGLU) + `w2` `R_in` + block-128 A8 quant ->
//      `mid_a8 [R*topk, I]`, `mid_scale_blk [R*topk, I / b_a8_mid]`, `mid_wsuma [R*topk]`.
//    - `w2_combine`: `[E, H, I]` -> `R_out^{-1}` + top-K sum into `y_out [R, H]` (F32 or BF16), optional
//      BF16 shared expert fusion via `shared`.
void launch_fitq2_moe_w13_het_a8_simt(void* stream,
                                      const void* a_i8,              // [R, H] int8
                                      const void* scale_blk_f32,     // [R, H / b_a8]
                                      const void* weighted_suma_f32, // [R]
                                      const void* expert_ids_i32,    // [R, topk]
                                      const void* expert_wts_f32,    // [R, topk]
                                      const void* w13_streams,       // slab base u32
                                      const Fitq2ExpertDesc* w13_desc, // [E]
                                      const void* w13_srow_f32,      // [E, 2*I] fp32
                                      const void* w13_osigns_u32,    // [E, ceil(2*I/32)] or nullptr
                                      const void* w2_sign_in_u32,    // [E, ceil(I/32)] or nullptr
                                      uint32_t w2_rot_in,
                                      void* mid_bf16_tmp,            // [R*topk, I] bf16 scratch
                                      void* mid_a8_out,              // [R*topk, I] int8
                                      void* mid_scale_blk_out,       // [R*topk, I / b_a8_mid] fp32
                                      void* mid_wsuma_out,           // [R*topk] fp32
                                      const Fitq2MoeParams& p,
                                      void* splitk_ws = nullptr,
                                      uint64_t splitk_ws_bytes = 0u,
                                      const FitqBf16SharedArgs* shared = nullptr);

void launch_fitq2_moe_w2_het_a8_simt_combine(void* stream,
                                             const void* mid_a8,            // [R*topk, I] int8
                                             const void* mid_scale_blk_f32, // [R*topk, I / b_a8_mid] fp32
                                             const void* mid_wsuma_f32,     // [R*topk] fp32
                                             const void* expert_ids_i32,    // [R, topk]
                                             const void* w2_streams,        // slab base u32
                                             const Fitq2ExpertDesc* w2_desc,// [E]
                                             const void* w2_srow_f32,       // [E, H] fp32
                                             const void* w2_osigns_u32,     // [E, ceil(H/32)] or nullptr
                                             void* y_out,                   // [R, H] f32 or bf16
                                             bool out_is_f32,
                                             const Fitq2MoeParams& p,
                                             void* splitk_ws = nullptr,
                                             uint64_t splitk_ws_bytes = 0u,
                                             const FitqBf16SharedArgs* shared = nullptr);

// 6. Heterogeneous MoE Grouped WMMA Prefill / Batched (`v_wmma_i32_16x16x16_iu8`, `g_inv=0`,
//    all 15 `fq0p5..fq6` codes, FP32 `s_row`, block-128 A8, `input_major` tiles):
//    Reuses `launch_fitq_moe_group_prep` (`exp_off`, `pair_pos`, `src_pair`) and gathers block-128 A8
//    metadata via `launch_fitq2_moe_gather_a8_b128`.
void launch_fitq2_moe_gather_a8_b128(void* stream,
                                     const void* a_i8,              // [T, H]
                                     const void* scale_blk_f32,     // [T, num_blks]
                                     const void* weighted_suma_f32, // [T]
                                     const void* wts_f32,           // [T, topk]
                                     const void* src_pair_i32,      // [P]
                                     void* a_sorted_i8,             // [P, H]
                                     void* scale_blk_sorted_f32,    // [P, num_blks]
                                     void* wsuma_sorted_f32,        // [P]
                                     void* wts_sorted_f32,          // [P]
                                     uint32_t P,
                                     uint32_t topk,
                                     uint32_t H,
                                     uint32_t num_blks);

void launch_fitq2_moe_w13_het_a8_wmma(void* stream,
                                      const void* a_sorted_i8,          // [P, H]
                                      const void* scale_blk_sorted_f32, // [P, H / b_a8]
                                      const void* wsuma_sorted_f32,     // [P]
                                      const void* wts_sorted_f32,       // [P]
                                      const void* exp_off_i32,          // [E + 1]
                                      const void* w13_streams,          // slab base u32
                                      const Fitq2ExpertDesc* w13_desc,  // [E]
                                      const void* w13_srow_f32,         // [E, 2*I] fp32
                                      const void* w13_osigns_u32,       // [E, ceil(2*I/32)] or nullptr
                                      const void* w2_sign_in_u32,       // [E, ceil(I/32)] or nullptr
                                      uint32_t w2_rot_in,
                                      void* tile_ws,                    // tile metadata scratch
                                      void* mid_bf16_tmp,               // [P, I] bf16
                                      void* mid_a8_out,                 // [P, I] int8
                                      void* mid_scale_blk_out,          // [P, I / b_a8_mid] fp32
                                      void* mid_wsuma_out,              // [P] fp32
                                      uint32_t P,
                                      uint32_t T,
                                      const Fitq2MoeParams& p);

// 6b. Fused-Gather Single-Launch Mixed-Code MoE WMMA `w13`: reads directly from unsorted `a_i8 [T, H]`,
//     `scale_blk_f32 [T, H/b_a8]`, `wsuma_f32 [T]`, `wts_f32 [P]` via `src_pair_i32 [P]` (eliminating
//     `launch_fitq2_moe_gather_a8_b128` + `a_sorted` HBM round-trip) and launches ONE mixed-code kernel!
void launch_fitq2_moe_w13_het_a8_wmma_gather(void* stream,
                                             const void* a_i8,                 // [T, H] unsorted
                                             const void* scale_blk_f32,        // [T, H / b_a8] unsorted
                                             const void* wsuma_f32,            // [T] unsorted
                                             const void* wts_f32,              // [P] unsorted
                                             const void* src_pair_i32,         // [P] sorted slot -> pair
                                             const void* exp_off_i32,          // [E + 1]
                                             const void* w13_streams,          // slab base u32
                                             const Fitq2ExpertDesc* w13_desc,  // [E]
                                             const void* w13_srow_f32,         // [E, 2*I] fp32
                                             const void* w13_osigns_u32,       // [E, ceil(2*I/32)] or nullptr
                                             const void* w2_sign_in_u32,       // [E, ceil(I/32)] or nullptr
                                             uint32_t w2_rot_in,
                                             void* tile_ws,                    // tile metadata scratch
                                             void* mid_bf16_tmp,               // [P, I] bf16
                                             void* mid_a8_out,                 // [P, I] int8
                                             void* mid_scale_blk_out,          // [P, I / b_a8_mid] fp32
                                             void* mid_wsuma_out,              // [P] fp32
                                             uint32_t P,
                                             uint32_t T,
                                             const Fitq2MoeParams& p);

void launch_fitq2_moe_w2_het_a8_wmma(void* stream,
                                     const void* mid_a8,            // [P, I]
                                     const void* mid_scale_blk_f32, // [P, I / b_a8_mid]
                                     const void* mid_wsuma_f32,     // [P]
                                     const void* exp_off_i32,       // [E + 1]
                                     const void* w2_streams,        // slab base u32
                                     const Fitq2ExpertDesc* w2_desc,// [E]
                                     const void* w2_srow_f32,       // [E, H] fp32
                                     const void* w2_osigns_u32,     // [E, ceil(H/32)] or nullptr
                                     void* tile_ws,                 // tile metadata scratch
                                     void* y_pair_bf16_out,         // [P, H] bf16
                                     uint32_t P,
                                     uint32_t T,
                                     const Fitq2MoeParams& p);

} // namespace magneto::kernels
