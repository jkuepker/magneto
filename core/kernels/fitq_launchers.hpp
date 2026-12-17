#pragma once

// kernels/fitq_launchers.hpp — Pure-C++20 Host-Callable Launchers for FITQ v1.0 `gfx1201` Kernels
//
// ZERO `<hip/hip_runtime.h>` leakage: safe to include from any pure C++20 host TU.
// Implemented across:
//   - `kernels/moe_fitq.hip`  (IEEE-strict `-O3 -fno-fast-math -ffp-contract=off`):
//       G0 ring/tile conformance, `R_in`+A8 quantizer (`rot_in` 1..4096), SIMT A8 (`v_dot4_i32_iu8`)
//       & A16 dense/MoE decode (`R=1..16`, `rot_out` 1..128), `int8row`/`packedrow` GPU lookup.
//   - `kernels/fitq_wmma.hip` (fast-math `-O3 -ffast-math -ffp-contract=fast`, `g_inv=0`):
//       High-throughput `v_wmma_i32_16x16x16_iu8` (383 TOPS RDNA 4) dense & grouped MoE prefill
//       with direct register-decoded FITQ weight tiles (zero weight LDS) and fused `R_out^{-1}`.

#include "magneto/fitq.hpp"
#include "magneto/types.hpp"

#include <cstdint>

namespace magneto::kernels {

struct FitqDenseParams {
    uint32_t M          = 1;   // token rows
    uint32_t N          = 0;   // output features (any positive N for Plain8; multiple of 16 for Packed)
    uint32_t K          = 0;   // input features (multiple of 16)
    uint32_t rot_in     = 1;   // power of 2 in [1..4096]
    uint32_t rot_out    = 1;   // power of 2 in [1..128]
    float    unit       = 1.0f;// per-record fp32 unit (ignored for Plain8)
    FitqStorageKind kind = FitqStorageKind::Packed;
    FitqCodeType    code = FitqCodeType::T3;
    bool     out_is_f32 = false; // true -> float[M, N] output (lm_head), false -> bf16[M, N]
    uint32_t out_stride = 0u;    // row stride in elements for y_out (0 => N)
    void*    y_out2     = nullptr; // optional second BF16 output buffer for exact BN=128 split (e.g. gate_r -> gate + r)
    uint32_t split_n    = 0u;      // column boundary (multiple of 128) where output switches from y_out to y_out2
    bool     splitk_has_counters = false; // true iff caller zero-initialized `kFitqSplitkCounterOffset` counter tail in `splitk_ws`
};

// Per-expert descriptor for heterogeneous-code-type FITQ MoE slabs (16 B aligned).
struct alignas(16) FitqExpertDesc {
    uint64_t payload_offset_u32 = 0; // word offset from slab base (for Packed)
    float    unit               = 1.0f;
    uint32_t code_type          = 2u; // 0..6 = FitqCodeType::T2..T6
};
static_assert(sizeof(FitqExpertDesc) == 16u, "FitqExpertDesc must be 16 B");

// MoE `w13` epilogue activation (applied after `R_out^{-1}`, routing weight `wt` baked into `mid`):
//   SituCapped: bf16(gate_cap*tanh(g/gate_cap) * sigmoid(g) * up_cap*tanh(u/up_cap) * wt)  (g,u BF16-rounded)
//   SiluSwiglu: bf16((g / (1 + exp(-g))) * u * wt)  (FP32 SiLU, no softcap; `gate_cap`/`up_cap` ignored)
enum class FitqMoeActivation : uint8_t { SituCapped = 0, SiluSwiglu = 1 };

// All shape / softcap fields are neutral (0): callers MUST set them explicitly.
struct FitqMoeParams {
    uint32_t num_rows    = 1;
    uint32_t num_experts = 0;
    uint32_t topk        = 0;
    uint32_t hidden_size = 0;
    uint32_t inter_size  = 0;
    uint32_t rot_in      = 128; // power of 2 in [1..4096]
    uint32_t rot_out     = 128; // power of 2 in [1..128]
    float    unit        = 1.0f;
    float    gate_cap    = 0.0f; // SituCapped only
    float    up_cap      = 0.0f; // SituCapped only
    FitqStorageKind kind = FitqStorageKind::Packed;
    FitqCodeType    code = FitqCodeType::T3;
    FitqMoeActivation activation = FitqMoeActivation::SituCapped;
    // P17 W2: bit `ct` (FitqCodeType value 0..6) set iff some expert of THIS projection (set per `w13` / `w2` params)
    // has code type `ct` — identical to `FitqMoeGroup::code_mask`. Used by the BM = 64 tiled prefill t46 split to skip
    // passes that own no tile. Default `0x7F` (= every code type; also what `0` is treated as) keeps old behaviour.
    // MUST be a superset of the real code types, otherwise unlisted experts' tiles are never computed.
    uint32_t code_mask = 0x7Fu;
    // P17 W3: skip rebuilding expert tile descriptors when `w2` shares identical tile geometry with the preceding `w13` launch.
    bool     reuse_tiles = false;
};

// P17 test-only A/B toggles (`-1` = cached env default, `0` = force OFF, `1` = force ON). Each selects between the
// P17 kernel and the pre-P17 reference path so a single process can compare them bit-for-bit:
//   dec_nt   : `MAGNETO_FITQ_DEC_NT_P17`       non-temporal decode (`M <= 16`) het MoE split-K weight loads (moe_fitq.hip).
//   p8_r128  : `MAGNETO_FITQ_P8_R128_P17`      dense `rot_in == 128` wave-register rotate+quant, `K % 128 == 0, K <= 4096`.
//   t46_pf   : `MAGNETO_FITQ_MOE_T46_PF_P17`   BM = 64 tiled prefill MoE `w13` / `w2` split into
//                                              {all-except-t4/t6, t4, t6} compile-time-specialized launches (fitq_wmma.hip).
void fitq_set_dec_nt_p17_override_for_test(int mode);
void fitq_set_p8_r128_p17_override_for_test(int mode);
void fitq_set_t46_pf_p17_override_for_test(int mode);
//   t46_mask : `MAGNETO_FITQ_MOE_T46_MASK_P17` (W2, default ON) honour `FitqMoeParams::code_mask` to skip empty t46 passes.
void fitq_set_t46_mask_p17_override_for_test(int mode);
//   P17 W3 test overrides (fitq_wmma.hip / moe_fitq.hip):
void fitq_set_t46_dec_p17_override_for_test(int mode);
void fitq_set_dense_bm16_fused_sk_p17_override_for_test(int mode);
void fitq_set_t46_simt_p17_override_for_test(int mode);
void fitq_set_p8_fused_sk_p17_override_for_test(int mode);
//   P17 W4 test overrides (moe_fitq.hip / fitq_wmma.hip):
void fitq_set_moe_prep_e256_p17_override_for_test(int mode);
void fitq_set_rot256_expert_p17_override_for_test(int mode);
void fitq_set_packed_fused_sk_p17_override_for_test(int mode);
void fitq_set_moe_bm16_simt_t46_p17_override_for_test(int mode);
void fitq_set_moe_bm128_pf_p17_override_for_test(int mode);
void fitq_set_bm16_split_simt_override_for_test(int mode);

// P23 gates (each default ON; env `0` restores the exact pre-P23 dispatch; read ONCE on the host => HipGraph-capture safe).
// `*_enabled()` reports the effective gate (test override if >= 0, else the cached env value); the `*_override_for_test`
// setters take -1 = cached env, 0 = force OFF, 1 = force ON (tests MUST restore -1).
//   dec    : `MAGNETO_FITQ_DEC_P23`    `BM = 16` tiled decode / verify het MoE `w13` / `w2` (+ inline SIMT tiles): ONE launch with
//                                      a compile-time `kCT` from `FitqMoeParams::code_mask` (0x10 -> t4, 0x40 -> t6, 0x50 ->
//                                      t4/t6-only switch, else all 7). 0-bit-diff, zero extra launches (fitq_wmma.hip).
//   hs_opt : `MAGNETO_FITQ_HS_OPT_P23` non-temporal 4-bit table streaming in `k_fitq_plain8_hs_screen_wmma` and
//                                      `k_fitq_plain8_hs_top16_wmma` (cache-policy only => 0-bit-diff; fitq_head_screen.hip).
//   pf     : `MAGNETO_FITQ_PF_P23`     gather-fused BM = 64 `w13` (`launch_fitq_moe_w13_het_a8_wmma_tiled_gather`, fitq_wmma.hip)
//                                      + `topk == 8` 8-loads-in-flight `launch_fitq_moe_scatter_combine_bf16` (moe_fitq.hip).
bool fitq_dec_p23_enabled() noexcept;
bool fitq_hs_opt_p23_enabled() noexcept;
bool fitq_pf_p23_enabled() noexcept;
void fitq_set_dec_p23_override_for_test(int mode);
void fitq_set_hs_opt_p23_override_for_test(int mode);
void fitq_set_pf_p23_override_for_test(int mode);

// P24 Lever 4A (`MAGNETO_FITQ_SHARED_FUSE_P24`): BF16 shared-expert co-dispatch (`w13`) & fused combine (`w2`/`scatter`).
// Pure C++20 POD (zero HIP types). When `fitq_bf16_shared_fuse_eligible(shared, T, H)` is true:
//   - `w13` co-dispatches BF16 `shared_gate_up` (`mid_bf16`, `sg_f32`) on extra blocks of the same fixed grid.
//   - `w2_het_a8_simt_combine` / `scatter_combine_bf16` fuses `sh_out = rt + sg_f32 * (mid_bf16 @ down_w^T)` directly
//     into `sh_out` (format `sh_out_is_f32`), skipping writes to `out_ptr` (eliminates 80 launches/step + 1 `rt` HBM
//     roundtrip). 0-bit-diff vs separate BF16 `launch_moe_shared_combine(..., rows_exact=true)` and `T=1 == T=2..16`.
struct FitqBf16SharedArgs {
    const void* x_bf16        = nullptr; // [T, H] BF16 input
    const void* gate_w        = nullptr; // [Is, H] BF16 shared gate weights
    const void* up_w          = nullptr; // [Is, H] BF16 shared up weights
    const void* down_w        = nullptr; // [H, Is] BF16 shared down weights
    const void* gate_inp      = nullptr; // [H] BF16 shared expert gate vector
    void*       mid_bf16      = nullptr; // [T, Is] BF16 intermediate scratch
    void*       sg_f32        = nullptr; // [T] FP32 sigmoid gate scratch
    void*       sh_out        = nullptr; // [T, H] final output (F32 if sh_out_is_f32 else BF16)
    uint32_t    Is            = 0u;      // shared intermediate dim (<= 512, multiple of 8)
    bool        sh_out_is_f32 = false;   // true -> F32 (TP=2), false -> BF16 (1x)
    bool        enable        = false;   // caller eligibility flag
};

// P24 gates (each default ON; env `"0"` restores exact P23 dispatch; read ONCE on host => HipGraph-capture safe).
//   shared_fuse : `MAGNETO_FITQ_SHARED_FUSE_P24` co-dispatches BF16 `shared_gate_up` on `w13` (`T <= 16`)
//                 and fuses BF16 `shared_down_combine` into `w2_het_a8_simt_combine` / `scatter_combine_bf16`.
//   pf_1x8      : `MAGNETO_FITQ_PF_1X8_P24`      L2 tile-swizzled + 2-chunk-deep A/W pipelined `1x8` dense WMMA
//                 with `avoid_2048_wave_stall` (`k_fitq_dense_a8_wmma_1x8_p24`).
bool fitq_shared_fuse_p24_enabled() noexcept;
bool fitq_pf_1x8_p24_enabled() noexcept;
void fitq_set_shared_fuse_p24_override_for_test(int mode);
void fitq_set_pf_1x8_p24_override_for_test(int mode);
bool fitq_bf16_shared_fuse_eligible(const FitqBf16SharedArgs* shared, uint32_t T, uint32_t H) noexcept;
uint64_t fitq_shared_fuse_p24_w13_launches() noexcept;
uint64_t fitq_shared_fuse_p24_down_launches() noexcept;
uint64_t fitq_pf_1x8_p24_launches() noexcept;
void fitq_reset_p24_counters_for_test() noexcept;

namespace detail {
void fitq_record_shared_fuse_p24_w13_launch() noexcept;
void fitq_reset_shared_fuse_p24_counters() noexcept;
} // namespace detail

// 1. G0 GPU Conformance: decode `num_rings` rings of `nvals = 32*m` values on GPU (all 7 code types).
void launch_fitq_decode_rings(void* stream,
                              const void* streams_u32,
                              void* q_out_u8,
                              FitqCodeType code,
                              uint32_t nvals,
                              uint32_t num_rings);

// 2. Fused Input Rotation `R_in` (`rot_in` in 1..4096) + Dynamic A8 Quantization (§9.2):
//    `x_bf16 [M, K]` -> `a_i8 [M, K]`, `amax_f32 [M]`, `sum_a_i32 [M]`.
void launch_fitq_rotate_quant_a8(void* stream,
                                 const void* x_bf16,
                                 const void* sign_in_u32, // nullptr if rot_in == 1
                                 void* a_i8_out,
                                 void* amax_f32_out,
                                 void* sum_a_i32_out,
                                 uint32_t M,
                                 uint32_t K,
                                 uint32_t rot_in);

// 3. SIMT Dense A8 Decode / Verify (`M = 1..16`, `v_dot4_i32_iu8`, fused `R_out^{-1}`, all 7 codes + plain8).
//    Consumes pre-rotated/quantized `a_i8 [M, K]`, `amax_f32 [M]`, `sum_a_i32 [M]`.
//    Supports `p.out_is_f32` (raw F32 logits for `lm_head`). With a non-null `splitk_f32_scratch` (int32 partials,
//    stream-ordered, must not alias any input / output) decode shapes take an exact int32 Split-K path that is
//    0-bit-diff vs the single-pass kernel (BF16 and F32 outputs, any `rot_out`):
//      - Plain8: `M <= 16, N <= 9216, K >= 1024, K % 16 == 0` (1..4 splits, <= 576 KiB scratch);
//        `out_is_f32 && rot_out == 1` keeps the coalesced lm_head GEMV fast path first.
//      - Packed (t2..t6): `M <= 16, N <= 8192, K >= 1024, K % 64 == 0` (4 splits if N <= 2048 else 2,
//        or 4 for N <= 8192 & M <= 8 else 2; <= 1.0 MiB <= `kFitqDenseSplitkScratchBytes`).
//    `kFitqDenseSplitkScratchBytes` (>= every Split-K requirement) is the recommended scratch size.
inline constexpr uint64_t kFitqDenseSplitkScratchBytes = 2ULL << 20;
inline constexpr uint64_t kFitqSplitkCounterOffset    = 1536ULL << 10; // >= max partials (1024 KiB) within 2 MiB scratch
void launch_fitq_dense_a8_simt(void* stream,
                               const void* a_i8,
                               const void* amax_f32,
                               const void* sum_a_i32,
                               const void* w_payload,    // streams u32 (Packed) or u8 (Plain8)
                               const void* s_row_f16,    // [N] fp16
                               const void* out_signs_u32,// nullptr if rot_out == 1
                               void* y_out,              // [M, N] bf16 (or fp32 if p.out_is_f32)
                               const FitqDenseParams& p,
                               void* splitk_f32_scratch = nullptr);

// 4. SIMT Dense A16 Reference Path (`M = 1..16`, FP32 acc, handles `rot_in = 1` or pre-rotated `x_rot_f32`).
void launch_fitq_dense_a16_simt(void* stream,
                                const void* x_rot_f32,   // [M, K] fp32 (already R_in rotated if rot_in > 1)
                                const void* w_payload,
                                const void* s_row_f16,
                                const void* out_signs_u32,
                                void* y_bf16_out,
                                const FitqDenseParams& p);

// 5. High-Throughput `gfx1201` INT8 WMMA Dense GEMM (`v_wmma_i32_16x16x16_iu8`, 383 TOPS, `g_inv=0`,
//    direct register-decoded FITQ tiles, fused `R_out^{-1}`, all 7 codes + plain8).
//    Optional `splitk_ws` enables 4-way Split-K for small-N large-K `BM=16` packed matrices (e.g. DFlash2-6.00bpw).
void launch_fitq_dense_a8_wmma(void* stream,
                               const void* a_i8,
                               const void* amax_f32,
                               const void* sum_a_i32,
                               const void* w_payload,
                               const void* s_row_f16,
                               const void* out_signs_u32,
                               void* y_bf16_out,
                               const FitqDenseParams& p,
                               void* splitk_ws = nullptr);

// 6. Grouped MoE SIMT Decode / Verify (`R = 1..16`, `v_dot4_i32_iu8`, strict `rows_exact` 0-bit-diff!).
//    - `w13`: `[E, 2*I, H]` stacked gate_up (`[0..I)=gate, [I..2I)=up`), applies `R_out^{-1}` + SiTU +
//      per-expert `w2` `R_in` + A8 quant -> `mid_a8 [R*topk, I]`, `mid_amax [R*topk]`, `mid_suma [R*topk]`.
//    - `w2`:  `[E, H, I]` down projection, applies `R_out^{-1}` -> `y_pair_bf16 [R*topk, H]`.
void launch_fitq_moe_w13_a8_simt(void* stream,
                                 const void* a_i8,           // [R, H] int8
                                 const void* amax_f32,       // [R] fp32
                                 const void* sum_a_i32,      // [R] i32
                                 const void* expert_ids_i32, // [R, topk] i32
                                 const void* expert_wts_f32, // [R, topk] fp32
                                 const void* w13_payload,    // [E, ...]
                                 const void* w13_srow_f16,   // [E, 2*I] fp16
                                 const void* w13_osigns_u32, // [E, ceil(2*I/32)] or nullptr
                                 const void* w2_sign_in_u32, // [E, ceil(I/32)] or nullptr
                                 uint32_t w2_rot_in,
                                 void* mid_bf16_tmp,         // [R*topk, I] bf16 scratch
                                 void* mid_a8_out,           // [R*topk, I] int8
                                 void* mid_amax_out,         // [R*topk] fp32
                                 void* mid_suma_out,         // [R*topk] i32
                                 const FitqMoeParams& p);

void launch_fitq_moe_w2_a8_simt(void* stream,
                                const void* mid_a8,         // [R*topk, I] int8
                                const void* mid_amax,       // [R*topk] fp32
                                const void* mid_suma,       // [R*topk] i32
                                const void* expert_ids_i32, // [R, topk] i32
                                const void* w2_payload,     // [E, ...]
                                const void* w2_srow_f16,    // [E, H] fp16
                                const void* w2_osigns_u32,  // [E, ceil(H/32)] or nullptr
                                void* y_pair_bf16_out,      // [R*topk, H] bf16
                                const FitqMoeParams& p);

// 7. High-Throughput `gfx1201` INT8 WMMA Grouped MoE Prefill (`v_wmma_i32_16x16x16_iu8`, `g_inv=0`).
//    Consumes expert-grouped sorted pairs (`off_i32 [E+1]`, `a_sorted [total_pairs, K]`).
void launch_fitq_moe_w13_a8_wmma(void* stream,
                                 const void* a_sorted_i8,     // [total_pairs, H] int8
                                 const void* amax_sorted_f32, // [total_pairs] fp32
                                 const void* suma_sorted_i32, // [total_pairs] i32
                                 const void* wts_sorted_f32,  // [total_pairs] fp32
                                 const void* off_i32,         // [E + 1] i32
                                 const void* w13_payload,
                                 const void* w13_srow_f16,
                                 const void* w13_osigns_u32,
                                 const void* w2_sign_in_u32,
                                 uint32_t w2_rot_in,
                                 void* mid_bf16_tmp,          // [total_pairs, I] bf16 scratch
                                 void* mid_a8_out,            // [total_pairs, I] int8
                                 void* mid_amax_out,          // [total_pairs] fp32
                                 void* mid_suma_out,          // [total_pairs] i32
                                 uint32_t total_pairs,
                                 uint32_t max_rows_per_expert,
                                 const FitqMoeParams& p);

// Helper: per-expert `R_in` + A8 quantize on `mid_bf16 [total_pairs, I]` using `expert_ids` or `off_i32`.
void launch_fitq_rotate_quant_a8_expert(void* stream,
                                        const void* x_bf16,
                                        const void* expert_ids_or_off_i32,
                                        bool is_grouped_off,
                                        uint32_t num_experts,
                                        const void* sign_in_table_u32, // [E, ceil(K/32)] or nullptr
                                        void* a_i8_out,
                                        void* amax_f32_out,
                                        void* sum_a_i32_out,
                                        uint32_t total_pairs,
                                        uint32_t K,
                                        uint32_t rot_in);

void launch_fitq_moe_w2_a8_wmma(void* stream,
                                const void* mid_a8,          // [total_pairs, I] int8
                                const void* mid_amax,        // [total_pairs] fp32
                                const void* mid_suma,        // [total_pairs] i32
                                const void* off_i32,         // [E + 1] i32
                                const void* w2_payload,
                                const void* w2_srow_f16,
                                const void* w2_osigns_u32,
                                void* y_pair_bf16_out,       // [total_pairs, H] bf16
                                uint32_t max_rows_per_expert,
                                const FitqMoeParams& p);

// 8. GPU Lookup Table Decoder (`int8row` & `packedrow`, all 7 code types, any `d % 32 == 0`).
void launch_fitq_embed_lookup(void* stream,
                              const void* token_ids_i32, // [num_tokens]
                              const void* table_payload, // u8 (Int8Row) or streams u32 (PackedRow)
                              const void* scale_f16,     // [vocab_rows] fp16
                              void* out_bf16,            // [num_tokens, d] bf16 (or fp32 if out_is_f32)
                              uint32_t num_tokens,
                              uint32_t vocab_rows,
                              uint32_t d,
                              FitqStorageKind kind,
                              FitqCodeType code,
                              float unit,
                              bool out_is_f32 = false);

// 9. Heterogeneous-Code-Type FITQ MoE Decode/Verify (`R = 1..16`, IEEE-strict, `rows_exact` 0-bit-diff).
//    Dispatches one specialized kernel per active bit in `code_mask` (0..6) with 1-inst uniform early exit.
void launch_fitq_moe_w13_het_a8_simt(void* stream,
                                     const void* a_i8,
                                     const void* amax_f32,
                                     const void* sum_a_i32,
                                     const void* expert_ids_i32,
                                     const void* expert_wts_f32,
                                     const void* w13_slab_u32,
                                     const FitqExpertDesc* w13_descs_dev,
                                     uint32_t w13_code_mask,
                                     const void* w13_srow_f16,
                                     const void* w13_osigns_u32,
                                     const void* w2_sign_in_u32,
                                     uint32_t w2_rot_in,
                                     void* mid_bf16_tmp,
                                     void* mid_a8_out,
                                     void* mid_amax_out,
                                     void* mid_suma_out,
                                     const FitqMoeParams& p,
                                     void* splitk_ws = nullptr,
                                     const FitqBf16SharedArgs* shared = nullptr);

void launch_fitq_moe_w2_het_a8_simt(void* stream,
                                    const void* mid_a8,
                                    const void* mid_amax,
                                    const void* mid_suma,
                                    const void* expert_ids_i32,
                                    const void* w2_slab_u32,
                                    const FitqExpertDesc* w2_descs_dev,
                                    uint32_t w2_code_mask,
                                    const void* w2_srow_f16,
                                    const void* w2_osigns_u32,
                                    void* y_pair_bf16_out,
                                    const FitqMoeParams& p);

// Fused Split-K `w2` + expert combine directly to `out_ptr [R, H]` (BF16 or FP32 partial for EP=2; `R <= 5`).
// When `fitq_bf16_shared_fuse_eligible(shared, p.num_rows, p.hidden_size)` is true, fuses BF16 `shared_down_combine`
// and writes directly to `shared->sh_out` (`shared->sh_out_is_f32`) instead of `out_ptr`.
void launch_fitq_moe_w2_het_a8_simt_combine(void* stream,
                                            const void* mid_a8,
                                            const void* mid_amax,
                                            const void* mid_suma,
                                            const void* expert_ids_i32,
                                            const void* w2_slab_u32,
                                            const FitqExpertDesc* w2_descs_dev,
                                            uint32_t w2_code_mask,
                                            const void* w2_srow_f16,
                                            const void* w2_osigns_u32,
                                            void* splitk_ws,
                                            void* out_ptr,
                                            const FitqMoeParams& p,
                                            bool out_is_f32 = false,
                                            const FitqBf16SharedArgs* shared = nullptr);

// Exact FP32-accumulated combine of `y_pair_bf16 [R*topk, H]` -> `out_bf16 [R, H]` (`rows_exact`).
void launch_fitq_moe_combine_bf16(void* stream,
                                  const void* y_pair_bf16,
                                  void* out_bf16,
                                  uint32_t num_rows,
                                  uint32_t topk,
                                  uint32_t hidden_size);

// 10. Heterogeneous-Code-Type FITQ MoE Prefill (`T >= 17`, INT8 WMMA `v_wmma_i32_16x16x16_iu8`).
//     Zero D2H syncs, zero atomic output accumulation (deterministic scatter-gather combine).
void launch_fitq_moe_group_prep(void* stream,
                                const void* expert_ids_i32,    // [T * topk]
                                void* counts_i32,              // [E] scratch (zeroed in-kernel)
                                void* off_i32,                 // [E + 1]
                                void* tok_pair_pos_i32,        // [T * topk] -> sorted slot index (-1 if outside [ep_lo, ep_hi))
                                void* sorted_src_pair_i32,     // [T * topk] -> original pair index
                                uint32_t num_rows,
                                uint32_t num_experts,
                                uint32_t topk,
                                uint32_t ep_lo = 0u,
                                uint32_t ep_hi = 0u);

bool launch_fitq_moe_group_prep_and_tiles_e256(void* stream,
                                               const void* expert_ids_i32,
                                               void* off_i32,
                                               void* tok_pair_pos_i32,
                                               void* sorted_src_pair_i32,
                                               void* tile_ws,
                                               uint32_t num_rows,
                                               uint32_t num_experts,
                                               uint32_t topk,
                                               uint32_t tile_bm);

void launch_fitq_moe_gather_a8(void* stream,
                               const void* a_i8,               // [T, H]
                               const void* amax_f32,           // [T]
                               const void* suma_i32,           // [T]
                               const void* expert_wts_f32,     // [T * topk]
                               const void* sorted_src_pair_i32,// [T * topk]
                               void* a_sorted_i8,              // [T * topk, H]
                               void* amax_sorted_f32,          // [T * topk]
                               void* suma_sorted_i32,          // [T * topk]
                               void* wts_sorted_f32,           // [T * topk]
                               uint32_t total_pairs,
                               uint32_t topk,
                               uint32_t hidden_size,
                               const void* active_pairs_i32 = nullptr);

void launch_fitq_moe_w13_het_a8_wmma(void* stream,
                                     const void* a_sorted_i8,
                                     const void* amax_sorted_f32,
                                     const void* suma_sorted_i32,
                                     const void* wts_sorted_f32,
                                     const void* off_i32,
                                     const void* w13_slab_u32,
                                     const FitqExpertDesc* w13_descs_dev,
                                     const uint32_t bucket_counts[kFitqNumCodeTypes],
                                     const void* const bucket_eids_dev[kFitqNumCodeTypes],
                                     const void* w13_srow_f16,
                                     const void* w13_osigns_u32,
                                     const void* w2_sign_in_u32,
                                     uint32_t w2_rot_in,
                                     void* mid_bf16_tmp,
                                     void* mid_a8_out,
                                     void* mid_amax_out,
                                     void* mid_suma_out,
                                     uint32_t total_pairs,
                                     uint32_t max_rows_per_expert,
                                     const FitqMoeParams& p);

void launch_fitq_moe_w2_het_a8_wmma(void* stream,
                                    const void* mid_a8,
                                    const void* mid_amax,
                                    const void* mid_suma,
                                    const void* off_i32,
                                    const void* w2_slab_u32,
                                    const FitqExpertDesc* w2_descs_dev,
                                    const uint32_t bucket_counts[kFitqNumCodeTypes],
                                    const void* const bucket_eids_dev[kFitqNumCodeTypes],
                                    const void* w2_srow_f16,
                                    const void* w2_osigns_u32,
                                    void* y_pair_bf16_out,
                                    uint32_t max_rows_per_expert,
                                    const FitqMoeParams& p);

void launch_fitq_moe_scatter_combine_bf16(void* stream,
                                          const void* y_pair_bf16,
                                          const void* tok_pair_pos_i32,
                                          void* out_ptr,
                                          uint32_t num_rows,
                                          uint32_t topk,
                                          uint32_t hidden_size,
                                          bool out_is_f32 = false,
                                          const FitqBf16SharedArgs* shared = nullptr);

// P23 (`MAGNETO_FITQ_PF_P23`): drop-in replacement for `launch_fitq_moe_gather_a8` immediately followed by
// `launch_fitq_moe_w13_het_a8_wmma_tiled` (`fitq_wmma_tiles.hpp`) with the SAME arguments (`topk` / `hidden_size` from `p`,
// `tile_ws` / `total_pairs` / `max_rows_per_expert` as for the tiled launcher). On the BM = 64 prefill branch the gather is
// fused into the `w13` A-tile loads (one launch + the gather's `a_sorted` write / re-read saved); every other branch (and the
// gate OFF) runs the exact pre-P23 gather + tiled sequence. Outputs are bit-identical either way. On the fused path the
// `*_sorted` scratch is NOT written: callers must not read it after this call (the tiled `w2` / scatter-combine do not).
// P24 (`MAGNETO_FITQ_SHARED_FUSE_P24`): optional `shared` co-dispatches BF16 `shared_gate_up` on the BM = 16 branch (`T <= 16`).
void launch_fitq_moe_w13_het_a8_wmma_tiled_gather(void* stream,
                                                  const void* a_i8,                // [T, H] int8 (unsorted)
                                                  const void* amax_f32,            // [T]
                                                  const void* suma_i32,            // [T]
                                                  const void* expert_wts_f32,      // [T * topk]
                                                  const void* sorted_src_pair_i32, // [total_pairs] sorted slot -> pair
                                                  void* a_sorted_i8,               // fallback scratch [total_pairs, H]
                                                  void* amax_sorted_f32,           // fallback scratch [total_pairs]
                                                  void* suma_sorted_i32,           // fallback scratch [total_pairs]
                                                  void* wts_sorted_f32,            // fallback scratch [total_pairs]
                                                  const void* off_i32,
                                                  const void* w13_slab_u32,
                                                  const FitqExpertDesc* w13_descs_dev,
                                                  const void* w13_srow_f16,
                                                  const void* w13_osigns_u32,
                                                  const void* w2_sign_in_u32,
                                                  uint32_t w2_rot_in,
                                                  void* tile_ws,
                                                  void* mid_bf16_tmp,
                                                  void* mid_a8_out,
                                                  void* mid_amax_out,
                                                  void* mid_suma_out,
                                                  uint32_t total_pairs,
                                                  uint32_t max_rows_per_expert,
                                                  const FitqMoeParams& p,
                                                  const void* active_pairs_i32 = nullptr,
                                                  const FitqBf16SharedArgs* shared = nullptr);

// P24 direct tiled `w13` launcher with optional BF16 shared-expert co-dispatch (`max_rows_per_expert <= 16`).
void launch_fitq_moe_w13_het_a8_wmma_tiled_shared(void* stream,
                                                  const void* a_sorted_i8,
                                                  const void* amax_sorted_f32,
                                                  const void* suma_sorted_i32,
                                                  const void* wts_sorted_f32,
                                                  const void* off_i32,
                                                  const void* w13_slab_u32,
                                                  const FitqExpertDesc* w13_descs_dev,
                                                  const void* w13_srow_f16,
                                                  const void* w13_osigns_u32,
                                                  const void* w2_sign_in_u32,
                                                  uint32_t w2_rot_in,
                                                  void* tile_ws,
                                                  void* mid_bf16_tmp,
                                                  void* mid_a8_out,
                                                  void* mid_amax_out,
                                                  void* mid_suma_out,
                                                  uint32_t total_pairs,
                                                  uint32_t max_rows_per_expert,
                                                  const FitqMoeParams& p,
                                                  const FitqBf16SharedArgs* shared);

// 11. End-to-End Serving Helpers (Stacked InProj Split, Exact Small BF16 Sink/KVTaps, DFlash2 FP8 Head Bridge).
struct FitqInProj4Params {
    const void* x_q_bf16          = nullptr;
    const void* x_k_bf16          = nullptr;
    const void* x_v_bf16          = nullptr;
    const void* wq_payload        = nullptr;
    const void* wq_srow_f16       = nullptr;
    const void* wq_sign_in_u32    = nullptr;
    const void* wq_osigns_u32     = nullptr;
    const void* wk_payload        = nullptr;
    const void* wk_srow_f16       = nullptr;
    const void* wk_sign_in_u32    = nullptr;
    const void* wk_osigns_u32     = nullptr;
    const void* wv_payload        = nullptr;
    const void* wv_srow_f16       = nullptr;
    const void* wv_sign_in_u32    = nullptr;
    const void* wv_osigns_u32     = nullptr;
    const void* wgr_payload       = nullptr;
    const void* wgr_srow_f16      = nullptr;
    const void* wgr_sign_in_u32   = nullptr;
    const void* wgr_osigns_u32    = nullptr;
    void*       a8_quad_scratch   = nullptr; // [4 * M * 2304] i8
    void*       amax_quad_scratch = nullptr; // [4 * M] f32
    void*       suma_quad_scratch = nullptr; // [4 * M] i32
    void*       partial_i32_ws    = nullptr; // [M * 8576] i32
    void*       out_q_bf16        = nullptr; // [M, 3072]
    void*       out_gate_bf16     = nullptr; // [M, 3072]
    void*       out_k_bf16        = nullptr; // [M, 1024]
    void*       out_v_bf16        = nullptr; // [M, 1024]
    void*       out_r_bf16        = nullptr; // [M, 384]
    uint32_t    M                 = 0u;
};

// Fused 3-launch Plain8 in_proj for non-stacked layers (M <= 8, K=2304, rot_in=256, rot_out=128):
// 1x quad rotate+quant -> 1x fused 8576-row coalesced GEMV -> 1x fused Hadamard+split directly to q/gate/k/v/r!
void launch_fitq_plain8_inproj4_fused(void* stream, const FitqInProj4Params& p);

// Fused 4-slot rotate+quantize (wq/wk/wv/gate_r, K=2304, rot_in=256) in 1 launch (used by both SIMT & BM=16 WMMA).
void launch_fitq_rotate_quant_a8_quad(void* stream, const FitqInProj4Params& p);

// Fused 2-launch Plain8 in_proj4 BM=16 INT8 WMMA (`M = 8..16`, 67 blocks = 100% CU saturation, writes directly to q/gate/k/v/r!).
void launch_fitq_plain8_inproj4_wmma_bm16(void* stream, const FitqInProj4Params& p);

// Fused 1-launch Plain8 in_proj5 BM=16 INT8 WMMA (`M = 8..16`, writes directly to q/gate/k/v/r!).
void launch_fitq_plain8_inproj5_wmma_bm16(void* stream,
                                          const void* a_i8,
                                          const void* amax_f32,
                                          const void* sum_a_i32,
                                          const void* w_payload,
                                          const void* s_row_f16,
                                          const void* out_signs_u32,
                                          void* out_q_bf16,
                                          void* out_gate_bf16,
                                          void* out_k_bf16,
                                          void* out_v_bf16,
                                          void* out_r_bf16,
                                          uint32_t M,
                                          uint32_t K);

// Fused 2-launch Plain8 in_proj5 for stacked layers (M <= 8, N=8576, K=2304, rot_out=128):
// 1x coalesced 8576-row GEMV -> 1x fused Hadamard+split directly to q/gate/k/v/r!
void launch_fitq_plain8_inproj5_fused(void* stream,
                                      const void* a_i8,
                                      const void* amax_f32,
                                      const void* sum_a_i32,
                                      const void* w_payload,
                                      const void* s_row_f16,
                                      const void* out_signs_u32,
                                      void* partial_i32_ws,
                                      void* out_q_bf16,
                                      void* out_gate_bf16,
                                      void* out_k_bf16,
                                      void* out_v_bf16,
                                      void* out_r_bf16,
                                      uint32_t M,
                                      uint32_t K);

// Fused exact BF16 aux projections (`sink_proj [24]` from x_q + optional `k_taps [32]` from x_k + `v_taps [32]` from x_v).
void launch_fitq_aux_bf16_proj_fused(void* stream,
                                     const void* x_q_bf16,
                                     const void* x_k_bf16,
                                     const void* x_v_bf16,
                                     const void* w_sink_bf16,
                                     const void* w_ktaps_bf16,
                                     const void* w_vtaps_bf16,
                                     void* out_sink_bf16,
                                     void* out_ktaps_bf16,
                                     void* out_vtaps_bf16,
                                     uint32_t M,
                                     uint32_t K,
                                     bool has_kv_taps);

// High-throughput BF16 WMMA projection for small exact matrices (`M >= 16`, `N <= 64`, e.g. sink_proj & kv_taps on prefill).
void launch_fitq_small_bf16_proj_wmma(void* stream,
                                      const void* x_bf16,
                                      const void* w_bf16,
                                      void* out_y_bf16,
                                      uint32_t M,
                                      uint32_t N,
                                      uint32_t K);

void launch_fitq_split_inproj5_bf16(void* stream,
                                    const void* stacked_bf16, // [M, 8576] = q(3072)|gate(3072)|k(1024)|v(1024)|r(384)
                                    void* out_q,
                                    void* out_gate,
                                    void* out_k,
                                    void* out_v,
                                    void* out_r,
                                    uint32_t M);

void launch_fitq_split_inproj2_bf16(void* stream,
                                    const void* stacked_bf16, // [M, 3456] = gate(3072)|r(384)
                                    void* out_gate,
                                    void* out_r,
                                    uint32_t M);

// Exact FP32-accumulated BF16 projection for tiny exact layers (`sink_proj [24, 2304]` and `kv_taps [64, 2304]`).
// If `out_y1 != nullptr`, rows `[0..split_n)` go to `out_y0` and `[split_n..N)` go to `out_y1`.
void launch_fitq_small_bf16_proj(void* stream,
                                 const void* x_bf16,  // [M, K]
                                 const void* w_bf16,  // [N, K]
                                 void* out_y0_bf16,   // [M, split_n] (or [M, N] if out_y1 == nullptr)
                                 void* out_y1_bf16,   // optional [M, N - split_n]
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K,
                                 uint32_t split_n = 0u);

// One-time startup helper: unrotates FITQ `plain8` `lm_head` (`rot_in` <= 4096, `rot_out == 1`) into
// standard `QuantKind::FP8_PerRow` (`fp8_out [V, D]`, `scale_f32_out [V]`) for QAT DFlash2 binding.
void launch_fitq_plain8_unrotate_to_fp8(void* stream,
                                        const void* u8_in,
                                        const void* s_row_f16,
                                        const void* sign_in_u32,
                                        void* fp8_e4m3_out,
                                        void* scale_f32_out,
                                        uint32_t rows,
                                        uint32_t cols,
                                        uint32_t rot_in);

// Exact BF16 in-place SwiGLU (`gate[i] = bf16(silu(gate[i]) * up[i])`) for FITQ DFlash2 drafter MLP.
void launch_fitq_swiglu_bf16_inplace(void* stream,
                                     void* gate_inout_bf16,
                                     const void* up_bf16,
                                     uint64_t num_elems);

// [P17-W3] Fused BF16 SwiGLU + R_in + A8 quantize (0-bit-diff vs launch_fitq_swiglu_bf16_inplace -> launch_fitq_rotate_quant_a8).
void launch_fitq_swiglu_rot_quant_a8(void* stream,
                                     const void* gate_bf16,
                                     const void* up_bf16,
                                     const void* sign_in_u32,
                                     void* a8_out,
                                     void* amax_f32_out,
                                     void* suma_i32_out,
                                     uint32_t M,
                                     uint32_t K,
                                     uint32_t rot_in);

// EP=2 Direct PCIe Gen5 P2P Reduction Kernels (`dst += peer` BF16 for prefill; `bf16(src0 + src1)` FP32 for decode).
void launch_fitq_p2p_add_bf16_inplace(void* stream,
                                      void* dst_inout_bf16,
                                      const void* src_peer_bf16,
                                      uint64_t num_elems);

void launch_fitq_p2p_sum_f32_to_bf16(void* stream,
                                     const void* src0_f32,
                                     const void* src1_f32,
                                     void* dst_bf16,
                                     uint64_t num_elems);

// Zero-event PCIe Gen5 system-scope release/acquire signal & self-clearing local-VRAM spin-wait
// (paired single-device HipGraph capture/replay safe; ~2 us one-way latency!).
void launch_fitq_p2p_signal_slot(void* stream, void* peer_flags_u32, uint32_t slot);
void launch_fitq_p2p_wait_clear_slot(void* stream, void* local_flags_u32, uint32_t slot);

} // namespace magneto::kernels
