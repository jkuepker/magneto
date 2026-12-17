#pragma once

// kernels/exl3_mul1_launchers.hpp — host launcher ABI for ExLlamaV3 `mul1` (cb == 2) EXL3 kernels (gfx1201).
//
// PURE C++20: ZERO `<hip/...>` headers. Streams / device pointers travel as `void*`.
//
//   W_eff[K, N] = diag(suh[K]) * (H128_K / sqrt(128)) * W_trellis[K, N] * (H128_N / sqrt(128)) * diag(svh[N])
//   with K % 128 == 0, N % 128 == 0, K_BITS in {4, 5, 6, 8} (MoE experts: {4, 5, 6}).
//
//   mul1 decode (codebook == 2u) of a 16-bit trellis state w16 -> FP16:
//     p        = (w16 & 0xFFFF) * 0x83DCD12D;
//     byte_sum = sum of the 4 bytes of p;
//     val      = fma_f16(half_bits(0x6400 + byte_sum), half_bits(0x1eee), half_bits(0xc931));
//
//   mul24 / EXL3-INT8 decode (codebook == 3u):
//     p        = ((w16 & 0xFFFFFF) * 0x00DCD12D) mod 2^32;     // v_mul_u32_u24
//     q_u8     = ((byte_sum(p) + 3) >> 2) & 0xFF;  q_i8 = q_u8 - 128;
//     val      = half(0.027069091796875 * q_i8)                 // FP16 fallback; INT8 paths consume q_i8 directly
//
//   Trellis tile layout: [K/16, N/16, 16 * k_bits] int16 == 8 * k_bits uint32 words per 16x16 tile.
//
// Implemented in:
//   exl3_mul1_simt.hip  (IEEE-strict, rows_exact):  verify, converts, had128, gemv_mr, reconstruct_f16, MoE SIMT
//   exl3_mul1_wmma.hip  (fast-math, FP16 WMMA):     reconstruct_had_f16, grouped MoE WMMA forward

#include <cstdint>

namespace magneto {
namespace kernels {

// Trellis codebook ids (`Exl3LinearView::codebook` / `Exl3MoeGroupView::codebook`).
//   2u : EXL3 `mul1`  (0x83DCD12D) -> FP16 decode (legacy `4.36bpw-v3` checkpoints).
//   3u : EXL3-INT8 `mul24` (0x00DCD12D): q_u8 = ((byte_sum(w16 * 0x00DCD12D) + 3) >> 2) & 0xFF, q_i8 = q_u8 - 128,
//        W_trellis(w16) = 0.027069091796875 * q_i8 (`kMul24Alpha`, exact in FP32; FP16 fallback = half(alpha * q_i8)).
constexpr uint8_t kExl3CodebookMul1  = 2u;
constexpr uint8_t kExl3CodebookMul24 = 3u;

struct Exl3LinearView {
    const void* trellis_i16 = nullptr; // [K/16, N/16, 16 * k_bits] int16_t
    const void* suh_f16     = nullptr; // [K] __half
    const void* svh_f16     = nullptr; // [N] __half
    uint32_t    K           = 0;
    uint32_t    N           = 0;
    uint32_t    k_bits      = 0;       // 4, 5, 6, or 8
    uint8_t     codebook    = 2u;      // 2u = mul1 (0x83DCD12D), 3u = EXL3-INT8 mul24 (0x00DCD12D)
};

struct Exl3MoeGroupView {
    const void* trellis_i16 = nullptr; // [E, K/16, N/16, 16 * k_bits] int16_t
    const void* suh_f16     = nullptr; // [E, K] __half (per-expert)
    const void* svh_f16     = nullptr; // [E, N] __half (per-expert)
    uint32_t    E           = 0;
    uint32_t    K           = 0;
    uint32_t    N           = 0;
    uint32_t    k_bits      = 0;       // 4, 5, 6, or 8 (SIMT/WMMA MoE here: 4, 5, 6; mixed gate/up bits only {4, 5})
    uint8_t     codebook    = 2u;      // 2u = mul1 (0x83DCD12D), 3u = EXL3-INT8 mul24 (0x00DCD12D)
};

// ---------------------------------------------------------------------------------------------------------------
// exl3_mul1_simt.hip (IEEE-strict)
// ---------------------------------------------------------------------------------------------------------------

// Decodes all 65,536 trellis states with the fast-path decoder into FP16 (`out_f16_65536` = 128 KiB).
// `codebook` 2u = mul1, 3u = mul24 (FP16 = half(0.027069091796875 * q_i8)); other values are a no-op.
void launch_exl3_mul1_decode_verify(void* stream, void* out_f16_65536, uint8_t codebook = 2u);

void launch_exl3_bf16_to_f16(void* stream, const void* in_bf16, void* out_f16, uint64_t num_elems);
void launch_exl3_f16_to_bf16(void* stream, const void* in_f16, void* out_bf16, uint64_t num_elems);

// out[r, :] = H128(in[r, :] * suh) / sqrt(128)   (block-128 along K)
void launch_exl3_had128_bf16_to_f16(void* stream, const void* in_bf16, const void* suh_f16, void* out_f16,
                                    uint32_t rows, uint32_t K);
// out[r, :] = H128(in[r, :]) / sqrt(128) * svh   (block-128 along N); out is F32 or BF16 (RNE).
void launch_exl3_had128_out_f16(void* stream, const void* in_f16, const void* svh_f16, void* out_ptr,
                                uint32_t rows, uint32_t N, bool out_is_f32);
// In-place F32 epilogue for RECON_MODE=1: inout[r, :] = (H128(inout[r, :]) / sqrt(128)) * svh (block-128 along N).
void launch_exl3_had128_out_f32_inplace(void* stream, void* inout_f32, const void* svh_f16, uint32_t rows,
                                        uint32_t N);

// Full EXL3 linear for M rows (rows_exact: M=1 == every row of M=2..16, 0-bit-diff).
// `x_rot_scratch_f16` needs M * K halves. `splitk_f32_scratch` is optional F32 scratch (size from
// `exl3_gemv_splitk_ws_bytes(max_m, max_n)`) enabling deterministic split-K when N <= 4096.
// Output F32 or BF16 (RNE) [M, N].
uint64_t exl3_gemv_splitk_ws_bytes(uint32_t max_m, uint32_t max_n) noexcept;
void launch_exl3_gemv_mr(void* stream, const void* x_bf16, const Exl3LinearView& w, void* y_out, uint32_t M,
                         bool out_is_f32, void* x_rot_scratch_f16, void* splitk_f32_scratch = nullptr);

// Plain trellis decode (no Hadamard / suh / svh) into row-major [K, n_count] FP16 for columns
// [n_begin, n_begin + n_count) (both multiples of 16).
void launch_exl3_reconstruct_f16(void* stream, const Exl3LinearView& w, void* out_f16_kn, uint32_t n_begin,
                                 uint32_t n_count);

// MoE SIMT (decode / verify). rows_exact: every token's result is independent of M. N == K for the MoE (hidden).
uint64_t exl3_moe_simt_ws_bytes(uint32_t max_m, uint32_t topk, uint32_t K, uint32_t I,
                                uint32_t E = 256u) noexcept;
void launch_exl3_moe_simt_w13(void* stream, const void* x_bf16, const void* expert_ids_i32,
                              const Exl3MoeGroupView& gate_w, const Exl3MoeGroupView& up_w,
                              const void* down_suh_f16, void* mid_rot_f16, void* ws, uint32_t M, uint32_t topk);
void launch_exl3_moe_simt_w2(void* stream, const void* mid_rot_f16, const void* expert_ids_i32,
                             const void* expert_wts_f32, const Exl3MoeGroupView& down_w, void* y_out, void* ws,
                             uint32_t M, uint32_t topk, bool out_is_f32);

// ---------------------------------------------------------------------------------------------------------------
// exl3_mul1_wmma.hip (fast-math, FP16 WMMA)
// ---------------------------------------------------------------------------------------------------------------

// Folds suh[K] + H128_K + trellis + H128_N + svh[N] into row-major FP16 W_eff[K, n_count]; columns
// [n_begin, n_begin + n_count) with n_begin, n_count multiples of 128.
void launch_exl3_reconstruct_had_f16(void* stream, const Exl3LinearView& w, void* out_f16_kn, uint32_t n_begin,
                                     uint32_t n_count);
// Folds trellis + H128_N + svh[N] (WITHOUT suh[K] / H128_K) into row-major FP16 W_rot[K, n_count]; columns
// [n_begin, n_begin + n_count) with n_begin, n_count multiples of 128.
void launch_exl3_reconstruct_rot_f16(void* stream, const Exl3LinearView& w, void* out_f16_kn, uint32_t n_begin,
                                     uint32_t n_count);
// Fast coalesced plain trellis decode (no Hadamard / suh / svh) -> row-major [K, n_count] FP16 for
// [n_begin, n_begin + n_count) (both multiples of 16).
void launch_exl3_reconstruct_f16_fast(void* stream, const Exl3LinearView& w, void* out_f16_kn, uint32_t n_begin,
                                      uint32_t n_count);
// FP8 dense prefill helpers (RDNA 4 v_wmma_f32_16x16x16_fp8_fp8 via hipBLASLt):
// - had_quant_fp8: BF16 [M, K] -> optional suh Hadamard + per-row dynamic FP8 E4M3 [M, K] + F32 row scales [M].
// - reconstruct_fp8_tn: plain EXL3 trellis -> row-major [n_count, K] FP8 E4M3 (trans_b=true B=[N,K]).
// - had128_out_f32_scaled_inplace: row-wise scale by a_scale[M] then svh + WHT-128 in-place on [M, N] F32.
// - had128_out_bf16_inplace: svh + WHT-128 in-place on [M, N] BF16 (when hipBLASLt already applied a_scale).
void launch_exl3_had_quant_fp8(void* stream, const void* x_bf16, const void* suh_f16, void* out_fp8, void* out_scale_f32,
                               uint32_t M, uint32_t K, bool apply_had);
void launch_exl3_reconstruct_fp8_tn(void* stream, const Exl3LinearView& w, void* out_fp8_nk, uint32_t n_begin,
                                      uint32_t n_count, void* w_scale_f32);
// ^ per-column scaled: FP8 = W / w_scale[n], w_scale[n] = amax_k|W| / 448 (1 if 0). `w_scale_f32` is required and
//   holds 2 * n_count floats: [0, n_count) = w_scale out, [n_count, 2 n_count) = amax staging scratch.
// had128_out_f32_scaled_inplace: optional `w_scale_f32[N]` is applied per column BEFORE the Hadamard.
void launch_exl3_had128_out_f32_scaled_inplace(void* stream, void* c_f32, const void* a_scale_f32, const void* svh_f16,
                                               uint32_t M, uint32_t N, const void* w_scale_f32 = nullptr,
                                               uint32_t ldc = 0u);
void launch_exl3_had128_out_bf16_inplace(void* stream, void* c_bf16, const void* svh_f16, uint32_t M, uint32_t N);
// Fused on-the-fly FP16-WMMA dense projection for !rows_exact, M in [1, 64] (zero weight reconstruct HBM).
// `x_rot_scratch_f16` needs M * K halves. Output F32 or BF16 (RNE) [M, N].
void launch_exl3_gemm_bm16(void* stream, const void* x_bf16, const Exl3LinearView& w, void* y_out, uint32_t M,
                           bool out_is_f32, void* x_rot_scratch_f16);

uint64_t exl3_moe_wmma_ws_bytes(uint32_t max_m, uint32_t topk, uint32_t E, uint32_t K, uint32_t I,
                                uint32_t N, bool atomic_w2 = false) noexcept;
void launch_exl3_moe_wmma_forward(void* stream, const void* x_bf16, const void* expert_ids_i32,
                                  const void* expert_wts_f32, const Exl3MoeGroupView& gate_w,
                                  const Exl3MoeGroupView& up_w, const Exl3MoeGroupView& down_w, void* y_out,
                                  void* ws, uint32_t M, uint32_t topk, bool out_is_f32,
                                  bool atomic_w2 = false);

} // namespace kernels
} // namespace magneto
