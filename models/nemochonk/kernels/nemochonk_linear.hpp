#pragma once

// models/nemochonk/kernels/nemochonk_linear.hpp -- NemoChonk trunk linear ops: load-time per-row FP8 E4M3FN weight
// quantization, FP8 -> BF16 dequant (prefill scratch for hipBLASLt), the grouped multi-segment decode GEMV
// (FP8 or BF16 weights, M <= 16) and the device greedy argmax over F32 logits rows.
//
// PURE C++20 (AGENTS.md rule 3): no HIP / ROCm header. Kernels live in nemochonk_linear.hip (NOT `*_wmma*`, so it
// compiles IEEE-strict: `-fno-fast-math -ffp-contract=off`).
//
// FP8 format: OCP E4M3FN (gfx1201 `v_cvt_pk_fp8_f32` / `v_cvt_pk_f32_fp8`, hipBLASLt `HIP_R_8F_E4M3`): 1 sign, 4 exponent
// (bias 7), 3 mantissa, no infinities, 0x7F / 0xFF = NaN, max finite 448. Weights are quantized per output row:
// scale[n] = amax_n / 448 (F32), q[n, k] = e4m3(clamp(w[n, k] * (448 / amax_n), +-448)) (RNE); amax_n == 0 -> scale 0,
// q = 0. Dequantized value = f32(q) * scale[n].
//
// Conventions: BF16 = raw uint16 bits (RNE on store, NaN -> quiet NaN); every launcher validates shapes / sizes /
// alignment and returns Status::Err(InvalidArgument) instead of aborting; zero-size work is a no-op returning Ok.
// HipGraph-safe (fixed grids from host-known shapes, no host reads of device data, no allocations).

#include "magneto/hip_ctx.hpp"

#include <cstdint>

namespace magneto::nemochonk {

// ---- Load-time quantization ------------------------------------------------------------------------------------
// w_bf16 [rows, cols] -> q_fp8 [rows, cols] U8 + scale_f32 [rows]. cols % 16 == 0; w 16 B, q 16 B, scale 4 B aligned.
Status launch_nc_fp8_quantize_rows(HipStream& stream, DeviceView w_bf16, DeviceView q_fp8, DeviceView scale_f32,
                                   uint32_t rows, uint32_t cols);

// out_bf16[r, c] = bf16_rne(f32(q[r, c]) * scale[r]). cols % 16 == 0; q / out 16 B aligned.
Status launch_nc_fp8_dequant_bf16(HipStream& stream, DeviceView q_fp8, DeviceView scale_f32, DeviceView out_bf16,
                                  uint32_t rows, uint32_t cols);

// ---- Grouped decode GEMV ------------------------------------------------------------------------------------------
// One launch computes up to kNcGemvMaxSegs independent products over M activation rows: out_s[m, n] =
// sum_k W_s[n, k] * x_s[m, k] (* scale_s[n] for FP8 weights), FP32 accumulate, stored BF16 (RNE) or F32 at
// out_s + m * ldc_s + n (so a segment can write a column slice of a wider row, e.g. q | k | v of a packed qkv). Each
// segment may bring its own activation x_s [M, K_s] (BF16, row stride K_s); otherwise it uses the launch's x / K.
// A row of K_s is owned by L lanes (L = 32 if K_s >= 1536, 16 if K_s >= 512, else 8; a function of K_s only) in 16-element
// chunks c = g, g + L, ... (fixed fmaf chain), then a fixed xor butterfly over the L lanes: the arithmetic of one output
// element depends neither on M nor on the grouping / tiling, so R = 1 and R = 16 rows are bit-identical.
inline constexpr uint32_t kNcGemvMaxRows = 16u;
inline constexpr uint32_t kNcGemvMaxSegs = 10u;

struct NcGemvSeg {
    DeviceView w;              // FP8 [N, K] U8 (fp8 = true) or BF16 [N, K]
    DeviceView scale;          // F32 [N] (FP8 only)
    DeviceView out;            // BF16 / F32; must hold (M - 1) * ldc + N elements
    uint32_t   n       = 0;
    uint32_t   ldc     = 0;    // 0 => n
    bool       fp8     = false;
    bool       out_f32 = false;
    DeviceView x;              // optional per-segment activation [M, k] (invalid => the launch x)
    uint32_t   k       = 0;    // per-segment K (0 => the launch K); % 16 == 0
};

// Requires 1 <= M <= 16, K % 16 == 0, 1 <= nseg <= kNcGemvMaxSegs; x / w 16 B aligned, out 2 B (BF16) / 4 B (F32).
// The launch x may be invalid when every segment brings its own.
Status launch_nc_gemv(HipStream& stream, DeviceView x_bf16, uint32_t M, uint32_t K, const NcGemvSeg* segs,
                      uint32_t nseg);

// ---- Residual adds (single-stream MTP layer) ------------------------------------------------------------------------
// out[i] = bf16_rne(f32(a[i]) + (f32(b[i]) + f32(c[i])))   (c invalid: out[i] = bf16_rne(f32(a[i]) + f32(b[i])))
// FP32, IEEE-strict, element-wise (out may alias a). uint4 path when n % 8 == 0 and every pointer is 16 B aligned.
Status launch_nc_add_bf16(HipStream& stream, DeviceView a_bf16, DeviceView b_bf16, DeviceView c_bf16,
                          DeviceView out_bf16, uint64_t n);

// ---- Device greedy argmax ---------------------------------------------------------------------------------------
// Per row r < rows of logits_f32 [rows, ld] (first `cols` entries): (id, value) of the maximum with NaN treated as -inf
// and the LOWEST index winning ties (an all -inf / NaN row returns id 0, value -inf). out_ids I32 [rows],
// out_vals F32 [rows]. One 512-thread block per row.
Status launch_nc_argmax_f32(HipStream& stream, DeviceView logits_f32, uint32_t rows, uint32_t cols, uint32_t ld,
                            DeviceView out_ids_i32, DeviceView out_vals_f32);

} // namespace magneto::nemochonk
