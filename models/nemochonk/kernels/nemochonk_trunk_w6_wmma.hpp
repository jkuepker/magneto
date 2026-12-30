#pragma once

// models/nemochonk/kernels/nemochonk_trunk_w6_wmma.hpp -- [NC-W6] NemoChonk prefill WMMA squeeze:
//   (A) trunk GEMM on native FP8 WMMA (`v_wmma_f32_16x16x16_fp8_fp8`, gfx1201), kernels in
//       nemochonk_trunk_w6_wmma.hip:
//
//         out[m, n] = bf16_rne( (sum_k f32(x[m, k]) * f32(w[n, k])) * x_scale[m] * w_scale[n] )
//
//       x / w are OCP E4M3FN bytes, FP32 accumulation, K steps in fixed ascending order in ONE block per output element
//       (no Split-K, no atomics): repeated launches of the same binary on the same inputs are bit-identical.
//   (B) the knob of the W6 grouped MoE FP8 stage kernel (nemochonk_moe_wmma.hip). It lives here so that no shared
//       header changes.
//
// PURE C++20 (AGENTS.md rule 3): no HIP / ROCm header.
//
// Inputs of (A) are produced by `launch_nc_fp8_quantize_rows` (nemochonk_linear.hpp): activations BF16 [M, K] ->
// x_fp8 [M, K] + x_scale [M]; weights BF16 [N, K] -> w_fp8 [N, K] + w_scale [N]. Rows are tightly packed.

#include "magneto/hip_ctx.hpp"

#include <cstdint>

namespace magneto::nemochonk {

// ---- (A) Trunk GEMM: block geometry (fixed) -------------------------------------------------------------------------
// One block: BlockM activation rows x BlockN output columns, 8 waves, K staged in slices of BlockK through
// double-buffered LDS (64 B rows, 24 KiB). Blocks are dispatched in SuperM x SuperN super-tiles (m fastest) so that
// consecutively dispatched blocks share weight and activation lines in L2 / Infinity Cache.
inline constexpr uint32_t kNcTrunkFp8W6BlockM = 64u;
inline constexpr uint32_t kNcTrunkFp8W6BlockN = 128u;
inline constexpr uint32_t kNcTrunkFp8W6BlockK = 64u;
inline constexpr uint32_t kNcTrunkFp8W6SuperM = 4u;
inline constexpr uint32_t kNcTrunkFp8W6SuperN = 4u;

// M >= 1 is arbitrary (rows beyond M are masked); N % 16 == 0; K % 32 == 0.
constexpr bool nc_trunk_fp8_wmma_w6_supported(uint32_t M, uint32_t N, uint32_t K) noexcept {
    return M != 0u && N != 0u && K != 0u && N % 16u == 0u && K % 32u == 0u;
}

// x_fp8 U8 [M, K] (16 B aligned), x_scale F32 [M] (4 B), w_fp8 U8 [N, K] (16 B), w_scale F32 [N] (4 B),
// out BF16 [M, N] (16 B). M == 0, N == 0 or K == 0: no-op returning Ok. Bad shapes / sizes / alignment:
// Status::Err(InvalidArgument). HipGraph-safe (grid from host-known shapes, no host reads, no allocations, no
// workspace). Does NOT consult the knob below: the caller decides whether to take this path.
Status launch_nc_trunk_fp8_wmma_w6(HipStream& stream, DeviceView x_fp8, DeviceView x_scale_f32, DeviceView w_fp8,
                                   DeviceView w_scale_f32, DeviceView out_bf16, uint32_t M, uint32_t N, uint32_t K);

// MAGNETO_NC_TRUNK_FP8_W6 (default on; "0" disables). Read once per process.
bool nc_trunk_fp8_w6_enabled() noexcept;
// Test hook: -1 = follow the environment, 0 = force off, any other positive value = force on.
void nc_set_trunk_fp8_w6_override_for_test(int mode) noexcept;

// [NC-W10] BM=128 x BN=128 x BK=64 double-buffered 32 KiB LDS FP8 WMMA trunk kernel (0-bit identical to W6; 2x fewer
// W passes, 0.75 LDS loads/WMMA vs 1.00, 2 WGs/CU). Default ON; MAGNETO_NO_NC_W10_TRUNK_OPT=1 disables.
bool nc_w10_trunk_opt_enabled() noexcept;
void nc_set_w10_trunk_opt_override_for_test(int mode) noexcept;

// ---- (B) Grouped MoE FP8 stage kernel (launch_mxfp4_moe_forward_grouped_fp8) ----------------------------------------
// W6 = 16-wave blocks of 256 output columns (each activation slice is quantized and staged once per 256 columns
// instead of once per 128). Outputs are bit-identical to the W4 kernel; same workspace. A stage whose output width is
// not a multiple of 256 runs the W4 kernel.
// MAGNETO_NC_MOE_FP8_W6 (default on; "0" selects W4). Read once per process.
bool nc_moe_fp8_w6_enabled() noexcept;
// Test hook: -1 = follow the environment, 0 = force off, any other positive value = force on.
void nc_set_moe_fp8_w6_override_for_test(int mode) noexcept;

} // namespace magneto::nemochonk
