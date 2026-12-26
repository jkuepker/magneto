#pragma once

// models/nemochonk/kernels/nemochonk_trunk_wmma.hpp -- [NC-W5] NemoChonk trunk prefill GEMM on native FP8 WMMA
// (`v_wmma_f32_16x16x16_fp8_fp8`, gfx1201):
//
//   out[m, n] = bf16_rne( (sum_k f32(x[m, k]) * f32(w[n, k])) * x_scale[m] * w_scale[n] )
//
// x / w are OCP E4M3FN bytes, FP32 accumulation, K steps in fixed ascending order in ONE block per output element
// (no Split-K, no atomics): repeated launches of the same binary on the same inputs are bit-identical.
//
// PURE C++20 (AGENTS.md rule 3): no HIP / ROCm header. Kernels live in nemochonk_trunk_wmma.hip (`*_wmma*`: fast-math
// TU).
//
// Inputs are produced by `launch_nc_fp8_quantize_rows` (nemochonk_linear.hpp, included below; reused, not duplicated):
// activations BF16 [M, K] -> x_fp8 [M, K] + x_scale [M]; weights BF16 [N, K] -> w_fp8 [N, K] + w_scale [N] (load time).
// Rows are tightly packed (row stride K bytes).

#include "magneto/hip_ctx.hpp"
#include "nemochonk_linear.hpp"

#include <cstdint>

namespace magneto::nemochonk {

// ---- Block geometry (fixed) -----------------------------------------------------------------------------------------
// One block: kNcTrunkFp8BlockM activation rows x kNcTrunkFp8BlockN output columns, 8 waves, K staged in slices of
// kNcTrunkFp8BlockK through double-buffered LDS.
inline constexpr uint32_t kNcTrunkFp8BlockM = 64u;
inline constexpr uint32_t kNcTrunkFp8BlockN = 128u;
inline constexpr uint32_t kNcTrunkFp8BlockK = 64u;

// M >= 1 is arbitrary (rows beyond M are masked); N % 16 == 0; K % 32 == 0.
constexpr bool nc_trunk_fp8_wmma_supported(uint32_t M, uint32_t N, uint32_t K) noexcept {
    return M != 0u && N != 0u && K != 0u && N % 16u == 0u && K % 32u == 0u;
}

// ---- Launcher -------------------------------------------------------------------------------------------------------
// x_fp8 U8 [M, K] (16 B aligned), x_scale F32 [M] (4 B), w_fp8 U8 [N, K] (16 B), w_scale F32 [N] (4 B),
// out BF16 [M, N] (16 B). M == 0, N == 0 or K == 0: no-op returning Ok. Bad shapes / sizes / alignment:
// Status::Err(InvalidArgument). HipGraph-safe (grid from host-known shapes, no host reads, no allocations, no
// workspace). Does NOT consult the knob below: the caller decides whether to take this path.
Status launch_nc_trunk_fp8_wmma(HipStream& stream, DeviceView x_fp8, DeviceView x_scale_f32, DeviceView w_fp8,
                                DeviceView w_scale_f32, DeviceView out_bf16, uint32_t M, uint32_t N, uint32_t K);

// ---- Knob -----------------------------------------------------------------------------------------------------------
// MAGNETO_NC_TRUNK_FP8_W5 (default on; "0" disables). Read once per process.
bool nc_trunk_fp8_w5_enabled() noexcept;
// Test hook: -1 = follow the environment, 0 = force off, any other positive value = force on.
void nc_set_trunk_fp8_w5_override_for_test(int mode) noexcept;

} // namespace magneto::nemochonk
