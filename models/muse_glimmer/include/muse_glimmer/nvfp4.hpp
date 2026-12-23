#pragma once

// models/muse_glimmer/include/muse_glimmer/nvfp4.hpp — CPU reference codec for ModelOpt NVFP4 (contract section 2).
//
//   weight          U8      [N, K/2]   two E2M1 nibbles per byte: low = even column, high = odd column
//   weight_scale    F8_E4M3 [N, K/16]  one scale per 16 consecutive columns
//   weight_scale_2  F32     [] or [1]  tensor scale
//
//   w[n, k] = e2m1(nibble) * e4m3(weight_scale[n, k / 16]) * weight_scale_2
//
// `weight_scale_2` is a DIRECT multiplier. The shared GPU kernels (`nv_global_scale` in core/kernels/common.cuh) take
// an `amax` and divide it by 2688, so `weight_scale_2` must not be passed to them as `amax` with the default denom.

#include "magneto/types.hpp"

#include <bit>
#include <cstdint>
#include <span>

namespace magneto::muse_glimmer {

inline constexpr uint32_t kNvfp4Group = 16;

constexpr float e2m1_to_f32(uint8_t nibble) noexcept {
    constexpr float kLut[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return kLut[nibble & 0xFu];
}

// OCP E4M3FN: no infinities; S.1111.111 is NaN; subnormals are m * 2^-9.
constexpr bool  e4m3_is_nan(uint8_t b) noexcept { return (b & 0x7Fu) == 0x7Fu; }
constexpr float e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t sign = uint32_t(b & 0x80u) << 24, e = (b >> 3) & 0xFu, m = b & 7u;
    if (e4m3_is_nan(b)) return std::bit_cast<float>(sign | 0x7FC00000u);
    if (e == 0) {
        const float mag = float(m) * 0x1p-9f;
        return sign != 0 ? -mag : mag;
    }
    return std::bit_cast<float>(sign | ((e + 120u) << 23) | (m << 20));
}

constexpr uint64_t nvfp4_weight_cols(uint64_t k) noexcept { return k / 2; }
constexpr uint64_t nvfp4_scale_cols(uint64_t k) noexcept { return k / kNvfp4Group; }

// Decodes `rows` packed rows of `k` logical columns. Errors (nothing is written): k not a non-zero multiple of 16,
// any span whose size does not match exactly, tensor scale not finite and > 0, or a NaN block scale.
Status decode_nvfp4(std::span<const uint8_t> weight, std::span<const uint8_t> block_scale, float tensor_scale,
                    uint64_t rows, uint64_t k, std::span<float> out);

} // namespace magneto::muse_glimmer
