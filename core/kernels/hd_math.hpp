#pragma once

// kernels/hd_math.hpp — scalar math shared bit-for-bit by `.hip` kernels and CPU property tests.
// Pure C++20 (no HIP headers); functions become __host__ __device__ under hipcc.

#include <cmath>
#include <cstdint>
#include <math.h>

#if defined(__HIPCC__)
#define MAGNETO_HD __host__ __device__ inline
#else
#define MAGNETO_HD inline
#endif

namespace magneto::hd {

// ----------------------------------------------------------------------------
// Quantized KV store: a stored FP16 block scale must always be finite, otherwise
// dequantization evaluates `0 * +Inf = NaN` and poisons the page.
// ----------------------------------------------------------------------------
inline constexpr float kFp16Max = 65504.0f;
inline constexpr float kF32Max  = 3.40282346638528859812e38f;

MAGNETO_HD bool finite_f32(float x) noexcept {
    return (__builtin_bit_cast(uint32_t, x) & 0x7F800000u) != 0x7F800000u;
}

// NaN -> 0, +-Inf -> +-FLT_MAX, finite values unchanged.
MAGNETO_HD float kv_sanitize_lane(float x) noexcept {
    if (finite_f32(x)) return x;
    if (x != x) return 0.0f;
    return x > 0.0f ? kF32Max : -kF32Max;
}

MAGNETO_HD float kv_block_scale(float amax, float denom) noexcept {
    if (!finite_f32(amax)) return kFp16Max;
    const float s = amax / denom;
    return s < kFp16Max ? s : kFp16Max;
}

// ----------------------------------------------------------------------------
// Sampler temperature: anything below 1e-5 (including subnormals, negatives, NaN)
// is greedy; huge / +Inf temperatures are capped so 1/T stays positive.
// ----------------------------------------------------------------------------
inline constexpr float kMinSamplingTemperature = 1.0e-5f;
inline constexpr float kMaxSamplingTemperature = 1.0e6f;

MAGNETO_HD bool samp_is_sampled(float t) noexcept { return t >= kMinSamplingTemperature; }

MAGNETO_HD float samp_temperature(float t) noexcept {
    if (!samp_is_sampled(t)) return 0.0f;
    return t < kMaxSamplingTemperature ? t : kMaxSamplingTemperature;
}

// ----------------------------------------------------------------------------
// Sampler filters: canonical order `top_k -> top_p (mass before min_p) -> min_p`.
// Thresholds are found by a 32-step bit descent over a monotone integer key, which
// is exact to 1 ULP for any logit range (`+0` and `-0` share a key).
// ----------------------------------------------------------------------------
MAGNETO_HD uint32_t samp_order_key(float v) noexcept {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

MAGNETO_HD float samp_value_of_key(uint32_t key) noexcept {
    const uint32_t u = (key & 0x80000000u) != 0u ? (key & 0x7FFFFFFFu) : ~key;
    return __builtin_bit_cast(float, u);
}

// Softmax weight relative to the row maximum in 2^-40 fixed point, so nucleus masses
// are exact integer sums, independent of reduction order.
inline constexpr float kSampWeightOne = 1099511627776.0f; // 2^40

MAGNETO_HD float samp_rel_weight(float v, float vmax, float inv_temp) noexcept {
    return v == vmax ? 1.0f : ::expf((v - vmax) * inv_temp);
}

MAGNETO_HD uint64_t samp_fixed_weight(float v, float vmax, float inv_temp) noexcept {
    return static_cast<uint64_t>(samp_rel_weight(v, vmax, inv_temp) * kSampWeightOne);
}

// Smallest fixed-point mass that satisfies `mass >= top_p * z`; at least 1 so the
// argmax always survives (`top_p == 0` keeps exactly one token).
MAGNETO_HD uint64_t samp_top_p_target(float top_p, uint64_t z) noexcept {
    const double t = ::ceil(static_cast<double>(top_p) * static_cast<double>(z));
    return t >= 1.0 ? static_cast<uint64_t>(t) : 1u;
}

// How many (equal-weight) tokens at the threshold value are needed to reach `remaining`.
MAGNETO_HD uint32_t samp_tie_take(uint64_t remaining, uint64_t weight) noexcept {
    if (weight == 0u) return 1u;
    return static_cast<uint32_t>((remaining + weight - 1u) / weight);
}

// `min_p > 1` is clamped to 1, which keeps the maximum (and its ties).
MAGNETO_HD bool samp_min_p_keeps(float v, float vmax, float inv_temp, float min_p) noexcept {
    if (v == vmax) return true;
    if (min_p >= 1.0f) return false;
    return samp_rel_weight(v, vmax, inv_temp) >= min_p;
}

} // namespace magneto::hd

#undef MAGNETO_HD
