// models/muse_glimmer/src/nvfp4.cpp — CPU reference NVFP4 decoder.

#include "muse_glimmer/nvfp4.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>

namespace magneto::muse_glimmer {

Status decode_nvfp4(std::span<const uint8_t> weight, std::span<const uint8_t> block_scale, float tensor_scale,
                    uint64_t rows, uint64_t k, std::span<float> out) {
    const auto err = [](ErrorCode c, const std::string& m) { return Status::Err(c, "nvfp4: " + m); };
    if (k == 0 || k % kNvfp4Group != 0) {
        return err(ErrorCode::InvalidArgument, "K=" + std::to_string(k) + " is not a non-zero multiple of 16");
    }
    if (rows > std::numeric_limits<uint64_t>::max() / k) return err(ErrorCode::InvalidArgument, "rows * K overflows");
    if (weight.size() != rows * nvfp4_weight_cols(k)) {
        return err(ErrorCode::InvalidArgument, "weight has " + std::to_string(weight.size()) + " bytes, expected " +
                                                   std::to_string(rows * nvfp4_weight_cols(k)));
    }
    if (block_scale.size() != rows * nvfp4_scale_cols(k)) {
        return err(ErrorCode::InvalidArgument, "weight_scale has " + std::to_string(block_scale.size()) +
                                                   " bytes, expected " + std::to_string(rows * nvfp4_scale_cols(k)));
    }
    if (out.size() != rows * k) return err(ErrorCode::InvalidArgument, "output size is not rows * K");
    if (!std::isfinite(tensor_scale) || !(tensor_scale > 0.0f)) {
        return err(ErrorCode::FormatError, "weight_scale_2 must be finite and > 0");
    }
    for (size_t g = 0; g < block_scale.size(); ++g) {
        if (e4m3_is_nan(block_scale[g])) {
            return err(ErrorCode::FormatError, "NaN weight_scale at row " + std::to_string(g / nvfp4_scale_cols(k)) +
                                                   ", block " + std::to_string(g % nvfp4_scale_cols(k)));
        }
    }

    constexpr size_t kBytesPerGroup = kNvfp4Group / 2;
    for (size_t g = 0; g < block_scale.size(); ++g) {
        const float s = e4m3_to_f32(block_scale[g]);
        for (size_t j = 0; j < kBytesPerGroup; ++j) {
            const size_t  i = g * kBytesPerGroup + j;
            const uint8_t b = weight[i];
            // e2m1 * e4m3 is exact in FP32, so only the last multiply rounds.
            out[2 * i]     = e2m1_to_f32(b & 0xFu) * s * tensor_scale;
            out[2 * i + 1] = e2m1_to_f32(uint8_t(b >> 4)) * s * tensor_scale;
        }
    }
    return Status::Ok();
}

} // namespace magneto::muse_glimmer
