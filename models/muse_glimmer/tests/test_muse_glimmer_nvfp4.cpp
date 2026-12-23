// models/muse_glimmer/tests/test_muse_glimmer_nvfp4.cpp — CPU tests of the NVFP4 reference codec: every E2M1 and E4M3
// code, nibble order, block/row indexing, rounding, and malformed inputs.

#include "muse_glimmer/nvfp4.hpp"

#include "check.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using namespace magneto;
using namespace magneto::muse_glimmer;

namespace {

constexpr uint8_t kE4m3One = 0x38;
static_assert(e4m3_to_f32(kE4m3One) == 1.0f);
static_assert(e4m3_to_f32(0x7E) == 448.0f);
static_assert(e4m3_to_f32(0x01) == 0x1p-9f);
static_assert(e4m3_to_f32(0x08) == 0x1p-6f);

void test_e2m1_codes() {
    // Magnitudes derived from the bit fields (1 sign, 2 exponent with bias 1, 1 mantissa), not from the LUT.
    for (uint32_t c = 0; c < 16; ++c) {
        const uint32_t e = (c >> 1) & 3u, m = c & 1u;
        const double   mag = e == 0 ? m * 0.5 : std::ldexp(1.0 + m * 0.5, int(e) - 1);
        const float    v   = e2m1_to_f32(uint8_t(c));
        CHECK(std::fabs(v) == float(mag));
        CHECK(std::signbit(v) == ((c & 8u) != 0)); // includes -0
    }
}

void test_e4m3_codes() {
    for (uint32_t c = 0; c < 256; ++c) {
        const float    v = e4m3_to_f32(uint8_t(c));
        const uint32_t e = (c >> 3) & 15u, m = c & 7u;
        if (e == 15 && m == 7) {
            CHECK(std::isnan(v) && e4m3_is_nan(uint8_t(c)));
            continue;
        }
        const double mag = e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, int(e) - 7);
        CHECK(!e4m3_is_nan(uint8_t(c)));
        CHECK(std::fabs(v) == float(mag));
        CHECK(std::signbit(v) == ((c & 0x80u) != 0));
    }
}

void test_layout() {
    // Low nibble = even column, high nibble = odd column. Byte j holds codes (2j, 2j + 1) => column k decodes code k.
    std::array<uint8_t, 8> w{};
    for (uint32_t j = 0; j < 8; ++j) w[j] = uint8_t((2 * j) | ((2 * j + 1) << 4));
    const std::array<uint8_t, 1> s{kE4m3One};
    std::array<float, 16>        out{};
    CHECK_OK(decode_nvfp4(w, s, 1.0f, 1, 16, out));
    for (uint32_t k = 0; k < 16; ++k) CHECK(out[k] == e2m1_to_f32(uint8_t(k)));

    // 2 rows x 32 columns, a distinct scale per block: scale index is [row, k / 16].
    constexpr uint64_t         kRows = 2, kCols = 32;
    const std::vector<uint8_t> ones(kRows * kCols / 2, 0x22); // code 2 = 1.0 in both nibbles
    const std::vector<uint8_t> scales{0x38, 0x40, 0x48, 0x50}; // 1, 2, 4, 8
    std::vector<float>         grid(kRows * kCols);
    CHECK_OK(decode_nvfp4(ones, scales, 0.25f, kRows, kCols, grid));
    for (uint64_t r = 0; r < kRows; ++r) {
        for (uint64_t k = 0; k < kCols; ++k) {
            CHECK(grid[r * kCols + k] == 0.25f * float(1u << (r * 2 + k / 16)));
        }
    }

    // A zero block scale is legal (all-zero block).
    const std::array<uint8_t, 1> zero{0x00};
    CHECK_OK(decode_nvfp4(w, zero, 1.0f, 1, 16, out));
    CHECK(std::all_of(out.begin(), out.end(), [](float v) { return v == 0.0f; }));

    CHECK_OK(decode_nvfp4({}, {}, 1.0f, 0, 16, {}));
}

void test_single_rounding() {
    // All (E2M1, finite E4M3) pairs with a non-dyadic tensor scale match the correctly rounded FP64 product.
    const float            ts = 0.0123456f;
    std::array<uint8_t, 8> w{};
    for (uint32_t j = 0; j < 8; ++j) w[j] = uint8_t((2 * j) | ((2 * j + 1) << 4));
    std::array<float, 16> out{};
    for (uint32_t c = 0; c < 256; ++c) {
        if (e4m3_is_nan(uint8_t(c))) continue;
        const std::array<uint8_t, 1> s{uint8_t(c)};
        CHECK_OK(decode_nvfp4(w, s, ts, 1, 16, out));
        for (uint32_t k = 0; k < 16; ++k) {
            const double exact = double(e2m1_to_f32(uint8_t(k))) * double(e4m3_to_f32(uint8_t(c))) * double(ts);
            CHECK(out[k] == float(exact));
        }
    }
}

void test_malformed() {
    const std::vector<uint8_t> w(16, 0x22), s(2, kE4m3One); // 1 row x 32 columns
    std::vector<float>         out(32, 7.0f);
    const auto                 decode = [&](const std::vector<uint8_t>& ww, const std::vector<uint8_t>& ss, float ts,
                            uint64_t rows, uint64_t k) { return decode_nvfp4(ww, ss, ts, rows, k, out); };
    constexpr auto kArg = ErrorCode::InvalidArgument, kFmt = ErrorCode::FormatError;

    CHECK_STATUS(decode(w, s, 1.0f, 1, 0), kArg, "multiple of 16");
    CHECK_STATUS(decode(w, s, 1.0f, 1, 24), kArg, "multiple of 16");
    CHECK_STATUS(decode(w, s, 1.0f, 1, 31), kArg, "multiple of 16");
    CHECK_STATUS(decode(w, s, 1.0f, 2, 32), kArg, "weight has 16 bytes, expected 32");
    CHECK_STATUS(decode(std::vector<uint8_t>(15), s, 1.0f, 1, 32), kArg, "weight has 15 bytes");
    CHECK_STATUS(decode(std::vector<uint8_t>(17), s, 1.0f, 1, 32), kArg, "weight has 17 bytes");
    CHECK_STATUS(decode(w, std::vector<uint8_t>(1, kE4m3One), 1.0f, 1, 32), kArg, "weight_scale has 1 bytes");
    CHECK_STATUS(decode(w, std::vector<uint8_t>(3, kE4m3One), 1.0f, 1, 32), kArg, "weight_scale has 3 bytes");
    CHECK_STATUS(decode(w, s, 1.0f, uint64_t(1) << 60, 32), kArg, "overflows");
    std::vector<float> small(31);
    CHECK_STATUS(decode_nvfp4(w, s, 1.0f, 1, 32, small), kArg, "output size");

    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    for (const float ts : {0.0f, -1.0f, inf, -inf, nan}) {
        CHECK_STATUS(decode(w, s, ts, 1, 32), kFmt, "weight_scale_2");
    }
    for (const uint8_t b : {uint8_t(0x7F), uint8_t(0xFF)}) {
        CHECK_STATUS(decode(w, {kE4m3One, b}, 1.0f, 1, 32), kFmt, "NaN weight_scale at row 0, block 1");
    }

    // No failure above may have written output.
    CHECK(std::all_of(out.begin(), out.end(), [](float v) { return v == 7.0f; }));
}

} // namespace

int main() {
    test_e2m1_codes();
    test_e4m3_codes();
    test_layout();
    test_single_rounding();
    test_malformed();
    return finish("test_muse_glimmer_nvfp4");
}
