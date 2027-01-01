#pragma once

// apps/magneto_cli_parse.hpp — Strict pure-C++20 CLI numeric & flag parsers for `magneto-serve`.
//
// Guarantees:
//   - Unsigned integers (`parse_u32`, `parse_u64`) use `std::from_chars` (rejecting leading '-',
//     leading '+', leading/trailing whitespace, trailing garbage, and wraparound/overflow).
//   - Signed integers (`parse_i32`) use `std::from_chars` (rejecting whitespace & trailing garbage).
//   - GiB-to-bytes conversion (`parse_gb_to_bytes`) enforces `gb <= (UINT64_MAX >> 30)` before `<< 30`.
//   - Floats (`parse_f32`, `parse_spec_cut`) reject NaN, +/-Inf, whitespace, and trailing garbage.

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace magneto::cli {

inline constexpr uint64_t kMaxGiBForShift30 = std::numeric_limits<uint64_t>::max() >> 30; // 17179869183

inline bool is_ascii_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

inline bool parse_i32(std::string_view sv, int32_t* out) noexcept {
    if (out == nullptr || sv.empty()) return false;
    int32_t v = 0;
    const char* const first = sv.data();
    const char* const last  = first + sv.size();
    const auto [ptr, ec]    = std::from_chars(first, last, v, 10);
    if (ec != std::errc{} || ptr != last) return false;
    *out = v;
    return true;
}

inline bool parse_u32(std::string_view sv, uint32_t* out) noexcept {
    if (out == nullptr || sv.empty() || sv.front() == '-' || sv.front() == '+') return false;
    uint32_t v = 0;
    const char* const first = sv.data();
    const char* const last  = first + sv.size();
    const auto [ptr, ec]    = std::from_chars(first, last, v, 10);
    if (ec != std::errc{} || ptr != last) return false;
    *out = v;
    return true;
}

inline bool parse_u64(std::string_view sv, uint64_t* out) noexcept {
    if (out == nullptr || sv.empty() || sv.front() == '-' || sv.front() == '+') return false;
    uint64_t v = 0;
    const char* const first = sv.data();
    const char* const last  = first + sv.size();
    const auto [ptr, ec]    = std::from_chars(first, last, v, 10);
    if (ec != std::errc{} || ptr != last) return false;
    *out = v;
    return true;
}

// Parses a non-negative GiB count into bytes with strict `gb <= (UINT64_MAX >> 30)` overflow check.
inline bool parse_gb_to_bytes(std::string_view sv, uint64_t* out_bytes) noexcept {
    if (out_bytes == nullptr) return false;
    uint64_t gb = 0;
    if (!parse_u64(sv, &gb)) return false;
    if (gb > kMaxGiBForShift30) return false;
    *out_bytes = gb << 30;
    return true;
}

// Parses a strict finite float: rejects leading/trailing whitespace, trailing garbage, NaN, and +/-Inf.
inline bool parse_f32(std::string_view sv, float* out) {
    if (out == nullptr || sv.empty()) return false;
    if (is_ascii_space(sv.front()) || is_ascii_space(sv.back())) return false;
    // Reject hex floats (0x...) and embedded NUL bytes explicitly.
    for (char c : sv) {
        if (c == '\0') return false;
    }
    if (sv.size() >= 2u && sv[0] == '0' && (sv[1] == 'x' || sv[1] == 'X')) return false;
    if (sv.size() >= 3u && (sv[0] == '+' || sv[0] == '-') && sv[1] == '0' && (sv[2] == 'x' || sv[2] == 'X')) {
        return false;
    }
    std::string s(sv);
    errno     = 0;
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (end != s.c_str() + s.size() || errno == ERANGE || !std::isfinite(v)) return false;
    *out = v;
    return true;
}

// Parses `--spec-cut <adaptive|float in [0, 1]>`, explicitly rejecting NaN, +/-Inf, and out-of-range values.
inline bool parse_spec_cut(std::string_view sv, bool* adaptive_out, float* fixed_cut_out) {
    if (adaptive_out == nullptr || fixed_cut_out == nullptr) return false;
    if (sv == "adaptive") {
        *adaptive_out = true;
        return true;
    }
    float c = 0.0f;
    if (!parse_f32(sv, &c) || !std::isfinite(c) || c < 0.0f || c > 1.0f) return false;
    *adaptive_out  = false;
    *fixed_cut_out = c;
    return true;
}

inline bool parse_device_list(std::string_view sv,
                              std::vector<int32_t>* out,
                              std::string* err) {
    if (out == nullptr) return false;
    out->clear();
    if (sv.empty()) {
        if (err) *err = "device list must not be empty";
        return false;
    }
    std::unordered_set<int32_t> seen;
    size_t pos = 0;
    while (true) {
        const size_t comma = sv.find(',', pos);
        std::string_view tok = (comma == std::string_view::npos)
                                   ? sv.substr(pos)
                                   : sv.substr(pos, comma - pos);
        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) {
            tok.remove_prefix(1);
        }
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) {
            tok.remove_suffix(1);
        }
        int32_t dev = -1;
        if (tok.empty() || !parse_i32(tok, &dev) || dev < 0) {
            if (err) *err = "invalid device ID '" + std::string(tok) + "'";
            return false;
        }
        if (!seen.insert(dev).second) {
            if (err) *err = "duplicate device ID " + std::to_string(dev);
            return false;
        }
        out->push_back(dev);
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return !out->empty();
}

} // namespace magneto::cli
