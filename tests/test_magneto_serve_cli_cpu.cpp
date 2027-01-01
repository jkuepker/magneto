// tests/test_magneto_serve_cli_cpu.cpp — Round 5 targeted regression + deterministic-seed
// randomized property tests for `magneto-serve` / `magneto-bench` CLI numeric & float parsers (`apps/magneto_cli_parse.hpp`).

#include "../apps/magneto_cli_parse.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace magneto::cli;

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

void test_targeted_cli_regressions() {
    // 1. Unsigned integer parsers reject negative wraparound, whitespace, '+' prefix, trailing garbage, overflow.
    {
        uint32_t u32 = 123u;
        uint64_t u64 = 456u;
        for (const char* bad : {"", "-1", " -1", "-0", "+1", " 8080", "8080 ", "8080xyz", "abc",
                                "4294967296", "99999999999999999999"}) {
            CHECK(!parse_u32(bad, &u32));
        }
        for (const char* bad : {"", "-1", " -1", "-0", "+1", " 64", "64 ", "64gb", "abc",
                                "18446744073709551616", "99999999999999999999999"}) {
            CHECK(!parse_u64(bad, &u64));
        }
        CHECK(parse_u32("0", &u32) && u32 == 0u);
        CHECK(parse_u32("8080", &u32) && u32 == 8080u);
        CHECK(parse_u32("4294967295", &u32) && u32 == UINT32_MAX);
        CHECK(parse_u64("0", &u64) && u64 == 0u);
        CHECK(parse_u64("18446744073709551615", &u64) && u64 == UINT64_MAX);
    }

    // 2. Signed integer parser rejects whitespace, trailing garbage, overflow.
    {
        int32_t i32 = 0;
        for (const char* bad : {"", " 0", "0 ", "0x10", "12abc", "2147483648", "-2147483649"}) {
            CHECK(!parse_i32(bad, &i32));
        }
        CHECK(parse_i32("0", &i32) && i32 == 0);
        CHECK(parse_i32("-1", &i32) && i32 == -1);
        CHECK(parse_i32("2147483647", &i32) && i32 == INT32_MAX);
        CHECK(parse_i32("-2147483648", &i32) && i32 == INT32_MIN);
    }

    // 3. `<< 30` overflow guard on GiB-to-bytes (`--ram-cache-gb`, `--ssd-cache-gb`).
    {
        uint64_t bytes = 0;
        // Exact max allowed: UINT64_MAX >> 30 == 17179869183
        CHECK(kMaxGiBForShift30 == 17179869183ULL);
        CHECK(parse_gb_to_bytes("0", &bytes) && bytes == 0u);
        CHECK(parse_gb_to_bytes("64", &bytes) && bytes == (64ULL << 30));
        CHECK(parse_gb_to_bytes("17179869183", &bytes) && bytes == (17179869183ULL << 30));
        // Overflow boundary: 17179869184 == (1ULL << 34), which previously wrapped `<< 30` to 0!
        CHECK(!parse_gb_to_bytes("17179869184", &bytes));
        CHECK(!parse_gb_to_bytes("18446744073709551615", &bytes));
        CHECK(!parse_gb_to_bytes("-1", &bytes));
        CHECK(!parse_gb_to_bytes(" -1", &bytes));
        CHECK(!parse_gb_to_bytes("8gib", &bytes));
    }

    // 4. `--spec-cut` and `parse_f32` reject NaN, +/-Inf, whitespace, trailing garbage, out-of-range.
    {
        bool  adaptive = false;
        float cut      = -1.0f;
        CHECK(parse_spec_cut("adaptive", &adaptive, &cut) && adaptive);
        CHECK(parse_spec_cut("0", &adaptive, &cut) && !adaptive && cut == 0.0f);
        CHECK(parse_spec_cut("0.0", &adaptive, &cut) && !adaptive && cut == 0.0f);
        CHECK(parse_spec_cut("0.35", &adaptive, &cut) && !adaptive && std::fabs(cut - 0.35f) < 1e-6f);
        CHECK(parse_spec_cut("1", &adaptive, &cut) && !adaptive && cut == 1.0f);
        CHECK(parse_spec_cut("1.0", &adaptive, &cut) && !adaptive && cut == 1.0f);

        for (const char* bad : {"", "nan", "NaN", "NAN", "-nan", "+nan", "nan(1)",
                                "inf", "Inf", "INF", "-inf", "+inf", "infinity", "-infinity",
                                "-0.001", "1.001", " 0.5", "0.5 ", "0.5xyz", "0x1p-1", "1e999"}) {
            CHECK(!parse_spec_cut(bad, &adaptive, &cut));
        }

        float fv = 0.0f;
        for (const char* bad_f : {"", "nan", "NaN", "-nan", "inf", "-inf", "infinity", " 1.0", "1.0 ", "1.0f", "1e999"}) {
            CHECK(!parse_f32(bad_f, &fv));
        }
    }

    // 5. Device list parser rejects negative IDs, duplicates, and trailing garbage.
    {
        std::vector<int32_t> devs;
        std::string          err;
        CHECK(parse_device_list("0,1", &devs, &err) && devs.size() == 2u && devs[0] == 0 && devs[1] == 1);
        CHECK(!parse_device_list("-1,0", &devs, &err));
        CHECK(!parse_device_list("0,0", &devs, &err));
        CHECK(!parse_device_list("0,1xyz", &devs, &err));
    }
}

void test_property_cli_parsers_1000_trials() {
    std::mt19937_64 rng(0x434C4935ULL);

    // 1,000 trials on unsigned integers and GiB-to-bytes overflow boundaries.
    for (uint32_t t = 0; t < 1000u; ++t) {
        const uint32_t mode = static_cast<uint32_t>(rng() % 7u);
        if (mode == 0u) {
            // Valid u64 in [0, kMaxGiBForShift30]
            const uint64_t v = rng() % (kMaxGiBForShift30 + 1ULL);
            const std::string s = std::to_string(v);
            uint64_t got_u64 = 0, got_bytes = 0;
            CHECK(parse_u64(s, &got_u64) && got_u64 == v);
            CHECK(parse_gb_to_bytes(s, &got_bytes) && got_bytes == (v << 30));
            CHECK((got_bytes >> 30) == v);
        } else if (mode == 1u) {
            // Overflowing GiB > kMaxGiBForShift30 (valid u64, invalid parse_gb_to_bytes!)
            const uint64_t v = (kMaxGiBForShift30 + 1ULL) + (rng() % (1ULL << 32));
            const std::string s = std::to_string(v);
            uint64_t got_u64 = 0, got_bytes = 0;
            CHECK(parse_u64(s, &got_u64) && got_u64 == v);
            CHECK(!parse_gb_to_bytes(s, &got_bytes));
        } else if (mode == 2u) {
            // Negative integers (with optional leading spaces): always rejected by u32 / u64 / gb_to_bytes.
            const std::string prefix = (rng() % 2u) ? " " : "";
            const std::string s = prefix + "-" + std::to_string(1u + (rng() % 1000000u));
            uint32_t u32 = 0;
            uint64_t u64 = 0, bytes = 0;
            CHECK(!parse_u32(s, &u32));
            CHECK(!parse_u64(s, &u64));
            CHECK(!parse_gb_to_bytes(s, &bytes));
        } else if (mode == 3u) {
            // Trailing garbage after valid digits: always rejected.
            const char suffix = static_cast<char>('a' + (rng() % 26u));
            const std::string s = std::to_string(rng() % 65535u) + suffix;
            uint32_t u32 = 0;
            uint64_t u64 = 0, bytes = 0;
            int32_t  i32 = 0;
            CHECK(!parse_u32(s, &u32));
            CHECK(!parse_u64(s, &u64));
            CHECK(!parse_gb_to_bytes(s, &bytes));
            CHECK(!parse_i32(s, &i32));
        } else if (mode == 4u) {
            // Valid finite float in [0, 1] for --spec-cut.
            const double d = static_cast<double>(rng() % 10001u) / 10000.0;
            const std::string s = std::to_string(d);
            bool  adaptive = true;
            float cut      = -1.0f;
            CHECK(parse_spec_cut(s, &adaptive, &cut));
            CHECK(!adaptive && std::isfinite(cut) && cut >= 0.0f && cut <= 1.0f);
        } else if (mode == 5u) {
            // Finite float strictly outside [0, 1] for --spec-cut -> rejected.
            const double mag = 1.001 + static_cast<double>(rng() % 10000u) / 100.0;
            const double d   = (rng() % 2u) ? mag : -mag;
            const std::string s = std::to_string(d);
            bool  adaptive = true;
            float cut      = 0.5f;
            CHECK(!parse_spec_cut(s, &adaptive, &cut));
        } else {
            // Adversarial non-finite / malformed float strings -> always rejected.
            static constexpr const char* kBadFloats[] = {
                "nan", "NaN", "-nan", "+nan", "inf", "-inf", "+inf", "infinity", "-infinity", " 0.5", "0.5 ", "0.5x", ""
            };
            const char* s = kBadFloats[rng() % (sizeof(kBadFloats) / sizeof(kBadFloats[0]))];
            bool  adaptive = true;
            float cut      = 0.5f;
            float f        = 0.0f;
            CHECK(!parse_spec_cut(s, &adaptive, &cut));
            CHECK(!parse_f32(s, &f));
        }
    }
}

void test_targeted_bench_helpers() {
    using namespace std::string_literals;
    // Malformed for every float-based parser.
    const std::vector<std::string> bad_float = {
        "", " ", ".", "-", "+", "e5", "1e", "1e+", "1.2.3", "--1", "+-1", " 1", "1 ", "\t1", "1\n", "1.0f", "1,5",
        "nan", "NaN", "-nan", "nan(1)", "inf", "-inf", "+Inf", "infinity", "0x10", "0X1p3", "-0x1p-1", "1e999", "-1e999",
        "1\0"s, "1\0002"s, "\0"s};

    {
        double d = 7.0;
        for (const auto& b : bad_float) CHECK(!parse_f64(b, &d));
        CHECK(d == 7.0);  // untouched on failure
        CHECK(!parse_f64("1", nullptr));
        CHECK(parse_f64("0", &d) && d == 0.0);
        CHECK(parse_f64("-2.5", &d) && d == -2.5);
        CHECK(parse_f64("+1.5e3", &d) && d == 1500.0);
        CHECK(parse_f64(".5", &d) && d == 0.5);
        CHECK(parse_f64("1.7976931348623157e308", &d) && d == std::numeric_limits<double>::max());
    }
    {
        uint64_t b64 = 7u;
        for (const auto& b : bad_float) CHECK(!parse_gb_f64_to_bytes(b, &b64));
        for (const char* b : {"-1", "-0", "-0.0", "+1", "-0.5", "17179869184", "1e11", "1e300", "8gb"}) {
            CHECK(!parse_gb_f64_to_bytes(b, &b64));
        }
        CHECK(b64 == 7u);
        CHECK(!parse_gb_f64_to_bytes("1", nullptr));
        CHECK(parse_gb_f64_to_bytes("0", &b64) && b64 == 0u);
        CHECK(parse_gb_f64_to_bytes("0.5", &b64) && b64 == (1ULL << 29));
        CHECK(parse_gb_f64_to_bytes("64", &b64) && b64 == (64ULL << 30));
        CHECK(parse_gb_f64_to_bytes("17179869183", &b64) && b64 == (17179869183ULL << 30));
        CHECK(parse_gb_f64_to_bytes("17179869183.5", &b64) && b64 == (17179869183ULL << 30) + (1ULL << 29));
    }
    {
        std::vector<uint32_t> u;
        std::string           err;
        for (const auto& b : {""s, ","s, "1,"s, ",1"s, "1,,2"s, "1, 2"s, " 1,2"s, "1,2 "s, "1,-2"s, "+1"s, "1,2x"s,
                              "0x10"s, "1.5"s, "1;2"s, "1,4294967296"s, "1\0,2"s, "1,2\0"s}) {
            u = {9u};
            err.clear();
            CHECK(!parse_u32_list(b, &u, &err) && u.empty() && !err.empty());
        }
        CHECK(!parse_u32_list("1", nullptr));
        CHECK(parse_u32_list("0", &u) && u == std::vector<uint32_t>{0u});
        CHECK(parse_u32_list("128,1024,4096,16384", &u, &err) && u == (std::vector<uint32_t>{128u, 1024u, 4096u, 16384u}));
        CHECK(parse_u32_list("4294967295,1,1", &u) && u == (std::vector<uint32_t>{UINT32_MAX, 1u, 1u}));
    }
    {
        std::vector<int32_t> v;
        std::string          err;
        for (const auto& b : {""s, ","s, "1,"s, "1,,2"s, "1, 2"s, "+1"s, "--1"s, "1,2x"s, "2147483648"s, "-2147483649"s,
                              "1\0"s}) {
            v = {9};
            err.clear();
            CHECK(!parse_i32_list(b, &v, &err) && v.empty() && !err.empty());
        }
        CHECK(!parse_i32_list("1", nullptr));
        CHECK(parse_i32_list("-2147483648,0,2147483647", &v) && v == (std::vector<int32_t>{INT32_MIN, 0, INT32_MAX}));
    }
}

void test_property_bench_helpers_2000_trials() {
    std::mt19937_64 rng(0x42454E43ULL);
    // None of these may appear anywhere in a valid number or list item.
    static constexpr char kJunk[] = {' ', '\t', '\n', '\0', 'x', 'g', '_', ';', '%', '/'};

    for (uint32_t t = 0; t < 2000u; ++t) {
        // Finite double: %.17g round-trips exactly; any inserted junk character is rejected.
        {
            const double mag = std::ldexp(static_cast<double>(rng() >> 11), static_cast<int>(rng() % 1900u) - 1000);
            const double d   = (rng() % 2u) ? mag : -mag;
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", d);
            std::string s   = buf;
            double      got = 0.0;
            CHECK(parse_f64(s, &got) && got == d);
            s.insert(s.begin() + static_cast<std::ptrdiff_t>(rng() % (s.size() + 1u)), kJunk[rng() % sizeof(kJunk)]);
            CHECK(!parse_f64(s, &got));
        }
        // Whole GiB agrees with the integer parser; quarter GiB is exact; >= 2^34 and signed values are rejected.
        {
            const uint64_t gb = rng() % (1ULL << 34);
            const uint64_t q  = rng() % 4u;
            static constexpr const char* kFrac[] = {"", ".25", ".5", ".75"};
            const std::string whole = std::to_string(gb);
            uint64_t a = 0, b = 0;
            CHECK(parse_gb_to_bytes(whole, &a) && parse_gb_f64_to_bytes(whole, &b) && a == b);
            CHECK(parse_gb_f64_to_bytes(whole + kFrac[q], &b) && b == (gb << 30) + (q << 28));
            CHECK(!parse_gb_f64_to_bytes("-" + whole, &b));
            CHECK(!parse_gb_f64_to_bytes("+" + whole, &b));
            CHECK(!parse_gb_f64_to_bytes(std::to_string((1ULL << 34) + (rng() % (1ULL << 40))), &b));
        }
        // Lists: random round-trip, then one corruption of a random item must fail the whole list.
        {
            const size_t n   = 1u + rng() % 12u;
            const size_t hit = rng() % n;
            const uint32_t how = static_cast<uint32_t>(rng() % 4u);
            std::vector<uint32_t> want_u, got_u;
            std::vector<int32_t>  want_i, got_i;
            std::string su, si, bad;
            for (size_t i = 0; i < n; ++i) {
                const uint32_t u = static_cast<uint32_t>(rng());
                want_u.push_back(u);
                want_i.push_back(static_cast<int32_t>(u));
                const std::string item = std::to_string(u);
                std::string       corrupt = item;
                if (i == hit) {
                    if (how == 0u) corrupt.clear();                            // empty item
                    if (how == 1u) corrupt = "-" + item;                       // sign
                    if (how == 2u) corrupt = std::to_string((1ULL << 32) + u);  // overflow
                    if (how == 3u) {
                        corrupt.insert(corrupt.begin() + static_cast<std::ptrdiff_t>(rng() % (item.size() + 1u)),
                                       kJunk[rng() % sizeof(kJunk)]);
                    }
                }
                const char* sep = i ? "," : "";
                su += sep + item;
                si += sep + std::to_string(want_i.back());
                bad += sep + corrupt;
            }
            CHECK(parse_u32_list(su, &got_u) && got_u == want_u);
            CHECK(parse_i32_list(si, &got_i) && got_i == want_i);
            CHECK(!parse_u32_list(bad, &got_u) && got_u.empty());
            if (how != 1u) CHECK(!parse_i32_list(bad, &got_i) && got_i.empty());
        }
    }
}

} // namespace

int main() {
    test_targeted_cli_regressions();
    test_property_cli_parsers_1000_trials();
    test_targeted_bench_helpers();
    test_property_bench_helpers_2000_trials();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_magneto_serve_cli_cpu: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_magneto_serve_cli_cpu: PASS\n");
    return 0;
}
