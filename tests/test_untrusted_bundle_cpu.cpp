// tests/test_untrusted_bundle_cpu.cpp — seeded property tests for the untrusted-file checks used by `magneto-bench`:
// golden `.safetensors` prompt reader (`apps/magneto_golden_prompts.hpp`) and the `.dynamo` v1 header / descriptor
// validators (`include/magneto/format.hpp`).

#include "../apps/magneto_golden_prompts.hpp"
#include "magneto/format.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace magneto;
namespace fs = std::filesystem;

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

using Prompts = std::vector<std::vector<int32_t>>;

struct TempFile {
    fs::path path = fs::temp_directory_path() / ("magneto_untrusted_" + std::to_string(::getpid()) + ".bin");
    ~TempFile() {
        std::error_code ec;
        fs::remove(path, ec);
    }
};

// ---- golden safetensors ---------------------------------------------------------------------------------------------

bool read_bytes(const TempFile& f, const std::string& bytes, Prompts* out) {
    {
        std::ofstream o(f.path, std::ios::binary | std::ios::trunc);
        o.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        CHECK(o.good());
    }
    const Prompts sentinel(1u, std::vector<int32_t>(1u, -7));
    *out = sentinel;
    const Status st = bench::read_golden_prompt_ids(f.path.string(), out);
    if (!st.ok()) CHECK(*out == sentinel); // untouched on failure
    return st.ok();
}

std::string file_bytes(const std::string& hdr, const std::string& data, uint64_t hlen) {
    std::string s(sizeof(hlen), '\0');
    std::memcpy(s.data(), &hlen, sizeof(hlen));
    return s + hdr + data;
}
std::string file_bytes(const std::string& hdr, const std::string& data) { return file_bytes(hdr, data, hdr.size()); }

template <typename T>
std::string raw(const std::vector<T>& v) {
    return std::string(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
}

std::string entry(const std::string& name, const std::string& dtype, uint64_t n, const std::string& a,
                  const std::string& b) {
    return "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + std::to_string(n) + "],\"data_offsets\":[" + a +
           "," + b + "]}";
}

void test_golden_targeted(const TempFile& f) {
    Prompts           p;
    const std::string d8 = raw<int32_t>({11, 22});

    CHECK(read_bytes(f, file_bytes("{" + entry("ids_0", "I32", 2, "0", "8") + "}", d8), &p) && p == (Prompts{{11, 22}}));
    CHECK(read_bytes(f, file_bytes("{" + entry("tokens", "I32", 2, "0", "8") + "}", d8), &p) && p == (Prompts{{11, 22}}));
    CHECK(read_bytes(f, file_bytes("{" + entry("ids_0", "I64", 1, "0", "8") + "}", raw<int64_t>({-5})), &p) &&
          p == (Prompts{{-5}}));
    // Look-alike keys inside metadata and string escapes are not tensors.
    CHECK(read_bytes(f, file_bytes("{\"__metadata__\":{\"ids_0\":\"}\\\"data_offsets\\\":[0,4]\"}," +
                                       entry("ids_0", "I32", 2, "0", "8") + "}", d8), &p) && p == (Prompts{{11, 22}}));

    // Offsets: negative, wrapping, reversed, unaligned, past EOF, junk.
    const char* const bad[][2] = {{"-8", "0"}, {"0", "-1"}, {"18446744073709551608", "8"}, {"8", "0"}, {"0", "7"},
                                  {"1", "8"}, {"0", "16"}, {"8", "16"}, {"0", "18446744073709551616"}, {"0", "8x"},
                                  {"\"0\"", "8"}, {"0", "8.0"}, {"0", ""}, {"18446744073709551600", "18446744073709551608"}};
    for (const auto& b : bad) CHECK(!read_bytes(f, file_bytes("{" + entry("ids_0", "I32", 2, b[0], b[1]) + "}", d8), &p));

    // A missing field must not be taken from the next tensor.
    const std::string sibling = entry("other", "I64", 1, "0", "8");
    CHECK(!read_bytes(f, file_bytes("{\"ids_0\":{\"dtype\":\"I32\",\"shape\":[2]}," + sibling + "}", d8), &p));
    CHECK(!read_bytes(f, file_bytes("{\"ids_0\":{\"shape\":[1],\"data_offsets\":[0,8]}," + sibling + "}", d8), &p));

    CHECK(!read_bytes(f, file_bytes("{" + entry("ids_0", "F32", 2, "0", "8") + "}", d8), &p));
    CHECK(!read_bytes(f, file_bytes("{" + entry("ids_0", "I64", 1, "0", "8") + "}", raw<int64_t>({int64_t{1} << 32})), &p));
    CHECK(!read_bytes(f, file_bytes("{" + entry("x", "I32", 2, "0", "8") + "}", d8), &p));
    for (const uint64_t hlen : {uint64_t{0}, uint64_t{1} << 20, uint64_t{1} << 40, UINT64_MAX, UINT64_MAX - 7u}) {
        CHECK(!read_bytes(f, file_bytes("{}", "", hlen), &p));
    }

    // Over the per-tensor cap: sparse file, rejected before any allocation of that size.
    const uint64_t    big = bench::kMaxGoldenPromptBytes + 4u;
    const std::string hdr = file_bytes("{" + entry("ids_0", "I32", big / 4u, "0", std::to_string(big)) + "}", "");
    (void)read_bytes(f, hdr, &p);
    fs::resize_file(f.path, hdr.size() + big);
    const Status st = bench::read_golden_prompt_ids(f.path.string(), &p);
    CHECK(!st.ok() && st.message.find("64 MiB") != std::string::npos);
}

void test_golden_property(const TempFile& f) {
    std::mt19937 rng(0xA3F001u);
    for (int trial = 0; trial < 300; ++trial) {
        Prompts     want;
        std::string hdr = "{", data;
        const size_t n_prompts = 1u + rng() % 4u;
        for (size_t i = 0; i < n_prompts; ++i) {
            std::vector<int32_t> ids(1u + rng() % 40u);
            for (auto& v : ids) v = static_cast<int32_t>(rng());
            const bool        i64   = (rng() & 1u) != 0u;
            const std::string begin = std::to_string(data.size());
            data += i64 ? raw(std::vector<int64_t>(ids.begin(), ids.end())) : raw(ids);
            hdr += (i ? "," : "") + entry("ids_" + std::to_string(i), i64 ? "I64" : "I32", ids.size(), begin,
                                          std::to_string(data.size()));
            want.push_back(std::move(ids));
        }
        hdr += "}";
        const std::string good = file_bytes(hdr, data);
        Prompts           got;
        CHECK(read_bytes(f, good, &got) && got == want);

        CHECK(!read_bytes(f, good.substr(0, rng() % good.size()), &got)); // any truncation

        // Random header corruption: must return (either way) with at most the file's own amount of data.
        std::string bad = good;
        for (int k = 0; k < 3; ++k) bad[rng() % (8u + hdr.size())] = static_cast<char>(rng() & 0xFFu);
        if (read_bytes(f, bad, &got)) {
            size_t total = 0;
            for (const auto& p : got) total += p.size() * sizeof(int32_t);
            CHECK(total <= data.size());
        }
    }
}

// ---- .dynamo header / descriptors -------------------------------------------------------------------------------------

using u128 = unsigned __int128;

DynamoHeader valid_header(uint32_t n, uint64_t json_bytes, uint64_t data_pages) {
    DynamoHeader h{};
    std::memcpy(h.magic, kDynamoMagic, sizeof(kDynamoMagic));
    h.format_version   = kDynamoFormatVersion;
    h.header_size      = kDynamoHeaderBytes;
    h.tensor_desc_size = sizeof(DynamoTensorDesc);
    h.num_tensors      = n;
    h.table_offset     = kDynamoHeaderBytes;
    h.table_bytes      = uint64_t{n} * sizeof(DynamoTensorDesc);
    h.json_meta_offset = json_bytes ? h.table_offset + h.table_bytes : 0u;
    h.json_meta_bytes  = json_bytes;
    h.data_offset      = (kDynamoHeaderBytes + h.table_bytes + json_bytes + kDynamoPageAlign - 1u) / kDynamoPageAlign *
                    kDynamoPageAlign;
    h.data_bytes       = data_pages * kDynamoPageAlign;
    h.total_file_bytes = h.data_offset + h.data_bytes;
    return h;
}

// Layout rules restated in 128-bit arithmetic.
bool oracle_header(const DynamoHeader& h) {
    const u128 t0 = h.table_offset, t1 = t0 + h.table_bytes, j0 = h.json_meta_offset, j1 = j0 + h.json_meta_bytes;
    const bool table = h.table_bytes != 0u, json = h.json_meta_bytes != 0u;
    return h.data_offset >= 4096u && h.data_offset % 16384u == 0u &&
           u128{h.data_offset} + h.data_bytes <= h.total_file_bytes && h.num_tensors <= kDynamoMaxTensors &&
           u128{h.num_tensors} * 256u == h.table_bytes && h.json_meta_bytes <= (64u << 20) &&
           (!table || (t0 >= 4096u && t1 <= h.data_offset)) && (!json || (j0 >= 4096u && j1 <= h.data_offset)) &&
           (!table || !json || t1 <= j0 || j1 <= t0);
}

uint64_t random_u64(std::mt19937_64& rng, uint64_t near) {
    switch (rng() % 6u) {
        case 0: return UINT64_MAX - rng() % 40000u;
        case 1: return rng();
        case 2: return (UINT64_MAX - rng() % 8u * 16384u) & ~uint64_t{16383};
        case 3: return rng() % 100000u;
        case 4: return 0u - near + rng() % 3u; // `near + x` wraps to 0..2
        default: return near + rng() % 513u - 256u;
    }
}

void test_header() {
    CHECK(validate_dynamo_header(valid_header(3, 100, 4)));
    CHECK(validate_dynamo_header(valid_header(0, 0, 0))); // synthetic FITQ header
    CHECK(validate_dynamo_header(valid_header(kDynamoMaxTensors, 0, 1)));
    CHECK(!validate_dynamo_header(valid_header(kDynamoMaxTensors + 1u, 0, 1)));
    CHECK(!validate_dynamo_header(valid_header(UINT32_MAX, 0, 1)));
    CHECK(validate_dynamo_header(valid_header(1, 64ULL << 20, 1)));
    CHECK(!validate_dynamo_header(valid_header(1, (64ULL << 20) + 1u, 1)));

    DynamoHeader h = valid_header(3, 100, 4);
    h.data_bytes   = 0u - h.data_offset; // data_offset + data_bytes == 0
    CHECK(!validate_dynamo_header(h));
    h                  = valid_header(3, 100, 4);
    h.json_meta_offset = h.table_offset + h.table_bytes - 1u; // overlaps the table
    CHECK(!validate_dynamo_header(h));
    h              = valid_header(3, 0, 4);
    h.table_offset = 0u; // overlaps the header
    CHECK(!validate_dynamo_header(h));

    std::mt19937_64 rng(0xA3F002u);
    size_t          ok = 0, rejected = 0;
    for (int i = 0; i < 100000; ++i) {
        h = valid_header(static_cast<uint32_t>(rng() % 2000u), rng() % 5000u, rng() % 16u);
        for (uint64_t k = rng() % 3u; k > 0u; --k) {
            switch (rng() % 7u) {
                case 0: h.num_tensors = static_cast<uint32_t>(random_u64(rng, h.num_tensors)); break;
                case 1: h.table_offset = random_u64(rng, h.table_offset); break;
                case 2: h.table_bytes = random_u64(rng, h.table_bytes); break;
                case 3: h.json_meta_offset = random_u64(rng, h.json_meta_offset); break;
                case 4: h.json_meta_bytes = random_u64(rng, h.json_meta_bytes); break;
                case 5: h.data_offset = random_u64(rng, h.data_offset) & ~uint64_t{16383}; break;
                default: h.data_bytes = random_u64(rng, h.data_offset); break;
            }
        }
        const bool got = validate_dynamo_header(h);
        CHECK(got == oracle_header(h));
        ++(got ? ok : rejected);
    }
    CHECK(ok > 10000u && rejected > 10000u);
}

void test_descriptors() {
    DynamoTensorDesc d{};
    std::strcpy(d.name, "mtp.x");
    d.byte_length = 256u;
    CHECK(validate_dynamo_tensor_desc(d, 256u));
    CHECK(!validate_dynamo_tensor_desc(d, 255u));
    d.aux_offset = 1u; // ignored while aux_bytes == 0
    CHECK(validate_dynamo_tensor_desc(d, 256u));
    std::memset(d.name, 'a', sizeof(d.name));
    CHECK(!validate_dynamo_tensor_desc(d, 256u));
    d.name[0] = '\0';
    CHECK(!validate_dynamo_tensor_desc(d, 256u));

    std::mt19937_64 rng(0xA3F003u);
    size_t          ok = 0, rejected = 0;
    for (int i = 0; i < 100000; ++i) {
        const uint64_t slab = (rng() % 64u) * kDynamoPageAlign;
        DynamoTensorDesc t{};
        std::strcpy(t.name, "t");
        t.data_offset = rng() % (slab + 1u) & ~uint64_t{127};
        t.byte_length = rng() % (slab - t.data_offset + 1u);
        t.aux_offset  = rng() % (slab + 1u) & ~uint64_t{127};
        t.aux_bytes   = (rng() & 1u) ? rng() % (slab - t.aux_offset + 1u) : 0u;
        switch (rng() % 8u) {
            case 0: t.data_offset = random_u64(rng, t.byte_length); break;
            case 1: t.byte_length = random_u64(rng, t.data_offset); break;
            case 2: t.aux_offset = random_u64(rng, t.aux_bytes); break;
            case 3: t.aux_bytes = random_u64(rng, t.aux_offset); break;
            default: break;
        }
        const bool want = t.data_offset % 128u == 0u && u128{t.data_offset} + t.byte_length <= slab &&
                          (t.aux_bytes == 0u || (t.aux_offset % 128u == 0u && u128{t.aux_offset} + t.aux_bytes <= slab));
        const bool got = validate_dynamo_tensor_desc(t, slab);
        CHECK(got == want);
        ++(got ? ok : rejected);
    }
    CHECK(ok > 10000u && rejected > 10000u);

    // Running sums (`mtp_bytes`).
    for (int i = 0; i < 20000; ++i) {
        uint64_t       sum = random_u64(rng, 0u);
        const uint64_t a = sum, v = random_u64(rng, a);
        const bool     fits = u128{a} + v <= UINT64_MAX;
        CHECK(dynamo_checked_add(&sum, v) == fits);
        CHECK(sum == (fits ? a + v : a));
    }
}

} // namespace

int main() {
    const TempFile f;
    test_golden_targeted(f);
    test_golden_property(f);
    test_header();
    test_descriptors();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_untrusted_bundle_cpu: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_untrusted_bundle_cpu: PASS\n");
    return 0;
}
