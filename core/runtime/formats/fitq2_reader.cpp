// core/runtime/formats/fitq2_reader.cpp — FITQ 2.0 (container version 2) sharded-safetensors reader,
// manifest integrity checks and normative CPU reference decoders (contract: include/magneto/fitq2.hpp).
//
// Zero mmap: shard headers are indexed by `SafetensorsIndex`, payloads are `pread` from read-only fds.

#include "magneto/fitq2.hpp"

#include <simdjson.h>

#include <algorithm>
#include <cerrno>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace magneto {

namespace {

namespace fs  = std::filesystem;
namespace dom = simdjson::dom;

constexpr uint64_t kMaxManifestBytes = 512ULL << 20;
constexpr uint64_t kMaxConfigBytes   = 16ULL << 20;
constexpr uint64_t kAlign            = 256;
constexpr uint64_t kShardAlign       = 16384;
constexpr char     kManifestName[]   = "fitq_manifest.json";
constexpr uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

struct Fitq2Error : std::runtime_error {
    Fitq2Error(ErrorCode c, const std::string& m) : std::runtime_error("FITQ2: " + m), code(c) {}
    ErrorCode code;
};

[[noreturn]] void refuse(const std::string& m) { throw Fitq2Error(ErrorCode::FormatError, m); }
[[noreturn]] void io_fail(const std::string& m) { throw Fitq2Error(ErrorCode::IoError, m); }

void require(bool cond, const std::string& m) {
    if (!cond) refuse(m);
}

template <class Fn>
Status guarded(Fn&& fn) {
    try {
        fn();
        return Status::Ok();
    } catch (const Fitq2Error& e) {
        return Status::Err(e.code, e.what());
    } catch (const simdjson::simdjson_error& e) {
        return Status::Err(ErrorCode::FormatError, std::string("FITQ2: malformed JSON: ") + e.what());
    } catch (const std::bad_alloc&) {
        return Status::Err(ErrorCode::OutOfMemory, "FITQ2: host allocation failed");
    } catch (const std::exception& e) {
        return Status::Err(ErrorCode::FormatError, std::string("FITQ2: ") + e.what());
    }
}

// ----------------------------------------------------------------------------
// File helpers
// ----------------------------------------------------------------------------

struct Fd {
    explicit Fd(const std::string& path) : fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd < 0) io_fail("cannot open '" + path + "': " + std::strerror(errno));
    }
    ~Fd() { if (fd >= 0) ::close(fd); }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    int release() noexcept { return std::exchange(fd, -1); }
    int fd;
};

uint64_t regular_file_size(int fd, const std::string& path) {
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) io_fail("not a regular file: '" + path + "'");
    return static_cast<uint64_t>(st.st_size);
}

void pread_exact(int fd, void* dst, uint64_t n, uint64_t offset) {
    auto*    p    = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, p + done, static_cast<size_t>(n - done), static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            io_fail(std::string("pread failed: ") + std::strerror(errno));
        }
        if (r == 0) io_fail("unexpected EOF");
        done += static_cast<uint64_t>(r);
    }
}

std::string read_text_file(const std::string& path, uint64_t cap) {
    Fd             f(path);
    const uint64_t n = regular_file_size(f.fd, path);
    require(n <= cap, "file too large: '" + path + "'");
    std::string out(static_cast<size_t>(n), '\0');
    pread_exact(f.fd, out.data(), n, 0);
    return out;
}

// ----------------------------------------------------------------------------
// Incremental SHA-256 over a file range (multi-GB tensors never sit in host RAM).
// ----------------------------------------------------------------------------

class Sha256Stream {
public:
    void update(const uint8_t* p, size_t n) noexcept {
        total_ += n;
        while (n > 0) {
            const size_t take = std::min(n, sizeof(buf_) - len_);
            std::memcpy(buf_ + len_, p, take);
            len_ += take;
            p += take;
            n -= take;
            if (len_ == sizeof(buf_)) {
                block(buf_);
                len_ = 0;
            }
        }
    }

    std::string hex() noexcept {
        const uint64_t bits = total_ * 8u;
        const uint8_t  one = 0x80u, zero = 0u;
        update(&one, 1);
        while (len_ != 56) update(&zero, 1);
        uint8_t be[8];
        for (int i = 0; i < 8; ++i) be[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
        update(be, 8);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (uint32_t w : h_) {
            for (int s = 28; s >= 0; s -= 4) out.push_back(kHex[(w >> s) & 15u]);
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, int n) noexcept { return (x >> n) | (x << (32 - n)); }

    void block(const uint8_t* p) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[4 * i]) << 24) | (static_cast<uint32_t>(p[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(p[4 * i + 2]) << 8) | static_cast<uint32_t>(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + kK[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8]   = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t  buf_[64] = {};
    size_t   len_     = 0;
    uint64_t total_   = 0;
};

void hash_file_range(int fd, uint64_t offset, uint64_t nbytes, std::vector<uint8_t>* scratch, Sha256Stream* sha) {
    scratch->resize(4u << 20);
    while (nbytes > 0) {
        const uint64_t take = std::min<uint64_t>(nbytes, scratch->size());
        pread_exact(fd, scratch->data(), take, offset);
        sha->update(scratch->data(), static_cast<size_t>(take));
        offset += take;
        nbytes -= take;
    }
}

// ----------------------------------------------------------------------------
// JSON helpers (simdjson DOM preserves duplicate members, so they can be refused)
// ----------------------------------------------------------------------------

void refuse_duplicate_keys(dom::element el) {
    if (el.is_object()) {
        std::set<std::string_view> seen;
        for (auto kv : dom::object(el)) {
            require(seen.insert(kv.key).second, "duplicate JSON key '" + std::string(kv.key) + "'");
            refuse_duplicate_keys(kv.value);
        }
    } else if (el.is_array()) {
        for (dom::element v : dom::array(el)) refuse_duplicate_keys(v);
    }
}

std::optional<dom::element> member(dom::object obj, std::string_view key) {
    for (auto kv : obj) {
        if (kv.key == key) return kv.value;
    }
    return std::nullopt;
}

dom::element need(dom::object obj, std::string_view key, const std::string& where) {
    auto v = member(obj, key);
    require(v.has_value(), where + ": missing '" + std::string(key) + "'");
    return *v;
}

dom::object as_object(dom::element el, const std::string& where) {
    require(el.is_object(), where + ": not an object");
    return dom::object(el);
}

std::string as_string(dom::element el, const std::string& where) {
    require(el.is_string(), where + ": not a string");
    return std::string(std::string_view(el));
}

uint64_t as_uint(dom::element el, const std::string& where) {
    if (el.is_uint64()) return uint64_t(el);
    require(el.is_int64() && int64_t(el) >= 0, where + ": not a non-negative integer");
    return static_cast<uint64_t>(int64_t(el));
}

bool is_pow2(uint64_t x) noexcept { return x != 0 && (x & (x - 1)) == 0; }

bool is_hex64(std::string_view s) noexcept {
    return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

std::string opt_string(dom::object obj, std::string_view key) {
    auto v = member(obj, key);
    return (v && v->is_string()) ? std::string(std::string_view(*v)) : std::string();
}

// Python `ensure_ascii=True` string escaping.
void append_ascii_string(std::string* out, std::string_view s) {
    static constexpr char kHex[] = "0123456789abcdef";
    auto u_escape = [&](uint32_t u) {
        *out += "\\u";
        for (int sh = 12; sh >= 0; sh -= 4) out->push_back(kHex[(u >> sh) & 15u]);
    };
    out->push_back('"');
    for (size_t i = 0; i < s.size();) {
        const auto c = static_cast<uint8_t>(s[i]);
        uint32_t   cp  = c;
        size_t     len = 1;
        if (c >= 0xF0) { cp = c & 7u; len = 4; }
        else if (c >= 0xE0) { cp = c & 15u; len = 3; }
        else if (c >= 0xC0) { cp = c & 31u; len = 2; }
        for (size_t k = 1; k < len && i + k < s.size(); ++k) cp = (cp << 6) | (static_cast<uint8_t>(s[i + k]) & 63u);
        i += len;
        switch (cp) {
            case '"':  *out += "\\\""; break;
            case '\\': *out += "\\\\"; break;
            case '\n': *out += "\\n"; break;
            case '\r': *out += "\\r"; break;
            case '\t': *out += "\\t"; break;
            case '\b': *out += "\\b"; break;
            case '\f': *out += "\\f"; break;
            default:
                if (cp >= 0x20 && cp <= 0x7E) {
                    out->push_back(static_cast<char>(cp));
                } else if (cp > 0xFFFF) {
                    cp -= 0x10000;
                    u_escape(0xD800u + (cp >> 10));
                    u_escape(0xDC00u + (cp & 0x3FFu));
                } else {
                    u_escape(cp);
                }
        }
    }
    out->push_back('"');
}

// Canonical float-free JSON (sorted keys, no whitespace). std::string_view order == code point order.
void append_canonical(std::string* out, dom::element el);

void append_canonical_object(std::string* out, dom::object obj, bool tensor_record) {
    std::vector<std::pair<std::string_view, dom::element>> items;
    for (auto kv : obj) {
        if (tensor_record && (kv.key == "parts" || kv.key == "shard")) continue;
        items.emplace_back(kv.key, kv.value);
    }
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    out->push_back('{');
    bool first = true;
    for (const auto& [k, v] : items) {
        if (!first) out->push_back(',');
        first = false;
        append_ascii_string(out, k);
        out->push_back(':');
        if (tensor_record && k == "unit" && (v.is_double() || v.is_int64() || v.is_uint64())) {
            const double d = double(v);
            require(std::isfinite(d) && std::fabs(d) <= std::numeric_limits<float>::max(), "non-finite unit");
            const float f = static_cast<float>(d);
            uint32_t    bits = 0;
            std::memcpy(&bits, &f, 4);
            static constexpr char kHex[] = "0123456789abcdef";
            out->push_back('"');
            for (int sh = 28; sh >= 0; sh -= 4) out->push_back(kHex[(bits >> sh) & 15u]);
            out->push_back('"');
        } else {
            append_canonical(out, v);
        }
    }
    out->push_back('}');
}

void append_canonical(std::string* out, dom::element el) {
    switch (el.type()) {
        case dom::element_type::OBJECT: append_canonical_object(out, dom::object(el), false); break;
        case dom::element_type::ARRAY: {
            out->push_back('[');
            bool first = true;
            for (dom::element v : dom::array(el)) {
                if (!first) out->push_back(',');
                first = false;
                append_canonical(out, v);
            }
            out->push_back(']');
            break;
        }
        case dom::element_type::STRING: append_ascii_string(out, std::string_view(el)); break;
        case dom::element_type::INT64:  *out += std::to_string(int64_t(el)); break;
        case dom::element_type::UINT64: *out += std::to_string(uint64_t(el)); break;
        case dom::element_type::BOOL:   *out += bool(el) ? "true" : "false"; break;
        case dom::element_type::NULL_VALUE: *out += "null"; break;
        default: refuse("floating-point literal (or unsupported value) in a weights_sha256 preimage");
    }
}

std::string weights_sha256_hex(dom::object tensor_sha256, dom::object tensors) {
    std::string pre = "{\"tensor_sha256\":";
    append_canonical_object(&pre, tensor_sha256, false);
    pre += ",\"tensors\":{";
    std::vector<std::pair<std::string_view, dom::element>> items;
    for (auto kv : tensors) items.emplace_back(kv.key, kv.value);
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    bool first = true;
    for (const auto& [name, rec] : items) {
        if (!first) pre.push_back(',');
        first = false;
        append_ascii_string(&pre, name);
        pre.push_back(':');
        append_canonical_object(&pre, as_object(rec, "tensors['" + std::string(name) + "']"), true);
    }
    pre += "}}";
    return fitq_sha256_hex(pre.data(), pre.size());
}

// Byte offset of the first hex digit of `meta.signature` inside the manifest text.
size_t locate_signature(const simdjson::padded_string& json) {
    simdjson::ondemand::parser   parser;
    simdjson::ondemand::document doc  = parser.iterate(json);
    simdjson::ondemand::object   root = doc.get_object();
    simdjson::ondemand::object   meta = root.find_field_unordered("meta").get_object();
    simdjson::ondemand::value    sig  = meta.find_field_unordered("signature");
    const std::string_view       tok  = sig.raw_json_token();
    require(tok.size() >= 66 && tok[0] == '"' && is_hex64(tok.substr(1, 64)) && tok[65] == '"',
            "meta.signature: not a string of 64 lowercase hex digits");
    return static_cast<size_t>(tok.data() - json.data()) + 1;
}

// ----------------------------------------------------------------------------
// Record parsing
// ----------------------------------------------------------------------------

constexpr std::pair<std::string_view, FitqStorageKind> kKinds[] = {
    {"packed", FitqStorageKind::Packed},       {"plain8", FitqStorageKind::Plain8},
    {"int8row", FitqStorageKind::Int8Row},     {"packedrow", FitqStorageKind::PackedRow},
    {"exact", FitqStorageKind::Exact},         {"signs", FitqStorageKind::Signs},
};

struct ExactDTypeInfo {
    std::string_view name;
    FitqExactDType   dtype;
    uint32_t         size;
};

constexpr ExactDTypeInfo kExactDTypes[] = {
    {"BOOL", FitqExactDType::BOOL, 1}, {"U8", FitqExactDType::U8, 1},     {"I8", FitqExactDType::I8, 1},
    {"U16", FitqExactDType::U16, 2},   {"I16", FitqExactDType::I16, 2},   {"U32", FitqExactDType::U32, 4},
    {"I32", FitqExactDType::I32, 4},   {"U64", FitqExactDType::U64, 8},   {"I64", FitqExactDType::I64, 8},
    {"F16", FitqExactDType::F16, 2},   {"BF16", FitqExactDType::BF16, 2}, {"F32", FitqExactDType::F32, 4},
    {"F64", FitqExactDType::F64, 8},   {"F8_E4M3", FitqExactDType::F8_E4M3, 1},
    {"F8_E5M2", FitqExactDType::F8_E5M2, 1},
};

uint64_t checked_mul(uint64_t a, uint64_t b, const std::string& where) {
    require(b == 0 || a <= std::numeric_limits<uint64_t>::max() / b, where + ": size overflow");
    return a * b;
}

struct PartSpec {
    std::string           logical;
    std::string           st_name;
    std::string_view      st_dtype;
    std::vector<uint64_t> shape;
    uint64_t              nbytes;
};

std::vector<PartSpec> expected_parts(const Fitq2TensorRecord& r, const std::string& where) {
    std::vector<PartSpec> out;
    auto add = [&](const char* logical, const std::string& st, std::string_view dt, std::vector<uint64_t> shape,
                   uint64_t elem) {
        uint64_t n = elem;
        for (uint64_t d : shape) n = checked_mul(n, d, where);
        out.push_back({logical, st, dt, std::move(shape), n});
    };
    const std::string& nm = r.name;
    switch (r.kind) {
        case FitqStorageKind::Packed:
        case FitqStorageKind::Plain8: {
            const uint64_t N = r.shape[0], K = r.shape[1];
            if (r.kind == FitqStorageKind::Packed) {
                add("streams", nm + ".streams", "U32", {K / 16, N / 16, fitq2_code_spec(r.code)->W}, 4);
            } else {
                add("u8", nm + ".q", "U8", {N, K}, 1);
            }
            add("s_row", nm + ".s_row", "F32", {N}, 4);
            if (r.rot_out > 1) add("out_signs", nm + ".out_signs", "U32", {(N + 31) / 32}, 4);
            break;
        }
        case FitqStorageKind::Int8Row:
            add("u8", nm + ".q", "U8", {r.shape[0], r.shape[1]}, 1);
            add("scale", nm + ".scales", "F16", {r.shape[0]}, 2);
            break;
        case FitqStorageKind::PackedRow: {
            require(r.shape[1] <= std::numeric_limits<uint32_t>::max(), where + ": row too wide");
            const uint32_t rw = fitq2_packedrow_stride_words(r.code, static_cast<uint32_t>(r.shape[1]));
            require(rw != 0, where + ": row width is invalid for code " + r.code_raw);
            add("streams", nm + ".streams", "U32", {r.shape[0], rw}, 4);
            add("scale", nm + ".scales", "F16", {r.shape[0]}, 2);
            break;
        }
        case FitqStorageKind::Exact: {
            const auto* dt = std::find_if(std::begin(kExactDTypes), std::end(kExactDTypes),
                                          [&](const ExactDTypeInfo& i) { return i.dtype == r.exact_dtype; });
            add("data", nm, dt->name, r.shape, dt->size);
            break;
        }
        case FitqStorageKind::Signs:
            add("bits", nm + ".signs", "U32", {(r.signs_n + 31) / 32}, 4);
            break;
        case FitqStorageKind::Unknown: refuse(where + ": unknown kind");
    }
    return out;
}

Fitq2TensorRecord parse_record(const std::string& name, dom::object obj, size_t num_shards) {
    const std::string where = "tensors['" + name + "']";
    Fitq2TensorRecord r;
    r.name     = name;
    r.kind_raw = as_string(need(obj, "kind", where), where + ".kind");
    for (const auto& [k, v] : kKinds) {
        if (k == r.kind_raw) r.kind = v;
    }
    require(r.kind != FitqStorageKind::Unknown, where + ": unknown or retired kind '" + r.kind_raw + "'");

    std::set<std::string_view> allowed = {"kind", "layer", "parts", "role", "shape", "shard"};
    switch (r.kind) {
        case FitqStorageKind::Packed: allowed.insert({"code", "effort", "rot_in", "rot_out", "sign_in", "tile_order", "unit"}); break;
        case FitqStorageKind::Plain8: allowed.insert({"rot_in", "rot_out", "sign_in"}); break;
        case FitqStorageKind::PackedRow: allowed.insert({"code", "effort", "unit"}); break;
        case FitqStorageKind::Exact: allowed.insert("dtype"); break;
        case FitqStorageKind::Signs: allowed.insert({"block", "n"}); break;
        case FitqStorageKind::Int8Row:
        case FitqStorageKind::Unknown: break;
    }

    // A legacy code is refused with its own message even if the record also carries v1-only keys.
    if (auto code = member(obj, "code"); code && code->is_string()) {
        require(!fitq2_is_legacy_v1_code(std::string_view(*code)),
                where + ": legacy FITQ 1.0 code '" + std::string(std::string_view(*code)) +
                    "' is illegal in container version 2");
    }
    size_t count = 0;
    for (auto kv : obj) {
        require(allowed.count(kv.key) != 0, where + ": key '" + std::string(kv.key) + "' not defined for this kind");
        ++count;
    }
    require(count == allowed.size(), where + ": missing keys for kind " + r.kind_raw);

    dom::element layer = need(obj, "layer", where);
    require(layer.is_int64() && int64_t(layer) >= std::numeric_limits<int32_t>::min() &&
                int64_t(layer) <= std::numeric_limits<int32_t>::max(),
            where + ".layer: not a 32-bit integer");
    r.layer = static_cast<int32_t>(int64_t(layer));
    r.role  = as_string(need(obj, "role", where), where + ".role");

    const uint64_t shard = as_uint(need(obj, "shard", where), where + ".shard");
    require(shard < num_shards, where + ".shard: out of range");
    r.shard = static_cast<uint32_t>(shard);

    dom::element shape = need(obj, "shape", where);
    require(shape.is_array(), where + ".shape: not a list");
    uint64_t numel = 1;
    for (dom::element d : dom::array(shape)) {
        r.shape.push_back(as_uint(d, where + ".shape"));
        numel = checked_mul(numel, r.shape.back(), where);
    }

    if (r.kind == FitqStorageKind::Packed || r.kind == FitqStorageKind::PackedRow) {
        r.code_raw = as_string(need(obj, "code", where), where + ".code");
        r.code     = fitq2_parse_code_type(r.code_raw);
        require(r.code != Fitq2CodeType::Unknown, where + ": unknown code '" + r.code_raw + "'");
        r.effort = as_string(need(obj, "effort", where), where + ".effort");
        dom::element unit = need(obj, "unit", where);
        require(unit.is_double(), where + ".unit: not a real");
        const double u = double(unit);
        require(std::isfinite(u) && u > 0.0 && u <= std::numeric_limits<float>::max() &&
                    static_cast<double>(static_cast<float>(u)) == u,
                where + ".unit: not a positive finite fp32 value");
        r.unit = static_cast<float>(u);
    }

    if (r.kind == FitqStorageKind::Packed || r.kind == FitqStorageKind::Plain8) {
        require(r.shape.size() == 2 && r.shape[0] >= 16 && r.shape[1] >= 16 && r.shape[0] % 16 == 0 &&
                    r.shape[1] % 16 == 0 && r.shape[0] <= std::numeric_limits<uint32_t>::max() &&
                    r.shape[1] <= std::numeric_limits<uint32_t>::max(),
                where + ".shape: not [N, K] with positive multiples of 16");
        const uint64_t rin  = as_uint(need(obj, "rot_in", where), where + ".rot_in");
        const uint64_t rout = as_uint(need(obj, "rot_out", where), where + ".rot_out");
        require(is_pow2(rin) && r.shape[1] % rin == 0, where + ".rot_in: not a power of two dividing K");
        require(is_pow2(rout) && r.shape[0] % rout == 0, where + ".rot_out: not a power of two dividing N");
        r.rot_in  = static_cast<uint32_t>(rin);
        r.rot_out = static_cast<uint32_t>(rout);
        dom::element si = need(obj, "sign_in", where);
        if (!si.is_null()) {
            r.sign_in     = as_string(si, where + ".sign_in");
            r.has_sign_in = true;
        }
        require(r.has_sign_in == (r.rot_in > 1), where + ".sign_in: must be non-null iff rot_in > 1");
        if (r.kind == FitqStorageKind::Packed) {
            require(as_string(need(obj, "tile_order", where), where + ".tile_order") == "input_major",
                    where + ".tile_order: must be input_major");
        }
    } else if (r.kind == FitqStorageKind::Int8Row || r.kind == FitqStorageKind::PackedRow) {
        require(r.shape.size() == 2 && r.shape[0] >= 1 && r.shape[1] >= 1, where + ".shape: not [R, d]");
    } else if (r.kind == FitqStorageKind::Exact) {
        r.exact_dtype_raw = as_string(need(obj, "dtype", where), where + ".dtype");
        for (const auto& i : kExactDTypes) {
            if (i.name == r.exact_dtype_raw) r.exact_dtype = i.dtype;
        }
        require(r.exact_dtype != FitqExactDType::Unknown, where + ": unknown dtype '" + r.exact_dtype_raw + "'");
        require(numel >= 1, where + ".shape: no elements");
    } else if (r.kind == FitqStorageKind::Signs) {
        r.signs_n                = as_uint(need(obj, "n", where), where + ".n");
        const uint64_t block     = as_uint(need(obj, "block", where), where + ".block");
        require(r.shape.size() == 1 && r.shape[0] == r.signs_n && r.signs_n >= 1 &&
                    r.signs_n <= std::numeric_limits<uint32_t>::max(),
                where + ": n must equal shape[0] >= 1");
        require(is_pow2(block) && r.signs_n % block == 0, where + ".block: not a power of two dividing n");
        r.signs_block = static_cast<uint32_t>(block);
    }
    return r;
}

void check_plain_filename(const std::string& fn, const std::string& where) {
    const bool ok = !fn.empty() && fn != "." && fn != ".." && std::all_of(fn.begin(), fn.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '.' ||
               c == '-';
    });
    require(ok, where + ": '" + fn + "' is not a plain file name");
}

std::string index_name_for(const std::string& first_shard) {
    std::string stem = first_shard.substr(0, first_shard.size() - std::strlen(".safetensors"));
    // "<stem>-00001-of-00004" -> "<stem>"
    constexpr size_t kSuffix = 15;
    if (stem.size() > kSuffix && stem[stem.size() - kSuffix] == '-' && stem.compare(stem.size() - 9, 4, "-of-") == 0) {
        stem.resize(stem.size() - kSuffix);
    }
    return stem + ".safetensors.index.json";
}

float f32_from_le(const uint8_t* p) noexcept {
    float f = 0.0f;
    std::memcpy(&f, p, 4);
    return f;
}

void check_sign_tail(const std::vector<uint8_t>& words, uint64_t n, const std::string& where) {
    if (n % 32 == 0) return;
    uint32_t last = 0;
    std::memcpy(&last, words.data() + words.size() - 4, 4);
    require((last >> (n % 32)) == 0, where + ": non-zero unused sign bits");
}

// ----------------------------------------------------------------------------
// Ring geometry & decode
// ----------------------------------------------------------------------------

// MSB-first `n` bits (1..32) starting at bit `pos` of the coarse stream; `pos + n` must not exceed it.
uint32_t read_bits(const uint32_t* w, uint32_t pos, uint32_t n) noexcept {
    const uint32_t i = pos >> 5, off = pos & 31u;
    uint64_t       v = static_cast<uint64_t>(w[i]) << 32;
    if (off + n > 32u) v |= w[i + 1];
    return static_cast<uint32_t>((v << off) >> (64u - n));
}

uint32_t fine_word(const uint32_t* wf, uint32_t t, uint32_t f_bits) noexcept {
    switch (f_bits) {
        case 1: return (wf[t >> 3] >> (t & 7u)) & 0x01010101u;
        case 2: return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
        case 3: {
            const uint32_t* u = wf + 3u * (t >> 3);
            const uint32_t  s = t & 7u;
            // A half-group tail only has u0/u1 and only addresses s0..s3.
            if (s < 6u) return (u[s >> 1] >> (3u * (s & 1u))) & 0x07070707u;
            if (s == 6u) return ((u[0] >> 6) & 0x03030303u) | ((u[1] >> 4) & 0x04040404u);
            return ((u[1] >> 7) & 0x01010101u) | ((u[2] >> 5) & 0x06060606u);
        }
        case 4: return (wf[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
        default: return 0u;
    }
}

inline uint32_t nib_fold(uint32_t x) noexcept { return x - 15u * ((x >> 4) & 0x0F0F0F0Fu); }

uint32_t coarse_word(Fitq2Family fam, uint32_t A, uint32_t B, uint32_t q) noexcept {
    switch (fam) {
        case Fitq2Family::V16Lin:  return (A >> (2u * q)) & 0x03030303u;
        case Fitq2Family::V16Tern: return ((A - ((A >> 1) & 0x55555555u)) >> (2u * q)) & 0x03030303u;
        case Fitq2Family::U4V8:    return (A >> (4u * q)) & 0x0F0F0F0Fu;
        case Fitq2Family::Q2:      return nib_fold(q == 0 ? A : B);
        case Fitq2Family::Q3:      return nib_fold(A) + (B & 0x0F0F0F0Fu);
        case Fitq2Family::Q4:      return nib_fold(A) + nib_fold(B);
    }
    return 0u;
}

// ----------------------------------------------------------------------------
// Matrix helpers
// ----------------------------------------------------------------------------

// Decodes an input-major `[K/16, N/16, W]` packed payload into a row-major `[N, K]` code matrix.
void decode_packed_matrix(Fitq2CodeType code, const uint32_t* words, uint64_t N, uint64_t K, uint8_t* q) noexcept {
    const uint32_t W = fitq2_code_spec(code)->W;
    uint8_t        tile[256];
    for (uint64_t kt = 0; kt < K / 16; ++kt) {
        for (uint64_t nt = 0; nt < N / 16; ++nt) {
            fitq2_decode_tile(code, words + (kt * (N / 16) + nt) * W, tile);
            for (uint32_t r = 0; r < 16; ++r) std::memcpy(q + (nt * 16 + r) * K + kt * 16, tile + r * 16, 16);
        }
    }
}

// W = diag(s_out) had_out W~ had_in diag(s_in), in fp64, rounded once to fp32.
void unrotate_in_place(std::vector<float>* mat, uint64_t N, uint64_t K, uint32_t rot_in,
                       const std::vector<uint32_t>& s_in, uint32_t rot_out, const std::vector<uint32_t>& s_out) {
    if (rot_in <= 1 && rot_out <= 1) return;
    auto neg = [](const std::vector<uint32_t>& b, uint64_t i) { return ((b[i >> 5] >> (i & 31u)) & 1u) != 0u; };
    std::vector<double> m(mat->begin(), mat->end());
    if (rot_in > 1) {
        for (uint64_t r = 0; r < N; ++r) {
            fitq_hadamard_f64(m.data() + r * K, K, rot_in);
            for (uint64_t c = 0; c < K; ++c) {
                if (neg(s_in, c)) m[r * K + c] = -m[r * K + c];
            }
        }
    }
    if (rot_out > 1) {
        std::vector<double> col(N);
        for (uint64_t c = 0; c < K; ++c) {
            for (uint64_t r = 0; r < N; ++r) col[r] = m[r * K + c];
            fitq_hadamard_f64(col.data(), N, rot_out);
            for (uint64_t r = 0; r < N; ++r) m[r * K + c] = neg(s_out, r) ? -col[r] : col[r];
        }
    }
    for (size_t i = 0; i < m.size(); ++i) (*mat)[i] = static_cast<float>(m[i]);
}

std::vector<uint32_t> to_words(const std::vector<uint8_t>& bytes) {
    std::vector<uint32_t> w(bytes.size() / 4);
    if (!w.empty()) std::memcpy(w.data(), bytes.data(), w.size() * 4);
    return w;
}

std::vector<float> read_row_scales(const Fitq2Checkpoint& ck, const Fitq2TensorRecord& rec) {
    std::vector<uint8_t> raw;
    if (Status s = ck.read_part_bytes(rec, "scale", &raw); !s.ok()) throw Fitq2Error(s.code, s.message);
    std::vector<float> out(raw.size() / 2);
    for (size_t i = 0; i < out.size(); ++i) {
        uint16_t h = 0;
        std::memcpy(&h, raw.data() + 2 * i, 2);
        require((h & 0x7C00u) != 0x7C00u && (h & 0x7FFFu) != 0u,
                "tensor '" + rec.name + "': row scale is zero or non-finite");
        out[i] = fitq_f16_to_f32(h);
    }
    return out;
}

std::vector<uint8_t> read_part_or_throw(const Fitq2Checkpoint& ck, const Fitq2TensorRecord& rec, const char* part) {
    std::vector<uint8_t> out;
    if (Status s = ck.read_part_bytes(rec, part, &out); !s.ok()) throw Fitq2Error(s.code, s.message);
    return out;
}

const Fitq2TensorRecord& record_of_kind(const Fitq2Checkpoint& ck, const std::string& name, FitqStorageKind kind) {
    const Fitq2TensorRecord* r = ck.find_tensor(name);
    if (r == nullptr) throw Fitq2Error(ErrorCode::InvalidArgument, "no tensor '" + name + "'");
    if (r->kind != kind) {
        throw Fitq2Error(ErrorCode::InvalidArgument, "tensor '" + name + "' has kind " + r->kind_raw);
    }
    return *r;
}

std::vector<float> unrotate_record(const Fitq2Checkpoint& ck, const Fitq2TensorRecord& rec, std::vector<float> mat) {
    std::vector<uint32_t> s_in, s_out;
    if (rec.rot_in > 1) {
        if (Status s = ck.read_signs_bits(rec.sign_in, &s_in); !s.ok()) throw Fitq2Error(s.code, s.message);
    }
    if (rec.rot_out > 1) s_out = to_words(read_part_or_throw(ck, rec, "out_signs"));
    unrotate_in_place(&mat, rec.shape[0], rec.shape[1], rec.rot_in, s_in, rec.rot_out, s_out);
    return mat;
}

} // namespace

// ============================================================================
// Codes & ring geometry
// ============================================================================

Fitq2CodeType fitq2_parse_code_type(std::string_view name) noexcept {
    for (const auto& sp : kFitq2CodeSpecs) {
        if (name == sp.name) return sp.type;
    }
    return Fitq2CodeType::Unknown;
}

bool fitq2_is_legacy_v1_code(std::string_view name) noexcept {
    for (std::string_view c : {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"}) {
        if (name == c) return true;
    }
    return false;
}

uint32_t fitq2_ring_coarse_words(Fitq2CodeType code, uint32_t nvals) noexcept {
    const Fitq2CodeSpec* sp = fitq2_code_spec(code);
    if (sp == nullptr || nvals == 0 || nvals > 256 || nvals % 32 != 0 || (sp->V == 16 && nvals % 64 != 0)) return 0;
    const uint32_t ns = nvals / sp->V;
    if (ns * sp->kS_c < sp->L || ns % 4 != 0) return 0;
    return (ns * sp->kS_c + 31) / 32;
}

uint32_t fitq2_ring_fine_words(Fitq2CodeType code, uint32_t nvals) noexcept {
    if (fitq2_ring_coarse_words(code, nvals) == 0) return 0;
    const Fitq2CodeSpec* sp = fitq2_code_spec(code);
    const uint32_t       ns = nvals / sp->V;
    switch (sp->f_bits) {
        case 1: return (ns + 7) / 8;
        case 2: return ns / 4;
        case 3: return (3 * ns + 7) / 8;
        case 4: return ns / 2;
        default: return 0;
    }
}

uint32_t fitq2_ring_words(Fitq2CodeType code, uint32_t nvals) noexcept {
    return fitq2_ring_coarse_words(code, nvals) + fitq2_ring_fine_words(code, nvals);
}

uint32_t fitq2_packedrow_stride_words(Fitq2CodeType code, uint32_t d) noexcept {
    const Fitq2CodeSpec* sp = fitq2_code_spec(code);
    if (sp == nullptr || d == 0 || d % 32 != 0 || (sp->V == 16 && d % 64 != 0)) return 0;
    const uint32_t tail = d % 256;
    const uint32_t tw   = tail ? fitq2_ring_words(code, tail) : 0;
    if (tail && tw == 0) return 0;
    const uint64_t words = static_cast<uint64_t>(d / 256) * sp->W + tw;
    return words <= std::numeric_limits<uint32_t>::max() ? static_cast<uint32_t>(words) : 0;
}

bool fitq2_check_pad_bits(Fitq2CodeType code, const uint32_t* words, uint32_t nvals) noexcept {
    const uint32_t wc = fitq2_ring_coarse_words(code, nvals);
    if (wc == 0 || words == nullptr) return false;
    const Fitq2CodeSpec* sp   = fitq2_code_spec(code);
    const uint32_t       wf   = fitq2_ring_fine_words(code, nvals);
    const uint32_t       ns   = nvals / sp->V;
    const uint32_t       cpad = 32 * wc - ns * sp->kS_c;
    if (cpad > 0 && (words[wc - 1] & ((1u << cpad) - 1u)) != 0u) return false;
    if (ns % 8 == 4) {
        if (sp->f_bits == 1 && (words[wc + wf - 1] & 0xF0F0F0F0u) != 0u) return false;
        if (sp->f_bits == 3 && ((words[wc + wf - 2] | words[wc + wf - 1]) & 0xC0C0C0C0u) != 0u) return false;
    }
    return true;
}

void fitq2_decode_ring(Fitq2CodeType code, const uint32_t* words, uint32_t nvals, uint8_t* q_out) noexcept {
    const uint32_t wc = fitq2_ring_coarse_words(code, nvals);
    if (wc == 0) {
        if (q_out != nullptr) std::memset(q_out, 0, nvals);
        return;
    }
    const Fitq2CodeSpec* sp = fitq2_code_spec(code);
    const uint32_t       ns = nvals / sp->V;
    const uint32_t       B  = ns * sp->kS_c;
    const uint32_t       L  = sp->L;
    for (uint32_t t = 0; t < ns; ++t) {
        // Tail-biting window of L bits ending at (t + 1) * kS_c (B >= L by ring validity).
        const uint32_t start = ((t + 1) * sp->kS_c + B - L) % B;
        uint32_t       s;
        if (start + L <= B) {
            s = read_bits(words, start, L);
        } else {
            const uint32_t head = B - start;
            s = (read_bits(words, start, head) << (L - head)) | read_bits(words, 0, L - head);
        }
        const uint32_t A  = s * kK0[t & 3u];
        const uint32_t Bw = s * kK1[t & 3u];
        const uint32_t f  = sp->f_bits ? fine_word(words + wc, t, sp->f_bits) : 0u;
        for (uint32_t q = 0; q < sp->V / 4; ++q) {
            const uint32_t cw = coarse_word(sp->family, A, Bw, q);
            for (uint32_t e = 0; e < 4; ++e) {
                const uint32_t c  = (cw >> (8 * e)) & 0xFFu;
                const uint32_t fv = sp->f_bits ? ((f >> (8 * e)) & 0xFFu) : 0u;
                q_out[t * sp->V + 4 * q + e] = static_cast<uint8_t>(sp->sc * c + sp->delta * fv);
            }
        }
    }
}

// ============================================================================
// Block-128 A8 reference
// ============================================================================

uint32_t fitq2_effective_a8_block(uint32_t K, uint32_t a8_block_size) noexcept {
    if (a8_block_size == 0 || K == 0) return K;
    const uint32_t p2 = K & (~K + 1u);
    return std::min(a8_block_size, p2);
}

void fitq2_quantize_a8_b128_ref(const float* x_f32, uint32_t K, uint32_t rot_in, const uint32_t* sign_in_bits,
                                uint32_t a8_block_size, int8_t* a_i8_out, float* scale_blk_out,
                                float* weighted_suma_out) noexcept {
    std::vector<float> x(K);
    fitq_apply_rot_in_f32(x_f32, x.data(), K, rot_in, sign_in_bits);
    const uint32_t b    = fitq2_effective_a8_block(K, a8_block_size);
    const int      mode = std::fegetround();
    std::fesetround(FE_TONEAREST);
    float wsa = 0.0f;
    for (uint32_t j = 0; j < (b ? K / b : 0); ++j) {
        const float* blk  = x.data() + static_cast<size_t>(j) * b;
        float        amax = 1e-8f;
        for (uint32_t i = 0; i < b; ++i) amax = std::max(amax, std::fabs(blk[i]));
        const float s_inv = 127.0f / amax;
        const float scale = amax / 127.0f;
        int32_t     sum_a = 0;
        for (uint32_t i = 0; i < b; ++i) {
            const float   r = std::clamp(std::nearbyintf(blk[i] * s_inv), -127.0f, 127.0f);
            const int32_t a = static_cast<int32_t>(r);
            a_i8_out[static_cast<size_t>(j) * b + i] = static_cast<int8_t>(a);
            sum_a += a;
        }
        if (scale_blk_out) scale_blk_out[j] = scale;
        wsa += scale * static_cast<float>(sum_a);
    }
    std::fesetround(mode);
    if (weighted_suma_out) *weighted_suma_out = wsa;
}

void fitq2_matmul_a8_b128_ref(const float* x_f32, uint32_t M, uint32_t N, uint32_t K, FitqStorageKind kind,
                              Fitq2CodeType code, float unit, const void* payload, const float* s_row_f32,
                              uint32_t rot_in, const uint32_t* sign_in_bits, uint32_t rot_out,
                              const uint32_t* out_signs_bits, uint32_t a8_block_size, float* y_f32_out) {
    const bool packed = kind == FitqStorageKind::Packed;
    if ((!packed && kind != FitqStorageKind::Plain8) || (packed && fitq2_code_spec(code) == nullptr)) return;

    const size_t         nk = static_cast<size_t>(N) * K;
    std::vector<uint8_t> q(nk);
    if (packed) {
        decode_packed_matrix(code, static_cast<const uint32_t*>(payload), N, K, q.data());
    } else {
        std::memcpy(q.data(), payload, nk);
    }
    const float    centre = packed ? fitq2_code_spec(code)->centre : 128.0f;
    const uint32_t b      = fitq2_effective_a8_block(K, a8_block_size);
    const uint32_t nb     = b ? K / b : 0;

    std::vector<int8_t> a(K);
    std::vector<float>  scale(nb), y_rot(N);
    for (uint32_t m = 0; m < M; ++m) {
        float wsa = 0.0f;
        fitq2_quantize_a8_b128_ref(x_f32 + static_cast<size_t>(m) * K, K, rot_in, sign_in_bits, a8_block_size,
                                   a.data(), scale.data(), &wsa);
        for (uint32_t r = 0; r < N; ++r) {
            const uint8_t* row = q.data() + static_cast<size_t>(r) * K;
            float          acc = 0.0f;
            for (uint32_t j = 0; j < nb; ++j) {
                int32_t dot = 0;
                for (uint32_t i = j * b; i < (j + 1) * b; ++i) dot += static_cast<int32_t>(row[i]) * a[i];
                acc += scale[j] * static_cast<float>(dot);
            }
            const float gain = packed ? s_row_f32[r] * unit : s_row_f32[r];
            y_rot[r] = gain * (acc - centre * wsa);
        }
        fitq_apply_rot_out_inv_f32(y_rot.data(), y_f32_out + static_cast<size_t>(m) * N, N, rot_out, out_signs_bits);
    }
}

// ============================================================================
// weights_sha256
// ============================================================================

Status fitq2_compute_weights_sha256_from_manifest(std::string_view manifest_json, std::string* out_hex) {
    if (out_hex == nullptr) return Status::Err(ErrorCode::InvalidArgument, "FITQ2: null out_hex");
    return guarded([&] {
        dom::parser            parser;
        simdjson::padded_string json(manifest_json.data(), manifest_json.size());
        dom::element           doc = parser.parse(json);
        refuse_duplicate_keys(doc);
        dom::object root = as_object(doc, "manifest");
        dom::object meta = as_object(need(root, "meta", "manifest"), "meta");
        *out_hex = weights_sha256_hex(as_object(need(meta, "tensor_sha256", "meta"), "meta.tensor_sha256"),
                                      as_object(need(root, "tensors", "manifest"), "tensors"));
    });
}

// ============================================================================
// Fitq2Checkpoint
// ============================================================================

Fitq2Checkpoint::~Fitq2Checkpoint() { close_fds(); }

void Fitq2Checkpoint::close_fds() noexcept {
    for (int fd : shard_fds_) {
        if (fd >= 0) ::close(fd);
    }
    shard_fds_.clear();
}

Fitq2Checkpoint::Fitq2Checkpoint(Fitq2Checkpoint&& other) noexcept { *this = std::move(other); }

Fitq2Checkpoint& Fitq2Checkpoint::operator=(Fitq2Checkpoint&& other) noexcept {
    if (this == &other) return *this;
    close_fds();
    dir_                 = std::move(other.dir_);
    manifest_path_       = std::move(other.manifest_path_);
    snapshot_            = std::move(other.snapshot_);
    activation_route_    = std::move(other.activation_route_);
    a8_block_size_       = other.a8_block_size_;
    signature_sha256_    = std::move(other.signature_sha256_);
    weights_sha256_      = std::move(other.weights_sha256_);
    model_type_          = std::move(other.model_type_);
    model_config_sha256_ = std::move(other.model_config_sha256_);
    model_config_json_   = std::move(other.model_config_json_);
    is_partial_          = other.is_partial_;
    is_trimmed_          = other.is_trimmed_;
    names_               = std::move(other.names_);
    drafter_             = std::move(other.drafter_);
    shards_              = std::move(other.shards_);
    shard_fds_           = std::move(other.shard_fds_);
    other.shard_fds_.clear();
    tensors_ = std::move(other.tensors_);
    return *this;
}

Status Fitq2Checkpoint::open(const std::string& path, Fitq2Checkpoint* out, const Fitq2OpenOptions& opts) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "FITQ2: null out pointer");
    return guarded([&] {
        Fitq2Checkpoint ck;
        std::error_code ec;
        fs::path        manifest(path);
        if (fs::is_directory(manifest, ec)) manifest /= kManifestName;
        require(manifest.filename() == kManifestName,
                "expected a FITQ 2.0 folder or " + std::string(kManifestName) + ", got '" + path + "'");
        const fs::path dir = manifest.has_parent_path() ? manifest.parent_path() : fs::path(".");
        ck.dir_            = dir.string();
        ck.manifest_path_  = manifest.string();

        const std::string       text = read_text_file(ck.manifest_path_, kMaxManifestBytes);
        simdjson::padded_string json(text);
        dom::parser             parser;
        require(text.size() <= simdjson::SIMDJSON_MAXSIZE_BYTES, "manifest too large");
        dom::element doc = parser.parse(json);
        refuse_duplicate_keys(doc);

        dom::object root  = as_object(doc, "manifest");
        size_t      nkeys = 0;
        for (auto kv : root) {
            require(kv.key == "format" || kv.key == "meta" || kv.key == "tensors" || kv.key == "tile_order" ||
                        kv.key == "version",
                    "unknown top-level key '" + std::string(kv.key) + "'");
            ++nkeys;
        }
        require(nkeys == 5, "manifest must have exactly format/meta/tensors/tile_order/version");
        require(as_string(need(root, "format", "manifest"), "format") == "FITQ", "format != 'FITQ'");
        dom::element version = need(root, "version", "manifest");
        require(version.is_int64() && int64_t(version) == 2, "unsupported container version (expected 2)");
        require(as_string(need(root, "tile_order", "manifest"), "tile_order") == "input_major",
                "tile_order != 'input_major'");

        dom::object meta    = as_object(need(root, "meta", "manifest"), "meta");
        dom::object tensors = as_object(need(root, "tensors", "manifest"), "tensors");
        require(tensors.begin() != tensors.end(), "tensors: empty");

        // ---- meta ----
        ck.snapshot_ = member(meta, "snapshot") ? as_string(*member(meta, "snapshot"), "meta.snapshot") : "2.0";
        require(ck.snapshot_ == "2.0" || ck.snapshot_ == "2.0-dev", "unsupported meta.snapshot " + ck.snapshot_);
        ck.activation_route_ = opt_string(meta, "activation_route");
        require(!member(meta, "sizes") && !member(meta, "stats"), "meta.sizes / meta.stats are forbidden");

        dom::object names = as_object(need(meta, "names", "meta"), "meta.names");
        size_t      nn    = 0;
        for (auto kv : names) {
            const std::string v = as_string(kv.value, "meta.names");
            require(!v.empty(), "meta.names: empty string");
            if (kv.key == "layers") ck.names_.layers = v;
            else if (kv.key == "experts") ck.names_.experts = v;
            else if (kv.key == "embedding") ck.names_.embedding = v;
            else if (kv.key == "head") ck.names_.head = v;
            else refuse("meta.names: unknown key '" + std::string(kv.key) + "'");
            ++nn;
        }
        require(nn == 4, "meta.names: requires embedding, experts, head, layers");

        if (auto rf = member(meta, "required_features")) {
            require(rf->is_array(), "meta.required_features: not a list");
            for (dom::element f : dom::array(*rf)) {
                refuse("unsupported required feature '" + as_string(f, "meta.required_features") + "'");
            }
        }
        if (auto oe = member(meta, "optional_extensions")) as_object(*oe, "meta.optional_extensions");

        dom::element partial = need(meta, "partial", "meta");
        ck.is_partial_       = !partial.is_null();
        if (ck.is_partial_) {
            require(opts.allow_partial, "meta.partial is non-null (partial checkpoint refused)");
            dom::object p = as_object(partial, "meta.partial");
            require(need(p, "layers", "meta.partial").is_array(), "meta.partial.layers: not a list");
        }
        if (auto trim = member(meta, "trim"); trim && !trim->is_null()) {
            require(opts.allow_trim, "meta.trim is non-null (trimmed checkpoint refused)");
            ck.is_trimmed_ = true;
        }

        if (auto a8 = member(meta, "a8_block_size")) {
            if (a8->is_null()) {
                ck.a8_block_size_ = 0;
            } else {
                const uint64_t b = as_uint(*a8, "meta.a8_block_size");
                require(is_pow2(b) && b >= 16 && b <= (1u << 30), "meta.a8_block_size: not null or a power of 2 >= 16");
                ck.a8_block_size_ = static_cast<uint32_t>(b);
            }
        }

        // ---- integrity keys ----
        ck.signature_sha256_ = as_string(need(meta, "signature", "meta"), "meta.signature");
        ck.weights_sha256_   = as_string(need(meta, "weights_sha256", "meta"), "meta.weights_sha256");
        require(is_hex64(ck.signature_sha256_) && is_hex64(ck.weights_sha256_),
                "meta.signature / meta.weights_sha256: not 64 lowercase hex digits");
        dom::object tsha = as_object(need(meta, "tensor_sha256", "meta"), "meta.tensor_sha256");

        if (opts.verify_signature) {
            const size_t at     = locate_signature(json);
            std::string  zeroed = text;
            zeroed.replace(at, 64, 64, '0');
            require(fitq_sha256_hex(zeroed.data(), zeroed.size()) == ck.signature_sha256_,
                    "meta.signature mismatch");
        }
        if (opts.verify_weights_sha256) {
            require(weights_sha256_hex(tsha, tensors) == ck.weights_sha256_, "meta.weights_sha256 mismatch");
        }

        // ---- shards ----
        dom::element shards = need(meta, "shards", "meta");
        require(shards.is_array(), "meta.shards: not a list");
        std::set<std::string> shard_names;
        for (dom::element se : dom::array(shards)) {
            dom::object so = as_object(se, "meta.shards[]");
            for (auto kv : so) {
                require(kv.key == "file" || kv.key == "bytes" || kv.key == "data_offset" || kv.key == "sha256" ||
                            kv.key == "group",
                        "meta.shards[]: unknown key '" + std::string(kv.key) + "'");
            }
            Fitq2ShardInfo s;
            s.file = as_string(need(so, "file", "meta.shards[]"), "meta.shards[].file");
            check_plain_filename(s.file, "meta.shards[].file");
            require(s.file.size() > 12 && s.file.ends_with(".safetensors"), "shard is not a .safetensors file");
            require(shard_names.insert(s.file).second, "duplicate shard '" + s.file + "'");
            s.bytes       = as_uint(need(so, "bytes", "meta.shards[]"), "meta.shards[].bytes");
            s.data_offset = as_uint(need(so, "data_offset", "meta.shards[]"), "meta.shards[].data_offset");
            s.sha256      = as_string(need(so, "sha256", "meta.shards[]"), "meta.shards[].sha256");
            require(is_hex64(s.sha256), "meta.shards[].sha256: not 64 lowercase hex digits");
            s.group = opt_string(so, "group");
            s.path  = (dir / s.file).string();
            require(s.bytes > 0 && s.bytes % kShardAlign == 0, s.file + ": size is not a 16 KiB multiple");
            require(s.data_offset % kAlign == 0 && s.data_offset < s.bytes, s.file + ": bad data_offset");
            ck.shards_.push_back(std::move(s));
        }
        require(!ck.shards_.empty(), "meta.shards: empty");

        std::vector<std::map<std::string, SafetensorsTensorInfo>> st(ck.shards_.size());
        for (size_t i = 0; i < ck.shards_.size(); ++i) {
            const Fitq2ShardInfo& s = ck.shards_[i];
            Fd                    fd(s.path);
            require(regular_file_size(fd.fd, s.path) == s.bytes, s.file + ": size differs from manifest");
            SafetensorsIndex idx;
            if (Status status = SafetensorsIndex::load_file_header(s.path, &idx); !status.ok()) {
                throw Fitq2Error(status.code, status.message);
            }
            require(idx.files().at(0).data_offset == s.data_offset, s.file + ": data_offset differs from manifest");
            for (const auto& t : idx.tensors()) {
                if (t.name == "__fitq_shard_pad" || t.name.starts_with("__fitq_pad_")) continue;
                st[i].emplace(t.name, t);
            }
            ck.shard_fds_.push_back(-1);
            ck.shard_fds_.back() = fd.release();
        }

        // ---- tensor records ----
        std::map<std::string, std::string> weight_map;
        for (auto kv : tensors) {
            const std::string name(kv.key);
            const std::string where = "tensors['" + name + "']";
            dom::object       obj   = as_object(kv.value, where);
            Fitq2TensorRecord rec   = parse_record(name, obj, ck.shards_.size());

            auto sha = member(tsha, name);
            require(sha && sha->is_string(), "meta.tensor_sha256: missing '" + name + "'");
            rec.tensor_sha256 = std::string(std::string_view(*sha));
            require(is_hex64(rec.tensor_sha256), "meta.tensor_sha256['" + name + "']: bad digest");

            dom::object parts = as_object(need(obj, "parts", where), where + ".parts");
            size_t      np    = 0;
            for (auto p : parts) {
                (void)p;
                ++np;
            }
            const std::vector<PartSpec> want = expected_parts(rec, where);
            require(np == want.size(), where + ".parts: wrong set of parts");
            for (const PartSpec& w : want) {
                const std::string st_name = as_string(need(parts, w.logical, where + ".parts"), where + ".parts");
                require(st_name == w.st_name, where + ": part '" + w.logical + "' names '" + st_name + "'");
                const auto it = st[rec.shard].find(st_name);
                require(it != st[rec.shard].end(), where + ": '" + st_name + "' missing from its shard");
                const SafetensorsTensorInfo& t = it->second;
                require(safetensors_dtype_name(t.dtype) == w.st_dtype && t.shape == w.shape && t.nbytes() == w.nbytes,
                        where + ": '" + st_name + "' dtype/shape/size does not match the record");
                const bool aligned_part = w.logical != "data" && w.logical != "bits" && w.logical != "out_signs";
                require((!aligned_part && w.nbytes < kAlign) || t.file_offset % kAlign == 0,
                        where + ": '" + st_name + "' is not 256-byte aligned");
                require(weight_map.emplace(st_name, ck.shards_[rec.shard].file).second,
                        where + ": '" + st_name + "' claimed twice");
                rec.parts[w.logical] = Fitq2PartRef{st_name, rec.shard, t.file_offset, w.nbytes, t.dtype};
            }
            ck.tensors_.emplace(name, std::move(rec));
        }
        size_t tsha_count = 0;
        for (auto kv : tsha) {
            (void)kv;
            ++tsha_count;
        }
        require(tsha_count == ck.tensors_.size(), "meta.tensor_sha256: names differ from tensors");
        size_t st_count = 0;
        for (const auto& m : st) st_count += m.size();
        require(st_count == weight_map.size(), "shards contain tensors not listed in the manifest");

        // ---- model.safetensors.index.json ----
        {
            const std::string idx_name = index_name_for(ck.shards_.front().file);
            const std::string idx_text = read_text_file((dir / idx_name).string(), kMaxManifestBytes);
            dom::parser       ip;
            simdjson::padded_string ij(idx_text);
            dom::element      idoc = ip.parse(ij);
            refuse_duplicate_keys(idoc);
            dom::object wm = as_object(need(as_object(idoc, idx_name), "weight_map", idx_name), "weight_map");
            size_t      n  = 0;
            for (auto kv : wm) {
                const auto it = weight_map.find(std::string(kv.key));
                require(it != weight_map.end() && kv.value.is_string() && std::string_view(kv.value) == it->second,
                        idx_name + ": weight_map does not match the manifest");
                ++n;
            }
            require(n == weight_map.size(), idx_name + ": weight_map does not match the manifest");
        }

        // ---- value rules cheap enough to run on open (s_row, sign words) ----
        std::vector<uint8_t> buf;
        for (const auto& [name, rec] : ck.tensors_) {
            auto load = [&](const Fitq2PartRef& p) {
                buf.resize(static_cast<size_t>(p.nbytes));
                pread_exact(ck.shard_fds_[p.shard_idx], buf.data(), p.nbytes, p.file_offset);
            };
            if (auto it = rec.parts.find("s_row"); it != rec.parts.end()) {
                load(it->second);
                for (size_t i = 0; i < buf.size(); i += 4) {
                    require(std::isnormal(f32_from_le(buf.data() + i)),
                            "tensor '" + name + "': s_row is zero, subnormal or non-finite");
                }
            }
            if (auto it = rec.parts.find("out_signs"); it != rec.parts.end()) {
                load(it->second);
                check_sign_tail(buf, rec.shape[0], name);
            }
            if (rec.kind == FitqStorageKind::Signs) {
                load(rec.parts.at("bits"));
                check_sign_tail(buf, rec.signs_n, name);
            }
            if (rec.has_sign_in) {
                const Fitq2TensorRecord* s = ck.find_tensor(rec.sign_in);
                require(s != nullptr && s->kind == FitqStorageKind::Signs && s->signs_n == rec.shape[1] &&
                            s->signs_block == rec.rot_in,
                        "tensor '" + name + "': sign_in '" + rec.sign_in + "' does not match");
            }
        }

        // ---- source_files ----
        if (auto sf = member(meta, "source_files"); sf && opts.verify_source_files) {
            std::vector<uint8_t> scratch;
            for (auto kv : as_object(*sf, "meta.source_files")) {
                const std::string fn(kv.key);
                const std::string where = "meta.source_files['" + fn + "']";
                check_plain_filename(fn, where);
                require(fn != kManifestName && !fn.ends_with(".safetensors") &&
                            !fn.ends_with(".safetensors.index.json") && !fn.ends_with(".fitq") &&
                            !fn.ends_with(".fitq.shard"),
                        where + ": not a non-weights file");
                dom::object    e     = as_object(kv.value, where);
                const uint64_t bytes = as_uint(need(e, "bytes", where), where);
                const std::string want = as_string(need(e, "sha256", where), where);
                const std::string fp   = (dir / fn).string();
                Fd                fd(fp);
                require(regular_file_size(fd.fd, fp) == bytes, where + ": size mismatch");
                Sha256Stream sha;
                hash_file_range(fd.fd, 0, bytes, &scratch, &sha);
                require(sha.hex() == want, where + ": sha256 mismatch");
            }
        }

        // ---- model & drafter provenance ----
        if (auto m = member(meta, "model"); m && !m->is_null()) {
            dom::object mo          = as_object(*m, "meta.model");
            ck.model_type_          = opt_string(mo, "model_type");
            ck.model_config_sha256_ = opt_string(mo, "config_sha256");
            if (auto cfg = member(mo, "config"); cfg && cfg->is_object()) {
                ck.model_config_json_ = simdjson::minify(*cfg);
                if (ck.model_type_.empty()) ck.model_type_ = opt_string(dom::object(*cfg), "model_type");
            }
        }
        if (ck.model_config_json_.empty() && fs::is_regular_file(dir / "config.json", ec)) {
            ck.model_config_json_ = read_text_file((dir / "config.json").string(), kMaxConfigBytes);
        }
        if (ck.model_type_.empty() && !ck.model_config_json_.empty()) {
            dom::parser             cp;
            simdjson::padded_string cj(ck.model_config_json_);
            dom::object             c = as_object(cp.parse(cj), "config.json");
            ck.model_type_            = opt_string(c, "model_type");
            if (ck.model_type_.empty()) {
                if (auto tc = member(c, "text_config"); tc && tc->is_object()) {
                    ck.model_type_ = opt_string(dom::object(*tc), "model_type");
                }
            }
        }
        if (auto d = member(meta, "drafter"); d && !d->is_null()) {
            dom::object dobj       = as_object(*d, "meta.drafter");
            ck.drafter_.present    = true;
            ck.drafter_.linear_kind = opt_string(dobj, "linear_kind");
            dom::object tgt        = as_object(need(dobj, "target", "meta.drafter"), "meta.drafter.target");
            ck.drafter_.target_model_type     = opt_string(tgt, "model_type");
            ck.drafter_.target_config_sha256  = opt_string(tgt, "config_sha256");
            ck.drafter_.target_weights_sha256 = opt_string(tgt, "weights_sha256");
        }

        if (opts.verify_tensor_sha256) {
            if (Status s = ck.verify_all_tensor_digests(); !s.ok()) throw Fitq2Error(s.code, s.message);
        }
        *out = std::move(ck);
    });
}

const Fitq2TensorRecord* Fitq2Checkpoint::find_tensor(const std::string& name) const noexcept {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const Fitq2TensorRecord& Fitq2Checkpoint::require_tensor(const std::string& name) const {
    const Fitq2TensorRecord* r = find_tensor(name);
    if (r == nullptr) throw std::runtime_error("FITQ2: no tensor '" + name + "' in " + manifest_path_);
    return *r;
}

int Fitq2Checkpoint::shard_fd(uint32_t shard_idx) const noexcept {
    return shard_idx < shard_fds_.size() ? shard_fds_[shard_idx] : -1;
}

Status Fitq2Checkpoint::read_part_range(const Fitq2PartRef& part, uint64_t rel_offset, uint64_t nbytes,
                                        void* dst) const {
    if (shard_fd(part.shard_idx) < 0 || rel_offset > part.nbytes || nbytes > part.nbytes - rel_offset ||
        (dst == nullptr && nbytes != 0)) {
        return Status::Err(ErrorCode::InvalidArgument, "FITQ2: bad part range for '" + part.st_name + "'");
    }
    return guarded([&] { pread_exact(shard_fds_[part.shard_idx], dst, nbytes, part.file_offset + rel_offset); });
}

Status Fitq2Checkpoint::read_part(const Fitq2TensorRecord& rec, const std::string& part_name, void* dst) const {
    const auto it = rec.parts.find(part_name);
    if (it == rec.parts.end()) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "FITQ2: tensor '" + rec.name + "' has no part '" + part_name + "'");
    }
    return read_part_range(it->second, 0, it->second.nbytes, dst);
}

Status Fitq2Checkpoint::read_part_bytes(const Fitq2TensorRecord& rec, const std::string& part_name,
                                        std::vector<uint8_t>* out) const {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "FITQ2: null out");
    const auto it = rec.parts.find(part_name);
    out->resize(it == rec.parts.end() ? 0 : static_cast<size_t>(it->second.nbytes));
    return read_part(rec, part_name, out->data());
}

Status Fitq2Checkpoint::verify_tensor_digest(const Fitq2TensorRecord& rec) const {
    return guarded([&] {
        Sha256Stream         sha;
        std::vector<uint8_t> scratch;
        // `rec.parts` is a std::map, i.e. already in the sorted part-name order the digest requires.
        for (const auto& [name, p] : rec.parts) {
            require(shard_fd(p.shard_idx) >= 0, "bad shard index");
            hash_file_range(shard_fds_[p.shard_idx], p.file_offset, p.nbytes, &scratch, &sha);
        }
        require(sha.hex() == rec.tensor_sha256, "tensor_sha256 mismatch for '" + rec.name + "'");
    });
}

Status Fitq2Checkpoint::verify_all_tensor_digests() const {
    for (const auto& [name, rec] : tensors_) {
        if (Status s = verify_tensor_digest(rec); !s.ok()) return s;
    }
    return Status::Ok();
}

Status Fitq2Checkpoint::read_signs_bits(const std::string& name, std::vector<uint32_t>* out) const {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "FITQ2: null out");
    return guarded([&] {
        const Fitq2TensorRecord& r = record_of_kind(*this, name, FitqStorageKind::Signs);
        *out = to_words(read_part_or_throw(*this, r, "bits"));
    });
}

Status Fitq2Checkpoint::decode_packed_rotated_f32(const std::string& name, std::vector<float>* out) const {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "FITQ2: null out");
    return guarded([&] {
        const Fitq2TensorRecord&    r = record_of_kind(*this, name, FitqStorageKind::Packed);
        const uint64_t              N = r.shape[0], K = r.shape[1];
        const std::vector<uint32_t> words = to_words(read_part_or_throw(*this, r, "streams"));
        const std::vector<uint8_t>  srow  = read_part_or_throw(*this, r, "s_row");
        std::vector<uint8_t>        q(static_cast<size_t>(N * K));
        decode_packed_matrix(r.code, words.data(), N, K, q.data());
        out->resize(q.size());
        for (uint64_t i = 0; i < N * K; ++i) {
            (*out)[i] = fitq2_packed_weight_f32(r.code, q[i], r.unit, f32_from_le(srow.data() + 4 * (i / K)));
        }
    });
}

Status Fitq2Checkpoint::decode_packed_original_f32(const std::string& name, std::vector<float>* out) const {
    std::vector<float> rot;
    if (Status s = decode_packed_rotated_f32(name, &rot); !s.ok()) return s;
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "FITQ2: null out");
    return guarded([&] { *out = unrotate_record(*this, *find_tensor(name), std::move(rot)); });
}

Status Fitq2Checkpoint::decode_plain8_rotated_f32(const std::string& name, std::vector<float>* out) const {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "FITQ2: null out");
    return guarded([&] {
        const Fitq2TensorRecord&   r = record_of_kind(*this, name, FitqStorageKind::Plain8);
        const uint64_t             N = r.shape[0], K = r.shape[1];
        const std::vector<uint8_t> u    = read_part_or_throw(*this, r, "u8");
        const std::vector<uint8_t> srow = read_part_or_throw(*this, r, "s_row");
        out->resize(static_cast<size_t>(N * K));
        for (uint64_t i = 0; i < N * K; ++i) {
            (*out)[i] = f32_from_le(srow.data() + 4 * (i / K)) * static_cast<float>(static_cast<int>(u[i]) - 128);
        }
    });
}

Status Fitq2Checkpoint::decode_plain8_original_f32(const std::string& name, std::vector<float>* out) const {
    std::vector<float> rot;
    if (Status s = decode_plain8_rotated_f32(name, &rot); !s.ok()) return s;
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "FITQ2: null out");
    return guarded([&] { *out = unrotate_record(*this, *find_tensor(name), std::move(rot)); });
}

Status Fitq2Checkpoint::decode_int8row_f32(const std::string& name, std::vector<float>* out) const {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "FITQ2: null out");
    return guarded([&] {
        const Fitq2TensorRecord&   r = record_of_kind(*this, name, FitqStorageKind::Int8Row);
        const uint64_t             R = r.shape[0], d = r.shape[1];
        const std::vector<uint8_t> u     = read_part_or_throw(*this, r, "u8");
        const std::vector<float>   scale = read_row_scales(*this, r);
        out->resize(static_cast<size_t>(R * d));
        for (uint64_t i = 0; i < R * d; ++i) {
            (*out)[i] = scale[i / d] * static_cast<float>(static_cast<int>(u[i]) - 128);
        }
    });
}

Status Fitq2Checkpoint::decode_packedrow_f32(const std::string& name, std::vector<float>* out) const {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "FITQ2: null out");
    return guarded([&] {
        const Fitq2TensorRecord& r    = record_of_kind(*this, name, FitqStorageKind::PackedRow);
        const uint64_t           R    = r.shape[0];
        const uint32_t           d    = static_cast<uint32_t>(r.shape[1]);
        const uint32_t           W    = fitq2_code_spec(r.code)->W;
        const uint32_t           full = d / 256, tail = d % 256;
        const uint32_t           stride = fitq2_packedrow_stride_words(r.code, d);
        const std::vector<uint32_t> words = to_words(read_part_or_throw(*this, r, "streams"));
        const std::vector<float>    scale = read_row_scales(*this, r);
        out->resize(static_cast<size_t>(R * d));
        uint8_t q[256];
        for (uint64_t row = 0; row < R; ++row) {
            const uint32_t* rw  = words.data() + row * stride;
            float*          dst = out->data() + row * d;
            for (uint32_t p = 0; p < full + (tail ? 1u : 0u); ++p) {
                const uint32_t  n = p < full ? 256u : tail;
                const uint32_t* w = rw + static_cast<size_t>(p) * W;
                require(p < full || fitq2_check_pad_bits(r.code, w, n),
                        "tensor '" + r.name + "': non-zero tail pad bits");
                fitq2_decode_ring(r.code, w, n, q);
                for (uint32_t j = 0; j < n; ++j) {
                    dst[p * 256u + j] = fitq2_packed_weight_f32(r.code, q[j], r.unit, scale[row]);
                }
            }
        }
    });
}

} // namespace magneto
