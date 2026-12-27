// core/runtime/tests/test_fitq2_format.cpp — CPU conformance tests for the FITQ 2.0 reader.
//
// The 19 decode digests were produced by the upstream independent C99 decoder (`check_spec_20.py`,
// sha256 of the decoded q bytes), not by the code under test.
//
// Upstream `vectors_v2` are used when found: $MAGNETO_FITQ2_VECTORS, /models/magneto/fitq2_vectors, or
// $MAGNETO_SOURCE_DIR/.worktrees/fitq-2-repo/vectors_v2.

#include "magneto/fitq2.hpp"
#include "magneto/model.hpp"

#include <simdjson.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace magneto;

namespace {

int g_checks   = 0;
int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            ++g_failures;                                                                \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                                \
    } while (0)

#define CHECK_OK(expr)                                                                                   \
    do {                                                                                                 \
        const Status st_ = (expr);                                                                       \
        ++g_checks;                                                                                      \
        if (!st_.ok()) {                                                                                 \
            ++g_failures;                                                                                \
            std::fprintf(stderr, "CHECK_OK FAILED %s:%d: %s\n", __FILE__, __LINE__, st_.message.c_str()); \
        }                                                                                                \
    } while (0)

std::string sha(const void* p, size_t n) { return fitq_sha256_hex(p, n); }
std::string sha(const std::string& s) { return sha(s.data(), s.size()); }

bool refused(const Status& s, const char* needle) {
    if (s.ok()) return false;
    if (s.message.find(needle) == std::string::npos) {
        std::fprintf(stderr, "unexpected refusal message: %s\n", s.message.c_str());
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Decode vectors & refusals
// ---------------------------------------------------------------------------

struct Vec {
    const char* code;
    uint32_t    nvals;
    uint32_t    words;
    const char* q_sha256;
};

constexpr Vec kVectors[19] = {
    {"fq0p5", 256, 4, "3429ee2871be9cf87cdd1c86f3bf12aa5a5a8933e323b4ea5754c44c044dfb92"},
    {"fq0p75", 256, 6, "d97f0acf9dcd636e22eb5553d94a9aa2ce1f0b2023a17e0346d8e122a236d624"},
    {"fq1", 256, 8, "f58d5cefb38d2e882c843b8f4ea21bcc358c6765b84bca8da6fae498e023360d"},
    {"fq1p25", 256, 10, "e9d1f5d10a68711ce0cb6c231580ef56aed203aea301e244e657fc2ed954f23f"},
    {"fq1p5", 256, 12, "ac68a90634368983c8dd08d9459e71377a12a6ee95f1bb81f3addd0a9108731b"},
    {"fq1p75", 256, 14, "0c83bae2730eed22f59ef54458fbdeb629446e25dd3ac84178da4b7712319ed8"},
    {"fq2", 256, 16, "7049d735be08f3ce2208a3d3211076409f632a75b0a5a1c4f35c6db107648483"},
    {"fq2p5", 256, 20, "d2317eb2897cf5b9af89a75592897b45fdb4dd0eeff9dec43d2f528ad1418c75"},
    {"fq3", 256, 24, "0058c66473e856b9d54c8195dc0c931c81fb22f7cfaf1d38761be0f9563d1f4c"},
    {"fq3p5", 256, 28, "798bdbc502329de4ac41e9bacbeffd9691695d90c3565417fa54915e96e81f2e"},
    {"fq4", 256, 32, "cba908ecff26861cc2b2bdedc98641d49cd94ed4879a0f7d15ae75f2b3d2a719"},
    {"fq4p5", 256, 36, "74adc82d45f07c60c9f1e33ac646e7d6e338b65bce0f21c4077f7a27842804e7"},
    {"fq5", 256, 40, "0ba037af22e7e1025fd4af23c4683e46b8f0ed85ed41b0f8660612ff1e731531"},
    {"fq5p5", 256, 44, "892e16325c5761d9eb48133cd98d20a2f93f232084a06d7a9d749004bcd7b5b9"},
    {"fq6", 256, 48, "380201c357e5f8a0742edc7ec8ba8c4578319f4aaeea068b0f0fdaf5901e57b2"},
    {"fq0p5", 64, 1, "6f6e39c58139fb66d2374fb37f4b732f423dbe9e19f4aeb404494c4409065ff9"},
    {"fq0p75", 192, 5, "44c68b1d8cd41f1409eec85ea46790b77e29981dd08e1b97cc035f883e8da16c"},
    {"fq1", 160, 5, "2fb0bd800db4ff216d639ca9058fae43e4e0f7e21d44414fb47e3c29cbdae29c"},
    {"fq5p5", 128, 22, "f367341652c530b82572198630069d21bce4b85b72ecce73c287349c3d2fc0fa"},
};

std::vector<uint32_t> golden_words(const Vec& v, Fitq2CodeType code) {
    std::vector<uint32_t> w(fitq2_ring_words(code, v.nvals));
    for (size_t i = 0; i < w.size(); ++i) {
        const std::string h = sha("fitq20-golden:" + std::string(v.code) + ":" + std::to_string(v.nvals) + ":" +
                                  std::to_string(i));
        for (int b = 0; b < 4; ++b) {
            w[i] |= static_cast<uint32_t>(std::stoul(h.substr(static_cast<size_t>(2 * b), 2), nullptr, 16)) << (8 * b);
        }
    }
    const Fitq2CodeSpec* sp   = fitq2_code_spec(code);
    const uint32_t       wc   = fitq2_ring_coarse_words(code, v.nvals);
    const uint32_t       cpad = 32 * wc - (v.nvals / sp->V) * sp->kS_c;
    if (cpad > 0 && wc > 0) w[wc - 1] &= ~((1u << cpad) - 1u);
    return w;
}

void test_decode_vectors() {
    for (const Vec& v : kVectors) {
        const Fitq2CodeType code = fitq2_parse_code_type(v.code);
        CHECK(code != Fitq2CodeType::Unknown);
        CHECK(fitq2_ring_words(code, v.nvals) == v.words);
        const std::vector<uint32_t> w = golden_words(v, code);
        CHECK(fitq2_check_pad_bits(code, w.data(), v.nvals));
        std::vector<uint8_t> q(v.nvals);
        fitq2_decode_ring(code, w.data(), v.nvals, q.data());
        const bool match = sha(q.data(), q.size()) == v.q_sha256;
        if (!match) std::fprintf(stderr, "decode mismatch %s/%u\n", v.code, v.nvals);
        CHECK(match);
    }
    for (const Fitq2CodeSpec& sp : kFitq2CodeSpecs) {
        const std::vector<uint32_t> zero(sp.W, 0u);
        uint8_t                     q[256];
        CHECK(fitq2_ring_words(sp.type, 256) == sp.W);
        fitq2_decode_tile(sp.type, zero.data(), q);
        CHECK(std::all_of(q, q + 256, [](uint8_t x) { return x == 0; }));
    }
}

void test_refusals() {
    uint32_t b[24] = {};
    const auto c = [](const char* n) { return fitq2_parse_code_type(n); };
    CHECK(!fitq2_check_pad_bits(c("fq0p5"), b, 32));
    CHECK(!fitq2_check_pad_bits(c("fq0p5"), b, 96));
    b[7] = 1u;
    CHECK(!fitq2_check_pad_bits(c("fq2p5"), b, 96));
    b[7] = 0u;
    b[5] = 1u;
    CHECK(!fitq2_check_pad_bits(c("fq1p75"), b, 96));
    b[5] = 0u;
    CHECK(!fitq2_check_pad_bits(c("fq5"), b, 112));
    // Planted coarse pad bit on an otherwise valid short ring (fq1p25, 8 steps * 10 bits = 80 of 96).
    CHECK(fitq2_check_pad_bits(c("fq1p25"), b, 64));
    b[2] = 1u;
    CHECK(!fitq2_check_pad_bits(c("fq1p25"), b, 64));
    // V=16 width refusals.
    CHECK(fitq2_packedrow_stride_words(c("fq0p5"), 32) == 0);
    CHECK(fitq2_packedrow_stride_words(c("fq0p75"), 96) == 0);
    CHECK(fitq2_packedrow_stride_words(c("fq0p5"), 320) == 5);
    CHECK(fitq2_packedrow_stride_words(c("fq2"), 300) == 0);

    for (const char* legacy : {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"}) {
        CHECK(fitq2_is_legacy_v1_code(legacy));
        CHECK(fitq2_parse_code_type(legacy) == Fitq2CodeType::Unknown);
    }
    CHECK(!fitq2_is_legacy_v1_code("fq2"));
    CHECK(fitq2_parse_code_type("fq7") == Fitq2CodeType::Unknown);
    CHECK(fitq2_parse_code_type("") == Fitq2CodeType::Unknown);
}

void test_weights_sha256_vector() {
    const std::string manifest =
        "{\"meta\":{\"tensor_sha256\":{\"L0.in.q\":\"" + std::string(64, '1') +
        "\",\"model.layers.0.self_attn.q_proj.weight\":\"" + std::string(64, '2') +
        "\"}},\"tensors\":{\"model.layers.0.self_attn.q_proj.weight\":{\"code\":\"fq0p5\",\"effort\":\"1x\","
        "\"kind\":\"packed\",\"layer\":0,\"parts\":{\"s_row\":\"x\"},\"role\":\"attn\",\"rot_in\":16,\"rot_out\":1,"
        "\"shape\":[16,16],\"sign_in\":\"L0.in.q\",\"tile_order\":\"input_major\",\"unit\":0.7529288530349731,"
        "\"shard\":1},\"L0.in.q\":{\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":16,\"parts\":{\"bits\":\"y\"},"
        "\"role\":\"signs\",\"shape\":[16],\"shard\":0}}}";
    std::string got;
    CHECK_OK(fitq2_compute_weights_sha256_from_manifest(manifest, &got));
    CHECK(got == "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57");
}

// ---------------------------------------------------------------------------
// Block-128 A8
// ---------------------------------------------------------------------------

void test_a8_quantizer() {
    CHECK(fitq2_effective_a8_block(4096, 128) == 128);
    CHECK(fitq2_effective_a8_block(48, 128) == 16);
    CHECK(fitq2_effective_a8_block(8192, 0) == 8192);

    std::vector<float> x(256, 0.0f);
    const float        head[8] = {127.0f, 0.5f, 1.5f, 2.5f, -0.5f, -1.5f, -2.5f, -127.0f};
    std::copy(head, head + 8, x.begin());
    std::vector<int8_t> a(256, 99);
    float               scale[2] = {}, wsa = -1.0f;
    fitq2_quantize_a8_b128_ref(x.data(), 256, 1, nullptr, 128, a.data(), scale, &wsa);
    const int want[8] = {127, 0, 2, 2, 0, -2, -2, -127};
    for (int i = 0; i < 8; ++i) CHECK(a[static_cast<size_t>(i)] == want[i]);
    CHECK(std::all_of(a.begin() + 128, a.end(), [](int8_t v) { return v == 0; }));
    CHECK(scale[0] == 1.0f);
    CHECK(scale[1] == 1e-8f / 127.0f);
    CHECK(wsa == 0.0f);
}

// Compares the factored-centre integer GEMM against a direct fp64 product of the rotated weights with the
// dequantized rotated activations.
void check_matmul(FitqStorageKind kind, const char* code_name) {
    constexpr uint32_t N = 32, K = 256, M = 3, B = 16;
    const bool         packed = kind == FitqStorageKind::Packed;
    const auto         code   = fitq2_parse_code_type(code_name);
    std::mt19937       rng(7);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f), pos(0.05f, 0.2f);

    const uint32_t        W = fitq2_code_spec(code)->W;
    std::vector<uint32_t> words((K / 16) * (N / 16) * W);
    std::vector<uint8_t>  u8(N * K);
    for (auto& v : words) v = static_cast<uint32_t>(rng());
    for (auto& v : u8) v = static_cast<uint8_t>(rng());
    std::vector<float> s_row(N), x(M * K), y(M * N);
    for (auto& v : s_row) v = pos(rng);
    for (auto& v : x) v = uni(rng);
    std::vector<uint32_t> s_in(K / 32), s_out(1);
    for (auto& v : s_in) v = static_cast<uint32_t>(rng());
    s_out[0]           = static_cast<uint32_t>(rng());
    const float unit   = 0.125f;
    const float centre = packed ? fitq2_code_spec(code)->centre : 128.0f;

    std::vector<double> w_rot(N * K);
    if (packed) {
        uint8_t q[256];
        for (uint32_t kt = 0; kt < K / 16; ++kt) {
            for (uint32_t nt = 0; nt < N / 16; ++nt) {
                fitq2_decode_tile(code, words.data() + (kt * (N / 16) + nt) * W, q);
                for (uint32_t i = 0; i < 256; ++i) {
                    const uint32_t r = nt * 16 + i / 16, c = kt * 16 + i % 16;
                    w_rot[r * K + c] = (double(q[i]) - double(centre)) * double(unit) * double(s_row[r]);
                }
            }
        }
    } else {
        for (uint32_t i = 0; i < N * K; ++i) w_rot[i] = (double(u8[i]) - 128.0) * double(s_row[i / K]);
    }

    fitq2_matmul_a8_b128_ref(x.data(), M, N, K, kind, code, unit,
                             packed ? static_cast<const void*>(words.data()) : static_cast<const void*>(u8.data()),
                             s_row.data(), B, s_in.data(), B, s_out.data(), 128, y.data());

    for (uint32_t m = 0; m < M; ++m) {
        std::vector<int8_t> a(K);
        float               scale[2], wsa = 0.0f;
        fitq2_quantize_a8_b128_ref(x.data() + m * K, K, B, s_in.data(), 128, a.data(), scale, &wsa);
        std::vector<float> y_rot(N), y_ref(N);
        double             norm = 0.0;
        for (uint32_t r = 0; r < N; ++r) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += w_rot[r * K + k] * double(a[k]) * double(scale[k / 128]);
            y_rot[r] = static_cast<float>(acc);
            norm     = std::max(norm, std::fabs(acc));
        }
        fitq_apply_rot_out_inv_f32(y_rot.data(), y_ref.data(), N, B, s_out.data());
        for (uint32_t r = 0; r < N; ++r) CHECK(std::fabs(double(y_ref[r]) - double(y[m * N + r])) <= 1e-4 * norm);
    }
}

// ---------------------------------------------------------------------------
// Upstream vectors_v2
// ---------------------------------------------------------------------------

fs::path find_vectors() {
    std::vector<fs::path> cands;
    if (const char* e = std::getenv("MAGNETO_FITQ2_VECTORS")) cands.emplace_back(e);
    cands.emplace_back("/models/magneto/fitq2_vectors");
    if (const char* e = std::getenv("MAGNETO_SOURCE_DIR")) {
        cands.emplace_back(fs::path(e) / ".worktrees/fitq-2-repo/vectors_v2");
    }
    for (const auto& c : cands) {
        std::error_code ec;
        if (fs::is_regular_file(c / "EXPECTED.json", ec)) return c;
    }
    return {};
}

std::string sha_f32(const std::vector<float>& v) { return sha(v.data(), v.size() * sizeof(float)); }

void check_golden_entry(const Fitq2Checkpoint& ck, simdjson::dom::object tensors) {
    size_t n = 0;
    for (auto kv : tensors) {
        ++n;
        const std::string      name(kv.key);
        simdjson::dom::element e    = kv.value;
        const std::string_view kind = e["kind"];
        const Fitq2TensorRecord* rec = ck.find_tensor(name);
        CHECK(rec != nullptr);
        if (rec == nullptr) continue;
        CHECK(rec->kind_raw == kind);
        std::vector<float> rot, orig;
        if (kind == "packed" || kind == "plain8") {
            const bool p = kind == "packed";
            CHECK_OK(p ? ck.decode_packed_rotated_f32(name, &rot) : ck.decode_plain8_rotated_f32(name, &rot));
            CHECK_OK(p ? ck.decode_packed_original_f32(name, &orig) : ck.decode_plain8_original_f32(name, &orig));
            CHECK(sha_f32(rot) == std::string_view(e["rotated_f32_sha256"]));
            CHECK(sha_f32(orig) == std::string_view(e["orig_f32_sha256"]));
        } else if (kind == "int8row" || kind == "packedrow") {
            CHECK_OK(kind == "int8row" ? ck.decode_int8row_f32(name, &rot) : ck.decode_packedrow_f32(name, &rot));
            CHECK(sha_f32(rot) == std::string_view(e["values_f32_sha256"]));
        } else if (kind == "signs") {
            std::vector<uint32_t> bits;
            CHECK_OK(ck.read_signs_bits(name, &bits));
            std::vector<uint8_t> u(rec->signs_n);
            for (size_t i = 0; i < u.size() && i / 32 < bits.size(); ++i) {
                u[i] = static_cast<uint8_t>((bits[i / 32] >> (i % 32)) & 1u);
            }
            CHECK(sha(u.data(), u.size()) == std::string_view(e["neg_sha256"]));
        } else {
            std::vector<uint8_t> raw;
            CHECK_OK(ck.read_part_bytes(*rec, "data", &raw));
            CHECK(sha(raw.data(), raw.size()) == std::string_view(e["raw_sha256"]));
        }
    }
    CHECK(n == ck.tensors().size());
}

void test_upstream_vectors() {
    const fs::path dir = find_vectors();
    if (dir.empty()) {
        std::printf("test_fitq2_format: upstream vectors_v2 not found; skipping those checks\n");
        return;
    }
    simdjson::dom::parser  parser;
    simdjson::dom::element doc = parser.load((dir / "EXPECTED.json").string());
    Fitq2OpenOptions       opts;
    opts.verify_tensor_sha256 = true;
    std::string weights;
    for (const char* sub : {"single", "sharded"}) {
        Fitq2Checkpoint ck;
        const Status    st = Fitq2Checkpoint::open((dir / sub).string(), &ck, opts);
        CHECK_OK(st);
        if (!st.ok()) continue;
        simdjson::dom::element entry = doc["files"][sub];
        CHECK(ck.weights_sha256() == std::string_view(entry["weights_sha256"]));
        CHECK(ck.a8_block_size() == 128);
        CHECK(ck.model_type() == "fitq_synthetic_v2");
        CHECK(weights.empty() || weights == ck.weights_sha256());
        weights = ck.weights_sha256();
        check_golden_entry(ck, entry["tensors"]);
    }
    std::error_code ec;
    if (fs::is_directory(dir / "e2e_256x512", ec)) {
        Fitq2Checkpoint ck;
        CHECK_OK(Fitq2Checkpoint::open((dir / "e2e_256x512").string(), &ck, opts));
    }
}

// ---------------------------------------------------------------------------
// Synthetic two-shard checkpoint
// ---------------------------------------------------------------------------

struct StTensor {
    std::string name, dtype, shape, bytes;
};

// Shard with data_offset 4096 and size 16384; tensors on 256-byte boundaries, zero pad tensors between.
std::string make_shard(const std::vector<StTensor>& tensors) {
    constexpr size_t kHeader = 4096 - 8, kData = 16384 - 4096;
    std::string      header = "{", data;
    int              pads   = 0;
    auto             entry  = [&](const std::string& name, const std::string& dt, const std::string& shape, size_t n) {
        if (header.size() > 1) header += ",";
        header += "\"" + name + "\":{\"dtype\":\"" + dt + "\",\"shape\":[" + shape + "],\"data_offsets\":[" +
                  std::to_string(data.size()) + "," + std::to_string(data.size() + n) + "]}";
    };
    auto pad_to = [&](size_t target, const std::string& name) {
        const size_t n = target - data.size();
        entry(name, "U8", std::to_string(n), n);
        data.append(n, '\0');
    };
    for (const auto& t : tensors) {
        if (data.size() % 256 != 0) pad_to((data.size() + 255) / 256 * 256, "__fitq_pad_" + std::to_string(pads++));
        entry(t.name, t.dtype, t.shape, t.bytes.size());
        data += t.bytes;
    }
    pad_to(kData, "__fitq_shard_pad");
    header += "}";
    header.resize(kHeader, ' ');
    std::string out;
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>((kHeader >> (8 * i)) & 0xFFu));
    return out + header + data;
}

void write_file(const fs::path& p, const std::string& bytes) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

template <class T>
std::string raw_bytes(const std::vector<T>& v) {
    return std::string(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
}

std::string hex_of(const std::string& bytes) { return sha(bytes); }

void replace_once(std::string* s, const std::string& from, const std::string& to) {
    const size_t at = s->find(from);
    CHECK(at != std::string::npos);
    if (at != std::string::npos) s->replace(at, from.size(), to);
}

using Mutator = std::function<void(std::string*)>;

// Writes the checkpoint. `mutate` edits the manifest body before `weights_sha256` and `signature` are
// computed, so record-level refusals are reached with otherwise valid integrity keys.
void write_checkpoint(const fs::path& dir, const Mutator& mutate = {}) {
    fs::remove_all(dir);
    fs::create_directories(dir);

    const std::string signs = raw_bytes(std::vector<uint32_t>{0x0000A5C3u});
    const std::string streams = raw_bytes(std::vector<uint32_t>{0x01234567u, 0x89ABCDEFu, 0xDEADBEEFu, 0x0F1E2D3Cu});
    const std::string s_row  = raw_bytes(std::vector<float>(16, 0.5f));
    const std::string norm   = raw_bytes(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
    const std::string table  = std::string(2 * 32, '\x81');
    const std::string scales = raw_bytes(std::vector<uint16_t>{0x3C00u, 0x4000u});

    const std::string shard0 = make_shard({{"L0.in.q.signs", "U32", "1", signs},
                                           {"w.weight.streams", "U32", "1,1,4", streams},
                                           {"w.weight.s_row", "F32", "16", s_row}});
    const std::string shard1 = make_shard(
        {{"norm.weight", "F32", "4", norm}, {"ple.weight.q", "U8", "2,32", table}, {"ple.weight.scales", "F16", "2", scales}});
    write_file(dir / "model-00001-of-00002.safetensors", shard0);
    write_file(dir / "model-00002-of-00002.safetensors", shard1);
    write_file(dir / "model.safetensors.index.json",
               "{\"metadata\":{},\"weight_map\":{\"L0.in.q.signs\":\"model-00001-of-00002.safetensors\","
               "\"w.weight.streams\":\"model-00001-of-00002.safetensors\","
               "\"w.weight.s_row\":\"model-00001-of-00002.safetensors\","
               "\"norm.weight\":\"model-00002-of-00002.safetensors\","
               "\"ple.weight.q\":\"model-00002-of-00002.safetensors\","
               "\"ple.weight.scales\":\"model-00002-of-00002.safetensors\"}}");
    const std::string config = "{\"model_type\":\"qwen4_moe\",\"rms_norm_eps\":1e-06}";
    write_file(dir / "config.json", config);

    auto shard_json = [](const std::string& file, const std::string& bytes) {
        return "{\"bytes\":16384,\"data_offset\":4096,\"file\":\"" + file + "\",\"sha256\":\"" + hex_of(bytes) + "\"}";
    };
    const std::string zero(64, '0');
    std::string       m =
        "{\"format\":\"FITQ\",\"meta\":{\"a8_block_size\":128,\"model\":{\"config_sha256\":\"" + hex_of(config) +
        "\",\"model_type\":\"qwen4_moe\"},\"names\":{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l.\"},"
        "\"partial\":null,\"shards\":[" +
        shard_json("model-00001-of-00002.safetensors", shard0) + "," +
        shard_json("model-00002-of-00002.safetensors", shard1) + "],\"signature\":\"" + zero +
        "\",\"snapshot\":\"2.0\",\"source_files\":{\"config.json\":{\"bytes\":" + std::to_string(config.size()) +
        ",\"sha256\":\"" + hex_of(config) + "\"}},\"tensor_sha256\":{\"L0.in.q\":\"" + hex_of(signs) +
        "\",\"norm.weight\":\"" + hex_of(norm) + "\",\"ple.weight\":\"" + hex_of(scales + table) +
        "\",\"w.weight\":\"" + hex_of(s_row + streams) + "\"},\"weights_sha256\":\"" + zero +
        "\"},\"tensors\":{"
        "\"L0.in.q\":{\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":16,\"parts\":{\"bits\":\"L0.in.q.signs\"},"
        "\"role\":\"signs\",\"shape\":[16],\"shard\":0},"
        "\"norm.weight\":{\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{\"data\":\"norm.weight\"},"
        "\"role\":\"norm\",\"shape\":[4],\"shard\":1},"
        "\"ple.weight\":{\"kind\":\"int8row\",\"layer\":-1,\"parts\":{\"scale\":\"ple.weight.scales\",\"u8\":\"ple.weight.q\"},"
        "\"role\":\"table\",\"shape\":[2,32],\"shard\":1},"
        "\"w.weight\":{\"code\":\"fq0p5\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,"
        "\"parts\":{\"s_row\":\"w.weight.s_row\",\"streams\":\"w.weight.streams\"},\"role\":\"attn\",\"rot_in\":16,"
        "\"rot_out\":1,\"shape\":[16,16],\"shard\":0,\"sign_in\":\"L0.in.q\",\"tile_order\":\"input_major\","
        "\"unit\":0.7529288530349731}"
        "},\"tile_order\":\"input_major\",\"version\":2}";
    if (mutate) mutate(&m);

    std::string weights;
    if (fitq2_compute_weights_sha256_from_manifest(m, &weights).ok()) {
        replace_once(&m, "\"weights_sha256\":\"" + zero, "\"weights_sha256\":\"" + weights);
    }
    const size_t at = m.find("\"signature\":\"" + zero);
    if (at != std::string::npos) m.replace(at + 13, 64, sha(m));
    write_file(dir / "fitq_manifest.json", m);
}

void flip_byte(const fs::path& p, uint64_t offset) {
    std::fstream f(p, std::ios::binary | std::ios::in | std::ios::out);
    f.seekg(static_cast<std::streamoff>(offset));
    char c = 0;
    f.get(c);
    f.seekp(static_cast<std::streamoff>(offset));
    f.put(static_cast<char>(c ^ 1));
}

void edit_file(const fs::path& p, const std::string& from, const std::string& to) {
    std::ifstream in(p, std::ios::binary);
    std::string   s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    replace_once(&s, from, to);
    write_file(p, s);
}

Status open_dir(const fs::path& dir, const Fitq2OpenOptions& opts = {}) {
    Fitq2Checkpoint ck;
    return Fitq2Checkpoint::open(dir.string(), &ck, opts);
}

void test_synthetic_checkpoint() {
    const fs::path dir = fs::temp_directory_path() / ("magneto_fitq2_test_" + std::to_string(::getpid()));
    write_checkpoint(dir);

    Fitq2OpenOptions full;
    full.verify_tensor_sha256 = true;
    Fitq2Checkpoint ck;
    CHECK_OK(Fitq2Checkpoint::open((dir / "fitq_manifest.json").string(), &ck, full));
    CHECK(ck.tensors().size() == 4 && ck.shards().size() == 2);
    CHECK(ck.model_type() == "qwen4_moe");
    CHECK(ck.model_config_json().find("rms_norm_eps") != std::string::npos);
    CHECK(ck.shard_fd(0) >= 0 && ck.shard_fd(2) == -1);

    Fitq2Checkpoint moved(std::move(ck));
    std::vector<float> w;
    CHECK_OK(moved.decode_int8row_f32("ple.weight", &w));
    CHECK(w.size() == 64 && w[0] == 1.0f && w[32] == 2.0f);
    CHECK_OK(moved.decode_packed_original_f32("w.weight", &w));
    CHECK(w.size() == 256);
    CHECK(!moved.decode_int8row_f32("w.weight", &w).ok());
    const Fitq2TensorRecord* rec = moved.find_tensor("w.weight");
    CHECK(rec != nullptr);
    if (rec != nullptr) {
        uint8_t b[4];
        CHECK_OK(moved.read_part_range(rec->parts.at("s_row"), 4, 4, b));
        CHECK(!moved.read_part_range(rec->parts.at("s_row"), 62, 4, b).ok());
    }

    ModelProbe probe;
    CHECK_OK(probe_model(dir.string(), &probe));
    CHECK(probe.kind == CheckpointKind::Fitq2 && probe.arch == ModelArch::Qwen4);
    CHECK(probe.model_type == "qwen4_moe" && probe.root == dir.string());
    probe = ModelProbe{};
    CHECK_OK(probe_model((dir / "fitq_manifest.json").string(), &probe));
    CHECK(probe.kind == CheckpointKind::Fitq2);

    // Planted 1-bit fault in a payload: lazy open succeeds, the digest check refuses it.
    const uint64_t streams_at = moved.find_tensor("w.weight")->parts.at("streams").file_offset;
    flip_byte(dir / "model-00001-of-00002.safetensors", streams_at);
    CHECK(refused(open_dir(dir, full), "tensor_sha256 mismatch"));
    Fitq2Checkpoint lazy;
    CHECK_OK(Fitq2Checkpoint::open(dir.string(), &lazy));
    CHECK(!lazy.verify_tensor_digest(*lazy.find_tensor("w.weight")).ok());
    CHECK_OK(lazy.verify_tensor_digest(*lazy.find_tensor("norm.weight")));

    // Manifest tampering after signing.
    write_checkpoint(dir);
    edit_file(dir / "fitq_manifest.json", "\"effort\":\"1x\"", "\"effort\":\"2x\"");
    CHECK(refused(open_dir(dir), "signature mismatch"));
    Fitq2OpenOptions nosig;
    nosig.verify_signature = false;
    CHECK(refused(open_dir(dir, nosig), "weights_sha256 mismatch"));

    write_checkpoint(dir);
    edit_file(dir / "config.json", "qwen4_moe", "qwen4_moX");
    CHECK(refused(open_dir(dir), "sha256 mismatch"));
    Fitq2OpenOptions nosrc;
    nosrc.verify_source_files = false;
    CHECK_OK(open_dir(dir, nosrc));

    auto expect = [&](const std::string& from, const std::string& to, const char* needle) {
        write_checkpoint(dir, [&](std::string* m) { replace_once(m, from, to); });
        CHECK(refused(open_dir(dir), needle));
    };
    expect("\"code\":\"fq0p5\"", "\"code\":\"t4\"", "legacy FITQ 1.0 code");
    expect("\"kind\":\"int8row\"", "\"kind\":\"nvfp4\"", "unknown or retired kind");
    expect("\"a8_block_size\":128", "\"a8_block_size\":24", "a8_block_size");
    expect("\"a8_block_size\":128", "\"a8_block_size\":128,\"a8_block_size\":128", "duplicate JSON key");
    expect("\"partial\":null", "\"partial\":{\"layers\":[0]}", "partial");
    expect("\"partial\":null", "\"partial\":null,\"trim\":{\"layers\":1}", "trim");
    expect("\"partial\":null", "\"partial\":null,\"required_features\":[\"zzz\"]", "required feature");
    expect("\"head\":\"h\",", "", "meta.names");
    expect("\"version\":2", "\"version\":1", "version");

    write_checkpoint(dir, [](std::string* m) { replace_once(m, "\"a8_block_size\":128", "\"a8_block_size\":null"); });
    Fitq2Checkpoint whole;
    CHECK_OK(Fitq2Checkpoint::open(dir.string(), &whole));
    CHECK(whole.a8_block_size() == 0);

    fs::remove_all(dir);
}

} // namespace

int main() {
    test_decode_vectors();
    test_refusals();
    test_weights_sha256_vector();
    test_a8_quantizer();
    check_matmul(FitqStorageKind::Packed, "fq2");
    check_matmul(FitqStorageKind::Packed, "fq6");
    check_matmul(FitqStorageKind::Plain8, "fq4");
    test_upstream_vectors();
    test_synthetic_checkpoint();
    std::printf("test_fitq2_format: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
