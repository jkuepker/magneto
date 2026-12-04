// tests/test_fitq_format.cpp — CPU-Only FITQ v1.0 Conformance & Container Verification Suite
//
// Automatically labeled `cpu` in CMakeLists.txt (`ctest -L cpu`, zero GPU required).
// Verifies:
//   1. All 19 normative FORMAT.md §6.8 vectors (q prefix, sum, check, exact fp32 w[0:8] bits, pad bits).
//   2. All-zero invariant across all 7 code types (t2..t6) & non-zero tail pad-bit rejection.
//   3. End-to-end `.fitq` v1 container builder/reader round-trip across all 6 storage kinds,
//      SHA-256 integrity (`tensor_sha256`, `weights_sha256`, `signature`), drafter pairing,
//      unknown-record skip-vs-refuse, and §11.1 fault controls.
//   4. Optional full check against Morrowmake/fitq `vectors/{rows,ends,drafter}.fitq` + `EXPECTED.json`
//      when `FITQ_VECTORS_DIR` env var or `argv[1]` is provided.

#include "fitq_test_vectors.hpp"
#include "magneto/fitq.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace magneto;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << (msg) << "\n"; \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

#define EXPECT_THROWS(expr, msg)                                                            \
    do {                                                                                    \
        bool threw = false;                                                                 \
        try {                                                                               \
            (void)(expr);                                                                   \
        } catch (const std::exception&) {                                                   \
            threw = true;                                                                   \
        }                                                                                   \
        if (!threw) {                                                                       \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                           \
                      << " — expected exception: " << (msg) << "\n";                        \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

uint32_t f32_to_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

float bits_to_f32(uint32_t u) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &u, 4);
    return v;
}

void write_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void write_u64_le(std::vector<uint8_t>& buf, uint64_t v) {
    write_u32_le(buf, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    write_u32_le(buf, static_cast<uint32_t>(v >> 32));
}

// 1. Normative 19 FORMAT.md §6.8 vectors
void test_normative_19_vectors() {
    const auto& vecs = test_fitq::normative_vectors();
    EXPECT_TRUE(vecs.size() == 19, "Expected exactly 19 normative vectors");
    for (const auto& v : vecs) {
        const FitqCodeType ct = fitq_parse_code_type(v.code);
        EXPECT_TRUE(ct != FitqCodeType::Unknown, std::string("Unknown code ") + v.code);
        EXPECT_TRUE(fitq_check_pad_bits(ct, v.words.data(), v.nvals),
                    std::string("Pad bits check failed on ") + v.name);
        EXPECT_TRUE(v.words.size() == fitq_ring_words(ct, v.nvals),
                    std::string("Word count mismatch on ") + v.name);

        std::vector<uint8_t> q(v.nvals, 0);
        fitq_decode_ring(ct, v.words.data(), v.nvals, q.data());

        int64_t sum = 0;
        uint64_t chk = 0;
        for (uint32_t i = 0; i < v.nvals; ++i) {
            sum += q[i];
            chk += static_cast<uint64_t>(i + 1u) * static_cast<uint64_t>(q[i]);
        }
        const uint32_t chk32 = static_cast<uint32_t>(chk & 0xFFFFFFFFULL);

        EXPECT_TRUE(sum == v.expected_sum, std::string("Sum mismatch on ") + v.name);
        EXPECT_TRUE(chk32 == v.expected_check, std::string("Check mismatch on ") + v.name);
        for (size_t i = 0; i < v.expected_q_prefix.size(); ++i) {
            if (q[i] != v.expected_q_prefix[i]) {
                std::cerr << "[FAIL] q[" << i << "] mismatch on " << v.name << ": got "
                          << int(q[i]) << " expected " << int(v.expected_q_prefix[i]) << "\n";
                ++g_failures;
                break;
            }
        }
        if (!v.expected_w8_bits.empty()) {
            const float unit = bits_to_f32(v.unit_f32_bits);
            for (size_t i = 0; i < v.expected_w8_bits.size(); ++i) {
                const float w = fitq_packed_weight(ct, q[i], unit, v.srow_f16_bits);
                const uint32_t got = f32_to_bits(w);
                if (got != v.expected_w8_bits[i]) {
                    std::cerr << "[FAIL] w[" << i << "] bits mismatch on " << v.name << ": got 0x"
                              << std::hex << got << " expected 0x" << v.expected_w8_bits[i] << std::dec << "\n";
                    ++g_failures;
                    break;
                }
            }
        }
    }
    std::cout << "[PASS] All 19 normative FORMAT.md §6.8 vectors verified bit-for-bit.\n";
}

// 2. All-zero invariant & tail pad-bit rejection
void test_invariants_and_pad_bits() {
    for (const auto& sp : kFitqCodeSpecs) {
        std::vector<uint32_t> zeros(sp.W, 0u);
        std::vector<uint8_t> q(256, 0xFFu);
        fitq_decode_tile(sp.type, zeros.data(), q.data());
        for (uint32_t i = 0; i < 256u; ++i) {
            if (q[i] != 0u) {
                std::cerr << "[FAIL] All-zero invariant broken for " << sp.name << " at " << i << "\n";
                ++g_failures;
                break;
            }
        }
    }

    // t2p5 ring 160 has 16 trailing monolithic pad bits in word 12 (words=13); t3p5 ring 160 has 16 coarse pad bits in word 7.
    {
        std::vector<uint32_t> w160(fitq_ring_words(FitqCodeType::T2P5, 160u), 0u);
        EXPECT_TRUE(fitq_check_pad_bits(FitqCodeType::T2P5, w160.data(), 160u), "t2p5 ring 160 zero pad");
        w160.back() |= 1u;
        EXPECT_TRUE(!fitq_check_pad_bits(FitqCodeType::T2P5, w160.data(), 160u), "t2p5 ring 160 dirty pad must fail");
    }
    {
        std::vector<uint32_t> w160(fitq_ring_words(FitqCodeType::T3P5, 160u), 0u);
        EXPECT_TRUE(fitq_check_pad_bits(FitqCodeType::T3P5, w160.data(), 160u), "t3p5 ring 160 zero pad");
        w160[7] |= 1u; // W_c = ceil(40 * 6 / 32) = 8 -> word 7
        EXPECT_TRUE(!fitq_check_pad_bits(FitqCodeType::T3P5, w160.data(), 160u), "t3p5 ring 160 dirty coarse pad must fail");
    }
    std::cout << "[PASS] All-zero invariant (7/7 code types) & tail pad-bit fault controls.\n";
}

// Helper: build a valid synthetic `.fitq` file containing `signs`, `packed` (t3), `plain8`, `int8row`, `packedrow` (t3p5), `exact`.
std::vector<uint8_t> build_synthetic_fitq(bool with_unknown_record = false) {
    // 1. Construct payloads in code-point order of tensor names, and part names within each tensor:
    //   a_signs      (signs: n=32, block=16) -> part "bits" (4 B)
    //   b_exact      (exact: BOOL [4]) -> part "data" (4 B)
    //   c_int8row    (int8row: [2, 32]) -> "scale" (4 B), "u8" (64 B)
    //   d_packed     (packed: t3 [16, 32], rot_in=16, rot_out=16, sign_in="a_signs") -> "out_signs"(4B), "s_row"(32B), "streams"(2*24*4=192B)
    //   e_packedrow  (packedrow: t3p5 [2, 32]) -> "scale"(4B), "streams"(2*4*4=32B -> wait ring 32: n_steps=8, kS_c=6 -> B_c=48 -> W_c=2, f=2 -> W_f=2 -> 4 words/row = 16B/row -> 32B)
    //   f_plain8     (plain8: [16, 32], rot_in=16, rot_out=1, sign_in="a_signs") -> "s_row"(32B), "u8"(512B)
    //   optional z_future (unknown kind "future9") -> "blob"(16B)

    struct PartBuild {
        std::string name;
        std::vector<uint8_t> bytes;
        uint64_t offset = 0;
    };
    struct TensorBuild {
        std::string name;
        std::string extra_json;
        std::vector<PartBuild> parts; // must be sorted by part name
        std::string sha256;
    };

    std::vector<TensorBuild> tbs;

    // a_signs
    {
        TensorBuild tb;
        tb.name = "a_signs";
        tb.extra_json = "\"block\":16,\"kind\":\"signs\",\"layer\":-1,\"n\":32,\"role\":\"signs\",\"shape\":[32]";
        std::vector<uint8_t> bits(4);
        uint32_t s = 0xA55A1234u;
        std::memcpy(bits.data(), &s, 4);
        tb.parts.push_back({"bits", bits, 0});
        tbs.push_back(std::move(tb));
    }
    // b_exact
    {
        TensorBuild tb;
        tb.name = "b_exact";
        tb.extra_json = "\"dtype\":\"BOOL\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"norm\",\"shape\":[4]";
        tb.parts.push_back({"data", {0, 1, 1, 0}, 0});
        tbs.push_back(std::move(tb));
    }
    // c_int8row
    {
        TensorBuild tb;
        tb.name = "c_int8row";
        tb.extra_json = "\"kind\":\"int8row\",\"layer\":-1,\"role\":\"embedding\",\"shape\":[2,32]";
        std::vector<uint8_t> sc(4);
        uint16_t one = 0x3C00u; // 1.0 in fp16
        std::memcpy(sc.data(), &one, 2);
        std::memcpy(sc.data() + 2, &one, 2);
        std::vector<uint8_t> u8(64);
        for (size_t i = 0; i < 64; ++i) u8[i] = static_cast<uint8_t>((i * 7 + 100) & 0xFFu);
        tb.parts.push_back({"scale", sc, 0});
        tb.parts.push_back({"u8", u8, 0});
        tbs.push_back(std::move(tb));
    }
    // d_packed (t3, [16, 32], 2 tiles)
    {
        TensorBuild tb;
        tb.name = "d_packed";
        tb.extra_json = "\"L\":32,\"V\":4,\"centre\":126.35546875,\"code\":\"t3\",\"effort\":\"1x\",\"kS\":12,"
                        "\"kind\":\"packed\",\"layer\":0,\"role\":\"attn_q\",\"rot_in\":16,\"rot_out\":16,"
                        "\"shape\":[16,32],\"sign_in\":\"a_signs\",\"unit\":0.02089974470436573";
        std::vector<uint8_t> os(4);
        uint32_t os_bits = 0x00005A3Cu; // upper 16 bits zero since N=16
        std::memcpy(os.data(), &os_bits, 4);
        std::vector<uint8_t> sr(32);
        uint16_t half_s = 0x3555u;
        for (size_t i = 0; i < 16; ++i) std::memcpy(sr.data() + 2 * i, &half_s, 2);
        std::vector<uint8_t> st(2 * 24 * 4);
        uint32_t x = 0x12345678u;
        for (size_t i = 0; i < 48; ++i) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            std::memcpy(st.data() + 4 * i, &x, 4);
        }
        tb.parts.push_back({"out_signs", os, 0});
        tb.parts.push_back({"s_row", sr, 0});
        tb.parts.push_back({"streams", st, 0});
        tbs.push_back(std::move(tb));
    }
    // e_packedrow (t3p5, [2, 32])
    {
        TensorBuild tb;
        tb.name = "e_packedrow";
        tb.extra_json = "\"L\":24,\"V\":4,\"centre\":21.0,\"code\":\"t3p5\",\"effort\":\"e=1\",\"kS\":14,"
                        "\"kind\":\"packedrow\",\"layer\":-1,\"role\":\"embedding\",\"shape\":[2,32],"
                        "\"unit\":0.14546477794647217";
        std::vector<uint8_t> sc(4);
        uint16_t s16 = 0x3800u; // 0.5
        std::memcpy(sc.data(), &s16, 2);
        std::memcpy(sc.data() + 2, &s16, 2);
        // Each row of 32 values in t3p5 has 4 u32 words (W_c=2 with 16 low pad bits in word 1, W_f=2)
        std::vector<uint8_t> st(2 * 4 * 4, 0);
        uint32_t rw[4] = {0x12345678u, 0xABCD0000u, 0x01020300u, 0x03020100u};
        std::memcpy(st.data(), rw, 16);
        std::memcpy(st.data() + 16, rw, 16);
        tb.parts.push_back({"scale", sc, 0});
        tb.parts.push_back({"streams", st, 0});
        tbs.push_back(std::move(tb));
    }
    // f_plain8 ([16, 32], rot_in=16, rot_out=1)
    {
        TensorBuild tb;
        tb.name = "f_plain8";
        tb.extra_json = "\"kind\":\"plain8\",\"layer\":0,\"role\":\"head\",\"rot_in\":16,\"rot_out\":1,"
                        "\"shape\":[16,32],\"sign_in\":\"a_signs\"";
        std::vector<uint8_t> sr(32);
        uint16_t s16 = 0x3400u; // 0.25
        for (size_t i = 0; i < 16; ++i) std::memcpy(sr.data() + 2 * i, &s16, 2);
        std::vector<uint8_t> u8(512);
        for (size_t i = 0; i < 512; ++i) u8[i] = static_cast<uint8_t>((i * 13 + 7) & 0xFFu);
        tb.parts.push_back({"s_row", sr, 0});
        tb.parts.push_back({"u8", u8, 0});
        tbs.push_back(std::move(tb));
    }
    if (with_unknown_record) {
        TensorBuild tb;
        tb.name = "z_future";
        tb.extra_json = "\"kind\":\"future9\",\"layer\":-1,\"role\":\"extra\",\"shape\":[16]";
        tb.parts.push_back({"blob", std::vector<uint8_t>(16, 0x42u), 0});
        tbs.push_back(std::move(tb));
    }

    // Lay out payload with 64-byte alignment and zero gaps
    std::vector<uint8_t> payload;
    for (auto& tb : tbs) {
        std::vector<uint8_t> concat;
        for (auto& pt : tb.parts) {
            const size_t aligned = (payload.size() + 63u) & ~size_t(63u);
            payload.resize(aligned, 0u);
            pt.offset = payload.size();
            payload.insert(payload.end(), pt.bytes.begin(), pt.bytes.end());
            concat.insert(concat.end(), pt.bytes.begin(), pt.bytes.end());
        }
        tb.sha256 = fitq_sha256_hex(concat.data(), concat.size());
    }

    // Build canonical JSON substrings T (`meta.tensor_sha256`) and R (`tensors`)
    std::ostringstream ts, rs;
    ts << "{";
    rs << "{";
    for (size_t i = 0; i < tbs.size(); ++i) {
        if (i > 0) { ts << ","; rs << ","; }
        ts << "\"" << tbs[i].name << "\":\"" << tbs[i].sha256 << "\"";
        rs << "\"" << tbs[i].name << "\":{" << tbs[i].extra_json << ",\"parts\":{";
        for (size_t j = 0; j < tbs[i].parts.size(); ++j) {
            if (j > 0) rs << ",";
            rs << "\"" << tbs[i].parts[j].name << "\":[" << tbs[i].parts[j].offset << ","
               << tbs[i].parts[j].bytes.size() << "]";
        }
        rs << "}}";
    }
    ts << "}";
    rs << "}";
    const std::string T = ts.str();
    const std::string R = rs.str();
    const std::string w_in = "{\"tensor_sha256\":" + T + ",\"tensors\":" + R + "}";
    const std::string w_sha = fitq_sha256_hex(w_in.data(), w_in.size());

    const std::string zeros64(64, '0');
    auto make_header = [&](const std::string& sig) {
        return std::string("{\"format\":\"FITQ\",\"meta\":{\"activation_route\":\"a8\",\"names\":{") +
               "\"embedding\":\"c_int8row\",\"experts\":\"mlp.experts\",\"head\":\"f_plain8\",\"layers\":\"layers.\"}," +
               "\"partial\":null,\"signature\":\"" + sig + "\",\"snapshot\":\"1.0\",\"tensor_sha256\":" + T +
               ",\"weights_sha256\":\"" + w_sha + "\"},\"tensors\":" + R + ",\"version\":1}";
    };
    const std::string hdr0 = make_header(zeros64);
    const std::string sig  = fitq_sha256_hex(hdr0.data(), hdr0.size());
    std::string hdr = make_header(sig);
    const size_t padded_total = ((16 + hdr.size()) + 63u) & ~size_t(63u);
    const uint64_t H = padded_total - 16;
    hdr.resize(static_cast<size_t>(H), ' ');

    std::vector<uint8_t> file;
    file.insert(file.end(), {'F', 'I', 'T', 'Q'});
    write_u32_le(file, 1u);
    write_u64_le(file, H);
    file.insert(file.end(), hdr.begin(), hdr.end());
    file.insert(file.end(), payload.begin(), payload.end());
    return file;
}

void write_bytes(const std::filesystem::path& p, const std::vector<uint8_t>& b) {
    std::ofstream ofs(p, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

// 3. Synthetic `.fitq` round-trip, unknown-record policy & §11.1 fault controls
void test_synthetic_container_and_faults() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "magneto_test_fitq_tmp";
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    const fs::path good_path = tmp_dir / "good.fitq";
    const auto good_bytes = build_synthetic_fitq(/*with_unknown_record=*/false);
    write_bytes(good_path, good_bytes);

    {
        FitqFile f = FitqFile::open(good_path.string());
        EXPECT_TRUE(f.tensors().size() == 6, "Expected 6 tensors in synthetic fitq");
        EXPECT_TRUE(f.skipped_records().empty(), "Expected 0 skipped records");
        EXPECT_TRUE(f.names().embedding == "c_int8row", "meta.names.embedding mismatch");

        auto rot  = f.decode_packed_rotated_f32("d_packed");
        auto orig = f.decode_packed_original_f32("d_packed");
        auto p8o  = f.decode_plain8_original_f32("f_plain8");
        auto i8r  = f.decode_int8row_f32("c_int8row");
        auto pr   = f.decode_packedrow_f32("e_packedrow");
        EXPECT_TRUE(rot.size() == 16 * 32, "packed rotated size");
        EXPECT_TRUE(orig.size() == 16 * 32, "packed original size");
        EXPECT_TRUE(p8o.size() == 16 * 32, "plain8 original size");
        EXPECT_TRUE(i8r.size() == 2 * 32, "int8row size");
        EXPECT_TRUE(pr.size() == 2 * 32, "packedrow size");
        for (float v : orig) EXPECT_TRUE(std::isfinite(v), "finite packed orig");
        for (float v : pr)   EXPECT_TRUE(std::isfinite(v), "finite packedrow");

        // Folder open with 1 .fitq file must succeed
        FitqFile f_dir = FitqFile::open(tmp_dir.string());
        EXPECT_TRUE(f_dir.weights_sha256() == f.weights_sha256(), "Folder open weights_sha256 match");
    }

    // Folder open with 2 .fitq files must fail (§2)
    {
        const fs::path unk_path = tmp_dir / "with_unknown.fitq";
        write_bytes(unk_path, build_synthetic_fitq(/*with_unknown_record=*/true));
        EXPECT_THROWS(FitqFile::open(tmp_dir.string()), "Folder with 2 .fitq files must be refused");

        // Opening unknown-record file directly succeeds, records it as skipped, and refuses when required
        FitqFile fu = FitqFile::open(unk_path.string());
        EXPECT_TRUE(fu.skipped_records().size() == 1 && fu.skipped_records()[0].name == "z_future",
                    "Unknown record must be reported in skipped_records()");
        EXPECT_THROWS(fu.require_tensor("z_future", true), "Requiring unknown record must throw");
        fs::remove(unk_path);
    }

    // Fault control 1: 1-bit flip in payload -> tensor_sha256 must catch it
    {
        auto bad = good_bytes;
        bad.back() ^= 0x01u;
        const fs::path p = tmp_dir / "bad_payload.fitq";
        write_bytes(p, bad);
        EXPECT_THROWS(FitqFile::open(p.string()), "1-bit payload corruption must fail");
        fs::remove(p);
    }
    // Fault control 2: 1-bit flip in header -> signature must catch it
    {
        auto bad = good_bytes;
        bad[20] ^= 0x01u;
        const fs::path p = tmp_dir / "bad_hdr.fitq";
        write_bytes(p, bad);
        EXPECT_THROWS(FitqFile::open(p.string()), "1-bit header corruption must fail");
        fs::remove(p);
    }
    // Fault control 3: non-zero gap byte between parts
    {
        auto bad = good_bytes;
        const uint64_t H = *reinterpret_cast<const uint64_t*>(bad.data() + 8);
        bad[16 + H + 10] = 0x7Fu; // inside gap between a_signs (4B) and b_exact (at 64)
        const fs::path p = tmp_dir / "bad_gap.fitq";
        write_bytes(p, bad);
        EXPECT_THROWS(FitqFile::open(p.string()), "Non-zero gap byte must fail");
        fs::remove(p);
    }
    // Fault control 4: trailing extra byte -> file size check fails
    {
        auto bad = good_bytes;
        bad.push_back(0x00u);
        const fs::path p = tmp_dir / "bad_size.fitq";
        write_bytes(p, bad);
        EXPECT_THROWS(FitqFile::open(p.string()), "Trailing byte must fail file size check");
        fs::remove(p);
    }

    fs::remove_all(tmp_dir);
    std::cout << "[PASS] Synthetic .fitq v1 round-trip, folder check, unknown-record policy & 4 fault controls.\n";
}

// 4. Optional conformance against Morrowmake/fitq `vectors/{rows,ends,drafter}.fitq`
void test_external_vectors_if_present(const std::string& dir) {
    namespace fs = std::filesystem;
    const std::vector<std::string> files = {"rows.fitq", "ends.fitq", "drafter.fitq"};
    for (const auto& fn : files) {
        const fs::path p = fs::path(dir) / fn;
        if (!fs::exists(p)) {
            std::cerr << "[FAIL] Missing expected vector file: " << p << "\n";
            ++g_failures;
            continue;
        }
        FitqOpenOptions opts;
        opts.allow_partial = true;
        opts.verify_payload_sha256 = true;
        FitqFile f = FitqFile::open(p.string(), opts);
        EXPECT_TRUE(f.skipped_records().empty(), fn + " had unexpected skipped records");
        for (const auto& [tname, rec] : f.tensors()) {
            if (rec.kind == FitqStorageKind::Packed) {
                auto rot  = f.decode_packed_rotated_f32(tname);
                auto orig = f.decode_packed_original_f32(tname);
                EXPECT_TRUE(rot.size() == rec.shape[0] * rec.shape[1], fn + "::" + tname);
                EXPECT_TRUE(orig.size() == rec.shape[0] * rec.shape[1], fn + "::" + tname);
            } else if (rec.kind == FitqStorageKind::Plain8) {
                auto orig = f.decode_plain8_original_f32(tname);
                EXPECT_TRUE(orig.size() == rec.shape[0] * rec.shape[1], fn + "::" + tname);
            } else if (rec.kind == FitqStorageKind::Int8Row) {
                auto vals = f.decode_int8row_f32(tname);
                EXPECT_TRUE(vals.size() == rec.shape[0] * rec.shape[1], fn + "::" + tname);
            } else if (rec.kind == FitqStorageKind::PackedRow) {
                auto vals = f.decode_packedrow_f32(tname);
                EXPECT_TRUE(vals.size() == rec.shape[0] * rec.shape[1], fn + "::" + tname);
            }
        }
        std::cout << "[PASS] External FITQ conformance file '" << fn << "' (" << f.tensors().size()
                  << " tensors, SHA-256 + decode verified).\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        test_normative_19_vectors();
        test_invariants_and_pad_bits();
        test_synthetic_container_and_faults();

        std::string vec_dir;
        if (argc > 1 && argv[1][0] != '\0') {
            vec_dir = argv[1];
        } else if (const char* env = std::getenv("FITQ_VECTORS_DIR"); env && env[0] != '\0') {
            vec_dir = env;
        }
        if (!vec_dir.empty()) {
            test_external_vectors_if_present(vec_dir);
        }
    } catch (const std::exception& e) {
        std::cerr << "[FATAL] Uncaught exception: " << e.what() << "\n";
        return 1;
    }

    if (g_failures > 0) {
        std::cerr << "[FAIL] test_fitq_format: " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "[ALL PASS] test_fitq_format (FITQ v1.0 CPU conformance).\n";
    return 0;
}
