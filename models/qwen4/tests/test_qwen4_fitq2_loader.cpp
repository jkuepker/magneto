// models/qwen4/tests/test_qwen4_fitq2_loader.cpp — CPU-only unit & property tests for Qwen4 FITQ 2.0:
//   1. `fitq2_slice`: `input_major` [K/16, N/16, W] Replicate, Cols, single-window & multi-window Rows
//      across all 15 `fq0p5..fq6` tile widths W, FP32 `s_row` (4 B/row), FP16 `scale` (2 B/row for int8row),
//      `out_signs`, `sign_in`, Plain8, Exact, and alignment refusals.
//   2. `Qwen4Config::load_fitq2` & `resolve_qwen4_fitq2_paths` (embedded config, sibling fallback, a8_block_size).
//   3. `build_qwen4_fitq2_plan` (TP=1/2, heterogeneous experts, packed/plain8/exact linears, visual & MTP skipping)
//      and `PleHostTables::load_fitq2` (`exact` BF16, `int8row`, and `packedrow`).

#include "magneto/fitq2.hpp"
#include "qwen4/config.hpp"
#include "qwen4/ple_host.hpp"
#include "qwen4/weights_fitq2.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace magneto;
using namespace magneto::qwen4;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            ++g_fail;                                                                       \
        }                                                                                   \
    } while (0)

#define CHECK_OK(st)                                                                                            \
    do {                                                                                                        \
        const Status st__ = (st);                                                                               \
        if (!st__.ok()) {                                                                                       \
            std::fprintf(stderr, "CHECK_OK FAILED %s:%d: %s\n", __FILE__, __LINE__, st__.message.c_str());      \
            ++g_fail;                                                                                           \
        }                                                                                                       \
    } while (0)

// Executes a `FitqStridedCopy` sequence from `src` bytes into a contiguous output vector.
std::vector<uint8_t> exec_copies(const std::vector<uint8_t>& src, const std::vector<FitqStridedCopy>& copies) {
    std::vector<uint8_t> dst;
    dst.reserve(size_t(FitqSlice::sum(copies)));
    for (const auto& c : copies) {
        for (uint64_t r = 0; r < c.runs; ++r) {
            const uint64_t off = c.src_off + r * c.src_stride;
            CHECK(off + c.run_bytes <= src.size());
            if (off + c.run_bytes <= src.size()) {
                dst.insert(dst.end(), src.begin() + std::ptrdiff_t(off),
                           src.begin() + std::ptrdiff_t(off + c.run_bytes));
            }
        }
    }
    return dst;
}

uint32_t tile_tag(uint64_t kt, uint64_t nt, uint64_t w) noexcept {
    return static_cast<uint32_t>(((kt & 0xFFFu) << 20) | ((nt & 0xFFFu) << 8) | (w & 0xFFu));
}

// Builds a tagged `input_major` `[K/16, N/16, W]` u32 tensor as raw bytes.
std::vector<uint8_t> make_tagged_input_major(uint64_t N, uint64_t K, uint32_t W) {
    const uint64_t       k_tiles = K / 16u;
    const uint64_t       n_tiles = N / 16u;
    std::vector<uint32_t> words(size_t(k_tiles * n_tiles * W));
    for (uint64_t kt = 0; kt < k_tiles; ++kt) {
        for (uint64_t nt = 0; nt < n_tiles; ++nt) {
            for (uint32_t w = 0; w < W; ++w) {
                words[size_t((kt * n_tiles + nt) * W + w)] = tile_tag(kt, nt, w);
            }
        }
    }
    std::vector<uint8_t> bytes(words.size() * 4u);
    std::memcpy(bytes.data(), words.data(), bytes.size());
    return bytes;
}

std::vector<uint8_t> make_tagged_f32_srow(uint64_t N) {
    std::vector<float> f(static_cast<size_t>(N));
    for (uint64_t i = 0; i < N; ++i) f[size_t(i)] = float(i) * 0.25f + 1.0f;
    std::vector<uint8_t> bytes(f.size() * 4u);
    std::memcpy(bytes.data(), f.data(), bytes.size());
    return bytes;
}

std::vector<uint8_t> make_tagged_u32_signs(uint64_t n) {
    const uint64_t        nw = (n + 31u) / 32u;
    std::vector<uint32_t> u(static_cast<size_t>(nw));
    for (uint64_t i = 0; i < nw; ++i) u[size_t(i)] = static_cast<uint32_t>(0xA5000000u ^ (i * 0x10101u + 7u));
    std::vector<uint8_t> bytes(u.size() * 4u);
    std::memcpy(bytes.data(), u.data(), bytes.size());
    return bytes;
}

// ==========================================================================================================
// 1. `fitq2_slice` property & unit tests
// ==========================================================================================================
void test_fitq2_slice_packed_all_codes() {
    // Sweep every FITQ 2.0 code width W (fq0p5..fq6: W = 4..48).
    for (uint32_t ci = 0; ci < kFitq2NumCodeTypes; ++ci) {
        const Fitq2CodeSpec& sp = kFitq2CodeSpecs[ci];
        const uint32_t       W  = sp.W;
        const uint64_t       N  = 512;
        const uint64_t       K  = 256;

        FitqSliceGeom g{};
        g.kind           = FitqStorageKind::Packed;
        g.words_per_tile = W;
        g.rows           = N;
        g.cols           = K;
        g.rot_in         = 128;
        g.rot_out        = 128;

        const auto pay_src = make_tagged_input_major(N, K, W);
        const auto sr_src  = make_tagged_f32_srow(N);
        const auto os_src  = make_tagged_u32_signs(N);
        const auto si_src  = make_tagged_u32_signs(K);

        // --- Replicate ---
        {
            FitqSlice sl;
            CHECK_OK(fitq2_slice(g, FitqSplit::Replicate, {}, 2, 1, &sl));
            CHECK(sl.rows == N && sl.cols == K);
            CHECK(sl.payload.size() == 1u && sl.payload[0].runs == 1u);
            CHECK(sl.payload_bytes() == (K / 16u) * (N / 16u) * W * 4u);
            CHECK(sl.s_row_bytes() == N * 4u); // FP32 s_row!
            CHECK(sl.out_signs_bytes() == (N / 32u) * 4u);
            CHECK(sl.sign_in_bytes() == (K / 32u) * 4u);
            CHECK(exec_copies(pay_src, sl.payload) == pay_src);
            CHECK(exec_copies(sr_src, sl.s_row) == sr_src);
            CHECK(exec_copies(os_src, sl.out_signs) == os_src);
            CHECK(exec_copies(si_src, sl.sign_in) == si_src);
        }

        // --- Cols (TP=2): MUST be ONE contiguous run in `input_major`! ---
        for (uint32_t rk = 0; rk < 2; ++rk) {
            FitqSlice sl;
            CHECK_OK(fitq2_slice(g, FitqSplit::Cols, {}, 2, rk, &sl));
            const uint64_t Kl   = K / 2u;
            const uint64_t col0 = rk * Kl;
            CHECK(sl.rows == N && sl.cols == Kl);
            CHECK(sl.payload.size() == 1u && sl.payload[0].runs == 1u);
            CHECK(sl.s_row_bytes() == N * 4u); // s_row kept whole (FP32)
            CHECK(sl.out_signs_bytes() == (N / 32u) * 4u);
            CHECK(sl.sign_in_bytes() == (Kl / 32u) * 4u);

            const auto got_pay = exec_copies(pay_src, sl.payload);
            const auto* words  = reinterpret_cast<const uint32_t*>(got_pay.data());
            for (uint64_t kt = 0; kt < Kl / 16u; ++kt) {
                for (uint64_t nt = 0; nt < N / 16u; ++nt) {
                    for (uint32_t w = 0; w < W; ++w) {
                        const uint32_t got  = words[(kt * (N / 16u) + nt) * W + w];
                        const uint32_t want = tile_tag(col0 / 16u + kt, nt, w);
                        CHECK(got == want);
                    }
                }
            }
            CHECK(exec_copies(sr_src, sl.s_row) == sr_src);
            CHECK(exec_copies(os_src, sl.out_signs) == os_src);
            const auto got_si = exec_copies(si_src, sl.sign_in);
            CHECK(std::memcmp(got_si.data(), si_src.data() + (col0 / 32u) * 4u, (Kl / 32u) * 4u) == 0);
        }

        // --- Single-window Rows (TP=2) ---
        for (uint32_t rk = 0; rk < 2; ++rk) {
            FitqSlice sl;
            CHECK_OK(fitq2_slice(g, FitqSplit::Rows, {}, 2, rk, &sl));
            const uint64_t Nl = N / 2u;
            const uint64_t r0 = rk * Nl;
            CHECK(sl.rows == Nl && sl.cols == K);
            CHECK(sl.payload.size() == 1u && sl.payload[0].runs == K / 16u);
            CHECK(sl.s_row_bytes() == Nl * 4u);
            CHECK(sl.out_signs_bytes() == (Nl / 32u) * 4u);
            CHECK(sl.sign_in_bytes() == (K / 32u) * 4u);

            const auto got_pay = exec_copies(pay_src, sl.payload);
            const auto* words  = reinterpret_cast<const uint32_t*>(got_pay.data());
            for (uint64_t kt = 0; kt < K / 16u; ++kt) {
                for (uint64_t nt = 0; nt < Nl / 16u; ++nt) {
                    for (uint32_t w = 0; w < W; ++w) {
                        const uint32_t got  = words[(kt * (Nl / 16u) + nt) * W + w];
                        const uint32_t want = tile_tag(kt, r0 / 16u + nt, w);
                        CHECK(got == want);
                    }
                }
            }
            const auto got_sr = exec_copies(sr_src, sl.s_row);
            CHECK(std::memcmp(got_sr.data(), sr_src.data() + r0 * 4u, Nl * 4u) == 0);
            const auto got_os = exec_copies(os_src, sl.out_signs);
            CHECK(std::memcmp(got_os.data(), os_src.data() + (r0 / 32u) * 4u, (Nl / 32u) * 4u) == 0);
            CHECK(exec_copies(si_src, sl.sign_in) == si_src);
        }
    }
}

void test_fitq2_slice_multi_window_rows_property() {
    // Property test: multi-window `Rows` (gate_up `[I, I]` and GDN in_proj_qkv `[Q, K, V]`) on `input_major`.
    struct Case {
        uint64_t                   N;
        uint64_t                   K;
        uint32_t                   W;
        uint32_t                   rot_out;
        std::vector<FitqRowWindow> wins;
    };
    const std::vector<Case> cases = {
        // gate_up: 2 windows of 256 (local 128 each, rot_out = 128)
        {512, 256, 32, 128, {{0, 256}, {256, 256}}},
        // GDN in_proj_qkv: 3 windows [256, 256, 512] (local [128, 128, 256], rot_out = 128)
        {1024, 256, 40, 128, {{0, 256}, {256, 256}, {512, 512}}},
        // Unrotated output with 3 non-uniform windows [32, 64, 96] (local [16, 32, 48], rot_out = 1)
        {192, 128, 48, 1, {{0, 32}, {32, 64}, {96, 96}}},
    };

    for (const auto& tc : cases) {
        FitqSliceGeom g{};
        g.kind           = FitqStorageKind::Packed;
        g.words_per_tile = tc.W;
        g.rows           = tc.N;
        g.cols           = tc.K;
        g.rot_in         = 128;
        g.rot_out        = tc.rot_out;

        const auto pay_src = make_tagged_input_major(tc.N, tc.K, tc.W);
        const auto sr_src  = make_tagged_f32_srow(tc.N);
        const auto os_src  = make_tagged_u32_signs(tc.N);

        // TP=1: contiguous windows covering [0, N) MUST collapse into 1 contiguous copy!
        {
            FitqSlice sl;
            CHECK_OK(fitq2_slice(g, FitqSplit::Rows, tc.wins, 1, 0, &sl));
            CHECK(sl.rows == tc.N && sl.cols == tc.K);
            CHECK(sl.payload.size() == 1u && sl.payload[0].runs == 1u);
            CHECK(exec_copies(pay_src, sl.payload) == pay_src);
            CHECK(exec_copies(sr_src, sl.s_row) == sr_src);
            if (tc.rot_out > 1u) CHECK(exec_copies(os_src, sl.out_signs) == os_src);
        }

        // TP=2: every rank's destination buffer MUST be exact `input_major [K/16, N_local/16, W]`!
        for (uint32_t rk = 0; rk < 2; ++rk) {
            FitqSlice sl;
            CHECK_OK(fitq2_slice(g, FitqSplit::Rows, tc.wins, 2, rk, &sl));
            std::vector<uint64_t> gt_rows;
            for (const auto& w : tc.wins) {
                const uint64_t n  = w.rows / 2u;
                const uint64_t r0 = w.first + rk * n;
                for (uint64_t i = 0; i < n; ++i) gt_rows.push_back(r0 + i);
            }
            const uint64_t Nl = gt_rows.size();
            CHECK(sl.rows == Nl && sl.cols == tc.K);
            CHECK(sl.payload_bytes() == (tc.K / 16u) * (Nl / 16u) * tc.W * 4u);
            CHECK(sl.s_row_bytes() == Nl * 4u);

            const auto  got_pay = exec_copies(pay_src, sl.payload);
            const auto* words   = reinterpret_cast<const uint32_t*>(got_pay.data());
            for (uint64_t kt = 0; kt < tc.K / 16u; ++kt) {
                for (uint64_t nt_loc = 0; nt_loc < Nl / 16u; ++nt_loc) {
                    const uint64_t gt_nt = gt_rows[size_t(nt_loc * 16u)] / 16u;
                    for (uint32_t w = 0; w < tc.W; ++w) {
                        const uint32_t got  = words[(kt * (Nl / 16u) + nt_loc) * tc.W + w];
                        const uint32_t want = tile_tag(kt, gt_nt, w);
                        CHECK(got == want);
                    }
                }
            }

            // Verify FP32 s_row values match ground-truth rows!
            const auto  got_sr = exec_copies(sr_src, sl.s_row);
            const auto* got_f  = reinterpret_cast<const float*>(got_sr.data());
            const auto* src_f  = reinterpret_cast<const float*>(sr_src.data());
            for (uint64_t r = 0; r < Nl; ++r) {
                CHECK(got_f[r] == src_f[gt_rows[size_t(r)]]);
            }

            // Verify out_signs match ground-truth 32-row chunks!
            if (tc.rot_out > 1u) {
                const auto  got_os = exec_copies(os_src, sl.out_signs);
                const auto* got_u  = reinterpret_cast<const uint32_t*>(got_os.data());
                const auto* src_u  = reinterpret_cast<const uint32_t*>(os_src.data());
                for (uint64_t b = 0; b < Nl / 32u; ++b) {
                    CHECK(got_u[b] == src_u[gt_rows[size_t(b * 32u)] / 32u]);
                }
            }
        }
    }
}

void test_fitq2_slice_plain8_int8row_exact_and_refusals() {
    // Plain8: u8 [N, K] + FP32 s_row [N]
    {
        const uint64_t N = 256, K = 256;
        FitqSliceGeom  g{FitqStorageKind::Plain8, 0, N, K, 1, 128, 128};
        std::vector<uint8_t> u8(N * K);
        for (uint64_t r = 0; r < N; ++r)
            for (uint64_t c = 0; c < K; ++c) u8[r * K + c] = static_cast<uint8_t>((r * 7 + c * 3) & 0xFFu);
        const auto sr = make_tagged_f32_srow(N);

        FitqSlice sl;
        CHECK_OK(fitq2_slice(g, FitqSplit::Cols, {}, 2, 1, &sl));
        CHECK(sl.rows == N && sl.cols == K / 2u);
        CHECK(sl.s_row_bytes() == N * 4u); // FP32 s_row!
        const auto got_u8 = exec_copies(u8, sl.payload);
        for (uint64_t r = 0; r < N; ++r)
            for (uint64_t c = 0; c < K / 2u; ++c) CHECK(got_u8[r * (K / 2u) + c] == u8[r * K + (K / 2u + c)]);
    }

    // Int8Row: u8 [R, d] + FP16 scale [R] (2 B/row!)
    {
        FitqSliceGeom g{FitqStorageKind::Int8Row, 0, 64, 128, 1, 1, 1};
        FitqSlice     sl;
        CHECK_OK(fitq2_slice(g, FitqSplit::Replicate, {}, 2, 0, &sl));
        CHECK(sl.s_row_bytes() == 64u * 2u); // FP16 scale!
        CHECK(!fitq2_slice(g, FitqSplit::Cols, {}, 2, 0, &sl).ok()); // Int8Row cannot be column-split
    }

    // Exact BF16: 2 B/elem, no s_row
    {
        FitqSliceGeom g{FitqStorageKind::Exact, 0, 64, 32, 2, 1, 1};
        FitqSlice     sl;
        CHECK_OK(fitq2_slice(g, FitqSplit::Cols, {}, 2, 1, &sl));
        CHECK(sl.rows == 64 && sl.cols == 16 && sl.payload_bytes() == 64u * 16u * 2u && sl.s_row_bytes() == 0u);
    }

    // Alignment & error refusals
    {
        FitqSlice     sl;
        FitqSliceGeom g{FitqStorageKind::Packed, 32, 256, 256, 1, 128, 128};
        CHECK(!fitq2_slice(g, FitqSplit::Replicate, {}, 2, 0, nullptr).ok());
        CHECK(!fitq2_slice(g, FitqSplit::Replicate, {}, 3, 0, &sl).ok());
        CHECK(!fitq2_slice(g, FitqSplit::Replicate, {}, 2, 2, &sl).ok());

        // Non-16-aligned packed dims
        FitqSliceGeom bad_dim = g;
        bad_dim.rows          = 260;
        CHECK(!fitq2_slice(bad_dim, FitqSplit::Replicate, {}, 1, 0, &sl).ok());

        // Row window breaks rot_out = 128 alignment (local rows = 64 % 128 != 0)
        const std::array<FitqRowWindow, 1> bad_w = {{{0, 128}}};
        CHECK(!fitq2_slice(g, FitqSplit::Rows, bad_w, 2, 0, &sl).ok());

        // Cols breaks rot_in = 256 alignment (K_local = 128 % 256 != 0)
        FitqSliceGeom bad_rin = g;
        bad_rin.rot_in        = 256;
        CHECK(!fitq2_slice(bad_rin, FitqSplit::Cols, {}, 2, 0, &sl).ok());

        // Non-power-of-two rotation
        FitqSliceGeom bad_pow2 = g;
        bad_pow2.rot_in        = 96;
        CHECK(!fitq2_slice(bad_pow2, FitqSplit::Replicate, {}, 1, 0, &sl).ok());
    }
}

// ==========================================================================================================
// 2. `Qwen4Config::load_fitq2` tests
// ==========================================================================================================
std::string make_tiny_qwen4_config_json() {
    return R"({
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 256,
            "vocab_size": 512,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-6,
            "hc_count": 4,
            "hc_lowrank": 64,
            "ple_layer_ids": [1],
            "ngram_size": 3,
            "heads_per_ngram": 4,
            "ple_embed_dim": 256,
            "ple_conv_kernel_size": 4,
            "split_ngram_parts": 2,
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000.0,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "num_experts": 32,
            "num_experts_per_tok": 4,
            "moe_intermediate_size": 256,
            "shared_expert_intermediate_size": 256,
            "mtp_num_hidden_layers": 1,
            "eos_token_id": [248044]
        },
        "quantization_config": {
            "quant_method": "fitq",
            "version": "2.0",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json"
        }
    })";
}

std::filesystem::path make_temp_dir(const char* tag) {
    namespace fs = std::filesystem;
    const fs::path p = fs::temp_directory_path() /
                       ("magneto_test_q4_fitq2_" + std::string(tag) + "_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p, ec);
    return p;
}

void write_text(const std::filesystem::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::binary);
    f.write(text.data(), std::streamsize(text.size()));
    CHECK(bool(f));
}

void test_config_load_fitq2() {
    namespace fs = std::filesystem;
    const fs::path dir = make_temp_dir("cfg");

    // Case 1: sibling config.json fallback, a8_block_size = 128
    write_text(dir / "config.json", make_tiny_qwen4_config_json());
    write_text(dir / "fitq_manifest.json",
               R"({"format":"FITQ","meta":{"a8_block_size":128,"model":{"model_type":"qwen4_moe_text"}},"tensors":{},"tile_order":"input_major","version":2})");

    Qwen4Fitq2Paths paths;
    CHECK_OK(resolve_qwen4_fitq2_paths(dir.string(), &paths));
    CHECK(paths.dir == dir.string());
    CHECK(paths.manifest_file == (dir / "fitq_manifest.json").string());

    Qwen4Config cfg;
    CHECK_OK(Qwen4Config::load_fitq2(dir.string(), &cfg));
    CHECK(cfg.is_fitq2);
    CHECK(!cfg.is_fitq);
    CHECK(!cfg.is_exl3);
    CHECK(cfg.fp8_block == 0u);
    CHECK(cfg.fitq2_a8_block_size == 128u);
    CHECK(cfg.hidden_size == 256u);
    CHECK(cfg.num_hidden_layers == 2u);
    CHECK_OK(cfg.validate_tp(1));
    CHECK_OK(cfg.validate_tp(2));

    // Case 2: direct manifest path, embedded meta.model.config, a8_block_size = null -> 0
    const fs::path dir2 = make_temp_dir("cfg_emb");
    write_text(dir2 / "fitq_manifest.json",
               std::string(R"({"format":"FITQ","meta":{"a8_block_size":null,"model":{"config":)") +
                   make_tiny_qwen4_config_json() +
                   R"(,"model_type":"qwen4_moe_text"}},"tensors":{},"tile_order":"input_major","version":2})");
    Qwen4Config cfg2;
    CHECK_OK(Qwen4Config::load_fitq2((dir2 / "fitq_manifest.json").string(), &cfg2));
    CHECK(cfg2.is_fitq2 && cfg2.fitq2_a8_block_size == 0u);

    // Case 3: malformed a8_block_size (48, not power of 2) refused
    write_text(dir2 / "fitq_manifest.json",
               R"({"format":"FITQ","meta":{"a8_block_size":48},"tensors":{},"tile_order":"input_major","version":2})");
    Qwen4Config bad_cfg;
    CHECK(!Qwen4Config::load_fitq2(dir2.string(), &bad_cfg).ok());

    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::remove_all(dir2, ec);
}

// ==========================================================================================================
// 3. Synthetic FITQ 2.0 checkpoint: `build_qwen4_fitq2_plan` + `PleHostTables::load_fitq2`
// ==========================================================================================================
struct StPart {
    std::string           name;
    std::string           dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t>  bytes;
};

struct ManifestBuilder {
    std::vector<StPart>      st_parts;
    std::vector<std::string> tensor_entries;
    std::vector<std::string> sha_entries;

    static std::string shape_json(const std::vector<uint64_t>& sh) {
        std::string s = "[";
        for (size_t i = 0; i < sh.size(); ++i) s += (i ? "," : "") + std::to_string(sh[i]);
        return s + "]";
    }

    void add_part(const std::string& st_name, const std::string& dt, const std::vector<uint64_t>& sh,
                  std::vector<uint8_t> data = {}) {
        uint64_t nel = 1;
        for (uint64_t d : sh) nel *= d;
        const uint64_t nb = nel * safetensors_dtype_size(parse_safetensors_dtype(dt));
        if (data.empty()) data.assign(size_t(nb), 0u);
        CHECK(data.size() == nb);
        st_parts.push_back(StPart{st_name, dt, sh, std::move(data)});
    }

    void record_sha(const std::string& name) {
        sha_entries.push_back("\"" + name + "\":\"" + std::string(64, '0') + "\"");
    }

    void add_exact(const std::string& name, int layer, const std::string& role, const std::string& dt,
                   const std::vector<uint64_t>& sh, std::vector<uint8_t> data = {}) {
        add_part(name, dt, sh, std::move(data));
        tensor_entries.push_back("\"" + name + "\":{\"dtype\":\"" + dt + "\",\"kind\":\"exact\",\"layer\":" +
                                 std::to_string(layer) + ",\"parts\":{\"data\":\"" + name + "\"},\"role\":\"" + role +
                                 "\",\"shape\":" + shape_json(sh) + ",\"shard\":0}");
        record_sha(name);
    }

    void add_signs(const std::string& name, int layer, uint64_t n, uint32_t block) {
        const uint64_t nw = (n + 31u) / 32u;
        add_part(name + ".signs", "U32", {nw});
        tensor_entries.push_back("\"" + name + "\":{\"block\":" + std::to_string(block) +
                                 ",\"kind\":\"signs\",\"layer\":" + std::to_string(layer) + ",\"n\":" +
                                 std::to_string(n) + ",\"parts\":{\"bits\":\"" + name +
                                 ".signs\"},\"role\":\"signs\",\"shape\":[" + std::to_string(n) + "],\"shard\":0}");
        record_sha(name);
    }

    void add_int8row(const std::string& name, int layer, const std::string& role, uint64_t R, uint64_t d,
                     std::vector<uint8_t> u8 = {}, std::vector<uint8_t> sc = {}) {
        if (sc.empty()) {
            const uint16_t one_f16 = 0x3C00u;
            sc.resize(size_t(R * 2u));
            for (uint64_t r = 0; r < R; ++r) std::memcpy(sc.data() + r * 2u, &one_f16, 2u);
        }
        add_part(name + ".q", "U8", {R, d}, std::move(u8));
        add_part(name + ".scales", "F16", {R}, std::move(sc));
        tensor_entries.push_back("\"" + name + "\":{\"kind\":\"int8row\",\"layer\":" + std::to_string(layer) +
                                 ",\"parts\":{\"scale\":\"" + name + ".scales\",\"u8\":\"" + name +
                                 ".q\"},\"role\":\"" + role + "\",\"shape\":[" + std::to_string(R) + "," +
                                 std::to_string(d) + "],\"shard\":0}");
        record_sha(name);
    }

    void add_packedrow(const std::string& name, int layer, const std::string& role, uint64_t R, uint64_t d,
                       Fitq2CodeType code, float unit, std::vector<uint8_t> streams = {},
                       std::vector<uint8_t> sc = {}) {
        const Fitq2CodeSpec* sp = fitq2_code_spec(code);
        const uint32_t       sw = fitq2_packedrow_stride_words(code, uint32_t(d));
        add_part(name + ".streams", "U32", {R, sw}, std::move(streams));
        add_part(name + ".scales", "F16", {R}, std::move(sc));
        char ubuf[48];
        std::snprintf(ubuf, sizeof(ubuf), "%.17g", static_cast<double>(unit));
        tensor_entries.push_back("\"" + name + "\":{\"code\":\"" + sp->name +
                                 "\",\"effort\":\"1x\",\"kind\":\"packedrow\",\"layer\":" + std::to_string(layer) +
                                 ",\"parts\":{\"scale\":\"" + name + ".scales\",\"streams\":\"" + name +
                                 ".streams\"},\"role\":\"" + role + "\",\"shape\":[" + std::to_string(R) + "," +
                                 std::to_string(d) + "],\"shard\":0,\"unit\":" + ubuf + "}");
        record_sha(name);
    }

    void add_plain8(const std::string& name, int layer, const std::string& role, uint64_t N, uint64_t K,
                    uint32_t rot_in, uint32_t rot_out, const std::string& sign_in) {
        std::vector<uint8_t> sr(size_t(N * 4u));
        const float          one_f32 = 1.0f;
        for (uint64_t r = 0; r < N; ++r) std::memcpy(sr.data() + r * 4u, &one_f32, 4u);
        add_part(name + ".q", "U8", {N, K});
        add_part(name + ".s_row", "F32", {N}, std::move(sr));
        std::string parts = "\"s_row\":\"" + name + ".s_row\",\"u8\":\"" + name + ".q\"";
        if (rot_out > 1u) {
            add_part(name + ".out_signs", "U32", {(N + 31u) / 32u});
            parts = "\"out_signs\":\"" + name + ".out_signs\"," + parts;
        }
        const std::string si_json = (rot_in > 1u) ? ("\"" + sign_in + "\"") : "null";
        tensor_entries.push_back("\"" + name + "\":{\"kind\":\"plain8\",\"layer\":" + std::to_string(layer) +
                                 ",\"parts\":{" + parts + "},\"role\":\"" + role + "\",\"rot_in\":" +
                                 std::to_string(rot_in) + ",\"rot_out\":" + std::to_string(rot_out) + ",\"shape\":[" +
                                 std::to_string(N) + "," + std::to_string(K) + "],\"shard\":0,\"sign_in\":" + si_json +
                                 "}");
        record_sha(name);
    }

    void add_packed(const std::string& name, int layer, const std::string& role, uint64_t N, uint64_t K,
                    Fitq2CodeType code, uint32_t rot_in, uint32_t rot_out, const std::string& sign_in) {
        const Fitq2CodeSpec* sp = fitq2_code_spec(code);
        std::vector<uint8_t> sr(size_t(N * 4u));
        const float          one_f32 = 1.0f;
        for (uint64_t r = 0; r < N; ++r) std::memcpy(sr.data() + r * 4u, &one_f32, 4u);
        add_part(name + ".streams", "U32", {K / 16u, N / 16u, sp->W});
        add_part(name + ".s_row", "F32", {N}, std::move(sr));
        std::string parts = "\"s_row\":\"" + name + ".s_row\",\"streams\":\"" + name + ".streams\"";
        if (rot_out > 1u) {
            add_part(name + ".out_signs", "U32", {(N + 31u) / 32u});
            parts = "\"out_signs\":\"" + name + ".out_signs\"," + parts;
        }
        const std::string si_json = (rot_in > 1u) ? ("\"" + sign_in + "\"") : "null";
        char ubuf[48];
        std::snprintf(ubuf, sizeof(ubuf), "%.17g", static_cast<double>(sp->default_unit));
        tensor_entries.push_back("\"" + name + "\":{\"code\":\"" + sp->name +
                                 "\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":" + std::to_string(layer) +
                                 ",\"parts\":{" + parts + "},\"role\":\"" + role + "\",\"rot_in\":" +
                                 std::to_string(rot_in) + ",\"rot_out\":" + std::to_string(rot_out) + ",\"shape\":[" +
                                 std::to_string(N) + "," + std::to_string(K) + "],\"shard\":0,\"sign_in\":" + si_json +
                                 ",\"tile_order\":\"input_major\",\"unit\":" + ubuf + "}");
        record_sha(name);
    }

    void write_to(const std::filesystem::path& dir) const {
        // 1. Build 256-byte aligned tensor list + final 16 KiB shard pad (`__fitq_shard_pad`, per FORMAT.md §1.1)
        std::vector<StPart> padded;
        padded.reserve(st_parts.size() * 2u + 1u);
        uint64_t off      = 0;
        uint32_t pad_idx  = 0;
        for (const auto& p : st_parts) {
            const uint64_t rem = off % 256u;
            if (rem != 0u) {
                const uint64_t pad_n = 256u - rem;
                padded.push_back(StPart{"__fitq_pad_" + std::to_string(pad_idx++), "U8", {pad_n},
                                        std::vector<uint8_t>(size_t(pad_n), 0u)});
                off += pad_n;
            }
            padded.push_back(p);
            off += p.bytes.size();
        }
        // Compute data_offset assuming header with optional __fitq_shard_pad, then pad total file to 16 KiB multiple.
        auto make_hdr = [](const std::vector<StPart>& parts) {
            std::string h = "{\"__metadata__\":{\"format\":\"fitq\",\"manifest\":\"fitq_manifest.json\","
                            "\"tile_order\":\"input_major\",\"version\":\"2.0\"}";
            uint64_t    o = 0;
            for (const auto& p : parts) {
                h += ",\"" + p.name + "\":{\"dtype\":\"" + p.dtype + "\",\"shape\":" + shape_json(p.shape) +
                     ",\"data_offsets\":[" + std::to_string(o) + "," + std::to_string(o + p.bytes.size()) + "]}";
                o += p.bytes.size();
            }
            h += "}";
            while ((8u + h.size()) % 256u != 0u) h += ' ';
            return h;
        };
        std::string hdr         = make_hdr(padded);
        uint64_t    data_offset = 8u + hdr.size();
        uint64_t    total_bytes = data_offset + off;
        if (total_bytes % 16384u != 0u) {
            // Add __fitq_shard_pad and recompute once (header growth is <= 256 B, still 256-B aligned).
            padded.push_back(StPart{"__fitq_shard_pad", "U8", {1u}, {0u}});
            hdr                   = make_hdr(padded);
            data_offset           = 8u + hdr.size();
            const uint64_t cur    = data_offset + off;
            const uint64_t rem16k = cur % 16384u;
            const uint64_t pad16k = rem16k == 0u ? 16384u : (16384u - rem16k);
            padded.back().shape   = {pad16k};
            padded.back().bytes.assign(size_t(pad16k), 0u);
            hdr         = make_hdr(padded);
            data_offset = 8u + hdr.size();
            // Adjust if header crossed a 256-byte boundary when digit count of pad16k changed.
            if ((data_offset + off + pad16k) % 16384u != 0u) {
                const uint64_t rem2 = (data_offset + off) % 16384u;
                const uint64_t p2   = rem2 == 0u ? 16384u : (16384u - rem2);
                padded.back().shape = {p2};
                padded.back().bytes.assign(size_t(p2), 0u);
                hdr         = make_hdr(padded);
                data_offset = 8u + hdr.size();
            }
            off += padded.back().bytes.size();
            total_bytes = data_offset + off;
        }
        CHECK(total_bytes % 16384u == 0u);

        {
            std::ofstream f(dir / "model.safetensors", std::ios::binary);
            const uint64_t hlen = hdr.size();
            f.write(reinterpret_cast<const char*>(&hlen), 8);
            f.write(hdr.data(), std::streamsize(hdr.size()));
            for (const auto& p : padded) {
                if (!p.bytes.empty()) f.write(reinterpret_cast<const char*>(p.bytes.data()), std::streamsize(p.bytes.size()));
            }
            CHECK(bool(f));
        }

        // 2. Write fitq_manifest.json
        std::vector<std::string> shas = sha_entries;
        std::vector<std::string> tens = tensor_entries;
        std::sort(shas.begin(), shas.end());
        std::sort(tens.begin(), tens.end());

        std::string mf = "{\"format\":\"FITQ\",\"meta\":{\"a8_block_size\":128,\"model\":{\"config_sha256\":\"" +
                         std::string(64, '0') +
                         "\",\"model_type\":\"qwen4_moe_text\"},\"names\":{\"embedding\":\"model.language_model.embed_tokens.weight\","
                         "\"experts\":\"mlp.experts\",\"head\":\"lm_head.weight\",\"layers\":\"model.language_model.layers.\"},"
                         "\"partial\":null,\"shards\":[{\"bytes\":" +
                         std::to_string(total_bytes) + ",\"data_offset\":" + std::to_string(data_offset) +
                         ",\"file\":\"model.safetensors\",\"sha256\":\"" + std::string(64, '0') +
                         "\"}],\"signature\":\"" + std::string(64, '0') +
                         "\",\"snapshot\":\"2.0\",\"tensor_sha256\":{";
        for (size_t i = 0; i < shas.size(); ++i) mf += (i ? "," : "") + shas[i];
        mf += "},\"weights_sha256\":\"" + std::string(64, '0') + "\"},\"tensors\":{";
        for (size_t i = 0; i < tens.size(); ++i) mf += (i ? "," : "") + tens[i];
        mf += "},\"tile_order\":\"input_major\",\"version\":2}";
        write_text(dir / "fitq_manifest.json", mf);

        // 3. Write model.safetensors.index.json (maps every non-padding tensor to model.safetensors)
        uint64_t                 nonpad_bytes = 0;
        std::vector<std::string> wm_entries;
        for (const auto& p : st_parts) {
            nonpad_bytes += p.bytes.size();
            wm_entries.push_back("\"" + p.name + "\":\"model.safetensors\"");
        }
        std::sort(wm_entries.begin(), wm_entries.end());
        std::string idx_json = "{\"metadata\":{\"format\":\"fitq\",\"tile_order\":\"input_major\",\"total_size\":" +
                               std::to_string(nonpad_bytes) + ",\"version\":\"2.0\"},\"weight_map\":{";
        for (size_t i = 0; i < wm_entries.size(); ++i) idx_json += (i ? "," : "") + wm_entries[i];
        idx_json += "}}";
        write_text(dir / "model.safetensors.index.json", idx_json);
    }
};

void test_plan_and_ple_fitq2() {
    namespace fs = std::filesystem;
    const fs::path dir = make_temp_dir("plan_ple");
    write_text(dir / "config.json", make_tiny_qwen4_config_json());

    Qwen4Config cfg;
    CHECK_OK(Qwen4Config::load_file((dir / "config.json").string(), &cfg));
    cfg.is_fitq2            = true;
    cfg.fp8_block           = 0;
    cfg.fitq2_a8_block_size = 128;

    ManifestBuilder mb;
    const uint64_t  H = cfg.hidden_size;      // 256
    const uint64_t  C = cfg.hc_count * H;     // 1024
    const uint64_t  R = cfg.hc_lowrank;       // 64
    const uint64_t  V = cfg.vocab_size;       // 512
    const uint64_t  E = cfg.num_experts;      // 32
    const uint64_t  I = cfg.moe_intermediate_size; // 256
    const uint64_t  Is = cfg.shared_expert_intermediate_size; // 256
    const std::string lm = "model.language_model.";

    // Shared sign vectors
    mb.add_signs("HEAD.in.lm_head", -1, H, 128);
    mb.add_signs("L0.in.H", 0, H, 128);
    mb.add_signs("L0.in.vd", 0, cfg.linear_value_dim(), 128);
    mb.add_signs("L0.in.I", 0, I, 128);
    mb.add_signs("L0.in.C", 0, C, 128);
    mb.add_signs("L0.in.R", 0, R, 64);
    mb.add_signs("L1.in.H", 1, H, 128);
    mb.add_signs("L1.in.qd", 1, uint64_t(cfg.num_attention_heads) * cfg.head_dim, 128);
    mb.add_signs("L1.in.I", 1, I, 128);
    mb.add_signs("MTP.in.H", 2, H, 128);

    // Top-level: int8row embed, packed fq6 lm_head, exact final hc
    mb.add_int8row(lm + "embed_tokens.weight", -1, "embedding", V, H);
    mb.add_packed("lm_head.weight", -1, "head", V, H, Fitq2CodeType::FQ6, 128, 1, "HEAD.in.lm_head");
    mb.add_exact(lm + "hyper_connection_mixer.hc_norm.weight", -1, "mixer_final", "BF16", {C});
    mb.add_exact(lm + "hyper_connection_mixer.input_mix_weight_down.weight", -1, "mixer_final", "BF16", {R, C});
    mb.add_exact(lm + "hyper_connection_mixer.input_mix_weight_up.weight", -1, "mixer_final", "BF16", {C, R});

    // Layer 0: linear_attention + PLE (`exact BF16` shards) + plain8 mHC + heterogeneous experts
    {
        const std::string p = lm + "layers.0.";
        mb.add_exact(p + "attn_hyper_connection.hc_norm.weight", 0, "norms", "BF16", {C});
        mb.add_plain8(p + "attn_hyper_connection.input_mix_weight_down.weight", 0, "mixer", R, C, 128, 64, "L0.in.C");
        mb.add_plain8(p + "attn_hyper_connection.input_mix_weight_up.weight", 0, "mixer", C, R, 64, 128, "L0.in.R");
        mb.add_exact(p + "attn_hyper_connection.block_inject_weight.weight", 0, "mixer_inject", "BF16", {cfg.hc_count, C});
        mb.add_exact(p + "mlp_hyper_connection.hc_norm.weight", 0, "norms", "BF16", {C});
        mb.add_exact(p + "mlp_hyper_connection.input_mix_weight_down.weight", 0, "mixer", "BF16", {R, C});
        mb.add_exact(p + "mlp_hyper_connection.input_mix_weight_up.weight", 0, "mixer", "BF16", {C, R});
        mb.add_exact(p + "mlp_hyper_connection.block_inject_weight.weight", 0, "mixer_inject", "BF16", {cfg.hc_count, C});

        // PLE (layer 0 = 1-indexed ple_layer_ids [1]): exact BF16 shards with known values!
        const uint32_t nh = cfg.ple_num_heads(); // 8
        const uint32_t rd = cfg.ple_row_dim();   // 32
        std::vector<int64_t> mult = {17, 31, 73};
        std::vector<int64_t> offs(nh), vocs(nh, 16);
        for (uint32_t h = 0; h < nh; ++h) offs[h] = int64_t(h) * 16;
        auto i64_vec = [](const std::vector<int64_t>& v) {
            std::vector<uint8_t> b(v.size() * 8u);
            std::memcpy(b.data(), v.data(), b.size());
            return b;
        };
        mb.add_exact(p + "ple.ple_embedding.layer_multipliers", 0, "table_const", "I64", {3}, i64_vec(mult));
        mb.add_exact(p + "ple.ple_embedding.ngram_heads_offsets", 0, "table_const", "I64", {nh}, i64_vec(offs));
        mb.add_exact(p + "ple.ple_embedding.ngram_heads_vocab_sizes", 0, "table_const", "I64", {nh}, i64_vec(vocs));
        for (uint32_t sh = 0; sh < 2u; ++sh) {
            const uint64_t       srows = 64u;
            std::vector<uint16_t> bf(size_t(srows * rd));
            for (uint64_t r = 0; r < srows; ++r)
                for (uint32_t c = 0; c < rd; ++c)
                    bf[size_t(r * rd + c)] = static_cast<uint16_t>(0x3F80u + ((sh * srows + r) & 0x3Fu) + (c & 7u));
            std::vector<uint8_t> bytes(bf.size() * 2u);
            std::memcpy(bytes.data(), bf.data(), bytes.size());
            mb.add_exact(p + "ple.ple_embedding.ngram_embedding.shard_" + std::to_string(sh) + ".weight", 0, "table",
                         "BF16", {srows, rd}, std::move(bytes));
        }
        mb.add_packed(p + "ple.key_proj.weight", 0, "ple_proj", C, H, Fitq2CodeType::FQ5, 128, 128, "L0.in.H");
        mb.add_plain8(p + "ple.value_proj.weight", 0, "ple_proj", H, H, 128, 128, "L0.in.H");
        mb.add_exact(p + "ple.conv1d.weight", 0, "exact_misc", "BF16", {C, 1, cfg.ple_conv_kernel_size});
        mb.add_exact(p + "ple.norm_key.weight", 0, "norms", "BF16", {C});
        mb.add_exact(p + "ple.norm_query.weight", 0, "norms", "BF16", {C});
        mb.add_exact(p + "ple.norm_conv.weight", 0, "norms", "BF16", {C});

        const uint64_t kd = cfg.linear_key_dim(), vd = cfg.linear_value_dim(), nv = cfg.linear_num_value_heads;
        mb.add_packed(p + "linear_attn.in_proj_qkv.weight", 0, "linear_attn", 2 * kd + vd, H, Fitq2CodeType::FQ5, 128,
                      128, "L0.in.H");
        mb.add_exact(p + "linear_attn.conv1d.weight", 0, "exact_misc", "BF16",
                     {2 * kd + vd, 1, cfg.linear_conv_kernel_dim});
        mb.add_plain8(p + "linear_attn.in_proj_z.weight", 0, "linear_attn", vd, H, 128, 128, "L0.in.H");
        mb.add_exact(p + "linear_attn.in_proj_a.weight", 0, "linear_gate", "BF16", {nv, H});
        mb.add_exact(p + "linear_attn.in_proj_b.weight", 0, "linear_gate", "BF16", {nv, H});
        mb.add_exact(p + "linear_attn.A_log", 0, "exact_misc", "F32", {nv});
        mb.add_exact(p + "linear_attn.dt_bias", 0, "exact_misc", "BF16", {nv});
        mb.add_exact(p + "linear_attn.norm.weight", 0, "norms", "BF16", {cfg.linear_value_head_dim});
        mb.add_packed(p + "linear_attn.out_proj.weight", 0, "linear_attn", H, vd, Fitq2CodeType::FQ5, 128, 128,
                      "L0.in.vd");

        mb.add_exact(p + "mlp.gate.weight", 0, "router", "BF16", {E, H});
        mb.add_exact(p + "mlp.shared_expert_gate.weight", 0, "router", "BF16", {1, H});
        mb.add_packed(p + "mlp.shared_expert.gate_proj.weight", 0, "shared", Is, H, Fitq2CodeType::FQ4P5, 128, 128,
                      "L0.in.H");
        mb.add_packed(p + "mlp.shared_expert.up_proj.weight", 0, "shared", Is, H, Fitq2CodeType::FQ4P5, 128, 128,
                      "L0.in.H");
        mb.add_packed(p + "mlp.shared_expert.down_proj.weight", 0, "shared", H, Is, Fitq2CodeType::FQ4P5, 128, 128,
                      "L0.in.I");
        for (uint32_t e = 0; e < E; ++e) {
            // Mix all 15 FITQ 2.0 codes in one layer!
            const auto ct = static_cast<Fitq2CodeType>(e % kFitq2NumCodeTypes);
            mb.add_packed(p + "mlp.experts." + std::to_string(e) + ".gate_up", 0, "experts", 2 * I, H, ct, 128, 128,
                          "L0.in.H");
            mb.add_packed(p + "mlp.experts." + std::to_string(e) + ".down", 0, "experts", H, I, ct, 128, 128,
                          "L0.in.I");
        }
    }

    // Layer 1: full_attention + QSA indexer + `.gate_up_proj.weight`/`.down_proj.weight` naming variant!
    {
        const std::string p = lm + "layers.1.";
        mb.add_exact(p + "attn_hyper_connection.hc_norm.weight", 1, "norms", "BF16", {C});
        mb.add_exact(p + "attn_hyper_connection.input_mix_weight_down.weight", 1, "mixer", "BF16", {R, C});
        mb.add_exact(p + "attn_hyper_connection.input_mix_weight_up.weight", 1, "mixer", "BF16", {C, R});
        mb.add_exact(p + "attn_hyper_connection.block_inject_weight.weight", 1, "mixer_inject", "BF16", {cfg.hc_count, C});
        mb.add_exact(p + "mlp_hyper_connection.hc_norm.weight", 1, "norms", "BF16", {C});
        mb.add_exact(p + "mlp_hyper_connection.input_mix_weight_down.weight", 1, "mixer", "BF16", {R, C});
        mb.add_exact(p + "mlp_hyper_connection.input_mix_weight_up.weight", 1, "mixer", "BF16", {C, R});
        mb.add_exact(p + "mlp_hyper_connection.block_inject_weight.weight", 1, "mixer_inject", "BF16", {cfg.hc_count, C});

        const uint64_t qd  = uint64_t(cfg.num_attention_heads) * cfg.head_dim;
        const uint64_t kvd = uint64_t(cfg.num_key_value_heads) * cfg.head_dim;
        const uint64_t ihd = cfg.indexer_head_dim;
        mb.add_packed(p + "self_attn.q_proj.weight", 1, "attn", 2 * qd, H, Fitq2CodeType::FQ6, 128, 128, "L1.in.H");
        mb.add_plain8(p + "self_attn.k_proj.weight", 1, "attn", kvd, H, 128, 128, "L1.in.H");
        mb.add_exact(p + "self_attn.v_proj.weight", 1, "attn", "BF16", {kvd, H});
        mb.add_packed(p + "self_attn.o_proj.weight", 1, "attn", H, qd, Fitq2CodeType::FQ5P5, 128, 128, "L1.in.qd");
        mb.add_exact(p + "self_attn.q_norm.weight", 1, "norms", "BF16", {cfg.head_dim});
        mb.add_exact(p + "self_attn.k_norm.weight", 1, "norms", "BF16", {cfg.head_dim});
        mb.add_plain8(p + "self_attn.indexer.index_qk_proj.weight", 1, "indexer",
                      (uint64_t(cfg.indexer_n_heads) + cfg.indexer_kv_heads) * ihd, H, 128, 1, "L1.in.H");
        mb.add_exact(p + "self_attn.indexer.q_layernorm.weight", 1, "norms", "BF16", {ihd});
        mb.add_exact(p + "self_attn.indexer.k_layernorm.weight", 1, "norms", "BF16", {ihd});

        mb.add_exact(p + "mlp.gate.weight", 1, "router", "BF16", {E, H});
        mb.add_exact(p + "mlp.shared_expert_gate.weight", 1, "router", "BF16", {1, H});
        mb.add_exact(p + "mlp.shared_expert.gate_proj.weight", 1, "shared", "BF16", {Is, H});
        mb.add_exact(p + "mlp.shared_expert.up_proj.weight", 1, "shared", "BF16", {Is, H});
        mb.add_exact(p + "mlp.shared_expert.down_proj.weight", 1, "shared", "BF16", {H, Is});
        for (uint32_t e = 0; e < E; ++e) {
            mb.add_packed(p + "mlp.experts." + std::to_string(e) + ".gate_up_proj.weight", 1, "experts", 2 * I, H,
                          Fitq2CodeType::FQ3P5, 128, 128, "L1.in.H");
            mb.add_packed(p + "mlp.experts." + std::to_string(e) + ".down_proj.weight", 1, "experts", H, I,
                          Fitq2CodeType::FQ4, 128, 128, "L1.in.I");
        }
    }

    // Visual & MTP records that MUST be cleanly skipped!
    mb.add_exact("model.visual.patch_embed.proj.weight", -1, "vision", "BF16", {16, 16});
    mb.add_packed("mtp.fc_embedding.weight", 2, "mtp", H, H, Fitq2CodeType::FQ6, 128, 1, "MTP.in.H");
    mb.add_exact("MTP.extra.norm.weight", 2, "mtp", "BF16", {H});

    mb.write_to(dir);

    Fitq2OpenOptions oo{};
    oo.verify_signature      = false;
    oo.verify_weights_sha256 = false;
    oo.verify_tensor_sha256  = false;
    oo.verify_source_files   = false;
    Fitq2Checkpoint ckpt;
    CHECK_OK(Fitq2Checkpoint::open(dir.string(), &ckpt, oo));

    // Plan succeeds for BOTH TP=1 and TP=2, skips visual + MTP cleanly!
    for (uint32_t tp : {1u, 2u}) {
        Qwen4Fitq2LoadPlan plan;
        CHECK_OK(build_qwen4_fitq2_plan(cfg, ckpt, tp, &plan));
        CHECK(plan.visual_skipped == 1u);
        CHECK(plan.mtp_skipped == 2u);
        CHECK(plan.moe_layers.size() == 2u);
        if (plan.moe_layers.size() == 2u) {
            CHECK(plan.moe_layers[0].gate_up_suffix == ".gate_up");
            CHECK(plan.moe_layers[0].down_suffix == ".down");
            CHECK(plan.moe_layers[1].gate_up_suffix == ".gate_up_proj.weight");
            CHECK(plan.moe_layers[1].down_suffix == ".down_proj.weight");
        }
        const auto* lm_ent = plan.find("lm_head.weight");
        CHECK(lm_ent != nullptr && lm_ent->role == Qwen4FitqRole::Linear && lm_ent->split == FitqSplit::Rows);
    }

    // `PleHostTables::load_fitq2` on exact BF16 shards + gather verification!
    {
        std::unique_ptr<PleHostTables> ple;
        CHECK_OK(PleHostTables::load_fitq2(ckpt, cfg, 0u, &ple));
        CHECK(ple != nullptr);
        if (ple != nullptr) {
            CHECK(ple->storage() == PleStorage::Bf16);
            CHECK(ple->num_heads() == cfg.ple_num_heads());
            CHECK(ple->row_dim() == cfg.ple_row_dim());
            CHECK(ple->total_rows() == 128u);
            CHECK(ple->bytes_per_token() == uint64_t(cfg.ple_embed_dim) * 2u);

            const int32_t    toks[2] = {42, 99};
            const PleContext ctxs[2] = {PleContext::initial(cfg.ple_eos()),
                                        PleContext::initial(cfg.ple_eos()).advanced(42, cfg.ple_eos())};
            std::vector<uint16_t> out(2u * cfg.ple_embed_dim, 0u);
            CHECK_OK(ple->gather_bf16(toks, ctxs, out.data(), out.size() * 2u));

            int64_t idx[kPleMaxHeads]{};
            ple->compute_ngram_indices(ctxs[0], toks[0], idx);
            for (uint32_t h = 0; h < ple->num_heads(); ++h) {
                const uint64_t g = uint64_t(idx[h]);
                for (uint32_t c = 0; c < ple->row_dim(); ++c) {
                    const uint16_t want = static_cast<uint16_t>(0x3F80u + (g & 0x3Fu) + (c & 7u));
                    CHECK(out[h * ple->row_dim() + c] == want);
                }
            }
        }
    }

    // Test `PleHostTables::load_fitq2` with `int8row` and `packedrow` (`fq3`) PLE tables too!
    for (int mode = 0; mode < 2; ++mode) {
        const fs::path  pdir = make_temp_dir(mode == 0 ? "ple_i8" : "ple_pr");
        ManifestBuilder pmb;
        const uint32_t  nh = cfg.ple_num_heads(); // 8
        const uint32_t  rd = cfg.ple_row_dim();   // 32
        const std::string base = lm + "layers.0.ple.ple_embedding.";
        std::vector<int64_t> mult = {17, 31, 73};
        std::vector<int64_t> offs(nh), vocs(nh, 16);
        for (uint32_t h = 0; h < nh; ++h) offs[h] = int64_t(h) * 16;
        auto i64_vec = [](const std::vector<int64_t>& v) {
            std::vector<uint8_t> b(v.size() * 8u);
            std::memcpy(b.data(), v.data(), b.size());
            return b;
        };
        pmb.add_exact(base + "layer_multipliers", 0, "table_const", "I64", {3}, i64_vec(mult));
        pmb.add_exact(base + "ngram_heads_offsets", 0, "table_const", "I64", {nh}, i64_vec(offs));
        pmb.add_exact(base + "ngram_heads_vocab_sizes", 0, "table_const", "I64", {nh}, i64_vec(vocs));
        const uint16_t one_f16 = 0x3C00u; // 1.0 in FP16
        for (uint32_t sh = 0; sh < 2u; ++sh) {
            const uint64_t       srows = 64u;
            std::vector<uint8_t> sc_b(size_t(srows * 2u));
            for (uint64_t r = 0; r < srows; ++r) std::memcpy(sc_b.data() + r * 2u, &one_f16, 2u);
            if (mode == 0) {
                std::vector<uint8_t> u8(size_t(srows * rd), 130u); // (130 - 128) * 1.0 = 2.0
                pmb.add_int8row(base + "ngram_embedding.shard_" + std::to_string(sh) + ".weight", 0, "table", srows, rd,
                                std::move(u8), std::move(sc_b));
            } else {
                pmb.add_packedrow(base + "ngram_embedding.shard_" + std::to_string(sh) + ".weight", 0, "table", srows,
                                  rd, Fitq2CodeType::FQ3, 0.14904827f, {}, std::move(sc_b));
            }
        }
        pmb.write_to(pdir);
        Fitq2Checkpoint pckpt;
        CHECK_OK(Fitq2Checkpoint::open(pdir.string(), &pckpt, oo));
        std::unique_ptr<PleHostTables> ple;
        CHECK_OK(PleHostTables::load_fitq2(pckpt, cfg, 0u, &ple));
        CHECK(ple != nullptr);
        if (ple != nullptr) {
            CHECK(ple->storage() == (mode == 0 ? PleStorage::Int8Row : PleStorage::Fitq2PackedRow));
            const int32_t         tok[1] = {7};
            const PleContext      ctx[1] = {PleContext::initial(cfg.ple_eos())};
            std::vector<uint16_t> out(cfg.ple_embed_dim, 0u);
            CHECK_OK(ple->gather_bf16(tok, ctx, out.data(), out.size() * 2u));
            if (mode == 0) {
                const uint16_t bf2 = ple_f32_to_bf16_rne(2.0f);
                for (uint16_t v : out) CHECK(v == bf2);
            }
        }
        std::error_code ec;
        fs::remove_all(pdir, ec);
    }

    std::error_code ec;
    fs::remove_all(dir, ec);
}

} // namespace

int main() {
    test_fitq2_slice_packed_all_codes();
    test_fitq2_slice_multi_window_rows_property();
    test_fitq2_slice_plain8_int8row_exact_and_refusals();
    test_config_load_fitq2();
    test_plan_and_ple_fitq2();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_qwen4_fitq2_loader: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_qwen4_fitq2_loader: PASS\n");
    return 0;
}
