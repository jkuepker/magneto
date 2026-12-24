// models/muse_glimmer/tests/test_muse_glimmer_loader.cpp — CPU tests of config.json validation and the load plan,
// using synthetic tiny NVFP4 safetensors checkpoints. No GPU, no model download.

#include "muse_glimmer/config.hpp"
#include "muse_glimmer/nvfp4.hpp"
#include "muse_glimmer/weights_muse_glimmer.hpp"

#include "check.hpp"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <vector>

using namespace magneto;
using namespace magneto::muse_glimmer;
namespace fs = std::filesystem;

namespace {

constexpr auto kFmt = ErrorCode::FormatError;
constexpr auto kUns = ErrorCode::Unsupported;

std::string replaced(std::string s, const std::string& from, const std::string& to) {
    const size_t p = s.find(from);
    CHECK(p != std::string::npos);
    if (p != std::string::npos) s.replace(p, from.size(), to);
    return s;
}

const std::string kFullConfig = R"({
  "model_type": "muse_glimmer",
  "quantization_config": {"quant_algo": "NVFP4", "quant_method": "modelopt"},
  "text_config": {
    "model_type": "muse_glimmer_text", "vocab_size": 202048, "hidden_size": 6656, "intermediate_size": 19968,
    "num_hidden_layers": 52, "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
    "sliding_window": 2048, "max_position_embeddings": 1048576, "rope_theta": 500000.0, "rms_norm_eps": 1e-05,
    "post_norm_eps": 1e-08, "qk_scale_factor": 3.87, "output_multiplier": 0.19611613513818404,
    "final_logit_softcapping": 20.0, "tie_word_embeddings": false
  }
})";

// H=32, I=64, 4 heads x 16, 2 KV heads, V=48, 4 layers.
const std::string kTinyConfig = R"({"model_type": "muse_glimmer_text", "vocab_size": 48, "hidden_size": 32,
  "intermediate_size": 64, "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16})";

void test_config() {
    MuseGlimmerConfig c;
    CHECK_OK(MuseGlimmerConfig::parse(kFullConfig, &c));
    CHECK_OK(c.validate_contract());
    CHECK_OK(c.validate_tp(1));
    CHECK_OK(c.validate_tp(2));
    CHECK_STATUS(c.validate_tp(0), ErrorCode::InvalidArgument, "tp 1 or 2");
    CHECK_STATUS(c.validate_tp(4), ErrorCode::InvalidArgument, "tp 1 or 2");
    CHECK(c.num_layers == 52 && c.q_dim() == 4096 && c.kv_dim() == 256);
    CHECK(c.rms_norm_eps == 1e-5f && c.post_norm_eps == 1e-8f);
    CHECK(std::count(c.full_attention.begin(), c.full_attention.end(), 1) == 13);
    CHECK(!c.is_full(0) && !c.is_full(2) && c.is_full(3) && c.is_full(51));
    CHECK(c.defaulted == std::vector<std::string>{"layer_types"});

    // Flat text config: omitted scalars take the contract value and are reported.
    MuseGlimmerConfig t;
    CHECK_OK(MuseGlimmerConfig::parse(kTinyConfig, &t));
    CHECK(t.defaulted.size() == 9);
    CHECK(t.sliding_window == 2048 && t.rope_theta == 500000.0f && t.qk_scale_factor == 3.87f);
    CHECK_STATUS(t.validate_contract(), kUns, "hidden_size=32 (expected 6656)");

    // rope_parameters / null handling / explicit layer_types.
    CHECK_OK(MuseGlimmerConfig::parse(
        replaced(kTinyConfig, "\"head_dim\"",
                 R"("rope_scaling": null, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
                    "layer_types": ["full_attention", "sliding_attention", "sliding_attention", "full_attention"], "head_dim")"),
        &t));
    CHECK(t.rope_theta == 10000.0f);
    CHECK(t.is_full(0) && !t.is_full(1) && !t.is_full(2) && t.is_full(3));

    // A single contract deviation is named.
    CHECK_OK(MuseGlimmerConfig::parse(replaced(kFullConfig, "1e-08", "1e-05"), &c));
    CHECK_STATUS(c.validate_contract(), kUns, "post_norm_eps");
}

void test_config_malformed() {
    struct Case {
        const char* from;
        const char* to;
        ErrorCode   code;
        const char* needle;
    };
    const Case cases[] = {
        {"\"model_type\": \"muse_glimmer_text\"", "\"model_type\": \"llama\"", kUns, "model_type"},
        {"\"model_type\": \"muse_glimmer_text\"", "\"model_type\": 3", kUns, "model_type"},
        {"\"hidden_size\": 32,", "", kFmt, "missing required hidden_size"},
        {"\"hidden_size\": 32", "\"hidden_size\": null", kFmt, "missing required hidden_size"},
        {"\"hidden_size\": 32", "\"hidden_size\": 0", kFmt, "hidden_size"},
        {"\"hidden_size\": 32", "\"hidden_size\": -32", kFmt, "hidden_size"},
        {"\"hidden_size\": 32", "\"hidden_size\": 32.5", kFmt, "hidden_size"},
        {"\"hidden_size\": 32", "\"hidden_size\": \"32\"", kFmt, "hidden_size"},
        {"\"hidden_size\": 32", "\"hidden_size\": 4294967328", kFmt, "hidden_size"},
        {"\"hidden_size\": 32", "\"hidden_size\": 24", kFmt, "hidden_size is not a multiple"},
        {"\"intermediate_size\": 64", "\"intermediate_size\": 72", kFmt, "intermediate_size is not a multiple"},
        {"\"num_hidden_layers\": 4", "\"num_hidden_layers\": 4000000000", kFmt, "implausibly large"},
        {"\"num_key_value_heads\": 2", "\"num_key_value_heads\": 3", kFmt, "num_key_value_heads"},
        {"\"head_dim\": 16", "\"head_dim\": 17", kFmt, "head_dim must be even"},
        {"\"head_dim\": 16", "\"head_dim\": 2", kFmt, "num_attention_heads * head_dim"},
        {"\"head_dim\": 16", "\"head_dim\": 16, \"rms_norm_eps\": 0", kFmt, "rms_norm_eps"},
        {"\"head_dim\": 16", "\"head_dim\": 16, \"post_norm_eps\": 1e-60", kFmt, "post_norm_eps"},
        {"\"head_dim\": 16", "\"head_dim\": 16, \"qk_scale_factor\": 1e60", kFmt, "qk_scale_factor"},
        {"\"head_dim\": 16", "\"head_dim\": 16, \"output_multiplier\": \"x\"", kFmt, "output_multiplier"},
        {"\"head_dim\": 16", "\"head_dim\": 16, \"layer_types\": [\"full_attention\"]", kFmt, "1 entries, expected 4"},
        {"\"head_dim\": 16", "\"head_dim\": 16, \"layer_types\": [\"mamba\"]", kFmt, "layer_types[0]"},
        {"\"head_dim\": 16", "\"head_dim\": 16, \"layer_types\": \"full_attention\"", kFmt, "must be an array"},
        {"\"head_dim\": 16", "\"head_dim\": 16, \"tie_word_embeddings\": true", kUns, "tie_word_embeddings"},
        {"\"head_dim\": 16", "\"head_dim\": 16, \"rope_scaling\": {\"rope_type\": \"yarn\"}", kUns, "rope_type"},
        {"\"head_dim\": 16", "\"head_dim\": 16, \"rope_parameters\": {}", kFmt, "no rope_theta"},
        {"\"head_dim\": 16", "\"head_dim\": 16, \"rope_theta\": 5e5, \"rope_parameters\": {\"rope_theta\": 1e4}", kFmt,
         "conflicts"},
        {"\"head_dim\": 16", "\"head_dim\": 16, \"quantization_config\": {\"quant_algo\": \"FP8\"}", kUns, "not NVFP4"},
        {"\"head_dim\": 16", "\"head_dim\": 16, \"text_config\": []", kFmt, "text_config"},
        {"\"head_dim\": 16}", "\"head_dim\": 16", kFmt, ""}, // truncated JSON
    };
    for (const Case& k : cases) {
        MuseGlimmerConfig c;
        c.vocab_size = 12345;
        CHECK_STATUS(MuseGlimmerConfig::parse(replaced(kTinyConfig, k.from, k.to), &c), k.code, k.needle);
        CHECK(c.vocab_size == 12345); // untouched on failure
    }
    MuseGlimmerConfig c;
    CHECK_STATUS(MuseGlimmerConfig::parse("", &c), kFmt, "");
    CHECK_STATUS(MuseGlimmerConfig::parse("[]", &c), kFmt, "not an object");
    CHECK_STATUS(MuseGlimmerConfig::parse(kTinyConfig, nullptr), ErrorCode::InvalidArgument, "null out");
    CHECK_STATUS(MuseGlimmerConfig::load_file("/nonexistent/config.json", &c), ErrorCode::IoError, "cannot read");
}

// ---------------------------------------------------------------------------------------------------------------------
// Synthetic checkpoints
// ---------------------------------------------------------------------------------------------------------------------
struct Tensor {
    std::string           name, dtype;
    std::vector<uint64_t> shape;
    std::string           data;
};
using Tensors = std::vector<Tensor>;

std::string f32_bytes(float v) {
    std::string s(sizeof(float), '\0');
    std::memcpy(s.data(), &v, sizeof(float));
    return s;
}

constexpr float kTinyScale2 = 0.01f;

void add_linear(Tensors* ts, const std::string& base, uint64_t n, uint64_t k, bool scalar_shape, bool input_scale) {
    // Cycling codes give every tensor a non-degenerate distribution; all block scales are 1.0.
    std::string w(n * k / 2, '\0');
    for (size_t i = 0; i < w.size(); ++i) w[i] = char(uint8_t(i * 37 + 11));
    const std::vector<uint64_t> scalar = scalar_shape ? std::vector<uint64_t>{} : std::vector<uint64_t>{1};
    ts->push_back({base + ".weight", "U8", {n, k / 2}, w});
    ts->push_back({base + ".weight_scale", "F8_E4M3", {n, k / 16}, std::string(n * k / 16, '\x38')});
    ts->push_back({base + ".weight_scale_2", "F32", scalar, f32_bytes(kTinyScale2)});
    if (input_scale) ts->push_back({base + ".input_scale", "F32", scalar, f32_bytes(0.5f)});
}

Tensors tiny_tensors() {
    constexpr uint64_t V = 48, H = 32, I = 64, Q = 64, KV = 32;
    const std::string  lm = "model.language_model.";
    const std::string  norm(H * 2, '\0');
    Tensors            ts;
    add_linear(&ts, lm + "embed_tokens", V, H, false, false);
    add_linear(&ts, "lm_head", V, H, false, false);
    ts.push_back({lm + "norm.weight", "BF16", {H}, norm});
    for (int l = 0; l < 4; ++l) {
        const std::string p = lm + "layers." + std::to_string(l) + ".";
        for (const char* n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                              "post_feedforward_layernorm"}) {
            ts.push_back({p + n + ".weight", "BF16", {H}, norm});
        }
        add_linear(&ts, p + "self_attn.q_proj", Q, H, false, false);
        add_linear(&ts, p + "self_attn.gate_proj", Q, H, false, false);
        add_linear(&ts, p + "self_attn.k_proj", KV, H, false, false);
        add_linear(&ts, p + "self_attn.v_proj", KV, H, false, false);
        add_linear(&ts, p + "self_attn.o_proj", H, Q, false, false);
        add_linear(&ts, p + "mlp.gate_proj", I, H, true, true);
        add_linear(&ts, p + "mlp.up_proj", I, H, true, true);
        add_linear(&ts, p + "mlp.down_proj", H, I, true, l != 0); // input_scale is optional
    }
    ts.push_back({"model.vision_tower.blocks.0.weight", "BF16", {2}, std::string(4, '\0')});
    ts.push_back({"model.vision_adapter.weight", "BF16", {2}, std::string(4, '\0')});
    ts.push_back({"model.vision_projection.weight", "BF16", {2}, std::string(4, '\0')});
    return ts;
}

void write_checkpoint(const fs::path& dir, const std::string& config, const Tensors& ts) {
    fs::create_directories(dir);
    std::ofstream(dir / "config.json", std::ios::binary) << config;
    std::string header = "{", data;
    for (const Tensor& t : ts) {
        std::string shape;
        for (size_t i = 0; i < t.shape.size(); ++i) shape += (i ? "," : "") + std::to_string(t.shape[i]);
        header += (header.size() > 1 ? "," : "") + ("\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[") + shape +
                  "],\"data_offsets\":[" + std::to_string(data.size()) + "," + std::to_string(data.size() + t.data.size()) +
                  "]}";
        data += t.data;
    }
    header += "}";
    std::string prefix(8, '\0');
    for (int i = 0; i < 8; ++i) prefix[size_t(i)] = char(uint8_t(uint64_t(header.size()) >> (8 * i)));
    std::ofstream f(dir / "model.safetensors", std::ios::binary);
    f << prefix << header << data;
    f.close();
    CHECK(f.good());
}

const MuseGlimmerOpenOptions kTinyOpts{1, false};

void test_load_plan(const fs::path& root) {
    const fs::path dir = root / "ok";
    write_checkpoint(dir, kTinyConfig, tiny_tensors());
    MuseGlimmerCheckpoint ck;
    CHECK_OK(open_muse_glimmer_checkpoint(dir.string(), kTinyOpts, &ck));
    CHECK(ck.plan.entries.size() == 3 + 4 * 12);
    CHECK(ck.plan.vision_skipped == 3);
    uint64_t bytes = 0;
    for (const Tensor& t : tiny_tensors()) {
        const bool scalar = t.dtype == "F32", vision = t.name.starts_with("model.vision_");
        if (!scalar && !vision) bytes += t.data.size();
    }
    CHECK(ck.plan.text_bytes == bytes);

    using S = MuseGlimmerSlot;
    const auto* embed = ck.plan.find(S::EmbedTokens);
    const auto* o     = ck.plan.find(S::AttnO, 3);
    const auto* down0 = ck.plan.find(S::MlpDown, 0);
    const auto* down1 = ck.plan.find(S::MlpDown, 1);
    const auto* norm  = ck.plan.find(S::PostFeedforwardNorm, 2);
    CHECK(embed && o && down0 && down1 && norm);
    if (!embed || !o || !down0 || !down1 || !norm) return;
    CHECK(ck.plan.find(S::AttnQ, 4) == nullptr);
    CHECK(embed->nvfp4 && embed->rows == 48 && embed->cols == 32 && embed->tensor_scale == kTinyScale2);
    CHECK(o->name == "model.language_model.layers.3.self_attn.o_proj" && o->rows == 32 && o->cols == 64);
    CHECK(!down0->input_scale.has_value());
    CHECK(down1->input_scale == 0.5f && down1->tensor_scale == kTinyScale2); // scalar [] shape
    CHECK(!norm->nvfp4 && norm->cols == 32);

    using W = MuseGlimmerWindow;
    CHECK((shard_window(*embed, 2, 1) == W{24, 24, 0, 32}));
    CHECK((shard_window(*ck.plan.find(S::AttnK, 0), 2, 1) == W{16, 16, 0, 32}));
    CHECK((shard_window(*o, 2, 0) == W{0, 32, 0, 32}));
    CHECK((shard_window(*o, 2, 1) == W{0, 32, 32, 32}));
    CHECK((shard_window(*norm, 2, 1) == W{0, 1, 0, 32}));
    CHECK((shard_window(*o, 1, 0) == W{0, 32, 0, 64}));
    CHECK((shard_window(*o, 2, 2) == W{}));

    Nvfp4Stats st;
    CHECK_OK(sample_nvfp4_stats(ck.index, *embed, 1000, &st));
    CHECK(st.count == 48 * 32);
    CHECK(st.abs_max == 6.0f * kTinyScale2);
    CHECK(st.stddev > 0.01 && st.stddev < 0.05);
    CHECK_STATUS(sample_nvfp4_stats(ck.index, *norm, 4, &st), ErrorCode::InvalidArgument, "NVFP4 entry");
    CHECK_OK(verify_nvfp4_dequant(ck.index, ck.plan));

    // Default options insist on the 30B contract; TP=2 is accepted, TP=3 is not.
    CHECK_STATUS(open_muse_glimmer_checkpoint(dir.string(), {}, &ck), kUns, "contract");
    CHECK_OK(open_muse_glimmer_checkpoint(dir.string(), {2, false}, &ck));
    CHECK(ck.plan.tp == 2);
    CHECK_STATUS(open_muse_glimmer_checkpoint(dir.string(), {3, false}, &ck), ErrorCode::InvalidArgument, "tp 1 or 2");
    CHECK(ck.plan.tp == 2); // untouched on failure
}

void test_malformed_checkpoints(const fs::path& root) {
    const std::string l1 = "model.language_model.layers.1.";
    const auto        at = [](Tensors& ts, const std::string& name) -> Tensor& {
        const auto it = std::find_if(ts.begin(), ts.end(), [&](const Tensor& t) { return t.name == name; });
        if (it == ts.end()) {
            std::fprintf(stderr, "test bug: no tensor %s\n", name.c_str());
            std::abort();
        }
        return *it;
    };
    const auto drop = [&](Tensors& ts, const std::string& name) { ts.erase(ts.begin() + (&at(ts, name) - ts.data())); };

    struct Case {
        const char*                   name;
        std::function<void(Tensors&)> mutate;
        std::string                   needle;
    };
    const float             nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    const std::vector<Case> cases = {
        {"missing_weight", [&](Tensors& t) { drop(t, l1 + "self_attn.q_proj.weight"); }, "missing (1): " + l1 + "self_attn.q_proj.weight"},
        {"missing_scale", [&](Tensors& t) { drop(t, "lm_head.weight_scale"); }, "missing (1): lm_head.weight_scale"},
        {"missing_scale2", [&](Tensors& t) { drop(t, l1 + "mlp.up_proj.weight_scale_2"); }, "mlp.up_proj.weight_scale_2"},
        {"missing_norm", [&](Tensors& t) { drop(t, "model.language_model.norm.weight"); }, "missing (1): model.language_model.norm.weight"},
        {"weight_dtype", [&](Tensors& t) { at(t, l1 + "self_attn.k_proj.weight").dtype = "I8"; }, "is I8 [32,16], expected U8 [32,16]"},
        {"weight_shape", [&](Tensors& t) { at(t, l1 + "self_attn.k_proj.weight").shape = {16, 32}; }, "is U8 [16,32], expected U8 [32,16]"},
        {"weight_rank", [&](Tensors& t) { at(t, l1 + "self_attn.k_proj.weight").shape = {512}; }, "is U8 [512], expected U8 [32,16]"},
        {"scale_dtype", [&](Tensors& t) { at(t, l1 + "self_attn.k_proj.weight_scale").dtype = "U8"; }, "expected F8_E4M3 [32,2]"},
        {"scale_shape", [&](Tensors& t) { at(t, l1 + "self_attn.k_proj.weight_scale").shape = {64, 1}; }, "expected F8_E4M3 [32,2]"},
        {"scale2_shape", [&](Tensors& t) { auto& x = at(t, "lm_head.weight_scale_2"); x.shape = {2}; x.data += x.data; }, "expected F32 [] or [1]"},
        {"scale2_dtype", [&](Tensors& t) { at(t, "lm_head.weight_scale_2").dtype = "I32"; }, "expected F32 [] or [1]"},
        {"scale2_zero", [&](Tensors& t) { at(t, "lm_head.weight_scale_2").data = f32_bytes(0.0f); }, "lm_head.weight_scale_2 must be finite"},
        {"scale2_nan", [&](Tensors& t) { at(t, "lm_head.weight_scale_2").data = f32_bytes(nan); }, "lm_head.weight_scale_2 must be finite"},
        {"input_scale_inf", [&](Tensors& t) { at(t, l1 + "mlp.down_proj.input_scale").data = f32_bytes(inf); }, "input_scale must be finite"},
        {"norm_dtype", [&](Tensors& t) { at(t, l1 + "input_layernorm.weight").dtype = "F16"; }, "expected BF16 [32]"},
        {"extra_layer", [&](Tensors& t) { t.push_back({"model.language_model.layers.4.input_layernorm.weight", "BF16", {32}, std::string(64, '\0')}); }, "unexpected (1): model.language_model.layers.4."},
        {"attn_input_scale", [&](Tensors& t) { t.push_back({l1 + "self_attn.q_proj.input_scale", "F32", {}, f32_bytes(1.0f)}); }, "unexpected (1)"},
        {"two_problems", [&](Tensors& t) { drop(t, "lm_head.weight"); t.push_back({"mystery", "U8", {1}, "x"}); }, "missing (1): lm_head.weight; unexpected (1): mystery"},
        {"size_mismatch", [&](Tensors& t) { at(t, "lm_head.weight").data.pop_back(); }, "lm_head.weight"}, // rejected by the index
    };
    for (const Case& k : cases) {
        Tensors ts = tiny_tensors();
        k.mutate(ts);
        const fs::path dir = root / k.name;
        write_checkpoint(dir, kTinyConfig, ts);
        MuseGlimmerCheckpoint ck;
        const Status          st = open_muse_glimmer_checkpoint(dir.string(), kTinyOpts, &ck);
        const int             before = g_fail;
        CHECK_STATUS(st, kFmt, k.needle);
        CHECK(ck.plan.entries.empty() && ck.index.size() == 0);
        if (g_fail != before) std::fprintf(stderr, "  in case %s\n", k.name);
    }

    // Truncated shard.
    {
        const fs::path dir = root / "truncated";
        write_checkpoint(dir, kTinyConfig, tiny_tensors());
        fs::resize_file(dir / "model.safetensors", fs::file_size(dir / "model.safetensors") - 1);
        MuseGlimmerCheckpoint ck;
        CHECK_STATUS(open_muse_glimmer_checkpoint(dir.string(), kTinyOpts, &ck), kFmt, "safetensors");
    }

    // Payload problems that a header-only plan cannot see are caught by the dequant check.
    const auto verify = [&](const char* name, const std::function<void(Tensors&)>& mutate, const char* needle) {
        Tensors ts = tiny_tensors();
        mutate(ts);
        const fs::path dir = root / name;
        write_checkpoint(dir, kTinyConfig, ts);
        MuseGlimmerCheckpoint ck;
        CHECK_OK(open_muse_glimmer_checkpoint(dir.string(), kTinyOpts, &ck));
        CHECK_STATUS(verify_nvfp4_dequant(ck.index, ck.plan, 1000), kFmt, needle);
    };
    verify("nan_block", [&](Tensors& t) { at(t, l1 + "self_attn.o_proj.weight_scale").data[4 * 5 + 2] = '\x7f'; },
           "self_attn.o_proj (tensor row 5): nvfp4: NaN weight_scale at row 0, block 2");
    verify("scale_amax_convention", [&](Tensors& t) { at(t, "lm_head.weight_scale_2").data = f32_bytes(0.01f * 2688.0f); },
           "lm_head: decoded NVFP4 stddev");
    verify("scale_too_small", [&](Tensors& t) { at(t, "lm_head.weight_scale_2").data = f32_bytes(0.01f / 2688.0f); },
           "lm_head: decoded NVFP4 stddev");
}

} // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / ("muse_glimmer_loader_" + std::to_string(::getpid()));
    fs::create_directories(root);
    test_config();
    test_config_malformed();
    // Regression: real multimodal Muse-Glimmer-1.5-30B-NVFP4 uses MIXED_PRECISION with NVFP4 language layers.
    {
        MuseGlimmerConfig ok_mp;
        const std::string mixed_ok = R"({
            "model_type": "muse_glimmer",
            "quantization_config": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.vision_tower.layers.0.attn.q_proj": {"quant_algo": "MXFP8"},
                    "model.language_model.layers.0.self_attn.q_proj": {"quant_algo": "W4A16_NVFP4"}
                }
            },
            "text_config": {
                "model_type": "muse_glimmer_text",
                "vocab_size": 32, "hidden_size": 32, "intermediate_size": 64,
                "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                "head_dim": 8, "sliding_window": 16, "max_position_embeddings": 64,
                "layer_types": ["sliding_attention", "full_attention"]
            }
        })";
        CHECK_OK(MuseGlimmerConfig::parse(mixed_ok, &ok_mp));

        MuseGlimmerConfig bad_mp;
        const std::string mixed_no_nvfp4 = R"({
            "model_type": "muse_glimmer",
            "quantization_config": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.language_model.layers.0.self_attn.q_proj": {"quant_algo": "MXFP8"}
                }
            },
            "text_config": {
                "model_type": "muse_glimmer_text",
                "vocab_size": 32, "hidden_size": 32, "intermediate_size": 64,
                "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                "head_dim": 8, "sliding_window": 16, "max_position_embeddings": 64,
                "layer_types": ["sliding_attention", "full_attention"]
            }
        })";
        CHECK_STATUS(MuseGlimmerConfig::parse(mixed_no_nvfp4, &bad_mp), ErrorCode::Unsupported, "MIXED_PRECISION");
    }
    test_load_plan(root);
    test_malformed_checkpoints(root);
    std::error_code ec;
    fs::remove_all(root, ec);
    return finish("test_muse_glimmer_loader");
}
