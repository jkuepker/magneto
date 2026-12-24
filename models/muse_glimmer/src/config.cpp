// models/muse_glimmer/src/config.cpp — HF config.json parsing and validation.

#include "muse_glimmer/config.hpp"

#include "muse_glimmer/nvfp4.hpp"

#include <simdjson.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

namespace magneto::muse_glimmer {

namespace {

using simdjson::dom::array;
using simdjson::dom::element;
using simdjson::dom::object;

constexpr uint32_t kMaxLayers = 4096; // sanity bound before any per-layer allocation

Status bad(const std::string& m) { return Status::Err(ErrorCode::FormatError, "muse_glimmer config: " + m); }
Status unsupported(const std::string& m) { return Status::Err(ErrorCode::Unsupported, "muse_glimmer config: " + m); }

struct Fields {
    object top;
    object text;
    bool   has_text = false;

    // False when the key is absent or null in both places.
    bool find(const char* key, element* out) const {
        if (has_text && text[key].get(*out) == simdjson::SUCCESS && !out->is_null()) return true;
        return top[key].get(*out) == simdjson::SUCCESS && !out->is_null();
    }
};

Status to_u32(const element& e, const char* key, uint32_t* out) {
    uint64_t v = 0;
    if (e.get(v) != simdjson::SUCCESS || v == 0 || v > UINT32_MAX) {
        return bad(std::string(key) + " must be a positive 32-bit integer");
    }
    *out = uint32_t(v);
    return Status::Ok();
}

Status to_f32(const element& e, const char* key, float* out) {
    double d = 0;
    if (e.get(d) != simdjson::SUCCESS) return bad(std::string(key) + " must be a number");
    const float f = float(d);
    if (!std::isfinite(f) || !(f > 0.0f)) return bad(std::string(key) + " must be finite and > 0 in FP32");
    *out = f;
    return Status::Ok();
}

// `rope_theta` lives at the config level or inside `rope_parameters` / `rope_scaling`. Only plain RoPE is supported.
Status parse_rope(const Fields& f, MuseGlimmerConfig* c) {
    element e;
    bool    have = false;
    if (f.find("rope_theta", &e)) {
        if (Status s = to_f32(e, "rope_theta", &c->rope_theta); !s.ok()) return s;
        have = true;
    }
    for (const char* key : {"rope_parameters", "rope_scaling"}) {
        if (!f.find(key, &e)) continue;
        object rope;
        if (e.get(rope) != simdjson::SUCCESS) return bad(std::string(key) + " must be an object");
        for (const char* type_key : {"rope_type", "type"}) {
            element          t;
            std::string_view type;
            if (rope[type_key].get(t) != simdjson::SUCCESS || t.is_null()) continue;
            if (t.get(type) != simdjson::SUCCESS || type != "default") {
                return unsupported(std::string(key) + "." + type_key + " must be \"default\"");
            }
        }
        element t;
        if (rope["rope_theta"].get(t) == simdjson::SUCCESS) {
            float theta = 0;
            if (Status s = to_f32(t, "rope_theta", &theta); !s.ok()) return s;
            if (have && theta != c->rope_theta) return bad(std::string(key) + ".rope_theta conflicts with rope_theta");
            c->rope_theta = theta;
            have          = true;
        } else if (!have) {
            return bad(std::string(key) + " is present but has no rope_theta");
        }
    }
    if (!have) c->defaulted.emplace_back("rope_theta");
    return Status::Ok();
}

Status parse_layer_types(const Fields& f, MuseGlimmerConfig* c) {
    c->full_attention.resize(c->num_layers);
    element e;
    if (!f.find("layer_types", &e)) {
        for (uint32_t l = 0; l < c->num_layers; ++l) c->full_attention[l] = is_full_attention_layer(l) ? 1 : 0;
        c->defaulted.emplace_back("layer_types");
        return Status::Ok();
    }
    array a;
    if (e.get(a) != simdjson::SUCCESS) return bad("layer_types must be an array");
    uint32_t l = 0;
    for (const element t : a) {
        std::string_view s;
        if (t.get(s) != simdjson::SUCCESS || (s != "full_attention" && s != "sliding_attention")) {
            return bad("layer_types[" + std::to_string(l) + "] must be \"full_attention\" or \"sliding_attention\"");
        }
        if (l < c->num_layers) c->full_attention[l] = s == "full_attention" ? 1 : 0;
        ++l;
    }
    if (l != c->num_layers) {
        return bad("layer_types has " + std::to_string(l) + " entries, expected " + std::to_string(c->num_layers));
    }
    return Status::Ok();
}

} // namespace

Status MuseGlimmerConfig::parse(std::string_view json, MuseGlimmerConfig* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer config: null out");
    simdjson::dom::parser         parser;
    const simdjson::padded_string padded(json);
    element                       root;
    if (const auto e = parser.parse(padded).get(root)) return bad(simdjson::error_message(e));

    Fields f;
    if (root.get(f.top) != simdjson::SUCCESS) return bad("root is not an object");
    element e;
    if (f.top["text_config"].get(e) == simdjson::SUCCESS && !e.is_null()) {
        if (e.get(f.text) != simdjson::SUCCESS) return bad("text_config must be an object");
        f.has_text = true;
    }
    const auto is_mg = [](const object& o) {
        std::string_view mt;
        return o["model_type"].get(mt) == simdjson::SUCCESS && (mt == "muse_glimmer" || mt == "muse_glimmer_text");
    };
    if (!is_mg(f.top) && !(f.has_text && is_mg(f.text))) {
        return unsupported("model_type is not muse_glimmer / muse_glimmer_text");
    }

    MuseGlimmerConfig                       c;
    const std::pair<const char*, uint32_t*> required[] = {
        {"vocab_size", &c.vocab_size},
        {"hidden_size", &c.hidden_size},
        {"intermediate_size", &c.intermediate_size},
        {"num_hidden_layers", &c.num_layers},
        {"num_attention_heads", &c.num_heads},
        {"num_key_value_heads", &c.num_kv_heads},
        {"head_dim", &c.head_dim},
    };
    for (const auto& [key, dst] : required) {
        if (!f.find(key, &e)) return bad(std::string("missing required ") + key);
        if (Status s = to_u32(e, key, dst); !s.ok()) return s;
    }
    if (c.num_layers > kMaxLayers) return bad("num_hidden_layers is implausibly large");

    const std::pair<const char*, uint32_t*> optional_u32[] = {
        {"sliding_window", &c.sliding_window},
        {"max_position_embeddings", &c.max_position_embeddings},
    };
    for (const auto& [key, dst] : optional_u32) {
        if (!f.find(key, &e)) {
            c.defaulted.emplace_back(key);
        } else if (Status s = to_u32(e, key, dst); !s.ok()) {
            return s;
        }
    }
    const std::pair<const char*, float*> optional_f32[] = {
        {"rms_norm_eps", &c.rms_norm_eps},
        {"post_norm_eps", &c.post_norm_eps},
        {"qk_scale_factor", &c.qk_scale_factor},
        {"output_multiplier", &c.output_multiplier},
        {"final_logit_softcapping", &c.final_softcap},
    };
    for (const auto& [key, dst] : optional_f32) {
        if (!f.find(key, &e)) {
            c.defaulted.emplace_back(key);
        } else if (Status s = to_f32(e, key, dst); !s.ok()) {
            return s;
        }
    }
    if (Status s = parse_rope(f, &c); !s.ok()) return s;
    if (Status s = parse_layer_types(f, &c); !s.ok()) return s;

    if (f.find("tie_word_embeddings", &e)) {
        bool tied = false;
        if (e.get(tied) != simdjson::SUCCESS) return bad("tie_word_embeddings must be a boolean");
        if (tied) return unsupported("tie_word_embeddings=true (the contract has a separate lm_head)");
    }
    if (f.find("quantization_config", &e)) {
        object q;
        if (e.get(q) != simdjson::SUCCESS) return bad("quantization_config must be an object");
        element a;
        if (q["quant_algo"].get(a) == simdjson::SUCCESS && !a.is_null()) {
            std::string_view algo;
            if (a.get(algo) != simdjson::SUCCESS) return bad("quantization_config.quant_algo must be a string");
            if (algo == "MIXED_PRECISION") {
                bool has_nvfp4 = false;
                element ql_el;
                object  ql_obj;
                if (q["quantized_layers"].get(ql_el) == simdjson::SUCCESS && ql_el.get(ql_obj) == simdjson::SUCCESS) {
                    for (auto field : ql_obj) {
                        object layer_q;
                        element la;
                        std::string_view lalgo;
                        if (field.value.get(layer_q) == simdjson::SUCCESS &&
                            layer_q["quant_algo"].get(la) == simdjson::SUCCESS &&
                            la.get(lalgo) == simdjson::SUCCESS &&
                            lalgo.find("NVFP4") != std::string_view::npos) {
                            has_nvfp4 = true;
                            break;
                        }
                    }
                }
                if (!has_nvfp4) {
                    return unsupported("quant_algo 'MIXED_PRECISION' has no NVFP4 quantized_layers");
                }
            } else if (algo.find("NVFP4") == std::string_view::npos) {
                return unsupported("quant_algo '" + std::string(algo) + "' is not NVFP4");
            }
        }
    }

    if (Status s = c.validate(); !s.ok()) return s;
    *out = std::move(c);
    return Status::Ok();
}

Status MuseGlimmerConfig::load_file(const std::string& path, MuseGlimmerConfig* out) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path        p(path);
    if (fs::is_directory(p, ec)) p /= "config.json";
    std::ifstream f(p, std::ios::binary);
    if (!f) return Status::Err(ErrorCode::IoError, "muse_glimmer config: cannot read '" + p.string() + "'");
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse(ss.str(), out);
}

Status MuseGlimmerConfig::validate() const {
    if (vocab_size == 0 || hidden_size == 0 || intermediate_size == 0 || num_layers == 0 || num_heads == 0 ||
        num_kv_heads == 0 || head_dim == 0 || sliding_window == 0 || max_position_embeddings == 0) {
        return bad("dimensions must be non-zero");
    }
    if (num_heads % num_kv_heads != 0) return bad("num_attention_heads is not a multiple of num_key_value_heads");
    if (head_dim % 2 != 0) return bad("head_dim must be even (RoPE)");
    // Input dim (K) of every NVFP4 linear: hidden (embed, lm_head, q/k/v/gate, mlp gate/up), q_dim (o), FFN (down).
    if (hidden_size % kNvfp4Group != 0) return bad("hidden_size is not a multiple of the NVFP4 group (16)");
    if (intermediate_size % kNvfp4Group != 0) return bad("intermediate_size is not a multiple of the NVFP4 group (16)");
    if (q_dim() % kNvfp4Group != 0) return bad("num_attention_heads * head_dim is not a multiple of the NVFP4 group (16)");
    if (full_attention.size() != num_layers) return bad("layer pattern does not cover num_hidden_layers");
    for (const float v : {rope_theta, rms_norm_eps, post_norm_eps, qk_scale_factor, output_multiplier, final_softcap}) {
        if (!std::isfinite(v) || !(v > 0.0f)) return bad("scalars must be finite and > 0");
    }
    return Status::Ok();
}

Status MuseGlimmerConfig::validate_contract() const {
    if (Status s = validate(); !s.ok()) return s;
    std::string diff;
    const auto  want = [&diff](const std::string& key, auto got, auto expected) {
        if (got == expected) return;
        std::ostringstream ss;
        ss.precision(9);
        ss << (diff.empty() ? "" : ", ") << key << "=" << got << " (expected " << expected << ")";
        diff += ss.str();
    };
    want("vocab_size", vocab_size, kVocabSize);
    want("hidden_size", hidden_size, kHiddenSize);
    want("intermediate_size", intermediate_size, kIntermediateSize);
    want("num_hidden_layers", num_layers, kNumLayers);
    want("num_attention_heads", num_heads, kNumHeads);
    want("num_key_value_heads", num_kv_heads, kNumKvHeads);
    want("head_dim", head_dim, kHeadDim);
    want("sliding_window", sliding_window, kSlidingWindow);
    want("max_position_embeddings", max_position_embeddings, kMaxPositionEmbeddings);
    want("rope_theta", rope_theta, kRopeTheta);
    want("rms_norm_eps", rms_norm_eps, kRmsNormEps);
    want("post_norm_eps", post_norm_eps, kPostNormEps);
    want("qk_scale_factor", qk_scale_factor, kQkScaleFactor);
    want("output_multiplier", output_multiplier, kOutputMultiplier);
    want("final_logit_softcapping", final_softcap, kFinalSoftcap);
    const auto type_name = [](bool full) { return std::string(full ? "full_attention" : "sliding_attention"); };
    for (uint32_t l = 0; l < num_layers; ++l) {
        want("layer_types[" + std::to_string(l) + "]", type_name(is_full(l)), type_name(is_full_attention_layer(l)));
    }
    if (!diff.empty()) return unsupported("not the Muse-Glimmer-1.5-30B contract: " + diff);
    return Status::Ok();
}

Status MuseGlimmerConfig::validate_tp(uint32_t tp) const {
    const auto err = [tp](const char* m) {
        return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer tp=" + std::to_string(tp) + ": " + m);
    };
    if (tp != 1 && tp != 2) return err("only tp 1 or 2 is supported");
    if (vocab_size % tp != 0) return err("vocab_size not divisible");
    if (num_heads % tp != 0 || num_kv_heads % tp != 0) return err("attention heads not divisible");
    if (q_dim() % (uint64_t(tp) * kNvfp4Group) != 0) return err("o_proj input shard is not NVFP4 group aligned");
    if (intermediate_size % (tp * kNvfp4Group) != 0) return err("down_proj input shard is not NVFP4 group aligned");
    return Status::Ok();
}

} // namespace magneto::muse_glimmer
