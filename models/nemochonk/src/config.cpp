// models/nemochonk/src/config.cpp — Mistral `params.json` -> NemoChonkConfig + `blocks_of_sublayers`.
//
// Field lookup is tolerant about WHERE a field lives (top level, or its section object `wide_residual` /
// `gdp` / `dsa` / `moe`), never about WHETHER it exists: every dimension the pattern needs is required.

#include "nemochonk/config.hpp"

#include "nemochonk/constants.hpp"
#include "nemochonk/nemochonk_tokenizer.hpp"

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace magneto::nemochonk {

Status parse_blocks_of_sublayers(std::string_view pattern, std::vector<NemoChonkBlockSpec>* blocks,
                                 std::vector<uint32_t>* sublayer_to_block) {
    uint32_t pos = 0;
    const NemoChonkPatternError e = nc_check_pattern(pattern, &pos);
    if (e != NemoChonkPatternError::Ok) {
        return Status::Err(ErrorCode::FormatError,
                           "nemochonk: hybrid_layer_pattern invalid at sublayer " + std::to_string(pos) + ": " +
                               std::string(nc_pattern_error_name(e)));
    }
    std::vector<NemoChonkBlockSpec> b;
    std::vector<uint32_t>           s2b(pattern.size(), 0);
    for (uint32_t i = 0; i < pattern.size(); ++i) {
        if (nc_is_mixer_char(pattern[i])) {
            NemoChonkBlockSpec spec;
            spec.block_idx      = uint32_t(b.size());
            spec.mixer_sublayer = i;
            spec.is_dsa         = pattern[i] == '*';
            b.push_back(spec);
        } else {
            NemoChonkBlockSpec& spec = b.back(); // grammar guarantees a preceding mixer
            spec.ffn_sublayer = int32_t(i);
            spec.is_moe       = pattern[i] == 'E';
            spec.is_dense     = pattern[i] == '-';
        }
        s2b[i] = uint32_t(b.size() - 1);
    }
    if (blocks != nullptr) *blocks = std::move(b);
    if (sublayer_to_block != nullptr) *sublayer_to_block = std::move(s2b);
    return Status::Ok();
}

namespace {

using simdjson::dom::element;
using simdjson::dom::element_type;
using simdjson::dom::object;

Status bad(const std::string& m) { return Status::Err(ErrorCode::FormatError, "nemochonk params.json: " + m); }

bool num_of(const element& e, double* out) {
    switch (e.type()) {
        case element_type::INT64: {
            int64_t v = 0;
            if (e.get(v) != simdjson::SUCCESS) return false;
            *out = double(v);
            return true;
        }
        case element_type::UINT64: {
            uint64_t v = 0;
            if (e.get(v) != simdjson::SUCCESS) return false;
            *out = double(v);
            return true;
        }
        case element_type::DOUBLE: {
            double v = 0;
            if (e.get(v) != simdjson::SUCCESS) return false;
            *out = v;
            return true;
        }
        default: return false;
    }
}

// A field may live inside a section object and (unless `search_top == false`) at top level; `keys` are tried
// in order in each place.
struct Lookup {
    object              top;
    std::vector<object> sections;          // searched first, in order
    bool                search_top = true; // false: section-only (keys that collide with trunk keys)

    bool find(std::initializer_list<const char*> keys, element* out) const {
        for (const object& s : sections) {
            for (const char* k : keys) {
                if (s[k].get(*out) == simdjson::SUCCESS) return true;
            }
        }
        if (!search_top) return false;
        for (const char* k : keys) {
            if (top[k].get(*out) == simdjson::SUCCESS) return true;
        }
        return false;
    }
    bool str(std::initializer_list<const char*> keys, std::string* out) const {
        element          e;
        std::string_view sv;
        if (!find(keys, &e) || e.get(sv) != simdjson::SUCCESS) return false;
        *out = std::string(sv);
        return true;
    }
    bool num(std::initializer_list<const char*> keys, double* out) const {
        element e;
        return find(keys, &e) && num_of(e, out);
    }
    // Missing -> false; present but not a non-negative integer -> false with `*invalid = true`.
    bool u32(std::initializer_list<const char*> keys, uint32_t* out, bool* invalid) const {
        double d = 0;
        element e;
        if (!find(keys, &e)) return false;
        if (!num_of(e, &d) || d < 0 || d != std::floor(d) || d > 4294967295.0) {
            *invalid = true;
            return false;
        }
        *out = uint32_t(d);
        return true;
    }
    bool boolean(std::initializer_list<const char*> keys, bool* out) const {
        element e;
        if (!find(keys, &e)) return false;
        bool b = false;
        if (e.get(b) == simdjson::SUCCESS) { *out = b; return true; }
        double d = 0;
        if (num_of(e, &d)) { *out = d != 0.0; return true; }
        return false;
    }
};

// Resolves a dotted object path ("residual.wide_residual.retention") below `top`.
bool sub_object(const object& top, std::string_view path, object* out) {
    object cur = top;
    while (!path.empty()) {
        const size_t           dot = path.find('.');
        const std::string_view seg = path.substr(0, dot);
        element                e;
        if (cur[seg].get(e) != simdjson::SUCCESS || e.get(cur) != simdjson::SUCCESS) return false;
        path = dot == std::string_view::npos ? std::string_view() : path.substr(dot + 1);
    }
    *out = cur;
    return true;
}

// `names` are dotted section paths, searched in order (missing ones are ignored).
Lookup section(const object& top, std::initializer_list<const char*> names, bool search_top = true) {
    Lookup l;
    l.top        = top;
    l.search_top = search_top;
    for (const char* n : names) {
        object o;
        if (sub_object(top, n, &o)) l.sections.push_back(o);
    }
    return l;
}

struct U32Field {
    const char* key;
    uint32_t*   dst;
    const char* alt = nullptr; // optional alias key
};

// Requires every field; `what` prefixes the error.
Status require_u32(const Lookup& l, std::initializer_list<U32Field> fields, const std::string& what) {
    for (const U32Field& f : fields) {
        bool       invalid = false;
        const bool found   = f.alt != nullptr ? l.u32({f.key, f.alt}, f.dst, &invalid) : l.u32({f.key}, f.dst, &invalid);
        if (!found) return bad(std::string(invalid ? "invalid " : "missing required ") + what + "." + f.key);
    }
    return Status::Ok();
}

} // namespace

Status NemoChonkConfig::parse(std::string_view json, NemoChonkConfig* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk config: null out");
    simdjson::dom::parser parser;
    element               root;
    const std::string     padded(json);
    if (auto e = parser.parse(padded).get(root)) return bad(simdjson::error_message(e));
    object top;
    if (root.get(top) != simdjson::SUCCESS) return bad("root is not an object");

    NemoChonkConfig c;
    {
        std::string_view mt;
        if (top["model_type"].get(mt) == simdjson::SUCCESS) c.model_type = std::string(mt);
    }

    const Lookup t = section(top, {});
    if (auto s = require_u32(t, {{"dim", &c.dim, nullptr}, {"vocab_size", &c.vocab_size, nullptr}, {"n_layers", &c.n_layers, nullptr}},
                             "params");
        !s.ok())
        return s;
    {
        std::string_view pat;
        if (top["hybrid_layer_pattern"].get(pat) != simdjson::SUCCESS) return bad("missing required hybrid_layer_pattern (string)");
        c.hybrid_layer_pattern = std::string(pat);
    }
    if (c.hybrid_layer_pattern.size() != c.n_layers) {
        return bad("hybrid_layer_pattern length " + std::to_string(c.hybrid_layer_pattern.size()) + " != n_layers " +
                   std::to_string(c.n_layers));
    }
    if (auto s = parse_blocks_of_sublayers(c.hybrid_layer_pattern, &c.blocks, &c.sublayer_to_block); !s.ok()) return s;

    double d = 0;
    if (t.num({"norm_eps", "rms_norm_eps"}, &d)) c.rms_norm_eps = d;
    (void)t.boolean({"unemb_logits_in_fp32"}, &c.unemb_logits_in_fp32);
    if (t.num({"max_position_embeddings", "max_seq_len"}, &d) && d > 0) c.max_seq_len = uint64_t(d);
    {
        bool invalid = false;
        if (!t.u32({"head_dim"}, &c.head_dim, &invalid) && invalid) return bad("invalid head_dim");
    }

    // ---- wide residual: `residual.wide_residual` | `wide_residual` | `residual` | top level ----
    {
        const Lookup w = section(top, {"residual.wide_residual", "wide_residual", "residual"});
        const Lookup r = section(top, {"residual.wide_residual.retention", "wide_residual.retention", "residual.retention"},
                                 /*search_top=*/false);
        bool invalid = false;
        if (!w.u32({"num_residuals"}, &c.num_residuals, &invalid) || c.num_residuals == 0)
            return bad(invalid ? "invalid num_residuals" : "missing required num_residuals");
        if (w.num({"write_init_scale", "wide_residual_write_init_scale"}, &d)) c.wide_residual_write_init_scale = d;
        if (r.num({"init"}, &d) || w.num({"retention_init", "wide_residual_retention_init"}, &d))
            c.wide_residual_retention_init = d;
        if (r.num({"max_forget"}, &d) || w.num({"max_forget", "wide_residual_max_forget"}, &d))
            c.wide_residual_max_forget = d;
        else if (c.num_residuals > 1)
            return bad("missing required wide_residual retention.max_forget (num_residuals > 1)");
        (void)w.boolean({"wide_embedding"}, &c.wide_embedding);
    }

    // ---- clamped ReLU^2 scale (dense FFN + MoE): top-level, or moe.* ----
    {
        const Lookup cl = section(top, {"moe", "moe_args"});
        if (cl.num({"squared_relu_tanh_clamp_scale", "activation_tanh_clamp_scale"}, &d)) {
            c.squared_relu_tanh_clamp_scale   = d;
            c.moe.activation_tanh_clamp_scale = d;
        } else if (c.num_dense_ffn() > 0 || c.num_moe_blocks() > 0) {
            return bad("missing required squared_relu_tanh_clamp_scale");
        }
    }

    // ---- GDP ----
    if (c.num_gdp_blocks() > 0) {
        const Lookup g = section(top, {"gdp", "gdp_args"});
        if (auto s = require_u32(g,
                                 {{"n_qk_heads", &c.gdp.n_qk_heads, nullptr},
                                  {"n_v_heads", &c.gdp.n_v_heads, nullptr},
                                  {"qk_head_dim", &c.gdp.qk_head_dim, nullptr},
                                  {"v_head_dim", &c.gdp.v_head_dim, nullptr},
                                  {"conv_kernel_size", &c.gdp.conv_kernel_size, nullptr},
                                  {"num_householder", &c.gdp.num_householder, nullptr}},
                                 "gdp");
            !s.ok())
            return s;
        if (c.gdp.n_qk_heads == 0 || c.gdp.n_v_heads == 0 || c.gdp.qk_head_dim == 0 || c.gdp.v_head_dim == 0 ||
            c.gdp.num_householder == 0 || c.gdp.conv_kernel_size == 0)
            return bad("gdp dimensions must be non-zero");
    }

    // ---- DSA ----
    if (c.num_dsa_blocks() > 0) {
        // Attention dims are TOP-LEVEL (n_heads / n_kv_heads / head_dim); the `dsa` section is the INDEXER and is
        // looked up section-only, since its `n_heads` / `head_dim` / `norm_eps` collide with top-level keys.
        const Lookup top_only = section(top, {});
        if (auto s = require_u32(top_only,
                                 {{"n_heads", &c.dsa.n_heads, nullptr},
                                  {"n_kv_heads", &c.dsa.n_kv_heads, nullptr},
                                  {"head_dim", &c.dsa.head_dim, nullptr}},
                                 "params");
            !s.ok())
            return s;
        const Lookup ix = section(top, {"dsa", "dsa_args", "indexer"}, /*search_top=*/false);
        if (auto s = require_u32(ix,
                                 {{"n_heads", &c.dsa.index_n_heads, "index_n_heads"},
                                  {"head_dim", &c.dsa.index_head_dim, "index_head_dim"},
                                  {"topk", &c.dsa.index_topk, "index_topk"}},
                                 "dsa");
            !s.ok())
            return s;
        if (c.dsa.n_heads == 0 || c.dsa.n_kv_heads == 0 || c.dsa.head_dim == 0) return bad("dsa dimensions must be non-zero");
        if (c.dsa.index_n_heads == 0 || c.dsa.index_head_dim == 0 || c.dsa.index_topk == 0)
            return bad("dsa indexer dimensions must be non-zero");
        if (ix.num({"norm_eps", "indexer_norm_eps"}, &d)) c.dsa.indexer_norm_eps = d;
        c.head_dim = c.dsa.head_dim;
    }

    // ---- dense FFN hidden (top-level Mistral `hidden_dim`, or inside `dsa`) ----
    if (c.num_dense_ffn() > 0) {
        const Lookup h = section(top, {});
        bool invalid = false;
        if (!h.u32({"hidden_dim"}, &c.hidden_dim, &invalid)) {
            const Lookup hd = section(top, {"dsa", "dsa_args"});
            if (!hd.u32({"hidden_dim"}, &c.hidden_dim, &invalid) || c.hidden_dim == 0)
                return bad("pattern has dense FFN ('-') sublayers but no hidden_dim");
        }
    }

    // ---- MoE ----
    if (c.num_moe_blocks() > 0) {
        const Lookup m = section(top, {"moe", "moe_args"});
        if (auto s = require_u32(m,
                                 {{"num_experts", &c.moe.num_experts, nullptr},
                                  {"num_experts_per_tok", &c.moe.topk, "topk"},
                                  {"expert_hidden_dim", &c.moe.expert_hidden_dim, nullptr},
                                  {"expert_latent_dim", &c.moe.expert_latent_dim, nullptr}},
                                 "moe");
            !s.ok())
            return s;
        if (!m.num({"routed_scale"}, &c.moe.routed_scale)) return bad("missing required moe.routed_scale");
        (void)m.boolean({"shortcut_moe_pos1"}, &c.moe.shortcut_moe_pos1);
        (void)m.str({"router_bias_space"}, &c.moe.router_bias_space);
        if (c.moe.num_experts == 0 || c.moe.topk == 0 || c.moe.topk > c.moe.num_experts || c.moe.expert_hidden_dim == 0 ||
            c.moe.expert_latent_dim == 0)
            return bad("moe dimensions invalid (zero, or topk > num_experts)");
        if (c.moe.expert_latent_dim % kMxfp4BlockSize != 0 || c.moe.expert_hidden_dim % kMxfp4BlockSize != 0)
            return bad("moe expert_latent_dim / expert_hidden_dim must be multiples of the MXFP4 block (32)");
    }

    // ---- MTP: `mtp.{n_layers, depth}` (section-only), legacy `mtp_depth` at top level / inside `moe` ----
    {
        const Lookup mt = section(top, {"mtp"}, /*search_top=*/false);
        bool invalid = false;
        if (!mt.u32({"n_layers", "num_layers"}, &c.mtp_n_layers, &invalid) && invalid) return bad("invalid mtp.n_layers");
        if (!mt.u32({"depth", "mtp_depth"}, &c.mtp_depth, &invalid)) {
            if (invalid) return bad("invalid mtp.depth");
            const Lookup legacy = section(top, {"moe", "moe_args"});
            if (!legacy.u32({"mtp_depth", "num_mtp_layers"}, &c.mtp_depth, &invalid) && invalid) return bad("invalid mtp_depth");
        }
    }

    *out = std::move(c);
    return Status::Ok();
}

Status NemoChonkConfig::load_file(const std::string& path, NemoChonkConfig* out) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(path);
    if (fs::is_directory(p, ec)) p /= "params.json";
    std::ifstream f(p, std::ios::binary);
    if (!f) return Status::Err(ErrorCode::IoError, "nemochonk config: cannot read " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse(ss.str(), out);
}

// ---------------------------------------------------------------------------------------------------------
// tekken.json reader (kept in this TU so simdjson stays confined to one file of the module; the tokenizer
// itself is in nemochonk_tokenizer.cpp).
namespace {

bool b64_decode(std::string_view in, std::string* out) {
    static const auto table = [] {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) t[uint8_t(a[i])] = int8_t(i);
        return t;
    }();
    out->clear();
    uint32_t acc  = 0;
    int      bits = 0;
    for (char ch : in) {
        if (ch == '=') break;
        const int8_t v = table[uint8_t(ch)];
        if (v < 0) return false;
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out->push_back(char((acc >> bits) & 0xFF));
        }
    }
    return true;
}

Status tk_err(const std::string& m) { return Status::Err(ErrorCode::FormatError, "tekken.json: " + m); }

} // namespace

Status TekkenTokenizer::from_json(std::string_view tekken_json, std::unique_ptr<TekkenTokenizer>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "tekken tokenizer: null out");
    simdjson::dom::parser parser;
    element               root;
    const std::string     padded(tekken_json);
    if (auto e = parser.parse(padded).get(root)) return tk_err(simdjson::error_message(e));

    TekkenModelParts parts;
    object           cfg;
    if (root["config"].get(cfg) != simdjson::SUCCESS) return tk_err("missing `config` object");
    {
        std::string_view sv;
        if (cfg["pattern"].get(sv) != simdjson::SUCCESS) return tk_err("missing config.pattern");
        parts.pattern = std::string(sv);
        if (cfg["version"].get(sv) == simdjson::SUCCESS) parts.version = std::string(sv);
        double d = 0;
        element e;
        if (cfg["default_num_special_tokens"].get(e) != simdjson::SUCCESS || !num_of(e, &d) || d < 1 || d > 1e7)
            return tk_err("missing/invalid config.default_num_special_tokens");
        parts.num_special_tokens = uint32_t(d);
        if (cfg["default_vocab_size"].get(e) == simdjson::SUCCESS) {
            if (!num_of(e, &d) || d < 1 || d > 4e9) return tk_err("invalid config.default_vocab_size");
            parts.vocab_size = uint32_t(d);
        }
    }

    // vocab: [{rank, token_bytes (base64), token_str}] -> bytes by rank (ranks must be contiguous from 0).
    {
        simdjson::dom::array vocab;
        if (root["vocab"].get(vocab) != simdjson::SUCCESS) return tk_err("missing `vocab` array");
        std::vector<std::string> by_rank;
        std::vector<uint8_t>     have;
        by_rank.reserve(vocab.size());
        for (element v : vocab) {
            double           d = 0;
            element          re;
            std::string_view b64;
            if (v["rank"].get(re) != simdjson::SUCCESS || !num_of(re, &d) || d < 0 || d > 4e9 || d != std::floor(d))
                return tk_err("vocab entry without a valid rank");
            if (v["token_bytes"].get(b64) != simdjson::SUCCESS) return tk_err("vocab entry without token_bytes");
            const size_t r = size_t(d);
            if (r >= by_rank.size()) { by_rank.resize(r + 1); have.resize(r + 1, 0); }
            if (have[r]) return tk_err("duplicate vocab rank " + std::to_string(r));
            if (!b64_decode(b64, &by_rank[r])) return tk_err("bad base64 at vocab rank " + std::to_string(r));
            have[r] = 1;
        }
        const size_t keep = parts.vocab_size != 0 && parts.vocab_size > parts.num_special_tokens
                                ? std::min<size_t>(by_rank.size(), parts.vocab_size - parts.num_special_tokens)
                                : by_rank.size();
        for (size_t r = 0; r < keep; ++r) {
            if (!have[r]) return tk_err("vocab rank gap at " + std::to_string(r));
        }
        by_rank.resize(keep);
        parts.bpe_tokens = std::move(by_rank);
    }

    // special_tokens: [{rank, token_str, is_control}] -> token_str by id.
    {
        simdjson::dom::array sp;
        if (root["special_tokens"].get(sp) != simdjson::SUCCESS) return tk_err("missing `special_tokens` array");
        for (element v : sp) {
            double           d = 0;
            element          re;
            std::string_view s;
            if (v["rank"].get(re) != simdjson::SUCCESS || !num_of(re, &d) || d < 0 || d != std::floor(d))
                return tk_err("special token without a valid rank");
            if (v["token_str"].get(s) != simdjson::SUCCESS) return tk_err("special token without token_str");
            const size_t id = size_t(d);
            if (id >= parts.num_special_tokens) return tk_err("special token rank >= default_num_special_tokens");
            if (id >= parts.special_tokens.size()) parts.special_tokens.resize(id + 1);
            if (!parts.special_tokens[id].empty()) return tk_err("duplicate special token rank " + std::to_string(id));
            parts.special_tokens[id] = std::string(s);
        }
    }
    return from_parts(std::move(parts), out);
}

Status TekkenTokenizer::load(const std::string& path, std::unique_ptr<TekkenTokenizer>* out) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(path);
    if (fs::is_directory(p, ec)) p /= "tekken.json";
    std::ifstream f(p, std::ios::binary);
    if (!f) return Status::Err(ErrorCode::IoError, "tekken tokenizer: cannot read " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return from_json(ss.str(), out);
}

// ---------------------------------------------------------------------------------------------------------
Status NemoChonkConfig::validate_tp(uint32_t tp) const {
    auto err = [&](const std::string& m) {
        return Status::Err(ErrorCode::InvalidArgument, "nemochonk tp=" + std::to_string(tp) + ": " + m);
    };
    if (tp != 1 && tp != 2) return err("only tp 1 or 2 is supported");
    if (vocab_size % tp != 0) return err("vocab_size not divisible (vocab-parallel tok_embeddings/output)");
    if (num_gdp_blocks() > 0) {
        if (gdp.n_qk_heads % tp != 0 || gdp.n_v_heads % tp != 0) return err("GDP heads not divisible");
        if (gdp.n_v_heads % gdp.n_qk_heads != 0 && gdp.n_qk_heads % gdp.n_v_heads != 0)
            return err("GDP n_v_heads / n_qk_heads not integer-related");
    }
    if (num_dsa_blocks() > 0 && dsa.n_heads % tp != 0) return err("DSA n_heads not divisible");
    if (num_dense_ffn() > 0 && hidden_dim % tp != 0) return err("dense hidden_dim not divisible");
    if (num_moe_blocks() > 0 && moe.expert_hidden_dim % (tp * kMxfp4BlockSize) != 0)
        return err("routed expert_hidden_dim / tp not a multiple of the MXFP4 block (32)");
    return Status::Ok();
}

} // namespace magneto::nemochonk
