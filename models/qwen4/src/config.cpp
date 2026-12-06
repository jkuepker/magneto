#include "qwen4/config.hpp"

#include <simdjson.h>

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace magneto::qwen4 {

namespace {

using simdjson::dom::element;
using simdjson::dom::element_type;
using simdjson::dom::object;

Status bad(const std::string& m) { return Status::Err(ErrorCode::FormatError, "qwen4 config: " + m); }

// Reads a number that may be encoded as int or double (e.g. `1e7`, `10000000.0`, `2048`).
bool get_num(const object& o, const char* key, double* out) {
    element e;
    if (o[key].get(e) != simdjson::SUCCESS) return false;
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

bool get_u32(const object& o, const char* key, uint32_t* out) {
    double d;
    if (!get_num(o, key, &d) || d < 0 || d != std::floor(d) || d > 4294967295.0) return false;
    *out = uint32_t(d);
    return true;
}

} // namespace

namespace {

// Parses a top-level HF config object (with `text_config`, or a bare text config).
Status parse_top(object top, Qwen4Config* out) {
    Qwen4Config c;
    object tc = top;
    {
        element t;
        if (top["text_config"].get(t) == simdjson::SUCCESS && t.get(tc) != simdjson::SUCCESS)
            return bad("text_config not an object");
    }
    std::string_view mt;
    if (tc["model_type"].get(mt) == simdjson::SUCCESS) c.model_type = std::string(mt);
    else if (top["model_type"].get(mt) == simdjson::SUCCESS) c.model_type = std::string(mt);
    if (c.model_type != "qwen4_moe" && c.model_type != "qwen4_moe_text")
        return bad("unsupported model_type '" + c.model_type + "'");

    struct Req {
        const char* k;
        uint32_t*   d;
    };
    const Req reqs[] = {
        {"hidden_size", &c.hidden_size},
        {"vocab_size", &c.vocab_size},
        {"num_hidden_layers", &c.num_hidden_layers},
        {"linear_num_key_heads", &c.linear_num_key_heads},
        {"linear_key_head_dim", &c.linear_key_head_dim},
        {"linear_num_value_heads", &c.linear_num_value_heads},
        {"linear_value_head_dim", &c.linear_value_head_dim},
        {"num_attention_heads", &c.num_attention_heads},
        {"num_key_value_heads", &c.num_key_value_heads},
        {"head_dim", &c.head_dim},
        {"num_experts", &c.num_experts},
        {"num_experts_per_tok", &c.num_experts_per_tok},
        {"moe_intermediate_size", &c.moe_intermediate_size},
        {"shared_expert_intermediate_size", &c.shared_expert_intermediate_size},
    };
    for (const auto& r : reqs) {
        if (!get_u32(tc, r.k, r.d)) return bad(std::string("missing/invalid required field '") + r.k + "'");
    }

    double d;
    if (get_num(tc, "max_position_embeddings", &d)) c.max_position_embeddings = uint64_t(d);
    if (get_num(tc, "rms_norm_eps", &d)) c.rms_norm_eps = d;
    {
        bool nt = true;
        if (tc["norm_topk_prob"].get(nt) == simdjson::SUCCESS) c.norm_topk_prob = nt;
    }
    (void)get_u32(tc, "hc_count", &c.hc_count);
    (void)get_u32(tc, "hc_lowrank", &c.hc_lowrank);
    (void)get_u32(tc, "ngram_size", &c.ngram_size);
    (void)get_u32(tc, "heads_per_ngram", &c.heads_per_ngram);
    (void)get_u32(tc, "ple_embed_dim", &c.ple_embed_dim);
    (void)get_u32(tc, "ple_conv_kernel_size", &c.ple_conv_kernel_size);
    (void)get_u32(tc, "split_ngram_parts", &c.split_ngram_parts);
    (void)get_u32(tc, "linear_conv_kernel_dim", &c.linear_conv_kernel_dim);
    (void)get_u32(tc, "indexer_n_heads", &c.indexer_n_heads);
    (void)get_u32(tc, "indexer_kv_heads", &c.indexer_kv_heads);
    (void)get_u32(tc, "indexer_head_dim", &c.indexer_head_dim);
    (void)get_u32(tc, "indexer_compress_ratio", &c.indexer_compress_ratio);
    (void)get_u32(tc, "indexer_budget", &c.indexer_budget);
    (void)get_u32(tc, "mtp_num_hidden_layers", &c.mtp_num_hidden_layers);

    // rope_theta / partial_rotary_factor: nested `rope_parameters` / `rope_scaling` first, then flat keys win.
    for (const char* nest : {"rope_parameters", "rope_scaling"}) {
        object  rp;
        element e;
        if (tc[nest].get(e) == simdjson::SUCCESS && e.get(rp) == simdjson::SUCCESS) {
            if (get_num(rp, "rope_theta", &d)) c.rope_theta = d;
            if (get_num(rp, "partial_rotary_factor", &d)) c.partial_rotary_factor = d;
        }
    }
    if (get_num(tc, "rope_theta", &d)) c.rope_theta = d;
    if (get_num(tc, "partial_rotary_factor", &d)) c.partial_rotary_factor = d;

    // layer_types
    {
        simdjson::dom::array arr;
        if (tc["layer_types"].get(arr) == simdjson::SUCCESS) {
            for (element e : arr) {
                std::string_view s;
                if (e.get(s) != simdjson::SUCCESS) return bad("layer_types entry is not a string");
                if (s == "linear_attention") c.layer_types.push_back(Qwen4LayerType::LinearAttention);
                else if (s == "full_attention" || s == "indexed_attention" || s == "sparse_attention")
                    c.layer_types.push_back(Qwen4LayerType::FullAttention);
                else return bad("unknown layer_type '" + std::string(s) + "'");
            }
        } else {
            // Spec default: every 4th layer (3,7,...) is full attention.
            for (uint32_t i = 0; i < c.num_hidden_layers; ++i)
                c.layer_types.push_back((i + 1) % 4 == 0 ? Qwen4LayerType::FullAttention
                                                         : Qwen4LayerType::LinearAttention);
        }
        if (c.layer_types.size() != c.num_hidden_layers) return bad("layer_types.size() != num_hidden_layers");
    }

    // ple_layer_ids: 1-indexed -> 0-indexed
    {
        simdjson::dom::array arr;
        if (tc["ple_layer_ids"].get(arr) == simdjson::SUCCESS) {
            for (element e : arr) {
                int64_t v = 0;
                if (e.get(v) != simdjson::SUCCESS || v < 1 || uint64_t(v) > c.num_hidden_layers)
                    return bad("ple_layer_ids entries must be 1-indexed layer ids within [1, num_hidden_layers]");
                c.ple_layer_ids.push_back(uint32_t(v - 1));
            }
        }
    }

    // eos_token_id: int or array (text_config first, then top level)
    for (const object* o : {&tc, &top}) {
        element e;
        if ((*o)["eos_token_id"].get(e) != simdjson::SUCCESS) continue;
        if (e.type() == element_type::ARRAY) {
            simdjson::dom::array a;
            if (e.get(a) != simdjson::SUCCESS) continue;
            for (element x : a) {
                int64_t v = 0;
                if (x.get(v) == simdjson::SUCCESS) c.eos_token_ids.push_back(int32_t(v));
            }
        } else {
            int64_t v = 0;
            if (e.get(v) == simdjson::SUCCESS) c.eos_token_ids.push_back(int32_t(v));
        }
        break;
    }

    // FP8 block quantization (`quantization_config` at top level or inside text_config)
    for (const object* o : {&top, &tc}) {
        object  q;
        element e;
        if ((*o)["quantization_config"].get(e) != simdjson::SUCCESS || e.get(q) != simdjson::SUCCESS) continue;
        std::string_view qm;
        if (q["quant_method"].get(qm) == simdjson::SUCCESS && qm == "fp8") {
            c.fp8_block = 128;
            simdjson::dom::array wb;
            if (q["weight_block_size"].get(wb) == simdjson::SUCCESS && wb.size() == 2) {
                int64_t a = 0, b = 0;
                if (wb.at(0).get(a) != simdjson::SUCCESS || wb.at(1).get(b) != simdjson::SUCCESS)
                    return bad("invalid FP8 weight_block_size");
                if (a != b || a <= 0) return bad("non-square FP8 weight_block_size unsupported");
                c.fp8_block = uint32_t(a);
            }
        }
    }

    if (c.hidden_size == 0 || c.vocab_size == 0 || c.num_hidden_layers == 0) return bad("zero core dimension");
    if (c.ple_num_heads() && c.ple_embed_dim % c.ple_num_heads() != 0)
        return bad("ple_embed_dim not divisible by ple heads");
    if (c.linear_num_key_heads == 0 || c.linear_num_value_heads % c.linear_num_key_heads != 0)
        return bad("linear_num_value_heads must be a positive multiple of linear_num_key_heads");
    if (c.num_key_value_heads == 0 || c.num_attention_heads % c.num_key_value_heads != 0)
        return bad("GQA: num_attention_heads % num_key_value_heads != 0");
    if (c.num_experts_per_tok > c.num_experts) return bad("num_experts_per_tok > num_experts");

    *out = std::move(c);
    return Status::Ok();
}

bool read_exact_at(int fd, void* dst, size_t len, uint64_t off) {
    auto*  p    = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += size_t(n);
    }
    return true;
}

} // namespace

Status Qwen4Config::parse(std::string_view json, Qwen4Config* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4 config: null out");
    simdjson::dom::parser parser;
    element root;
    std::string padded(json);
    if (auto err = parser.parse(padded).get(root))
        return bad(std::string("JSON parse: ") + simdjson::error_message(err));
    object top;
    if (root.get(top) != simdjson::SUCCESS) return bad("root is not an object");
    return parse_top(top, out);
}

Status Qwen4Config::parse_fitq_header(std::string_view header_json, Qwen4Config* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4 config: null out");
    simdjson::dom::parser parser;
    element root;
    std::string padded(header_json);
    if (auto err = parser.parse(padded).get(root))
        return bad(std::string("FITQ header JSON parse: ") + simdjson::error_message(err));
    element cur = root;
    for (const char* key : {"meta", "model", "config"}) {
        element next;
        if (cur[key].get(next) != simdjson::SUCCESS)
            return bad(std::string("FITQ header has no meta.model.config (missing '") + key + "')");
        cur = next;
    }
    object cobj;
    if (cur.get(cobj) != simdjson::SUCCESS) return bad("FITQ meta.model.config is not an object");
    Qwen4Config c;
    if (auto s = parse_top(cobj, &c); !s.ok()) return s;
    c.is_fitq   = true;
    c.fp8_block = 0; // FITQ weights are never FP8, whatever the source `quantization_config` said
    *out = std::move(c);
    return Status::Ok();
}

Status Qwen4Config::load_fitq(const std::string& path, Qwen4Config* out) {
    Qwen4FitqPaths paths;
    if (auto s = resolve_qwen4_fitq_paths(path, &paths); !s.ok()) return s;

    // 1. Embedded `meta.model.config` (own prefix + header pread; does NOT hash the multi-GiB payload).
    std::string why;
    {
        const int fd = ::open(paths.fitq_file.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            uint8_t prefix[16];
            bool    ok = read_exact_at(fd, prefix, 16, 0) && std::memcmp(prefix, "FITQ", 4) == 0;
            uint64_t H = 0;
            if (ok) {
                std::memcpy(&H, prefix + 8, 8); // little-endian host (x86-64)
                ok = H > 0 && H <= (128ULL << 20);
            }
            std::string header;
            if (ok) {
                header.assign(size_t(H), '\0');
                ok = read_exact_at(fd, header.data(), header.size(), 16);
            }
            ::close(fd);
            if (ok) {
                const Status s = parse_fitq_header(header, out);
                if (s.ok()) return s;
                why = s.message;
            } else {
                why = "qwen4 config: cannot read FITQ header of " + paths.fitq_file;
            }
        } else {
            why = "qwen4 config: cannot open " + paths.fitq_file;
        }
    }

    // 2. Fallback: sibling HF config.json next to the .fitq.
    const std::string sibling = paths.dir + "/config.json";
    Qwen4Config       c;
    if (auto s = load_file(sibling, &c); !s.ok())
        return Status::Err(s.code, s.message + " (embedded FITQ config unusable: " + why + ")");
    c.is_fitq   = true;
    c.fp8_block = 0;
    *out = std::move(c);
    return Status::Ok();
}

Status resolve_qwen4_fitq_paths(const std::string& path, Qwen4FitqPaths* out) {
    namespace fs = std::filesystem;
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4 fitq: null out");
    std::error_code ec;
    const fs::path  p(path);
    if (fs::is_directory(p, ec)) {
        std::vector<fs::path> found;
        for (const auto& e : fs::directory_iterator(p, ec)) {
            if (e.is_regular_file() && e.path().extension() == ".fitq") found.push_back(e.path());
        }
        if (found.size() != 1)
            return Status::Err(ErrorCode::FormatError, "qwen4 fitq: directory '" + path + "' must contain exactly one *.fitq (found " +
                                                           std::to_string(found.size()) + ")");
        out->fitq_file = found[0].string();
        out->dir       = p.string();
        while (out->dir.size() > 1 && out->dir.back() == '/') out->dir.pop_back();
        return Status::Ok();
    }
    if (fs::is_regular_file(p, ec)) {
        out->fitq_file = p.string();
        const fs::path parent = p.has_parent_path() ? p.parent_path() : fs::path(".");
        out->dir               = parent.string();
        return Status::Ok();
    }
    return Status::Err(ErrorCode::IoError, "qwen4 fitq: '" + path + "' is neither a .fitq file nor a directory");
}

Status Qwen4Config::load_file(const std::string& path, Qwen4Config* out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return Status::Err(ErrorCode::IoError, "qwen4 config: cannot open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse(ss.str(), out);
}

Status Qwen4Config::validate_tp(uint32_t tp) const {
    if (tp != 1 && tp != 2) return Status::Err(ErrorCode::Unsupported, "qwen4 TP: only tp_size 1 or 2 supported");
    const std::string pre = "qwen4 TP=" + std::to_string(tp) + ": ";
    auto fail = [&](const char* what) { return Status::Err(ErrorCode::InvalidArgument, pre + what); };
    if (num_attention_heads % tp) return fail("num_attention_heads % tp != 0");
    if (num_key_value_heads % tp) return fail("num_key_value_heads % tp != 0");
    if (linear_num_key_heads % tp) return fail("linear_num_key_heads % tp != 0");
    if (linear_num_value_heads % tp) return fail("linear_num_value_heads % tp != 0");
    if (shared_expert_intermediate_size % tp) return fail("shared_expert_intermediate_size % tp != 0");
    if (vocab_size % tp) return fail("vocab_size % tp != 0 (vocab-parallel lm_head)");
    const uint64_t mod = fp8_block ? uint64_t(tp) * fp8_block : tp;
    if (moe_intermediate_size % mod)
        return fail(fp8_block ? "moe_intermediate_size % (tp * 128) != 0 (FP8 scale-block boundary)"
                              : "moe_intermediate_size % tp != 0");
    return Status::Ok();
}

} // namespace magneto::qwen4
