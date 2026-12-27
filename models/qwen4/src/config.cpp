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

bool exl3_k_ok(double d) { return d == 4.0 || d == 5.0 || d == 6.0 || d == 8.0; }

// Module class of an EXL3 linear prefix: 0 = trunk (GDN / MoE / MTP fc / QSA q_proj / indexer), 1 = QSA
// k_proj / v_proj / o_proj, 2 = lm_head. A trailing `.weight` / `.trellis` is ignored.
int exl3_k_class(std::string_view p) noexcept {
    const auto ends = [&p](std::string_view s) { return p.size() >= s.size() && p.substr(p.size() - s.size()) == s; };
    if (ends(".weight")) p.remove_suffix(7);
    else if (ends(".trellis")) p.remove_suffix(8);
    if (p == "lm_head" || ends(".lm_head")) return 2;
    if (ends(".self_attn.k_proj") || ends(".self_attn.v_proj") || ends(".self_attn.o_proj")) return 1;
    return 0;
}

// Applies ONE `quantization_config` object (from config.json, or the root of `quantization_config.json`).
// `quant_method` other than "exl3" / "exl3_int8" -> no-op. Keys:
//   codebook       : "mul1" (default for "exl3"), "mul24" / "exl3_int8" (default for "exl3_int8"), or integer 2 / 3
//   bits           : nominal average bpw
//   head_bits      : lm_head K (ignored unless 4 / 5 / 6 / 8)
//   tensor_storage : `{"<linear prefix>": {"bits_per_weight": K, ...}, ...}`; the first valid entry of each module
//                    class refines `exl3_k_trunk` / `exl3_k_attn_kvo` / `exl3_k_head`
// EXL3-INT8 nominal defaults: K=4 trunk / MoE / QSA q_proj, K=6 QSA k/v/o_proj and lm_head.
Status apply_exl3_quant(const object& q, Qwen4Config* c) {
    std::string_view qm;
    if (q["quant_method"].get(qm) != simdjson::SUCCESS || (qm != "exl3" && qm != "exl3_int8")) return Status::Ok();
    c->is_exl3       = true;
    c->fp8_block     = 0;
    c->exl3_codebook = (qm == "exl3_int8") ? "mul24" : "mul1";
    element ce;
    if (q["codebook"].get(ce) == simdjson::SUCCESS) {
        std::string_view cb;
        int64_t          cbi = 0;
        if (ce.get(cb) == simdjson::SUCCESS) {
            if (cb == "mul1") c->exl3_codebook = "mul1";
            else if (cb == "mul24" || cb == "exl3_int8") c->exl3_codebook = "mul24";
            else return bad("EXL3 codebook must be \"mul1\", \"mul24\", or \"exl3_int8\"");
        } else if (ce.get(cbi) == simdjson::SUCCESS) {
            if (cbi == 2) c->exl3_codebook = "mul1";
            else if (cbi == 3) c->exl3_codebook = "mul24";
            else return bad("EXL3 integer codebook must be 2 (mul1) or 3 (mul24)");
        } else {
            return bad("EXL3 codebook must be a valid string or integer");
        }
    }
    // EXL3-INT8 is named by EITHER key: an "exl3_int8" checkpoint may still spell its codebook "mul1" (after the
    // `.mul1` tensor name; the loader then decides per tensor from the scalar value). Sticky across the config.json
    // and quantization_config.json objects.
    if (qm == "exl3_int8" || c->exl3_codebook == "mul24") c->exl3_int8 = true;
    double d = 0;
    if (get_num(q, "bits", &d)) c->exl3_bits = d;
    if (c->exl3_int8) {
        if (c->exl3_k_trunk == 0) c->exl3_k_trunk = 4;
        if (c->exl3_k_attn_kvo == 0) c->exl3_k_attn_kvo = 6;
        if (c->exl3_k_head == 0) c->exl3_k_head = 6;
    }
    if (get_num(q, "head_bits", &d) && exl3_k_ok(d)) c->exl3_k_head = uint32_t(d);
    element te;
    object  ts;
    if (q["tensor_storage"].get(te) == simdjson::SUCCESS && te.get(ts) == simdjson::SUCCESS) {
        bool            seen[3] = {false, false, false};
        uint32_t* const dst[3]  = {&c->exl3_k_trunk, &c->exl3_k_attn_kvo, &c->exl3_k_head};
        for (auto kv : ts) {
            object ent;
            if (kv.value.get(ent) != simdjson::SUCCESS || !get_num(ent, "bits_per_weight", &d) || !exl3_k_ok(d)) continue;
            const int k = exl3_k_class(kv.key);
            if (seen[k]) continue;
            seen[k] = true;
            *dst[k] = uint32_t(d);
            if (seen[0] && seen[1] && seen[2]) break;
        }
    }
    return Status::Ok();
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

    // EXL3 (`quant_method == "exl3"` or `"exl3_int8"`): codebook may be "mul1" (default for "exl3"),
    // "mul24" / "exl3_int8" (default for "exl3_int8"), or integer 2 / 3; bits optional.
    // The nominal per-class trellis K lives in `exl3_k_*` (see `apply_exl3_quant`); a sibling
    // `quantization_config.json` is merged on top by `Qwen4Config::load_file`.
    for (const object* o : {&top, &tc}) {
        object  q;
        element e;
        if ((*o)["quantization_config"].get(e) != simdjson::SUCCESS || e.get(q) != simdjson::SUCCESS) continue;
        if (auto s = apply_exl3_quant(q, &c); !s.ok()) return s;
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

Status resolve_qwen4_fitq2_paths(const std::string& path, Qwen4Fitq2Paths* out) {
    namespace fs = std::filesystem;
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4 fitq2: null out");
    std::error_code ec;
    const fs::path  p(path);
    if (fs::is_directory(p, ec)) {
        const fs::path mf = p / "fitq_manifest.json";
        if (!fs::is_regular_file(mf, ec)) {
            return Status::Err(ErrorCode::FormatError, "qwen4 fitq2: directory '" + path + "' has no fitq_manifest.json");
        }
        out->manifest_file = mf.string();
        out->dir           = p.string();
        while (out->dir.size() > 1 && out->dir.back() == '/') out->dir.pop_back();
        return Status::Ok();
    }
    if (fs::is_regular_file(p, ec) && p.filename() == "fitq_manifest.json") {
        out->manifest_file    = p.string();
        const fs::path parent = p.has_parent_path() ? p.parent_path() : fs::path(".");
        out->dir              = parent.string();
        while (out->dir.size() > 1 && out->dir.back() == '/') out->dir.pop_back();
        return Status::Ok();
    }
    return Status::Err(ErrorCode::FormatError,
                       "qwen4 fitq2: '" + path + "' is neither fitq_manifest.json nor a directory containing it");
}

Status Qwen4Config::load_fitq2(const std::string& path, Qwen4Config* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4 config: null out");
    Qwen4Fitq2Paths paths;
    if (auto s = resolve_qwen4_fitq2_paths(path, &paths); !s.ok()) return s;

    std::ifstream mf(paths.manifest_file, std::ios::binary);
    if (!mf) return Status::Err(ErrorCode::IoError, "qwen4 config: cannot open " + paths.manifest_file);
    std::ostringstream mss;
    mss << mf.rdbuf();
    const std::string manifest_str = mss.str();

    simdjson::dom::parser parser;
    element               root;
    if (auto err = parser.parse(manifest_str).get(root)) {
        return bad(std::string("FITQ 2.0 manifest JSON parse: ") + simdjson::error_message(err));
    }
    object top;
    if (root.get(top) != simdjson::SUCCESS) return bad("FITQ 2.0 manifest root is not an object");
    std::string_view fmt;
    int64_t          ver = 0;
    if (top["format"].get(fmt) != simdjson::SUCCESS || fmt != "FITQ") {
        return bad("FITQ 2.0 manifest missing format == \"FITQ\"");
    }
    if (top["version"].get(ver) != simdjson::SUCCESS || ver != 2) {
        return bad("FITQ 2.0 manifest version must be 2");
    }

    uint32_t a8_block = 128u;
    bool     have_cfg = false;
    Qwen4Config c;
    std::string why;

    element meta_el;
    object  meta;
    if (top["meta"].get(meta_el) == simdjson::SUCCESS && meta_el.get(meta) == simdjson::SUCCESS) {
        element a8_el;
        if (meta["a8_block_size"].get(a8_el) == simdjson::SUCCESS) {
            if (a8_el.type() == element_type::NULL_VALUE) {
                a8_block = 0u;
            } else {
                uint64_t v = 0;
                if (a8_el.type() == element_type::INT64) {
                    int64_t iv = 0;
                    if (a8_el.get(iv) != simdjson::SUCCESS || iv < 16) {
                        return bad("FITQ 2.0 meta.a8_block_size must be null or a power of 2 >= 16");
                    }
                    v = static_cast<uint64_t>(iv);
                } else if (a8_el.get(v) != simdjson::SUCCESS || v < 16) {
                    return bad("FITQ 2.0 meta.a8_block_size must be null or a power of 2 >= 16");
                }
                if ((v & (v - 1u)) != 0u || v > 4294967295ULL) {
                    return bad("FITQ 2.0 meta.a8_block_size must be a power of 2 >= 16");
                }
                a8_block = static_cast<uint32_t>(v);
            }
        }
        element model_el, cfg_el;
        object  model_obj, cfg_obj;
        if (meta["model"].get(model_el) == simdjson::SUCCESS && model_el.get(model_obj) == simdjson::SUCCESS &&
            model_obj["config"].get(cfg_el) == simdjson::SUCCESS && cfg_el.get(cfg_obj) == simdjson::SUCCESS) {
            const Status s = parse_top(cfg_obj, &c);
            if (s.ok()) have_cfg = true;
            else why = s.message;
        }
    }

    if (!have_cfg) {
        const std::string sibling = paths.dir + "/config.json";
        if (auto s = load_file(sibling, &c); !s.ok()) {
            return Status::Err(s.code, why.empty() ? s.message
                                                   : (s.message + " (embedded FITQ 2.0 config unusable: " + why + ")"));
        }
    }

    c.is_fitq2            = true;
    c.is_fitq             = false;
    c.is_exl3             = false;
    c.fp8_block           = 0u;
    c.fitq2_a8_block_size = a8_block;
    *out                  = std::move(c);
    return Status::Ok();
}

Status Qwen4Config::load_file(const std::string& path, Qwen4Config* out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return Status::Err(ErrorCode::IoError, "qwen4 config: cannot open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    if (auto s = parse(ss.str(), out); !s.ok()) return s;

    // Sibling `quantization_config.json` (exllamav3 / EXL3-INT8 quantizers write it next to config.json).
    namespace fs = std::filesystem;
    const fs::path  p(path);
    const fs::path  side = (p.has_parent_path() ? p.parent_path() : fs::path(".")) / "quantization_config.json";
    std::error_code ec;
    if (!fs::is_regular_file(side, ec)) return Status::Ok();
    std::ifstream qf(side, std::ios::binary);
    if (!qf) return Status::Err(ErrorCode::IoError, "qwen4 config: cannot open " + side.string());
    std::ostringstream qs;
    qs << qf.rdbuf();
    return out->apply_quantization_config(qs.str());
}

Status Qwen4Config::apply_quantization_config(std::string_view json) {
    simdjson::dom::parser parser;
    element               root;
    std::string           padded(json);
    if (auto err = parser.parse(padded).get(root))
        return bad(std::string("quantization_config.json parse: ") + simdjson::error_message(err));
    object top;
    if (root.get(top) != simdjson::SUCCESS) return bad("quantization_config.json root is not an object");
    Qwen4Config c = *this; // committed only when every object applies cleanly
    if (auto s = apply_exl3_quant(top, &c); !s.ok()) return s;
    element e;
    object  q;
    if (top["quantization_config"].get(e) == simdjson::SUCCESS && e.get(q) == simdjson::SUCCESS) {
        if (auto s = apply_exl3_quant(q, &c); !s.ok()) return s;
    }
    *this = std::move(c);
    return Status::Ok();
}

uint32_t Qwen4Config::exl3_nominal_k_bits(std::string_view prefix) const noexcept {
    switch (exl3_k_class(prefix)) {
        case 2: return exl3_k_head;
        case 1: return exl3_k_attn_kvo;
        default: return exl3_k_trunk;
    }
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
    if (is_exl3) {
        // Every quantized dimension must be a multiple of 128 (EXL3 16x16 trellis tiles + 128-wide Hadamard).
        const uint64_t qd  = uint64_t(num_attention_heads) * head_dim;
        const uint64_t kvd = uint64_t(num_key_value_heads) * head_dim;
        const uint64_t kd = linear_key_dim(), vd = linear_value_dim();
        struct Dim {
            const char* what;
            uint64_t    v;
        };
        const Dim dims[] = {
            {"hidden_size", hidden_size},
            {"moe_intermediate_size", moe_intermediate_size},
            {"moe_intermediate_size / tp", moe_intermediate_size / tp},
            {"shared_expert_intermediate_size / tp", shared_expert_intermediate_size / tp},
            {"GDN local qkv dim", (2 * kd + vd) / tp},
            {"GDN local key dim", kd / tp},
            {"GDN local z/out dim", vd / tp},
            {"GQA local q_proj dim", 2 * qd / tp},
            {"GQA local q/o dim", qd / tp},
            {"GQA local k/v dim", kvd / tp},
            {"vocab_size / tp", vocab_size / tp},
        };
        for (const Dim& d : dims) {
            if (d.v % 128 != 0) return fail((std::string("EXL3: ") + d.what + " not divisible by 128").c_str());
        }
    }
    return Status::Ok();
}

} // namespace magneto::qwen4
