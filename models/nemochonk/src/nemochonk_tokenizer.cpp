// models/nemochonk/src/nemochonk_tokenizer.cpp — Mistral Tekken tokenizer as a thin `ITokenizer` adapter over
// `armature::load_nemochonk_tokenizer*` (byte-level BPE, `tekken.json` v15 layout, specials resolved by name).

#include "nemochonk/nemochonk_tokenizer.hpp"

#include "nemochonk/constants.hpp"

#include "../../../core/tokenizer/tokenizer_internal.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace magneto::nemochonk {

namespace {

std::string b64_encode(std::string_view in) {
    static const char* kA = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 3 <= in.size(); i += 3) {
        const uint32_t v = (uint32_t(uint8_t(in[i])) << 16) | (uint32_t(uint8_t(in[i + 1])) << 8) | uint8_t(in[i + 2]);
        out += kA[v >> 18]; out += kA[(v >> 12) & 63]; out += kA[(v >> 6) & 63]; out += kA[v & 63];
    }
    if (i + 1 == in.size()) {
        const uint32_t v = uint32_t(uint8_t(in[i])) << 16;
        out += kA[v >> 18]; out += kA[(v >> 12) & 63]; out += "==";
    } else if (i + 2 == in.size()) {
        const uint32_t v = (uint32_t(uint8_t(in[i])) << 16) | (uint32_t(uint8_t(in[i + 1])) << 8);
        out += kA[v >> 18]; out += kA[(v >> 12) & 63]; out += kA[(v >> 6) & 63]; out += '=';
    }
    return out;
}

// Extracts `config.version` (informational) from the head of a tekken.json text without re-parsing the file.
std::string scan_version(std::string_view json) {
    const std::string_view head = json.substr(0, std::min<size_t>(json.size(), 1u << 16));
    const size_t k = head.find("\"version\"");
    if (k == std::string_view::npos) return {};
    const size_t colon = head.find(':', k + 9); // 9 == strlen("\"version\"")
    if (colon == std::string_view::npos) return {};
    size_t q1 = colon + 1;
    while (q1 < head.size() && (head[q1] == ' ' || head[q1] == '\t' || head[q1] == '\n' || head[q1] == '\r')) ++q1;
    if (q1 >= head.size() || head[q1] != '"') return {}; // null / non-string value
    const size_t q2 = head.find('"', q1 + 1);
    if (q2 == std::string_view::npos) return {};
    return std::string(head.substr(q1 + 1, q2 - q1 - 1));
}

} // namespace

std::vector<std::string_view> tekken_pretokenize(std::string_view text) { return armature::tekken_pretokenize(text); }

Status TekkenTokenizer::finish(std::unique_ptr<armature::Tokenizer> tok, std::string version) {
    inner_   = std::move(tok);
    version_ = std::move(version);
    Status st = armature::ChatTemplateRenderer::create(armature::families::kNemoChonk, *inner_, &renderer_);
    if (!st.ok()) return st;

    const auto id_of = [&](std::string_view lit) -> int32_t {
        const std::optional<int32_t> id = inner_->special_token_id(lit);
        return id.has_value() ? *id : -1;
    };
    ids_.unk                 = id_of("<unk>");
    ids_.bos                 = id_of("<s>");
    ids_.eos                 = id_of("</s>");
    ids_.pad                 = id_of("<pad>");
    ids_.inst                = id_of("[INST]");
    ids_.inst_end            = id_of("[/INST]");
    ids_.think               = id_of("[THINK]");
    ids_.think_end           = id_of("[/THINK]");
    ids_.tool_calls          = id_of("[TOOL_CALLS]");
    ids_.args                = id_of("[ARGS]");
    ids_.call_id             = id_of("[CALL_ID]");
    ids_.system_prompt       = id_of("[SYSTEM_PROMPT]");
    ids_.system_prompt_end   = id_of("[/SYSTEM_PROMPT]");
    ids_.available_tools     = id_of("[AVAILABLE_TOOLS]");
    ids_.available_tools_end = id_of("[/AVAILABLE_TOOLS]");
    ids_.tool_results        = id_of("[TOOL_RESULTS]");
    ids_.tool_results_end    = id_of("[/TOOL_RESULTS]");

    eos_.clear();
    if (ids_.eos >= 0) eos_.push_back(ids_.eos);
    pad_ = inner_->pad_token_id(); // `<pad>` if present, else the `</s>` fallback resolved by armature

    const auto* fv = dynamic_cast<const armature::detail::VocabFastView*>(inner_.get());
    num_bpe_       = fv ? fv->num_bpe_tokens() : 0u;
    num_special_   = inner_->vocab_size_real() - num_bpe_;
    return Status::Ok();
}

Status TekkenTokenizer::from_json(std::string_view tekken_json, std::unique_ptr<TekkenTokenizer>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "tekken tokenizer: null out");
    std::unique_ptr<armature::Tokenizer> inner;
    if (Status st = armature::load_nemochonk_tokenizer_from_json(tekken_json, &inner); !st.ok()) return st;
    std::unique_ptr<TekkenTokenizer> t(new TekkenTokenizer());
    if (Status st = t->finish(std::move(inner), scan_version(tekken_json)); !st.ok()) return st;
    *out = std::move(t);
    return Status::Ok();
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

Status TekkenTokenizer::from_parts(TekkenModelParts parts, std::unique_ptr<TekkenTokenizer>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "tekken tokenizer: null out");
    // armature consumes `tekken.json` text; serialize the parts losslessly (empty pattern == the built-in one).
    std::string json;
    json.reserve(parts.bpe_tokens.size() * 24u + 4096u);
    json += "{\"config\":{\"pattern\":";
    ::magneto::detail::append_json_string(parts.pattern.empty() ? std::string(kTekkenPattern) : parts.pattern, &json);
    json += ",\"default_num_special_tokens\":" + std::to_string(parts.num_special_tokens);
    if (parts.vocab_size != 0) json += ",\"default_vocab_size\":" + std::to_string(parts.vocab_size);
    json += ",\"version\":";
    ::magneto::detail::append_json_string(parts.version, &json);
    json += "},\"vocab\":[";
    for (size_t r = 0; r < parts.bpe_tokens.size(); ++r) {
        if (r) json += ',';
        json += "{\"rank\":" + std::to_string(r) + ",\"token_bytes\":\"" + b64_encode(parts.bpe_tokens[r]) + "\"}";
    }
    json += "],\"special_tokens\":[";
    bool first = true;
    for (size_t id = 0; id < parts.special_tokens.size(); ++id) {
        if (parts.special_tokens[id].empty()) continue; // Filled as "<SPECIAL_{id}>" by armature.
        if (!first) json += ',';
        first = false;
        json += "{\"rank\":" + std::to_string(id) + ",\"token_str\":";
        ::magneto::detail::append_json_string(parts.special_tokens[id], &json);
        json += '}';
    }
    json += "]}";

    std::unique_ptr<armature::Tokenizer> inner;
    if (Status st = armature::load_nemochonk_tokenizer_from_json(json, &inner); !st.ok()) return st;
    std::unique_ptr<TekkenTokenizer> t(new TekkenTokenizer());
    if (Status st = t->finish(std::move(inner), std::move(parts.version)); !st.ok()) return st;
    *out = std::move(t);
    return Status::Ok();
}

Status TekkenTokenizer::encode(std::string_view text, bool allow_special, std::vector<int32_t>* out_ids) const {
    return inner_->encode(text, allow_special, out_ids);
}

std::string TekkenTokenizer::decode(std::span<const int32_t> ids, bool skip_special) const {
    return inner_->decode(ids.data(), ids.size(), skip_special);
}

std::string TekkenTokenizer::token_piece(int32_t token_id) const { return inner_->token_piece(token_id); }

int32_t TekkenTokenizer::special_id(std::string_view token_str) const noexcept {
    const std::optional<int32_t> id = inner_->special_token_id(token_str);
    return id.has_value() ? *id : -1;
}

std::unique_ptr<TekkenStreamParser> make_tekken_stream_parser(const TekkenTokenizer& tok, bool start_in_reasoning) {
    return std::make_unique<TekkenStreamParser>(tok, start_in_reasoning);
}

} // namespace magneto::nemochonk
