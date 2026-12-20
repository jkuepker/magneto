// models/nemochonk/src/nemochonk_chat.cpp — Mistral instruct chat encoder + streaming [THINK] / [TOOL_CALLS] parser
// for NemoChonk (tekken v15) as thin `IChatEncoder` / `StreamDeltaParser` adapters over armature
// (`templates/nemochonk_template.cpp`, `parsers/nemochonk_parser.cpp`). Layout follows mistral_common's v7+/v13
// instruct tokenizers; all framing decisions live in armature.

#include "nemochonk/nemochonk_tokenizer.hpp"

#include "../../../core/tokenizer/tokenizer_internal.hpp"

#include <string>

namespace magneto::nemochonk {

namespace {

// Re-spaces COMPACT JSON (`,` -> `, `, `:` -> `: ` outside string literals).
std::string respace_compact(std::string_view compact) {
    std::string out;
    out.reserve(compact.size() + compact.size() / 4);
    bool in_str = false, esc = false;
    for (char c : compact) {
        out += c;
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') in_str = true;
        else if (c == ',' || c == ':') out += ' ';
    }
    return out;
}

} // namespace

Status NemoChonkChatEncoder::spaced_json(std::string_view raw_json, std::string* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk chat: null out");
    std::string compact;
    if (auto s = ::magneto::detail::canonicalize_json(raw_json, /*sort_keys_recursive=*/false, &compact); !s.ok())
        return Status::Err(ErrorCode::InvalidArgument, "nemochonk chat: invalid JSON: " + s.message);
    *out = respace_compact(compact);
    return Status::Ok();
}

Status NemoChonkChatEncoder::render(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts,
                                    std::vector<int32_t>* ids) const {
    bool starts = false;
    return tok_.armature_renderer()->encode_chat(messages, opts, ids, &starts);
}

Status NemoChonkChatEncoder::render_text(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts,
                                         std::string* out) const {
    return tok_.armature_renderer()->render(messages, opts, out);
}

std::unique_ptr<StreamDeltaParser> NemoChonkChatEncoder::make_stream_parser() const {
    return std::make_unique<TekkenStreamParser>(tok_, false);
}

// ---------------------------------------------------------------------------------------------------------
TekkenStreamParser::TekkenStreamParser(const TekkenTokenizer& tok, bool start_in_reasoning)
    : inner_(armature::StreamDeltaParser::create(tok.armature_tokenizer(), start_in_reasoning)) {}

void TekkenStreamParser::reset() { inner_->reset(); }

void TekkenStreamParser::feed(int32_t token_id, std::vector<ParsedStreamDelta>* out) { inner_->feed(token_id, out); }

void TekkenStreamParser::flush(std::vector<ParsedStreamDelta>* out) { inner_->flush(out); }

} // namespace magneto::nemochonk
