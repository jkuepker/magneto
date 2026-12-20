// models/nemochonk/src/nemochonk_chat.cpp — Mistral instruct chat encoder (segment based, control tokens emitted as
// ids) + streaming [THINK] / [TOOL_CALLS] parser for NemoChonk (tekken v15).
//
// Layout follows mistral_common's v7+/v13 instruct tokenizers (system prompt block, [AVAILABLE_TOOLS] before the
// last user turn, `[TOOL_CALLS]name[ARGS]{json}` tool calls, `[TOOL_RESULTS]..[/TOOL_RESULTS]` tool turns). The
// checkpoint's own chat template / mistral_common version was not available here, so the layout is not diffed
// against it; all framing decisions are concentrated in `build()`.

#include "nemochonk/nemochonk_tokenizer.hpp"

#include "nemochonk/constants.hpp"

#include "../../../core/tokenizer/tokenizer_internal.hpp"

#include <string>

namespace magneto::nemochonk {

namespace {

std::string trim(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return std::string(s.substr(a, b - a));
}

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
    if (auto s = detail::canonicalize_json(raw_json, /*sort_keys_recursive=*/false, &compact); !s.ok())
        return Status::Err(ErrorCode::InvalidArgument, "nemochonk chat: invalid JSON: " + s.message);
    *out = respace_compact(compact);
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
Status NemoChonkChatEncoder::build(const std::vector<ChatMessage>& msgs, const ChatRenderOptions& opts,
                                   std::vector<Seg>* segs) const {
    const TekkenSpecialIds& id = tok_.ids();
    auto bad = [](const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, "nemochonk chat: " + m); };
    auto need = [&](int32_t tid, const char* name) -> Status {
        if (tid < 0) return Status::Err(ErrorCode::Unsupported, std::string("nemochonk chat: vocab has no ") + name);
        return Status::Ok();
    };
    // Each text field is its own segment (mistral_common encodes every field separately; no cross-field merges).
    auto text    = [&](std::string_view t) { if (!t.empty()) segs->push_back(Seg{-1, std::string(t)}); };
    auto special = [&](int32_t tid) { segs->push_back(Seg{tid, std::string()}); };

    size_t last_user = msgs.size();
    for (size_t i = 0; i < msgs.size(); ++i) {
        if (msgs[i].role == "user") last_user = i;
    }

    special(id.bos);
    for (size_t i = 0; i < msgs.size(); ++i) {
        const ChatMessage& m = msgs[i];
        if (m.role == "system" || m.role == "developer") {
            if (auto s = need(id.system_prompt, "[SYSTEM_PROMPT]"); !s.ok()) return s;
            if (auto s = need(id.system_prompt_end, "[/SYSTEM_PROMPT]"); !s.ok()) return s;
            special(id.system_prompt);
            text(m.content);
            special(id.system_prompt_end);
        } else if (m.role == "user") {
            if (!opts.tools.empty() && i == last_user) {
                if (auto s = need(id.available_tools, "[AVAILABLE_TOOLS]"); !s.ok()) return s;
                if (auto s = need(id.available_tools_end, "[/AVAILABLE_TOOLS]"); !s.ok()) return s;
                std::string decl = "[";
                for (size_t k = 0; k < opts.tools.size(); ++k) {
                    const ToolDeclaration& t = opts.tools[k];
                    std::string params = "{}";
                    if (!t.parameters_json.empty()) {
                        if (auto s = spaced_json(t.parameters_json, &params); !s.ok()) return s;
                    }
                    if (k) decl += ", ";
                    decl += "{\"type\": ";
                    detail::append_json_string(t.type.empty() ? std::string_view("function") : std::string_view(t.type), &decl);
                    decl += ", \"function\": {\"name\": ";
                    detail::append_json_string(t.name, &decl);
                    decl += ", \"description\": ";
                    detail::append_json_string(t.description, &decl);
                    decl += ", \"parameters\": " + params + "}}";
                }
                decl += "]";
                special(id.available_tools);
                text(decl);
                special(id.available_tools_end);
            }
            special(id.inst);
            text(m.content);
            special(id.inst_end);
        } else if (m.role == "assistant") {
            if (!m.reasoning_content.empty()) {
                if (auto s = need(id.think, "[THINK]"); !s.ok()) return s;
                if (auto s = need(id.think_end, "[/THINK]"); !s.ok()) return s;
                special(id.think);
                text(m.reasoning_content);
                special(id.think_end);
            }
            text(m.content);
            if (!m.tool_calls.empty()) {
                if (auto s = need(id.tool_calls, "[TOOL_CALLS]"); !s.ok()) return s;
                if (id.args >= 0) {
                    // v11+: one `[TOOL_CALLS]name[ARGS]{args}` group per call.
                    for (const ToolCallSpec& tc : m.tool_calls) {
                        std::string args;
                        if (auto s = spaced_json(tc.arguments_json.empty() ? "{}" : tc.arguments_json, &args); !s.ok())
                            return bad("tool_call arguments: " + s.message);
                        special(id.tool_calls);
                        text(tc.name);
                        special(id.args);
                        text(args);
                    }
                } else {
                    // Legacy (no [ARGS] token): `[TOOL_CALLS][{"name": .., "arguments": {..}}, ...]`.
                    std::string arr = "[";
                    for (size_t k = 0; k < m.tool_calls.size(); ++k) {
                        const ToolCallSpec& tc = m.tool_calls[k];
                        std::string args;
                        if (auto s = spaced_json(tc.arguments_json.empty() ? "{}" : tc.arguments_json, &args); !s.ok())
                            return bad("tool_call arguments: " + s.message);
                        if (k) arr += ", ";
                        arr += "{\"name\": ";
                        detail::append_json_string(tc.name, &arr);
                        arr += ", \"arguments\": " + args + "}";
                    }
                    arr += "]";
                    special(id.tool_calls);
                    text(arr);
                }
            }
            // A trailing assistant message without a generation prompt is a prefix to continue (no </s>).
            const bool open_prefix = (i + 1 == msgs.size()) && !opts.add_generation_prompt;
            if (!open_prefix) special(id.eos);
        } else if (m.role == "tool") {
            if (auto s = need(id.tool_results, "[TOOL_RESULTS]"); !s.ok()) return s;
            if (auto s = need(id.tool_results_end, "[/TOOL_RESULTS]"); !s.ok()) return s;
            special(id.tool_results);
            text(m.content);
            special(id.tool_results_end);
        } else {
            return bad("unsupported role '" + m.role + "'");
        }
    }
    return Status::Ok();
}

Status NemoChonkChatEncoder::render(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts,
                                    std::vector<int32_t>* ids) const {
    if (ids == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk chat: null ids");
    std::vector<Seg> segs;
    if (auto s = build(messages, opts, &segs); !s.ok()) return s;
    ids->clear();
    std::vector<int32_t> tmp;
    for (const Seg& sg : segs) {
        if (sg.special >= 0) { ids->push_back(sg.special); continue; }
        if (auto s = tok_.encode(sg.text, /*allow_special=*/false, &tmp); !s.ok()) return s;
        ids->insert(ids->end(), tmp.begin(), tmp.end());
    }
    return Status::Ok();
}

Status NemoChonkChatEncoder::render_text(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts,
                                         std::string* out) const {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk chat: null out");
    std::vector<Seg> segs;
    if (auto s = build(messages, opts, &segs); !s.ok()) return s;
    out->clear();
    for (const Seg& sg : segs) *out += sg.special >= 0 ? tok_.token_piece(sg.special) : sg.text;
    return Status::Ok();
}

std::unique_ptr<StreamDeltaParser> NemoChonkChatEncoder::make_stream_parser() const {
    return std::make_unique<TekkenStreamParser>(tok_, /*start_in_reasoning=*/false);
}

// ---------------------------------------------------------------------------------------------------------
TekkenStreamParser::TekkenStreamParser(const TekkenTokenizer& tok, bool start_in_reasoning)
    : tok_(tok), start_in_reasoning_(start_in_reasoning),
      state_(start_in_reasoning ? State::Reasoning : State::Content) {}

void TekkenStreamParser::reset() {
    state_ = start_in_reasoning_ ? State::Reasoning : State::Content;
    pending_.clear();
    tool_name_.clear();
    tool_id_.clear();
    tool_args_.clear();
    saw_args_        = false;
    next_tool_index_ = 0;
}

void TekkenStreamParser::emit_text(std::vector<ParsedStreamDelta>* out, bool final_flush) {
    if (pending_.empty()) return;
    size_t n = pending_.size();
    if (!final_flush) {
        // Hold back an incomplete trailing UTF-8 sequence (lead byte whose continuation bytes have not arrived).
        for (size_t back = 1; back <= 3 && back <= pending_.size(); ++back) {
            const uint8_t b = uint8_t(pending_[pending_.size() - back]);
            if ((b & 0xC0) == 0x80) continue;
            const size_t need = (b >= 0xF0) ? 4 : (b >= 0xE0) ? 3 : (b >= 0xC0) ? 2 : 1;
            if (need > back) n = pending_.size() - back;
            break;
        }
    }
    if (n == 0) return;
    ParsedStreamDelta d;
    d.channel            = state_ == State::Reasoning ? DeltaChannel::Reasoning : DeltaChannel::Content;
    d.is_reasoning_token = state_ == State::Reasoning;
    d.text               = detail::sanitize_utf8(std::string_view(pending_).substr(0, n));
    pending_.erase(0, n);
    out->push_back(std::move(d));
}

void TekkenStreamParser::finish_tool_call(std::vector<ParsedStreamDelta>* out) {
    const std::string name = trim(tool_name_);
    ToolCallSpec      spec;
    bool              ok = saw_args_ && !name.empty() &&
                           detail::canonicalize_tool_args_json(trim(tool_args_), &spec.arguments_json).ok();
    if (ok) {
        spec.name = name;
        const std::string cid = trim(tool_id_);
        spec.id = cid.empty() ? "call_" + std::to_string(next_tool_index_) : cid;
        ParsedStreamDelta d;
        d.channel         = DeltaChannel::ToolCall;
        d.tool_call       = std::move(spec);
        d.tool_call_index = next_tool_index_++;
        out->push_back(std::move(d));
    } else {
        // Unparseable / legacy JSON-array call: surface the raw text on the content channel.
        std::string raw = tok_.token_piece(tok_.ids().tool_calls) + tool_name_;
        if (!tool_id_.empty()) raw += tok_.token_piece(tok_.ids().call_id) + tool_id_;
        if (saw_args_) raw += tok_.token_piece(tok_.ids().args) + tool_args_;
        ParsedStreamDelta d;
        d.channel = DeltaChannel::Content;
        d.text    = detail::sanitize_utf8(raw);
        out->push_back(std::move(d));
    }
    tool_name_.clear();
    tool_id_.clear();
    tool_args_.clear();
    saw_args_ = false;
    state_    = State::Content;
}

void TekkenStreamParser::feed(int32_t tid, std::vector<ParsedStreamDelta>* out) {
    const TekkenSpecialIds& id = tok_.ids();
    if (tid == id.tool_calls) {
        if (in_tool()) finish_tool_call(out);
        else emit_text(out, true);
        state_ = State::ToolName;
        return;
    }
    if (tid == id.eos) {
        if (in_tool()) finish_tool_call(out);
        else emit_text(out, true);
        return;
    }
    if (in_tool()) {
        if (tid == id.args) { state_ = State::ToolArgs; saw_args_ = true; return; }
        if (tid == id.call_id) { state_ = State::ToolCallId; return; }
        if (tok_.is_special(tid)) return; // other control tokens inside a call are swallowed
        const std::string piece = tok_.token_piece(tid);
        if (state_ == State::ToolName) tool_name_ += piece;
        else if (state_ == State::ToolCallId) tool_id_ += piece;
        else tool_args_ += piece;
        return;
    }
    if (tid == id.think || tid == id.think_end) {
        emit_text(out, true);
        state_ = tid == id.think ? State::Reasoning : State::Content;
        return;
    }
    if (tok_.is_special(tid)) return; // <s>, [INST], ... swallowed (channel None)
    pending_ += tok_.token_piece(tid);
    emit_text(out, false);
}

void TekkenStreamParser::flush(std::vector<ParsedStreamDelta>* out) {
    if (in_tool()) finish_tool_call(out);
    emit_text(out, true);
}

} // namespace magneto::nemochonk
