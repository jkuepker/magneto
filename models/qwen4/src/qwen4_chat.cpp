// Qwen4 segment-based chat encoder + streaming reasoning / XML tool-call parser.
//
// UNVERIFIED AGAINST THE CHECKPOINT TEMPLATE: `tokenizer-compat/chat_template.jinja` was not available in this
// worktree. Every literal (newlines, tool preamble, separators) is concentrated in the `kTpl*` constants below
// so a parity run against the HF template only needs edits there.

#include "qwen4/qwen4_tokenizer.hpp"

#include "qwen4/constants.hpp"

#include "../../../core/tokenizer/tokenizer_internal.hpp"

#include <simdjson.h>

#include <string>

namespace magneto::qwen4 {

namespace {

// ---- template literals (single source of truth) ----------------------------------------------------------
constexpr const char* kTplSystem    = "system\n";
constexpr const char* kTplUser      = "user\n";
constexpr const char* kTplAssistant = "assistant\n";
constexpr const char* kTplTool      = "tool\n";
constexpr const char* kTplAfterEnd  = "\n";           // text after every <|im_end|>
constexpr const char* kTplToolMsgTail = "\n";          // tool content is followed by "\n" before <|im_end|>
constexpr const char* kTplToolsHead =
    "# Tools\n\nYou have access to the following functions:\n\n<tools>";
constexpr const char* kTplToolsTail =
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested "
    "within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, "
    "but NOT after\n- If there is no function call available, answer the question like normal with your current "
    "knowledge and do not tell the user about function calls\n</IMPORTANT>";
constexpr const char* kTplSysAfterTools = "\n\n";
constexpr const char* kTplCallAfterContent = "\n\n"; // between non-empty content and the first <tool_call>
constexpr const char* kTplCallBetween      = "\n";   // between consecutive tool calls

// ---- JSON helpers -------------------------------------------------------------------------------------------
// Python `json.dumps` default separators (", ", ": "), ensure_ascii=false — what Jinja `tojson` emits.
void append_spaced(simdjson::dom::element e, std::string* out) {
    using simdjson::dom::element_type;
    switch (e.type()) {
        case element_type::OBJECT: {
            simdjson::dom::object o;
            (void)e.get(o);
            *out += '{';
            bool first = true;
            for (auto kv : o) {
                if (!first) *out += ", ";
                first = false;
                detail::append_json_string(kv.key, out);
                *out += ": ";
                append_spaced(kv.value, out);
            }
            *out += '}';
            break;
        }
        case element_type::ARRAY: {
            simdjson::dom::array a;
            (void)e.get(a);
            *out += '[';
            bool first = true;
            for (auto v : a) {
                if (!first) *out += ", ";
                first = false;
                append_spaced(v, out);
            }
            *out += ']';
            break;
        }
        case element_type::STRING: {
            std::string_view s;
            (void)e.get(s);
            detail::append_json_string(s, out);
            break;
        }
        case element_type::INT64: {
            int64_t v = 0;
            (void)e.get(v);
            *out += std::to_string(v);
            break;
        }
        case element_type::UINT64: {
            uint64_t v = 0;
            (void)e.get(v);
            *out += std::to_string(v);
            break;
        }
        case element_type::DOUBLE: {
            double v = 0;
            (void)e.get(v);
            *out += detail::format_python_float(v);
            break;
        }
        case element_type::BOOL: {
            bool v = false;
            (void)e.get(v);
            *out += v ? "true" : "false";
            break;
        }
        case element_type::NULL_VALUE: *out += "null"; break;
    }
}

Status spaced_json(std::string_view raw, std::string* out) {
    simdjson::dom::parser p;
    simdjson::dom::element root;
    std::string padded(raw);
    if (p.parse(padded).get(root)) return Status::Err(ErrorCode::InvalidArgument, "qwen4 chat: invalid JSON in tool data");
    out->clear();
    append_spaced(root, out);
    return Status::Ok();
}

std::string trim(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return std::string(s.substr(a, b - a));
}

} // namespace

// ---------------------------------------------------------------------------------------------------------
bool Qwen4ChatEncoder::thinking_disabled(const ChatRenderOptions& o) {
    if (o.enable_thinking.has_value() && !*o.enable_thinking) return true;
    if (o.reasoning_effort_str.has_value() && (*o.reasoning_effort_str == "none" || *o.reasoning_effort_str == "off")) return true;
    if (o.reasoning_effort_num.has_value() && *o.reasoning_effort_num == 0.0) return true;
    return false;
}

Status Qwen4ChatEncoder::build(const std::vector<ChatMessage>& msgs, const ChatRenderOptions& opts,
                               std::vector<Seg>* segs) const {
    auto text = [&](std::string_view t) {
        if (t.empty()) return;
        if (segs->empty() || segs->back().special >= 0) segs->push_back(Seg{-1, std::string()});
        segs->back().text += t; // coalesce: HF tokenizes each run between special tokens as ONE string
    };
    auto special = [&](int32_t id) { segs->push_back(Seg{id, std::string()}); };
    auto bad = [](const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, "qwen4 chat: " + m); };

    size_t first = 0;
    // System block (with the tool preamble when tools are declared).
    const bool has_sys = !msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer");
    if (!opts.tools.empty()) {
        special(kTokImStart);
        text(kTplSystem);
        text(kTplToolsHead);
        for (const auto& t : opts.tools) {
            std::string params = "{}";
            if (!t.parameters_json.empty()) {
                if (auto s = spaced_json(t.parameters_json, &params); !s.ok()) return s;
            }
            std::string decl = "{\"type\": ";
            detail::append_json_string(t.type, &decl);
            decl += ", \"function\": {\"name\": ";
            detail::append_json_string(t.name, &decl);
            decl += ", \"description\": ";
            detail::append_json_string(t.description, &decl);
            decl += ", \"parameters\": " + params + "}}";
            text("\n");
            text(decl);
        }
        text(kTplToolsTail);
        if (has_sys) {
            const std::string c = trim(msgs[0].content);
            if (!c.empty()) { text(kTplSysAfterTools); text(c); }
        }
        special(kTokImEnd);
        text(kTplAfterEnd);
        if (has_sys) first = 1;
    }

    for (size_t i = first; i < msgs.size(); ++i) {
        const ChatMessage& m = msgs[i];
        if (m.role == "system" || m.role == "developer") {
            special(kTokImStart); text(kTplSystem); text(m.content); special(kTokImEnd); text(kTplAfterEnd);
        } else if (m.role == "user") {
            special(kTokImStart); text(kTplUser); text(m.content); special(kTokImEnd); text(kTplAfterEnd);
        } else if (m.role == "assistant") {
            special(kTokImStart);
            text(kTplAssistant);
            special(kTokThink);
            text(m.reasoning_content);
            special(kTokThinkEnd);
            text(m.content);
            for (size_t k = 0; k < m.tool_calls.size(); ++k) {
                const ToolCallSpec& tc = m.tool_calls[k];
                text(k == 0 ? (m.content.empty() ? "" : kTplCallAfterContent) : kTplCallBetween);
                special(kTokToolCall);
                std::string body = "\n<function=" + tc.name + ">\n";
                simdjson::dom::parser p;
                simdjson::dom::element root;
                std::string padded = tc.arguments_json.empty() ? "{}" : tc.arguments_json;
                simdjson::dom::object args;
                if (p.parse(padded).get(root) || root.get(args)) return bad("tool_call arguments must be a JSON object");
                for (auto kv : args) {
                    body += "<parameter=" + std::string(kv.key) + ">\n";
                    std::string_view sv;
                    if (kv.value.get(sv) == simdjson::SUCCESS) body += std::string(sv);
                    else append_spaced(kv.value, &body);
                    body += "\n</parameter>\n";
                }
                body += "</function>\n";
                text(body);
                special(kTokToolCallEnd);
            }
            special(kTokImEnd);
            text(kTplAfterEnd);
        } else if (m.role == "tool") {
            special(kTokImStart); text(kTplTool); text(m.content); text(kTplToolMsgTail); special(kTokImEnd); text(kTplAfterEnd);
        } else {
            return bad("unsupported role '" + m.role + "'");
        }
    }

    if (opts.add_generation_prompt) {
        special(kTokImStart);
        text(kTplAssistant);
        special(kTokThink);
        if (thinking_disabled(opts)) special(kTokThinkEnd);
    }
    return Status::Ok();
}

Status Qwen4ChatEncoder::render(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts,
                                std::vector<int32_t>* ids) const {
    if (ids == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4 chat: null ids");
    std::vector<Seg> segs;
    if (auto s = build(messages, opts, &segs); !s.ok()) return s;
    ids->clear();
    std::vector<int32_t> tmp;
    for (const Seg& sg : segs) {
        if (sg.special >= 0) { ids->push_back(sg.special); continue; }
        // allow_special = false: user text can NEVER produce control ids.
        if (auto s = tok_.encode(sg.text, false, &tmp); !s.ok()) return s;
        ids->insert(ids->end(), tmp.begin(), tmp.end());
    }
    return Status::Ok();
}

Status Qwen4ChatEncoder::render_text(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts,
                                     std::string* out) const {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4 chat: null out");
    std::vector<Seg> segs;
    if (auto s = build(messages, opts, &segs); !s.ok()) return s;
    out->clear();
    for (const Seg& sg : segs) *out += sg.special >= 0 ? tok_.token_piece(sg.special) : sg.text;
    return Status::Ok();
}

std::unique_ptr<StreamDeltaParser> Qwen4ChatEncoder::make_stream_parser() const {
    return std::make_unique<Qwen4StreamParser>(tok_, true);
}

std::unique_ptr<StreamDeltaParser> Qwen4ChatEncoder::make_stream_parser_for(const ChatRenderOptions& opts) const {
    return std::make_unique<Qwen4StreamParser>(tok_, !(opts.add_generation_prompt && thinking_disabled(opts)));
}

// ---------------------------------------------------------------------------------------------------------
Qwen4StreamParser::Qwen4StreamParser(const Qwen4Tokenizer& tok, bool start_in_reasoning)
    : tok_(tok), start_in_reasoning_(start_in_reasoning),
      state_(start_in_reasoning ? State::Reasoning : State::Content) {}

void Qwen4StreamParser::reset() {
    state_ = start_in_reasoning_ ? State::Reasoning : State::Content;
    pending_.clear();
    tool_buf_.clear();
    next_tool_index_ = 0;
}

void Qwen4StreamParser::emit_text(std::vector<ParsedStreamDelta>* out, bool final_flush) {
    if (pending_.empty()) return;
    size_t n = pending_.size();
    if (!final_flush) {
        // Hold back an incomplete trailing UTF-8 sequence (lead byte whose continuation bytes have not arrived).
        for (size_t back = 1; back <= 3 && back <= pending_.size(); ++back) {
            const uint8_t b = uint8_t(pending_[pending_.size() - back]);
            if ((b & 0xC0) == 0x80) continue; // continuation byte: keep scanning for the lead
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

void Qwen4StreamParser::finish_tool_call(std::vector<ParsedStreamDelta>* out) {
    const std::string& b = tool_buf_;
    auto fail_raw = [&] {
        ParsedStreamDelta d;
        d.channel = DeltaChannel::Content;
        d.text    = detail::sanitize_utf8("<tool_call>" + b + "</tool_call>");
        out->push_back(std::move(d));
    };
    const size_t f0 = b.find("<function=");
    if (f0 == std::string::npos) return fail_raw();
    const size_t f1 = b.find('>', f0);
    if (f1 == std::string::npos) return fail_raw();
    ToolCallSpec spec;
    spec.name = trim(std::string_view(b).substr(f0 + 10, f1 - (f0 + 10)));
    std::string obj = "{";
    bool first = true;
    size_t pos = f1 + 1;
    while (true) {
        const size_t p0 = b.find("<parameter=", pos);
        if (p0 == std::string::npos) break;
        const size_t p1 = b.find('>', p0);
        if (p1 == std::string::npos) return fail_raw();
        const size_t p2 = b.find("</parameter>", p1);
        if (p2 == std::string::npos) return fail_raw();
        const std::string key = trim(std::string_view(b).substr(p0 + 11, p1 - (p0 + 11)));
        std::string val = b.substr(p1 + 1, p2 - (p1 + 1));
        if (!val.empty() && val.front() == '\n') val.erase(0, 1); // value sits between "\n" delimiters
        if (!val.empty() && val.back() == '\n') val.pop_back();
        if (!first) obj += ',';
        first = false;
        detail::append_json_string(key, &obj);
        obj += ':';
        // Untyped (no schema): non-string JSON literals/containers keep their type, everything else is a string.
        std::string canon;
        const size_t nz = val.find_first_not_of(" \t\r\n");
        if (nz != std::string::npos && val[nz] != '"' && detail::canonicalize_json(val, false, &canon).ok()) obj += canon;
        else detail::append_json_string(val, &obj);
        pos = p2 + 12;
    }
    obj += '}';
    if (!detail::canonicalize_tool_args_json(obj, &spec.arguments_json).ok()) return fail_raw();
    spec.id = "call_" + std::to_string(next_tool_index_);
    ParsedStreamDelta d;
    d.channel         = DeltaChannel::ToolCall;
    d.tool_call       = std::move(spec);
    d.tool_call_index = next_tool_index_++;
    out->push_back(std::move(d));
}

void Qwen4StreamParser::feed(int32_t id, std::vector<ParsedStreamDelta>* out) {
    if (id == kTokToolCall) {
        if (state_ != State::ToolCall) emit_text(out, true);
        state_ = State::ToolCall;
        tool_buf_.clear();
        return;
    }
    if (id == kTokToolCallEnd) {
        if (state_ == State::ToolCall) { finish_tool_call(out); tool_buf_.clear(); state_ = State::Content; }
        return;
    }
    if (id == kTokThink || id == kTokThinkEnd) {
        if (state_ != State::ToolCall) {
            emit_text(out, true);
            state_ = id == kTokThink ? State::Reasoning : State::Content;
        }
        return;
    }
    if (tok_.is_special(id)) return; // EOS / im_end / other control tokens are swallowed (channel None)
    const std::string piece = tok_.token_piece(id);
    if (state_ == State::ToolCall) { tool_buf_ += piece; return; }
    pending_ += piece;
    emit_text(out, false);
}

void Qwen4StreamParser::flush(std::vector<ParsedStreamDelta>* out) {
    if (state_ == State::ToolCall) { // unterminated call (e.g. max_tokens): surface it as plain content
        pending_ += "<tool_call>" + tool_buf_;
        tool_buf_.clear();
        state_ = State::Content;
    }
    emit_text(out, true);
}

} // namespace magneto::qwen4
