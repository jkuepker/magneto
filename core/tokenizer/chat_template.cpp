// core/tokenizer/chat_template.cpp — Exact Inkling-2-Mini `chat_template.jinja` Renderer
//
// 100% character-for-character and token-for-token parity with HF `chat_template.jinja`:
//   - Reasoning effort map: none=0, minimal=0.1, low=0.2, medium=0.7, high=0.9, xhigh=0.99, max=0.99
//   - Default effort 0.9; exact Python float formatting (0.0 -> "0", 0.125 -> "0.125", 1e-5 -> "1e-05")
//   - Tool declarations with recursively sorted compact JSON (separators=(",",":"), ensure_ascii=false)
//   - Tool invocations with {"name":...,"args":{...}}, top-level args sorted (dictsort case_sensitive=true)
//   - NO generation prompt (model emits <|message_model|> itself)
//   - Safe `encode_chat_messages` helper preventing literal special-token injection in user/assistant text

#include "magneto/tokenizer.hpp"
#include "tokenizer_internal.hpp"

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace magneto::detail {
namespace {

constexpr double kDefaultEffort = 0.9;
constexpr double kMaxEffort     = 0.99;

// Inkling-2-Mini special-token ids used by this encoder (the template is checkpoint-specific; other
// architectures ship their own `IChatEncoder`). Defined locally so core never depends on arch headers.
constexpr int32_t kTokMsgUser          = 200000; // <|message_user|>
constexpr int32_t kTokMsgModel         = 200001; // <|message_model|>
constexpr int32_t kTokMsgSystem        = 200002; // <|message_system|>
constexpr int32_t kTokMsgTool          = 200003; // <|message_tool|>
constexpr int32_t kTokContentText      = 200004; // <|content_text|>
constexpr int32_t kTokEos              = 200006; // <|content_model_end_sampling|>
constexpr int32_t kTokContentThinking  = 200008; // <|content_thinking|>
constexpr int32_t kTokEndMessage       = 200010; // <|end_message|> (block delimiter)
constexpr int32_t kTokContentXml       = 200024; // <|content_xml|>
constexpr int32_t kTokInvokeToolJson   = 200049; // <|content_invoke_tool_json|>

// Reusable thread-local padded buffer for simdjson::padded_string_view (zero heap allocs after warmup).
inline simdjson::padded_string_view make_tls_padded_view(std::string_view src) {
    thread_local std::string buf;
    const size_t n = src.size();
    const size_t total = n + simdjson::SIMDJSON_PADDING;
    if (buf.size() < total) {
        buf.resize(total);
    }
    if (n > 0) {
        std::memcpy(buf.data(), src.data(), n);
    }
    std::memset(buf.data() + n, 0, simdjson::SIMDJSON_PADDING);
    return simdjson::padded_string_view(buf.data(), n, buf.size());
}

// Lookup table: 1 iff byte is printable ASCII that needs no JSON escaping (0x20..0x7F except '"' and '\\').
constexpr std::array<uint8_t, 256> kJsonSafeAscii = []() {
    std::array<uint8_t, 256> t{};
    for (size_t c = 0x20u; c < 0x80u; ++c) {
        t[c] = (c == '"' || c == '\\') ? 0u : 1u;
    }
    return t;
}();

std::string_view trim_ascii(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                           sv.front() == '\n' || sv.front() == '\r' ||
                           sv.front() == '\v' || sv.front() == '\f')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                           sv.back() == '\n' || sv.back() == '\r' ||
                           sv.back() == '\v' || sv.back() == '\f')) {
        sv.remove_suffix(1);
    }
    return sv;
}

bool lookup_effort_name(std::string_view key, double* out) noexcept {
    if (key == "none")    { *out = 0.0;  return true; }
    if (key == "minimal") { *out = 0.1;  return true; }
    if (key == "low")     { *out = 0.2;  return true; }
    if (key == "medium")  { *out = 0.7;  return true; }
    if (key == "high")    { *out = 0.9;  return true; }
    if (key == "xhigh")   { *out = 0.99; return true; }
    if (key == "max")     { *out = 0.99; return true; }
    return false;
}

Status resolve_effort_value(const ChatRenderOptions& opts, double* out_num) {
    double num = kDefaultEffort;
    if (opts.reasoning_effort_str.has_value()) {
        std::string_view key = trim_ascii(*opts.reasoning_effort_str);
        if (!lookup_effort_name(key, &num)) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "Unknown reasoning_effort: " + *opts.reasoning_effort_str);
        }
    } else if (opts.reasoning_effort_num.has_value()) {
        num = *opts.reasoning_effort_num;
    }
    if (std::isnan(num) || num < 0.0 || num > kMaxEffort) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "reasoning_effort must be in [0.0, 0.99]");
    }
    *out_num = num;
    return Status::Ok();
}

std::string format_effort_string(double num) {
    if (num == 0.0) {
        return "0";
    }
    return format_python_float(num);
}

// Decode next valid UTF-8 codepoint length (0 if invalid leading/continuation bytes).
size_t valid_utf8_len(std::string_view s, size_t pos) noexcept {
    const size_t n = s.size();
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) return 1;
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            uint32_t cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
            if (cp >= 0x80u) return 2;
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            uint32_t cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) return 3;
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            uint32_t cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                          ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) return 4;
        }
    }
    return 0;
}

void serialize_dom_element(simdjson::dom::element el,
                           bool sort_keys_recursive,
                           std::string* out) {
    switch (el.type()) {
        case simdjson::dom::element_type::NULL_VALUE:
            out->append("null");
            break;
        case simdjson::dom::element_type::BOOL:
            out->append(el.get_bool().value() ? "true" : "false");
            break;
        case simdjson::dom::element_type::INT64: {
            char buf[32];
            auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), el.get_int64().value());
            if (ec == std::errc{}) out->append(buf, static_cast<size_t>(ptr - buf));
            break;
        }
        case simdjson::dom::element_type::UINT64: {
            char buf[32];
            auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), el.get_uint64().value());
            if (ec == std::errc{}) out->append(buf, static_cast<size_t>(ptr - buf));
            break;
        }
        case simdjson::dom::element_type::DOUBLE:
            out->append(format_python_float(el.get_double().value()));
            break;
        case simdjson::dom::element_type::STRING:
            append_json_string(el.get_string().value(), out);
            break;
        case simdjson::dom::element_type::ARRAY: {
            out->push_back('[');
            bool first = true;
            simdjson::dom::array arr = el.get_array().value();
            for (simdjson::dom::element item : arr) {
                if (!first) out->push_back(',');
                first = false;
                serialize_dom_element(item, sort_keys_recursive, out);
            }
            out->push_back(']');
            break;
        }
        case simdjson::dom::element_type::OBJECT: {
            out->push_back('{');
            simdjson::dom::object obj = el.get_object().value();
            if (sort_keys_recursive) {
                std::vector<std::pair<std::string_view, simdjson::dom::element>> entries;
                for (auto kv : obj) {
                    entries.emplace_back(kv.key, kv.value);
                }
                std::sort(entries.begin(), entries.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                for (size_t i = 0; i < entries.size(); ++i) {
                    if (i > 0) out->push_back(',');
                    append_json_string(entries[i].first, out);
                    out->push_back(':');
                    serialize_dom_element(entries[i].second, true, out);
                }
            } else {
                bool first = true;
                for (auto kv : obj) {
                    if (!first) out->push_back(',');
                    first = false;
                    append_json_string(kv.key, out);
                    out->push_back(':');
                    serialize_dom_element(kv.value, false, out);
                }
            }
            out->push_back('}');
            break;
        }
        default:
            out->append(simdjson::minify(el));
            break;
    }
}

Status build_tools_json(const std::vector<ToolDeclaration>& tools, std::string* out_json) {
    out_json->clear();
    out_json->push_back('[');
    for (size_t i = 0; i < tools.size(); ++i) {
        if (i > 0) out_json->push_back(',');
        const auto& t = tools[i];
        std::string params_canon = "{}";
        if (!t.parameters_json.empty()) {
            Status st = canonicalize_json(t.parameters_json, /*sort_keys_recursive=*/true, &params_canon);
            if (!st.ok()) return st;
        }
        // Alphabetical keys: description, name, parameters, type (matches sort_keys=true).
        out_json->append("{\"description\":");
        append_json_string(t.description, out_json);
        out_json->append(",\"name\":");
        append_json_string(t.name, out_json);
        out_json->append(",\"parameters\":");
        out_json->append(params_canon);
        out_json->append(",\"type\":");
        append_json_string(t.type.empty() ? std::string_view("function") : std::string_view(t.type),
                           out_json);
        out_json->push_back('}');
    }
    out_json->push_back(']');
    return Status::Ok();
}

std::string resolve_tool_author(const ChatMessage& msg, const std::vector<ChatMessage>& all_msgs) {
    if (!msg.name.empty()) {
        return msg.name;
    }
    if (msg.tool_call_id.empty()) {
        return {};
    }
    std::string author;
    for (const auto& prev : all_msgs) {
        if (prev.role == "assistant" && !prev.tool_calls.empty()) {
            for (const auto& tc : prev.tool_calls) {
                if (tc.id == msg.tool_call_id && !tc.name.empty()) {
                    author.append(tc.name);
                }
            }
        }
    }
    return author;
}

bool role_to_token(std::string_view role, std::string_view* out_str, int32_t* out_id) noexcept {
    if (role == "user")      { *out_str = "<|message_user|>";   *out_id = kTokMsgUser;   return true; }
    if (role == "assistant") { *out_str = "<|message_model|>";  *out_id = kTokMsgModel;  return true; }
    if (role == "system")    { *out_str = "<|message_system|>"; *out_id = kTokMsgSystem; return true; }
    if (role == "tool")      { *out_str = "<|message_tool|>";   *out_id = kTokMsgTool;   return true; }
    return false;
}

} // namespace

std::string format_python_float(double val) {
    if (!std::isfinite(val)) {
        return "0.0";
    }
    if (val == 0.0) {
        return std::signbit(val) ? "-0.0" : "0.0";
    }
    char buf[64];
    const double ax = std::abs(val);
    if (ax >= 1e-4 && ax < 1e16) {
        auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), val, std::chars_format::fixed);
        if (ec == std::errc{}) {
            std::string s(buf, static_cast<size_t>(ptr - buf));
            if (s.find('.') == std::string::npos) {
                s.append(".0");
            }
            return s;
        }
    } else {
        auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), val, std::chars_format::scientific);
        if (ec == std::errc{}) {
            return std::string(buf, static_cast<size_t>(ptr - buf));
        }
    }
    // Fallback if buffer ever insufficient.
    int n = std::snprintf(buf, sizeof(buf), "%.17g", val);
    return std::string(buf, n > 0 ? static_cast<size_t>(n) : 0u);
}

std::string sanitize_utf8(std::string_view s) {
    const size_t n = s.size();
    if (n == 0) return {};
    const char* const ptr = s.data();

    // Fast path: 8-byte SWAR scan for pure ASCII (covers >99% of token pieces and prompts).
    size_t i = 0;
    while (i + 8 <= n) {
        uint64_t w = 0;
        std::memcpy(&w, ptr + i, 8);
        if ((w & 0x8080808080808080ULL) != 0ULL) break;
        i += 8;
    }
    while (i < n && static_cast<uint8_t>(ptr[i]) < 0x80u) {
        ++i;
    }
    if (i == n) {
        return std::string(ptr, n);
    }

    std::string out;
    out.reserve(n + 8);
    if (i > 0) {
        out.append(ptr, i);
    }
    size_t run_start = i;
    while (i < n) {
        const size_t len = valid_utf8_len(s, i);
        if (len > 0) {
            i += len;
        } else {
            if (i > run_start) {
                out.append(ptr + run_start, i - run_start);
            }
            out.append("\xEF\xBF\xBD", 3);
            ++i;
            run_start = i;
        }
    }
    if (i > run_start) {
        out.append(ptr + run_start, i - run_start);
    }
    return out;
}

void append_json_string(std::string_view s, std::string* out) {
    static constexpr char kHex[] = "0123456789abcdef";
    const size_t n = s.size();
    const char* const ptr = s.data();
    out->reserve(out->size() + n + 2);
    out->push_back('"');
    size_t i = 0;
    while (i < n) {
        // Bulk-copy contiguous runs of safe ASCII characters in one memcpy.
        const size_t run_start = i;
        while (i < n && kJsonSafeAscii[static_cast<uint8_t>(ptr[i])]) {
            ++i;
        }
        if (i > run_start) {
            out->append(ptr + run_start, i - run_start);
            if (i == n) break;
        }
        const uint8_t b = static_cast<uint8_t>(ptr[i]);
        if (b < 0x80u) {
            switch (b) {
                case '"':  out->append("\\\"", 2); break;
                case '\\': out->append("\\\\", 2); break;
                case '\b': out->append("\\b", 2);  break;
                case '\f': out->append("\\f", 2);  break;
                case '\n': out->append("\\n", 2);  break;
                case '\r': out->append("\\r", 2);  break;
                case '\t': out->append("\\t", 2);  break;
                default: {
                    char esc[6] = {'\\', 'u', '0', '0', kHex[(b >> 4) & 0xFu], kHex[b & 0xFu]};
                    out->append(esc, 6);
                    break;
                }
            }
            ++i;
        } else {
            const size_t u_start = i;
            size_t len = valid_utf8_len(s, i);
            if (len > 0) {
                i += len;
                while (i < n && static_cast<uint8_t>(ptr[i]) >= 0x80u) {
                    const size_t nl = valid_utf8_len(s, i);
                    if (nl == 0) break;
                    i += nl;
                }
                out->append(ptr + u_start, i - u_start);
            } else {
                out->append("\xEF\xBF\xBD", 3);
                ++i;
            }
        }
    }
    out->push_back('"');
}

Status canonicalize_json(std::string_view raw_json,
                         bool sort_keys_recursive,
                         std::string* out_json) {
    if (!out_json) {
        return Status::Err(ErrorCode::InvalidArgument, "out_json is null");
    }
    thread_local simdjson::dom::parser parser;
    simdjson::padded_string_view padded = make_tls_padded_view(raw_json);
    simdjson::dom::element el;
    auto err = parser.parse(padded).get(el);
    if (err) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "Invalid JSON: " + std::string(simdjson::error_message(err)));
    }
    out_json->clear();
    out_json->reserve(raw_json.size());
    serialize_dom_element(el, sort_keys_recursive, out_json);
    return Status::Ok();
}

Status canonicalize_tool_args_json(std::string_view raw_json,
                                   std::string* out_json) {
    if (!out_json) {
        return Status::Err(ErrorCode::InvalidArgument, "out_json is null");
    }
    std::string_view trimmed = trim_ascii(raw_json);
    if (trimmed.empty()) {
        *out_json = "{}";
        return Status::Ok();
    }
    thread_local simdjson::dom::parser parser;
    simdjson::padded_string_view padded = make_tls_padded_view(trimmed);
    simdjson::dom::element el;
    auto err = parser.parse(padded).get(el);
    if (err) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "Invalid tool call arguments JSON: " +
                               std::string(simdjson::error_message(err)));
    }
    simdjson::dom::object obj;
    if (el.get_object().get(obj) != simdjson::SUCCESS) {
        return Status::Err(ErrorCode::InvalidArgument, "tool call arguments must be an object");
    }

    std::vector<std::pair<std::string_view, simdjson::dom::element>> entries;
    for (auto kv : obj) {
        entries.emplace_back(kv.key, kv.value);
    }
    std::sort(entries.begin(), entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    out_json->clear();
    out_json->reserve(trimmed.size());
    out_json->push_back('{');
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) out_json->push_back(',');
        append_json_string(entries[i].first, out_json);
        out_json->push_back(':');
        // Matches chat_template.jinja line 117: `value | tojson(separators=(",", ":"))` (no recursive sort).
        serialize_dom_element(entries[i].second, /*sort_keys_recursive=*/false, out_json);
    }
    out_json->push_back('}');
    return Status::Ok();
}

Status render_chat_template_impl(const std::vector<ChatMessage>& messages,
                                 const ChatRenderOptions& opts,
                                 std::string* out_rendered) {
    if (!out_rendered) {
        return Status::Err(ErrorCode::InvalidArgument, "out_rendered is null");
    }
    double effort_num = kDefaultEffort;
    Status st = resolve_effort_value(opts, &effort_num);
    if (!st.ok()) return st;

    const std::string effort_block =
        "<|message_system|><|content_text|>Thinking effort level: " +
        format_effort_string(effort_num) + "<|end_message|>";

    size_t est_bytes = effort_block.size() + 64u;
    for (const auto& t : opts.tools) {
        est_bytes += t.name.size() + t.description.size() + t.parameters_json.size() + 64u;
    }
    for (const auto& m : messages) {
        est_bytes += m.content.size() + m.reasoning_content.size() + m.name.size() + 96u;
        for (const auto& tc : m.tool_calls) {
            est_bytes += tc.name.size() + tc.arguments_json.size() + 96u;
        }
    }
    std::string out;
    out.reserve(est_bytes);

    // 1. Optional tool declarations block (always first).
    if (!opts.tools.empty()) {
        std::string tools_json;
        st = build_tools_json(opts.tools, &tools_json);
        if (!st.ok()) return st;
        out.append("<|message_system|>tool_declare<|content_xml|>");
        out.append(tools_json);
        out.append("<|end_message|>");
    }

    // 2. Messages loop.
    bool effort_emitted = false;
    for (const auto& msg : messages) {
        std::string_view role_str;
        int32_t role_id = -1;
        if (!role_to_token(msg.role, &role_str, &role_id)) {
            return Status::Err(ErrorCode::InvalidArgument, "Unknown message role: " + msg.role);
        }
        if (!effort_emitted && msg.role != "system") {
            out.append(effort_block);
            effort_emitted = true;
        }

        std::string rtok(role_str);
        if (msg.role == "tool") {
            rtok.append(resolve_tool_author(msg, messages));
        } else if (msg.role == "assistant" && !msg.name.empty()) {
            rtok.append(msg.name);
        }

        // Assistant reasoning block.
        if (msg.role == "assistant" && !msg.reasoning_content.empty()) {
            out.append(rtok);
            out.append("<|content_thinking|>");
            out.append(msg.reasoning_content);
            out.append("<|end_message|>");
        }

        // Content text block (matches chat_template.jinja line 75 exactly).
        const bool suppress_empty_assistant =
            (msg.role == "assistant" && (!msg.tool_calls.empty() || !msg.reasoning_content.empty()));
        if (!msg.content.empty() || !suppress_empty_assistant) {
            out.append(rtok);
            out.append("<|content_text|>");
            out.append(msg.content);
            out.append("<|end_message|>");
        }

        // Assistant tool call blocks.
        if (msg.role == "assistant" && !msg.tool_calls.empty()) {
            for (const auto& tc : msg.tool_calls) {
                if (!msg.name.empty() && msg.name != tc.name) {
                    return Status::Err(ErrorCode::InvalidArgument,
                                       "assistant name " + msg.name +
                                           " does not match its tool call " + tc.name);
                }
                std::string args_canon;
                st = canonicalize_tool_args_json(tc.arguments_json, &args_canon);
                if (!st.ok()) return st;

                out.append("<|message_model|>");
                out.append(tc.name);
                out.append("<|content_invoke_tool_json|>{\"name\":");
                append_json_string(tc.name, &out);
                out.append(",\"args\":");
                out.append(args_canon);
                out.append("}<|end_message|>");
            }
        }

        // Assistant turn close sentinel.
        if (msg.role == "assistant") {
            out.append("<|content_model_end_sampling|>");
        }
    }

    if (!effort_emitted) {
        out.append(effort_block);
    }

    *out_rendered = std::move(out);
    return Status::Ok();
}

Status encode_chat_messages(const Tokenizer& tokenizer,
                            const std::vector<ChatMessage>& messages,
                            const ChatRenderOptions& opts,
                            std::vector<int32_t>* out_ids) {
    if (!out_ids) {
        return Status::Err(ErrorCode::InvalidArgument, "out_ids is null");
    }
    double effort_num = kDefaultEffort;
    Status st = resolve_effort_value(opts, &effort_num);
    if (!st.ok()) return st;

    size_t est_bytes = 64u;
    for (const auto& t : opts.tools) {
        est_bytes += t.name.size() + t.description.size() + t.parameters_json.size() + 32u;
    }
    for (const auto& m : messages) {
        est_bytes += m.content.size() + m.reasoning_content.size() + m.name.size();
        for (const auto& tc : m.tool_calls) {
            est_bytes += tc.name.size() + tc.arguments_json.size() + 32u;
        }
    }
    out_ids->clear();
    out_ids->reserve(est_bytes / 3u + messages.size() * 6u + 32u);
    thread_local std::vector<int32_t> tmp;

    auto append_text = [&](std::string_view text) -> Status {
        if (text.empty()) return Status::Ok();
        Status enc_st = tokenizer.encode(text, /*allow_special=*/false, &tmp);
        if (!enc_st.ok()) return enc_st;
        out_ids->insert(out_ids->end(), tmp.begin(), tmp.end());
        return Status::Ok();
    };

    auto append_block = [&](int32_t role_id,
                            std::string_view author,
                            int32_t kind_id,
                            std::string_view body) -> Status {
        out_ids->push_back(role_id);
        if (!author.empty()) {
            Status s = append_text(author);
            if (!s.ok()) return s;
        }
        out_ids->push_back(kind_id);
        if (!body.empty()) {
            Status s = append_text(body);
            if (!s.ok()) return s;
        }
        out_ids->push_back(kTokEndMessage);
        return Status::Ok();
    };

    const std::string effort_body = "Thinking effort level: " + format_effort_string(effort_num);

    // 1. Optional tool declarations block.
    if (!opts.tools.empty()) {
        std::string tools_json;
        st = build_tools_json(opts.tools, &tools_json);
        if (!st.ok()) return st;
        st = append_block(kTokMsgSystem, "tool_declare", kTokContentXml, tools_json);
        if (!st.ok()) return st;
    }

    // 2. Messages loop.
    bool effort_emitted = false;
    for (const auto& msg : messages) {
        std::string_view role_str;
        int32_t role_id = -1;
        if (!role_to_token(msg.role, &role_str, &role_id)) {
            return Status::Err(ErrorCode::InvalidArgument, "Unknown message role: " + msg.role);
        }
        if (!effort_emitted && msg.role != "system") {
            st = append_block(kTokMsgSystem, {}, kTokContentText, effort_body);
            if (!st.ok()) return st;
            effort_emitted = true;
        }

        std::string author;
        if (msg.role == "tool") {
            author = resolve_tool_author(msg, messages);
        } else if (msg.role == "assistant" && !msg.name.empty()) {
            author = msg.name;
        }

        if (msg.role == "assistant" && !msg.reasoning_content.empty()) {
            st = append_block(role_id, author, kTokContentThinking, msg.reasoning_content);
            if (!st.ok()) return st;
        }

        const bool suppress_empty_assistant =
            (msg.role == "assistant" && (!msg.tool_calls.empty() || !msg.reasoning_content.empty()));
        if (!msg.content.empty() || !suppress_empty_assistant) {
            st = append_block(role_id, author, kTokContentText, msg.content);
            if (!st.ok()) return st;
        }

        if (msg.role == "assistant" && !msg.tool_calls.empty()) {
            for (const auto& tc : msg.tool_calls) {
                if (!msg.name.empty() && msg.name != tc.name) {
                    return Status::Err(ErrorCode::InvalidArgument,
                                       "assistant name " + msg.name +
                                           " does not match its tool call " + tc.name);
                }
                std::string args_canon;
                st = canonicalize_tool_args_json(tc.arguments_json, &args_canon);
                if (!st.ok()) return st;

                std::string payload;
                payload.append("{\"name\":");
                append_json_string(tc.name, &payload);
                payload.append(",\"args\":");
                payload.append(args_canon);
                payload.push_back('}');

                st = append_block(kTokMsgModel, tc.name, kTokInvokeToolJson, payload);
                if (!st.ok()) return st;
            }
        }

        if (msg.role == "assistant") {
            out_ids->push_back(kTokEos);
        }
    }

    if (!effort_emitted) {
        st = append_block(kTokMsgSystem, {}, kTokContentText, effort_body);
        if (!st.ok()) return st;
    }

    return Status::Ok();
}

namespace {

// `IChatEncoder` for the Inkling-2-Mini template: framing special ids are emitted directly, message text is
// encoded with `allow_special = false` (no special-token forgery from user content).
class InklingChatEncoder final : public IChatEncoder {
public:
    explicit InklingChatEncoder(const Tokenizer& tok) : tok_(tok) {}

    Status render(const std::vector<ChatMessage>& messages,
                  const ChatRenderOptions& opts,
                  std::vector<int32_t>* ids) const override {
        return encode_chat_messages(tok_, messages, opts, ids);
    }

    Status render_text(const std::vector<ChatMessage>& messages,
                       const ChatRenderOptions& opts,
                       std::string* out_rendered) const override {
        return render_chat_template_impl(messages, opts, out_rendered);
    }

    std::unique_ptr<StreamDeltaParser> make_stream_parser() const override {
        return ReasoningStreamParser::create(tok_);
    }

private:
    const Tokenizer& tok_;
};

} // namespace

std::unique_ptr<IChatEncoder> make_inkling_chat_encoder(const Tokenizer& tokenizer) {
    return std::make_unique<InklingChatEncoder>(tokenizer);
}

} // namespace magneto::detail
