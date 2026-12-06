// core/server/openai_api.cpp — OpenAI & `localeval`-Compliant HTTP/SSE API Router (arch-agnostic)
//
// Implements all endpoints & contracts from the architecture spec (§4):
//   - GET  /health
//   - GET  /v1/models (mandatory `max_model_len`, `root`, `owned_by`, plus `model_arch` / `model_type`)
//   - GET  /metrics   (`vllm:*` + conditional `vllm:spec_decode_*` + `magneto_*`)
//   - GET  /slots     (llama.cpp-compatible slot status)
//   - GET  /server_info, /get_server_info, /props, /version
//   - POST /v1/chat/completions (zero-buffering SSE, reasoning/tool parser, explicit `cached_tokens`,
//                                `timings`, `system_fingerprint`, `response_format`, `logit_bias`,
//                                `ignore_eos`, `min_tokens`, `seed`, `reasoning_effort`)
//   - POST /v1/completions (supports `prompt` as `list[int]` raw token IDs + `prompt_logprobs: K`
//                           for `localeval accuracy` KL21 gate, plus standard streaming/non-streaming)
//
// Nothing here knows an architecture: prompt framing is `ITokenizer::chat().render()`, streaming
// reasoning/tool deltas come from `IChatEncoder::make_stream_parser()`, vocabulary bounds from
// `ITokenizer::vocab_size()`.

#include "server_internal.hpp"
#include "../runtime/scheduler.hpp"

#include <fmt/format.h>
#include <simdjson.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace magneto::server {
namespace {

using Clock = std::chrono::steady_clock;

// Process-wide burst-submit marker (shared with the engine worker loop through the scheduler globals):
// non-zero while a coalesced wave is being handed to the engine so sibling handler threads never submit
// solo in the middle of a wave.
inline std::atomic<uint32_t>& inflight_burst_submits() noexcept {
    return magneto::cache::global_inflight_burst_submits();
}

// Zero-malloc thread-local padded buffer for simdjson::padded_string_view.
inline simdjson::padded_string_view make_tls_padded_view(std::string_view src) {
    thread_local std::string buf;
    const size_t n = src.size();
    const size_t need = n + simdjson::SIMDJSON_PADDING;
    if (buf.size() < need) {
        buf.resize(need);
    }
    if (n > 0) {
        std::memcpy(buf.data(), src.data(), n);
    }
    std::memset(buf.data() + n, 0, simdjson::SIMDJSON_PADDING);
    return simdjson::padded_string_view(buf.data(), n, buf.size());
}

inline void append_i64_dec(int64_t v, std::string* out) {
    char buf[32];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) {
        out->append(buf, static_cast<size_t>(ptr - buf));
    }
}

inline void append_u64_dec(uint64_t v, std::string* out) {
    char buf[32];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) {
        out->append(buf, static_cast<size_t>(ptr - buf));
    }
}

inline void append_logprob_f64(double v, std::string* out) {
    char buf[48];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::general, 7);
    if (ec == std::errc{}) {
        out->append(buf, static_cast<size_t>(ptr - buf));
    } else {
        fmt::format_to(std::back_inserter(*out), "{:.7g}", v);
    }
}

int64_t current_unix_seconds() noexcept {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

double elapsed_ms(Clock::time_point start, Clock::time_point end) noexcept {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void set_error(HttpResponse* resp, int status, std::string_view type, std::string_view message) {
    resp->status = status;
    resp->content_type = "application/json; charset=utf-8";
    std::string out;
    out.append("{\"error\":{\"message\":");
    detail::append_json_string(message, &out);
    out.append(",\"type\":");
    detail::append_json_string(type, &out);
    out.append(",\"code\":null}}");
    resp->body = std::move(out);
}

int status_to_http(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::Ok:              return 200;
        case ErrorCode::InvalidArgument: return 400;
        case ErrorCode::ContextOverflow: return 400;
        case ErrorCode::Unsupported:     return 400;
        case ErrorCode::Busy:            return 503;
        case ErrorCode::OutOfMemory:     return 503;
        default:                         return 500;
    }
}

const char* finish_reason_str(FinishReason r, bool had_tool_calls) noexcept {
    switch (r) {
        case FinishReason::Length:    return "length";
        case FinishReason::ToolCalls: return "tool_calls";
        case FinishReason::Stop:      return had_tool_calls ? "tool_calls" : "stop";
        case FinishReason::Cancelled: return "stop";
        case FinishReason::Error:     return "stop";
        case FinishReason::None:      return "stop";
    }
    return "stop";
}

bool get_number_as_double(simdjson::dom::element el, double* out) noexcept {
    switch (el.type()) {
        case simdjson::dom::element_type::DOUBLE:
            *out = el.get_double().value();
            return true;
        case simdjson::dom::element_type::INT64:
            *out = static_cast<double>(el.get_int64().value());
            return true;
        case simdjson::dom::element_type::UINT64:
            *out = static_cast<double>(el.get_uint64().value());
            return true;
        default:
            return false;
    }
}

bool get_int_nonneg(simdjson::dom::element el, uint64_t* out) noexcept {
    if (el.type() == simdjson::dom::element_type::UINT64) {
        *out = el.get_uint64().value();
        return true;
    }
    if (el.type() == simdjson::dom::element_type::INT64) {
        int64_t v = el.get_int64().value();
        if (v < 0) return false;
        *out = static_cast<uint64_t>(v);
        return true;
    }
    return false;
}

void append_usage_and_timings_fields(std::string* out,
                                     uint32_t prompt_tokens,
                                     uint32_t cached_tokens,
                                     uint32_t completion_tokens,
                                     uint32_t reasoning_tokens,
                                     double prompt_ms,
                                     double decode_ms) {
    const uint32_t total_tokens = prompt_tokens + completion_tokens;
    const uint32_t uncached = (prompt_tokens >= cached_tokens) ? (prompt_tokens - cached_tokens) : 0u;
    const double prompt_tps = (prompt_ms > 0.0)
                                  ? (static_cast<double>(uncached > 0 ? uncached : prompt_tokens) * 1000.0 / prompt_ms)
                                  : 0.0;
    const double decode_tps = (decode_ms > 0.0 && completion_tokens > 0)
                                  ? (static_cast<double>(completion_tokens) * 1000.0 / decode_ms)
                                  : 0.0;

    fmt::format_to(
        std::back_inserter(*out),
        ",\"usage\":{{"
        "\"prompt_tokens\":{},"
        "\"completion_tokens\":{},"
        "\"total_tokens\":{},"
        "\"prompt_tokens_details\":{{\"cached_tokens\":{}}},"
        "\"completion_tokens_details\":{{\"reasoning_tokens\":{}}}"
        "}},"
        "\"timings\":{{"
        "\"prompt_n\":{},"
        "\"prompt_ms\":{:.3f},"
        "\"prompt_per_second\":{:.2f},"
        "\"predicted_n\":{},"
        "\"predicted_ms\":{:.3f},"
        "\"predicted_per_second\":{:.2f}"
        "}}",
        prompt_tokens,
        completion_tokens,
        total_tokens,
        cached_tokens,
        reasoning_tokens,
        prompt_tokens,
        std::isfinite(prompt_ms) ? prompt_ms : 0.0,
        std::isfinite(prompt_tps) ? prompt_tps : 0.0,
        completion_tokens,
        std::isfinite(decode_ms) ? decode_ms : 0.0,
        std::isfinite(decode_tps) ? decode_tps : 0.0);
}

// Parse common OpenAI sampling fields from request object. `vocab_size` bounds `logit_bias` token IDs.
Status parse_sampling_params(simdjson::dom::object root,
                             uint32_t max_model_len,
                             uint32_t vocab_size,
                             SamplingParams* out,
                             std::vector<std::string>* out_stop_strings) {
    simdjson::dom::element el;
    double dv = 0.0;
    uint64_t uv = 0;

    if (root["temperature"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        if (!get_number_as_double(el, &dv) || dv < 0.0) {
            return Status::Err(ErrorCode::InvalidArgument, "temperature must be a non-negative number");
        }
        out->temperature = static_cast<float>(dv);
    }
    if (root["top_p"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        if (!get_number_as_double(el, &dv) || dv <= 0.0 || dv > 1.0) {
            return Status::Err(ErrorCode::InvalidArgument, "top_p must be in (0, 1]");
        }
        out->top_p = static_cast<float>(dv);
    }
    if (root["top_k"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        int64_t iv = 0;
        if (el.get_int64().get(iv) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "top_k must be an integer");
        }
        out->top_k = (iv < 0) ? 0 : static_cast<int32_t>(iv);
    }
    if (root["min_p"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        if (!get_number_as_double(el, &dv) || dv < 0.0 || dv > 1.0) {
            return Status::Err(ErrorCode::InvalidArgument, "min_p must be in [0, 1]");
        }
        out->min_p = static_cast<float>(dv);
    }
    if (root["seed"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        int64_t sv = 0;
        uint64_t usv = 0;
        if (el.get_uint64().get(usv) == simdjson::SUCCESS) {
            out->seed = usv;
            out->has_seed = true;
        } else if (el.get_int64().get(sv) == simdjson::SUCCESS) {
            out->seed = static_cast<uint64_t>(sv);
            out->has_seed = true;
        } else {
            return Status::Err(ErrorCode::InvalidArgument, "seed must be an integer");
        }
    }
    // Support both max_tokens and OpenAI's newer max_completion_tokens alias.
    bool got_max = false;
    if (root["max_completion_tokens"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        if (!get_int_nonneg(el, &uv)) {
            return Status::Err(ErrorCode::InvalidArgument, "max_completion_tokens must be >= 0");
        }
        out->max_tokens = static_cast<uint32_t>(std::min<uint64_t>(uv, max_model_len));
        got_max = true;
    }
    if (!got_max && root["max_tokens"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        if (!get_int_nonneg(el, &uv)) {
            return Status::Err(ErrorCode::InvalidArgument, "max_tokens must be >= 0");
        }
        out->max_tokens = static_cast<uint32_t>(std::min<uint64_t>(uv, max_model_len));
    }
    if (root["min_tokens"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        if (!get_int_nonneg(el, &uv)) {
            return Status::Err(ErrorCode::InvalidArgument, "min_tokens must be >= 0");
        }
        out->min_tokens = static_cast<uint32_t>(std::min<uint64_t>(uv, max_model_len));
    }
    if (root["ignore_eos"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        bool bv = false;
        if (el.get_bool().get(bv) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "ignore_eos must be a boolean");
        }
        out->ignore_eos = bv;
    }
    if (root["stop_token_ids"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        simdjson::dom::array arr;
        if (el.get_array().get(arr) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "stop_token_ids must be an array");
        }
        for (simdjson::dom::element item : arr) {
            int64_t tid = 0;
            if (item.get_int64().get(tid) == simdjson::SUCCESS && tid >= 0) {
                out->stop_token_ids.push_back(static_cast<int32_t>(tid));
            }
        }
    }
    if (root["logit_bias"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        simdjson::dom::object bias_obj;
        if (el.get_object().get(bias_obj) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "logit_bias must be an object");
        }
        for (auto kv : bias_obj) {
            int32_t tid = -1;
            try {
                tid = std::stoi(std::string(kv.key));
            } catch (...) {
                return Status::Err(ErrorCode::InvalidArgument,
                                   "logit_bias key must be an integer token ID string");
            }
            double bias = 0.0;
            if (!get_number_as_double(kv.value, &bias)) {
                return Status::Err(ErrorCode::InvalidArgument, "logit_bias value must be numeric");
            }
            if (tid >= 0 && static_cast<uint32_t>(tid) < vocab_size) {
                out->logit_bias.emplace_back(tid, static_cast<float>(bias));
            }
        }
    }
    if (out_stop_strings && root["stop"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        if (el.type() == simdjson::dom::element_type::STRING) {
            std::string_view sv = el.get_string().value();
            if (!sv.empty()) out_stop_strings->emplace_back(sv);
        } else if (el.type() == simdjson::dom::element_type::ARRAY) {
            simdjson::dom::array stop_arr = el.get_array().value();
            for (simdjson::dom::element s : stop_arr) {
                std::string_view sv;
                if (s.get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
                    out_stop_strings->emplace_back(sv);
                }
            }
        }
    }
    return Status::Ok();
}

// Parse OpenAI `response_format` -> schema JSON string (empty when unconstrained).
Status parse_response_format(simdjson::dom::object root,
                             const ITokenizer& tokenizer,
                             std::string* out_schema) {
    simdjson::dom::element rf_el;
    if (root["response_format"].get(rf_el) != simdjson::SUCCESS ||
        rf_el.type() == simdjson::dom::element_type::NULL_VALUE) {
        return Status::Ok();
    }
    simdjson::dom::object rf_obj;
    if (rf_el.get_object().get(rf_obj) != simdjson::SUCCESS) {
        return Status::Err(ErrorCode::InvalidArgument, "response_format must be an object");
    }
    std::string_view rtype;
    if (rf_obj["type"].get_string().get(rtype) != simdjson::SUCCESS) {
        return Status::Err(ErrorCode::InvalidArgument, "response_format.type is required");
    }
    if (rtype == "text") {
        return Status::Ok();
    }
    if (rtype == "json_object") {
        *out_schema = R"({"type":"object"})";
        return Status::Ok();
    }
    if (rtype == "json_schema") {
        simdjson::dom::object js_obj;
        if (rf_obj["json_schema"].get_object().get(js_obj) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "response_format.json_schema must be an object");
        }
        simdjson::dom::element schema_el;
        if (js_obj["schema"].get(schema_el) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "response_format.json_schema.schema is required");
        }
        std::string schema_str = simdjson::minify(schema_el);
        // Validate eagerly so unsupported/malformed schemas return clean HTTP 400.
        std::unique_ptr<JsonSchemaGrammar> check;
        Status st = JsonSchemaGrammar::compile(tokenizer, schema_str, &check);
        if (!st.ok()) return st;
        *out_schema = std::move(schema_str);
        return Status::Ok();
    }
    return Status::Err(ErrorCode::InvalidArgument,
                       "Unsupported response_format.type: " + std::string(rtype));
}

// Parse `reasoning_effort`, `enable_thinking` and `add_generation_prompt` from `chat_template_kwargs`
// and the top-level body. Each encoder documents how it maps them (see `ChatRenderOptions`).
Status parse_thinking_options(simdjson::dom::object root, ChatRenderOptions* opts) {
    auto apply_effort = [&](simdjson::dom::element el) -> Status {
        if (el.type() == simdjson::dom::element_type::NULL_VALUE) return Status::Ok();
        if (el.type() == simdjson::dom::element_type::STRING) {
            opts->reasoning_effort_str = std::string(el.get_string().value());
            opts->reasoning_effort_num.reset();
            return Status::Ok();
        }
        double d = 0.0;
        if (get_number_as_double(el, &d)) {
            opts->reasoning_effort_num = d;
            opts->reasoning_effort_str.reset();
            return Status::Ok();
        }
        return Status::Err(ErrorCode::InvalidArgument, "reasoning_effort must be a string or number");
    };

    bool has_explicit_effort = false;
    std::optional<bool> enable_thinking;

    // Top-level fields first (lower precedence than chat_template_kwargs).
    simdjson::dom::element el;
    if (root["enable_thinking"].get(el) == simdjson::SUCCESS &&
        el.type() == simdjson::dom::element_type::BOOL) {
        enable_thinking = el.get_bool().value();
    }
    if (root["add_generation_prompt"].get(el) == simdjson::SUCCESS &&
        el.type() == simdjson::dom::element_type::BOOL) {
        opts->add_generation_prompt = el.get_bool().value();
    }
    if (root["reasoning_effort"].get(el) == simdjson::SUCCESS &&
        el.type() != simdjson::dom::element_type::NULL_VALUE) {
        Status st = apply_effort(el);
        if (!st.ok()) return st;
        has_explicit_effort = true;
    }

    // chat_template_kwargs overrides top-level if specified.
    simdjson::dom::object kwargs;
    if (root["chat_template_kwargs"].get_object().get(kwargs) == simdjson::SUCCESS) {
        if (kwargs["enable_thinking"].get(el) == simdjson::SUCCESS &&
            el.type() == simdjson::dom::element_type::BOOL) {
            enable_thinking = el.get_bool().value();
        }
        if (kwargs["add_generation_prompt"].get(el) == simdjson::SUCCESS &&
            el.type() == simdjson::dom::element_type::BOOL) {
            opts->add_generation_prompt = el.get_bool().value();
        }
        if (kwargs["reasoning_effort"].get(el) == simdjson::SUCCESS &&
            el.type() != simdjson::dom::element_type::NULL_VALUE) {
            Status st = apply_effort(el);
            if (!st.ok()) return st;
            has_explicit_effort = true;
        }
    }

    opts->enable_thinking = enable_thinking;
    // Encoders that only understand effort levels treat `enable_thinking == false` as effort "none".
    if (!has_explicit_effort && enable_thinking.has_value() && !*enable_thinking) {
        opts->reasoning_effort_str = "none";
    }
    return Status::Ok();
}

// Parse OpenAI `messages[]` array into `std::vector<ChatMessage>`.
Status parse_chat_messages(simdjson::dom::object root, std::vector<ChatMessage>* out_msgs) {
    simdjson::dom::array arr;
    if (root["messages"].get_array().get(arr) != simdjson::SUCCESS) {
        return Status::Err(ErrorCode::InvalidArgument, "messages must be a JSON array");
    }
    out_msgs->clear();
    out_msgs->reserve(arr.size());
    for (simdjson::dom::element m_el : arr) {
        simdjson::dom::object m;
        if (m_el.get_object().get(m) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "each message must be a JSON object");
        }
        std::string_view role_sv;
        if (m["role"].get_string().get(role_sv) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "message.role is required");
        }
        ChatMessage cm;
        // Map OpenAI "developer" role alias to "system" cleanly.
        cm.role = (role_sv == "developer") ? "system" : std::string(role_sv);

        simdjson::dom::element c_el;
        if (m["content"].get(c_el) == simdjson::SUCCESS &&
            c_el.type() != simdjson::dom::element_type::NULL_VALUE) {
            if (c_el.type() == simdjson::dom::element_type::STRING) {
                cm.content = std::string(c_el.get_string().value());
            } else if (c_el.type() == simdjson::dom::element_type::ARRAY) {
                simdjson::dom::array content_arr = c_el.get_array().value();
                for (simdjson::dom::element part : content_arr) {
                    if (part.type() == simdjson::dom::element_type::STRING) {
                        cm.content.append(part.get_string().value());
                    } else if (part.type() == simdjson::dom::element_type::OBJECT) {
                        simdjson::dom::object po = part.get_object().value();
                        std::string_view ptype;
                        bool has_type = (po["type"].get_string().get(ptype) == simdjson::SUCCESS);
                        if (!has_type || ptype == "text" || ptype == "input_text") {
                            std::string_view txt;
                            if (po["text"].get_string().get(txt) == simdjson::SUCCESS) {
                                cm.content.append(txt);
                            }
                        } else {
                            return Status::Err(ErrorCode::InvalidArgument,
                                               "Unsupported multimodal content part type: " +
                                                   std::string(ptype));
                        }
                    }
                }
            }
        }

        std::string_view sv;
        if (m["reasoning_content"].get_string().get(sv) == simdjson::SUCCESS) {
            cm.reasoning_content = std::string(sv);
        } else if (m["reasoning"].get_string().get(sv) == simdjson::SUCCESS) {
            cm.reasoning_content = std::string(sv);
        }
        if (m["name"].get_string().get(sv) == simdjson::SUCCESS) {
            cm.name = std::string(sv);
        }
        if (m["tool_call_id"].get_string().get(sv) == simdjson::SUCCESS) {
            cm.tool_call_id = std::string(sv);
        }

        simdjson::dom::array tc_arr;
        if (m["tool_calls"].get_array().get(tc_arr) == simdjson::SUCCESS) {
            for (simdjson::dom::element tc_el : tc_arr) {
                simdjson::dom::object tc_obj;
                if (tc_el.get_object().get(tc_obj) != simdjson::SUCCESS) continue;
                ToolCallSpec spec;
                if (tc_obj["id"].get_string().get(sv) == simdjson::SUCCESS) {
                    spec.id = std::string(sv);
                }
                simdjson::dom::object fn_obj;
                if (tc_obj["function"].get_object().get(fn_obj) != simdjson::SUCCESS) {
                    return Status::Err(ErrorCode::InvalidArgument,
                                       "tool_calls[].function must be an object");
                }
                if (fn_obj["name"].get_string().get(sv) != simdjson::SUCCESS) {
                    return Status::Err(ErrorCode::InvalidArgument,
                                       "tool_calls[].function.name must be a string");
                }
                spec.name = std::string(sv);

                simdjson::dom::element args_el;
                if (fn_obj["arguments"].get(args_el) == simdjson::SUCCESS &&
                    args_el.type() != simdjson::dom::element_type::NULL_VALUE) {
                    if (args_el.type() == simdjson::dom::element_type::STRING) {
                        spec.arguments_json = std::string(args_el.get_string().value());
                    } else if (args_el.type() == simdjson::dom::element_type::OBJECT) {
                        spec.arguments_json = simdjson::minify(args_el);
                    } else {
                        return Status::Err(ErrorCode::InvalidArgument,
                                           "tool_calls[].function.arguments must be a JSON string or object");
                    }
                } else {
                    spec.arguments_json = "{}";
                }
                cm.tool_calls.push_back(std::move(spec));
            }
        }
        out_msgs->push_back(std::move(cm));
    }
    if (out_msgs->empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "messages array must not be empty");
    }
    return Status::Ok();
}

// Parse OpenAI `tools[]` declarations into `ChatRenderOptions::tools`.
Status parse_tool_declarations(simdjson::dom::object root, std::vector<ToolDeclaration>* out_tools) {
    // Honor `tool_choice: "none"` by hiding tool declarations (matches OpenAI & vLLM).
    std::string_view tc_str;
    if (root["tool_choice"].get_string().get(tc_str) == simdjson::SUCCESS && tc_str == "none") {
        return Status::Ok();
    }
    simdjson::dom::array arr;
    if (root["tools"].get_array().get(arr) != simdjson::SUCCESS) {
        return Status::Ok();
    }
    for (simdjson::dom::element t_el : arr) {
        simdjson::dom::object t_obj;
        if (t_el.get_object().get(t_obj) != simdjson::SUCCESS) continue;
        ToolDeclaration decl;
        std::string_view sv;
        if (t_obj["type"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
            decl.type = std::string(sv);
        }
        simdjson::dom::object fn_obj = t_obj;
        simdjson::dom::object nested_fn;
        if (t_obj["function"].get_object().get(nested_fn) == simdjson::SUCCESS) {
            fn_obj = nested_fn;
        }
        if (fn_obj["name"].get_string().get(sv) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::InvalidArgument, "tool declaration requires function.name");
        }
        decl.name = std::string(sv);
        if (fn_obj["description"].get_string().get(sv) == simdjson::SUCCESS) {
            decl.description = std::string(sv);
        }
        simdjson::dom::element params_el;
        if (fn_obj["parameters"].get(params_el) == simdjson::SUCCESS &&
            params_el.type() != simdjson::dom::element_type::NULL_VALUE) {
            decl.parameters_json = simdjson::minify(params_el);
        } else {
            decl.parameters_json = "{}";
        }
        out_tools->push_back(std::move(decl));
    }
    return Status::Ok();
}

// Helper for checking string stop sequences on streaming content text.
struct StopSequenceFilter {
    std::vector<std::string> stops;
    size_t                   max_stop_len = 0;
    std::string              holdback;
    bool                     hit = false;

    explicit StopSequenceFilter(std::vector<std::string> s) : stops(std::move(s)) {
        for (const auto& x : stops) {
            max_stop_len = std::max(max_stop_len, x.size());
        }
    }

    bool active() const noexcept { return !stops.empty(); }

    // Process incoming text, returning the safe prefix that can be emitted now.
    std::string push(std::string_view piece) {
        if (stops.empty()) return std::string(piece);
        if (hit) return {};
        holdback.append(piece);

        size_t best_pos = std::string::npos;
        for (const auto& st : stops) {
            size_t p = holdback.find(st);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                best_pos = p;
            }
        }
        if (best_pos != std::string::npos) {
            hit = true;
            std::string emit = holdback.substr(0, best_pos);
            holdback.clear();
            return emit;
        }

        // Keep at most `max_stop_len - 1` trailing bytes that could start a stop match.
        size_t keep = max_stop_len > 1 ? (max_stop_len - 1) : 0;
        if (holdback.size() > keep) {
            size_t emit_len = holdback.size() - keep;
            std::string emit = holdback.substr(0, emit_len);
            holdback.erase(0, emit_len);
            return emit;
        }
        return {};
    }

    std::string flush() {
        std::string out = std::move(holdback);
        holdback.clear();
        return out;
    }
};

} // namespace

OpenAiApiHandler::OpenAiApiHandler(Engine& engine,
                                   const ITokenizer& tokenizer,
                                   ServerLaunchMeta launch_meta)
    : engine_(engine),
      tokenizer_(tokenizer),
      launch_meta_(std::move(launch_meta)),
      created_epoch_(current_unix_seconds()) {}

void OpenAiApiHandler::handle(const HttpRequest& req,
                              SseWriter* writer,
                              HttpResponse* out_resp,
                              bool* handled_via_writer) {
    *handled_via_writer = false;

    if (req.method == "GET") {
        if (req.path == "/health") {
            handle_health(out_resp);
            return;
        }
        if (req.path == "/v1/models" || req.path == "/models") {
            handle_models(out_resp);
            return;
        }
        if (req.path == "/metrics") {
            handle_metrics(out_resp);
            return;
        }
        if (req.path == "/slots") {
            handle_slots(out_resp);
            return;
        }
        if (req.path == "/server_info" || req.path == "/get_server_info") {
            handle_server_info(out_resp);
            return;
        }
        if (req.path == "/props") {
            handle_props(out_resp);
            return;
        }
        if (req.path == "/version") {
            handle_version(out_resp);
            return;
        }
        set_error(out_resp, 404, "not_found_error", "Unknown GET endpoint: " + req.path);
        return;
    }

    if (req.method == "POST") {
        if (req.path == "/v1/chat/completions" || req.path == "/chat/completions") {
            handle_chat_completions(req, writer, out_resp, handled_via_writer);
            return;
        }
        if (req.path == "/v1/completions" || req.path == "/completions") {
            handle_completions(req, writer, out_resp, handled_via_writer);
            return;
        }
        set_error(out_resp, 404, "not_found_error", "Unknown POST endpoint: " + req.path);
        return;
    }

    set_error(out_resp, 405, "invalid_request_error", "Method not allowed: " + req.method);
}

void OpenAiApiHandler::handle_health(HttpResponse* resp) {
    if (engine_.is_ready()) {
        resp->status = 200;
        resp->body = R"({"status":"ok"})";
    } else {
        resp->status = 503;
        resp->body = R"({"status":"loading"})";
    }
}

void OpenAiApiHandler::handle_models(HttpResponse* resp) {
    ServerInfo info = engine_.server_info();
    std::string out;
    out.append("{\"object\":\"list\",\"data\":[{\"id\":");
    detail::append_json_string(info.model_id, &out);
    out.append(",\"object\":\"model\",\"created\":");
    out.append(std::to_string(created_epoch_));
    out.append(",\"owned_by\":\"magneto\",\"root\":");
    detail::append_json_string(info.model_root, &out);
    out.append(",\"max_model_len\":");
    out.append(std::to_string(info.max_model_len));
    out.append(",\"model_arch\":");
    detail::append_json_string(info.model_arch, &out);
    out.append(",\"model_type\":");
    detail::append_json_string(info.model_type, &out);
    out.append("}]}");

    resp->status = 200;
    resp->body = std::move(out);
}

void OpenAiApiHandler::handle_metrics(HttpResponse* resp) {
    PrometheusSnapshot snap = engine_.metrics_snapshot();
    if (snap.model_arch.empty()) {
        // Fall back to the engine's launch metadata so the arch gauge is never blank.
        snap.model_arch = engine_.server_info().model_arch;
    }
    resp->status = 200;
    resp->content_type = "text/plain; version=0.0.4; charset=utf-8";
    resp->body = format_prometheus_metrics(snap);
}

void OpenAiApiHandler::handle_slots(HttpResponse* resp) {
    std::vector<SlotStatus> slots = engine_.slots_status();
    std::string out;
    out.push_back('[');
    for (size_t i = 0; i < slots.size(); ++i) {
        if (i > 0) out.push_back(',');
        const auto& s = slots[i];
        fmt::format_to(
            std::back_inserter(out),
            "{{\"id\":{},\"is_processing\":{},\"n_ctx\":{},\"prompt_tokens\":{},\"cached_tokens\":{},\"decoded_tokens\":{}}}",
            s.id,
            s.is_processing ? "true" : "false",
            s.n_ctx,
            s.prompt_tokens,
            s.cached_tokens,
            s.decoded_tokens);
    }
    out.push_back(']');
    resp->status = 200;
    resp->body = std::move(out);
}

void OpenAiApiHandler::handle_server_info(HttpResponse* resp) {
    ServerInfo info = engine_.server_info();
    const char* env_dflash_mode = std::getenv("MAGNETO_DFLASH_MODE");
    const char* env_dflash_dir  = std::getenv("MAGNETO_DFLASH_DIR");
    const char* env_dflash_k    = std::getenv("MAGNETO_DFLASH_K");
    const char* env_dflash_prec = std::getenv("MAGNETO_DFLASH_PREC");
    const char* env_dflash_tree = std::getenv("MAGNETO_DFLASH_TREE");
    const bool info_has_dflash  = (info.spec_mode == "dflash" ||
                                   info.spec_mode == "dflash2" ||
                                   info.spec_mode == "dflash-tree" ||
                                   info.spec_mode == "dflash2-tree" ||
                                   info.spec_mode == "dflash-chain" ||
                                   info.spec_mode == "dflash2-chain" ||
                                   info.spec_mode == "dflash-tree-cascade" ||
                                   info.spec_mode == "dflash-cascade" ||
                                   !info.dflash_model.empty());
    const bool is_dflash = (env_dflash_mode &&
                            (std::string_view(env_dflash_mode) == "dflash" ||
                             std::string_view(env_dflash_mode) == "dflash2")) ||
                           !launch_meta_.dflash_model.empty() ||
                           info_has_dflash;
    bool dflash_tree_on = false;
    if (is_dflash) {
        if (launch_meta_.dflash_tree >= 0) {
            dflash_tree_on = (launch_meta_.dflash_tree != 0);
        } else if (env_dflash_tree && env_dflash_tree[0] != '\0') {
            std::string_view tv(env_dflash_tree);
            dflash_tree_on = (tv != "0" && tv != "false" && tv != "off" && tv != "no");
        } else if (info.spec_mode == "dflash-chain" || info.spec_mode == "dflash2-chain") {
            dflash_tree_on = false;
        } else {
            dflash_tree_on = true;
        }
    }
    const std::string spec_method = is_dflash ? "dflash" : info.spec_mode;
    const std::string dflash_dir = !launch_meta_.dflash_model.empty()
                                       ? launch_meta_.dflash_model
                                       : (!info.dflash_model.empty()
                                              ? info.dflash_model
                                              : (env_dflash_dir ? std::string(env_dflash_dir) : std::string()));
    const std::string dflash_prec = !info.dflash_prec.empty()
                                        ? info.dflash_prec
                                        : (!launch_meta_.dflash_prec.empty()
                                               ? launch_meta_.dflash_prec
                                               : (env_dflash_prec ? std::string(env_dflash_prec)
                                                                  : std::string("nvfp4")));
    uint32_t eff_spec_k = info.spec_max_k;
    if (launch_meta_.dflash_k > 0) {
        eff_spec_k = launch_meta_.dflash_k;
    } else if (is_dflash && env_dflash_k && env_dflash_k[0] != '\0') {
        eff_spec_k = static_cast<uint32_t>(std::strtoul(env_dflash_k, nullptr, 10));
    }

    std::string out;
    out.append("{\"model\":");
    detail::append_json_string(info.model_id, &out);
    out.append(",\"model_root\":");
    detail::append_json_string(info.model_root, &out);
    out.append(",\"model_arch\":");
    detail::append_json_string(info.model_arch, &out);
    out.append(",\"model_type\":");
    detail::append_json_string(info.model_type, &out);
    out.append(",\"ep_size\":");
    out.append(std::to_string(info.ep_size));
    out.append(",\"tp_size\":");
    out.append(std::to_string(info.tp_size > 0u ? info.tp_size : 1u));
    out.append(",\"dp_size\":");
    out.append(std::to_string(info.dp_size));
    out.append(",\"device_name\":");
    detail::append_json_string(info.device_name, &out);
    out.append(",\"gcn_arch\":");
    detail::append_json_string(info.gcn_arch, &out);
    out.append(",\"device_id\":");
    out.append(std::to_string(info.device_id));
    out.append(",\"hip_graphs_enabled\":");
    out.append(info.hip_graphs_enabled ? "true" : "false");
    out.append(",\"quant\":");
    detail::append_json_string(info.weight_tier.empty() ? launch_meta_.quant : info.weight_tier, &out);
    out.append(",\"draft_tier\":");
    detail::append_json_string(is_dflash ? std::string_view("dflash2") : std::string_view(info.draft_tier), &out);
    out.append(",\"spec_method\":");
    detail::append_json_string(spec_method, &out);
    out.append(",\"spec_k\":");
    out.append(std::to_string(eff_spec_k));
    out.append(",\"spec_cut\":");
    detail::append_json_string(launch_meta_.spec_cut, &out);
    if (!dflash_dir.empty()) {
        out.append(",\"dflash_model\":");
        detail::append_json_string(dflash_dir, &out);
    }
    if (is_dflash) {
        out.append(",\"dflash_prec\":");
        detail::append_json_string(dflash_prec, &out);
    }
    out.append(",\"dflash_tree\":");
    out.append(dflash_tree_on ? "true" : "false");
    out.append(",\"max_model_len\":");
    out.append(std::to_string(info.max_model_len));
    out.append(",\"max_num_seqs\":");
    out.append(std::to_string(info.max_num_seqs));
    out.append(",\"prefill_chunk\":");
    out.append(std::to_string(info.prefill_chunk));
    out.append(",\"busy_chunk\":");
    out.append(std::to_string(info.busy_chunk));
    out.append(",\"ssd_cache_dir\":");
    detail::append_json_string(launch_meta_.ssd_cache_dir, &out);
    out.append(",\"ssd_cache_on\":");
    out.append(info.ssd_cache_on ? "true" : "false");
    out.append(",\"kv_dtype\":");
    detail::append_json_string(info.kv_dtype, &out);
    out.append(",\"git_sha\":");
    detail::append_json_string(info.git_sha, &out);
    out.append(",\"system_fingerprint\":");
    detail::append_json_string(info.system_fingerprint, &out);
    out.append(",\"rocm_toolchain\":");
    detail::append_json_string(launch_meta_.rocm_toolchain, &out);
    out.push_back('}');

    resp->status = 200;
    resp->body = std::move(out);
}

void OpenAiApiHandler::handle_props(HttpResponse* resp) {
    ServerInfo info = engine_.server_info();
    std::string out;
    out.append("{\"default_generation_settings\":{\"n_ctx\":");
    out.append(std::to_string(info.max_model_len));
    out.append("},\"n_ctx\":");
    out.append(std::to_string(info.max_model_len));
    out.append(",\"total_slots\":");
    out.append(std::to_string(info.max_num_seqs));
    out.append(",\"model_path\":");
    detail::append_json_string(info.model_root, &out);
    out.append(",\"model_arch\":");
    detail::append_json_string(info.model_arch, &out);
    out.append(",\"build_info\":");
    detail::append_json_string(launch_meta_.build_info, &out);
    out.append(",\"modalities\":{\"vision\":false,\"audio\":false}}");

    resp->status = 200;
    resp->body = std::move(out);
}

void OpenAiApiHandler::handle_version(HttpResponse* resp) {
    ServerInfo info = engine_.server_info();
    std::string out;
    out.append("{\"version\":\"0.1.0\",\"git_sha\":");
    detail::append_json_string(info.git_sha, &out);
    out.push_back('}');
    resp->status = 200;
    resp->body = std::move(out);
}

struct OpenAiApiHandler::CoalescedSubmitItem {
    GenerationRequest* req       = nullptr;
    TokenCallback*     cb        = nullptr;
    Status             status    = Status::Ok();
    bool               submitted = false;
};

struct OpenAiApiHandler::BurstScopeGuard {
    OpenAiApiHandler* self;
    bool still_tokenizing = true;
    explicit BurstScopeGuard(OpenAiApiHandler* s) noexcept : self(s) {
        const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                Clock::now().time_since_epoch())
                                .count();
        self->last_arrival_ns_.store(now_ns, std::memory_order_release);
        self->active_generations_.fetch_add(1, std::memory_order_acq_rel);
        self->tokenizing_requests_.fetch_add(1, std::memory_order_acq_rel);
        magneto::cache::global_inflight_tokenizing().fetch_add(1u, std::memory_order_acq_rel);
    }
    void finish_tokenizing_and_coalesce() noexcept {
        if (!still_tokenizing) return;
        still_tokenizing = false;
        magneto::cache::global_inflight_tokenizing().fetch_sub(1u, std::memory_order_acq_rel);
        const uint32_t rem = self->tokenizing_requests_.fetch_sub(1, std::memory_order_acq_rel) - 1u;
        if (rem == 0) {
            std::lock_guard<std::mutex> lk(self->admit_mu_);
            self->admit_cv_.notify_all();
        } else if (self->active_generations_.load(std::memory_order_acquire) >= 2u) {
            std::unique_lock<std::mutex> lk(self->admit_mu_);
            self->admit_cv_.wait_for(lk, std::chrono::microseconds(1500), [this]() {
                return self->tokenizing_requests_.load(std::memory_order_acquire) == 0u;
            });
        }
    }
    Status submit_coalesced(GenerationRequest& req, TokenCallback& cb) {
        if (still_tokenizing) {
            still_tokenizing = false;
            magneto::cache::global_inflight_tokenizing().fetch_sub(1u, std::memory_order_acq_rel);
            self->tokenizing_requests_.fetch_sub(1, std::memory_order_acq_rel);
        }
        const auto entry_tp = Clock::now();
        const auto entry_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  entry_tp.time_since_epoch())
                                  .count();
        self->last_arrival_ns_.store(entry_ns, std::memory_order_release);

        // Coalesce ONLY on real in-flight work: a sibling request still parsing/tokenizing on this handler
        // or a burst batch mid-submit. Open socket counts (idle keep-alive `/metrics`, `/slots`, pooled
        // client connections) and requests already decoding NEVER delay a solo request -> c=1 pays
        // exactly 0 ms of coalescing wait.
        auto has_inflight_work = [this]() noexcept {
            return self->tokenizing_requests_.load(std::memory_order_acquire) > 0u ||
                   inflight_burst_submits().load(std::memory_order_acquire) > 0u;
        };

        std::unique_lock<std::mutex> lk(self->admit_mu_);
        if (self->coalesced_queue_.empty() && !has_inflight_work()) {
            lk.unlock();
            return self->engine_.submit(std::move(req), std::move(cb));
        }

        // Concurrent wave path: coalesce requests whose tokenization overlaps and submit the entire wave
        // atomically under `inflight_burst_submits()` so the engine's worker loop never wakes on
        // item 0 before items 1..N-1 are enqueued!
        CoalescedSubmitItem item{&req, &cb, Status::Ok(), false};
        magneto::cache::global_burst_coalesce_waits().fetch_add(1u, std::memory_order_relaxed);
        self->coalesced_queue_.push_back(&item);
        self->admit_cv_.notify_all();

        const auto deadline = entry_tp + std::chrono::microseconds(2800);
        while (!item.submitted) {
            const uint32_t cur_tok = self->tokenizing_requests_.load(std::memory_order_acquire);
            const bool wave_ready = (cur_tok == 0u) || (self->coalesced_queue_.size() >= 16u);
            const bool timed_out  = (Clock::now() >= deadline);

            if (!self->coalesced_queue_.empty() && (wave_ready || timed_out)) {
                std::vector<CoalescedSubmitItem*> batch;
                batch.swap(self->coalesced_queue_);
                lk.unlock();
                {
                    struct InflightSubmitGuard {
                        bool active = false;
                        explicit InflightSubmitGuard(bool en) noexcept : active(en) {
                            if (active) {
                                inflight_burst_submits().fetch_add(1u, std::memory_order_acq_rel);
                            }
                        }
                        ~InflightSubmitGuard() {
                            if (active) {
                                inflight_burst_submits().fetch_sub(1u, std::memory_order_acq_rel);
                            }
                        }
                    } submit_guard(batch.size() >= 2u);
                    for (CoalescedSubmitItem* it : batch) {
                        it->status = self->engine_.submit(std::move(*it->req), std::move(*it->cb));
                    }
                }
                lk.lock();
                for (CoalescedSubmitItem* it : batch) {
                    it->submitted = true;
                }
                self->admit_cv_.notify_all();
                // Loop back to `while (!item.submitted)`: if another thread already claimed our
                // `item` into an earlier batch, we MUST wait until `item.submitted == true`.
                continue;
            }
            self->admit_cv_.wait_for(lk, std::chrono::microseconds(150));
        }
        return item.status;
    }
    ~BurstScopeGuard() {
        if (still_tokenizing) {
            magneto::cache::global_inflight_tokenizing().fetch_sub(1u, std::memory_order_acq_rel);
            if (self->tokenizing_requests_.fetch_sub(1, std::memory_order_acq_rel) == 1u) {
                std::lock_guard<std::mutex> lk(self->admit_mu_);
                self->admit_cv_.notify_all();
            }
        }
        self->active_generations_.fetch_sub(1, std::memory_order_acq_rel);
        std::lock_guard<std::mutex> lk(self->admit_mu_);
        if (!self->coalesced_queue_.empty()) {
            self->admit_cv_.notify_all();
        }
    }
};

void OpenAiApiHandler::handle_chat_completions(const HttpRequest& req,
                                               SseWriter* writer,
                                               HttpResponse* resp,
                                               bool* handled_via_writer) {
    if (!engine_.is_ready()) {
        set_error(resp, 503, "server_error", "Engine is still loading");
        return;
    }

    BurstScopeGuard burst_guard(this);

    thread_local simdjson::dom::parser parser;
    simdjson::padded_string_view padded = make_tls_padded_view(req.body);
    simdjson::dom::element root_el;
    auto perr = parser.parse(padded).get(root_el);
    if (perr) {
        set_error(resp, 400, "invalid_request_error",
                  "Invalid JSON body: " + std::string(simdjson::error_message(perr)));
        return;
    }
    simdjson::dom::object root;
    if (root_el.get_object().get(root) != simdjson::SUCCESS) {
        set_error(resp, 400, "invalid_request_error", "Request body must be a JSON object");
        return;
    }

    ServerInfo info = engine_.server_info();

    ChatRenderOptions render_opts;
    Status st = parse_thinking_options(root, &render_opts);
    if (!st.ok()) {
        set_error(resp, 400, "invalid_request_error", st.message);
        return;
    }
    st = parse_tool_declarations(root, &render_opts.tools);
    if (!st.ok()) {
        set_error(resp, 400, "invalid_request_error", st.message);
        return;
    }

    GenerationRequest gen_req;
    gen_req.request_id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
    gen_req.cancel_flag = writer->cancel_flag();

    std::vector<std::string> stop_strings;
    st = parse_sampling_params(root, info.max_model_len, tokenizer_.vocab_size(),
                               &gen_req.sampling, &stop_strings);
    if (!st.ok()) {
        set_error(resp, 400, "invalid_request_error", st.message);
        return;
    }

    st = parse_response_format(root, tokenizer_, &gen_req.json_schema);
    if (!st.ok()) {
        set_error(resp, 400, "invalid_request_error", st.message);
        return;
    }

    bool stream = false;
    bool include_usage = false;
    simdjson::dom::element el;
    if (root["stream"].get(el) == simdjson::SUCCESS &&
        el.type() == simdjson::dom::element_type::BOOL) {
        stream = el.get_bool().value();
    }
    simdjson::dom::object so;
    if (root["stream_options"].get_object().get(so) == simdjson::SUCCESS) {
        if (so["include_usage"].get(el) == simdjson::SUCCESS &&
            el.type() == simdjson::dom::element_type::BOOL) {
            include_usage = el.get_bool().value();
        }
    }
    gen_req.stream = stream;

    // Render the conversation through the checkpoint's own chat encoder (injection-safe framing,
    // special tokens and generation prompt are the encoder's business, never the server's).
    {
        std::vector<ChatMessage> messages;
        st = parse_chat_messages(root, &messages);
        if (!st.ok()) {
            set_error(resp, 400, "invalid_request_error", st.message);
            return;
        }
        st = tokenizer_.chat().render(messages, render_opts, &gen_req.prompt_tokens);
    }
    if (!st.ok()) {
        set_error(resp, 400, "invalid_request_error", st.message);
        return;
    }
    if (gen_req.prompt_tokens.size() >= info.max_model_len) {
        set_error(resp, 400, "invalid_request_error",
                  fmt::format("Prompt length ({}) exceeds max_model_len ({})",
                              gen_req.prompt_tokens.size(), info.max_model_len));
        return;
    }

    const uint32_t prompt_len = static_cast<uint32_t>(gen_req.prompt_tokens.size());
    std::string cmpl_id;
    cmpl_id.reserve(40);
    cmpl_id.append("chatcmpl-magneto-");
    append_u64_dec(gen_req.request_id, &cmpl_id);
    const int64_t created_ts = current_unix_seconds();
    const std::string model_name = info.model_id;
    const std::string fingerprint = info.system_fingerprint;

    // Pre-build static SSE JSON chunk prefix ONCE per request (eliminates repeated JSON escaping
    // and integer formatting on every streamed token!).
    std::string chunk_prefix;
    if (stream) {
        chunk_prefix.reserve(cmpl_id.size() + model_name.size() + fingerprint.size() + 128u);
        chunk_prefix.append("{\"id\":");
        detail::append_json_string(cmpl_id, &chunk_prefix);
        chunk_prefix.append(",\"object\":\"chat.completion.chunk\",\"created\":");
        append_i64_dec(created_ts, &chunk_prefix);
        chunk_prefix.append(",\"model\":");
        detail::append_json_string(model_name, &chunk_prefix);
        chunk_prefix.append(",\"system_fingerprint\":");
        detail::append_json_string(fingerprint, &chunk_prefix);
    }

    struct SharedState {
        std::mutex              mu;
        std::condition_variable cv;
        std::vector<int32_t>    pending_tokens;
        bool                    engine_finished = false;
        bool                    done = false;
        bool                    role_emitted = false;
        bool                    first_token_seen = false;
        bool                    had_tool_calls = false;
        uint32_t                tool_call_index = 0;
        uint32_t                tokens_seen = 0;
        uint32_t                reasoning_tokens = 0;
        FinishReason            finish_reason = FinishReason::None;
        RequestMetrics          final_metrics;
        std::string             error_message;

        // Non-streaming accumulators
        std::string               acc_content;
        std::string               acc_reasoning;
        std::vector<ToolCallSpec> acc_tool_calls;

        Clock::time_point t_start;
        Clock::time_point t_first_tok;
        Clock::time_point t_end;

        std::unique_ptr<StreamDeltaParser> stream_parser;
        StopSequenceFilter                 stop_filter;

        SharedState(const ITokenizer& tok, const ChatRenderOptions& opts, std::vector<std::string> stops)
            : t_start(Clock::now()),
              t_first_tok(t_start),
              t_end(t_start),
              stream_parser(tok.chat().make_stream_parser_for(opts)),
              stop_filter(std::move(stops)) {
            pending_tokens.reserve(64);
        }
    };

    auto state = std::make_shared<SharedState>(tokenizer_, render_opts, std::move(stop_strings));
    if (!state->stream_parser) {
        set_error(resp, 500, "server_error", "chat encoder returned no stream parser");
        return;
    }

    // Reusable per-stream JSON payload scratch buffer (zero per-token heap allocations!).
    std::string payload_buf;
    if (stream) payload_buf.reserve(chunk_prefix.size() + 256u);

    auto append_sse_text_delta = [&state, &chunk_prefix, &payload_buf](DeltaChannel ch,
                                                                       std::string_view text,
                                                                       std::string* out_wire) {
        if (text.empty()) return;
        payload_buf.clear();
        payload_buf.append(chunk_prefix);
        if (!state->role_emitted) {
            state->role_emitted = true;
            if (ch == DeltaChannel::Reasoning) {
                payload_buf.append(",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":");
            } else {
                payload_buf.append(",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":");
            }
        } else if (ch == DeltaChannel::Reasoning) {
            payload_buf.append(",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":");
        } else {
            payload_buf.append(",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
        }
        detail::append_json_string(text, &payload_buf);
        payload_buf.append("},\"finish_reason\":null}]}");
        SseWriter::append_sse_chunk(payload_buf, out_wire);
    };

    auto append_sse_tool_delta = [&state, &chunk_prefix, &payload_buf](const ParsedStreamDelta& d,
                                                                       std::string* out_wire) {
        const ToolCallSpec& tc = d.tool_call;
        payload_buf.clear();
        payload_buf.append(chunk_prefix);
        payload_buf.append(",\"choices\":[{\"index\":0,\"delta\":{");
        if (!state->role_emitted) {
            payload_buf.append("\"role\":\"assistant\",");
            state->role_emitted = true;
        }
        payload_buf.append("\"tool_calls\":[{\"index\":");
        append_u64_dec(state->tool_call_index++, &payload_buf);
        payload_buf.append(",\"id\":");
        detail::append_json_string(tc.id, &payload_buf);
        payload_buf.append(",\"type\":\"function\",\"function\":{\"name\":");
        detail::append_json_string(tc.name, &payload_buf);
        payload_buf.append(",\"arguments\":");
        detail::append_json_string(tc.arguments_json, &payload_buf);
        payload_buf.append("}}]},\"finish_reason\":null}]}");
        SseWriter::append_sse_chunk(payload_buf, out_wire);
    };

    auto cancel_flag = gen_req.cancel_flag;

    // Ultra-lightweight (<300 ns) Engine callback: queues raw token IDs and wakes the dedicated
    // HTTP connection thread so JSON serialization and socket send() syscalls NEVER block the GPU!
    TokenCallback cb = [state](const TokenStreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lock(state->mu);
            if (state->engine_finished) return;
            auto now = Clock::now();
            if (!ev.token_ids.empty()) {
                if (!state->first_token_seen) {
                    state->first_token_seen = true;
                    state->t_first_tok = now;
                }
                state->pending_tokens.insert(state->pending_tokens.end(),
                                             ev.token_ids.begin(), ev.token_ids.end());
            }
            if (ev.finish_reason != FinishReason::None) {
                state->t_end = now;
                state->finish_reason = ev.finish_reason;
                state->final_metrics = ev.metrics;
                state->error_message = ev.error_message;
                state->engine_finished = true;
            }
        }
        state->cv.notify_one();
    };

    Status submit_st = burst_guard.submit_coalesced(gen_req, cb);
    if (!submit_st.ok()) {
        set_error(resp, status_to_http(submit_st.code), "server_error", submit_st.message);
        return;
    }

    if (stream) {
        // Flush HTTP 200 SSE headers on the HTTP thread immediately after submit succeeds so token 1 has zero header tax.
        writer->begin_sse();
        *handled_via_writer = true;
    }

    // Dedicated HTTP thread loop: drains token batches, runs the arch stream parser + StopSequenceFilter,
    // and flushes coalesced SSE chunks in a single send() syscall per wakeup overlapped with GPU execution.
    std::vector<int32_t> batch_tokens;
    batch_tokens.reserve(64);
    std::vector<ParsedStreamDelta> deltas;
    deltas.reserve(64);
    std::string wire_batch;
    if (stream) wire_batch.reserve(1024);
    std::string cur_buf;
    cur_buf.reserve(256);

    while (true) {
        bool is_finished = false;
        {
            std::unique_lock<std::mutex> lock(state->mu);
            while (state->pending_tokens.empty() && !state->engine_finished) {
                state->cv.wait_for(lock, std::chrono::milliseconds(25), [&]() {
                    return !state->pending_tokens.empty() || state->engine_finished;
                });
                if (state->pending_tokens.empty() && !state->engine_finished) {
                    writer->check_peer_disconnected();
                }
            }
            batch_tokens.swap(state->pending_tokens);
            is_finished = state->engine_finished && state->pending_tokens.empty();
        }

        wire_batch.clear();
        deltas.clear();
        for (int32_t tid : batch_tokens) {
            state->tokens_seen++;
            state->stream_parser->feed(tid, &deltas);
        }
        batch_tokens.clear();
        if (is_finished) {
            state->stream_parser->flush(&deltas);
        }

        auto flush_coalesced = [&](DeltaChannel ch, std::string* buf) {
            if (buf->empty()) return;
            if (ch == DeltaChannel::Content && state->stop_filter.active()) {
                std::string filtered = state->stop_filter.push(*buf);
                buf->clear();
                if (!filtered.empty()) {
                    if (stream) append_sse_text_delta(DeltaChannel::Content, filtered, &wire_batch);
                    else state->acc_content.append(filtered);
                }
                if (state->stop_filter.hit && cancel_flag) {
                    cancel_flag->store(true, std::memory_order_release);
                }
                return;
            }
            if (stream) {
                append_sse_text_delta(ch, *buf, &wire_batch);
            } else {
                if (ch == DeltaChannel::Reasoning) state->acc_reasoning.append(*buf);
                else state->acc_content.append(*buf);
            }
            buf->clear();
        };

        DeltaChannel cur_ch = DeltaChannel::None;
        cur_buf.clear();
        for (const auto& d : deltas) {
            if (d.is_reasoning_token) {
                state->reasoning_tokens++;
            }
            if (d.channel == DeltaChannel::None) continue;
            if (d.channel == DeltaChannel::ToolCall) {
                flush_coalesced(cur_ch, &cur_buf);
                cur_ch = DeltaChannel::None;
                state->had_tool_calls = true;
                if (stream) {
                    append_sse_tool_delta(d, &wire_batch);
                } else {
                    state->acc_tool_calls.push_back(d.tool_call);
                }
            } else {
                if (d.channel != cur_ch) {
                    flush_coalesced(cur_ch, &cur_buf);
                    cur_ch = d.channel;
                }
                cur_buf.append(d.text);
            }
        }
        flush_coalesced(cur_ch, &cur_buf);

        if (is_finished) {
            if (state->stop_filter.active() && !state->stop_filter.hit) {
                std::string rem = state->stop_filter.flush();
                if (!rem.empty()) {
                    if (stream) append_sse_text_delta(DeltaChannel::Content, rem, &wire_batch);
                    else state->acc_content.append(rem);
                }
            }
            if (state->stop_filter.hit) {
                state->finish_reason = FinishReason::Stop;
            }

            if (stream) {
                if (state->finish_reason == FinishReason::Error && !state->error_message.empty()) {
                    payload_buf.clear();
                    payload_buf.append("{\"error\":{\"message\":");
                    detail::append_json_string(state->error_message, &payload_buf);
                    payload_buf.append(",\"type\":\"server_error\"}}");
                    SseWriter::append_sse_chunk(payload_buf, &wire_batch);
                } else {
                    payload_buf.clear();
                    payload_buf.append(chunk_prefix);
                    payload_buf.append(",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
                    detail::append_json_string(
                        finish_reason_str(state->finish_reason, state->had_tool_calls), &payload_buf);
                    payload_buf.append("}]}");
                    SseWriter::append_sse_chunk(payload_buf, &wire_batch);

                    if (include_usage) {
                        const uint32_t pt = state->final_metrics.prompt_tokens > 0
                                                ? state->final_metrics.prompt_tokens
                                                : prompt_len;
                        const uint32_t ct = state->final_metrics.completion_tokens > 0
                                                ? state->final_metrics.completion_tokens
                                                : state->tokens_seen;
                        const uint32_t rt = std::max(state->reasoning_tokens,
                                                     state->final_metrics.reasoning_tokens);
                        const double p_ms = state->final_metrics.prompt_ms > 0.0
                                                ? state->final_metrics.prompt_ms
                                                : (state->first_token_seen
                                                       ? elapsed_ms(state->t_start, state->t_first_tok)
                                                       : elapsed_ms(state->t_start, state->t_end));
                        const double d_ms = state->final_metrics.decode_ms > 0.0
                                                ? state->final_metrics.decode_ms
                                                : (state->first_token_seen
                                                       ? elapsed_ms(state->t_first_tok, state->t_end)
                                                       : 0.0);

                        payload_buf.clear();
                        payload_buf.append(chunk_prefix);
                        payload_buf.append(",\"choices\":[]");
                        append_usage_and_timings_fields(&payload_buf, pt,
                                                        state->final_metrics.cached_tokens,
                                                        ct, rt, p_ms, d_ms);
                        payload_buf.push_back('}');
                        SseWriter::append_sse_chunk(payload_buf, &wire_batch);
                    }
                }
                SseWriter::append_done_chunk(&wire_batch);
                writer->write_raw_chunks(wire_batch, /*marks_finished=*/true);
            }
            state->done = true;
            break;
        } else if (stream && !wire_batch.empty()) {
            writer->write_raw_chunks(wire_batch, /*marks_finished=*/false);
        }
    }

    if (stream) {
        return;
    }

    if (state->finish_reason == FinishReason::Error && !state->error_message.empty()) {
        set_error(resp, 500, "server_error", state->error_message);
        return;
    }

    // Build non-streaming `chat.completion` JSON response.
    const uint32_t pt = state->final_metrics.prompt_tokens > 0
                            ? state->final_metrics.prompt_tokens
                            : prompt_len;
    const uint32_t ct = state->final_metrics.completion_tokens > 0
                            ? state->final_metrics.completion_tokens
                            : state->tokens_seen;
    const uint32_t rt = std::max(state->reasoning_tokens, state->final_metrics.reasoning_tokens);
    const double p_ms = state->final_metrics.prompt_ms > 0.0
                            ? state->final_metrics.prompt_ms
                            : (state->first_token_seen
                                   ? elapsed_ms(state->t_start, state->t_first_tok)
                                   : elapsed_ms(state->t_start, state->t_end));
    const double d_ms = state->final_metrics.decode_ms > 0.0
                            ? state->final_metrics.decode_ms
                            : (state->first_token_seen
                                   ? elapsed_ms(state->t_first_tok, state->t_end)
                                   : 0.0);

    std::string out;
    out.reserve(state->acc_content.size() + state->acc_reasoning.size() + 512);
    out.append("{\"id\":");
    detail::append_json_string(cmpl_id, &out);
    out.append(",\"object\":\"chat.completion\",\"created\":");
    out.append(std::to_string(created_ts));
    out.append(",\"model\":");
    detail::append_json_string(model_name, &out);
    out.append(",\"system_fingerprint\":");
    detail::append_json_string(fingerprint, &out);
    out.append(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if (state->acc_content.empty() && !state->acc_tool_calls.empty()) {
        out.append("null");
    } else {
        detail::append_json_string(state->acc_content, &out);
    }
    if (!state->acc_reasoning.empty()) {
        out.append(",\"reasoning_content\":");
        detail::append_json_string(state->acc_reasoning, &out);
    }
    if (!state->acc_tool_calls.empty()) {
        out.append(",\"tool_calls\":[");
        for (size_t i = 0; i < state->acc_tool_calls.size(); ++i) {
            if (i > 0) out.push_back(',');
            const auto& tc = state->acc_tool_calls[i];
            out.append("{\"id\":");
            detail::append_json_string(tc.id, &out);
            out.append(",\"type\":\"function\",\"function\":{\"name\":");
            detail::append_json_string(tc.name, &out);
            out.append(",\"arguments\":");
            detail::append_json_string(tc.arguments_json, &out);
            out.append("}}");
        }
        out.push_back(']');
    }
    out.append("},\"finish_reason\":");
    detail::append_json_string(finish_reason_str(state->finish_reason, state->had_tool_calls), &out);
    out.append("}]");
    append_usage_and_timings_fields(&out, pt, state->final_metrics.cached_tokens, ct, rt, p_ms, d_ms);
    out.push_back('}');

    resp->status = 200;
    resp->body = std::move(out);
}

void OpenAiApiHandler::handle_completions(const HttpRequest& req,
                                          SseWriter* writer,
                                          HttpResponse* resp,
                                          bool* handled_via_writer) {
    if (!engine_.is_ready()) {
        set_error(resp, 503, "server_error", "Engine is still loading");
        return;
    }

    BurstScopeGuard burst_guard(this);

    thread_local simdjson::dom::parser parser;
    simdjson::padded_string_view padded = make_tls_padded_view(req.body);
    simdjson::dom::element root_el;
    auto perr = parser.parse(padded).get(root_el);
    if (perr) {
        set_error(resp, 400, "invalid_request_error",
                  "Invalid JSON body: " + std::string(simdjson::error_message(perr)));
        return;
    }
    simdjson::dom::object root;
    if (root_el.get_object().get(root) != simdjson::SUCCESS) {
        set_error(resp, 400, "invalid_request_error", "Request body must be a JSON object");
        return;
    }

    ServerInfo info = engine_.server_info();
    const uint32_t vocab = tokenizer_.vocab_size();

    // Parse `prompt`: supports raw token-id `list[int]` (mandatory for `localeval accuracy`),
    // `list[list[int]]`, `str`, or `list[str]`.
    simdjson::dom::element prompt_el;
    if (root["prompt"].get(prompt_el) != simdjson::SUCCESS) {
        set_error(resp, 400, "invalid_request_error", "prompt is required");
        return;
    }

    std::vector<int32_t> prompt_tokens;
    if (prompt_el.type() == simdjson::dom::element_type::STRING) {
        Status enc = tokenizer_.encode(prompt_el.get_string().value(),
                                       /*allow_special=*/true, &prompt_tokens);
        if (!enc.ok()) {
            set_error(resp, 400, "invalid_request_error", enc.message);
            return;
        }
    } else if (prompt_el.type() == simdjson::dom::element_type::ARRAY) {
        simdjson::dom::array arr = prompt_el.get_array().value();
        if (arr.size() == 0) {
            set_error(resp, 400, "invalid_request_error", "prompt array must not be empty");
            return;
        }
        simdjson::dom::element first = arr.at(0);
        if (first.type() == simdjson::dom::element_type::INT64 ||
            first.type() == simdjson::dom::element_type::UINT64) {
            prompt_tokens.reserve(arr.size());
            for (simdjson::dom::element item : arr) {
                int64_t tid = 0;
                if (item.get_int64().get(tid) != simdjson::SUCCESS || tid < 0 ||
                    static_cast<uint64_t>(tid) >= vocab) {
                    set_error(resp, 400, "invalid_request_error",
                              "prompt token ID out of valid vocabulary range");
                    return;
                }
                prompt_tokens.push_back(static_cast<int32_t>(tid));
            }
        } else if (first.type() == simdjson::dom::element_type::STRING) {
            Status enc = tokenizer_.encode(first.get_string().value(),
                                           /*allow_special=*/true, &prompt_tokens);
            if (!enc.ok()) {
                set_error(resp, 400, "invalid_request_error", enc.message);
                return;
            }
        } else if (first.type() == simdjson::dom::element_type::ARRAY) {
            simdjson::dom::array inner = first.get_array().value();
            prompt_tokens.reserve(inner.size());
            for (simdjson::dom::element item : inner) {
                int64_t tid = 0;
                if (item.get_int64().get(tid) != simdjson::SUCCESS || tid < 0 ||
                    static_cast<uint64_t>(tid) >= vocab) {
                    set_error(resp, 400, "invalid_request_error",
                              "prompt token ID out of valid vocabulary range");
                    return;
                }
                prompt_tokens.push_back(static_cast<int32_t>(tid));
            }
        } else {
            set_error(resp, 400, "invalid_request_error", "Unsupported prompt array element type");
            return;
        }
    } else {
        set_error(resp, 400, "invalid_request_error", "prompt must be a string or array");
        return;
    }

    if (prompt_tokens.empty()) {
        set_error(resp, 400, "invalid_request_error", "prompt tokenized to 0 tokens");
        return;
    }
    if (prompt_tokens.size() > info.max_model_len) {
        set_error(resp, 400, "invalid_request_error",
                  fmt::format("Prompt length ({}) exceeds max_model_len ({})",
                              prompt_tokens.size(), info.max_model_len));
        return;
    }

    SamplingParams sampling;
    std::vector<std::string> stop_strings;
    Status st = parse_sampling_params(root, info.max_model_len, vocab, &sampling, &stop_strings);
    if (!st.ok()) {
        set_error(resp, 400, "invalid_request_error", st.message);
        return;
    }

    // Check `prompt_logprobs` (integer K or boolean true -> 20).
    uint32_t prompt_logprobs_k = 0;
    simdjson::dom::element plp_el;
    if (root["prompt_logprobs"].get(plp_el) == simdjson::SUCCESS &&
        plp_el.type() != simdjson::dom::element_type::NULL_VALUE) {
        uint64_t kv = 0;
        bool bv = false;
        if (get_int_nonneg(plp_el, &kv)) {
            prompt_logprobs_k = static_cast<uint32_t>(std::min<uint64_t>(kv, 1000u));
        } else if (plp_el.get_bool().get(bv) == simdjson::SUCCESS && bv) {
            prompt_logprobs_k = 20u;
        } else {
            set_error(resp, 400, "invalid_request_error",
                      "prompt_logprobs must be a non-negative integer or boolean");
            return;
        }
    }

    const uint64_t req_id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
    const std::string cmpl_id = fmt::format("cmpl-magneto-{}", req_id);
    const int64_t created_ts = current_unix_seconds();

    // Teacher-forced prompt_logprobs path (`localeval accuracy` KL21 gate).
    if (prompt_logprobs_k > 0) {
        burst_guard.finish_tokenizing_and_coalesce();
        PromptLogprobsResult plp;
        auto t0 = Clock::now();
        Status eval_st = engine_.eval_prompt_logprobs(prompt_tokens, prompt_logprobs_k, &plp);
        auto t1 = Clock::now();
        if (!eval_st.ok()) {
            set_error(resp, status_to_http(eval_st.code), "server_error", eval_st.message);
            return;
        }
        if (plp.prompt_token_ids.empty()) {
            plp.prompt_token_ids = prompt_tokens;
        }

        const double eval_ms = plp.eval_ms > 0.0 ? plp.eval_ms : elapsed_ms(t0, t1);

        std::string out;
        out.reserve(plp.rows.size() * prompt_logprobs_k * 64u + plp.prompt_token_ids.size() * 7u + 512u);
        out.append("{\"id\":");
        detail::append_json_string(cmpl_id, &out);
        out.append(",\"object\":\"text_completion\",\"created\":");
        append_i64_dec(created_ts, &out);
        out.append(",\"model\":");
        detail::append_json_string(info.model_id, &out);
        out.append(",\"system_fingerprint\":");
        detail::append_json_string(info.system_fingerprint, &out);
        out.append(",\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":");
        detail::append_json_string(sampling.max_tokens == 0 ? "stop" : "length", &out);

        // `prompt_token_ids` echoed verbatim for alignment verification.
        out.append(",\"prompt_token_ids\":[");
        for (size_t i = 0; i < plp.prompt_token_ids.size(); ++i) {
            if (i > 0) out.push_back(',');
            append_i64_dec(plp.prompt_token_ids[i], &out);
        }
        out.append("],\"prompt_logprobs\":[");

        // Index 0 is `null`; index j >= 1 maps stringified token_id -> {logprob, rank, decoded_token}.
        // `append_json_string` already replaces invalid UTF-8 with U+FFFD.
        for (size_t j = 0; j < plp.rows.size(); ++j) {
            if (j > 0) out.push_back(',');
            const auto& row = plp.rows[j];
            if (j == 0 || row.empty()) {
                out.append("null", 4);
                continue;
            }
            out.push_back('{');
            for (size_t k = 0; k < row.size(); ++k) {
                if (k > 0) out.push_back(',');
                const auto& entry = row[k];
                const double lp = std::isfinite(entry.logprob) ? static_cast<double>(entry.logprob) : -1e9;
                const std::string piece = tokenizer_.token_piece(entry.token_id);
                out.push_back('"');
                append_i64_dec(entry.token_id, &out);
                out.append("\":{\"logprob\":", 13);
                append_logprob_f64(lp, &out);
                out.append(",\"rank\":", 8);
                append_i64_dec(entry.rank, &out);
                out.append(",\"decoded_token\":", 17);
                detail::append_json_string(piece, &out);
                out.push_back('}');
            }
            out.push_back('}');
        }
        out.append("]}]");
        append_usage_and_timings_fields(&out,
                                        static_cast<uint32_t>(plp.prompt_token_ids.size()),
                                        0u, 0u, 0u, eval_ms, 0.0);
        out.push_back('}');

        resp->status = 200;
        resp->body = std::move(out);
        return;
    }

    // Standard `/v1/completions` generation path (streaming or non-streaming).
    bool stream = false;
    bool include_usage = false;
    simdjson::dom::element el;
    if (root["stream"].get(el) == simdjson::SUCCESS &&
        el.type() == simdjson::dom::element_type::BOOL) {
        stream = el.get_bool().value();
    }
    simdjson::dom::object so;
    if (root["stream_options"].get_object().get(so) == simdjson::SUCCESS) {
        if (so["include_usage"].get(el) == simdjson::SUCCESS &&
            el.type() == simdjson::dom::element_type::BOOL) {
            include_usage = el.get_bool().value();
        }
    }

    GenerationRequest gen_req;
    gen_req.request_id = req_id;
    gen_req.prompt_tokens = std::move(prompt_tokens);
    gen_req.sampling = std::move(sampling);
    gen_req.stream = stream;
    gen_req.cancel_flag = writer->cancel_flag();

    const uint32_t prompt_len = static_cast<uint32_t>(gen_req.prompt_tokens.size());

    struct CmplState {
        std::mutex              mu;
        std::condition_variable cv;
        std::vector<int32_t>    pending_tokens;
        bool                    engine_finished = false;
        bool                    done = false;
        bool                    first_token_seen = false;
        uint32_t                tokens_seen = 0;
        FinishReason            finish_reason = FinishReason::None;
        RequestMetrics          final_metrics;
        std::string             error_message;
        std::string             acc_text;
        StopSequenceFilter      stop_filter;
        Clock::time_point       t_start;
        Clock::time_point       t_first_tok;
        Clock::time_point       t_end;

        explicit CmplState(std::vector<std::string> stops)
            : stop_filter(std::move(stops)),
              t_start(Clock::now()),
              t_first_tok(t_start),
              t_end(t_start) {
            pending_tokens.reserve(64);
        }
    };

    auto state = std::make_shared<CmplState>(std::move(stop_strings));
    auto cancel_flag = gen_req.cancel_flag;

    TokenCallback cb = [state](const TokenStreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lock(state->mu);
            if (state->engine_finished) return;
            auto now = Clock::now();
            if (!ev.token_ids.empty()) {
                if (!state->first_token_seen) {
                    state->first_token_seen = true;
                    state->t_first_tok = now;
                }
                state->pending_tokens.insert(state->pending_tokens.end(),
                                             ev.token_ids.begin(), ev.token_ids.end());
            }
            if (ev.finish_reason != FinishReason::None) {
                state->t_end = now;
                state->finish_reason = ev.finish_reason;
                state->final_metrics = ev.metrics;
                state->error_message = ev.error_message;
                state->engine_finished = true;
            }
        }
        state->cv.notify_one();
    };

    Status submit_st = burst_guard.submit_coalesced(gen_req, cb);
    if (!submit_st.ok()) {
        set_error(resp, status_to_http(submit_st.code), "server_error", submit_st.message);
        return;
    }

    if (stream) {
        writer->begin_sse();
        *handled_via_writer = true;
    }

    std::vector<int32_t> batch_tokens;
    batch_tokens.reserve(64);
    std::string wire_batch;
    std::string cmpl_chunk_prefix;
    std::string cmpl_payload_buf;
    if (stream) {
        wire_batch.reserve(1024);
        cmpl_chunk_prefix.reserve(cmpl_id.size() + info.model_id.size() + info.system_fingerprint.size() + 128u);
        cmpl_chunk_prefix.append("{\"id\":");
        detail::append_json_string(cmpl_id, &cmpl_chunk_prefix);
        cmpl_chunk_prefix.append(",\"object\":\"text_completion\",\"created\":");
        append_i64_dec(created_ts, &cmpl_chunk_prefix);
        cmpl_chunk_prefix.append(",\"model\":");
        detail::append_json_string(info.model_id, &cmpl_chunk_prefix);
        cmpl_chunk_prefix.append(",\"system_fingerprint\":");
        detail::append_json_string(info.system_fingerprint, &cmpl_chunk_prefix);
        cmpl_payload_buf.reserve(cmpl_chunk_prefix.size() + 256u);
    }

    while (true) {
        bool is_finished = false;
        {
            std::unique_lock<std::mutex> lock(state->mu);
            while (state->pending_tokens.empty() && !state->engine_finished) {
                state->cv.wait_for(lock, std::chrono::milliseconds(25), [&]() {
                    return !state->pending_tokens.empty() || state->engine_finished;
                });
                if (state->pending_tokens.empty() && !state->engine_finished) {
                    writer->check_peer_disconnected();
                }
            }
            batch_tokens.swap(state->pending_tokens);
            is_finished = state->engine_finished && state->pending_tokens.empty();
        }

        wire_batch.clear();
        std::string piece;
        if (!batch_tokens.empty()) {
            state->tokens_seen += static_cast<uint32_t>(batch_tokens.size());
            piece = detail::sanitize_utf8(
                tokenizer_.decode(std::span<const int32_t>(batch_tokens.data(), batch_tokens.size()),
                                  /*skip_special=*/true));
            batch_tokens.clear();
        }

        if (!piece.empty()) {
            std::string emit = state->stop_filter.active() ? state->stop_filter.push(piece) : piece;
            if (state->stop_filter.hit && cancel_flag) {
                cancel_flag->store(true, std::memory_order_release);
            }
            if (!emit.empty()) {
                if (stream) {
                    cmpl_payload_buf.clear();
                    cmpl_payload_buf.append(cmpl_chunk_prefix);
                    cmpl_payload_buf.append(",\"choices\":[{\"index\":0,\"text\":");
                    detail::append_json_string(emit, &cmpl_payload_buf);
                    cmpl_payload_buf.append(",\"logprobs\":null,\"finish_reason\":null}]}");
                    SseWriter::append_sse_chunk(cmpl_payload_buf, &wire_batch);
                } else {
                    state->acc_text.append(emit);
                }
            }
        }

        if (is_finished) {
            if (state->stop_filter.active() && !state->stop_filter.hit) {
                std::string rem = state->stop_filter.flush();
                if (!rem.empty()) {
                    if (stream) {
                        cmpl_payload_buf.clear();
                        cmpl_payload_buf.append(cmpl_chunk_prefix);
                        cmpl_payload_buf.append(",\"choices\":[{\"index\":0,\"text\":");
                        detail::append_json_string(rem, &cmpl_payload_buf);
                        cmpl_payload_buf.append(",\"logprobs\":null,\"finish_reason\":null}]}");
                        SseWriter::append_sse_chunk(cmpl_payload_buf, &wire_batch);
                    } else {
                        state->acc_text.append(rem);
                    }
                }
            }
            if (state->stop_filter.hit) {
                state->finish_reason = FinishReason::Stop;
            }

            if (stream) {
                cmpl_payload_buf.clear();
                cmpl_payload_buf.append(cmpl_chunk_prefix);
                cmpl_payload_buf.append(",\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":");
                detail::append_json_string(finish_reason_str(state->finish_reason, false), &cmpl_payload_buf);
                cmpl_payload_buf.append("}]");
                if (include_usage) {
                    const uint32_t pt = state->final_metrics.prompt_tokens > 0
                                            ? state->final_metrics.prompt_tokens
                                            : prompt_len;
                    const uint32_t ct = state->final_metrics.completion_tokens > 0
                                            ? state->final_metrics.completion_tokens
                                            : state->tokens_seen;
                    const double p_ms = state->final_metrics.prompt_ms > 0.0
                                            ? state->final_metrics.prompt_ms
                                            : elapsed_ms(state->t_start, state->t_first_tok);
                    const double d_ms = state->final_metrics.decode_ms > 0.0
                                            ? state->final_metrics.decode_ms
                                            : elapsed_ms(state->t_first_tok, state->t_end);
                    append_usage_and_timings_fields(&cmpl_payload_buf, pt, state->final_metrics.cached_tokens,
                                                    ct, 0u, p_ms, d_ms);
                }
                cmpl_payload_buf.push_back('}');
                SseWriter::append_sse_chunk(cmpl_payload_buf, &wire_batch);
                SseWriter::append_done_chunk(&wire_batch);
                writer->write_raw_chunks(wire_batch, /*marks_finished=*/true);
            }
            state->done = true;
            break;
        } else if (stream && !wire_batch.empty()) {
            writer->write_raw_chunks(wire_batch, /*marks_finished=*/false);
        }
    }

    if (stream) return;

    const uint32_t pt = state->final_metrics.prompt_tokens > 0
                            ? state->final_metrics.prompt_tokens
                            : prompt_len;
    const uint32_t ct = state->final_metrics.completion_tokens > 0
                            ? state->final_metrics.completion_tokens
                            : state->tokens_seen;
    const double p_ms = state->final_metrics.prompt_ms > 0.0
                            ? state->final_metrics.prompt_ms
                            : elapsed_ms(state->t_start, state->t_first_tok);
    const double d_ms = state->final_metrics.decode_ms > 0.0
                            ? state->final_metrics.decode_ms
                            : elapsed_ms(state->t_first_tok, state->t_end);

    std::string out;
    out.append("{\"id\":");
    detail::append_json_string(cmpl_id, &out);
    out.append(",\"object\":\"text_completion\",\"created\":");
    out.append(std::to_string(created_ts));
    out.append(",\"model\":");
    detail::append_json_string(info.model_id, &out);
    out.append(",\"system_fingerprint\":");
    detail::append_json_string(info.system_fingerprint, &out);
    out.append(",\"choices\":[{\"index\":0,\"text\":");
    detail::append_json_string(state->acc_text, &out);
    out.append(",\"logprobs\":null,\"finish_reason\":");
    detail::append_json_string(finish_reason_str(state->finish_reason, false), &out);
    out.append("}]");
    append_usage_and_timings_fields(&out, pt, state->final_metrics.cached_tokens, ct, 0u, p_ms, d_ms);
    out.push_back('}');

    resp->status = 200;
    resp->body = std::move(out);
}

} // namespace magneto::server
