// core/server/tests/test_server_wave6.cpp — server-bridge contract for the armature Wave 6 features through
// `magneto::server::OpenAiApiHandler`: thinking_budget forwarding, `reasoning_tokens` usage, `/metrics?format=json`,
// incremental chat encoding (bit-exact) and TCP client-disconnect cancellation.

#include "magneto/engine.hpp"
#include "magneto/tokenizer.hpp"
#include "../server_internal.hpp"
#include "../../tokenizer/tokenizer_internal.hpp"

#include <simdjson.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

// Synthetic inkling2 tiktoken vocabulary: 256 byte tokens plus the specials.
std::unique_ptr<magneto::Tokenizer> make_tokenizer(const std::filesystem::path& dir) {
    auto b64 = [](const std::string& raw) {
        static constexpr char tab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string           out;
        for (size_t i = 0; i < raw.size(); i += 3) {
            const size_t n = std::min<size_t>(3, raw.size() - i);
            uint32_t     v = 0;
            for (size_t j = 0; j < 3; ++j) v = (v << 8) | (j < n ? uint8_t(raw[i + j]) : 0u);
            for (size_t j = 0; j < 4; ++j) out.push_back(j <= n ? tab[(v >> (18 - 6 * j)) & 63u] : '=');
        }
        return out;
    };
    auto special = [](int id) -> std::string {
        switch (id) {
            case 199999: return "<|endoftext|>";
            case 200000: return "<|message_user|>";
            case 200001: return "<|message_model|>";
            case 200002: return "<|message_system|>";
            case 200003: return "<|message_tool|>";
            case 200004: return "<|content_text|>";
            case 200005: return "<|content_image|>";
            case 200006: return "<|content_model_end_sampling|>";
            case 200008: return "<|content_thinking|>";
            case 200010: return "<|end_message|>";
            case 200022: return "<|content_tool_error|>";
            case 200024: return "<|content_xml|>";
            case 200028: return "<|begin_of_text|>";
            case 200049: return "<|content_invoke_tool_json|>";
            case 200057: return "<|content_invoke_tool_text|>";
            default: return "<|unused_" + std::to_string(id) + "|>";
        }
    };
    std::filesystem::create_directories(dir / "tiktoken");
    {
        std::ofstream model(dir / "tiktoken" / "tokenizer.model");
        for (int b = 0; b < 256; ++b) model << b64(std::string(1, char(b))) << ' ' << b << '\n';
        std::ofstream cfg(dir / "tokenizer_config.json");
        cfg << "{\"eos_token\":\"<|content_model_end_sampling|>\",\"pad_token\":\"<|endoftext|>\","
               "\"added_tokens_decoder\":{";
        for (int id = 199998; id < 200058; ++id) {
            model << b64(special(id)) << ' ' << id << '\n';
            cfg << (id > 199998 ? "," : "") << '"' << id << "\":{\"content\":\"" << special(id)
                << "\",\"special\":true}";
        }
        cfg << "}}\n";
    }
    std::unique_ptr<magneto::Tokenizer> tok;
    CHECK(magneto::Tokenizer::load(dir.string(), &tok).ok());
    return tok;
}

// Records the last request. Emits "hi" and stops, or (`hang`) never finishes and only watches the cancel flag.
class MockEngine final : public magneto::Engine {
public:
    magneto::Status start() override { return magneto::Status::Ok(); }
    void            stop() override {}
    bool            is_ready() const noexcept override { return true; }
    magneto::Status submit(magneto::GenerationRequest req, magneto::TokenCallback cb) override {
        std::lock_guard<std::mutex> lk(mu);
        last = req;
        if (hang) {
            cancel_flag = req.cancel_flag;
            held        = std::move(cb);
            return magneto::Status::Ok();
        }
        magneto::TokenStreamEvent ev;
        ev.token_ids                = {'h', 'i'};
        ev.finish_reason            = magneto::FinishReason::Stop;
        ev.metrics.prompt_tokens    = uint32_t(req.prompt_tokens.size());
        ev.metrics.completion_tokens = 2u;
        ev.metrics.reasoning_tokens = reasoning_tokens;
        cb(ev);
        return magneto::Status::Ok();
    }
    magneto::Status eval_prompt_logprobs(const std::vector<int32_t>&, uint32_t,
                                         magneto::PromptLogprobsResult*) override {
        return magneto::Status::Ok();
    }
    magneto::Status set_runtime_ab_flags(bool, bool, float) override { return magneto::Status::Ok(); }
    magneto::PrometheusSnapshot metrics_snapshot() const override {
        magneto::PrometheusSnapshot s;
        s.model_arch          = "inkling2";
        s.spec_enabled        = spec;
        s.prompt_tokens_total = 17;
        s.kv_pages_used       = 3;
        s.kv_pages_total      = 8;
        return s;
    }
    std::vector<magneto::SlotStatus> slots_status() const override { return {}; }
    magneto::ServerInfo              server_info() const override {
        magneto::ServerInfo i;
        i.model_id      = "m";
        i.model_arch    = "inkling2";
        i.max_model_len = 65536;
        return i;
    }

    std::mutex                           mu;
    magneto::GenerationRequest           last;
    bool                                 hang             = false;
    bool                                 spec             = false;
    uint32_t                             reasoning_tokens = 0;
    std::shared_ptr<std::atomic<bool>>   cancel_flag;
    magneto::TokenCallback               held;
};

magneto::server::HttpResponse call(magneto::server::OpenAiApiHandler& api, const std::string& method,
                                   const std::string& path, const std::string& body = "",
                                   const std::string& query = "") {
    magneto::server::HttpRequest req;
    req.method = method;
    req.path   = path;
    req.query  = query;
    req.body   = body;
    magneto::server::HttpResponse resp;
    bool                          via_writer = false;
    api.handle(req, nullptr, &resp, &via_writer);
    return resp;
}

std::string chat_body(const std::string& extra) {
    return "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]" + extra + "}";
}

void test_thinking_budget_and_usage(magneto::server::OpenAiApiHandler& api, MockEngine& eng) {
    auto send = [&](const std::string& extra) {
        const auto r = call(api, "POST", "/v1/chat/completions", chat_body(extra));
        CHECK(r.status == 200);
        std::lock_guard<std::mutex> lk(eng.mu);
        return eng.last.sampling;
    };
    CHECK(!send("").has_thinking_budget);
    for (const char* extra : {",\"thinking_budget\":128",
                              ",\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":128}",
                              ",\"chat_template_kwargs\":{\"thinking_budget\":128}"}) {
        const auto sp = send(extra);
        CHECK(sp.has_thinking_budget && sp.thinking_budget == 128u);
    }
    const auto off = send(",\"thinking\":{\"type\":\"disabled\"}");
    CHECK(off.has_thinking_budget && off.thinking_budget == 0u);
    CHECK(call(api, "POST", "/v1/chat/completions", chat_body(",\"thinking_budget\":-1")).status == 400);

    eng.reasoning_tokens = 2u;
    const auto               r = call(api, "POST", "/v1/chat/completions", chat_body(""));
    simdjson::dom::parser    p;
    simdjson::dom::element   el;
    uint64_t                 rt = 0;
    CHECK(p.parse(r.body).get(el) == simdjson::SUCCESS);
    CHECK(el["usage"]["completion_tokens_details"]["reasoning_tokens"].get_uint64().get(rt) == simdjson::SUCCESS);
    CHECK(rt == 2u);
    eng.reasoning_tokens = 0u;
}

void test_metrics_json(magneto::server::OpenAiApiHandler& api, MockEngine& eng) {
    for (bool spec : {false, true}) {
        eng.spec     = spec;
        const auto j = call(api, "GET", "/metrics", "", "format=json");
        CHECK(j.status == 200 && j.content_type.rfind("application/json", 0) == 0);
        simdjson::dom::parser  p;
        simdjson::dom::element el;
        CHECK(p.parse(j.body).get(el) == simdjson::SUCCESS);
        uint64_t v = 0;
        CHECK(el["vllm:prompt_tokens_total"].get_uint64().get(v) == simdjson::SUCCESS && v == 17u);
        CHECK(el["magneto_kv_pages_used"].get_uint64().get(v) == simdjson::SUCCESS && v == 3u);
        CHECK((j.body.find("spec_decode_") != std::string::npos) == spec);
        const auto t = call(api, "GET", "/metrics");
        CHECK(t.content_type.rfind("text/plain", 0) == 0);
    }
    eng.spec = false;
}

// The server's renderer (incremental cache) must produce exactly the ids of the plain chat encoder on every turn.
void test_incremental_chat(const magneto::Tokenizer& tok) {
    const auto* backed = dynamic_cast<const magneto::detail::ArmatureBacked*>(&tok);
    CHECK(backed != nullptr && backed->armature_renderer() != nullptr);
    if (backed == nullptr) return;
    const auto renderer = magneto::detail::make_foreign_renderer(tok.chat(), backed->armature_renderer());
    std::mt19937      rng(0x1C4Au);
    const char* const words[] = {"a", "bb ", "<|end_message|>", "\n", "h\xc3\xa9", "{\"x\":1}", " ", ""};
    auto              text    = [&] {
        std::string s;
        for (uint32_t i = 0, n = 1u + rng() % 6u; i < n; ++i) s += words[rng() % 8u];
        return s;
    };
    for (int convo = 0; convo < 120; ++convo) {
        std::vector<magneto::ChatMessage> msgs;
        magneto::ChatRenderOptions        opts;
        if (convo % 3 == 0) {
            msgs.emplace_back();
            msgs.back().role    = "system";
            msgs.back().content = text();
        }
        for (int turn = 0; turn < 5; ++turn) {
            msgs.emplace_back();
            msgs.back().role    = "user";
            msgs.back().content = text();
            std::vector<int32_t> got, want;
            bool                 starts = false;
            CHECK(renderer->encode_chat(msgs, opts, &got, &starts).ok());
            CHECK(tok.chat().render(msgs, opts, &want).ok());
            CHECK(got == want);
            msgs.emplace_back();
            msgs.back().role    = "assistant";
            msgs.back().content = text();
            if (rng() % 2u) msgs.back().reasoning_content = text();
        }
    }
    CHECK(magneto::detail::chat_cache_stats(*renderer).hits > 0u);
    (void)magneto::detail::take_pending_stream_parser();
}

// A client closing its socket before the first token cancels the request (streaming and non-streaming).
void test_disconnect_cancel(magneto::server::OpenAiApiHandler& api, MockEngine& eng) {
    magneto::server::HttpServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    magneto::server::HttpServer server(cfg, [&](const magneto::server::HttpRequest& q, magneto::server::SseWriter* w,
                                                magneto::server::HttpResponse* r, bool* h) {
        api.handle(q, w, r, h);
    });
    CHECK(server.start().ok());
    for (bool stream : {false, true}) {
        {
            std::lock_guard<std::mutex> lk(eng.mu);
            eng.hang = true;
            eng.cancel_flag.reset();
        }
        const int   fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(server.bound_port());
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        const std::string body = chat_body(stream ? ",\"stream\":true" : "");
        const std::string wire = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                                 "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        CHECK(::send(fd, wire.data(), wire.size(), 0) == ssize_t(wire.size()));
        auto wait_for = [&](auto pred) {
            for (int i = 0; i < 2000; ++i) {
                {
                    std::lock_guard<std::mutex> lk(eng.mu);
                    if (pred()) return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return false;
        };
        CHECK(wait_for([&] { return eng.cancel_flag != nullptr; }));
        ::close(fd);
        CHECK(wait_for([&] { return eng.cancel_flag && eng.cancel_flag->load(); }));
        // Release the waiting handler the way a real engine would.
        magneto::TokenCallback cb;
        {
            std::lock_guard<std::mutex> lk(eng.mu);
            cb       = std::move(eng.held);
            eng.hang = false;
        }
        if (cb) {
            magneto::TokenStreamEvent ev;
            ev.finish_reason = magneto::FinishReason::Cancelled;
            cb(ev);
        }
    }
    server.stop();
}

} // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("magneto_wave6_" + std::to_string(::getpid()));
    {
        const auto tok = make_tokenizer(dir);
        if (tok) {
            MockEngine                        eng;
            magneto::server::OpenAiApiHandler api(eng, *tok);
            test_thinking_budget_and_usage(api, eng);
            test_metrics_json(api, eng);
            test_incremental_chat(*tok);
            test_disconnect_cancel(api, eng);
        }
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    if (g_fail != 0) {
        std::fprintf(stderr, "test_server_wave6: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::puts("test_server_wave6: all checks passed");
    return 0;
}
