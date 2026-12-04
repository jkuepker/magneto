#pragma once

// core/server/server_internal.hpp — Internal interfaces for the magneto native Linux epoll HTTP/SSE server,
// OpenAI API router, and Prometheus metrics serializer. Arch-agnostic: the router talks to
// `Engine` + `ITokenizer` only (chat framing, special tokens, EOS and vocab size all come from the tokenizer).

#include "magneto/engine.hpp"
#include "magneto/tokenizer.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace magneto::server {

// Redacted launch metadata surfaced on `GET /server_info` and `GET /props`.
struct ServerLaunchMeta {
    std::string quant          = "p12";
    std::string spec_cut       = "adaptive";
    std::string ssd_cache_dir;
    std::string dflash_model;
    uint32_t    dflash_k       = 0;
    std::string dflash_prec;
    int         dflash_tree    = -1; // -1 = auto/env, 0 = chain, 1 = tree
    std::string rocm_toolchain = "rocm10.2.0";
    std::string build_info     = "magneto C++20/HIP";
};

struct HttpRequest {
    std::string method;
    std::string path;   // Path without query string
    std::string query;  // Optional query string without leading '?'
    std::unordered_map<std::string, std::string> headers; // lowercase header names
    std::string body;
    bool        keep_alive = true;
};

struct HttpResponse {
    int         status       = 200;
    std::string content_type = "application/json; charset=utf-8";
    std::string body;
    std::vector<std::pair<std::string, std::string>> extra_headers;
};

// Zero-buffering chunked SSE writer bound to an active client TCP socket (`TCP_NODELAY`).
class SseWriter {
public:
    SseWriter(int fd, std::shared_ptr<std::atomic<bool>> cancel_flag, bool keep_alive);

    // Send HTTP 200 SSE response headers once. Thread-safe.
    bool begin_sse();

    // Immediately flush `data: <json_payload>\n\n` as one HTTP/1.1 chunk in a single send().
    bool write_sse_data(std::string_view json_payload);

    // Flush a pre-coalesced buffer of one or more HTTP/1.1 SSE chunks in a single send() syscall,
    // optionally marking the stream finished if `marks_finished == true`.
    bool write_raw_chunks(std::string_view raw_chunked_wire, bool marks_finished = false);

    // Append one HTTP/1.1 chunked SSE frame (`<hex>\r\ndata: <json_payload>\n\n\r\n`) to `*out_wire`.
    static void append_sse_chunk(std::string_view json_payload, std::string* out_wire);

    // Append `data: [DONE]\n\n` chunk + terminal zero-length chunk (`e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n`).
    static void append_done_chunk(std::string* out_wire);

    // Flush `data: [DONE]\n\n` and terminating HTTP/1.1 zero-length chunk.
    bool finish_sse();

    // Send a non-streaming HTTP error/JSON response if SSE headers have not been sent yet.
    bool send_plain_response(const HttpResponse& resp);

    // Non-blocking poll for peer reset/hangup (`POLLERR | POLLHUP`); propagates `cancel_flag->store(true)`.
    bool check_peer_disconnected() noexcept;

    bool headers_sent() const noexcept { return headers_sent_.load(std::memory_order_acquire); }
    bool disconnected() const noexcept { return disconnected_.load(std::memory_order_acquire); }
    std::shared_ptr<std::atomic<bool>> cancel_flag() const noexcept { return cancel_flag_; }

private:
    bool send_all_locked(const char* data, size_t len);

    int                                fd_ = -1;
    std::shared_ptr<std::atomic<bool>> cancel_flag_;
    bool                               keep_alive_ = true;
    std::atomic<bool>                  headers_sent_{false};
    std::atomic<bool>                  finished_{false};
    std::atomic<bool>                  disconnected_{false};
    mutable std::mutex                 write_mu_;
};

// Handler invoked for each parsed HTTP request on its connection thread.
// If the handler streams via `writer`, it sets `*handled_via_writer = true`;
// otherwise it populates `*out_resp` and the server sends it.
using RequestHandler = std::function<void(const HttpRequest& req,
                                          SseWriter* writer,
                                          HttpResponse* out_resp,
                                          bool* handled_via_writer)>;

struct HttpServerConfig {
    std::string host            = "127.0.0.1";
    uint16_t    port            = 8080;   // 0 = ephemeral OS-assigned port (great for tests)
    uint32_t    max_connections = 256;
    uint32_t    keepalive_sec   = 60;
    size_t      max_body_bytes  = 64u * 1024u * 1024u;
};

class HttpServer {
public:
    HttpServer(HttpServerConfig cfg, RequestHandler handler);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Bind, listen, and spawn Linux epoll accept loop.
    Status start();

    // Gracefully wake epoll & idle connections via eventfd, close listener & active sockets, and join all threads.
    void stop();

    // Actual bound TCP port (useful when cfg.port == 0).
    uint16_t bound_port() const noexcept;
    bool     is_running() const noexcept;
    uint32_t active_connections() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Format Prometheus text exposition (`text/plain; version=0.0.4; charset=utf-8`).
// Omits `vllm:spec_decode_*` completely when `snap.spec_enabled == false` (localeval `absent_is_off`).
// Emits `magneto_model_arch{arch="<snap.model_arch>"} 1`, `magneto_ep_size` and `magneto_dp_size`.
std::string format_prometheus_metrics(const PrometheusSnapshot& snap);

namespace detail {

// Length (1..4) of the valid UTF-8 sequence starting at `p[0]`, or 0 if invalid / truncated.
inline size_t utf8_valid_len(const unsigned char* p, size_t n) noexcept {
    const unsigned char c = p[0];
    if (c < 0x80u) return 1;
    if (c >= 0xC2u && c <= 0xDFu) {
        return (n >= 2 && (p[1] & 0xC0u) == 0x80u) ? 2 : 0;
    }
    if (c >= 0xE0u && c <= 0xEFu) {
        if (n < 3 || (p[1] & 0xC0u) != 0x80u || (p[2] & 0xC0u) != 0x80u) return 0;
        if (c == 0xE0u && p[1] < 0xA0u) return 0; // overlong
        if (c == 0xEDu && p[1] >= 0xA0u) return 0; // surrogate
        return 3;
    }
    if (c >= 0xF0u && c <= 0xF4u) {
        if (n < 4 || (p[1] & 0xC0u) != 0x80u || (p[2] & 0xC0u) != 0x80u || (p[3] & 0xC0u) != 0x80u) return 0;
        if (c == 0xF0u && p[1] < 0x90u) return 0;  // overlong
        if (c == 0xF4u && p[1] >= 0x90u) return 0; // > U+10FFFF
        return 4;
    }
    return 0;
}

// Copies `in`, replacing every invalid UTF-8 byte with U+FFFD.
inline std::string sanitize_utf8(std::string_view in) {
    std::string out;
    out.reserve(in.size());
    const auto* p = reinterpret_cast<const unsigned char*>(in.data());
    size_t i = 0;
    while (i < in.size()) {
        const size_t len = utf8_valid_len(p + i, in.size() - i);
        if (len == 0) {
            out.append("\xEF\xBF\xBD");
            ++i;
        } else {
            out.append(in.data() + i, len);
            i += len;
        }
    }
    return out;
}

// Appends `s` as a quoted JSON string (escapes control chars; invalid UTF-8 becomes U+FFFD).
inline void append_json_string(std::string_view s, std::string* out) {
    static constexpr char kHex[] = "0123456789abcdef";
    out->reserve(out->size() + s.size() + 2u);
    out->push_back('"');
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = p[i];
        if (c < 0x80u) {
            switch (c) {
                case '"':  out->append("\\\""); break;
                case '\\': out->append("\\\\"); break;
                case '\n': out->append("\\n");  break;
                case '\r': out->append("\\r");  break;
                case '\t': out->append("\\t");  break;
                case '\b': out->append("\\b");  break;
                case '\f': out->append("\\f");  break;
                default:
                    if (c < 0x20u) {
                        out->append("\\u00");
                        out->push_back(kHex[c >> 4]);
                        out->push_back(kHex[c & 0xFu]);
                    } else {
                        out->push_back(static_cast<char>(c));
                    }
                    break;
            }
            ++i;
            continue;
        }
        const size_t len = utf8_valid_len(p + i, s.size() - i);
        if (len == 0) {
            out->append("\xEF\xBF\xBD");
            ++i;
        } else {
            out->append(s.data() + i, len);
            i += len;
        }
    }
    out->push_back('"');
}

} // namespace detail

// OpenAI & localeval-compliant HTTP/SSE API router. Arch-agnostic: chat framing, special tokens,
// EOS handling and vocabulary size are all delegated to `tokenizer` (`ITokenizer` / `IChatEncoder`).
class OpenAiApiHandler {
public:
    OpenAiApiHandler(Engine& engine,
                     const ITokenizer& tokenizer,
                     ServerLaunchMeta launch_meta = {});

    void set_active_connections_source(std::function<uint32_t()> fn) {
        active_conns_fn_ = std::move(fn);
    }

    void handle(const HttpRequest& req,
                SseWriter* writer,
                HttpResponse* out_resp,
                bool* handled_via_writer);

private:
    struct BurstScopeGuard;
    struct CoalescedSubmitItem;
    void handle_health(HttpResponse* resp);
    void handle_models(HttpResponse* resp);
    void handle_metrics(HttpResponse* resp);
    void handle_slots(HttpResponse* resp);
    void handle_server_info(HttpResponse* resp);
    void handle_props(HttpResponse* resp);
    void handle_version(HttpResponse* resp);
    void handle_chat_completions(const HttpRequest& req,
                                 SseWriter* writer,
                                 HttpResponse* resp,
                                 bool* handled_via_writer);
    void handle_completions(const HttpRequest& req,
                            SseWriter* writer,
                            HttpResponse* resp,
                            bool* handled_via_writer);

    Engine&               engine_;
    const ITokenizer&     tokenizer_;
    ServerLaunchMeta      launch_meta_;
    std::atomic<uint64_t> next_req_id_{1};
    int64_t               created_epoch_ = 0;

    // Concurrent burst admission coalescing (zero latency at c=1; coalesces simultaneous c=4/c=16 waves
    // so the scheduler's admission step sees the full batch instead of waking solo on the first keep-alive socket).
    std::function<uint32_t()>           active_conns_fn_;
    std::atomic<uint32_t>               active_generations_{0};
    std::atomic<uint32_t>               tokenizing_requests_{0};
    std::atomic<int64_t>                last_arrival_ns_{0};
    std::mutex                          admit_mu_;
    std::condition_variable             admit_cv_;
    std::vector<CoalescedSubmitItem*>   coalesced_queue_;
};

} // namespace magneto::server
