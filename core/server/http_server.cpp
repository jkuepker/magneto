// core/server/http_server.cpp — Native Linux epoll + eventfd + POSIX + llhttp HTTP/1.1 Keep-Alive & SSE Server
//
// Arch-agnostic transport layer (no model knowledge). Design priorities for low-jitter TTFT & ITL on Linux:
//   - `TCP_NODELAY` enabled on every accepted socket (zero Nagle latency).
//   - `MSG_NOSIGNAL` on every `send()` call + `SIGPIPE` ignored (no process termination on client abort).
//   - `accept4(..., SOCK_CLOEXEC)` with `O_NONBLOCK` cleared so large blocking responses (e.g. >320 KB
//     `prompt_logprobs`) never truncate on `EAGAIN`.
//   - Zero-buffering chunked SSE writes: each `data: {...}\n\n` flushes in a single `send()`.
//   - Instant client-disconnect detection propagates `cancel_flag->store(true)` to the engine.
//   - `epoll_create1(EPOLL_CLOEXEC)` accept loop + `eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)` shared by
//     accept loop and per-connection `poll()` waits for deterministic <1 ms shutdown.

#include "server_internal.hpp"

#include <fmt/format.h>
#include <llhttp.h>

#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <iterator>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace magneto::server {
namespace {

constexpr std::string_view kSseHeaderKeepAlive =
    "HTTP/1.1 200 OK\r\n"
    "Content-Type: text/event-stream; charset=utf-8\r\n"
    "Cache-Control: no-cache\r\n"
    "X-Accel-Buffering: no\r\n"
    "Transfer-Encoding: chunked\r\n"
    "Connection: keep-alive\r\n"
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "\r\n";

constexpr std::string_view kSseHeaderClose =
    "HTTP/1.1 200 OK\r\n"
    "Content-Type: text/event-stream; charset=utf-8\r\n"
    "Cache-Control: no-cache\r\n"
    "X-Accel-Buffering: no\r\n"
    "Transfer-Encoding: chunked\r\n"
    "Connection: close\r\n"
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "\r\n";

inline void append_u64_dec(uint64_t v, std::string* out) {
    char buf[24];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) {
        out->append(buf, static_cast<size_t>(ptr - buf));
    }
}

inline void append_u64_hex(uint64_t v, std::string* out) {
    char buf[20];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v, 16);
    if (ec == std::errc{}) {
        out->append(buf, static_cast<size_t>(ptr - buf));
    }
}

const char* http_reason_phrase(int status) noexcept {
    switch (status) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 422: return "Unprocessable Entity";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default:  return "Error";
    }
}

void set_socket_low_latency(int fd) noexcept {
    // Ensure O_NONBLOCK is cleared on accepted client sockets so large blocking HTTP responses
    // (e.g. >320 KB prompt_logprobs) never truncate on EAGAIN.
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0 && (flags & O_NONBLOCK)) {
        ::fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
    }
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
    ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
#ifdef SO_NOSIGPIPE
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
}

inline void rearm_quickack(int fd) noexcept {
#ifdef TCP_QUICKACK
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#else
    (void)fd;
#endif
}

void to_lower_ascii_inplace(std::string* s) noexcept {
    for (char& c : *s) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c + ('a' - 'A'));
        }
    }
}

bool send_all_raw(int fd, const char* data, size_t len) noexcept {
#ifdef MSG_NOSIGNAL
    constexpr int kSendFlags = MSG_NOSIGNAL;
#else
    constexpr int kSendFlags = 0;
#endif
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, kSendFlags);
        if (n > 0) {
            sent += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLOUT;
            int pr = ::poll(&pfd, 1, 30000);
            if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) == 0) continue;
            if (pr < 0 && errno == EINTR) continue;
            return false;
        } else {
            return false;
        }
    }
    return true;
}

// Zero-copy vectored send for two disjoint buffers (e.g. HTTP header + large response body).
bool send_all_two(int fd, const char* d0, size_t l0, const char* d1, size_t l1) noexcept {
    if (l0 == 0) return send_all_raw(fd, d1, l1);
    if (l1 == 0) return send_all_raw(fd, d0, l0);
#ifdef MSG_NOSIGNAL
    constexpr int kSendFlags = MSG_NOSIGNAL;
#else
    constexpr int kSendFlags = 0;
#endif
    size_t off0 = 0;
    size_t off1 = 0;
    while (off0 < l0 || off1 < l1) {
        struct iovec iov[2];
        int iovcnt = 0;
        if (off0 < l0) {
            iov[iovcnt].iov_base = const_cast<char*>(d0 + off0);
            iov[iovcnt].iov_len  = l0 - off0;
            ++iovcnt;
        }
        if (off1 < l1) {
            iov[iovcnt].iov_base = const_cast<char*>(d1 + off1);
            iov[iovcnt].iov_len  = l1 - off1;
            ++iovcnt;
        }
        struct msghdr msg{};
        msg.msg_iov    = iov;
        msg.msg_iovlen = static_cast<size_t>(iovcnt);
        ssize_t n = ::sendmsg(fd, &msg, kSendFlags);
        if (n > 0) {
            size_t adv = static_cast<size_t>(n);
            if (off0 < l0) {
                const size_t take0 = std::min(adv, l0 - off0);
                off0 += take0;
                adv  -= take0;
            }
            off1 += adv;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLOUT;
            int pr = ::poll(&pfd, 1, 30000);
            if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) == 0) continue;
            if (pr < 0 && errno == EINTR) continue;
            return false;
        } else {
            return false;
        }
    }
    return true;
}

void build_http_response_header(const HttpResponse& resp, bool keep_alive, std::string* out) {
    out->clear();
    out->reserve(288 + resp.extra_headers.size() * 48);
    out->append("HTTP/1.1 ", 9);
    append_u64_dec(static_cast<uint64_t>(resp.status), out);
    out->push_back(' ');
    out->append(http_reason_phrase(resp.status));
    out->append("\r\nContent-Type: ", 16);
    out->append(resp.content_type);
    out->append("\r\nContent-Length: ", 18);
    append_u64_dec(resp.body.size(), out);
    if (keep_alive) {
        out->append(
            "\r\nConnection: keep-alive\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n");
    } else {
        out->append(
            "\r\nConnection: close\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n");
    }
    for (const auto& [k, v] : resp.extra_headers) {
        out->append(k);
        out->append(": ", 2);
        out->append(v);
        out->append("\r\n", 2);
    }
    out->append("\r\n", 2);
}

bool send_http_response_raw(int fd, const HttpResponse& resp, bool keep_alive) noexcept {
    thread_local std::string hdr;
    build_http_response_header(resp, keep_alive, &hdr);
    return send_all_two(fd, hdr.data(), hdr.size(), resp.body.data(), resp.body.size());
}

// ============================================================================
// llhttp Incremental Request Parser State
// ============================================================================
struct ParserContext {
    HttpRequest req;
    std::string cur_header_field;
    std::string cur_header_value;
    std::string raw_url;
    bool        in_header_value = false;
    bool        message_done    = false;
    bool        body_too_large  = false;
    size_t      max_body_bytes  = 64u * 1024u * 1024u;

    void flush_header() {
        if (!cur_header_field.empty()) {
            to_lower_ascii_inplace(&cur_header_field);
            auto it = req.headers.find(cur_header_field);
            if (it == req.headers.end()) {
                req.headers.emplace(std::move(cur_header_field), std::move(cur_header_value));
            } else {
                it->second.append(", ", 2);
                it->second.append(cur_header_value);
            }
            cur_header_field.clear();
            cur_header_value.clear();
        }
        in_header_value = false;
    }

    void reset(size_t max_bytes) {
        req.method.clear();
        req.path.clear();
        req.query.clear();
        req.headers.clear();
        req.body.clear();
        // Release unusually huge body allocations (>4 MiB) after giant prompts, while keeping
        // normal 4K..32K prompt buffers warm across keep-alive requests (zero reallocs!).
        if (req.body.capacity() > (4u << 20)) {
            std::string().swap(req.body);
        }
        req.keep_alive = true;
        cur_header_field.clear();
        cur_header_value.clear();
        raw_url.clear();
        in_header_value = false;
        message_done = false;
        body_too_large = false;
        max_body_bytes = max_bytes;
    }
};

int cb_on_url(llhttp_t* p, const char* at, size_t len) {
    auto* ctx = static_cast<ParserContext*>(p->data);
    ctx->raw_url.append(at, len);
    return 0;
}

int cb_on_header_field(llhttp_t* p, const char* at, size_t len) {
    auto* ctx = static_cast<ParserContext*>(p->data);
    if (ctx->in_header_value) {
        ctx->flush_header();
    }
    ctx->cur_header_field.append(at, len);
    return 0;
}

int cb_on_header_value(llhttp_t* p, const char* at, size_t len) {
    auto* ctx = static_cast<ParserContext*>(p->data);
    ctx->in_header_value = true;
    ctx->cur_header_value.append(at, len);
    return 0;
}

int cb_on_headers_complete(llhttp_t* p) {
    auto* ctx = static_cast<ParserContext*>(p->data);
    ctx->flush_header();
    ctx->req.method = llhttp_method_name(static_cast<llhttp_method_t>(p->method));
    size_t qpos = ctx->raw_url.find('?');
    if (qpos == std::string::npos) {
        ctx->req.path = ctx->raw_url;
    } else {
        ctx->req.path.assign(ctx->raw_url.data(), qpos);
        ctx->req.query.assign(ctx->raw_url.data() + qpos + 1, ctx->raw_url.size() - qpos - 1);
    }
    ctx->req.keep_alive = (llhttp_should_keep_alive(p) != 0);
    // Reject oversized Content-Length immediately and pre-reserve exact body capacity (+ SIMDJSON padding)
    // to eliminate repeated reallocations on 16K..32K prompt JSON payloads!
    if ((p->flags & F_CONTENT_LENGTH) != 0 && p->content_length > 0 && p->content_length != UINT64_MAX) {
        if (p->content_length > ctx->max_body_bytes) {
            ctx->body_too_large = true;
            return HPE_USER;
        }
        ctx->req.body.reserve(static_cast<size_t>(p->content_length) + 64u);
    }
    return 0;
}

int cb_on_body(llhttp_t* p, const char* at, size_t len) {
    auto* ctx = static_cast<ParserContext*>(p->data);
    if (ctx->req.body.size() + len > ctx->max_body_bytes) {
        ctx->body_too_large = true;
        return HPE_USER;
    }
    ctx->req.body.append(at, len);
    return 0;
}

int cb_on_message_complete(llhttp_t* p) {
    auto* ctx = static_cast<ParserContext*>(p->data);
    ctx->message_done = true;
    return HPE_PAUSED; // Pause cleanly so pipelined bytes stay intact in buffer!
}

} // namespace

// ============================================================================
// SseWriter Implementation
// ============================================================================
SseWriter::SseWriter(int fd, std::shared_ptr<std::atomic<bool>> cancel_flag, bool keep_alive)
    : fd_(fd), cancel_flag_(std::move(cancel_flag)), keep_alive_(keep_alive) {}

bool SseWriter::send_all_locked(const char* data, size_t len) {
    if (disconnected_.load(std::memory_order_relaxed)) return false;
    if (!send_all_raw(fd_, data, len)) {
        disconnected_.store(true, std::memory_order_release);
        if (cancel_flag_) {
            cancel_flag_->store(true, std::memory_order_release);
        }
        return false;
    }
    return true;
}

bool SseWriter::check_peer_disconnected() noexcept {
    if (disconnected_.load(std::memory_order_acquire)) {
        return true;
    }
    if (fd_ < 0) return true;
    struct pollfd pfd{};
    pfd.fd = fd_;
    pfd.events = 0; // POLLERR | POLLHUP | POLLNVAL are always reported even when events == 0
    int pr = ::poll(&pfd, 1, 0);
    if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
        disconnected_.store(true, std::memory_order_release);
        if (cancel_flag_) {
            cancel_flag_->store(true, std::memory_order_release);
        }
        return true;
    }
    return false;
}

bool SseWriter::begin_sse() {
    std::lock_guard<std::mutex> lock(write_mu_);
    if (headers_sent_.load(std::memory_order_relaxed)) {
        return !disconnected_.load(std::memory_order_relaxed);
    }
    const std::string_view hdr = keep_alive_ ? kSseHeaderKeepAlive : kSseHeaderClose;
    headers_sent_.store(true, std::memory_order_release);
    return send_all_locked(hdr.data(), hdr.size());
}

void SseWriter::append_sse_chunk(std::string_view json_payload, std::string* out_wire) {
    const size_t body_len = 6u + json_payload.size() + 2u; // "data: " + payload + "\n\n"
    out_wire->reserve(out_wire->size() + body_len + 16u);
    append_u64_hex(body_len, out_wire);
    out_wire->append("\r\ndata: ", 8);
    out_wire->append(json_payload);
    out_wire->append("\n\n\r\n", 4);
}

void SseWriter::append_done_chunk(std::string* out_wire) {
    static constexpr char kDoneChunk[] = "e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n";
    out_wire->append(kDoneChunk, sizeof(kDoneChunk) - 1u);
}

bool SseWriter::write_sse_data(std::string_view json_payload) {
    std::string chunk;
    chunk.reserve(json_payload.size() + 32u);
    append_sse_chunk(json_payload, &chunk);
    return write_raw_chunks(chunk, /*marks_finished=*/false);
}

bool SseWriter::write_raw_chunks(std::string_view raw_chunked_wire, bool marks_finished) {
    if (raw_chunked_wire.empty() && !marks_finished) return true;
    std::lock_guard<std::mutex> lock(write_mu_);
    if (finished_.load(std::memory_order_relaxed) || disconnected_.load(std::memory_order_relaxed)) {
        return false;
    }
    if (marks_finished) {
        finished_.store(true, std::memory_order_release);
    }
    if (!headers_sent_.load(std::memory_order_relaxed)) {
        const std::string_view hdr = keep_alive_ ? kSseHeaderKeepAlive : kSseHeaderClose;
        headers_sent_.store(true, std::memory_order_release);
        if (raw_chunked_wire.empty()) {
            return send_all_locked(hdr.data(), hdr.size());
        }
        // Coalesce SSE response headers + first data chunk into a single vectored sendmsg() syscall!
        if (!send_all_two(fd_, hdr.data(), hdr.size(),
                          raw_chunked_wire.data(), raw_chunked_wire.size())) {
            disconnected_.store(true, std::memory_order_release);
            if (cancel_flag_) {
                cancel_flag_->store(true, std::memory_order_release);
            }
            return false;
        }
        return true;
    }
    if (raw_chunked_wire.empty()) return true;
    return send_all_locked(raw_chunked_wire.data(), raw_chunked_wire.size());
}

bool SseWriter::finish_sse() {
    std::lock_guard<std::mutex> lock(write_mu_);
    if (finished_.exchange(true, std::memory_order_acq_rel)) {
        return !disconnected_.load(std::memory_order_relaxed);
    }
    if (!headers_sent_.load(std::memory_order_relaxed)) {
        return true;
    }
    // Single write: `data: [DONE]\n\n` (14 = 0xe bytes) + terminal `0\r\n\r\n`.
    static constexpr char kDoneChunk[] = "e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n";
    return send_all_locked(kDoneChunk, sizeof(kDoneChunk) - 1u);
}

bool SseWriter::send_plain_response(const HttpResponse& resp) {
    std::lock_guard<std::mutex> lock(write_mu_);
    if (headers_sent_.exchange(true, std::memory_order_acq_rel)) {
        return false;
    }
    finished_.store(true, std::memory_order_release);
    if (disconnected_.load(std::memory_order_relaxed)) return false;
    if (!send_http_response_raw(fd_, resp, keep_alive_)) {
        disconnected_.store(true, std::memory_order_release);
        if (cancel_flag_) {
            cancel_flag_->store(true, std::memory_order_release);
        }
        return false;
    }
    return true;
}

// ============================================================================
// HttpServer Implementation (Linux epoll + eventfd + Warm Worker Pool)
// ============================================================================
struct HttpServer::Impl {
    struct ActiveConn {
        int                                fd = -1;
        std::shared_ptr<std::atomic<bool>> cancel_flag;
    };

    HttpServerConfig cfg;
    RequestHandler   handler;
    int              listen_fd  = -1;
    int              ep_fd      = -1;
    int              wake_efd   = -1; // Shared level-triggered shutdown eventfd for epoll + poll
    uint16_t         bound_port = 0;
    std::atomic<bool> running{false};
    std::atomic<bool> stopping{false};
    std::atomic<uint32_t> active_conns{0};

    std::thread accept_thread;

    // Reusable warm worker thread pool: avoids per-connection pthread_create/join overhead
    // and reuses per-worker 64 KiB recv/parser buffers across connections.
    std::mutex              pool_mu;
    std::condition_variable pool_cv;
    std::deque<int>         pending_fds;
    uint32_t                idle_workers = 0;
    std::vector<std::thread> workers;
    std::list<ActiveConn>   active_list;

    Impl(HttpServerConfig c, RequestHandler h)
        : cfg(std::move(c)), handler(std::move(h)) {}

    ~Impl() {
        stop();
    }

    Status start() {
        if (running.load(std::memory_order_acquire)) {
            return Status::Err(ErrorCode::InvalidArgument, "HttpServer already running");
        }
        std::signal(SIGPIPE, SIG_IGN);

        wake_efd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (wake_efd < 0) {
            return Status::Err(ErrorCode::IoError,
                               fmt::format("eventfd() failed: {}", std::strerror(errno)));
        }

        // Resolve bind address (IPv4 or IPv6, supporting "0.0.0.0", "127.0.0.1", "::1", "localhost").
        struct addrinfo hints{};
        hints.ai_family   = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_flags    = AI_PASSIVE;
        std::string port_str = std::to_string(cfg.port);
        struct addrinfo* res = nullptr;
        const char* host_ptr = cfg.host.empty() ? "127.0.0.1" : cfg.host.c_str();
        int gai = ::getaddrinfo(host_ptr, port_str.c_str(), &hints, &res);
        if (gai != 0 || !res) {
            cleanup_fds();
            return Status::Err(ErrorCode::IoError,
                               std::string("getaddrinfo failed: ") + ::gai_strerror(gai));
        }

        int lfd = -1;
        for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
            lfd = ::socket(rp->ai_family, rp->ai_socktype | SOCK_CLOEXEC, rp->ai_protocol);
            if (lfd < 0) continue;
            int one = 1;
            ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            ::setsockopt(lfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            if (::bind(lfd, rp->ai_addr, rp->ai_addrlen) == 0 && ::listen(lfd, 1024) == 0) {
                break;
            }
            ::close(lfd);
            lfd = -1;
        }
        ::freeaddrinfo(res);

        if (lfd < 0) {
            cleanup_fds();
            return Status::Err(ErrorCode::IoError,
                               fmt::format("Failed to bind/listen on {}:{} ({})",
                                           cfg.host, cfg.port, std::strerror(errno)));
        }

        // Query actual bound port (critical when cfg.port == 0).
        struct sockaddr_storage ss{};
        socklen_t slen = sizeof(ss);
        if (::getsockname(lfd, reinterpret_cast<struct sockaddr*>(&ss), &slen) == 0) {
            if (ss.ss_family == AF_INET) {
                bound_port = ntohs(reinterpret_cast<struct sockaddr_in*>(&ss)->sin_port);
            } else if (ss.ss_family == AF_INET6) {
                bound_port = ntohs(reinterpret_cast<struct sockaddr_in6*>(&ss)->sin6_port);
            }
        }
        int lflags = ::fcntl(lfd, F_GETFL, 0);
        if (lflags >= 0) {
            ::fcntl(lfd, F_SETFL, lflags | O_NONBLOCK);
        }
        listen_fd = lfd;

        ep_fd = ::epoll_create1(EPOLL_CLOEXEC);
        if (ep_fd < 0) {
            cleanup_fds();
            return Status::Err(ErrorCode::IoError,
                               fmt::format("epoll_create1() failed: {}", std::strerror(errno)));
        }

        struct epoll_event ev{};
        ev.events = EPOLLIN;
        ev.data.fd = listen_fd;
        if (::epoll_ctl(ep_fd, EPOLL_CTL_ADD, listen_fd, &ev) < 0) {
            cleanup_fds();
            return Status::Err(ErrorCode::IoError,
                               fmt::format("epoll_ctl(ADD listen_fd) failed: {}", std::strerror(errno)));
        }
        ev.events = EPOLLIN;
        ev.data.fd = wake_efd;
        if (::epoll_ctl(ep_fd, EPOLL_CTL_ADD, wake_efd, &ev) < 0) {
            cleanup_fds();
            return Status::Err(ErrorCode::IoError,
                               fmt::format("epoll_ctl(ADD wake_efd) failed: {}", std::strerror(errno)));
        }

        stopping.store(false, std::memory_order_release);
        running.store(true, std::memory_order_release);

        // Pre-warm a small pool of worker threads (up to 16 or max_connections) so incoming
        // c=1..16 bursts experience ZERO pthread_create latency!
        const uint32_t prewarm = std::min<uint32_t>(cfg.max_connections, 16u);
        {
            std::lock_guard<std::mutex> lock(pool_mu);
            workers.reserve(std::max<uint32_t>(prewarm, 16u));
            for (uint32_t i = 0; i < prewarm; ++i) {
                workers.emplace_back([this]() { worker_loop(); });
            }
        }

        accept_thread = std::thread([this]() { accept_loop(); });
        return Status::Ok();
    }

    void stop() {
        if (!running.exchange(false, std::memory_order_acq_rel)) {
            cleanup_fds();
            return;
        }
        stopping.store(true, std::memory_order_release);

        // Signal shared eventfd (never drained until cleanup_fds after all joins):
        // wakes BOTH the epoll accept loop AND all idle connection poll() waits in <1 ms.
        if (wake_efd >= 0) {
            uint64_t one = 1;
            ssize_t ignored = ::write(wake_efd, &one, sizeof(one));
            (void)ignored;
        }

        if (accept_thread.joinable()) {
            accept_thread.join();
        }

        // Cancel & shutdown all active/queued client connections and wake all pooled workers.
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lock(pool_mu);
            while (!pending_fds.empty()) {
                int pfd = pending_fds.front();
                pending_fds.pop_front();
                if (pfd >= 0) ::close(pfd);
                active_conns.fetch_sub(1, std::memory_order_relaxed);
            }
            for (auto& c : active_list) {
                if (c.cancel_flag) c.cancel_flag->store(true, std::memory_order_release);
                if (c.fd >= 0) ::shutdown(c.fd, SHUT_RDWR);
            }
            to_join.swap(workers);
        }
        pool_cv.notify_all();

        for (auto& th : to_join) {
            if (th.joinable()) th.join();
        }

        cleanup_fds();
    }

    void cleanup_fds() noexcept {
        if (ep_fd >= 0)     { ::close(ep_fd);     ep_fd = -1; }
        if (listen_fd >= 0) { ::close(listen_fd); listen_fd = -1; }
        if (wake_efd >= 0)  { ::close(wake_efd);  wake_efd = -1; }
    }

    void accept_loop() {
        struct epoll_event events[32];
        std::vector<int> pending_cfds;
        pending_cfds.reserve(32);

        while (!stopping.load(std::memory_order_acquire)) {
            int nev = ::epoll_wait(ep_fd, events, 32, -1);
            if (nev < 0) {
                if (errno == EINTR) continue;
                break;
            }
            for (int i = 0; i < nev; ++i) {
                if (events[i].data.fd == wake_efd) {
                    return;
                }
                if (events[i].data.fd == listen_fd) {
                    pending_cfds.clear();
                    while (!stopping.load(std::memory_order_acquire)) {
                        struct sockaddr_storage addr{};
                        socklen_t alen = sizeof(addr);
                        int cfd = ::accept4(listen_fd,
                                            reinterpret_cast<struct sockaddr*>(&addr),
                                            &alen,
                                            SOCK_CLOEXEC);
                        if (cfd < 0) {
                            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                            if (errno == EINTR) continue;
                            break;
                        }
                        set_socket_low_latency(cfd);

                        if (active_conns.load(std::memory_order_relaxed) >= cfg.max_connections) {
                            HttpResponse busy;
                            busy.status = 503;
                            busy.body = R"({"error":{"message":"Server connection limit reached","type":"server_error"}})";
                            send_http_response_raw(cfd, busy, false);
                            ::close(cfd);
                            continue;
                        }

                        active_conns.fetch_add(1, std::memory_order_relaxed);
                        pending_cfds.push_back(cfd);
                    }
                    if (!pending_cfds.empty()) {
                        const size_t n_new = pending_cfds.size();
                        {
                            std::lock_guard<std::mutex> lock(pool_mu);
                            for (int cfd : pending_cfds) {
                                pending_fds.push_back(cfd);
                            }
                            // Grow worker pool lazily if more connections arrived than idle workers,
                            // capped at cfg.max_connections.
                            while (workers.size() < cfg.max_connections &&
                                   pending_fds.size() > idle_workers) {
                                workers.emplace_back([this]() { worker_loop(); });
                                // New thread will pick up work on entry; count as soon-to-be-available.
                                if (workers.size() >= pending_fds.size() + active_list.size()) break;
                            }
                        }
                        if (n_new == 1u) {
                            pool_cv.notify_one();
                        } else {
                            pool_cv.notify_all();
                        }
                    }
                }
            }
        }
    }

    // Wait for readable data on client `fd` or server shutdown on `wake_efd`.
    // Returns >0 if `fd` readable/closed, 0 on timeout/stop, <0 on error.
    int wait_readable(int fd, int timeout_sec) const noexcept {
        if (stopping.load(std::memory_order_acquire)) return 0;

        using Clock = std::chrono::steady_clock;
        const auto deadline = Clock::now() + std::chrono::seconds(std::max(timeout_sec, 0));

        while (!stopping.load(std::memory_order_acquire)) {
            int rem_ms = 0;
            if (timeout_sec > 0) {
                auto now = Clock::now();
                if (now >= deadline) return 0;
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
                rem_ms = static_cast<int>(std::max<int64_t>(ms, 1));
            }
            struct pollfd pfds[2];
            pfds[0].fd = fd;
            pfds[0].events = POLLIN;
            pfds[0].revents = 0;
            pfds[1].fd = wake_efd;
            pfds[1].events = POLLIN;
            pfds[1].revents = 0;

            int pr = ::poll(pfds, 2, rem_ms);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return -1;
            }
            if (pr == 0) return 0;
            if (pfds[1].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL)) {
                return 0; // Server stopping
            }
            if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) {
                return 1;
            }
            return 0;
        }
        return 0;
    }

    void worker_loop() {
        llhttp_settings_t settings;
        llhttp_settings_init(&settings);
        settings.on_url              = cb_on_url;
        settings.on_header_field     = cb_on_header_field;
        settings.on_header_value     = cb_on_header_value;
        settings.on_headers_complete = cb_on_headers_complete;
        settings.on_body             = cb_on_body;
        settings.on_message_complete = cb_on_message_complete;

        // Per-worker persistent buffers reused across connections (zero malloc/zero-fill per conn).
        std::unique_ptr<char[]> recv_chunk(new char[65536]);
        std::string leftover_buf;
        ParserContext pctx;

        while (true) {
            int cfd = -1;
            std::shared_ptr<std::atomic<bool>> cancel_flag;
            std::list<ActiveConn>::iterator active_it;
            {
                std::unique_lock<std::mutex> lock(pool_mu);
                ++idle_workers;
                pool_cv.wait(lock, [this]() {
                    return !pending_fds.empty() || stopping.load(std::memory_order_acquire);
                });
                --idle_workers;
                if (pending_fds.empty() && stopping.load(std::memory_order_acquire)) {
                    break;
                }
                cfd = pending_fds.front();
                pending_fds.pop_front();
                cancel_flag = std::make_shared<std::atomic<bool>>(false);
                active_list.push_back(ActiveConn{cfd, cancel_flag});
                active_it = std::prev(active_list.end());
            }

            handle_connection(cfd, cancel_flag, settings, recv_chunk.get(), 65536u, leftover_buf, pctx);

            {
                std::lock_guard<std::mutex> lock(pool_mu);
                if (active_it->fd >= 0) {
                    ::close(active_it->fd);
                    active_it->fd = -1;
                }
                active_list.erase(active_it);
            }
            active_conns.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    void handle_connection(int fd,
                           const std::shared_ptr<std::atomic<bool>>& cancel_flag,
                           const llhttp_settings_t& settings,
                           char* recv_chunk,
                           size_t recv_chunk_cap,
                           std::string& leftover_buf,
                           ParserContext& pctx) {
        leftover_buf.clear();
        llhttp_t parser;
        HttpResponse resp;

        bool keep_alive = true;
        while (keep_alive && !stopping.load(std::memory_order_acquire)) {
            pctx.reset(cfg.max_body_bytes);
            llhttp_init(&parser, HTTP_REQUEST, &settings);
            parser.data = &pctx;

            bool parse_error = false;
            bool eof = false;

            while (!pctx.message_done && !stopping.load(std::memory_order_acquire)) {
                const char* parse_ptr = nullptr;
                size_t      parse_len = 0;
                bool        from_leftover = false;

                if (!leftover_buf.empty()) {
                    parse_ptr     = leftover_buf.data();
                    parse_len     = leftover_buf.size();
                    from_leftover = true;
                } else {
                    // Opportunistic non-blocking recv avoids poll syscall when request bytes are already queued.
                    ssize_t n = ::recv(fd, recv_chunk, recv_chunk_cap, MSG_DONTWAIT);
                    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                        int ready = wait_readable(fd, static_cast<int>(cfg.keepalive_sec));
                        if (ready <= 0) {
                            eof = true;
                            break;
                        }
                        n = ::recv(fd, recv_chunk, recv_chunk_cap, 0);
                    }
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        eof = true;
                        break;
                    }
                    if (n == 0) {
                        eof = true;
                        break;
                    }
                    parse_ptr = recv_chunk;
                    parse_len = static_cast<size_t>(n);
                }

                llhttp_errno_t err = llhttp_execute(&parser, parse_ptr, parse_len);
                if (err == HPE_OK) {
                    if (from_leftover) {
                        leftover_buf.clear();
                    } else if (!pctx.message_done) {
                        // Multi-packet request (e.g. 16K..32K prompt): re-arm TCP_QUICKACK so
                        // Linux never stalls the peer's next segment with a 40 ms delayed ACK!
                        rearm_quickack(fd);
                    }
                } else if (err == HPE_PAUSED) {
                    const char* pos = llhttp_get_error_pos(&parser);
                    const size_t consumed = (pos && pos >= parse_ptr && pos <= parse_ptr + parse_len)
                                                ? static_cast<size_t>(pos - parse_ptr)
                                                : parse_len;
                    if (from_leftover) {
                        leftover_buf.erase(0, consumed);
                    } else if (consumed < parse_len) {
                        leftover_buf.assign(parse_ptr + consumed, parse_len - consumed);
                    }
                    llhttp_resume(&parser);
                    break;
                } else {
                    parse_error = true;
                    break;
                }
            }

            if (eof || stopping.load(std::memory_order_acquire)) break;

            if (parse_error) {
                HttpResponse err_resp;
                err_resp.status = pctx.body_too_large ? 413 : 400;
                err_resp.body = pctx.body_too_large
                                    ? R"({"error":{"message":"Request body too large","type":"invalid_request_error"}})"
                                    : R"({"error":{"message":"Malformed HTTP request","type":"invalid_request_error"}})";
                send_http_response_raw(fd, err_resp, false);
                break;
            }

            keep_alive = pctx.req.keep_alive;

            // Handle CORS preflight OPTIONS immediately.
            if (pctx.req.method == "OPTIONS") {
                HttpResponse opt;
                opt.status = 204;
                opt.content_type = "text/plain";
                if (!send_http_response_raw(fd, opt, keep_alive)) break;
                continue;
            }

            cancel_flag->store(false, std::memory_order_release);
            SseWriter writer(fd, cancel_flag, keep_alive);
            resp.status = 200;
            resp.content_type = "application/json; charset=utf-8";
            resp.body.clear();
            resp.extra_headers.clear();
            bool handled_via_writer = false;

            handler(pctx.req, &writer, &resp, &handled_via_writer);

            if (handled_via_writer) {
                if (writer.disconnected()) break;
            } else {
                if (!writer.send_plain_response(resp)) break;
            }
        }
    }
};

HttpServer::HttpServer(HttpServerConfig cfg, RequestHandler handler)
    : impl_(std::make_unique<Impl>(std::move(cfg), std::move(handler))) {}

HttpServer::~HttpServer() {
    stop();
}

Status HttpServer::start() {
    return impl_->start();
}

void HttpServer::stop() {
    if (impl_) impl_->stop();
}

uint16_t HttpServer::bound_port() const noexcept {
    return impl_ ? impl_->bound_port : 0;
}

bool HttpServer::is_running() const noexcept {
    return impl_ && impl_->running.load(std::memory_order_acquire);
}

uint32_t HttpServer::active_connections() const noexcept {
    return impl_ ? impl_->active_conns.load(std::memory_order_acquire) : 0u;
}

} // namespace magneto::server
