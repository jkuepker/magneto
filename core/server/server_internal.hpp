#pragma once

// core/server/server_internal.hpp — thin magneto bridge over `armature::server` (third_party/armature).
//
// HTTP/1.1 + SSE transport, the OpenAI / llama.cpp-compatible router and the Prometheus serializer are
// implemented once in armature. magneto keeps only:
//   - `ServerLaunchMeta` (redacted `GET /server_info` / `GET /props` metadata incl. DFlash + ROCm fields),
//   - `OpenAiApiHandler(Engine&, const ITokenizer&, ServerLaunchMeta)` which mounts `magneto::Engine` +
//     `ITokenizer` / `IChatEncoder` onto `armature::server::OpenAiApiHandler` (see `magneto_server_bridge.cpp`),
//   - `format_prometheus_metrics(PrometheusSnapshot)` preserving `metric_prefix="magneto"`, every `magneto_*`
//     metric name, and the `vllm:spec_decode_*` omission when `spec_enabled == false`.

#include "magneto/engine.hpp"
#include "magneto/tokenizer.hpp"
#include "../../third_party/armature/src/server/server_internal.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace magneto::server {

using ParserFactory    = armature::server::ParserFactory;
using HttpRequest      = armature::server::HttpRequest;
using HttpResponse     = armature::server::HttpResponse;
using SseWriter        = armature::server::SseWriter;
using RequestHandler   = armature::server::RequestHandler;
using HttpServerConfig = armature::HttpServerConfig;
using HttpServer       = armature::server::HttpServer;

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

// Format Prometheus text exposition (`text/plain; version=0.0.4; charset=utf-8`), delegating to
// `armature::format_prometheus_metrics`. Omits `vllm:spec_decode_*` completely when `snap.spec_enabled == false`
// (localeval `absent_is_off`). Emits `magneto_*` telemetry incl. `magneto_model_arch{arch="<snap.model_arch>"} 1`,
// `magneto_ep_size`, `magneto_tp_size` and `magneto_dp_size`.
std::string format_prometheus_metrics(const PrometheusSnapshot& snap);

// OpenAI & localeval-compliant HTTP/SSE API router, delegating to `armature::server::OpenAiApiHandler`.
// Arch-agnostic: chat framing, special tokens, EOS handling and vocabulary size are delegated to `tokenizer`
// (`ITokenizer` / `IChatEncoder`).
class OpenAiApiHandler {
public:
    OpenAiApiHandler(Engine& engine,
                     const ITokenizer& tokenizer,
                     ServerLaunchMeta launch_meta = {});
    ~OpenAiApiHandler();

    OpenAiApiHandler(const OpenAiApiHandler&) = delete;
    OpenAiApiHandler& operator=(const OpenAiApiHandler&) = delete;

    void set_active_connections_source(std::function<uint32_t()> fn);

    void handle(const HttpRequest& req,
                SseWriter* writer,
                HttpResponse* out_resp,
                bool* handled_via_writer);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace magneto::server
