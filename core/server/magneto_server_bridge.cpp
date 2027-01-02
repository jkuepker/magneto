// core/server/magneto_server_bridge.cpp — Thin adapter mounting `magneto::Engine` + `ITokenizer` onto `armature::server`.
//
// Preserves the magneto wire contract on top of the shared armature server:
//   - Prometheus `metric_prefix = "magneto"`; `vllm:spec_decode_*` omitted when `spec_enabled == false`;
//     every historical `magneto_*` metric name (kv_pages_*, vram_*, hip_graph_*, gpu_step_seconds_{sum,count},
//     model_arch{arch="..."}, ep/tp/dp_size) is emitted as an `ExtraMetric`.
//   - `GET /server_info` carries every magneto field (model_arch, model_type, device_name, gcn_arch, device_id,
//     hip_graphs_enabled, dflash_* (env-aware), rocm_toolchain) as `ExtraField`s; `GET /props` and
//     `GET /v1/models` gain `model_arch` (+ `model_type` on `/v1/models`).
//   - `tool_call_index` SSE emission and options-aware stream parsers: the options-aware `IChatEncoder` parser
//     is handed to armature through the per-request `take_pending_stream_parser()` slot.

#include "server_internal.hpp"

#include "../runtime/dp_router_engine.hpp"
#include "../tokenizer/tokenizer_internal.hpp"

#include "armature/cache_handles.hpp"

#include <simdjson.h>

#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace magneto::server {
namespace {

// Armature template behind `tok.chat()` when the encoder is a pure pass-through over it (inkling2, muse_glimmer,
// nemochonk); null for encoders with their own prompt semantics (qwen4) and for foreign / mock tokenizers.
const armature::ChatTemplateRenderer* native_renderer(const ITokenizer& tok) noexcept {
    const auto* backed = dynamic_cast<const magneto::detail::ArmatureBacked*>(&tok);
    return backed != nullptr ? backed->armature_renderer() : nullptr;
}

std::string escape_label_value(std::string_view v) {
    std::string out;
    out.reserve(v.size());
    for (char c : v) {
        if (c == '\\') out.append("\\\\");
        else if (c == '"') out.append("\\\"");
        else if (c == '\n') out.append("\\n");
        else out.push_back(c);
    }
    return out;
}

armature::ExtraMetric u64_metric(const char* name, const char* type, const char* help, uint64_t v,
                                 std::string labels = {}) {
    armature::ExtraMetric m;
    m.name    = name;
    m.type    = type;
    m.help    = help;
    m.labels  = std::move(labels);
    m.is_int  = true;
    m.int_val = v;
    return m;
}

armature::ExtraMetric f64_metric(const char* name, const char* type, const char* help, double v) {
    armature::ExtraMetric m;
    m.name  = name;
    m.type  = type;
    m.help  = help;
    m.value = v;
    return m;
}

armature::PrometheusSnapshot to_armature_metrics(const PrometheusSnapshot& s) {
    armature::PrometheusSnapshot out;
    out.metric_prefix            = "magneto";
    out.requests_running         = s.requests_running;
    out.requests_waiting         = s.requests_waiting;
    out.prompt_tokens_total      = s.prompt_tokens_total;
    out.generation_tokens_total  = s.generation_tokens_total;
    out.prefix_cache_hits_total  = s.prefix_cache_hits_total;
    out.prefix_cache_queries_tot = s.prefix_cache_queries_tot;
    out.spec_enabled             = s.spec_enabled;
    out.spec_draft_tokens_total  = s.spec_draft_tokens_total;
    out.spec_accepted_total      = s.spec_accepted_total;
    out.spec_drafts_total        = s.spec_drafts_total;
    out.suffix_draft_tokens_tot  = s.suffix_draft_tokens_tot;
    out.suffix_accepted_tot      = s.suffix_accepted_tot;
    out.ssd_cache_hits_total     = s.ssd_cache_hits_total;
    out.ssd_cache_read_bytes_tot = s.ssd_cache_read_bytes_tot;
    out.ssd_cache_read_secs_tot  = s.ssd_cache_read_secs_tot;
    out.kv_pages_used            = s.kv_pages_used;
    out.kv_pages_total           = s.kv_pages_total;
    out.gpu_step_seconds_sum     = s.gpu_step_seconds_sum;
    out.gpu_step_count           = s.gpu_step_count;

    // Historical magneto metric names that differ from armature's shared names (kv_blocks_*, gpu_step_seconds,
    // gpu_step_count_total) are re-emitted verbatim so existing dashboards / localeval scrapes keep working.
    auto& x = out.extra_metrics;
    x.push_back(u64_metric("kv_pages_used", "gauge", "Currently allocated paged KV pages.", s.kv_pages_used));
    x.push_back(u64_metric("kv_pages_total", "gauge", "Total paged KV pages in pool.", s.kv_pages_total));
    x.push_back(u64_metric("vram_used_bytes", "gauge", "Discrete GPU VRAM currently allocated in bytes.",
                           s.vram_used_bytes));
    x.push_back(u64_metric("vram_total_bytes", "gauge", "Total discrete GPU VRAM capacity in bytes.",
                           s.vram_total_bytes));
    x.push_back(u64_metric("hip_graph_hits_total", "counter", "Total HIP Graph replay cache hits.",
                           s.hip_graph_hits_total));
    x.push_back(u64_metric("hip_graph_misses_total", "counter", "Total HIP Graph capture/replay misses.",
                           s.hip_graph_misses_total));
    x.push_back(u64_metric("hip_graph_eager_ineligible_total", "counter",
                           "Total trunk steps that ran eagerly (ineligible for HIP Graph capture).",
                           s.hip_graph_eager_ineligible_total));
    x.push_back(u64_metric("mtp_graph_eager_ineligible_total", "counter",
                           "Total MTP steps that ran eagerly (ineligible for HIP Graph capture).",
                           s.mtp_graph_eager_ineligible_total));
    x.push_back(f64_metric("gpu_step_seconds_sum", "counter", "Cumulative GPU execution step seconds.",
                           s.gpu_step_seconds_sum));
    x.push_back(u64_metric("gpu_step_seconds_count", "counter", "Total GPU execution steps completed.",
                           s.gpu_step_count));

    const std::string arch = s.model_arch.empty() ? std::string("unknown") : s.model_arch;
    x.push_back(u64_metric("model_arch", "gauge", "Loaded model architecture (info gauge, value is always 1).", 1u,
                           "arch=\"" + escape_label_value(arch) + "\""));
    x.push_back(u64_metric("ep_size", "gauge", "Expert-parallel group size (1 = single card, 2 = dual-card EP).",
                           s.ep_size > 0u ? s.ep_size : 1u));
    x.push_back(u64_metric("tp_size", "gauge",
                           "Tensor-parallel group size (1 = single card, 2 = dual-card TP over PCIe P2P).",
                           s.tp_size > 0u ? s.tp_size : 1u));
    // Prefer the process-wide DP size set by the DP router; fall back to the snapshot field.
    const uint32_t proc_dp = get_prometheus_dp_size();
    const uint32_t dp      = proc_dp > 1u ? proc_dp : (s.dp_size > 0u ? s.dp_size : 1u);
    x.push_back(u64_metric("dp_size", "gauge", "Number of data-parallel engine replicas.", dp));
    return out;
}

armature::ExtraField raw_field(std::string key, std::string value) {
    return armature::ExtraField{std::move(key), std::move(value), true};
}
armature::ExtraField str_field(std::string key, std::string value) {
    return armature::ExtraField{std::move(key), std::move(value), false};
}

armature::ServerInfo to_armature_info(const ServerInfo& info, const ServerLaunchMeta& meta) {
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
                           !meta.dflash_model.empty() ||
                           info_has_dflash;
    bool dflash_tree_on = false;
    if (is_dflash) {
        if (meta.dflash_tree >= 0) {
            dflash_tree_on = (meta.dflash_tree != 0);
        } else if (env_dflash_tree && env_dflash_tree[0] != '\0') {
            const std::string_view tv(env_dflash_tree);
            dflash_tree_on = (tv != "0" && tv != "false" && tv != "off" && tv != "no");
        } else if (info.spec_mode == "dflash-chain" || info.spec_mode == "dflash2-chain") {
            dflash_tree_on = false;
        } else {
            dflash_tree_on = true;
        }
    }
    const std::string dflash_dir = !meta.dflash_model.empty()
                                       ? meta.dflash_model
                                       : (!info.dflash_model.empty()
                                              ? info.dflash_model
                                              : (env_dflash_dir ? std::string(env_dflash_dir) : std::string()));
    const std::string dflash_prec = !info.dflash_prec.empty()
                                        ? info.dflash_prec
                                        : (!meta.dflash_prec.empty()
                                               ? meta.dflash_prec
                                               : (env_dflash_prec ? std::string(env_dflash_prec)
                                                                  : std::string("nvfp4")));
    uint32_t eff_spec_k = info.spec_max_k;
    if (meta.dflash_k > 0) {
        eff_spec_k = meta.dflash_k;
    } else if (is_dflash && env_dflash_k && env_dflash_k[0] != '\0') {
        eff_spec_k = static_cast<uint32_t>(std::strtoul(env_dflash_k, nullptr, 10));
    }

    armature::ServerInfo out;
    out.model_id           = info.model_id;
    out.model_root         = info.model_root;
    out.system_fingerprint = info.system_fingerprint;
    out.git_sha            = info.git_sha;
    out.weight_tier        = info.weight_tier;
    out.draft_tier         = is_dflash ? std::string("dflash2") : info.draft_tier;
    out.kv_dtype           = info.kv_dtype;
    out.spec_mode          = is_dflash ? std::string("dflash") : info.spec_mode;
    out.model_family       = info.model_arch;
    out.owned_by           = "magneto";
    out.max_model_len      = info.max_model_len;
    out.max_num_seqs       = info.max_num_seqs;
    out.prefill_chunk      = info.prefill_chunk;
    out.busy_chunk         = info.busy_chunk;
    out.spec_max_k         = eff_spec_k;
    out.tp_size            = info.tp_size > 0u ? info.tp_size : 1u;
    out.dp_size            = info.dp_size;
    out.ep_size            = info.ep_size;
    out.ssd_cache_on       = info.ssd_cache_on;
    out.auto_tune_json     = info.auto_tune_json;

    auto& f = out.extra_fields;
    f.push_back(str_field("model_arch", info.model_arch));
    f.push_back(str_field("model_type", info.model_type));
    f.push_back(str_field("device_name", info.device_name));
    f.push_back(str_field("gcn_arch", info.gcn_arch));
    f.push_back(raw_field("device_id", std::to_string(info.device_id)));
    f.push_back(raw_field("hip_graphs_enabled", info.hip_graphs_enabled ? "true" : "false"));
    if (!dflash_dir.empty()) f.push_back(str_field("dflash_model", dflash_dir));
    if (is_dflash) f.push_back(str_field("dflash_prec", dflash_prec));
    f.push_back(raw_field("dflash_tree", dflash_tree_on ? "true" : "false"));
    f.push_back(str_field("rocm_toolchain", meta.rocm_toolchain));
    return out;
}

class MagnetoEngineAdapter final : public armature::Engine {
public:
    MagnetoEngineAdapter(::magneto::Engine& eng, ServerLaunchMeta meta) : eng_(eng), meta_(std::move(meta)) {
        if (meta_.ssd_cache_dir.empty()) return;
        // A failed open leaves the registry usable: named handles then live in memory only.
        const Status st = server_cache_handles_.open(meta_.ssd_cache_dir);
        if (!st.ok()) std::fprintf(stderr, "magneto: warning: cache handle registry: %s\n", st.message.c_str());
    }

    std::string family() const override { return eng_.server_info().model_arch; }
    Status      start() override { return eng_.start(); }
    void        stop() override { eng_.stop(); }
    bool        is_ready() const noexcept override { return eng_.is_ready(); }

    Status submit(GenerationRequest req, TokenCallback on_event) override {
        return eng_.submit(std::move(req), std::move(on_event));
    }
    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens, uint32_t top_k,
                                PromptLogprobsResult* out) override {
        return eng_.eval_prompt_logprobs(prompt_tokens, top_k, out);
    }
    Status set_runtime_ab_flags(bool spec_enabled, bool head_screen_enabled, float cut_override) override {
        return eng_.set_runtime_ab_flags(spec_enabled, head_screen_enabled, cut_override);
    }
    armature::RuntimeAbFlags runtime_ab_flags() const override { return eng_.runtime_ab_flags(); }
    armature::cache::MorphSessionCorpus* morph_corpus() noexcept override { return eng_.morph_corpus(); }
    armature::cache::CacheHandleRegistry* cache_handles() noexcept override {
        armature::cache::CacheHandleRegistry* own = eng_.cache_handles();
        return own != nullptr ? own : &server_cache_handles_;
    }

    armature::PrometheusSnapshot metrics_snapshot() const override {
        ::magneto::PrometheusSnapshot snap = eng_.metrics_snapshot();
        if (snap.model_arch.empty()) {
            // Fall back to the engine's launch metadata so the arch gauge is never blank.
            snap.model_arch = eng_.server_info().model_arch;
        }
        return to_armature_metrics(snap);
    }
    std::vector<SlotStatus> slots_status() const override { return eng_.slots_status(); }
    armature::ServerInfo    server_info() const override { return to_armature_info(eng_.server_info(), meta_); }

private:
    ::magneto::Engine& eng_;
    ServerLaunchMeta meta_;
    armature::cache::CacheHandleRegistry server_cache_handles_;
};

armature::ServerLaunchMeta to_armature_meta(const ServerLaunchMeta& m) {
    armature::ServerLaunchMeta out;
    out.quant         = m.quant;
    out.spec_cut      = m.spec_cut;
    out.ssd_cache_dir = m.ssd_cache_dir;
    out.build_info    = m.build_info;
    return out;
}

// Splices `,<suffix>` before the closing `tail` of a successful JSON body (tail is "}" or "}]}").
void splice_before_tail(std::string* body, std::string_view tail, const std::string& suffix) {
    if (body->size() < tail.size() || body->compare(body->size() - tail.size(), tail.size(), tail) != 0) return;
    body->insert(body->size() - tail.size(), suffix);
}

} // namespace

std::string format_prometheus_metrics(const PrometheusSnapshot& snap) {
    return armature::format_prometheus_metrics(to_armature_metrics(snap));
}

struct OpenAiApiHandler::Impl {
    Impl(Engine& eng, const ITokenizer& tok, ServerLaunchMeta meta)
        : engine(eng),
          tok_view(tok),
          renderer(magneto::detail::make_foreign_renderer(tok.chat(), native_renderer(tok))),
          adapter(eng, meta),
          handler(adapter, tok_view.get(), *renderer,
                  [&tok](bool) -> std::unique_ptr<StreamDeltaParser> {
                      return tok.chat().make_stream_parser();
                  },
                  to_armature_meta(meta)) {
        handler.set_options_parser_factory(
            [&tok](const ChatRenderOptions& opts, bool) -> std::unique_ptr<StreamDeltaParser> {
                return tok.chat().make_stream_parser_for(opts);
            });
    }

    Engine&                                         engine;
    magneto::detail::ArmatureTokenizerView          tok_view;
    std::unique_ptr<armature::ChatTemplateRenderer> renderer;
    MagnetoEngineAdapter                            adapter;
    armature::server::OpenAiApiHandler              handler;
};

OpenAiApiHandler::OpenAiApiHandler(Engine& engine, const ITokenizer& tokenizer, ServerLaunchMeta launch_meta)
    : impl_(std::make_unique<Impl>(engine, tokenizer, std::move(launch_meta))) {}

OpenAiApiHandler::~OpenAiApiHandler() = default;

void OpenAiApiHandler::set_active_connections_source(std::function<uint32_t()> fn) {
    impl_->handler.set_active_connections_source(std::move(fn));
}

void OpenAiApiHandler::handle(const HttpRequest& req,
                              SseWriter* writer,
                              HttpResponse* out_resp,
                              bool* handled_via_writer) {
    struct AgpGuard {
        // Drop any parser stashed by `encode_chat` that an early return (HTTP 400) never collected, so it
        // cannot outlive the request on this worker thread while holding a reference to the tokenizer.
        ~AgpGuard() {
            (void)magneto::detail::take_pending_stream_parser();
        }
    } agp_guard;
    (void)magneto::detail::take_pending_stream_parser();
    impl_->handler.handle(req, writer, out_resp, handled_via_writer);
    if (*handled_via_writer || req.method != "GET" || out_resp->status != 200) return;

    // armature's `/v1/models` and `/props` carry no per-arch fields; magneto's contract adds them.
    if (req.path == "/v1/models" || req.path == "/models") {
        const ServerInfo info = impl_->engine.server_info();
        std::string extra = ",\"model_arch\":";
        magneto::detail::append_json_string(info.model_arch, &extra);
        extra.append(",\"model_type\":");
        magneto::detail::append_json_string(info.model_type, &extra);
        splice_before_tail(&out_resp->body, "}]}", extra);
    } else if (req.path == "/props") {
        const ServerInfo info = impl_->engine.server_info();
        std::string extra = ",\"model_arch\":";
        magneto::detail::append_json_string(info.model_arch, &extra);
        splice_before_tail(&out_resp->body, "}", extra);
    }
}

} // namespace magneto::server
