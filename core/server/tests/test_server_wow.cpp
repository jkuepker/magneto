// core/server/tests/test_server_wow.cpp — server-bridge and DP-router contract for the armature "wow" endpoints
// through `magneto::server::OpenAiApiHandler`: `/xray`, `x-armature-trace`, `/server_info` auto_tune,
// `/v1/corpus/*`, `/v1/cache/*` and `/v1/debug/verify-parity`.

#include "magneto/engine.hpp"
#include "magneto/tokenizer.hpp"
#include "../server_internal.hpp"
#include "../../runtime/dp_router_engine.hpp"
#include "server_test_util.hpp"

#include "armature/cache_handles.hpp"
#include "armature/morph_spec.hpp"

#include <simdjson.h>

#include <sys/socket.h>
#include <unistd.h>

#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace {

class MockEngine final : public magneto::Engine {
public:
    magneto::Status start() override { return magneto::Status::Ok(); }
    void            stop() override {}
    bool            is_ready() const noexcept override { return true; }
    magneto::Status submit(magneto::GenerationRequest req, magneto::TokenCallback cb) override {
        magneto::TokenStreamEvent ev;
        ev.token_ids                 = {'h', 'i'};
        ev.finish_reason             = magneto::FinishReason::Stop;
        ev.metrics.prompt_tokens     = uint32_t(req.prompt_tokens.size());
        ev.metrics.completion_tokens = 2u;
        if (flags.spec_enabled) {
            ev.metrics.spec_proposed = 4u;
            ev.metrics.spec_accepted = 2u;
            ev.metrics.spec_steps    = 1u;
        }
        cb(ev);
        return magneto::Status::Ok();
    }
    magneto::Status eval_prompt_logprobs(const std::vector<int32_t>&, uint32_t,
                                         magneto::PromptLogprobsResult*) override {
        return magneto::Status::Ok();
    }
    magneto::Status set_runtime_ab_flags(bool spec, bool head_screen, float cut) override {
        flags = {spec, head_screen, cut};
        ++flag_sets;
        return magneto::Status::Ok();
    }
    armature::RuntimeAbFlags runtime_ab_flags() const override { return flags; }
    armature::cache::MorphSessionCorpus*  morph_corpus() noexcept override { return corpus.get(); }
    armature::cache::CacheHandleRegistry* cache_handles() noexcept override { return registry; }
    magneto::PrometheusSnapshot metrics_snapshot() const override {
        magneto::PrometheusSnapshot s;
        s.model_arch   = "inkling2";
        s.spec_enabled = flags.spec_enabled;
        return s;
    }
    std::vector<magneto::SlotStatus> slots_status() const override { return {}; }
    magneto::ServerInfo              server_info() const override {
        magneto::ServerInfo i;
        i.model_id       = "m";
        i.model_arch     = "inkling2";
        i.model_type     = "inkling2_loop";
        i.gcn_arch       = "gfx1201";
        i.max_model_len  = 65536;
        i.auto_tune_json = auto_tune;
        return i;
    }

    armature::RuntimeAbFlags                             flags;
    int                                                  flag_sets = 0;
    std::unique_ptr<armature::cache::MorphSessionCorpus> corpus;
    armature::cache::CacheHandleRegistry*                registry = nullptr;
    std::string                                          auto_tune;
};

// Only the pure virtuals: exercises the `magneto::Engine` hook defaults.
class PlainEngine final : public magneto::Engine {
public:
    magneto::Status start() override { return magneto::Status::Ok(); }
    void            stop() override {}
    bool            is_ready() const noexcept override { return true; }
    magneto::Status submit(magneto::GenerationRequest, magneto::TokenCallback) override { return {}; }
    magneto::Status eval_prompt_logprobs(const std::vector<int32_t>&, uint32_t,
                                         magneto::PromptLogprobsResult*) override {
        return {};
    }
    magneto::Status set_runtime_ab_flags(bool, bool, float) override { return {}; }
    magneto::PrometheusSnapshot metrics_snapshot() const override {
        magneto::PrometheusSnapshot s;
        s.spec_enabled = true;
        return s;
    }
    std::vector<magneto::SlotStatus> slots_status() const override { return {}; }
    magneto::ServerInfo              server_info() const override { return {}; }
};

using Api = magneto::server::OpenAiApiHandler;

magneto::server::HttpResponse call(Api& api, const std::string& method, const std::string& path,
                                   const std::string& body = "", bool trace = false) {
    magneto::server::HttpRequest req;
    req.method = method;
    req.path   = path;
    req.body   = body;
    if (trace) req.headers["x-armature-trace"] = "live";
    magneto::server::HttpResponse resp;
    bool                          via_writer = false;
    api.handle(req, nullptr, &resp, &via_writer);
    return resp;
}

bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

bool is_json(const std::string& s) {
    simdjson::dom::parser  p;
    simdjson::dom::element el;
    return p.parse(s).get(el) == simdjson::SUCCESS;
}

const std::string kChat = R"({"model":"m","messages":[{"role":"user","content":"hello"}])";

// Streams one chat completion over a socketpair and returns the raw wire bytes.
std::string stream_chat(Api& api, bool trace) {
    int fds[2];
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    magneto::server::HttpRequest req;
    req.method = "POST";
    req.path   = "/v1/chat/completions";
    req.body   = kChat + ",\"stream\":true}";
    if (trace) req.headers["x-armature-trace"] = "live";
    std::string wire;
    {
        magneto::server::SseWriter    writer(fds[0], std::make_shared<std::atomic<bool>>(false), false);
        magneto::server::HttpResponse resp;
        bool                          via_writer = false;
        api.handle(req, &writer, &resp, &via_writer);
        CHECK(via_writer);
    }
    ::shutdown(fds[0], SHUT_WR);
    char    buf[4096];
    ssize_t n = 0;
    while ((n = ::read(fds[1], buf, sizeof(buf))) > 0) wire.append(buf, size_t(n));
    ::close(fds[0]);
    ::close(fds[1]);
    return wire;
}

void test_xray_and_server_info(Api& api, MockEngine& eng) {
    const auto x = call(api, "GET", "/xray");
    CHECK(x.status == 200 && x.content_type == "text/html; charset=utf-8");
    bool no_store = false;
    for (const auto& [k, v] : x.extra_headers) no_store |= (k == "Cache-Control" && v == "no-store");
    CHECK(no_store);
    CHECK(!x.body.empty() && !has(x.body, "http://") && !has(x.body, "https://"));

    CHECK(!has(call(api, "GET", "/server_info").body, "auto_tune"));
    eng.auto_tune = R"({"max_num_seqs":4})";
    const auto s  = call(api, "GET", "/server_info");
    CHECK(s.status == 200 && is_json(s.body));
    for (const char* needle : {R"("auto_tune":{"max_num_seqs":4})", R"("model_arch":"inkling2")",
                               R"("model_type":"inkling2_loop")", R"("gcn_arch":"gfx1201")",
                               R"("rocm_toolchain":"rocm10.2.0")"}) {
        CHECK(has(s.body, needle));
    }
}

void test_trace(Api& api, MockEngine& eng) {
    for (bool spec : {false, true}) {
        eng.flags.spec_enabled = spec;
        const auto plain       = call(api, "POST", "/v1/chat/completions", kChat + "}");
        CHECK(plain.status == 200 && !has(plain.body, "armature_trace"));
        const auto traced = call(api, "POST", "/v1/chat/completions", kChat + "}", true);
        CHECK(traced.status == 200 && is_json(traced.body));
        const std::string wire = stream_chat(api, true);
        CHECK(!has(stream_chat(api, false), "armature_trace"));
        for (const std::string& body : {traced.body, wire}) {
            CHECK(has(body, "\"armature_trace\""));
            for (const char* key : {"\"spec_proposed\"", "\"spec_accepted\"", "\"spec_steps\"",
                                    "\"spec_accept_rate\""}) {
                CHECK(has(body, key) == spec);
            }
        }
    }
    eng.flags = {};
}

void test_corpus(Api& api, MockEngine& eng) {
    const std::string body = R"({"texts":["the quick brown fox jumps"],"token_ids":[[1,2,3,4,5,6,7,8]]})";
    CHECK(has(call(api, "GET", "/v1/corpus/stats").body, "\"enabled\":false"));
    CHECK(call(api, "POST", "/v1/corpus/ingest", body).status == 501);

    eng.corpus = std::make_unique<armature::cache::MorphSessionCorpus>();
    CHECK(call(api, "POST", "/v1/corpus/ingest", body).status == 200);
    CHECK(eng.corpus->published_sequences() == 2u);
    const auto stats = call(api, "GET", "/v1/corpus/stats");
    CHECK(has(stats.body, "\"enabled\":true") && has(stats.body, "\"published_sequences\":2"));

    const auto capsule = call(api, "POST", "/v1/corpus/capsule/export", body);
    CHECK(capsule.status == 200 && capsule.content_type == "application/octet-stream");
    CHECK(call(api, "POST", "/v1/corpus/capsule/import", capsule.body).status == 200);
    CHECK(eng.corpus->published_sequences() == 4u);
    CHECK(call(api, "POST", "/v1/corpus/capsule/import", "garbage").status == 400);
    eng.corpus.reset();
}

const std::string kPin = R"({"name":"repo/main@v1","prompt":"hello world","note":"n"})";

void test_cache_handles(Api& api, const magneto::Tokenizer& tok, MockEngine& eng, const std::filesystem::path& dir) {
    // Without an SSD directory the bridge's registry is memory-only but live.
    CHECK(call(api, "POST", "/v1/cache/pin", kPin).status == 200);
    CHECK(has(call(api, "GET", "/v1/cache/handles").body, "repo/main@v1"));
    CHECK(call(api, "DELETE", "/v1/cache/repo/main@v1").status == 200);
    CHECK(call(api, "DELETE", "/v1/cache/repo/main@v1").status == 404);

    magneto::server::ServerLaunchMeta meta;
    meta.ssd_cache_dir = dir.string();
    {
        Api first(eng, tok, meta);
        CHECK(call(first, "POST", "/v1/cache/pin", kPin).status == 200);
    }
    {
        Api second(eng, tok, meta);
        CHECK(has(call(second, "GET", "/v1/cache/handles").body, "repo/main@v1"));
        CHECK(call(second, "DELETE", "/v1/cache/repo/main@v1").status == 200);
    }
    {
        Api third(eng, tok, meta);
        CHECK(!has(call(third, "GET", "/v1/cache/handles").body, "repo/main@v1"));
    }

    // A directory that cannot be created degrades to memory-only.
    meta.ssd_cache_dir = (dir / "handles.manifest" / "sub").string();
    {
        Api degraded(eng, tok, meta);
        CHECK(call(degraded, "POST", "/v1/cache/pin", kPin).status == 200);
    }

    // An engine-owned registry takes precedence over the bridge's.
    armature::cache::CacheHandleRegistry own;
    eng.registry = &own;
    CHECK(call(api, "POST", "/v1/cache/pin", kPin).status == 200);
    CHECK(own.list().size() == 1u);
    eng.registry = nullptr;
}

void test_verify_parity(Api& api, MockEngine& eng) {
    for (bool spec : {false, true}) {
        eng.flags     = {spec, false, 0.37f};
        eng.flag_sets = 0;
        const auto r  = call(api, "POST", "/v1/debug/verify-parity", kChat + ",\"max_tokens\":8}");
        CHECK(r.status == 200 && has(r.body, "\"parity\":true"));
        CHECK(eng.flag_sets == 3); // off, on, restore
        CHECK(eng.flags.spec_enabled == spec && !eng.flags.head_screen_enabled && eng.flags.cut_override == 0.37f);
    }
    eng.flags = {};
}

void test_dp_router(const magneto::Tokenizer& tok) {
    PlainEngine plain;
    CHECK(plain.runtime_ab_flags().spec_enabled && plain.runtime_ab_flags().head_screen_enabled);
    CHECK(plain.runtime_ab_flags().cut_override == -1.0f);
    CHECK(plain.morph_corpus() == nullptr && plain.cache_handles() == nullptr);

    armature::cache::CacheHandleRegistry own;
    for (size_t n : {size_t{1}, size_t{2}}) {
        std::vector<std::unique_ptr<magneto::Engine>> replicas;
        std::vector<MockEngine*>                      raw;
        for (size_t i = 0; i < n; ++i) {
            auto e       = std::make_unique<MockEngine>();
            e->corpus    = std::make_unique<armature::cache::MorphSessionCorpus>();
            e->registry  = &own;
            e->flags     = {i == 0u, i != 0u, i == 0u ? 0.37f : 0.5f};
            e->auto_tune = R"({"max_num_seqs":4})";
            raw.push_back(e.get());
            replicas.push_back(std::move(e));
        }
        std::unique_ptr<magneto::DpRouterEngine> dp;
        CHECK(magneto::DpRouterEngine::create_from_replicas(std::move(replicas), &dp).ok());
        if (!dp) return;
        const armature::RuntimeAbFlags f = dp->runtime_ab_flags();
        CHECK(f.spec_enabled && !f.head_screen_enabled && f.cut_override == 0.37f);
        CHECK(dp->morph_corpus() == (n == 1u ? raw[0]->corpus.get() : nullptr));
        CHECK(dp->cache_handles() == (n == 1u ? &own : nullptr));
        CHECK(dp->server_info().auto_tune_json == raw[0]->auto_tune);

        Api api(*dp, tok);
        CHECK(call(api, "POST", "/v1/corpus/ingest", R"({"token_ids":[[1,2,3]]})").status == (n == 1u ? 200 : 501));
        // With several replicas the bridge's own registry serves the handle endpoints.
        CHECK(call(api, "POST", "/v1/cache/pin", kPin).status == 200);
        CHECK(own.list().size() == 1u);
    }
}

} // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("magneto_wow_" + std::to_string(::getpid()));
    {
        const auto tok = make_tokenizer(dir / "tok");
        if (tok) {
            MockEngine eng;
            Api        api(eng, *tok);
            test_xray_and_server_info(api, eng);
            test_trace(api, eng);
            test_corpus(api, eng);
            test_cache_handles(api, *tok, eng, dir / "ssd");
            test_verify_parity(api, eng);
            test_dp_router(*tok);
        }
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    if (g_fail != 0) {
        std::fprintf(stderr, "test_server_wow: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::puts("test_server_wow: all checks passed");
    return 0;
}
