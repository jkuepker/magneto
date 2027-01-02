// models/inkling2/tests/test_inkling_r6_lifecycle_cpu.cpp — shutdown / admission, json_schema fail-closed, min_tokens and
// logit_bias limits of InklingEngine, on the real scheduler + KVCacheManager over a fake device (pure CPU, zero HIP headers).

#include "../../../core/cache/tests/fake_hip.hpp"
#include "inkling_lifecycle.hpp"
#include "inkling_safety_helpers.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::inkling2;
using magneto::testing::FakeHipDevice;

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

struct SchedRig {
    FakeHipDevice                                      dev;
    EngineConfig                                       cfg;
    std::unique_ptr<KVCacheManager>                    kv;
    std::unique_ptr<cache::ContinuousBatchScheduler>   sched;

    explicit SchedRig(uint32_t slots) {
        cfg.max_num_seqs          = slots;
        cfg.max_model_len         = 256;
        cfg.kv_page_tokens        = 16;
        cfg.kv_dtype              = KVDtype::WHT_KQ8B16_VQ4B32;
        cfg.kv_budget_mb          = 16;
        cfg.enable_prefix_cache   = false;
        cfg.enable_ring_snapshots = false;
        cfg.skip_unused_mtp       = true;
        cfg.spec.mode             = SpecMode::Off;
        CHECK(KVCacheManager::create(dev, cfg, Hash256{}, &kv).ok());
        sched = std::make_unique<cache::ContinuousBatchScheduler>(cfg, *kv, dev.compute_stream());
        sched->set_eos_token_ids({1});
    }

    // One engine step without a GPU: every scheduled task yields `tok`.
    void step(int32_t tok, std::vector<uint32_t>* seen_min_tokens = nullptr) {
        cache::SchedulerStepPlan plan;
        if (!sched->schedule_next_step(&plan).ok()) return;
        for (const auto& p : plan.prefill_tasks) {
            (void)sched->complete_prefill_chunk(p.slot_id, p.chunk_tokens, p.is_final_chunk ? tok : -1, false);
        }
        for (const auto& d : plan.decode_tasks) {
            if (seen_min_tokens != nullptr) seen_min_tokens->push_back(d.sampling.min_tokens);
            (void)sched->commit_decode_tokens(d.slot_id, &tok, 1u);
        }
    }
};

// stop() at a random moment while 4 threads submit: every accepted request gets exactly one terminal event, every later
// submit is refused, and no KV slot or page stays allocated.
void test_stop_delivers_every_terminal_event() {
    std::mt19937 seeds(0x57095709u);
    for (int round = 0; round < 12; ++round) {
        constexpr int                       kThreads = 4, kPerThread = 50;
        SchedRig                            rig(4);
        SubmitGate                          gate;
        std::atomic<bool>                   stop{false};
        std::atomic<int>                    accepted{0}, refused{0}, cancelled{0};
        std::vector<std::atomic<int>>       terminals(kThreads * kPerThread);
        std::vector<std::atomic<bool>>      was_accepted(kThreads * kPerThread);
        std::vector<std::shared_ptr<std::atomic<bool>>> flags;
        for (int i = 0; i < kThreads * kPerThread; ++i) flags.push_back(std::make_shared<std::atomic<bool>>(false));

        CHECK(gate.admit([] { return Status::Ok(); }).code == ErrorCode::Busy);   // not started yet
        gate.open();
        std::thread worker([&] {
            while (!stop.load()) rig.step(7);
        });
        std::vector<std::thread> clients;
        for (int t = 0; t < kThreads; ++t) {
            clients.emplace_back([&, t, seed = seeds()] {
                std::mt19937 rng(seed);
                for (int i = 0; i < kPerThread; ++i) {
                    const int         id = t * kPerThread + i;
                    GenerationRequest req;
                    req.request_id          = static_cast<uint64_t>(id) + 1u;
                    req.prompt_tokens       = std::vector<int32_t>(1u + rng() % 40u, 9);
                    req.sampling.max_tokens = 1u + rng() % 64u;
                    req.cancel_flag         = flags[size_t(id)];
                    const Status st = gate.admit([&] {
                        return rig.sched->enqueue(std::move(req), [&, id](const TokenStreamEvent& ev) {
                            if (ev.finish_reason == FinishReason::None) return;
                            terminals[size_t(id)].fetch_add(1);
                            if (ev.finish_reason == FinishReason::Cancelled) cancelled.fetch_add(1);
                        });
                    });
                    CHECK(st.ok() || st.code == ErrorCode::Busy);
                    was_accepted[size_t(id)].store(st.ok());
                    (st.ok() ? accepted : refused).fetch_add(1);
                }
            });
        }
        while (accepted.load() < 20 + round * 10) std::this_thread::yield();

        // InklingEngine::stop() order.
        gate.close();
        stop.store(true);
        worker.join();
        for (auto& f : flags) f->store(true);
        CHECK(drain_cancelled_requests(*rig.sched));
        const int after_drain = accepted.load();
        for (auto& c : clients) c.join();

        CHECK(accepted.load() + refused.load() == kThreads * kPerThread);
        CHECK(after_drain <= accepted.load());
        for (size_t i = 0; i < terminals.size(); ++i) CHECK(terminals[i].load() == (was_accepted[i].load() ? 1 : 0));
        CHECK(!rig.sched->has_work());
        CHECK(rig.kv->pages_used() == 0u);
        CHECK(gate.admit([] { return Status::Ok(); }).code == ErrorCode::Busy);
    }
}

// Deterministic part: active and waiting requests are both cancelled, without planning any GPU work afterwards.
void test_drain_active_and_waiting() {
    SchedRig         rig(2);
    std::vector<int> cancelled(6, 0);
    auto             flag = std::make_shared<std::atomic<bool>>(false);
    for (size_t i = 0; i < cancelled.size(); ++i) {
        GenerationRequest req;
        req.request_id          = i + 1u;
        req.prompt_tokens       = {5, 6, 7};
        req.sampling.max_tokens = 100;
        req.cancel_flag         = flag;
        CHECK(rig.sched->enqueue(std::move(req), [&cancelled, i](const TokenStreamEvent& ev) {
            if (ev.finish_reason == FinishReason::Cancelled) ++cancelled[i];
        }).ok());
    }
    rig.step(7);
    CHECK(rig.sched->num_running() == 2u && rig.sched->num_waiting() == 4u);
    flag->store(true);
    CHECK(drain_cancelled_requests(*rig.sched));
    for (int c : cancelled) CHECK(c == 1);
}

// min_tokens = N: N stop tokens in a row do not end the request, stop token N + 1 does (custom stop id and EOS).
void test_min_tokens_contract() {
    for (uint32_t n : {0u, 1u, 2u, 5u, 17u}) {
        for (int32_t stop_tok : {1, 42}) {
            SchedRig          rig(1);
            uint32_t          delivered = 0;
            FinishReason      fr        = FinishReason::None;
            GenerationRequest req;
            req.request_id              = 1;
            req.prompt_tokens           = {5, 6, 7};
            req.sampling.max_tokens     = 64;
            req.sampling.min_tokens     = n;
            req.sampling.stop_token_ids = {42};
            CHECK(rig.sched->enqueue(std::move(req), [&](const TokenStreamEvent& ev) {
                delivered += static_cast<uint32_t>(ev.token_ids.size());
                fr = ev.finish_reason;
            }).ok());
            std::vector<uint32_t> seen;
            for (int i = 0; i < 80 && rig.sched->has_work(); ++i) rig.step(stop_tok, &seen);
            CHECK(fr == FinishReason::Stop);
            CHECK(delivered == n + 1u);
            for (uint32_t v : seen) CHECK(v == n);   // the samplers see the caller's value
        }
    }

    // Verify-step masks against the per-row rule.
    std::mt19937 rng(0x3170C3u);
    for (int t = 0; t < 20000; ++t) {
        const uint32_t gen = rng() % 40u, min_tok = rng() % 48u, room = rng() % 16u;
        uint32_t       masked = 0;
        const uint32_t rows   = 1u + room;
        for (uint32_t i = 0; i < rows; ++i) masked += inkling_stop_allowed(gen + i, min_tok) ? 0u : 1u;
        CHECK(inkling_min_tokens_masks_all(gen, rows, min_tok) == (masked == rows));
        CHECK(inkling_min_tokens_straddles(gen, rows, min_tok) == (masked != 0u && masked != rows));
        const uint32_t k = inkling_min_tokens_draft_room(gen, room, min_tok, false);
        CHECK(k <= room && !inkling_min_tokens_straddles(gen, 1u + k, min_tok));
        CHECK(k == room || inkling_min_tokens_straddles(gen, 2u + k, min_tok));   // maximal
        CHECK(inkling_min_tokens_draft_room(gen, room, min_tok, true) == room);
    }
}

// Printable-ASCII tokenizer: id = byte.
class AsciiTokenizer final : public ITokenizer {
public:
    uint32_t                 vocab_size() const noexcept override { return 128u; }
    std::span<const int32_t> eos_token_ids() const noexcept override { return eos_; }
    int32_t                  pad_token_id() const noexcept override { return 0; }
    Status encode(std::string_view text, bool, std::vector<int32_t>* out) const override {
        out->assign(text.begin(), text.end());
        return Status::Ok();
    }
    std::string decode(std::span<const int32_t> ids, bool) const override {
        return std::string(ids.begin(), ids.end());
    }
    std::string token_piece(int32_t id) const override { return std::string(1u, static_cast<char>(id)); }
    const IChatEncoder& chat() const noexcept override { return chat_; }

private:
    class NoChat final : public IChatEncoder {
    public:
        Status render(const std::vector<ChatMessage>&, const ChatRenderOptions&, std::vector<int32_t>*) const override {
            return Status::Err(ErrorCode::Unsupported, "no chat");
        }
        std::unique_ptr<StreamDeltaParser> make_stream_parser() const override { return nullptr; }
    };
    std::array<int32_t, 1> eos_{1};
    NoChat                 chat_;
};

void test_json_schema_fails_closed() {
    const AsciiTokenizer                   tok;
    std::shared_ptr<JsonSchemaGrammar>     g;
    std::shared_ptr<ReasoningStreamParser> r;
    const std::string                      good = R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})";

    CHECK(compile_request_grammar(nullptr, "", &g, &r).ok() && !g && !r);
    CHECK(compile_request_grammar(nullptr, good, &g, &r).code == ErrorCode::Unsupported && !g && !r);
    CHECK(compile_request_grammar(&tok, good, &g, &r).ok() && g && r);
    for (const char* bad : {"{", "not json", R"({"type":"object")", R"({"$ref":"#/$defs/missing"})"}) {
        CHECK(!compile_request_grammar(&tok, bad, &g, &r).ok());
        CHECK(!g && !r);
    }
}

} // namespace

int main() {
    static_assert(kInklingMaxLogitBias == 1024u);   // armature's OpenAI API accepts up to 1024 entries
    test_drain_active_and_waiting();
    test_stop_delivers_every_terminal_event();
    test_min_tokens_contract();
    test_json_schema_fails_closed();
    if (g_fail != 0) return 1;
    std::puts("test_inkling_r6_lifecycle_cpu: OK");
    return 0;
}
