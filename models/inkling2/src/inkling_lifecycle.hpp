#pragma once

// models/inkling2/src/inkling_lifecycle.hpp — Pure C++20 request admission / shutdown helpers for InklingEngine
// (zero HIP headers):
//   - SubmitGate: admission is atomic with respect to `stop()`, so no request can slip in behind the shutdown drain.
//   - drain_cancelled_requests: one terminal event for every request the scheduler still owns.
//   - compile_request_grammar: fail-closed JSON-Schema compilation.

#include "magneto/tokenizer.hpp"
#include "magneto/types.hpp"

#include "../../../core/runtime/scheduler.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace magneto::inkling2 {

// `admit(fn)` runs `fn` (which enqueues the request) only while the gate is open. `close()` returns once every admission
// already inside has finished; later ones get Busy. Do not call `close()` from inside `fn`.
class SubmitGate {
public:
    void open() {
        std::lock_guard<std::mutex> lk(mu_);
        open_ = true;
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        open_ = false;
    }
    template <typename Fn>
    Status admit(Fn&& fn) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_) return Status::Err(ErrorCode::Busy, "Engine is not running");
        return std::forward<Fn>(fn)();
    }

private:
    std::mutex mu_;
    bool       open_ = false;
};

// Finishes every request the scheduler still owns with FinishReason::Cancelled and releases its KV slot. Preconditions:
// the cancel flag of every outstanding request is set, and no other thread drives the scheduler or submits to it. A pass
// cancels all active slots and then every waiting entry, without planning GPU work; more than one is only a safety margin.
// Returns false when the scheduler still holds work afterwards.
inline bool drain_cancelled_requests(cache::ContinuousBatchScheduler& sched) {
    cache::SchedulerStepPlan plan;
    for (int pass = 0; pass < 4 && sched.has_work(); ++pass) {
        (void)sched.schedule_next_step(&plan);
    }
    return !sched.has_work();
}

// Compiles `json_schema` for one request. An empty schema leaves both outputs null and succeeds; anything that would leave
// the request unconstrained (no tokenizer, invalid schema, no stream parser to track the content channel) is an error.
inline Status compile_request_grammar(const ITokenizer* tokenizer, const std::string& json_schema,
                                      std::shared_ptr<JsonSchemaGrammar>*     out_grammar,
                                      std::shared_ptr<ReasoningStreamParser>* out_reasoning) {
    out_grammar->reset();
    out_reasoning->reset();
    if (json_schema.empty()) return Status::Ok();
    if (tokenizer == nullptr) {
        return Status::Err(ErrorCode::Unsupported, "json_schema requires a tokenizer, but none is loaded");
    }
    std::unique_ptr<JsonSchemaGrammar> g;
    if (Status st = JsonSchemaGrammar::compile(*tokenizer, json_schema, &g); !st.ok()) {
        return Status::Err(st.code, "json_schema rejected: " + st.message);
    }
    std::unique_ptr<ReasoningStreamParser> r = ReasoningStreamParser::create(*tokenizer);
    if (!g || !r) return Status::Err(ErrorCode::Unsupported, "json_schema constrained decoding is unavailable");
    *out_grammar   = std::move(g);
    *out_reasoning = std::move(r);
    return Status::Ok();
}

} // namespace magneto::inkling2
