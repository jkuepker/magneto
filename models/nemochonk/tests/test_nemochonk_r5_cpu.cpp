// models/nemochonk/tests/test_nemochonk_r5_cpu.cpp — Round 5 targeted regression + deterministic-seed
// randomized property tests for NemoChonkEngine step-error termination & slot/spec-lease cleanup
// (pure C++20 CPU, zero HIP headers).

#include "nemochonk_r5_helpers.hpp"

#include "magneto/engine.hpp"
#include "magneto/types.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::nemochonk;

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

struct MockSeq {
    uint32_t     slot          = 0;
    bool         active        = false;
    bool         prefilling    = false;
    bool         spec_leased   = false;
    uint32_t     ndraft        = 0;
    bool         slot_freed    = false;
    uint32_t     finish_calls  = 0;
    FinishReason finish_reason = FinishReason::None;
    std::string  finish_error;
};

struct MockEngine {
    std::vector<MockSeq> seqs;
    uint32_t             active_count      = 0;
    uint32_t             leased_spec_count = 0;
    uint32_t             free_slot_calls   = 0;

    explicit MockEngine(uint32_t n_slots) : seqs(n_slots) {
        for (uint32_t i = 0; i < n_slots; ++i) seqs[i].slot = i;
    }

    void activate(uint32_t slot, bool prefilling, bool with_spec, uint32_t ndraft) {
        MockSeq& s    = seqs[slot];
        s.active      = true;
        s.prefilling  = prefilling;
        s.spec_leased = with_spec;
        s.ndraft      = ndraft;
        s.slot_freed  = false;
        ++active_count;
        if (with_spec) ++leased_spec_count;
    }

    void release_spec(MockSeq& s) {
        s.ndraft = 0u;
        if (s.spec_leased) {
            s.spec_leased = false;
            --leased_spec_count;
        }
    }

    void finish_error(MockSeq& s, const Status& err) {
        CHECK(s.active);
        s.active        = false;
        s.slot_freed    = true;
        s.finish_reason = FinishReason::Error;
        s.finish_error  = err.message;
        ++s.finish_calls;
        --active_count;
        ++free_slot_calls;
    }
};

void test_targeted_run_mtp_error_terminates_and_releases_slots() {
    // Regression 1: Decode batch where `run_mtp_lazy` / `run_mtp` fails for slots 1 and 3
    // while slot 2 is an unaffected prefilling slot and slot 0 is already inactive.
    MockEngine eng(4);
    eng.activate(1, /*prefilling=*/false, /*with_spec=*/true, /*ndraft=*/3);
    eng.activate(2, /*prefilling=*/true,  /*with_spec=*/false, /*ndraft=*/0);
    eng.activate(3, /*prefilling=*/false, /*with_spec=*/true, /*ndraft=*/2);

    const Status err = Status::Err(ErrorCode::BackendError, "injected run_mtp_lazy failure");
    // Include duplicate pointer and inactive pointer to verify idempotence & null safety.
    std::vector<MockSeq*> affected = {&eng.seqs[0], nullptr, &eng.seqs[1], &eng.seqs[3], &eng.seqs[1]};

    const uint32_t terminated = nc_fail_affected_seqs(
        affected, err,
        [](const MockSeq& s) { return s.active; },
        [&](MockSeq& s) { eng.release_spec(s); },
        [&](MockSeq& s, const Status& st) { eng.finish_error(s, st); });

    CHECK(terminated == 2u);
    CHECK(eng.active_count == 1u);
    CHECK(eng.leased_spec_count == 0u);
    CHECK(!eng.seqs[1].active && eng.seqs[1].slot_freed && eng.seqs[1].ndraft == 0u);
    CHECK(eng.seqs[1].finish_calls == 1u && eng.seqs[1].finish_reason == FinishReason::Error);
    CHECK(eng.seqs[1].finish_error == err.message);
    CHECK(!eng.seqs[3].active && eng.seqs[3].slot_freed && eng.seqs[3].ndraft == 0u);
    CHECK(eng.seqs[3].finish_calls == 1u && eng.seqs[3].finish_reason == FinishReason::Error);
    CHECK(eng.seqs[3].finish_error == err.message);
    // Unaffected prefill slot 2 remains alive while terminated > 0 so nc_recover_step_error is a no-op.
    CHECK(eng.seqs[2].active && eng.seqs[2].finish_calls == 0u);
    const uint32_t recovered = nc_recover_step_error(
        err, terminated, eng.seqs,
        [](const MockSeq& s) { return s.active; },
        [&](MockSeq& s) { eng.release_spec(s); },
        [&](MockSeq& s, const Status& st) { eng.finish_error(s, st); });
    CHECK(recovered == 0u);
    CHECK(eng.seqs[2].active);

    // Regression 2: Unattributed step() failure (terminated_in_step == 0) must drain ALL remaining
    // active sequences so worker_loop never spins and zero waiters hang.
    const Status fatal = Status::Err(ErrorCode::BackendError, "unattributed step error");
    const uint32_t rec2 = nc_recover_step_error(
        fatal, /*terminated_in_step=*/0u, eng.seqs,
        [](const MockSeq& s) { return s.active; },
        [&](MockSeq& s) { eng.release_spec(s); },
        [&](MockSeq& s, const Status& st) { eng.finish_error(s, st); });
    CHECK(rec2 == 1u);
    CHECK(eng.active_count == 0u);
    CHECK(eng.leased_spec_count == 0u);
    CHECK(!eng.seqs[2].active && eng.seqs[2].finish_reason == FinishReason::Error);
    CHECK(eng.seqs[2].finish_error == fatal.message);

    // Regression 3: Status::Ok() must never terminate any sequence.
    eng.activate(0, false, true, 1);
    std::vector<MockSeq*> ok_affected = {&eng.seqs[0]};
    CHECK(nc_fail_affected_seqs(
              ok_affected, Status::Ok(),
              [](const MockSeq& s) { return s.active; },
              [&](MockSeq& s) { eng.release_spec(s); },
              [&](MockSeq& s, const Status& st) { eng.finish_error(s, st); }) == 0u);
    CHECK(nc_recover_step_error(
              Status::Ok(), 0u, eng.seqs,
              [](const MockSeq& s) { return s.active; },
              [&](MockSeq& s) { eng.release_spec(s); },
              [&](MockSeq& s, const Status& st) { eng.finish_error(s, st); }) == 0u);
    CHECK(eng.active_count == 1u && eng.leased_spec_count == 1u);
}

void test_property_step_error_cleanup_1000_trials() {
    std::mt19937 rng(0x4E435235u);
    const ErrorCode codes[] = {
        ErrorCode::BackendError,
        ErrorCode::OutOfMemory,
        ErrorCode::InvalidArgument,
        ErrorCode::IoError,
        ErrorCode::Busy,
    };

    for (uint32_t trial = 0; trial < 1000u; ++trial) {
        const uint32_t n_slots = 1u + (rng() % 16u);
        MockEngine     eng(n_slots);

        std::vector<bool> was_active(n_slots, false);
        std::vector<bool> in_affected(n_slots, false);
        std::vector<MockSeq*> affected;

        for (uint32_t s = 0; s < n_slots; ++s) {
            if ((rng() % 10u) < 7u) {
                const bool pf       = (rng() % 3u) == 0u;
                const bool spec     = !pf && ((rng() % 2u) == 0u);
                const uint32_t nd   = spec ? (rng() % 4u) : 0u;
                eng.activate(s, pf, spec, nd);
                was_active[s] = true;
            }
        }

        const bool unattributed = (rng() % 4u) == 0u;
        if (!unattributed) {
            for (uint32_t s = 0; s < n_slots; ++s) {
                if ((rng() % 2u) == 0u) {
                    affected.push_back(&eng.seqs[s]);
                    if (was_active[s]) in_affected[s] = true;
                    // Randomly inject duplicate pointer to test deduplication.
                    if ((rng() % 5u) == 0u) affected.push_back(&eng.seqs[s]);
                }
            }
            if ((rng() % 5u) == 0u) affected.push_back(nullptr);
        }

        const Status err = Status::Err(codes[rng() % (sizeof(codes) / sizeof(codes[0]))],
                                       "trial_" + std::to_string(trial));

        const uint32_t term = nc_fail_affected_seqs(
            affected, err,
            [](const MockSeq& s) { return s.active; },
            [&](MockSeq& s) { eng.release_spec(s); },
            [&](MockSeq& s, const Status& st) { eng.finish_error(s, st); });

        const uint32_t rec = nc_recover_step_error(
            err, term, eng.seqs,
            [](const MockSeq& s) { return s.active; },
            [&](MockSeq& s) { eng.release_spec(s); },
            [&](MockSeq& s, const Status& st) { eng.finish_error(s, st); });

        uint32_t expected_term = 0u;
        for (uint32_t s = 0; s < n_slots; ++s) {
            if (in_affected[s]) ++expected_term;
        }
        CHECK(term == expected_term);

        if (expected_term == 0u) {
            // Defense-in-depth must have cleaned up every active slot -> active_count == 0 & 0 leaked spec leases!
            uint32_t total_active = 0u;
            for (uint32_t s = 0; s < n_slots; ++s) {
                if (was_active[s]) ++total_active;
            }
            CHECK(rec == total_active);
            CHECK(eng.active_count == 0u);
            CHECK(eng.leased_spec_count == 0u);
        } else {
            CHECK(rec == 0u);
            for (uint32_t s = 0; s < n_slots; ++s) {
                const MockSeq& ms = eng.seqs[s];
                if (in_affected[s]) {
                    CHECK(!ms.active);
                    CHECK(!ms.spec_leased);
                    CHECK(ms.ndraft == 0u);
                    CHECK(ms.slot_freed);
                    CHECK(ms.finish_calls == 1u);
                    CHECK(ms.finish_reason == FinishReason::Error);
                    CHECK(ms.finish_error == err.message);
                } else if (was_active[s]) {
                    CHECK(ms.active);
                    CHECK(ms.finish_calls == 0u);
                } else {
                    CHECK(!ms.active);
                    CHECK(ms.finish_calls == 0u);
                }
            }
        }
    }
}

} // namespace

int main() {
    test_targeted_run_mtp_error_terminates_and_releases_slots();
    test_property_step_error_cleanup_1000_trials();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_nemochonk_r5_cpu: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_r5_cpu: PASS\n");
    return 0;
}
