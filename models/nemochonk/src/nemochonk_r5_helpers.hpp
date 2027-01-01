#pragma once

// models/nemochonk/src/nemochonk_r5_helpers.hpp — Pure C++20 Round 5 error-termination & slot-cleanup
// helpers for NemoChonkEngine (zero HIP headers):
//   - Guarantees that any fallible step sub-operation (`run_mtp_lazy`, `run_mtp`, or an unhandled
//     `step()` error) cleanly releases spec leases, clears pending drafts, and terminates every
//     affected active sequence with `FinishReason::Error` so zero waiters hang and zero slots leak.

#include "magneto/types.hpp"

#include <cstdint>

namespace magneto::nemochonk {

// Terminates all affected active sequences whenever a fallible step sub-operation (`run_mtp_lazy`,
// `run_mtp`, etc.) returns a non-OK status.
// Deduplicates duplicate sequence pointers via `is_active(*s)` (each active sequence is released
// and finished at most once). Calls `release_spec(*s)` before `finish_seq(*s, err)`.
// Returns the number of sequences terminated.
template <class SeqPtrRange, class IsActiveFn, class ReleaseSpecFn, class FinishFn>
inline uint32_t nc_fail_affected_seqs(const SeqPtrRange& affected,
                                      const Status&      err,
                                      IsActiveFn&&       is_active,
                                      ReleaseSpecFn&&    release_spec,
                                      FinishFn&&         finish_seq) {
    if (err.ok()) return 0u;
    uint32_t terminated = 0u;
    for (auto* s : affected) {
        if (s == nullptr || !is_active(*s)) continue;
        release_spec(*s);
        finish_seq(*s, err);
        ++terminated;
    }
    return terminated;
}

// Defense-in-depth fallback for `worker_loop()`: if `step()` returns a non-OK status without
// having already terminated at least one sequence (`terminated_in_step == 0u`), terminates all
// remaining active sequences so callers never hang and the worker never spins infinitely.
template <class SeqRange, class IsActiveFn, class ReleaseSpecFn, class FinishFn>
inline uint32_t nc_recover_step_error(const Status&   step_status,
                                      uint32_t        terminated_in_step,
                                      SeqRange&       all_seqs,
                                      IsActiveFn&&    is_active,
                                      ReleaseSpecFn&& release_spec,
                                      FinishFn&&      finish_seq) {
    if (step_status.ok() || terminated_in_step > 0u) return 0u;
    uint32_t terminated = 0u;
    for (auto& s : all_seqs) {
        if (!is_active(s)) continue;
        release_spec(s);
        finish_seq(s, step_status);
        ++terminated;
    }
    return terminated;
}

} // namespace magneto::nemochonk
