#pragma once

// models/nemochonk/src/nemochonk_r4_helpers.hpp — Pure C++20 Round 4 safety & parity helpers for NemoChonk
// (zero HIP headers):
//   1. Prompt & vocab bounds validation (`submit` and `eval_prompt_logprobs`).
//   2. NaN/+Inf-safe host sampling, prompt logprobs, and TP=2 rank-0/rank-1 argmax merge.
//   3. `moe_routed` per-subchunk `mxfp4_moe_small_dedup_supported(sn, E, kk)` guard (`sn == 1` crash fix).
//   4. `run_mtp_lazy` `>16`-row KV-only sub-batch slicer (`<= min(16, max_tokens)` per sub-batch, exact
//      `(pos0 + off, stash_off, stash_rows, h_row)` slicing).
//   5. `PACKED_PREFILL` deterministic burst-wait helper (0 ms when inflight counters are 0) and
//      per-sequence row-invariant small-projection dispatch planner (`v.gdp_w_db`, `v.moe_gate`, `v.idx_weights_proj`).

#include "nemochonk_dsa_moe.hpp"
#include "nemochonk_linear.hpp"
#include "nemochonk_r1_helpers.hpp"
#include "nemochonk_spec_helpers.hpp"

#include "magneto/engine.hpp"
#include "magneto/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace magneto::nemochonk {

// =========================================================================================================
// 1. Prompt & Vocab Validation
// =========================================================================================================
inline Status nc_validate_prompt_tokens(std::span<const int32_t> prompt_tokens, uint32_t vocab_size,
                                        uint32_t max_model_len, bool allow_exact_max_len,
                                        const char* context = "nemochonk_engine") {
    if (prompt_tokens.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, std::string(context) + ": prompt_tokens cannot be empty");
    }
    const bool overflow = allow_exact_max_len ? (prompt_tokens.size() > max_model_len)
                                              : (prompt_tokens.size() >= max_model_len);
    if (overflow) {
        return Status::Err(ErrorCode::ContextOverflow, std::string(context) + ": prompt exceeds max_model_len");
    }
    for (int32_t t : prompt_tokens) {
        if (t < 0 || static_cast<uint32_t>(t) >= vocab_size) {
            return Status::Err(ErrorCode::InvalidArgument,
                               std::string(context) + ": prompt token id out of range");
        }
    }
    return Status::Ok();
}

// =========================================================================================================
// 2. NaN/+Inf-Safe Logit Sanitization, TP=2 Argmax Merge, Logprobs & Sampling
// =========================================================================================================
// Note: `nc_sane_logit(float)` (NaN -> -inf) is defined in `nemochonk_spec_helpers.hpp`.

inline int32_t nc_greedy_valid_argmax(std::span<const float> lg) noexcept {
    const uint32_t V = static_cast<uint32_t>(lg.size());
    if (V == 0u) return 0;

    bool    have_fin = false;
    float   best_fin = -std::numeric_limits<float>::infinity();
    int32_t fin_id   = 0;

    bool    have_any = false;
    float   best_any = -std::numeric_limits<float>::infinity();
    int32_t any_id   = 0;

    for (uint32_t i = 0u; i < V; ++i) {
        const float v = lg[i];
        if (std::isfinite(v)) {
            if (!have_fin || v > best_fin) {
                have_fin = true;
                best_fin = v;
                fin_id   = static_cast<int32_t>(i);
            }
        } else if (!std::isnan(v)) {
            if (!have_any || v > best_any) {
                have_any = true;
                best_any = v;
                any_id   = static_cast<int32_t>(i);
            }
        }
    }
    if (have_fin) return fin_id;
    if (have_any) return any_id;
    return 0;
}

// Per-rank argmax candidate (ranks ordered ascending in vocab_begin, so ties keep the lower global_id).
struct NcRankArgmax {
    int32_t global_id = 0;
    float   val       = -std::numeric_limits<float>::infinity();
};

// Merges TP per-rank argmax candidates without allowing a NaN on rank 0 to latch and beat a finite
// logit on rank 1. NaN maps to -inf; ties go to the earlier rank (lower global_id).
inline int32_t nc_merge_tp_argmax(std::span<const NcRankArgmax> ranks) noexcept {
    if (ranks.empty()) return 0;
    float   best = -std::numeric_limits<float>::infinity();
    int32_t arg  = ranks[0].global_id;
    bool    have = false;
    for (const NcRankArgmax& c : ranks) {
        const float v = nc_sane_logit(c.val);
        if (!have || v > best) {
            best = v;
            arg  = c.global_id;
            have = true;
        }
    }
    return arg;
}

// Top-K log-softmax entries (+ actual token when outside top-K), ties -> lower id.
// Sanitizes NaN -> -inf before sorting/mx/lse and handles +Inf / all-(-Inf/NaN) rows without NaN.
inline void nc_append_logprob_entries(std::span<const float> lg, uint32_t top_k, int32_t target,
                                      std::vector<LogprobEntry>* out) {
    if (!out || lg.empty()) return;
    const size_t V         = lg.size();
    float        max_v     = -std::numeric_limits<float>::infinity();
    uint32_t     n_pos_inf = 0u;
    for (size_t i = 0u; i < V; ++i) {
        const float sv = nc_sane_logit(lg[i]);
        if (std::isinf(sv) && sv > 0.0f) {
            ++n_pos_inf;
            max_v = sv;
        } else if (std::isfinite(sv) && sv > max_v) {
            max_v = sv;
        }
    }

    double lse           = std::numeric_limits<double>::quiet_NaN();
    double pos_inf_lprob = 0.0;
    if (n_pos_inf > 0u) {
        pos_inf_lprob = -std::log(static_cast<double>(n_pos_inf));
    } else if (std::isfinite(max_v)) {
        double s = 0.0;
        for (size_t i = 0u; i < V; ++i) {
            const float sv = nc_sane_logit(lg[i]);
            if (std::isfinite(sv)) {
                s += std::exp(static_cast<double>(sv) - static_cast<double>(max_v));
            }
        }
        if (s > 0.0 && std::isfinite(s)) {
            lse = static_cast<double>(max_v) + std::log(s);
        }
    }

    auto logprob_of = [&](float sv) noexcept -> float {
        if (n_pos_inf > 0u) {
            return (std::isinf(sv) && sv > 0.0f) ? static_cast<float>(pos_inf_lprob)
                                                 : -std::numeric_limits<float>::infinity();
        }
        if (!std::isfinite(sv) || !std::isfinite(lse)) {
            return -std::numeric_limits<float>::infinity();
        }
        return static_cast<float>(static_cast<double>(sv) - lse);
    };

    const uint32_t       k = static_cast<uint32_t>(std::min<size_t>(top_k, V));
    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
        const float va = nc_sane_logit(lg[static_cast<size_t>(a)]);
        const float vb = nc_sane_logit(lg[static_cast<size_t>(b)]);
        return va > vb || (va == vb && a < b);
    });

    bool have_target = false;
    for (uint32_t i = 0u; i < k; ++i) {
        LogprobEntry e;
        e.token_id  = idx[i];
        e.logprob   = logprob_of(nc_sane_logit(lg[static_cast<size_t>(idx[i])]));
        e.rank      = static_cast<int32_t>(i + 1u);
        have_target = have_target || idx[i] == target;
        out->push_back(e);
    }
    if (!have_target && target >= 0 && static_cast<size_t>(target) < V) {
        const float vt   = nc_sane_logit(lg[static_cast<size_t>(target)]);
        int32_t     rank = 1;
        for (size_t i = 0u; i < V; ++i) {
            const float v = nc_sane_logit(lg[i]);
            if (v > vt || (v == vt && static_cast<int32_t>(i) < target)) ++rank;
        }
        LogprobEntry e;
        e.token_id = target;
        e.logprob  = logprob_of(vt);
        e.rank     = rank;
        out->push_back(e);
    }
}

// NaN/+Inf-safe host sampler shared between `NemoChonkGraph::sample_row` and CPU property tests.
// Rejects/guards !std::isfinite(p.temperature), filters NaN/+Inf logits before mx/exp, and falls back
// to greedy valid argmax whenever z <= 0 or !std::isfinite(z) (never falls through to idx[n - 1u]).
inline Status nc_sample_logits_host(std::span<float> lg, const SamplingParams& p, uint64_t* rng_state,
                                    int32_t* out_id) {
    if (out_id == nullptr || rng_state == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "nc_sample_logits_host: null args");
    }
    const uint32_t V = static_cast<uint32_t>(lg.size());
    if (V == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "nc_sample_logits_host: empty logits");
    }

    for (uint32_t i = 0u; i < V; ++i) {
        if (std::isnan(lg[i])) lg[i] = -std::numeric_limits<float>::infinity();
    }
    for (const auto& [id, bias] : p.logit_bias) {
        if (id >= 0 && static_cast<uint32_t>(id) < V) {
            lg[static_cast<size_t>(id)] += bias;
        }
    }

    const int32_t greedy_id = nc_greedy_valid_argmax(lg);

    if (!(p.temperature > 0.0f) || !std::isfinite(p.temperature)) {
        *out_id = greedy_id;
        return Status::Ok();
    }
    const double inv_t = 1.0 / static_cast<double>(p.temperature);
    if (!std::isfinite(inv_t) || !(inv_t > 0.0)) {
        *out_id = greedy_id;
        return Status::Ok();
    }

    // Filter NaN/+Inf logits to -inf before sort, mx, and exp.
    for (uint32_t i = 0u; i < V; ++i) {
        if (!std::isfinite(lg[i])) lg[i] = -std::numeric_limits<float>::infinity();
    }

    uint32_t n = V;
    if (p.top_k > 0) n = std::min<uint32_t>(n, static_cast<uint32_t>(p.top_k));
    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + n, idx.end(), [&](int32_t a, int32_t b) {
        const float va = lg[static_cast<size_t>(a)], vb = lg[static_cast<size_t>(b)];
        return va > vb || (va == vb && a < b);
    });

    const float mx = lg[static_cast<size_t>(idx[0])];
    if (!std::isfinite(mx)) {
        *out_id = greedy_id;
        return Status::Ok();
    }

    std::vector<double> pr(n);
    double              sum = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        const float vi = lg[static_cast<size_t>(idx[i])];
        if (!std::isfinite(vi)) {
            pr[i] = 0.0;
            continue;
        }
        const double w = std::exp((static_cast<double>(vi) - static_cast<double>(mx)) * inv_t);
        pr[i]          = std::isfinite(w) ? w : 0.0;
        sum += pr[i];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        *out_id = greedy_id;
        return Status::Ok();
    }
    for (double& v : pr) v /= sum;

    uint32_t keep = n;
    if (p.min_p > 0.0f && std::isfinite(p.min_p)) {
        const double thr = static_cast<double>(p.min_p) * pr[0];
        keep             = 1u;
        while (keep < n && pr[keep] >= thr) ++keep;
    }
    if (p.top_p > 0.0f && p.top_p < 1.0f && std::isfinite(p.top_p)) {
        double   c = 0.0;
        uint32_t m = 0u;
        while (m < keep) {
            c += pr[m++];
            if (c >= static_cast<double>(p.top_p)) break;
        }
        keep = std::max<uint32_t>(1u, m);
    }

    double tot = 0.0;
    for (uint32_t i = 0u; i < keep; ++i) tot += pr[i];
    if (!(tot > 0.0) || !std::isfinite(tot)) {
        *out_id = greedy_id;
        return Status::Ok();
    }

    // splitmix64 -> uniform [0, 1)
    uint64_t z = (*rng_state += 0x9E3779B97F4A7C15ULL);
    z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z          = z ^ (z >> 31);
    const double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0) * tot;
    double       c = 0.0;
    for (uint32_t i = 0u; i < keep; ++i) {
        if (!(pr[i] > 0.0)) continue;
        c += pr[i];
        if (u < c) {
            *out_id = idx[i];
            return Status::Ok();
        }
    }
    // Never blindly fall through to idx[keep - 1u]: pick the last positive-prob entry or greedy_id.
    for (uint32_t i = keep; i > 0u; --i) {
        if (pr[i - 1u] > 0.0) {
            *out_id = idx[i - 1u];
            return Status::Ok();
        }
    }
    *out_id = greedy_id;
    return Status::Ok();
}

// =========================================================================================================
// 3. MoE Sub-Chunk `sn == 1` Dedup Guard
// =========================================================================================================
inline constexpr bool nc_moe_subchunk_use_small_dedup(bool allow_dedup, uint32_t sn, uint32_t num_experts,
                                                      uint32_t topk) noexcept {
    return allow_dedup && mxfp4_moe_small_dedup_supported(sn, num_experts, topk);
}

// =========================================================================================================
// 4. `run_mtp_lazy` `>16`-Row KV-Only Sub-Batch Slicer
// =========================================================================================================
struct NcLazyMtpKvJobDesc {
    uint32_t job_idx    = 0;
    uint32_t pos0       = 0;
    uint32_t rows       = 0;
    uint32_t stash_off  = 0;
    uint32_t stash_rows = 0;
    int32_t  h_row      = 0;
};

struct NcLazyMtpKvSlice {
    uint32_t job_idx    = 0;
    uint32_t tok_off    = 0;   // offset into original job's toks
    uint32_t rows       = 0;
    uint32_t pos0       = 0;
    uint32_t stash_off  = 0;
    uint32_t stash_rows = 0;
    int32_t  h_row      = 0;
};

// Slices KV-only (`kv_only = true, nd = 0`) MTP flush jobs into sub-batches whose total row count is
// strictly <= `max_batch_rows` (typically `std::min(16u, max_tokens)`). Because `dsa_kv_rows` is
// position-independent per row, splitting a job across consecutive `(pos0 + off, stash_off, stash_rows, h_row)`
// slices produces identical MTP KV cache entries, never exceeds `max_tokens`, and keeps every sub-batch
// inside T <= 16 KV-only HipGraphs. Each original job appears at most once per sub-batch.
inline std::vector<std::vector<NcLazyMtpKvSlice>> nc_plan_lazy_mtp_kv_subbatches(
    std::span<const NcLazyMtpKvJobDesc> jobs, uint32_t max_batch_rows) {
    std::vector<std::vector<NcLazyMtpKvSlice>> batches;
    if (jobs.empty() || max_batch_rows == 0u) return batches;

    std::vector<NcLazyMtpKvSlice> cur;
    uint32_t                      cur_rows = 0u;

    for (const NcLazyMtpKvJobDesc& j : jobs) {
        uint32_t off = 0u;
        uint32_t rem = j.rows;
        while (rem > 0u) {
            if (cur_rows >= max_batch_rows) {
                batches.push_back(std::move(cur));
                cur.clear();
                cur_rows = 0u;
            }
            const uint32_t take = std::min<uint32_t>(rem, max_batch_rows - cur_rows);
            NcLazyMtpKvSlice sl;
            sl.job_idx = j.job_idx;
            sl.tok_off = off;
            sl.rows    = take;
            sl.pos0    = j.pos0 + off;
            if (off < j.stash_rows) {
                sl.stash_off  = j.stash_off + off;
                sl.stash_rows = std::min<uint32_t>(take, j.stash_rows - off);
                sl.h_row      = j.h_row;
            } else {
                sl.stash_off  = 0u;
                sl.stash_rows = 0u;
                sl.h_row      = j.h_row + static_cast<int32_t>(off - j.stash_rows);
            }
            cur.push_back(sl);
            cur_rows += take;
            off += take;
            rem -= take;
        }
    }
    if (!cur.empty()) batches.push_back(std::move(cur));
    return batches;
}

// =========================================================================================================
// 5. `PACKED_PREFILL` Deterministic Burst-Wait & Row-Invariant Small-Projection Dispatch Planner
// =========================================================================================================
// Zero-solo-penalty burst drain: when both inflight counters are 0, returns immediately without touching
// the clock or sleeping (0 ms overhead). When either counter is > 0, yields / sleeps briefly up to
// `max_wait` (default 2 ms) until both drain to 0 or `stop_fn()` returns true.
// Returns true iff it entered the wait path (at least one counter was non-zero on entry).
template <class StopFn>
inline bool nc_burst_wait_for_packed_prefill(const std::atomic<uint32_t>& inflight_submits,
                                             const std::atomic<uint32_t>& inflight_tokenizing,
                                             StopFn&&                     stop_fn,
                                             std::chrono::microseconds    max_wait = std::chrono::microseconds(2000)) {
    uint32_t in_sub = inflight_submits.load(std::memory_order_acquire);
    uint32_t in_tok = inflight_tokenizing.load(std::memory_order_acquire);
    if (in_sub == 0u && in_tok == 0u) return false;

    const auto deadline = std::chrono::steady_clock::now() + max_wait;
    uint32_t   spins    = 0u;
    while (!stop_fn() && std::chrono::steady_clock::now() < deadline) {
        in_sub = inflight_submits.load(std::memory_order_acquire);
        in_tok = inflight_tokenizing.load(std::memory_order_acquire);
        if (in_sub == 0u && in_tok == 0u) break;
        if (in_sub > 0u && spins < 64u) {
            ++spins;
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    return true;
}

enum class NcSmallProjPath : uint8_t {
    Gemm = 0, // hipBLASLt BF16 GEMM on exact per-sequence padded bucket M_s
    Gemv = 1, // deterministic row-invariant 16-row GEMV passes
};

struct NcPerSeqGemmPlanItem {
    uint32_t        row_off = 0;
    uint32_t        rows    = 0;
    uint32_t        gemm_m  = 0;
    NcSmallProjPath path    = NcSmallProjPath::Gemm;
};

// Plans deterministic row-invariant dispatch for tiny BF16 hipBLASLt projections (`v.gdp_w_db`,
// `v.moe_gate`, `v.idx_weights_proj`) so multi-sequence packed prefill (`S > 1`, e.g. 4x1024 = 4096)
// never drifts 1 ULP from unpacked single-sequence prefill (`S = 1`, 1024) due to hipBLASLt Split-K
// tile changes between M = 1024 and M = 4096.
inline std::vector<NcPerSeqGemmPlanItem> nc_plan_per_seq_small_proj(std::span<const uint32_t> seq_lens, uint32_t mp,
                                                                    uint32_t N, uint32_t K, bool f32_out,
                                                                    bool gemv_on, bool strict_rows_exact) {
    std::vector<NcPerSeqGemmPlanItem> plan;
    if (seq_lens.empty()) return plan;

    auto gemm_rows_of = [mp](uint32_t n) noexcept -> uint32_t {
        if (n <= kNcGemvMaxRows) return n;
        return std::min<uint32_t>(mp, (n + 63u) / 64u * 64u);
    };

    uint32_t total_T = 0u;
    for (uint32_t n : seq_lens) total_T += n;
    if (total_T == 0u) return plan;

    // Strict rows-exact mode: always route through row-invariant 16-row GEMV passes (when gemv_on).
    if (strict_rows_exact && gemv_on) {
        plan.push_back(NcPerSeqGemmPlanItem{0u, total_T, total_T, NcSmallProjPath::Gemv});
        return plan;
    }

    // Single sequence: exact standard hipBLASLt call (zero overhead vs unpacked baseline).
    if (seq_lens.size() == 1u) {
        const uint32_t n = seq_lens[0];
        if (gemv_on && n <= kNcGemvMaxRows) {
            plan.push_back(NcPerSeqGemmPlanItem{0u, n, n, NcSmallProjPath::Gemv});
        } else {
            plan.push_back(NcPerSeqGemmPlanItem{0u, n, gemm_rows_of(n), NcSmallProjPath::Gemm});
        }
        return plan;
    }

    // Multi-sequence packed prefill (S > 1): dispatch per sequence so each sequence executes the
    // exact same kernel & M-bucket as when prefilled solo (S = 1). Fall back to row-invariant GEMV
    // if a tail sequence's padded M_s would exceed `mp` or violate 16 B slice alignment.
    plan.reserve(seq_lens.size());
    const uint64_t x_row_bytes   = static_cast<uint64_t>(K) * 2u;
    const uint64_t out_row_bytes = static_cast<uint64_t>(N) * (f32_out ? 4u : 2u);
    uint32_t       off           = 0u;
    for (uint32_t n : seq_lens) {
        if (n == 0u) continue;
        const uint32_t M_s = gemm_rows_of(n);
        const bool     align_ok =
            ((static_cast<uint64_t>(off) * x_row_bytes) % 16u == 0u) &&
            ((static_cast<uint64_t>(off) * out_row_bytes) % 16u == 0u);
        if (gemv_on && (n <= kNcGemvMaxRows || off + M_s > mp || !align_ok)) {
            plan.push_back(NcPerSeqGemmPlanItem{off, n, n, NcSmallProjPath::Gemv});
        } else {
            plan.push_back(NcPerSeqGemmPlanItem{off, n, M_s, NcSmallProjPath::Gemm});
        }
        off += n;
    }
    return plan;
}

} // namespace magneto::nemochonk
