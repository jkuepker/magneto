#pragma once

// models/nemochonk/src/nemochonk_r2_helpers.hpp — Pure C++20 Round 2 helpers for NemoChonk (zero HIP headers):
//   1. Env switches, read once at init (default ON, rolled back individually):
//      - `MAGNETO_NO_NC_R2_CAL_GATE=1`    calibrated draft planner + KV-only HipGraphs (=1: the Round 1 gate, eager KV-only)
//      - `MAGNETO_NO_NC_R2_DEEP_MORPH=1`  train-free chains of up to 7 drafts at 1..2 sequences (needs the calibrated gate)
//      - `MAGNETO_NO_NC_R2_PF_OVERLAP=1`  prefill MoE AllReduces on an auxiliary stream
//      Default OFF: `MAGNETO_NC_PROFILE=1` prefill phase breakdown on stderr (drains the GPUs at every phase boundary and
//      runs the serial AllReduce order, so a profiled prefill is slower than a normal one).
//   2. Online step cost model (verify + MTP chain), 3. acceptance estimates, 4. draft planner inputs, 5. verify shape
//   rules, 6. prefill phase profile.

#include "nemochonk_w12_helpers.hpp"

#include "armature/spec_sampling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>

namespace magneto::nemochonk {

// =========================================================================================================
// 1. Env switches
// =========================================================================================================
inline bool nc_r2_cal_gate_enabled() noexcept { return !detail::w12_env_true("MAGNETO_NO_NC_R2_CAL_GATE", false); }
inline bool nc_r2_deep_morph_enabled() noexcept { return !detail::w12_env_true("MAGNETO_NO_NC_R2_DEEP_MORPH", false); }
inline bool nc_r2_pf_overlap_enabled() noexcept { return !detail::w12_env_true("MAGNETO_NO_NC_R2_PF_OVERLAP", false); }
inline bool nc_profile_enabled() noexcept { return detail::w12_env_true("MAGNETO_NC_PROFILE", false); }

// Round 3 env switches (read once at init; prefill M1/M2/M3 default ON, catch-up pricing opt-in default OFF
// after R3 paired A/B #21570 showed over-penalizing c=1 deep MorphSpec accept_len).
inline bool nc_r3_gdp_concat_enabled() noexcept { return !detail::w12_env_true("MAGNETO_NO_NC_R3_GDP_CONCAT", false); }
inline bool nc_r3_shared_ar_ovl_enabled() noexcept { return !detail::w12_env_true("MAGNETO_NO_NC_R3_SHARED_AR_OVL", false); }
inline bool nc_r3_catchup_price_enabled() noexcept {
    return detail::w12_env_true("MAGNETO_NC_R3_CATCHUP_PRICE", false) &&
           !detail::w12_env_true("MAGNETO_NO_NC_R3_CATCHUP_PRICE", false);
}

// =========================================================================================================
// 2. Step cost model
// =========================================================================================================
// Priors: TP = 2 estimates of the Round 2 plan, replaced by online EMAs after the first steps.
inline constexpr double kNcR2VerifyBaseMs  = 10.6;
inline constexpr double kNcR2VerifyRowMs   = 0.22;
inline constexpr double kNcR2MtpPerDepthMs = 1.40;
inline constexpr double kNcR3CatchupRowMs  = 0.08;
inline constexpr double kNcR2CostAlpha     = 0.10;
// One observation moves a prediction by at most this factor (page-ins, a descheduled host thread).
inline constexpr double kNcR2MaxOutlier    = 3.0;

struct NcStepCostModel {
    armature::cache::VerifyLatencyCurve verify;
    armature::cache::DraftLatencyEma    draft;
    double                              mtp_per_depth_ms   = kNcR2MtpPerDepthMs;
    double                              catchup_ms_per_row = kNcR3CatchupRowMs;
    uint64_t                            verify_samples     = 0;
    uint64_t                            mtp_samples        = 0;
    uint64_t                            catchup_samples    = 0;

    NcStepCostModel() {
        verify.reset();
        verify.ema_alpha         = kNcR2CostAlpha;
        verify.default_anchor_ms = kNcR2VerifyBaseMs;
        verify.default_slot_ms   = kNcR2VerifyRowMs;   // one more sequence = one more row
        verify.default_slope_ms  = kNcR2VerifyRowMs;
        draft.reset();
        draft.ema_alpha            = kNcR2CostAlpha;
        draft.default_base_ms      = 0.0;
        draft.default_per_depth_ms = kNcR2MtpPerDepthMs;
    }

    // `clean`: the step neither captured nor warmed up a HipGraph.
    void observe_verify(uint32_t seqs, uint32_t rows, double ms, bool clean) noexcept {
        if (!clean || seqs == 0u || rows < seqs || !(ms > 0.0) || !std::isfinite(ms)) return;
        const double p = verify.predict_ms(seqs, rows);
        verify.observe(seqs, rows, std::clamp(ms, p / kNcR2MaxOutlier, p * kNcR2MaxOutlier));
        ++verify_samples;
    }
    void observe_mtp(uint32_t depth, double ms, bool clean) noexcept {
        if (!clean || depth == 0u || !(ms > 0.0) || !std::isfinite(ms)) return;
        const double pd = draft.predict_ms(depth);
        draft.observe(depth, std::clamp(ms, pd / kNcR2MaxOutlier, pd * kNcR2MaxOutlier));
        const double x = std::clamp(ms / double(depth), mtp_per_depth_ms / kNcR2MaxOutlier, mtp_per_depth_ms * kNcR2MaxOutlier);
        mtp_per_depth_ms += kNcR2CostAlpha * (x - mtp_per_depth_ms);
        ++mtp_samples;
    }
    // [R3] Online cost of a decode-sized KV-only MTP catch-up forward (pricing NcLazyMtpState deferred debt).
    void observe_kv_catchup(uint32_t rows, double ms, bool clean) noexcept {
        if (!clean || rows == 0u || !(ms > 0.0) || !std::isfinite(ms)) return;
        const double x = std::clamp(ms / double(rows), catchup_ms_per_row / kNcR2MaxOutlier,
                                    catchup_ms_per_row * kNcR2MaxOutlier);
        catchup_ms_per_row += kNcR2CostAlpha * (x - catchup_ms_per_row);
        ++catchup_samples;
    }

    armature::cache::DraftPlannerConfig planner(uint32_t max_total_rows, uint32_t max_depth,
                                                bool charge_catchup = false) const noexcept {
        armature::cache::DraftPlannerConfig c;
        c.neural_draft_ms                   = 0.0;
        c.neural_draft_ms_per_depth         = mtp_per_depth_ms;
        draft.apply(c);
        c.max_total_rows                    = max_total_rows;
        c.max_per_slot_depth                = max_depth;
        c.neural_catchup_ms_per_skipped_row = charge_catchup ? catchup_ms_per_row : 0.0;
        return c;
    }
};

// =========================================================================================================
// 3. Acceptance estimates
// =========================================================================================================
inline constexpr float kNcR2NeuralPrior = 0.65f;   // == MtpAcceptanceEma's cold start
inline constexpr float kNcR2DecayRate   = 0.02f;   // per step without an observation (half-life ~34 steps)
// Cold-start per-step acceptance of drafters that report no probabilities (estimates; each request learns its own).
inline constexpr float kNcR2CopyPrior     = 0.80f;
inline constexpr float kNcR2RecyclerPrior = 0.50f;

// A drafter that is not used cannot be observed: its estimate drifts back to the prior, so a bad stretch never disables
// it for the rest of the request.
inline void nc_r2_decay(float* ema, float prior) noexcept { *ema += kNcR2DecayRate * (prior - *ema); }

// MTP acceptance: `rate` is accepted / proposed (MtpAcceptanceEma), `depth` the average number of drafts it was measured at.
struct NcNeuralDepth {
    float avg = 3.0f;
    void  observe(uint32_t proposed) noexcept {
        if (proposed > 0u) avg += 0.15f * (float(proposed) - avg);
    }
    float step_prob(float rate) const noexcept {
        const uint32_t k = std::max(1u, uint32_t(std::lround(avg)));
        return float(armature::cache::neural_step_prob_from_acceptance_rate(rate, k));
    }
};

// P(draft j accepted | drafts < j accepted) of a drafter without its own probabilities: every accepted draft is a success,
// the first rejected one a failure, the drafts behind it say nothing.
struct NcStepProbEma {
    float p     = 0.5f;
    float prior = 0.5f;

    explicit NcStepProbEma(float pr) noexcept : p(pr), prior(pr) {}
    void observe(uint32_t proposed, uint32_t accepted) noexcept {
        if (proposed == 0u) return;
        accepted             = std::min(accepted, proposed);
        const uint32_t tries = accepted + (accepted < proposed ? 1u : 0u);
        const float    w     = 1.0f - std::pow(0.85f, float(tries));
        p += w * (float(accepted) / float(tries) - p);
    }
    void decay() noexcept { nc_r2_decay(&p, prior); }
};

// =========================================================================================================
// 4. Draft planner inputs
// =========================================================================================================
inline constexpr uint32_t kNcTrainFreeMaxDepth = 7u;
inline constexpr uint32_t kNcVerifyMaxRows     = 1u + kNcTrainFreeMaxDepth;
// Decode P2P / Split-K / GEMV fast paths stop at 16 rows per step.
inline constexpr uint32_t kNcR2MaxStepRows     = 16u;

// Longest train-free chain of one sequence. 1 + 7 rows for two sequences still fit kNcR2MaxStepRows; from three on the
// MTP depth is the limit, as in Round 1.
constexpr uint32_t nc_r2_train_free_depth(uint32_t decoding, uint32_t spec_k, bool deep) noexcept {
    return deep && decoding <= 2u ? std::max(spec_k, kNcTrainFreeMaxDepth) : spec_k;
}

struct NcTrainFreeChain {
    std::array<int32_t, kNcTrainFreeMaxDepth> tokens{};
    std::array<float, kNcTrainFreeMaxDepth>   probs{};   // conditional on the chain so far
    uint32_t                                  length = 0;

    std::span<const float> p_chain() const noexcept { return {probs.data(), length}; }
    double expected() const noexcept {
        double cum = 1.0, e = 0.0;
        for (uint32_t i = 0; i < length; ++i) e += cum *= double(probs[i]);
        return e;
    }
    bool push(int32_t tok, float prob, uint32_t vocab) noexcept {
        if (length >= kNcTrainFreeMaxDepth || tok < 0 || uint32_t(tok) >= vocab) return false;
        tokens[length]  = tok;
        probs[length++] = std::clamp(prob, 0.0f, 1.0f);
        return true;
    }
};

// =========================================================================================================
// 5. Verify shapes
// =========================================================================================================
// A step is rows-exact when every sequence has <= `exact_rows` tokens, or is a speculative verify of <= `verify_rows`. Prompt
// chunks of 5..8 tokens stay on the prefill kernels they always used.
constexpr bool nc_r2_seq_exact(uint32_t tokens, bool verify, uint32_t exact_rows, uint32_t verify_rows) noexcept {
    return tokens <= exact_rows || (verify && tokens <= verify_rows);
}

// KV-only MTP catch-ups run as HipGraphs up to the GEMV row limit; longer ones use hipBLASLt / WMMA, whose capture is
// unproven, and stay eager.
constexpr bool nc_r2_mtp_graph_shape_ok(bool kv_only, bool kv_graphs, uint32_t T, uint32_t max_seq_tokens, uint32_t exact_rows,
                                        uint32_t gemv_rows, uint32_t graph_rows) noexcept {
    if (kv_only) return kv_graphs && T <= gemv_rows;
    return max_seq_tokens <= exact_rows && T <= graph_rows;
}

// =========================================================================================================
// 6. Prefill phase profile
// =========================================================================================================
enum class NcPfPhase : uint8_t { Gdp, Dsa, MoeRouted, MoeShared, Dense, P2P, Residual, Other, Mtp, kCount };

struct NcPrefillProfile {
    static constexpr size_t kN = size_t(NcPfPhase::kCount);
    std::array<double, kN>  ms{};

    void   add(NcPfPhase p, double v) noexcept { ms[size_t(p)] += v; }
    double total() const noexcept {
        double t = 0.0;
        for (double v : ms) t += v;
        return t;
    }
    std::string format(const char* what, uint32_t tokens) const {
        static constexpr std::array<const char*, kN> kNames{"gdp", "dsa", "moe_routed", "moe_shared", "dense",
                                                            "p2p_ar", "residual", "other", "mtp"};
        const double t = total();
        char         b[96];
        std::snprintf(b, sizeof(b), "[nc-profile] %s T=%u total=%.3f ms", what, tokens, t);
        std::string s = b;
        for (size_t i = 0; i < kN; ++i) {
            if (!(ms[i] > 0.0)) continue;
            std::snprintf(b, sizeof(b), " | %s %.3f (%.1f%%)", kNames[i], ms[i], t > 0.0 ? 100.0 * ms[i] / t : 0.0);
            s += b;
        }
        return s;
    }
};

} // namespace magneto::nemochonk
