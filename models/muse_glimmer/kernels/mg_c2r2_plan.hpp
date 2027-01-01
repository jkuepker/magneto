// models/muse_glimmer/kernels/mg_c2r2_plan.hpp — Campaign 2 Round 2 plan: rollback flags and pure planners for the SK=2
// gate/up tile, FP8 attention projections, the GQA-grouped prefill attention kernel and multi-slot batching.
// Pure C++20 (no HIP) so `ctest -L cpu` covers every decision.
//
//   MAGNETO_NO_MG_C2R2_GU_SK2=1    -> BN=64 tile for 8192 < out_n <= 10240 (previous behaviour).
//   MAGNETO_NO_MG_C2R2_ATTN_FP8=1  -> BF16-activation WMMA for the prefill q / gate / k / v / o projections.
//   MAGNETO_MG_C2R2_GQA_PF=1       -> opt-in 4-head-per-WG prefill attention (pruned default OFF on R9700 #21634: -2.0%).
//   MAGNETO_NO_MG_C2R2_MULTISLOT=1 -> one serving slot, requests run one after another.
#pragma once

#include "mg_c2r1_plan.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <span>

namespace magneto::muse_glimmer {

struct MgC2r2Flags {
    bool attn_fp8  = true;
    bool gqa_pf    = false;
    bool multislot = true;
};

inline MgC2r2Flags mg_c2r2_flags_from_env() noexcept {
    MgC2r2Flags f;
    f.attn_fp8  = mg_c2r1_enabled("MAGNETO_NO_MG_C2R2_ATTN_FP8");
    f.gqa_pf    = mg_c2r1_rollback_set(std::getenv("MAGNETO_MG_C2R2_GQA_PF")) &&
                  mg_c2r1_enabled("MAGNETO_NO_MG_C2R2_GQA_PF");
    f.multislot = mg_c2r1_enabled("MAGNETO_NO_MG_C2R2_MULTISLOT");
    return f;
}

// ---- 1. SK=2 gate / up tile ----------------------------------------------------------------------------------------
inline constexpr uint32_t kMgSplitK2MaxOut = 10240u;

// Like the SK=4 rule this depends on the weight shape only, never on the row count (it fixes the FP32 sum order).
constexpr bool mg_c2r2_gemv_sk2(uint32_t out_n, uint32_t in_k, bool enabled) noexcept {
    return enabled && out_n > kMgSplitKMaxOutC2r1 && out_n <= kMgSplitK2MaxOut && in_k >= kMgSplitKMinIn;
}

// Test hook: -1 = follow the environment (latched once per process), 0 = force off, 1 = force on.
inline std::atomic<int> g_mg_c2r2_gu_sk2_override{-1};

inline bool mg_c2r2_gu_sk2_enabled() noexcept {
    const int o = g_mg_c2r2_gu_sk2_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool enabled = mg_c2r1_enabled("MAGNETO_NO_MG_C2R2_GU_SK2");
    return enabled;
}

// ---- 2. Prefill attention ------------------------------------------------------------------------------------------
inline constexpr uint32_t kMgPrefillHeadGroup = 4u;

// Heads per prefill-attention workgroup: 4 only when every group of 4 heads shares one KV head.
constexpr uint32_t mg_c2r2_prefill_head_group(bool enabled, uint32_t num_heads, uint32_t num_kv_heads) noexcept {
    if (!enabled || num_heads == 0u || num_kv_heads == 0u || (num_heads % num_kv_heads) != 0u) return 1u;
    return ((num_heads / num_kv_heads) % kMgPrefillHeadGroup) == 0u ? kMgPrefillHeadGroup : 1u;
}

// Row width of the FP8 activation staging buffer: every width a prefill chunk is quantized at.
constexpr uint32_t mg_c2r2_fp8_row_width(uint32_t hidden, uint32_t inter_local, uint32_t q_local) noexcept {
    return std::max({hidden, inter_local, q_local});
}

// ---- 3. Multi-slot -------------------------------------------------------------------------------------------------
inline constexpr uint32_t kMgMaxSlots = 4u;

// Slots whose KV fits in `min_free - reserve`; `min_free` is the minimum over the ranks, so both ranks get one answer.
// 0 free bytes means "unknown". Never below 1, no product that can overflow.
constexpr uint32_t mg_c2r2_fit_slots(uint32_t requested, uint64_t min_free, uint64_t reserve,
                                     uint64_t bytes_per_slot) noexcept {
    const uint32_t want = std::clamp(requested, 1u, kMgMaxSlots);
    if (want == 1u || bytes_per_slot == 0u || min_free <= reserve) return 1u;
    const uint64_t fit = (min_free - reserve) / bytes_per_slot;
    return static_cast<uint32_t>(std::clamp<uint64_t>(fit, 1u, want));
}

// Extra graph-key bits of a batched step: its slots, strictly ascending. 0 = invalid batch.
constexpr uint32_t mg_c2r2_batch_slot_key(std::span<const uint32_t> slots) noexcept {
    if (slots.size() < 2u || slots.size() > kMgMaxSlots) return 0u;
    uint32_t mask = 0u;
    for (size_t i = 0; i < slots.size(); ++i) {
        if (slots[i] >= kMgMaxSlots || (i > 0u && slots[i] <= slots[i - 1u])) return 0u;
        mask |= 1u << slots[i];
    }
    return 0x100u | mask;
}

// One view of a running request for the step planner.
struct MgSlotView {
    bool     active    = false;
    bool     prefill   = false;   // prompt rows left
    uint64_t order     = 0;       // admission order
    uint32_t generated = 0;
    bool     spec      = false;   // would run a speculative step on its own
};

enum class MgStepKind : uint8_t { Idle = 0, Prefill = 1, Solo = 2, Batch = 3 };

struct MgStepPlan {
    MgStepKind kind = MgStepKind::Idle;
    uint32_t   slot = 0;   // Prefill / Solo
};

// Picks the next step.
//   - Prefill: the oldest request with prompt rows left, always alone, so its chunks equal a c=1 run. A burst drains
//     first (every decoder is still at its first tokens); otherwise one chunk alternates with one decode step.
//   - Batch:   all decoding requests, one plain row each. Two speculating requests alternate Solo steps instead, since a
//     drafted step emits more tokens than a 2-row batch.
//   - Solo:    round-robin over the decoding requests (`last_slot` = previously stepped slot).
constexpr MgStepPlan mg_c2r2_plan_step(std::span<const MgSlotView> s, bool last_was_prefill, uint32_t last_slot,
                                       bool can_batch) noexcept {
    uint32_t pf = UINT32_MAX, n_dec = 0u, n_spec = 0u, min_gen = UINT32_MAX;
    for (uint32_t i = 0; i < s.size(); ++i) {
        if (!s[i].active) continue;
        if (s[i].prefill) {
            if (pf == UINT32_MAX || s[i].order < s[pf].order) pf = i;
        } else {
            ++n_dec;
            n_spec += s[i].spec ? 1u : 0u;
            min_gen = std::min(min_gen, s[i].generated);
        }
    }
    if (pf != UINT32_MAX && (n_dec == 0u || min_gen < 2u || !last_was_prefill)) return {MgStepKind::Prefill, pf};
    if (n_dec == 0u) return {};
    if (can_batch && n_dec >= 2u && !(n_dec == 2u && n_spec == 2u)) return {MgStepKind::Batch, 0u};
    for (uint32_t k = 1u; k <= s.size(); ++k) {
        const uint32_t i = static_cast<uint32_t>((uint64_t{last_slot} + k) % s.size());
        if (s[i].active && !s[i].prefill) return {MgStepKind::Solo, i};
    }
    return {};
}

} // namespace magneto::muse_glimmer
