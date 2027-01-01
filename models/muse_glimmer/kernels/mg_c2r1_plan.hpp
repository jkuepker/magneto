// models/muse_glimmer/kernels/mg_c2r1_plan.hpp — Campaign 2 Round 1 plan: rollback flags and pure planners for decode
// split-K, 4096-row prefill chunks, the prefill P2P state and DFlash prompt-tap clipping.
// Pure C++20 (no HIP) so `ctest -L cpu` covers every decision.
//
//   MAGNETO_NO_MG_C2R1_DECODE_SK=1 -> split-K GEMV tile only for out_n <= 4096 (previous threshold).
//   MAGNETO_NO_MG_C2R1_CHUNK4K=1   -> prefill chunk capped at 1024 rows.
//   MAGNETO_NO_MG_C2R1_PF_P2P=1    -> prefill AllReduce stays on the 8-block P2P state.
//   MAGNETO_NO_MG_C2R1_TAP_CLIP=1  -> every prompt row is tapped and ingested by DFlash-2.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace magneto::muse_glimmer {

// A rollback variable is "set" when it is non-empty and not exactly "0".
constexpr bool mg_c2r1_rollback_set(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

inline bool mg_c2r1_enabled(const char* rollback_name) noexcept {
    return !mg_c2r1_rollback_set(std::getenv(rollback_name));
}

// ---- 1. Decode split-K ---------------------------------------------------------------------------------------------
inline constexpr uint32_t kMgSplitKMaxOutLegacy = 4096u;
inline constexpr uint32_t kMgSplitKMaxOutC2r1   = 8192u;
inline constexpr uint32_t kMgSplitKMinIn        = 512u;

// The GEMV variant fixes the FP32 accumulation order: it depends on the weight shape only, never on the row count.
constexpr bool mg_c2r1_gemv_splitk(uint32_t out_n, uint32_t in_k, bool c2r1) noexcept {
    return out_n <= (c2r1 ? kMgSplitKMaxOutC2r1 : kMgSplitKMaxOutLegacy) && in_k >= kMgSplitKMinIn;
}

// Test hook: -1 = follow the environment (latched once per process), 0 = force off, 1 = force on.
inline std::atomic<int> g_mg_c2r1_decode_sk_override{-1};

inline bool mg_c2r1_decode_sk_enabled() noexcept {
    const int o = g_mg_c2r1_decode_sk_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool enabled = mg_c2r1_enabled("MAGNETO_NO_MG_C2R1_DECODE_SK");
    return enabled;
}

// ---- 2. Prefill chunk ----------------------------------------------------------------------------------------------
inline constexpr uint32_t kMgPrefillChunkMin    = 16u;
inline constexpr uint32_t kMgPrefillChunkLegacy = 1024u;
inline constexpr uint32_t kMgPrefillChunkC2r1   = 4096u;

constexpr uint32_t mg_c2r1_prefill_chunk_cap(bool c2r1) noexcept {
    return c2r1 ? kMgPrefillChunkC2r1 : kMgPrefillChunkLegacy;
}

// Engine-level choice. `generic_default` is `EngineConfig{}.prefill_chunk`: a config left at it gets the 4096 default.
constexpr uint32_t mg_c2r1_engine_prefill_chunk(uint32_t requested, uint32_t generic_default, bool c2r1) noexcept {
    if (c2r1 && requested == generic_default) return kMgPrefillChunkC2r1;
    return std::clamp(requested, kMgPrefillChunkMin, mg_c2r1_prefill_chunk_cap(c2r1));
}

// VRAM guard: the largest of {requested, requested/2, ...} whose row-sized buffers fit in `free_bytes - reserve`,
// never going below min(requested, 1024) (the previous behaviour).
constexpr uint32_t mg_c2r1_fit_prefill_chunk(uint32_t requested, uint64_t free_bytes, uint64_t bytes_per_row,
                                             uint64_t reserve_bytes) noexcept {
    const uint32_t floor  = std::min(requested, kMgPrefillChunkLegacy);
    const uint64_t usable = free_bytes > reserve_bytes ? free_bytes - reserve_bytes : 0u;
    uint32_t       p      = requested;
    if (bytes_per_row == 0u) return p;
    const uint64_t max_rows = usable / bytes_per_row;  // p * bytes_per_row could wrap
    while (p > floor && p > max_rows) p = std::max(floor, p / 2u);
    return p;
}

// ---- 3. DFlash-2 prompt-tap clipping -------------------------------------------------------------------------------
struct MgTapClip {
    uint32_t skip  = 0u;   // leading chunk rows that are neither tapped nor ingested
    uint32_t count = 0u;   // rows tapped into taps[0, count) and ingested at position chunk_pos + skip
};

// The drafter attends to at most `window` positions behind the first drafted position (>= prompt_len), so only prompt
// rows in [max(0, prompt_len - window), prompt_len) are ever read.
constexpr MgTapClip mg_c2r1_tap_clip(uint32_t prompt_len, uint32_t window, uint32_t chunk_pos, uint32_t chunk_rows,
                                     bool enabled) noexcept {
    if (!enabled || window == 0u) return MgTapClip{0u, chunk_rows};
    const uint32_t begin = prompt_len > window ? prompt_len - window : 0u;
    const uint32_t skip  = begin > chunk_pos ? std::min(chunk_rows, begin - chunk_pos) : 0u;
    return MgTapClip{skip, chunk_rows - skip};
}

} // namespace magneto::muse_glimmer
