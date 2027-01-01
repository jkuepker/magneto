#pragma once

// models/nemochonk/src/nemochonk_c2r1_helpers.hpp — Pure C++20 Campaign 2 Round 1 helpers (zero HIP headers):
// concatenated FP8 DSA projection [wq | wk | wv | idx_wk] (trunk) / [wk | wv | idx_wk] (KV-only MTP catch-up).

#include "nemochonk_w12_helpers.hpp"

#include <cstddef>
#include <cstdint>

namespace magneto::nemochonk {

// Empirically pruned to opt-in default OFF after tatooine 2x R9700 silicon bench (#21627):
// split_cols4_bf16 DRAM pass regressed c=1 4K/16K PF by -0.56%/-0.48% (8,668 -> 8,620 / 7,922 -> 7,884 tok/s).
// Opt-in via MAGNETO_NC_C2R1_DSA_CONCAT=1 (MAGNETO_NO_NC_C2R1_DSA_CONCAT=1 forces OFF).
inline bool nc_c2r1_dsa_concat_enabled() noexcept {
    if (detail::w12_env_true("MAGNETO_NO_NC_C2R1_DSA_CONCAT", false)) return false;
    return detail::w12_env_true("MAGNETO_NC_C2R1_DSA_CONCAT", false);
}

// Column layout of the concatenated projection. Every segment must be a multiple of 128 so each starts on an FP8 WMMA
// N-tile boundary (the tiling of the separate projections, hence bit-identical outputs).
struct NcDsaConcatPlan {
    uint32_t q = 0, k = 0, v = 0, ik = 0;

    constexpr bool ok() const noexcept {
        return q != 0u && k != 0u && v != 0u && ik != 0u && ((q | k | v | ik) & 127u) == 0u;
    }
    constexpr uint32_t off_q() const noexcept { return 0u; }
    constexpr uint32_t off_k() const noexcept { return q; }
    constexpr uint32_t off_v() const noexcept { return q + k; }
    constexpr uint32_t off_ik() const noexcept { return q + k + v; }
    constexpr uint32_t cols() const noexcept { return q + k + v + ik; }
    // KV-only rows use the contiguous [k | v | ik] suffix of the same weight.
    constexpr uint32_t kv_cols() const noexcept { return k + v + ik; }
};

// BF16 bytes of the [T, cols] intermediate.
inline constexpr uint64_t nc_dsa_concat_bytes(uint32_t T, uint32_t cols) noexcept {
    return uint64_t(T) * cols * 2u;
}

} // namespace magneto::nemochonk
