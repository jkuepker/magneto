#pragma once

// kernels/exl3_compact_plan.hpp — Pure C++20 planner for the opt-in EXL3 W4A8 compact 3-bucket verify MoE
// (`MAGNETO_EXL3_MOE_VERIFY_COMPACT=1`, default 0, latched once). ZERO `<hip/...>` headers.
//
// The same `constexpr` functions run on the host (`exl3_compact_build_plan`) and inside the device planner kernel
// (`k_exl3_w4a8_moe_compact_plan` in `exl3_w4a8_wmma.hip`), so the CPU property tests exercise the device's slot math.
//
// Worklist: every routed expert with `cnt` hits is split into `ceil(cnt / 16)` balanced work items of <= 16 rows. Items
// are placed, without atomics, at deterministic slots:
//   [0, n_shared)                      reserved shared-expert items (`include_shared`; a function of `M` only)
//   then bucket 0 (large,  rows >= large_min_rows)   in (expert id, chunk) order
//   then bucket 1 (medium, rows >= medium_min_rows)  in (expert id, chunk) order
//   then bucket 2 (small)                            in (expert id, chunk) order
// Members: routed pair indices `q = token * topk + slot` are grouped by ascending expert id, ascending `q` within one
// expert; an item covers `members[start .. start + rows)`. A shared item's `start` is its first token.

#include <atomic>
#include <cstdint>
#include <cstdlib>

#if defined(__CUDA__) || defined(__HIP__)
#define MAGNETO_EXL3_HD __attribute__((host)) __attribute__((device)) __attribute__((always_inline))
#else
#define MAGNETO_EXL3_HD
#endif

namespace magneto::kernels {

inline constexpr uint32_t kExl3CompactChunk    = 16u; // rows per work item (one WMMA M-tile)
inline constexpr uint32_t kExl3CompactMinM     = 2u;
inline constexpr uint32_t kExl3CompactMaxM     = 64u;
inline constexpr uint32_t kExl3CompactMaxTopK  = 8u;
inline constexpr uint32_t kExl3CompactMaxE     = 256u;
inline constexpr uint32_t kExl3CompactMaxPairs = kExl3CompactMaxM * kExl3CompactMaxTopK;
inline constexpr uint32_t kExl3CompactBuckets  = 3u;
inline constexpr uint32_t kExl3CompactMaxK     = 2048u; // `moe_dedup_preq` row quantizer bound
inline constexpr uint32_t kExl3CompactMaxI     = 4096u; // `moe_dedup_w2_wmma` mid-scale stage bound

// LDS activation staging geometry: one row = 128 int8 k (8 k-tiles) = 16 vectors of 8 B (2 banks each) = 32 banks.
inline constexpr uint32_t kExl3LdsVecsPerRow = 16u;

struct Exl3CompactPlanConfig {
    uint32_t chunk           = kExl3CompactChunk; // 1 .. 16
    uint32_t large_min_rows  = 9u;
    uint32_t medium_min_rows = 2u;
    uint32_t include_shared  = 0u; // 1: reserve `ceil(M / chunk)` leading slots for the shared expert
    uint32_t sk4_max_items   = 16u;
    uint32_t sk2_max_items   = 64u;
};

struct Exl3CompactBucket {
    uint32_t begin = 0u; // first worklist slot
    uint32_t count = 0u;
};

struct Exl3CompactWorkItem {
    uint32_t expert    = 0u; // `E` for a shared-expert item
    uint32_t start     = 0u; // routed: first grouped member position; shared: first token
    uint32_t rows      = 0u; // 1 .. chunk
    uint32_t is_shared = 0u;
};

MAGNETO_EXL3_HD constexpr uint32_t exl3_compact_chunks(uint32_t cnt, uint32_t chunk) noexcept {
    return (cnt + chunk - 1u) / chunk;
}

// Balanced split of `cnt` rows into `nch == ceil(cnt / chunk)` items: `per = ceil(cnt / nch) <= chunk` and
// `per * (nch - 1) <= chunk * (nch - 1) < cnt`, so every item (the last one included) holds >= 1 row.
MAGNETO_EXL3_HD constexpr uint32_t exl3_compact_chunk_lo(uint32_t cnt, uint32_t nch, uint32_t c) noexcept {
    return c * ((cnt + nch - 1u) / nch);
}
MAGNETO_EXL3_HD constexpr uint32_t exl3_compact_chunk_rows(uint32_t cnt, uint32_t nch, uint32_t c) noexcept {
    const uint32_t per = (cnt + nch - 1u) / nch;
    const uint32_t rem = cnt - c * per;
    return rem < per ? rem : per;
}

MAGNETO_EXL3_HD constexpr uint32_t exl3_compact_bucket_of(uint32_t rows, const Exl3CompactPlanConfig& cfg) noexcept {
    return rows >= cfg.large_min_rows ? 0u : (rows >= cfg.medium_min_rows ? 1u : 2u);
}

// Items per bucket contributed by one expert with `cnt` hits.
MAGNETO_EXL3_HD constexpr void exl3_compact_expert_hist(uint32_t cnt, const Exl3CompactPlanConfig& cfg,
                                                        uint32_t (&n)[kExl3CompactBuckets]) noexcept {
    n[0] = n[1] = n[2] = 0u;
    const uint32_t nch = exl3_compact_chunks(cnt, cfg.chunk);
    for (uint32_t c = 0u; c < nch; ++c) ++n[exl3_compact_bucket_of(exl3_compact_chunk_rows(cnt, nch, c), cfg)];
}

// Writes expert `e`'s items. `cursor[b]` = the first slot of this expert in bucket `b` (the caller's exclusive prefix);
// `emit(slot, item)`. Slots are disjoint across experts by construction.
template <typename Emit>
MAGNETO_EXL3_HD constexpr void exl3_compact_emit_expert(uint32_t e, uint32_t cnt, uint32_t member_off,
                                                        const Exl3CompactPlanConfig& cfg,
                                                        uint32_t (&cursor)[kExl3CompactBuckets], Emit&& emit) noexcept {
    const uint32_t nch = exl3_compact_chunks(cnt, cfg.chunk);
    for (uint32_t c = 0u; c < nch; ++c) {
        const uint32_t rows = exl3_compact_chunk_rows(cnt, nch, c);
        const uint32_t b    = exl3_compact_bucket_of(rows, cfg);
        emit(cursor[b]++, Exl3CompactWorkItem{e, member_off + exl3_compact_chunk_lo(cnt, nch, c), rows, 0u});
    }
}

// Host-side upper bound on routed work items: `n = sum ceil(c_e / chunk) <= min(P, E + floor(P / chunk))`.
MAGNETO_EXL3_HD constexpr uint32_t exl3_compact_max_items(uint32_t P, uint32_t E, uint32_t chunk) noexcept {
    const uint32_t b = E + P / chunk;
    return P < b ? P : b;
}

// Adaptive Split-K for gate / up: 4 / 2 / 1 as the work-item count grows (non-increasing), then lowered until
// `K % (128 * SK) == 0` so every split covers whole 128-wide k-chunks. Integer partials -> identical bits for every SK.
MAGNETO_EXL3_HD constexpr uint32_t exl3_compact_split_k(uint32_t items, uint32_t K,
                                                        const Exl3CompactPlanConfig& cfg) noexcept {
    uint32_t sk = items <= cfg.sk4_max_items ? 4u : (items <= cfg.sk2_max_items ? 2u : 1u);
    while (sk > 1u && (K % (128u * sk)) != 0u) sk >>= 1;
    return sk;
}

// Partial-sum rows (`int32`, x `I` columns x 4 B) any call with `<= P` pairs and `E` experts can need. The partials
// are indexed by pair position (`2 * SK * P`) while `SK` follows the ITEM bound, so with few experts a large `P` still
// splits (`E = 1, P = 512` -> 33 items -> `SK = 2`). Maximum over `p <= P`, at the largest `SK` any `K` allows.
MAGNETO_EXL3_HD constexpr uint64_t exl3_compact_part_rows(uint32_t P, uint32_t E,
                                                          const Exl3CompactPlanConfig& cfg) noexcept {
    uint64_t m = 0u;
    for (uint32_t p = 1u; p <= P; ++p) {
        const uint32_t sk = exl3_compact_split_k(exl3_compact_max_items(p, E, cfg.chunk), kExl3CompactMaxK, cfg);
        const uint64_t r  = 2ULL * sk * p;
        m                 = r > m ? r : m;
    }
    return m;
}

// XOR-swizzled LDS slot (in 8-byte vectors) of activation row `row`, vector `col_vec` (< 16): row-major rows of 16
// vectors with the vector index XOR-ed by `row & 15`. A wave reading one `col_vec` from 16 distinct rows of a tile
// therefore touches 16 distinct 2-bank pairs (all 32 banks) instead of one pair 16 times. Bijective within each row.
MAGNETO_EXL3_HD constexpr uint32_t exl3_lds_xor_swizzle(uint32_t row, uint32_t col_vec) noexcept {
    return row * kExl3LdsVecsPerRow + (col_vec ^ (row & (kExl3LdsVecsPerRow - 1u)));
}

// Shape gate of the compact route (codebook / k_bits are validated by the MoE launcher itself).
constexpr bool exl3_compact_shape_ok(uint32_t M, uint32_t topk, uint32_t E, uint32_t K, uint32_t I) noexcept {
    return M >= kExl3CompactMinM && M <= kExl3CompactMaxM && topk >= 1u && topk <= kExl3CompactMaxTopK && E >= 1u &&
           E <= kExl3CompactMaxE && K >= 128u && K <= kExl3CompactMaxK && (K % 128u) == 0u && I >= 128u &&
           I <= kExl3CompactMaxI && (I % 128u) == 0u;
}

// Extra bytes appended to the W4A8 MoE workspace when the compact route is enabled: item tables `off[P]` / `toff[P]`
// (an item count can exceed the `off` / `toff` slots of the base layout) and the gate / up partial sums. Sized for
// `min(max_m, 64)` and monotone in `max_m`; 0 when no compact call is possible.
struct Exl3CompactWsLayout {
    uint64_t off = 0u, toff = 0u, part = 0u, total = 0u; // byte offsets from the 256 B-aligned end of the base layout
};

constexpr Exl3CompactWsLayout exl3_compact_ws_layout(uint32_t max_m, uint32_t topk, uint32_t E,
                                                     uint32_t I, const Exl3CompactPlanConfig& cfg) noexcept {
    Exl3CompactWsLayout L{};
    if (max_m < kExl3CompactMinM || topk == 0u || topk > kExl3CompactMaxTopK || I > kExl3CompactMaxI) return L;
    const uint32_t P  = (max_m < kExl3CompactMaxM ? max_m : kExl3CompactMaxM) * topk;
    const auto     al = [](uint64_t x) { return (x + 255ULL) & ~255ULL; };
    L.off             = 0u;
    L.toff            = L.off + al(4ULL * P);
    L.part            = L.toff + al(4ULL * P);
    L.total           = L.part + al(4ULL * exl3_compact_part_rows(P, E, cfg) * I);
    return L;
}

// Only the exact string "1" opts in.
constexpr bool exl3_compact_parse_flag(const char* v) noexcept { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

// `MAGNETO_EXL3_MOE_VERIFY_COMPACT`, read ONCE per process (HipGraph-invariant).
inline bool exl3_moe_verify_compact_env() noexcept {
    static const bool v = exl3_compact_parse_flag(std::getenv("MAGNETO_EXL3_MOE_VERIFY_COMPACT"));
    return v;
}

// Test override: -1 = latched env, 0 / 1 = force. Set it BEFORE sizing the MoE workspace.
inline std::atomic<int>& exl3_moe_verify_compact_override() noexcept {
    static std::atomic<int> o{-1};
    return o;
}

inline bool exl3_moe_verify_compact_enabled() noexcept {
    const int o = exl3_moe_verify_compact_override().load(std::memory_order_relaxed);
    return o < 0 ? exl3_moe_verify_compact_env() : (o != 0);
}

// ---- host planner (reference for the device kernel; allocation-free, caller-owned outputs) ----
struct Exl3CompactPlan {
    uint32_t          n_items  = 0u; // shared + routed
    uint32_t          n_shared = 0u;
    uint32_t          n_valid  = 0u; // routed pairs with a valid expert id
    Exl3CompactBucket buckets[kExl3CompactBuckets];
};

// `ids[M * topk]` routed expert ids (out-of-range ids are dropped). `items` needs `exl3_compact_max_items(P, E, chunk)
// + n_shared` entries, `members` needs `P`. Returns false (outputs unspecified) on shapes outside the contract.
inline bool exl3_compact_build_plan(const int32_t* ids, uint32_t M, uint32_t topk, uint32_t E,
                                    const Exl3CompactPlanConfig& cfg, Exl3CompactWorkItem* items, uint32_t* members,
                                    Exl3CompactPlan& out) noexcept {
    const uint64_t P64 = static_cast<uint64_t>(M) * topk;
    if (ids == nullptr || items == nullptr || members == nullptr || M == 0u || M > kExl3CompactMaxM || topk == 0u ||
        topk > kExl3CompactMaxTopK || E == 0u || E > kExl3CompactMaxE || cfg.chunk == 0u ||
        cfg.chunk > kExl3CompactChunk)
        return false;
    const uint32_t P = static_cast<uint32_t>(P64);
    out              = Exl3CompactPlan{};

    uint32_t cnt[kExl3CompactMaxE] = {};
    for (uint32_t q = 0u; q < P; ++q) {
        if (ids[q] >= 0 && static_cast<uint32_t>(ids[q]) < E) ++cnt[ids[q]];
    }
    if (cfg.include_shared != 0u) {
        const uint32_t nch = exl3_compact_chunks(M, cfg.chunk);
        for (uint32_t c = 0u; c < nch; ++c) {
            items[c] = Exl3CompactWorkItem{E, exl3_compact_chunk_lo(M, nch, c), exl3_compact_chunk_rows(M, nch, c), 1u};
        }
        out.n_shared = nch;
    }
    uint32_t total[kExl3CompactBuckets] = {};
    for (uint32_t e = 0u; e < E; ++e) {
        uint32_t n[kExl3CompactBuckets] = {};
        exl3_compact_expert_hist(cnt[e], cfg, n);
        for (uint32_t b = 0u; b < kExl3CompactBuckets; ++b) total[b] += n[b];
    }
    uint32_t cursor[kExl3CompactBuckets] = {};
    uint32_t slot                        = out.n_shared;
    for (uint32_t b = 0u; b < kExl3CompactBuckets; ++b) {
        out.buckets[b] = Exl3CompactBucket{slot, total[b]};
        cursor[b]      = slot;
        slot += total[b];
    }
    out.n_items = slot;

    uint32_t off = 0u;
    for (uint32_t e = 0u; e < E; ++e) {
        exl3_compact_emit_expert(e, cnt[e], off, cfg, cursor,
                                 [&](uint32_t s, const Exl3CompactWorkItem& it) { items[s] = it; });
        uint32_t j = off;
        for (uint32_t q = 0u; q < P && cnt[e] != 0u; ++q) {
            if (ids[q] == static_cast<int32_t>(e)) members[j++] = q;
        }
        off += cnt[e];
    }
    out.n_valid = off;
    return true;
}

} // namespace magneto::kernels
