#pragma once

// models/qwen4/kernels/qwen4_subframe_sp_plan.hpp — Pure C++20 SubFrame-inspired SP2 prefill planner,
// single-flag P2P schedule helpers, verify-graph key canonicalization, and eager prefill aux-queue gating.
//
// ZERO <hip/hip_runtime.h> or ROCm headers (AGENTS.md rule 3).
// Included by qwen4_mhc.{hpp,hip}, qwen4_graph.{hpp,cpp}, and CPU/GPU unit + property tests.

#include "magneto/hip_ctx.hpp"
#include "magneto/model.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <span>

namespace magneto::qwen4 {

// ============================================================================
// Flag parsers:
//   - opt-in default OFF: ONLY exact "1" enables
//   - promoted default ON: enabled unless negative kill-switch is "1" or positive env is "0"
// ============================================================================
inline constexpr bool q4_sf_parse_optin(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline constexpr bool q4_sf_parse_default_on(const char* pos_env, const char* no_env) noexcept {
    if (no_env != nullptr && no_env[0] != '\0' && !(no_env[0] == '0' && no_env[1] == '\0')) return false;
    if (pos_env != nullptr && pos_env[0] == '0' && pos_env[1] == '\0') return false;
    return true;
}

// [C2R1] SP2 Reduce-Scatter wire format selection. Default is the exact-precision BF16 wire (same as the SP2
// AllGather of `mixed`); the lossy per-64 INT8 wire is opt-in (`MAGNETO_Q4_PF_SP2_RS_INT8=1`) and additionally needs
// the prefill P2P wire knob on and a hidden size that is a multiple of the 64-element INT8 group.
inline constexpr bool sp2_rs_use_int8_wire(const char* int8_env, bool prefill_wire_enabled, uint32_t hidden) noexcept {
    return q4_sf_parse_optin(int8_env) && prefill_wire_enabled && hidden != 0u && (hidden & 63u) == 0u;
}

inline constexpr uint64_t q4_sf_align256(uint64_t bytes) noexcept {
    return (bytes + 255ull) & ~255ull;
}

static_assert(!q4_sf_parse_optin(nullptr) && !q4_sf_parse_optin("") && !q4_sf_parse_optin("0") &&
                  !q4_sf_parse_optin("true") && !q4_sf_parse_optin("10") && q4_sf_parse_optin("1"),
              "SubFrame opt-in levers default OFF unless env is exact \"1\"");
static_assert(q4_sf_parse_default_on(nullptr, nullptr) && q4_sf_parse_default_on("1", nullptr) &&
                  q4_sf_parse_default_on(nullptr, "0") && !q4_sf_parse_default_on("0", nullptr) &&
                  !q4_sf_parse_default_on(nullptr, "1") && !q4_sf_parse_default_on("1", "1"),
              "Promoted Wave 11 levers default ON with MAGNETO_NO_*=1 or =0 rollback");
static_assert(!sp2_rs_use_int8_wire(nullptr, true, 2048u) && sp2_rs_use_int8_wire("1", true, 2048u) &&
                  !sp2_rs_use_int8_wire("1", false, 2048u) && !sp2_rs_use_int8_wire("1", true, 2000u) &&
                  !sp2_rs_use_int8_wire("0", true, 2048u),
              "SP2 Reduce-Scatter defaults to the BF16 wire; INT8_G64 is opt-in only");

// ============================================================================
// 1. Persistent Planar Sequence-Parallel (SP2) Prefill Partition Planner
// ============================================================================
// Keeps h_planar[4, half_cap, 2176] hot in 64 MiB MALL on gfx1201:
//   - Row stride 2176 = 2048 + 128 BF16 elements avoids 64 MiB MALL set aliasing.
//   - Inter-plane pad 256 BF16 elements separates the 4 mHC stream planes.
//   - 2048-row stripes (4 * 2048 * 2176 * 2 B ~= 35.6 MiB) fit comfortably inside 64 MiB MALL.
//   - Exact row bijection for ANY M >= 128 (even or odd):
//       rank 0 owns [0, m0)   where m0 = (M + 1) / 2
//       rank 1 owns [m0, M)   where m1 = M - m0 = M / 2
//       m0 + m1 == M, m0 >= m1 >= 64, m0 - m1 <= 1.
//   - Final single-row logits handoff: for M >= 2, row (M - 1) is ALWAYS owned by rank 1 at
//     local row index (M - 1) - m0 = m1 - 1, so only rank 1 computes the 1-row final HC and
//     broadcasts [1, H] BF16 to rank 0.
inline constexpr uint32_t kSp2MinRows          = 128u;
inline constexpr uint32_t kSp2Hidden           = 2048u;
inline constexpr uint32_t kSp2HcCount          = 4u;
inline constexpr uint32_t kSp2PlanarRowStride  = 2176u;  // 2048 + 128 BF16 elems (MALL aliasing pad)
inline constexpr uint32_t kSp2PlanarPlanePad   = 256u;   // extra BF16 elems between stream planes
inline constexpr uint32_t kSp2StripeRows       = 2048u;  // MALL-hot stripe height
inline constexpr uint32_t kSp2NoPleLayer       = UINT32_MAX;

struct Sp2Partition {
    bool     active                    = false;
    uint32_t M                         = 0u;  // total chunk rows
    uint32_t tp_size                   = 1u;
    uint32_t tp_rank                   = 0u;
    uint32_t m0                        = 0u;  // rank-0 row count = (M + 1) / 2
    uint32_t m1                        = 0u;  // rank-1 row count = M / 2
    uint32_t half_cap                  = 0u;  // max(m0, m1) == m0 (symmetric planar capacity)
    uint32_t local_off                 = 0u;  // global row start owned by tp_rank
    uint32_t local_rows                = 0u;  // row count owned by tp_rank
    uint32_t peer_off                  = 0u;  // global row start owned by peer
    uint32_t peer_rows                 = 0u;  // row count owned by peer
    uint32_t last_row_owner            = 0u;  // rank owning global row M - 1 (always 1 when active)
    uint32_t last_row_local            = 0u;  // local row index of global row M - 1 on last_row_owner
    uint32_t ple_activate_after_layer  = kSp2NoPleLayer;
    uint64_t planar_plane_stride_elems = 0u;  // BF16 elements between stream s and s + 1
    uint64_t planar_total_bytes        = 0u;  // total BF16 bytes for h_planar[4, half_cap, 2176]
};

inline constexpr uint64_t sp2_planar_plane_stride(uint32_t half_cap) noexcept {
    return uint64_t(half_cap) * uint64_t(kSp2PlanarRowStride) + uint64_t(kSp2PlanarPlanePad);
}

inline constexpr uint64_t sp2_planar_h_bytes(uint32_t max_tokens) noexcept {
    const uint32_t half_cap = (max_tokens + 1u) >> 1u;
    return q4_sf_align256(uint64_t(kSp2HcCount) * sp2_planar_plane_stride(half_cap) * sizeof(uint16_t));
}

inline constexpr Sp2Partition make_sp2_partition(uint32_t M, uint32_t tp_size, uint32_t tp_rank, bool enabled,
                                                 uint32_t min_rows = kSp2MinRows,
                                                 uint32_t last_ple_layer = kSp2NoPleLayer) noexcept {
    Sp2Partition p{};
    p.M                        = M;
    p.tp_size                  = tp_size;
    p.tp_rank                  = tp_rank;
    p.ple_activate_after_layer = last_ple_layer;
    const uint32_t eff_min     = min_rows < 2u ? 2u : min_rows;
    if (!enabled || tp_size != 2u || tp_rank >= 2u || M < eff_min) {
        p.active     = false;
        p.m0         = M;
        p.m1         = 0u;
        p.half_cap   = M;
        p.local_off  = 0u;
        p.local_rows = M;
        p.peer_off   = M;
        p.peer_rows  = 0u;
        p.last_row_owner = 0u;
        p.last_row_local = M > 0u ? (M - 1u) : 0u;
        return p;
    }
    p.active                    = true;
    p.m0                        = (M + 1u) >> 1u;
    p.m1                        = M - p.m0;
    p.half_cap                  = p.m0;
    p.local_off                 = (tp_rank == 0u) ? 0u : p.m0;
    p.local_rows                = (tp_rank == 0u) ? p.m0 : p.m1;
    p.peer_off                  = (tp_rank == 0u) ? p.m0 : 0u;
    p.peer_rows                 = (tp_rank == 0u) ? p.m1 : p.m0;
    p.last_row_owner            = ((M - 1u) < p.m0) ? 0u : 1u;
    p.last_row_local            = (p.last_row_owner == 0u) ? (M - 1u) : ((M - 1u) - p.m0);
    p.planar_plane_stride_elems = sp2_planar_plane_stride(p.half_cap);
    p.planar_total_bytes =
        q4_sf_align256(uint64_t(kSp2HcCount) * p.planar_plane_stride_elems * sizeof(uint16_t));
    return p;
}

inline constexpr bool sp2_should_activate_before_layer(const Sp2Partition& p, uint32_t layer_idx) noexcept {
    return p.active && p.ple_activate_after_layer == kSp2NoPleLayer && layer_idx == 0u;
}

inline constexpr bool sp2_should_activate_after_ple(const Sp2Partition& p, uint32_t layer_idx) noexcept {
    return p.active && p.ple_activate_after_layer == layer_idx;
}

inline constexpr bool sp2_can_use_final_1row_handoff(const Sp2Partition& p, uint32_t num_logit_rows,
                                                     uint32_t first_logit_row, bool want_hc_states) noexcept {
    return p.active && !want_hc_states && num_logit_rows == 1u && p.M >= 2u && first_logit_row == (p.M - 1u);
}

// Rows whose final `h` is read by a logits head. A host-logits request (`prompt_logprobs`, host-side sampling) hands
// `run_body` an EMPTY `body_rows` and runs the head from `h` after the body returns, so its rows travel separately in
// `host_rows`. SP2 must materialize `h` for either kind.
inline constexpr std::span<const uint32_t> sp2_head_rows(std::span<const uint32_t> body_rows,
                                                         std::span<const uint32_t> host_rows) noexcept {
    return host_rows.empty() ? body_rows : host_rows;
}

// What the end of an SP2 chunk owes the consumers of interleaved `h`.
enum class Sp2Handoff : uint8_t {
    Skip,         // no head and no hc_states: nothing reads `h`, the final Reduce-Scatter is dropped
    FinalOneRow,  // only row M - 1 is read
    Full,         // materialize all M rows on both ranks
};

inline constexpr Sp2Handoff sp2_head_handoff(const Sp2Partition& p, std::span<const uint32_t> head_rows,
                                             bool want_hc_states) noexcept {
    if (head_rows.empty()) return want_hc_states ? Sp2Handoff::Full : Sp2Handoff::Skip;
    if (sp2_can_use_final_1row_handoff(p, static_cast<uint32_t>(head_rows.size()), head_rows[0], want_hc_states)) {
        return Sp2Handoff::FinalOneRow;
    }
    return Sp2Handoff::Full;
}

// Returns true iff a DFlash-2 tap config reads interleaved `ws_[0].h` inside the decoder layer loop,
// which requires bypassing persistent planar SP2 mode:
//   - num_taps == 0: never reads `h`
//   - AttnCur: captures collapsed `x` inside mixer, never reads `h`
//   - AttnNext: reads `h` via `final_hc` ONLY when an active tap lands on the final layer `num_hidden_layers - 1`
//   - Mean / Stream0 / FinalHc: always read `h`
inline constexpr bool sp2_dflash_taps_read_h(uint32_t num_taps, const uint32_t* tap_layers, bool mode_is_attn_cur,
                                             bool mode_is_attn_next, uint32_t num_hidden_layers) noexcept {
    if (num_taps == 0u || mode_is_attn_cur) return false;
    if (!mode_is_attn_next) return true;
    if (num_hidden_layers == 0u || tap_layers == nullptr) return false;
    const uint32_t last_layer = num_hidden_layers - 1u;
    for (uint32_t k = 0u; k < num_taps; ++k) {
        if (tap_layers[k] == last_layer) return true;
    }
    return false;
}

inline constexpr uint64_t sp2_planar_elem_offset(const Sp2Partition& p, uint32_t stream_s, uint32_t local_row,
                                                 uint32_t col) noexcept {
    return uint64_t(stream_s) * p.planar_plane_stride_elems + uint64_t(local_row) * uint64_t(kSp2PlanarRowStride) +
           uint64_t(col);
}

inline constexpr uint32_t sp2_num_stripes(uint32_t local_rows, uint32_t stripe_rows = kSp2StripeRows) noexcept {
    if (local_rows == 0u) return 0u;
    const uint32_t sr = stripe_rows == 0u ? kSp2StripeRows : stripe_rows;
    return (local_rows + sr - 1u) / sr;
}

inline constexpr void sp2_stripe_range(uint32_t local_rows, uint32_t stripe_idx, uint32_t* out_off,
                                       uint32_t* out_cnt, uint32_t stripe_rows = kSp2StripeRows) noexcept {
    const uint32_t sr  = stripe_rows == 0u ? kSp2StripeRows : stripe_rows;
    const uint32_t off = stripe_idx * sr;
    if (off >= local_rows) {
        *out_off = local_rows;
        *out_cnt = 0u;
        return;
    }
    const uint32_t rem = local_rows - off;
    *out_off           = off;
    *out_cnt           = rem < sr ? rem : sr;
}

static_assert([] {
    const Sp2Partition p0 = make_sp2_partition(129u, 2u, 0u, true);
    const Sp2Partition p1 = make_sp2_partition(129u, 2u, 1u, true);
    const Sp2Partition sm = make_sp2_partition(127u, 2u, 0u, true);
    const Sp2Partition s1 = make_sp2_partition(256u, 1u, 0u, true);
    return p0.active && p1.active && p0.m0 == 65u && p0.m1 == 64u && p0.local_off == 0u && p0.local_rows == 65u &&
           p1.local_off == 65u && p1.local_rows == 64u && p0.last_row_owner == 1u && p1.last_row_local == 63u &&
           !sm.active && !s1.active;
}(), "SP2 partition invariants for odd M, small M fallback, and TP=1 bypass");

// ============================================================================
// 2. Single System-Scope Release P2P Schedule & Completion Counter Model
// ============================================================================
inline constexpr uint32_t kSfP2PMaxBlocks    = 64u;
inline constexpr uint32_t kSfP2PBlockThreads = 256u;  // 8 x wave32 -> max 512 waves (well below 2048 stall band)

struct SingleFlagSchedule {
    uint32_t num_blocks = 0u;
    uint64_t total_vecs = 0u;  // 16 B (or group) work items
};

inline constexpr SingleFlagSchedule make_single_flag_schedule(uint64_t total_vecs,
                                                              uint32_t max_blocks = kSfP2PMaxBlocks,
                                                              uint32_t vecs_per_block_min = 256u) noexcept {
    SingleFlagSchedule s{};
    s.total_vecs = total_vecs;
    if (total_vecs == 0u || max_blocks == 0u) return s;
    const uint32_t vpb = vecs_per_block_min == 0u ? 1u : vecs_per_block_min;
    const uint64_t want = (total_vecs + vpb - 1u) / vpb;
    const uint32_t cap  = max_blocks > kSfP2PMaxBlocks ? kSfP2PMaxBlocks : max_blocks;
    s.num_blocks        = want > cap ? cap : (want < 1u ? 1u : static_cast<uint32_t>(want));
    return s;
}

inline constexpr void single_flag_block_slice(const SingleFlagSchedule& s, uint32_t block_idx, uint64_t* out_beg,
                                              uint64_t* out_end) noexcept {
    if (s.num_blocks == 0u || block_idx >= s.num_blocks) {
        *out_beg = 0u;
        *out_end = 0u;
        return;
    }
    *out_beg = (s.total_vecs * uint64_t(block_idx)) / uint64_t(s.num_blocks);
    *out_end = (s.total_vecs * uint64_t(block_idx + 1u)) / uint64_t(s.num_blocks);
}

// Host deterministic state-machine mirror of the single-flag last-WG release protocol:
//   Each WG executes:
//     1. agent-scope release fence
//     2. old = atomic_fetch_add(done_counter, 1, acq_rel, agent)
//     3. if (old == num_blocks - 1):
//          done_counter = 0 (relaxed, agent)
//          system-scope release fence (SINGLE flush for the whole launch!)
//          epoch = ++local_epoch
//          peer_flag[epoch & 1] = epoch (release, system)
struct SingleFlagStepOutcome {
    bool     is_last_wg        = false;
    bool     did_system_fence  = false;
    uint64_t published_epoch   = 0u;
    uint32_t published_parity  = 0u;
};

struct SingleFlagCounterSim {
    uint32_t done_counter       = 0u;
    uint64_t local_epoch        = 0u;
    uint64_t peer_flags[2]      = {0u, 0u};
    uint64_t total_agent_fences = 0u;
    uint64_t total_sys_fences   = 0u;

    SingleFlagStepOutcome finish_wg(uint32_t num_blocks) noexcept {
        SingleFlagStepOutcome out{};
        if (num_blocks == 0u) return out;
        ++total_agent_fences;
        const uint32_t old = done_counter++;
        if (old == num_blocks - 1u) {
            done_counter         = 0u;
            ++total_sys_fences;
            const uint64_t ep    = local_epoch + 1u;
            local_epoch          = ep;
            const uint32_t par   = static_cast<uint32_t>(ep & 1u);
            peer_flags[par]      = ep;
            out.is_last_wg       = true;
            out.did_system_fence = true;
            out.published_epoch  = ep;
            out.published_parity = par;
        }
        return out;
    }

    bool receiver_ready(uint64_t expected_epoch) const noexcept {
        return peer_flags[expected_epoch & 1u] >= expected_epoch;
    }
};

// 2-rank asynchronous dual-channel P2P data-slot model (main channel `seq` vs single-flag channel `sf_epoch`).
// Models a rank pushing into its peer's receive slot BEFORE the peer has finished consuming an earlier call.
//   - `disjoint_sf_recv == true`  (production fix): main channel owns `recv[0..1]`, single-flag owns `sf_recv[0..1]`.
//   - `disjoint_sf_recv == false` (negative control): both channels alias `recv[0..1]` -> detects real parity overwrites!
struct DualChannelP2PSlotSim {
    struct RankBufs {
        // Main-channel receive slots [2] + flags [2]
        uint64_t main_slot_tag[2]    = {0u, 0u};
        bool     main_slot_unread[2] = {false, false};
        uint64_t main_flags[2]       = {0u, 0u};
        uint64_t main_seq            = 0u;
        // Disjoint single-flag receive slots [2] + bank-7 flags [2]
        uint64_t sf_slot_tag[2]      = {0u, 0u};
        bool     sf_slot_unread[2]   = {false, false};
        uint64_t sf_flags[2]         = {0u, 0u};
        uint64_t sf_epoch            = 0u;
    };

    bool     disjoint_sf_recv = true;
    RankBufs r[2]{};
    uint64_t overwrites       = 0u;
    uint64_t payload_mismatch = 0u;

    // Push phase on `rank` for channel (`is_sf`): writes `tag` into peer's receive slot and publishes flag.
    void push(uint32_t rank, bool is_sf, uint64_t tag) noexcept {
        const uint32_t peer = 1u - (rank & 1u);
        RankBufs&      me   = r[rank & 1u];
        RankBufs&      pe   = r[peer];
        if (!is_sf) {
            const uint64_t ep  = ++me.main_seq;
            const uint32_t par = static_cast<uint32_t>(ep & 1u);
            if (pe.main_slot_unread[par]) ++overwrites;
            pe.main_slot_tag[par]    = tag;
            pe.main_slot_unread[par] = true;
            pe.main_flags[par]       = ep;
        } else {
            const uint64_t ep  = ++me.sf_epoch;
            const uint32_t par = static_cast<uint32_t>(ep & 1u);
            if (disjoint_sf_recv) {
                if (pe.sf_slot_unread[par]) ++overwrites;
                pe.sf_slot_tag[par]    = tag;
                pe.sf_slot_unread[par] = true;
            } else {
                if (pe.main_slot_unread[par]) ++overwrites;
                pe.main_slot_tag[par]    = tag;
                pe.main_slot_unread[par] = true;
            }
            pe.sf_flags[par] = ep;
        }
    }

    bool can_wait(uint32_t rank, bool is_sf) const noexcept {
        const RankBufs& me = r[rank & 1u];
        if (!is_sf) {
            const uint64_t ep = me.main_seq;
            return ep > 0u && me.main_flags[ep & 1u] >= ep;
        }
        const uint64_t ep = me.sf_epoch;
        return ep > 0u && me.sf_flags[ep & 1u] >= ep;
    }

    // Wait+consume phase on `rank` for channel (`is_sf`): verifies slot holds `expected_tag` and clears unread.
    bool wait_consume(uint32_t rank, bool is_sf, uint64_t expected_tag) noexcept {
        if (!can_wait(rank, is_sf)) return false;
        RankBufs& me = r[rank & 1u];
        if (!is_sf) {
            const uint32_t par = static_cast<uint32_t>(me.main_seq & 1u);
            if (me.main_slot_tag[par] != expected_tag) ++payload_mismatch;
            me.main_slot_unread[par] = false;
            return true;
        }
        const uint32_t par = static_cast<uint32_t>(me.sf_epoch & 1u);
        if (disjoint_sf_recv) {
            if (me.sf_slot_tag[par] != expected_tag) ++payload_mismatch;
            me.sf_slot_unread[par] = false;
        } else {
            if (me.main_slot_tag[par] != expected_tag) ++payload_mismatch;
            me.main_slot_unread[par] = false;
        }
        return true;
    }
};

// ============================================================================
// 3. Verify-Graph Key Canonicalization (MAGNETO_Q4_VERIFY_KEY_CANON=1)
// ============================================================================
// When enabled and verifying (`verify == true && !tree`) with `num_seqs >= 3` and `T > num_seqs`,
// collapses graph keys across `S in [3..pad_S]` while:
//   - preserving exact `mode`, `num_rows (T)`, `logit_mask`, `kv_dtype`, `flags`, `want_hc`,
//     `recurrent`, `greedy_hs`, and `d_exact` (note: for T >= 16, qwen4_dense_rows_exact flips
//     at S <= 4 vs S > 4, so [3..4] and [5..cap] stay in separate exact/non-exact buckets!).
//   - tagging bit 11 of `HipGraphKey::extra` discriminator so canonicalized keys never collide
//     with non-canonicalized keys (`S = 1, 2` or flag OFF).
//   - returning `exec_num_seqs = pad_S` so the graph launches `pad_S` sequence blocks and
//     `stage_batch` pads trailing inactive slots `[S..pad_S)` with empty `cu_seqlens` and `-1`
//     `seq_state_in` in device metadata buffers (zero OOB / active-mask safety).
inline constexpr uint16_t kQ4VerifyCanonDiscBit = uint16_t(1u << 11);

struct VerifyKeyCanonResult {
    HipGraphKey key{};
    uint32_t    exec_num_seqs = 0u;
    bool        canonicalized = false;
};

inline constexpr uint32_t q4_verify_canon_num_seqs(uint32_t T, uint32_t S, uint32_t max_slots, bool verify, bool tree,
                                                   bool canon_enabled) noexcept {
    if (!canon_enabled || !verify || tree || S < 3u || T <= S || max_slots < 3u) return S;
    const uint32_t max_non_t1 = T - 1u;  // strictly < T so T == S fused-t1 kernels never trigger
    const uint32_t cap        = max_slots < max_non_t1 ? max_slots : max_non_t1;
    if (cap < 3u) return S;
    // Preserve qwen4_dense_rows_exact(recurrent=true, T, S) = (S <= 4 || T < 16):
    if (T >= 16u && S <= 4u) {
        return cap < 4u ? cap : 4u;
    }
    return cap;
}

inline constexpr VerifyKeyCanonResult q4_make_canonical_graph_key(GraphMode mode, uint32_t T, uint32_t S,
                                                                  uint16_t logit_mask, bool want_hc, bool recurrent,
                                                                  bool verify, bool greedy_hs, uint8_t kv_dtype,
                                                                  bool tree, uint32_t max_slots,
                                                                  bool canon_enabled) noexcept {
    VerifyKeyCanonResult res{};
    const bool do_canon = canon_enabled && verify && !tree && S >= 3u && T > S && max_slots >= 3u;
    const uint32_t eff_s = do_canon ? q4_verify_canon_num_seqs(T, S, max_slots, verify, tree, true) : S;
    res.exec_num_seqs    = eff_s;
    res.canonicalized    = do_canon;

    HipGraphKey k{};
    k.mode           = mode;
    k.num_rows       = static_cast<uint16_t>(T);
    k.split_k_bucket = logit_mask;
    k.head_mode      = 0u;
    k.temp_zero      = 0u;
    k.kv_dtype       = kv_dtype;
    k.flags          = static_cast<uint8_t>((verify ? 1u : 0u) | (tree ? 8u : 0u));
    const uint16_t disc = static_cast<uint16_t>((eff_s & 0xFFu) | (want_hc ? (1u << 8) : 0u) |
                                                (recurrent ? (1u << 9) : 0u) | (greedy_hs ? (1u << 10) : 0u) |
                                                (do_canon ? kQ4VerifyCanonDiscBit : 0u));
    k.extra = make_graph_key_extra(static_cast<uint8_t>(ModelArch::Qwen4), 0u, disc);
    res.key = k;
    return res;
}

inline std::atomic<int>& q4_verify_key_canon_override_atom() noexcept {
    static std::atomic<int> atom{-1};
    return atom;
}

inline void q4_set_verify_key_canon_override_for_test(int mode) noexcept {
    q4_verify_key_canon_override_atom().store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

inline int q4_get_verify_key_canon_override_for_test() noexcept {
    return q4_verify_key_canon_override_atom().load(std::memory_order_relaxed);
}

inline bool q4_verify_key_canon_enabled() noexcept {
    const int ov = q4_verify_key_canon_override_atom().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool latched = q4_sf_parse_optin(std::getenv("MAGNETO_Q4_VERIFY_KEY_CANON"));
    return latched;
}

// ============================================================================
// 4. Optional Eager Prefill Aux Queue Gating (MAGNETO_Q4_PF_AUX_QUEUE=1)
// ============================================================================
inline constexpr uint32_t kQ4PfAuxQueueMinTokens = 8192u;

inline constexpr bool q4_pf_aux_queue_eligible(uint32_t M, bool capturing, bool enabled) noexcept {
    return enabled && !capturing && M >= kQ4PfAuxQueueMinTokens;
}

inline std::atomic<int>& q4_pf_aux_queue_override_atom() noexcept {
    static std::atomic<int> atom{-1};
    return atom;
}

inline void q4_set_pf_aux_queue_override_for_test(int mode) noexcept {
    q4_pf_aux_queue_override_atom().store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

inline int q4_get_pf_aux_queue_override_for_test() noexcept {
    return q4_pf_aux_queue_override_atom().load(std::memory_order_relaxed);
}

inline bool q4_pf_aux_queue_enabled() noexcept {
    const int ov = q4_pf_aux_queue_override_atom().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool latched = q4_sf_parse_optin(std::getenv("MAGNETO_Q4_PF_AUX_QUEUE"));
    return latched;
}

}  // namespace magneto::qwen4
