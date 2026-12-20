// kernels/exl3_head_screen.hip — Exact 0-Bit-Diff EXL3 `HeadScreen` + Fast Top-16 for DFlash2 (`gfx1201`).
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`) by `cmake/HipR9700.cmake`.
// Implements 4-bit (and M=1 optional 2-bit) group-32 screening tables over reconstructed `W_eff`
// plus exact `v_dot2_f32_f16` + `H128_N` + `svh` rescoring (`exl3_dev::exact_dot_block_128`).
// [12-9A] The exact rescore is block-deduplicated + load-balanced by default (`k_exl3_hs_rescore_compact` ->
// `k_exl3_hs_rescore_dedup_p1` / `_p2`); `MAGNETO_EXL3_HS_DEDUP=0` selects the legacy per-candidate twin.
// [P13-W2] (1) The 2-bit table is a per-32-column-group Lloyd-Max quantizer (levels `s * {-1.5, -.5, .5, 1.5}`, u8 step
// code `s = code / 382.5`, 4 least-squares iterations at table build, rigorous per-segment `beta2` from the STORED
// levels); every 2-bit decoder (`hs2_wmma_group`, `k_exl3_hs_screen2_wmma<false | true>`, the legacy `_lds` twin and the
// SIMT `k_exl3_hs2_screen_m1`) reconstructs `(code / 6) * (2 q - 3)` and folds the -1.5 * sum(x) bias into a signed
// int8 dot, so the bound screen and the DFlash2 top-16 screen decode identically. (2) The single-row 2-bit screen is
// opt-in (`MAGNETO_EXL3_HS_2BIT_M1`). (3) `mc >= 2` chunks rescore with CROSS-ROW block dedup (u16 row mask per unique
// block, one trellis decode feeds every row, per-row `fdot2` order unchanged -> 0-bit-diff).
// [P14-W3] The 4-bit WMMA screens (`k_exl3_hs_screen_wmma`, `k_exl3_hs_top16_wmma`) load each lane's WMMA B fragment
// straight into registers (no LDS transpose, no barrier in the main loop, 2-deep prefetch); bit-identical to the legacy
// `_lds` twins kept behind `MAGNETO_EXL3_HS_WMMA_DIRECT=0`.
// [P15-W3] `MAGNETO_EXL3_HS_OPT` (default 0; "1" opts in): OPT twins of both 4-bit WMMA screens (uint4 K-tile loads + half-wave
// fragment exchange, 2 row tiles per wave iteration sharing one activation fetch, double-buffered stage, no work for
// rows beyond the active M) and of the cross-row dedup rescore (next-task prefetch, 8-row accumulators for mc <= 8).
// Bit-identical to the [P14-W3] kernels (kept as the OPT=0 A/B twins).
// [P16-W10] (1) `MAGNETO_EXL3_HS_TOP16_DEDUP` (default 1): the top-16 exact rescore decodes every distinct 128-column block of
// all rows' candidates ONCE (`k_exl3_hs_top16_dedup_compact` -> `k_exl3_hs_top16_rescore_dedup`, M in [2, 16]) instead of one
// whole block per (row, candidate); worklist in dead `HsWs` regions, workspace size unchanged. (2) `MAGNETO_EXL3_HS_SCREEN_W10`
// (default 1): `k_exl3_hs_screen_wmma_w10` and `k_exl3_hs_top16_wmma_w10` (Mact <= 8) stage the int8 activations once in LDS
// and keep a 3-deep weight prefetch ring. Both bit-identical to `0`.
// [P14-W3b] A candidate list longer than `kHsCandCap` no longer forces the full-vocabulary fallback when the dedup
// rescore is active: the filters flag every predicate row's 128-column block (`dd_bflag`) and the dedup compaction
// queues those blocks, so the rescored set is the complete predicate set (exactness argument unchanged). On TP = 2 the
// vocabulary shard WITHOUT the dominant token has a low seed in a flat logit region; its list routinely overflowed
// 8192 rows and every verify step paid `k_exl3_hs_fallback_p1` (~226 us). Legacy rescore (`MAGNETO_EXL3_HS_DEDUP=0`
// or V / 128 > 8192) keeps the old overflow -> fallback behaviour.
// [P28] `MAGNETO_EXL3_HS_MALL_P28` (default 1, "0" = everything above unchanged): the pipeline's bound screens store FP16
// round-toward-+inf bounds (`exl3_hs_f16_ceil_bits`, first half of the unchanged `u_buf` region; filters / rescore widen them
// exactly), and the dedup rescore chain is ONE single-pass launch (`k_exl3_hs_rescore_p28`: static block split over the filters'
// `dd_bflag`, cross-row decode, zero-`global_inv` last-arriver reduction). Exact `(id, value bits)` either way; see the header.
// [P29-W4] (1) 2-bit top-16 defaults: vocab threshold 100000 (TP = 2 shard included), rescore width 96. (2)
// `MAGNETO_EXL3_HS_TOP16_FUSE_P29W4` (default 1): `k_exl3_hs_top16_pick_p29w4` (register wave top-16, 1 barrier) and
// `k_exl3_hs_top16_sort_compact_p29w4` / `k_exl3_hs_top16_sort_p29w4` (register bitonic sort of the legacy network, fused
// with the dedup compaction). Bit-identical to `0`; see the kernel block comment.

#include "exl3_device.cuh"
#include "exl3_head_screen.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace magneto::kernels {

using namespace exl3_dev;

namespace {

constexpr uint32_t kHsRows         = kExl3HsMaxRows; // 16
constexpr uint32_t kHsGMax         = kExl3HsMaxK / 32u; // 256
constexpr uint32_t kHsSeedCap      = 512u;
constexpr uint32_t kHsTopSeeds     = 8u;
// [P13-W2] 8192 (was 4096): 16 * 8192 * 4 B = 512 KiB. A row whose candidate list overflows the cap is routed to the
// full-vocabulary exact fallback (`late_fb`, one row = V / 128 block dots on `fb_blks` blocks ~ 200+ us at V = 248K).
// The block-deduplicated rescore never evaluates more than V / 128 distinct blocks per row (= the fallback's own
// work), so every list that still fits the cap is at least as cheap as the fallback it replaces.
constexpr uint32_t kHsCandCap      = 8192u;
constexpr uint32_t kHsRescoreBlks  = 64u;
constexpr uint32_t kHsFbBlocks     = 96u;
constexpr uint32_t kHsScreenBlkMax = 480u;
constexpr uint32_t kHsFilterBlkMax = 60u;
constexpr uint32_t kHsNanBits      = 0x7FC00000u;
constexpr uint32_t kHsNoId         = 0xFFFFFFFFu;
constexpr uint32_t kHsTop16Blks    = 15u;
constexpr uint32_t kHsTop16PerBlk  = 16u;
constexpr uint32_t kHsTop16Rescore = 64u; // exact rescore width after the 4-bit screen
// [P13-W2] The 2-bit screen is ~5x noisier (rel L2 err ~0.34 vs ~0.07): a true top-16 token routinely lands at
// approximate rank 17..100, so the 2-bit path rescores the WHOLE pick pool (15 blocks x 16 = 240 candidates) exactly
// instead of the top 64 (measured: 64 -> 96.6 % recall of the true top-16). `kHsTop16PoolMax` is the pool size;
// `MAGNETO_EXL3_HS_TOP16_2BIT_RESCORE` (clamped to [64, 240]) tunes the 2-bit rescore width.
// [P29-W4] The unset-env default is `kHsTop16Rescore2Def` = 96 (was the whole 240-candidate pool): the exact top-16 then runs
// over the 96 best approximate candidates (sorted by `k_exl3_hs_top16_sort[_compact]_p29w4` / `k_exl3_hs_top16_sort`).
// [P29-W5] Default 64 (was 96): measured `decode-bench` +13.3 tok/s with unchanged accept_len; the finish kernel then
// runs `k_exl3_hs_top16_finish<2u>` (n_resc <= 64), and env overrides 65..128 use `<3u>` / `<4u>` instead of `<8u>`.
constexpr uint32_t kHsTop16PoolMax    = kHsTop16Blks * kHsTop16PerBlk;
constexpr uint32_t kHsTop16Rescore2Def = 64u;
static_assert(kHsTop16Rescore2Def >= kHsTop16Rescore && kHsTop16Rescore2Def <= kHsTop16PoolMax, "2-bit rescore default in [64, 240]");
constexpr float    kHsInv15        = 1.0f / 15.0f;
constexpr float    kHsU8ToNorm     = 2.0f / 255.0f;
constexpr float    kHsNormToU8     = 127.5f;
constexpr float    kHsAmaxMax      = 1.0e20f;

// [P13-W2] 2-bit Lloyd-Max table (`q2` + per-group step code). Per 32-column group of normalized weights `wn`
// (|wn| <= 1) the 4 levels are `s * {-1.5, -0.5, +0.5, +1.5}`, stored as `q in 0..3` (level `s * (q - 1.5)`) plus a u8
// step code with `s = code / 382.5` (code 255 -> s = 2/3, i.e. outer level = 1 = the row max). In the u8-weight units
// of `exl3_hs_upper_bound` (`wn = u8 * 2/255 - 1`, the `127.5` recentering is folded away) a weight is
//   (code / 6) * (2 q - 3),   2 q - 3 in {-3, -1, +1, +3},
// so one signed x signed int8 dot per group gives `sdp = sum_k a_k (2 q_k - 3) = 2 sum a q - 3 sum a` (the -1.5 * sum(x)
// bias is folded into the integer dot, once per group) and `D = (1 / 6) * sum_g code_g * sdp_g` in i32 + ONE float scale.
constexpr float    kHsLmCodePerStep = 382.5f;
constexpr float    kHsLmStepPerCode = 1.0f / 382.5f;
constexpr float    kHsLmStepMax     = 2.0f / 3.0f;
constexpr float    kHsInv6          = 1.0f / 6.0f;
constexpr float    kHsBeta2Pad      = 1.0e-6f; // absolute pad on beta2 (covers FP32 noise in the build-time error norm)

// [12-9A] Block-deduplicated + load-balanced exact rescore (`MAGNETO_EXL3_HS_DEDUP`, default ON).
//   kHsDdGridMax : stride of the per-(row, grid block) partial argmax arrays (`dd_bits` / `dd_uid`) = max flat grid.
//   kHsDdGridDef : default flat rescore grid (480 * 8 = 3840 waves: outside every `2048 k +- 64` stall band).
//   kHsDdLdsBlks : 128-column blocks the compact kernel can flag in LDS (1 byte each, 8 KiB) -> V <= 1,048,576;
//                  larger vocabularies keep the legacy per-candidate rescore.
//   Task word    : `(m << kHsDdRowShift) | nb` (row m < 16, block nb < 2^28); `kHsNoId` = queue drained.
constexpr uint32_t kHsDdGridMax    = 512u;
constexpr uint32_t kHsDdGridDef    = 480u;
constexpr uint32_t kHsDdLdsBlks    = 8192u;
constexpr uint32_t kHsDdRowShift   = 28u;
constexpr uint32_t kHsDdBlkMask    = (1u << kHsDdRowShift) - 1u;
static_assert(kHsRows <= (1u << (32u - kHsDdRowShift)), "task word needs 4 row bits");
static_assert(kHsDdLdsBlks <= kHsDdBlkMask && (kHsDdLdsBlks & 3u) == 0u, "task word / LDS flag words");
static_assert(kHsRows <= 32u, "per-row running argmax lives in the lanes of wave 0");

// ---------------------------------------------------------------------------------------------------------------
// Workspace
// ---------------------------------------------------------------------------------------------------------------
struct HsWs {
    int8_t*   a_i8;        // [16][kExl3HsMaxK] quantized activations
    float*    a_gsum;      // [16][256] exact group sums of a_i8
    float*    a_seg;       // [16][8]   segment L2 norms of a_i8 (rounded up)
    float*    m_scal;      // [4][16]   scale_a, sum_a, slop_d, ex_margin
    uint32_t* seed_ids;    // [16][512] per screen block best approximate row id
    uint32_t* seed_approx; // [16][512] per screen block best approximate float bits
    uint32_t* eval_bits;   // [16][8]   exact value bits of top-8 seeds
    uint32_t* eval_ids;    // [16][8]
    uint32_t* seed_bits;   // [16]
    // [P29-W2] [16] cross-rank filter / rescore-membership threshold bits, written by `k_exl3_hs_p2p_seed_max` (only read when the
    // exchange is active for the chunk). Lives in the spare words 16..31 of the 256 B `seed_bits` slot: no layout change.
    uint32_t* filter_seed_bits;
    uint32_t* seed_uid;    // [16]
    uint32_t* cand_cnt;    // [16]
    uint32_t* need_fb;     // [16]
    uint32_t* late_fb;     // [16]
    uint32_t* cand_ids;    // [16][kHsCandCap]
    uint32_t* fb_bits;     // [16][96]
    uint32_t* fb_uid;      // [16][96]
    // [12-9A] dedup rescore state. All of it is sized by `kHsRows` / V only (never by `rows`) and sits BEFORE
    // `u_buf`, so every `hs_bind(.., V, rows)` of the same V sees the same offsets.
    uint32_t* dd_cnt;      // [16]       unique 128-column blocks queued for row m (0 for fallback rows)
    uint32_t* dd_cur;      // [1]        atomic task cursor of the flat rescore grid (own 256 B slot)
    uint32_t* dd_tasks;    // [16][seg]  `(m << 28) | nb`, row m owns `[m * seg, m * seg + dd_cnt[m])`
    uint32_t* dd_bits;     // [16][512]  per (row, grid block) partial argmax value bits
    uint32_t* dd_uid;      // [16][512]  per (row, grid block) partial argmax ids
    // [P14-W3b] per-(row, 128-column block) candidate flag (1 byte, [16][kHsDdLdsBlks]): set by the filters for EVERY
    // row passing the candidate predicate, INCLUDING rows beyond `kHsCandCap`; zeroed per call by
    // `k_exl3_hs_pick_top8_seeds`. The dedup compaction builds its block queue from it, so a candidate-list overflow no
    // longer needs the full-vocabulary fallback when the dedup rescore is active.
    uint8_t*  dd_bflag;
    float*    u_buf;       // [rows][Vp] F32, or ([P28] `u16 != 0`) [rows][Vp] FP16 round-up bounds in the first half of the region
    uint32_t  u16;         // [P28] 0 = F32 bounds (pre-P28), 1 = FP16 `exl3_hs_f16_ceil_bits` bounds (set by the pipeline host)
};

// [P28] Spare words of the 256 B `dd_cur` slot (words 0 / 1 = the dedup queue cursor / length of the pre-P28 and top-16 paths):
// `k_exl3_hs_rescore_p28`'s last-arriver ticket and its per-row distinct-block scratch counters. Both are cleared by
// `k_exl3_hs_pick_top8_seeds` at the start of every pipeline chunk (robust to a poisoned workspace) AND self-reset to 0 by the rescore.
constexpr uint32_t kHsP28TicketWord = 32u;
constexpr uint32_t kHsP28CntWord    = 48u;
static_assert(kHsP28CntWord + kHsRows <= 64u, "P28 counters live inside the 256 B dd_cur slot");

struct HsLayout {
    uint64_t a_i8, a_gsum, a_seg, m_scal, seed_ids, seed_approx, eval_bits, eval_ids, seed_bits, seed_uid, cand_cnt,
        need_fb, late_fb, cand_ids, fb_bits, fb_uid, dd_cnt, dd_cur, dd_tasks, dd_bits, dd_uid, dd_bflag, u_buf, total;
};

constexpr uint64_t hs_align256(uint64_t x) noexcept { return (x + 255ULL) & ~255ULL; }
constexpr uint64_t hs_vpad(uint32_t V) noexcept { return (static_cast<uint64_t>(V) + 3ULL) & ~3ULL; }

// [P13-W2] The 2-bit table is ONE buffer: `[V][K / 4]` packed q2 payload, then (256 B aligned) `[V][G]` u8 Lloyd-Max
// step codes (`G = ceil(K / 32)`). The 4-bit `gscale` table is no longer used by any 2-bit decoder.
constexpr uint64_t hs2_payload_bytes(uint32_t V, uint32_t K) noexcept {
    return hs_align256(static_cast<uint64_t>(V) * ((static_cast<uint64_t>(K) + 3ULL) / 4ULL));
}
constexpr uint64_t hs2_code_bytes(uint32_t V, uint32_t K) noexcept {
    return hs_align256(static_cast<uint64_t>(V) * ((static_cast<uint64_t>(K) + 31ULL) / 32ULL));
}

// Per-row capacity of the unique-block task queue. The dedup rescore only runs for V / 128 <= kHsDdLdsBlks (== 8192 ==
// kHsCandCap), so `seg == V / 128` there: a row can never own more distinct blocks than that, whatever its
// candidate count ([P14-W3b]: overflowing rows are rescored through `dd_bflag`, see `k_exl3_hs_filter`).
constexpr uint32_t hs_dd_seg(uint32_t V) noexcept {
    const uint32_t nblk = V >> 7;
    const uint32_t seg  = (nblk < kHsCandCap) ? nblk : kHsCandCap;
    return (seg == 0u) ? 1u : seg;
}

HsLayout hs_layout(uint32_t V, uint32_t rows) noexcept {
    HsLayout L{};
    uint64_t off = 0;
    auto take = [&off](uint64_t bytes) {
        const uint64_t o = off;
        off += hs_align256(bytes);
        return o;
    };
    L.a_i8        = take(uint64_t(kHsRows) * kExl3HsMaxK);
    L.a_gsum      = take(uint64_t(kHsRows) * kHsGMax * 4ULL);
    L.a_seg       = take(uint64_t(kHsRows) * 8ULL * 4ULL);
    L.m_scal      = take(4ULL * kHsRows * 4ULL);
    L.seed_ids    = take(uint64_t(kHsRows) * kHsSeedCap * 4ULL);
    L.seed_approx = take(uint64_t(kHsRows) * kHsSeedCap * 4ULL);
    L.eval_bits   = take(uint64_t(kHsRows) * kHsTopSeeds * 4ULL);
    L.eval_ids    = take(uint64_t(kHsRows) * kHsTopSeeds * 4ULL);
    L.seed_bits   = take(kHsRows * 4ULL);
    L.seed_uid    = take(kHsRows * 4ULL);
    L.cand_cnt    = take(kHsRows * 4ULL);
    L.need_fb     = take(kHsRows * 4ULL);
    L.late_fb     = take(kHsRows * 4ULL);
    L.cand_ids    = take(uint64_t(kHsRows) * kHsCandCap * 4ULL);
    L.fb_bits     = take(uint64_t(kHsRows) * kHsFbBlocks * 4ULL);
    L.fb_uid      = take(uint64_t(kHsRows) * kHsFbBlocks * 4ULL);
    L.dd_cnt      = take(kHsRows * 4ULL);
    L.dd_cur      = take(4ULL);
    L.dd_tasks    = take(uint64_t(kHsRows) * hs_dd_seg(V) * 4ULL);
    L.dd_bits     = take(uint64_t(kHsRows) * kHsDdGridMax * 4ULL);
    L.dd_uid      = take(uint64_t(kHsRows) * kHsDdGridMax * 4ULL);
    L.dd_bflag    = take(uint64_t(kHsRows) * kHsDdLdsBlks);  // [P14-W3b] 128 KiB, V-independent, before `u_buf`
    L.u_buf       = take(uint64_t(rows) * hs_vpad(V) * 4ULL);
    L.total       = off;
    return L;
}

HsWs hs_bind(void* base, uint32_t V, uint32_t rows) noexcept {
    const HsLayout L = hs_layout(V, rows);
    auto* b = static_cast<uint8_t*>(base);
    HsWs w{};
    w.a_i8        = reinterpret_cast<int8_t*>(b + L.a_i8);
    w.a_gsum      = reinterpret_cast<float*>(b + L.a_gsum);
    w.a_seg       = reinterpret_cast<float*>(b + L.a_seg);
    w.m_scal      = reinterpret_cast<float*>(b + L.m_scal);
    w.seed_ids    = reinterpret_cast<uint32_t*>(b + L.seed_ids);
    w.seed_approx = reinterpret_cast<uint32_t*>(b + L.seed_approx);
    w.eval_bits   = reinterpret_cast<uint32_t*>(b + L.eval_bits);
    w.eval_ids    = reinterpret_cast<uint32_t*>(b + L.eval_ids);
    w.seed_bits   = reinterpret_cast<uint32_t*>(b + L.seed_bits);
    static_assert(2u * kHsRows * sizeof(uint32_t) <= 256u, "filter_seed_bits fits in 256B seed_bits slot");
    w.filter_seed_bits = w.seed_bits + kHsRows;  // [P29-W2] words 16..31 of the (256 B aligned) `seed_bits` slot
    w.seed_uid    = reinterpret_cast<uint32_t*>(b + L.seed_uid);
    w.cand_cnt    = reinterpret_cast<uint32_t*>(b + L.cand_cnt);
    w.need_fb     = reinterpret_cast<uint32_t*>(b + L.need_fb);
    w.late_fb     = reinterpret_cast<uint32_t*>(b + L.late_fb);
    w.cand_ids    = reinterpret_cast<uint32_t*>(b + L.cand_ids);
    w.fb_bits     = reinterpret_cast<uint32_t*>(b + L.fb_bits);
    w.fb_uid      = reinterpret_cast<uint32_t*>(b + L.fb_uid);
    w.dd_cnt      = reinterpret_cast<uint32_t*>(b + L.dd_cnt);
    w.dd_cur      = reinterpret_cast<uint32_t*>(b + L.dd_cur);
    w.dd_tasks    = reinterpret_cast<uint32_t*>(b + L.dd_tasks);
    w.dd_bits     = reinterpret_cast<uint32_t*>(b + L.dd_bits);
    w.dd_uid      = reinterpret_cast<uint32_t*>(b + L.dd_uid);
    w.dd_bflag    = b + L.dd_bflag;
    w.u_buf       = reinterpret_cast<float*>(b + L.u_buf);
    w.u16         = 0u;
    return w;
}

__device__ __forceinline__ bool hs_amax_ok(float amax) {
    return ink_isfinite(amax) && (amax >= 0.0f) && (amax <= kHsAmaxMax);
}

__device__ __forceinline__ void hs_argmax_merge(uint32_t& bits, uint32_t& uid, uint32_t ob, uint32_t ou) {
    if (ink_argmax_better(__uint_as_float(ob), ou, __uint_as_float(bits), uid)) {
        bits = ob;
        uid  = ou;
    }
}

__device__ __forceinline__ void hs_wave_argmax(uint32_t& bits, uint32_t& uid) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t ob = __shfl_xor(bits, off);
        const uint32_t ou = __shfl_xor(uid, off);
        hs_argmax_merge(bits, uid, ob, ou);
    }
}

__device__ __forceinline__ uint16_t hs_f32_to_f16_up(float x) {
    if (!(x >= 0.0f)) return 0x7C00u;
    uint16_t h = __half_as_ushort(__float2half_rn(x));
    if (h < 0x7C00u && __half2float(__ushort_as_half(h)) < x) ++h;
    return h;
}

// [P28] Exact binary16 -> binary32 widening on the raw bits (integer path + one exact power-of-two scale for subnormals, so the
// result never depends on the FP16 / FP32 denormal modes): the inverse embedding of `exl3_hs_f16_ceil_bits`.
__device__ __forceinline__ float hs_f16_bits_to_f32(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    if (e == 0x1Fu) return __uint_as_float(s | 0x7F800000u | (m << 13));
    if (e != 0u) return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
    const float mag = static_cast<float>(m) * 0x1.0p-24f;  // m < 2^10: exact, and a NORMAL f32 (or +0) result
    return (s != 0u) ? -mag : mag;
}

// [P28] `u_buf` element store in the active width: `u16 != 0` stores the FP16 round-toward-+inf bound (half(stored) >= u).
__device__ __forceinline__ void hs_store_u(float* u_buf, uint32_t u16, uint64_t i, float u) {
    if (u16 != 0u) {
        reinterpret_cast<uint16_t*>(u_buf)[i] = exl3_hs_f16_ceil_bits(__float_as_uint(u));
    } else {
        u_buf[i] = u;
    }
}

// [P28] 4 consecutive `u_buf` elements starting at element `i4` (a multiple of 4: 16 B F32 / 8 B FP16 aligned loads).
__device__ __forceinline__ float4 hs_load_u4(const float* u_buf, uint32_t u16, uint64_t i4) {
    if (u16 != 0u) {
        const uint2 h = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(u_buf) + i4);
        return make_float4(hs_f16_bits_to_f32(h.x & 0xFFFFu), hs_f16_bits_to_f32(h.x >> 16), hs_f16_bits_to_f32(h.y & 0xFFFFu),
                           hs_f16_bits_to_f32(h.y >> 16));
    }
    return *reinterpret_cast<const float4*>(u_buf + i4);
}

__device__ __forceinline__ int32_t hs_group_sdot(const uint4& w, const uint32_t (&a)[8]) {
    constexpr uint32_t kM = 0x0F0F0F0Fu;
    int32_t d = 0;
    d = sudot4(a[0], w.x & kM, d);
    d = sudot4(a[1], (w.x >> 4) & kM, d);
    d = sudot4(a[2], w.y & kM, d);
    d = sudot4(a[3], (w.y >> 4) & kM, d);
    d = sudot4(a[4], w.z & kM, d);
    d = sudot4(a[5], (w.z >> 4) & kM, d);
    d = sudot4(a[6], w.w & kM, d);
    d = sudot4(a[7], (w.w >> 4) & kM, d);
    return d;
}

__device__ __forceinline__ int32_t hs2_group_sdot(const uint2& w, const uint32_t (&a)[8]) {
    constexpr uint32_t kM = 0x03030303u;
    int32_t d = 0;
    d = sudot4(a[0], w.x & kM, d);
    d = sudot4(a[1], (w.x >> 2) & kM, d);
    d = sudot4(a[2], (w.x >> 4) & kM, d);
    d = sudot4(a[3], (w.x >> 6) & kM, d);
    d = sudot4(a[4], w.y & kM, d);
    d = sudot4(a[5], (w.y >> 2) & kM, d);
    d = sudot4(a[6], (w.y >> 4) & kM, d);
    d = sudot4(a[7], (w.y >> 6) & kM, d);
    return d;
}

__device__ __forceinline__ float hs_wave_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
    return v; // XOR-butterfly + commutative add: bit-identical on every lane
}

__device__ __forceinline__ float hs_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off));
    return v;
}

// [P13-W2] Per-32-column-group Lloyd-Max 2-bit quantizer (one weight per lane, wave32 cooperative; results are
// lane-uniform). Levels `s * {-1.5, -0.5, +0.5, +1.5}` with `s = code / 382.5`, `code` in 0..255 (u8). Starts at the
// extreme-fitting `s0 = amax / 1.5`, then 4 least-squares iterations (nearest-level assignment -> closed form
// `s = sum(w * l) / sum(l * l)`, `l = q - 1.5`). Every candidate is scored AFTER snapping `s` to its u8 code, with the
// exact nearest-level assignment the decoder reconstructs, and the best (lowest squared error) snapped candidate wins,
// so the returned `esq` is the true error of the stored representation (feeds `beta2`).
__device__ __forceinline__ void hs_lloyd_max_q2(float wn, int32_t& q_best, int32_t& code_best, float& esq_best) {
    float s   = hs_wave_max(fabsf(wn)) * (1.0f / 1.5f);
    esq_best  = __builtin_inff();
    q_best    = 1;
    code_best = 0;
#pragma unroll
    for (int it = 0; it < 5; ++it) {
        int32_t code = static_cast<int32_t>(rintf(s * kHsLmCodePerStep));
        code         = (code < 0) ? 0 : ((code > 255) ? 255 : code);
        const float st = static_cast<float>(code) * kHsLmStepPerCode;
        int32_t     q  = 1;
        if (code > 0) {
            q = static_cast<int32_t>(rintf(wn / st + 1.5f));
            q = (q < 0) ? 0 : ((q > 3) ? 3 : q);
        }
        const float e   = wn - st * (static_cast<float>(q) - 1.5f);
        const float esq = hs_wave_sum(e * e);
        if (esq < esq_best) {
            esq_best  = esq;
            q_best    = q;
            code_best = code;
        }
        if (it < 4) {
            int32_t qc = 1;
            if (s > 0.0f) {
                qc = static_cast<int32_t>(rintf(wn / s + 1.5f));
                qc = (qc < 0) ? 0 : ((qc > 3) ? 3 : qc);
            }
            const float lv  = static_cast<float>(qc) - 1.5f;
            const float num = hs_wave_sum(wn * lv);
            const float den = hs_wave_sum(lv * lv); // >= 32 * 0.25
            const float sn  = num / den;
            s               = (sn > 0.0f) ? fminf(sn, kHsLmStepMax) : 0.0f;
        }
    }
}

// Signed A x SIGNED B int8 WMMA (`v_wmma_i32_16x16x16_iu8`, both sign flags set). The 2-bit decoders feed it
// `2 q - 3` (a signed byte), the activations stay signed int8.
__device__ __forceinline__ v8i32 hs_wmma_i32_ss(uint2 a_i8x8, uint2 b_i8x8, v8i32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    const v2i32 av = {static_cast<int32_t>(a_i8x8.x), static_cast<int32_t>(a_i8x8.y)};
    const v2i32 bv = {static_cast<int32_t>(b_i8x8.x), static_cast<int32_t>(b_i8x8.y)};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, c, false);
#else
    (void)a_i8x8;
    (void)b_i8x8;
    return c;
#endif
}

// 4 packed 2-bit fields (byte b holds q at bits 2 SH .. 2 SH + 1 of byte b) -> 4 signed bytes `2 q - 3`.
// `((q << 1) + 0x7D) ^ 0x80` per byte (never carries: 0x7D..0x83), 4 VALU ops, no per-field mask table.
template <uint32_t SH>
__device__ __forceinline__ uint32_t hs2_b_signed(uint32_t wp) {
    uint32_t x;
    if constexpr (SH == 0u) {
        x = (wp << 1) & 0x06060606u;
    } else {
        x = (wp >> (SH - 1u)) & 0x06060606u;
    }
    return (x + 0x7D7D7D7Du) ^ 0x80808080u;
}

// ---------------------------------------------------------------------------------------------------------------
// Startup Table Build over chunk `[n0, n0 + cn)` of reconstructed `W_eff_f16[K, cn]`.
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_build_chunk(const uint16_t* __restrict__ w_f16,
                           const uint16_t* __restrict__ suh_f16,
                           uint8_t* __restrict__ q4_out,
                           uint16_t* __restrict__ gs_out,
                           uint16_t* __restrict__ beta_out,
                           float* __restrict__ srow_out,
                           uint16_t* __restrict__ wl2_out,
                           uint8_t* __restrict__ q2_out,
                           uint8_t* __restrict__ sc2_out, // [V][G] u8 Lloyd-Max step codes (`q2_out` + `hs2_payload_bytes`)
                           uint16_t* __restrict__ beta2_out,
                           uint32_t K,
                           uint32_t n0,
                           uint32_t cn) {
    __shared__ __attribute__((aligned(16))) uint16_t s_w[32][260];
    __shared__ float s_amax[32];

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t rbase = blockIdx.x * 32u;
    if (rbase >= cn) return;

    const uint32_t rl   = rbase + lane;
    const bool     r_ok = rl < cn;
    const uint32_t rabs = n0 + rl;
    const uint32_t segs = ((K & 255u) == 0u) ? 8u : 1u;
    const uint32_t G    = K >> 5;

    (void)suh_f16;
    float am = 0.0f, w2 = 0.0f;
    if (r_ok) {
        for (uint32_t k = wave; k < K; k += 8u) {
            const float wval = __half2float(__ushort_as_half(w_f16[static_cast<uint64_t>(k) * cn + rl]));
            const float aw   = fabsf(wval);
            if (aw > am) am = aw;
            w2 += wval * wval;
        }
    }
    float* s_p = reinterpret_cast<float*>(&s_w[0][0]);
    s_p[wave * 32u + lane]        = am;
    s_p[256u + wave * 32u + lane] = w2;
    lds_barrier();
    if (wave == 0u) {
        float bm = s_p[lane];
        float bw = s_p[256u + lane];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            bm  = fmaxf(bm, s_p[w * 32u + lane]);
            bw += s_p[256u + w * 32u + lane];
        }
        const float sr = (bm > 1.0e-12f) ? bm : 1.0e-12f;
        s_amax[lane]   = sr;
        if (r_ok) {
            srow_out[rabs]      = sr;
            const float norm_l2 = sqrtf(bw) / sr;
            wl2_out[rabs]       = hs_f32_to_f16_up(norm_l2 * 1.0005f);
        }
    }
    lds_barrier();

    const bool     do_q2    = (q2_out != nullptr && sc2_out != nullptr && beta2_out != nullptr);
    const uint32_t n_seg256 = (K + 255u) >> 8;
    float          seg1_err[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    float          seg1_err2[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t c256 = 0u; c256 < n_seg256; ++c256) {
        const uint32_t k_base = c256 * 256u;
        const uint32_t k_cnt  = min(256u, K - k_base);
        for (uint32_t kl = wave; kl < k_cnt; kl += 8u) {
            s_w[lane][kl] = r_ok ? w_f16[static_cast<uint64_t>(k_base + kl) * cn + rl] : 0u;
        }
        lds_barrier();

#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t rw  = wave * 4u + j;
            const uint32_t row = n0 + rbase + rw;
            if ((rbase + rw) >= cn) continue;
            const float    sr     = s_amax[rw];
            const float    inv_sr = 1.0f / sr;
            const uint32_t ng_c   = k_cnt >> 5;

            float c_e2 = 0.0f, c_e2_q2 = 0.0f;
            for (uint32_t gl = 0u; gl < ng_c; ++gl) {
                const uint32_t g  = c256 * 8u + gl;
                const uint32_t kl = gl * 32u + lane;
                const float    wn = __half2float(__ushort_as_half(s_w[rw][kl])) * inv_sr;

                float lo_n = wn, hi_n = wn;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    lo_n = fminf(lo_n, __shfl_xor(lo_n, off));
                    hi_n = fmaxf(hi_n, __shfl_xor(hi_n, off));
                }
                int32_t lo_i = static_cast<int32_t>(floorf((lo_n + 1.0f) * kHsNormToU8));
                lo_i         = (lo_i < 0) ? 0 : ((lo_i > 255) ? 255 : lo_i);
                const float lo_r = static_cast<float>(lo_i) * kHsU8ToNorm - 1.0f;
                int32_t     sp_i = static_cast<int32_t>(ceilf((hi_n - lo_r) * kHsNormToU8));
                sp_i             = (sp_i < 0) ? 0 : ((sp_i > 255) ? 255 : sp_i);
                const float sp_r = static_cast<float>(sp_i) * kHsU8ToNorm;

                const float inv_step4 = (sp_r > 0.0f) ? (15.0f / sp_r) : 0.0f;
                int32_t     q4        = static_cast<int32_t>(rintf((wn - lo_r) * inv_step4));
                q4                    = (q4 < 0) ? 0 : ((q4 > 15) ? 15 : q4);
                const float wh4       = lo_r + static_cast<float>(q4) * (sp_r * kHsInv15);
                const float e4        = wn - wh4;
                float       esq4      = e4 * e4;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) esq4 += __shfl_xor(esq4, off);
                c_e2 += esq4;

                const uint32_t ql_hi = static_cast<uint32_t>(__shfl_xor(q4, 4, 32));
                uint32_t       wpk   = ((lane & 4u) == 0u)
                                           ? ((static_cast<uint32_t>(q4) | (ql_hi << 4)) << ((lane & 3u) * 8u))
                                           : 0u;
                wpk |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(wpk), 1, 32));
                wpk |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(wpk), 2, 32));
                const uint32_t wpk_y = static_cast<uint32_t>(__shfl(static_cast<int>(wpk), 8, 32));
                const uint32_t wpk_z = static_cast<uint32_t>(__shfl(static_cast<int>(wpk), 16, 32));
                const uint32_t wpk_w = static_cast<uint32_t>(__shfl(static_cast<int>(wpk), 24, 32));
                if (lane == 0u) {
                    reinterpret_cast<uint4*>(q4_out + static_cast<uint64_t>(row) * (K >> 1))[g] =
                        make_uint4(wpk, wpk_y, wpk_z, wpk_w);
                    gs_out[static_cast<uint64_t>(row) * G + g] = static_cast<uint16_t>(lo_i | (sp_i << 8));
                }

                if (do_q2) {
                    // [P13-W2] Lloyd-Max 2-bit group: levels `s * {-1.5, -.5, .5, 1.5}`, `s = code / 382.5`. `esq2` is
                    // the exact squared error of the STORED (code-snapped) representation -> `beta2`.
                    int32_t q2 = 1, code2 = 0;
                    float   esq2 = 0.0f;
                    hs_lloyd_max_q2(wn, q2, code2, esq2);
                    c_e2_q2 += esq2;

                    const uint32_t ql1  = static_cast<uint32_t>(__shfl_xor(q2, 4, 32));
                    const uint32_t ql2  = static_cast<uint32_t>(__shfl_xor(q2, 8, 32));
                    const uint32_t ql3  = static_cast<uint32_t>(__shfl_xor(q2, 12, 32));
                    uint32_t       wpk2 = ((lane & 12u) == 0u)
                                              ? ((static_cast<uint32_t>(q2) | (ql1 << 2) | (ql2 << 4) | (ql3 << 6))
                                                 << ((lane & 3u) * 8u))
                                              : 0u;
                    wpk2 |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(wpk2), 1, 32));
                    wpk2 |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(wpk2), 2, 32));
                    const uint32_t w1 = static_cast<uint32_t>(__shfl(static_cast<int>(wpk2), 16, 32));
                    if (lane == 0u) {
                        reinterpret_cast<uint2*>(q2_out + static_cast<uint64_t>(row) * (K >> 2))[g] =
                            make_uint2(wpk2, w1);
                        sc2_out[static_cast<uint64_t>(row) * G + g] = static_cast<uint8_t>(code2);
                    }
                }
            }
            if (segs == 8u) {
                if (lane == 0u) {
                    beta_out[static_cast<uint64_t>(row) * 8u + c256] = hs_f32_to_f16_up(sqrtf(c_e2) * 1.0005f);
                    if (do_q2) {
                        beta2_out[static_cast<uint64_t>(row) * 8u + c256] =
                            hs_f32_to_f16_up(sqrtf(c_e2_q2) * 1.0005f + kHsBeta2Pad);
                    }
                }
            } else {
                seg1_err[j]  += c_e2;
                seg1_err2[j] += c_e2_q2;
            }
        }
        lds_barrier();
    }

    if (segs == 1u) {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t rw  = wave * 4u + j;
            const uint32_t row = n0 + rbase + rw;
            if ((rbase + rw) >= cn) continue;
            if (lane < 8u) {
                const uint16_t b4 = (lane == 0u) ? hs_f32_to_f16_up(sqrtf(seg1_err[j]) * 1.0005f) : 0u;
                beta_out[static_cast<uint64_t>(row) * 8u + lane] = b4;
                if (do_q2) {
                    const uint16_t b2 = (lane == 0u) ? hs_f32_to_f16_up(sqrtf(seg1_err2[j]) * 1.0005f + kHsBeta2Pad) : 0u;
                    beta2_out[static_cast<uint64_t>(row) * 8u + lane] = b2;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Stage 0: activation prep for 1..16 rows (`blockIdx.x` = row m, 256 threads).
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_prep_a(const uint16_t* __restrict__ x_bf16,
                      const __half* __restrict__ x_rot_f16,
                      const __half* __restrict__ suh_f16,
                      HsWs ws,
                      uint32_t K,
                      uint32_t m_off) {
    (void)x_bf16;
    (void)suh_f16;
    __shared__ float   s_x[kExl3HsMaxK];
    __shared__ float   s_wmax[8];
    __shared__ float   s_wx2[8];
    __shared__ int32_t s_sq[kHsGMax];
    __shared__ float   s_ex2[8];
    __shared__ int32_t s_wsum[8];
    __shared__ int32_t s_wl1[8];
    __shared__ float   s_row_amax;

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t G    = K >> 5;
    const uint64_t rbas = static_cast<uint64_t>(m + m_off) * K;

    float am = 0.0f, x2 = 0.0f;
    for (uint32_t ch = wave; ch < (K >> 7); ch += 8u) {
        const uint32_t c4 = ch * 128u + lane * 4u;
        const float4   xr = ld_f16x4(x_rot_f16 + rbas + c4);
        s_x[c4 + 0u] = xr.x; s_x[c4 + 1u] = xr.y; s_x[c4 + 2u] = xr.z; s_x[c4 + 3u] = xr.w;
        am  = fmaxf(am, fmaxf(fmaxf(fabsf(xr.x), fabsf(xr.y)), fmaxf(fabsf(xr.z), fabsf(xr.w))));
        x2 += xr.x * xr.x + xr.y * xr.y + xr.z * xr.z + xr.w * xr.w;
    }
    if (!ink_isfinite(x2) || !ink_isfinite(am)) am = __builtin_inff();
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am  = fmaxf(am, __shfl_xor(am, off));
        x2  += __shfl_xor(x2, off);
    }
    if (lane == 0u) {
        s_wmax[wave] = am;
        s_wx2[wave]  = x2;
    }
    lds_barrier();
    if (tid == 0u) {
        float ram = s_wmax[0];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) ram = fmaxf(ram, s_wmax[w]);
        s_row_amax = ram;
    }
    lds_barrier();

    const float ram     = s_row_amax;
    const bool  ok      = hs_amax_ok(ram);
    const float scale_a = ok ? (ram / 127.0f) : 0.0f;
    const float inv_s   = (ok && scale_a > 0.0f) ? (1.0f / scale_a) : 0.0f;

    int32_t suma_t = 0, l1_t = 0;
    float   ex2_t = 0.0f;
    int8_t* a_dst = ws.a_i8 + static_cast<uint64_t>(m) * kExl3HsMaxK;
    for (uint32_t g = tid; g < G; g += 256u) {
        int32_t gsum = 0, gsq = 0;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint32_t k  = g * 32u + i;
            const float    xf = s_x[k];
            int32_t        q  = ok ? static_cast<int32_t>(rintf(xf * inv_s)) : 0;
            q                 = (q > 127) ? 127 : ((q < -127) ? -127 : q);
            a_dst[k]          = static_cast<int8_t>(q);
            gsum += q;
            gsq  += q * q;
            l1_t += (q < 0) ? -q : q;
            const float ex = xf - static_cast<float>(q) * scale_a;
            ex2_t += ex * ex;
        }
        s_sq[g]                    = gsq;
        ws.a_gsum[m * kHsGMax + g] = static_cast<float>(gsum);
        suma_t += gsum;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        suma_t += __shfl_xor(suma_t, off);
        l1_t   += __shfl_xor(l1_t, off);
        ex2_t  += __shfl_xor(ex2_t, off);
    }
    if (lane == 0u) {
        s_wsum[wave] = suma_t;
        s_wl1[wave]  = l1_t;
        s_ex2[wave]  = ex2_t;
    }
    lds_barrier();

    if (tid < 8u) {
        const uint32_t segs = ((K & 255u) == 0u) ? 8u : 1u;
        float          norm = 0.0f;
        if (tid < segs) {
            const uint32_t SG = G / segs;
            int32_t        tot = 0;
            for (uint32_t k = 0u; k < SG; ++k) tot += s_sq[tid * SG + k];
            norm = sqrtf(static_cast<float>(tot)) * 1.00001f;
        }
        ws.a_seg[m * 8u + tid] = norm;
    }
    if (tid == 8u) {
        int32_t sum_tot = 0, l1_tot = 0;
        float   ex2_tot = 0.0f, x2_tot = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            sum_tot += s_wsum[w];
            l1_tot  += s_wl1[w];
            ex2_tot += s_ex2[w];
            x2_tot  += s_wx2[w];
        }
        const float sumaf     = static_cast<float>(sum_tot);
        const float slop_d    = (static_cast<float>(G + 8u) * 255.0f + 1100.0f) * 0x1.0p-23f * static_cast<float>(l1_tot) +
                                400.0f * 0x1.0p-23f * fabsf(sumaf);
        const float ex_margin = sqrtf(ex2_tot) + 0x1.0p-11f * sqrtf(x2_tot);
        ws.m_scal[m]          = scale_a;
        ws.m_scal[16u + m]    = sumaf;
        ws.m_scal[32u + m]    = slop_d;
        ws.m_scal[48u + m]    = (ok && ink_isfinite(ex_margin)) ? ex_margin : __builtin_inff();
    }
}

struct HsScreenArgs {
    const int8_t*   a_i8;
    const uint8_t*  q4;
    const uint16_t* gs16;
    const uint16_t* beta16;
    const float*    s_row;
    const uint16_t* wl2;
    const float*    a_gsum;
    const float*    a_seg;
    const float*    m_scal;
    uint32_t*       seed_ids;
    uint32_t*       seed_approx;
    float*          u_buf;
    uint32_t        V, Vp, K, G, Mact;
    uint32_t        u16;  // [P28] bound screens: 1 = store FP16 round-up bounds (`hs_store_u`); top-16 screens never set it
};

template <int NI>
struct HsRowRegs {
    uint4    q[NI];
    uint32_t gs[NI];
    float    beta;
    float    sr;
    float    wl2;
};

template <int NI>
__device__ __forceinline__ void hs_load_row(HsRowRegs<NI>& d, const HsScreenArgs& a, uint32_t r, uint32_t lane) {
    const bool      valid = r < a.V;
    const uint64_t  rr    = valid ? static_cast<uint64_t>(r) : 0ULL;
    const uint4*    qrow  = reinterpret_cast<const uint4*>(a.q4) + rr * a.G;
    const uint16_t* grow  = a.gs16 + rr * a.G;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const uint32_t g  = lane + 32u * static_cast<uint32_t>(i);
        const bool     ok = valid && (g < a.G);
        d.q[i]  = ok ? qrow[g] : make_uint4(0u, 0u, 0u, 0u);
        d.gs[i] = ok ? static_cast<uint32_t>(grow[g]) : 0u;
    }
    d.beta = (valid && lane < 8u) ? __half2float(__ushort_as_half(a.beta16[rr * 8u + lane])) : 0.0f;
    d.sr   = valid ? a.s_row[r] : 0.0f;
    d.wl2  = valid ? __half2float(__ushort_as_half(a.wl2[r])) : 0.0f;
}

__device__ __forceinline__ float exl3_hs_upper_bound(float acc, float sum_m, float scale_a, float sr, float wl2,
                                                     float pb, float slop_d, float ex_margin, float& out_val) {
    const float D       = acc - 127.5f * sum_m;
    const float cc_raw  = scale_a * sr;
    const float cc      = (scale_a * kHsU8ToNorm) * sr;
    const float val     = cc * D;
    out_val             = val;
    const float err_bnd = fabsf(cc_raw) * pb + (ex_margin * sr) * wl2 + fabsf(cc) * slop_d + 0x1.0p-21f * fabsf(val);
    float       u       = val + err_bnd * 1.0001f + 1.0e-20f;
    if (!ink_isfinite(u)) u = __builtin_inff();
    return u;
}

template <int MT, int NI>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_screen(const HsScreenArgs args) {
    constexpr bool     kLds  = (MT > 1);
    constexpr uint32_t kCapK = 4096u;
    [[maybe_unused]] __shared__ uint4 s_a[kLds ? (MT * kCapK / 16u) : 1u];
    __shared__ float    s_bv[8][MT];
    __shared__ uint32_t s_bi[8][MT];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t V    = args.V;
    const uint32_t G    = args.G;
    const uint32_t K    = args.K;
    const uint32_t Mact = args.Mact;

    if constexpr (kLds) {
        for (uint32_t m = 0u; m < Mact; ++m) {
            const uint4* a16 = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(m) * kExl3HsMaxK);
            for (uint32_t i = tid; i < (K >> 4); i += 256u) {
                s_a[m * (K >> 4) + i] = a16[i];
            }
        }
        lds_barrier();
    }

    float gsr[MT][NI];
    float anl[MT];
    float scm[MT], sum_m[MT], slp[MT], exm[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const bool act = static_cast<uint32_t>(m) < Mact;
        scm[m]   = act ? args.m_scal[m] : 0.0f;
        sum_m[m] = act ? args.m_scal[16 + m] : 0.0f;
        slp[m]   = act ? args.m_scal[32 + m] : 0.0f;
        exm[m]   = act ? args.m_scal[48 + m] : 0.0f;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const uint32_t g = lane + 32u * static_cast<uint32_t>(i);
            gsr[m][i] = (act && g < G) ? args.a_gsum[static_cast<uint32_t>(m) * kHsGMax + g] : 0.0f;
        }
        anl[m] = (act && lane < 8u) ? args.a_seg[static_cast<uint32_t>(m) * 8u + lane] : 0.0f;
    }
    [[maybe_unused]] uint32_t areg[(MT == 1) ? NI : 1][8];
    if constexpr (MT == 1) {
        const uint4* a16 = reinterpret_cast<const uint4*>(args.a_i8);
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const uint32_t g  = lane + 32u * static_cast<uint32_t>(i);
            uint4          v0 = make_uint4(0u, 0u, 0u, 0u);
            uint4          v1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < G) {
                v0 = a16[2u * g];
                v1 = a16[2u * g + 1u];
            }
            areg[i][0] = v0.x; areg[i][1] = v0.y; areg[i][2] = v0.z; areg[i][3] = v0.w;
            areg[i][4] = v1.x; areg[i][5] = v1.y; areg[i][6] = v1.z; areg[i][7] = v1.w;
        }
    }

    float    bv[MT];
    uint32_t bi[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        bv[m] = __uint_as_float(kHsNanBits);
        bi[m] = kHsNoId;
    }

    auto process = [&](const HsRowRegs<NI>& cur, uint32_t r) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (static_cast<uint32_t>(m) < Mact) {
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const uint32_t g = lane + 32u * static_cast<uint32_t>(i);
                    if (g < G) {
                        uint32_t aw[8];
                        if constexpr (MT == 1) {
#pragma unroll
                            for (int j = 0; j < 8; ++j) aw[j] = areg[i][j];
                        } else {
                            const uint4 a0 = s_a[static_cast<uint32_t>(m) * (K >> 4) + 2u * g];
                            const uint4 a1 = s_a[static_cast<uint32_t>(m) * (K >> 4) + 2u * g + 1u];
                            aw[0] = a0.x; aw[1] = a0.y; aw[2] = a0.z; aw[3] = a0.w;
                            aw[4] = a1.x; aw[5] = a1.y; aw[6] = a1.z; aw[7] = a1.w;
                        }
                        const int32_t sd   = hs_group_sdot(cur.q[i], aw);
                        const float   lo_f = static_cast<float>(cur.gs[i] & 0xFFu);
                        const float   sp_f = static_cast<float>(cur.gs[i] >> 8);
                        acc += lo_f * gsr[m][i];
                        acc += (sp_f * kHsInv15) * static_cast<float>(sd);
                    }
                }
                float pb = (lane < 8u) ? anl[m] * cur.beta : 0.0f;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc += __shfl_xor(acc, off);
                    pb  += __shfl_xor(pb, off);
                }
                float       val = 0.0f;
                const float u   = exl3_hs_upper_bound(acc, sum_m[m], scm[m], cur.sr, cur.wl2, pb, slp[m], exm[m], val);
                if (lane == 0u) hs_store_u(args.u_buf, args.u16, static_cast<uint64_t>(m) * args.Vp + r, u);
                if (ink_argmax_better(val, r, bv[m], bi[m])) {
                    bv[m] = val;
                    bi[m] = r;
                }
            }
        }
    };

    const uint32_t tw = gridDim.x * 8u;
    uint32_t       r  = blockIdx.x * 8u + wave;
    if constexpr (NI < 8) {
        HsRowRegs<NI> cur;
        hs_load_row<NI>(cur, args, r, lane);
        while (r < V) {
            HsRowRegs<NI> nxt;
            hs_load_row<NI>(nxt, args, r + tw, lane);
            process(cur, r);
            cur = nxt;
            r += tw;
        }
    } else {
        while (r < V) {
            HsRowRegs<NI> cur;
            hs_load_row<NI>(cur, args, r, lane);
            process(cur, r);
            r += tw;
        }
    }

    if (lane == 0u) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            s_bv[wave][m] = bv[m];
            s_bi[wave][m] = bi[m];
        }
    }
    lds_barrier();
    if (tid < static_cast<uint32_t>(MT) && tid < Mact) {
        uint32_t best_bits = __float_as_uint(s_bv[0][tid]);
        uint32_t best_id   = s_bi[0][tid];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_id, __float_as_uint(s_bv[w][tid]), s_bi[w][tid]);
        args.seed_ids[tid * kHsSeedCap + blockIdx.x]    = best_id;
        args.seed_approx[tid * kHsSeedCap + blockIdx.x] = best_bits;
    }
}

struct HsWmmaPrefetch {
    uint4    q[2];
    uint32_t gs[2];
    uint4    a[4];
};

// LEGACY (`MAGNETO_EXL3_HS_WMMA_DIRECT=0`) 4-bit multi-row bound screen: per 128-column chunk the q4 / gscale tiles are
// transposed through wave-private LDS (`wave_lds_fence` in the main loop). Kept only as the A/B twin of the [P14-W3]
// direct-register kernel `k_exl3_hs_screen_wmma` below (bit-identical `u_buf` / seeds).
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_screen_wmma_lds(const HsScreenArgs args) {
    __shared__ uint4    s_q[8][16][4];
    __shared__ uint16_t s_gs[8][16][4];
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16];
    __shared__ __attribute__((aligned(16))) float s_segT[8][16];
    __shared__ __attribute__((aligned(16))) float s_scal[4][16];
    __shared__ uint32_t s_bb[8][16];
    __shared__ uint32_t s_bi[8][16];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t V      = args.V;
    const uint32_t G      = args.G;
    const uint32_t Mact   = args.Mact;

    for (uint32_t i = tid; i < (kHsGMax / 4u) * 16u; i += 256u) {
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsumT[g][m] = (m < Mact && g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    if (tid < 128u) {
        const uint32_t s = tid >> 4;
        const uint32_t m = tid & 15u;
        s_segT[s][m] = (m < Mact) ? args.a_seg[m * 8u + s] : 0.0f;
    }
    if (tid < 64u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();

    float    bv[8];
    uint32_t bi[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        bv[j] = __uint_as_float(kHsNanBits);
        bi[j] = kHsNoId;
    }

    const uint4*    qv    = reinterpret_cast<const uint4*>(args.q4);
    const uint16_t* g16   = args.gs16;
    const bool      a_ok  = l_idx < Mact;
    const uint4*    a_row = reinterpret_cast<const uint4*>(
        args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * kExl3HsMaxK);
    const uint32_t nch  = G >> 2;
    const uint32_t tstr = gridDim.x * 128u;
    const uint32_t ld_r = lane >> 2;
    const uint32_t ld_g = lane & 3u;
    const uint32_t qsw  = (l_idx >> 1) & 3u;

    auto load_chunk = [&](HsWmmaPrefetch& p, uint32_t rt, uint32_t c) {
#pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t rr  = rt + it * 8u + ld_r;
            const bool     ok  = rr < V;
            const uint64_t idx = static_cast<uint64_t>(ok ? rr : 0u) * G + c * 4u + ld_g;
            p.q[it]  = ok ? qv[idx] : make_uint4(0u, 0u, 0u, 0u);
            p.gs[it] = ok ? static_cast<uint32_t>(g16[idx]) : 0u;
        }
#pragma unroll
        for (uint32_t gq = 0u; gq < 4u; ++gq) {
            p.a[gq] = a_ok ? a_row[(c * 4u + gq) * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    uint32_t r0 = (blockIdx.x * 8u + wave) * 16u;
    HsWmmaPrefetch pf{};
    if (r0 < V) load_chunk(pf, r0, 0u);

    constexpr uint32_t kM = 0x0F0F0F0Fu;
    for (; r0 < V; r0 += tstr) {
        const uint32_t r    = r0 + l_idx;
        const bool     r_ok = r < V;
        const uint64_t rr   = r_ok ? static_cast<uint64_t>(r) : 0ULL;
        const uint4    b4   = r_ok ? *reinterpret_cast<const uint4*>(args.beta16 + rr * 8u) : make_uint4(0u, 0u, 0u, 0u);
        const float    sr   = r_ok ? args.s_row[r] : 0.0f;
        const float    wl2  = r_ok ? __half2float(__ushort_as_half(args.wl2[r])) : 0.0f;

        float acc[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

        for (uint32_t c = 0u; c < nch; ++c) {
#pragma unroll
            for (uint32_t it = 0u; it < 2u; ++it) {
                const uint32_t rw = it * 8u + ld_r;
                s_q[wave][rw][ld_g ^ ((rw >> 1) & 3u)] = pf.q[it];
                s_gs[wave][rw][ld_g]                   = static_cast<uint16_t>(pf.gs[it]);
            }
            wave_lds_fence();
            const uint4 av[4] = {pf.a[0], pf.a[1], pf.a[2], pf.a[3]};

            {
                const bool     more = (c + 1u) < nch;
                const uint32_t nr0  = more ? r0 : (r0 + tstr);
                const uint32_t nc   = more ? (c + 1u) : 0u;
                if (nr0 < V) load_chunk(pf, nr0, nc);
            }

#pragma unroll
            for (uint32_t gl = 0u; gl < 4u; ++gl) {
                const uint32_t g  = c * 4u + gl;
                const uint4    w  = s_q[wave][l_idx][gl ^ qsw];
                const uint32_t gs = static_cast<uint32_t>(s_gs[wave][l_idx][gl]);
                const uint32_t w0 = k_half ? w.z : w.x;
                const uint32_t w1 = k_half ? w.w : w.y;
                v8i32 sd = {0, 0, 0, 0, 0, 0, 0, 0};
                sd = wmma_i32_iu8(make_uint2(av[gl].x, av[gl].y), make_uint2(w0 & kM, (w0 >> 4) & kM), sd);
                sd = wmma_i32_iu8(make_uint2(av[gl].z, av[gl].w), make_uint2(w1 & kM, (w1 >> 4) & kM), sd);

                const float4 gA = *reinterpret_cast<const float4*>(&s_gsumT[g][k_half * 8u]);
                const float4 gB = *reinterpret_cast<const float4*>(&s_gsumT[g][k_half * 8u + 4u]);
                const float  gsum[8] = {gA.x, gA.y, gA.z, gA.w, gB.x, gB.y, gB.z, gB.w};
                const float  lo_f = static_cast<float>(gs & 0xFFu);
                const float  sp_f = static_cast<float>(gs >> 8);
                const float  spk  = sp_f * kHsInv15;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) acc[j] += (lo_f * gsum[j] + spk * static_cast<float>(sd[j]));
            }
        }

        const uint32_t bw[4] = {b4.x, b4.y, b4.z, b4.w};
        float pb[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) pb[j] = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t hb   = (s & 1u) ? (bw[s >> 1] >> 16) : (bw[s >> 1] & 0xFFFFu);
            const float    beta = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
            const float4   sA   = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u]);
            const float4   sB   = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u + 4u]);
            const float    sg[8] = {sA.x, sA.y, sA.z, sA.w, sB.x, sB.y, sB.z, sB.w};
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) pb[j] += sg[j] * beta;
        }
        float scm[8], sum_m[8], slp[8], exm[8];
        {
            const float4 c0 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u]);
            const float4 c1 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u + 4u]);
            const float4 d0 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u]);
            const float4 d1 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u + 4u]);
            const float4 e0 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u]);
            const float4 e1 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u + 4u]);
            const float4 f0 = *reinterpret_cast<const float4*>(&s_scal[3][k_half * 8u]);
            const float4 f1 = *reinterpret_cast<const float4*>(&s_scal[3][k_half * 8u + 4u]);
            scm[0] = c0.x; scm[1] = c0.y; scm[2] = c0.z; scm[3] = c0.w; scm[4] = c1.x; scm[5] = c1.y; scm[6] = c1.z; scm[7] = c1.w;
            sum_m[0] = d0.x; sum_m[1] = d0.y; sum_m[2] = d0.z; sum_m[3] = d0.w; sum_m[4] = d1.x; sum_m[5] = d1.y; sum_m[6] = d1.z; sum_m[7] = d1.w;
            slp[0] = e0.x; slp[1] = e0.y; slp[2] = e0.z; slp[3] = e0.w; slp[4] = e1.x; slp[5] = e1.y; slp[6] = e1.z; slp[7] = e1.w;
            exm[0] = f0.x; exm[1] = f0.y; exm[2] = f0.z; exm[3] = f0.w; exm[4] = f1.x; exm[5] = f1.y; exm[6] = f1.z; exm[7] = f1.w;
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t m = k_half * 8u + j;
            if (m < Mact && r_ok) {
                float       val = 0.0f;
                const float u   = exl3_hs_upper_bound(acc[j], sum_m[j], scm[j], sr, wl2, pb[j], slp[j], exm[j], val);
                hs_store_u(args.u_buf, args.u16, static_cast<uint64_t>(m) * args.Vp + r, u);
                if (ink_argmax_better(val, r, bv[j], bi[j])) {
                    bv[j] = val;
                    bi[j] = r;
                }
            }
        }
    }

#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint32_t bits = __float_as_uint(bv[j]);
        uint32_t uid  = bi[j];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const uint32_t ob = __shfl_xor(bits, off);
            const uint32_t ou = __shfl_xor(uid, off);
            hs_argmax_merge(bits, uid, ob, ou);
        }
        if (l_idx == 0u) {
            s_bb[wave][k_half * 8u + j] = bits;
            s_bi[wave][k_half * 8u + j] = uid;
        }
    }
    lds_barrier();
    if (tid < 16u && tid < Mact) {
        uint32_t best_bits = s_bb[0][tid];
        uint32_t best_id   = s_bi[0][tid];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_id, s_bb[w][tid], s_bi[w][tid]);
        args.seed_ids[tid * kHsSeedCap + blockIdx.x]    = best_id;
        args.seed_approx[tid * kHsSeedCap + blockIdx.x] = best_bits;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// [P14-W3] Direct-register 4-bit WMMA main loop (default; `MAGNETO_EXL3_HS_WMMA_DIRECT=0` = the `_lds` twins).
//
// The WMMA B fragment of lane (n = lane & 15, k_half = lane >> 4) for group g of vocab row r is exactly the 8 bytes
// `q4[r][g].{x, y}` (k_half 0) / `.{z, w}` (k_half 1) -- the legacy kernels' `w0` / `w1` after the LDS transpose. So the
// lane loads them straight from global memory (`uint2` index `(r * G + g) * 2 + k_half`, 4 groups per chunk) together
// with the 4 u16 gscale codes of its row (ONE `uint2`, G % 4 == 0), and unpacks the nibbles in registers like
// `hs2_wmma_body`: no LDS staging, no `wave_lds_fence` and no barrier in the main loop. The per-group math
// `acc[j] += lo * gsum[j] + (sp / 15) * sd[j]` and its (chunk, group) order are unchanged -> bit-identical `acc`,
// `u_buf`, seeds and outputs vs the legacy kernels.
//
// 2-deep prefetch: two stages (`p0`, `p1`) are in flight ahead of the one being consumed. The load cursor
// (`ld_r0`, `ld_c`) walks the same (row tile, chunk) sequence as the consumer, one tile stride `tstr` per `nch` chunks,
// so it crosses row tiles seamlessly; positions past V are simply not loaded (never consumed either).
// ---------------------------------------------------------------------------------------------------------------
struct HsWmmaDirect {
    uint2 q[4];  // this lane's 8 q4 bytes of groups 4c + gl (k_half 0: bytes 0..7, k_half 1: bytes 8..15)
    uint2 gs;    // 4 x u16 gscale codes of groups 4c .. 4c + 3 (x = groups 0 | 1, y = groups 2 | 3)
    uint4 a[4];  // activations: row l_idx, 16 bytes of half k_half of groups 4c + gq
};

// Zero-spill: the masked-off hand of every conditional load below is a prvalue (`make_uint2` / `make_uint4`), never a
// named local (see the note in `hs2_wmma_body`).
__device__ __forceinline__ void hs_wmma_direct_load(HsWmmaDirect& p, const uint2* __restrict__ qv,
                                                    const uint2* __restrict__ gv, const uint4* __restrict__ a_row,
                                                    bool a_ok, uint32_t V, uint32_t G, uint32_t rt, uint32_t c,
                                                    uint32_t l_idx, uint32_t k_half) {
    const uint32_t rr = rt + l_idx;
    const bool     ok = rr < V;
    const uint64_t ro = ok ? static_cast<uint64_t>(rr) : 0ULL;
    const uint64_t qi = (ro * G + static_cast<uint64_t>(c) * 4u) * 2u + k_half;
#pragma unroll
    for (uint32_t gl = 0u; gl < 4u; ++gl) {
        p.q[gl] = ok ? qv[qi + 2u * gl] : make_uint2(0u, 0u);
    }
    p.gs = ok ? gv[ro * (G >> 2) + c] : make_uint2(0u, 0u);
#pragma unroll
    for (uint32_t gq = 0u; gq < 4u; ++gq) {
        p.a[gq] = a_ok ? a_row[(c * 4u + gq) * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
    }
}

// Weight-only stage (`k_exl3_hs_screen_wmma`): the bound screen also keeps the per-row argmax (bv / bi) live across the
// main loop, so its in-flight stages hold ONLY the weight fragment (10 VGPRs instead of 26); the activations (identical
// for every row tile, L0-resident) are read at consume time. Same values -> same arithmetic -> 0-bit-diff.
struct HsWmmaDirectQ {
    uint2 q[4];
    uint2 gs;
};

__device__ __forceinline__ void hs_wmma_direct_load_q(HsWmmaDirectQ& p, const uint2* __restrict__ qv,
                                                      const uint2* __restrict__ gv, uint32_t V, uint32_t G, uint32_t rt,
                                                      uint32_t c, uint32_t l_idx, uint32_t k_half) {
    const uint32_t rr = rt + l_idx;
    const bool     ok = rr < V;
    const uint64_t ro = ok ? static_cast<uint64_t>(rr) : 0ULL;
    const uint64_t qi = (ro * G + static_cast<uint64_t>(c) * 4u) * 2u + k_half;
#pragma unroll
    for (uint32_t gl = 0u; gl < 4u; ++gl) {
        p.q[gl] = ok ? qv[qi + 2u * gl] : make_uint2(0u, 0u);
    }
    p.gs = ok ? gv[ro * (G >> 2) + c] : make_uint2(0u, 0u);
}

// One 128-column chunk of the direct main loop: identical arithmetic (and order) to the legacy `_lds` kernels.
// `a` = activation fragment of groups 4c + gl (all indices compile-time after unrolling).
template <uint32_t JM = 8u>
__device__ __forceinline__ void hs_wmma_direct_chunk_qa(float (&acc)[8], const uint2 (&q)[4], const uint2& gsw,
                                                        const uint4 (&a)[4], const float* s_gsum_t, uint32_t c,
                                                        uint32_t k_half) {
    constexpr uint32_t kM = 0x0F0F0F0Fu;
#pragma unroll
    for (uint32_t gl = 0u; gl < 4u; ++gl) {
        const uint32_t g  = c * 4u + gl;
        const uint32_t w0 = q[gl].x;
        const uint32_t w1 = q[gl].y;
        const uint32_t gw = (gl < 2u) ? gsw.x : gsw.y;
        const uint32_t gs = (gl & 1u) ? (gw >> 16) : (gw & 0xFFFFu);
        v8i32 sd = {0, 0, 0, 0, 0, 0, 0, 0};
        sd = wmma_i32_iu8(make_uint2(a[gl].x, a[gl].y), make_uint2(w0 & kM, (w0 >> 4) & kM), sd);
        sd = wmma_i32_iu8(make_uint2(a[gl].z, a[gl].w), make_uint2(w1 & kM, (w1 >> 4) & kM), sd);

        const float4 gA = *reinterpret_cast<const float4*>(s_gsum_t + g * 16u + k_half * 8u);
        const float4 gB = *reinterpret_cast<const float4*>(s_gsum_t + g * 16u + k_half * 8u + 4u);
        const float  gsum[8] = {gA.x, gA.y, gA.z, gA.w, gB.x, gB.y, gB.z, gB.w};
        const float  lo_f = static_cast<float>(gs & 0xFFu);
        const float  sp_f = static_cast<float>(gs >> 8);
        const float  spk  = sp_f * kHsInv15;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] += (lo_f * gsum[j] + spk * static_cast<float>(sd[j]));
    }
}

// Full-stage form (`k_exl3_hs_top16_wmma`): forwards to the same chunk math.
template <uint32_t JM = 8u>
__device__ __forceinline__ void hs_wmma_direct_chunk(float (&acc)[8], const HsWmmaDirect& cur, const float* s_gsum_t,
                                                     uint32_t c, uint32_t k_half) {
    hs_wmma_direct_chunk_qa<JM>(acc, cur.q, cur.gs, cur.a, s_gsum_t, c, k_half);
}

template <uint32_t JM>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_screen_wmma(const HsScreenArgs args) {
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16];
    __shared__ __attribute__((aligned(16))) float s_segT[8][16];
    __shared__ __attribute__((aligned(16))) float s_scal[4][16];
    __shared__ uint32_t s_bb[8][16];
    __shared__ uint32_t s_bi[8][16];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t V      = args.V;
    const uint32_t G      = args.G;
    const uint32_t Mact   = args.Mact;

    for (uint32_t i = tid; i < (kHsGMax / 4u) * 16u; i += 256u) {
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsumT[g][m] = (m < Mact && g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    if (tid < 128u) {
        const uint32_t s = tid >> 4;
        const uint32_t m = tid & 15u;
        s_segT[s][m] = (m < Mact) ? args.a_seg[m * 8u + s] : 0.0f;
    }
    if (tid < 64u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();  // prologue only: the main loop below has no barrier and no LDS writes

    float    bv[8];
    uint32_t bi[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        bv[j] = __uint_as_float(kHsNanBits);
        bi[j] = kHsNoId;
    }

    const uint2* qv    = reinterpret_cast<const uint2*>(args.q4);
    const uint2* gv    = reinterpret_cast<const uint2*>(args.gs16);
    const bool   a_ok  = l_idx < Mact;
    const uint4* a_row = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * kExl3HsMaxK);
    const uint32_t nch  = G >> 2;
    const uint32_t tstr = gridDim.x * 128u;

    uint32_t      r0    = (blockIdx.x * 8u + wave) * 16u;
    uint32_t      ld_r0 = r0;  // load cursor: (row tile, chunk) of the next weight stage to fetch
    uint32_t      ld_c  = 0u;
    HsWmmaDirectQ p0{}, p1{};  // 2-deep WEIGHT prefetch (activations are read at consume time)
    if (ld_r0 < V) hs_wmma_direct_load_q(p0, qv, gv, V, G, ld_r0, ld_c, l_idx, k_half);
    if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }
    if (ld_r0 < V) hs_wmma_direct_load_q(p1, qv, gv, V, G, ld_r0, ld_c, l_idx, k_half);
    if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }

    for (; r0 < V; r0 += tstr) {
        const uint32_t r    = r0 + l_idx;
        const bool     r_ok = r < V;

        float acc[8];
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) acc[j] = 0.0f;

        for (uint32_t c = 0u; c < nch; ++c) {
            const HsWmmaDirectQ cur = p0;
            p0 = p1;
            if (ld_r0 < V) hs_wmma_direct_load_q(p1, qv, gv, V, G, ld_r0, ld_c, l_idx, k_half);
            if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }
            uint4 av[4];
#pragma unroll
            for (uint32_t gq = 0u; gq < 4u; ++gq) {
                av[gq] = a_ok ? a_row[(c * 4u + gq) * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
            }
            hs_wmma_direct_chunk_qa<JM>(acc, cur.q, cur.gs, av, &s_gsumT[0][0], c, k_half);
        }

        // Per-row bound inputs are loaded only now (not live across the main loop).
        const uint64_t rr  = r_ok ? static_cast<uint64_t>(r) : 0ULL;
        const uint4    b4  = r_ok ? *reinterpret_cast<const uint4*>(args.beta16 + rr * 8u) : make_uint4(0u, 0u, 0u, 0u);
        const float    sr  = r_ok ? args.s_row[r] : 0.0f;
        const float    wl2 = r_ok ? __half2float(__ushort_as_half(args.wl2[r])) : 0.0f;

        const uint32_t bw[4] = {b4.x, b4.y, b4.z, b4.w};
        float pb[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) pb[j] = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t hb   = (s & 1u) ? (bw[s >> 1] >> 16) : (bw[s >> 1] & 0xFFFFu);
            const float    beta = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
            const float4   sA   = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u]);
            const float4   sB   = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u + 4u]);
            const float    sg[8] = {sA.x, sA.y, sA.z, sA.w, sB.x, sB.y, sB.z, sB.w};
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) pb[j] += sg[j] * beta;
        }
        float scm[8], sum_m[8], slp[8], exm[8];
        {
            const float4 c0 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u]);
            const float4 c1 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u + 4u]);
            const float4 d0 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u]);
            const float4 d1 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u + 4u]);
            const float4 e0 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u]);
            const float4 e1 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u + 4u]);
            const float4 f0 = *reinterpret_cast<const float4*>(&s_scal[3][k_half * 8u]);
            const float4 f1 = *reinterpret_cast<const float4*>(&s_scal[3][k_half * 8u + 4u]);
            scm[0] = c0.x; scm[1] = c0.y; scm[2] = c0.z; scm[3] = c0.w; scm[4] = c1.x; scm[5] = c1.y; scm[6] = c1.z; scm[7] = c1.w;
            sum_m[0] = d0.x; sum_m[1] = d0.y; sum_m[2] = d0.z; sum_m[3] = d0.w; sum_m[4] = d1.x; sum_m[5] = d1.y; sum_m[6] = d1.z; sum_m[7] = d1.w;
            slp[0] = e0.x; slp[1] = e0.y; slp[2] = e0.z; slp[3] = e0.w; slp[4] = e1.x; slp[5] = e1.y; slp[6] = e1.z; slp[7] = e1.w;
            exm[0] = f0.x; exm[1] = f0.y; exm[2] = f0.z; exm[3] = f0.w; exm[4] = f1.x; exm[5] = f1.y; exm[6] = f1.z; exm[7] = f1.w;
        }
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) {
            const uint32_t m = k_half * 8u + j;
            if (m < Mact && r_ok) {
                float       val = 0.0f;
                const float u   = exl3_hs_upper_bound(acc[j], sum_m[j], scm[j], sr, wl2, pb[j], slp[j], exm[j], val);
                hs_store_u(args.u_buf, args.u16, static_cast<uint64_t>(m) * args.Vp + r, u);
                if (ink_argmax_better(val, r, bv[j], bi[j])) {
                    bv[j] = val;
                    bi[j] = r;
                }
            }
        }
    }

#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint32_t bits = __float_as_uint(bv[j]);
        uint32_t uid  = bi[j];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const uint32_t ob = __shfl_xor(bits, off);
            const uint32_t ou = __shfl_xor(uid, off);
            hs_argmax_merge(bits, uid, ob, ou);
        }
        if (l_idx == 0u) {
            s_bb[wave][k_half * 8u + j] = bits;
            s_bi[wave][k_half * 8u + j] = uid;
        }
    }
    lds_barrier();  // epilogue only (cross-wave seed reduction)
    if (tid < 16u && tid < Mact) {
        uint32_t best_bits = s_bb[0][tid];
        uint32_t best_id   = s_bi[0][tid];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_id, s_bb[w][tid], s_bi[w][tid]);
        args.seed_ids[tid * kHsSeedCap + blockIdx.x]    = best_id;
        args.seed_approx[tid * kHsSeedCap + blockIdx.x] = best_bits;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// [P15-W3] HeadScreen OPT 4-bit WMMA screens (`MAGNETO_EXL3_HS_OPT`, default 0, "1" opts in; `0` = the [P14-W3] direct kernels
// above, `MAGNETO_EXL3_HS_WMMA_DIRECT=0` still selects the `_lds` twins first).
//
// Same grid, same (row tile -> wave -> block) assignment, same per-tile (chunk, group) arithmetic and order as
// `k_exl3_hs_screen_wmma` / `k_exl3_hs_top16_wmma` -> bit-identical `u_buf`, per-block seeds and outputs. Changes:
//   (1) uint4 weight loads: lane (l_idx, k_half) loads the FULL 16 B of groups 4c + k_half and 4c + 2 + k_half of its
//       row (2 x b128 instead of 4 x b64 per tile and chunk; a half-wave pair reads 32 contiguous bytes per row per
//       load), then the two half-waves swap the 8 B halves the other one needs (`__shfl_xor(.., 16)`: lanes l and
//       l ^ 16 own the same row). Every lane ends up with exactly the legacy `w0` / `w1` fragments -> identical i32 dots.
//   (2) TWO row tiles per wave iteration: the wave's own consecutive tiles r0 and r0 + tstr (the legacy kernel visits
//       them in this order); the activation fragments of a chunk are fetched once for both tiles, and each lane merges
//       its running argmax tile 0 then tile 1 (the legacy order -> identical bv / bi bits).
//   (3) Double-buffered prefetch: the stage of the next (tile pair, chunk) -- both tiles' q + gscale -- is in flight
//       while the current one is consumed; the load cursor crosses tile pairs seamlessly and never loads past V.
//   (4) Active-row trimming `JM` (4 | 8, chosen wave-uniformly from Mact by the launcher): when Mact <= 4 the
//       accumulators j >= 4 (rows m = 8 k_half + j >= Mact, never written) and their group-sum / bound inputs are not
//       computed at all. A half tile pair (r0 + tstr >= V) skips the second tile's WMMAs.
// No LDS write and no barrier in the main loop (prologue / epilogue barriers only, `lds_barrier`).
// ---------------------------------------------------------------------------------------------------------------
struct HsOptStage {
    uint4 q[2][2];  // [tile t][pair p]: this lane's FULL 16 B of group 4c + 2p + k_half of row (tile t, l_idx)
    uint2 gs[2];    // [tile t]: 4 x u16 gscale codes of groups 4c .. 4c + 3 (x = groups 0 | 1, y = groups 2 | 3)
};

// Zero-spill: the masked-off hand of every conditional load is a prvalue (see `hs_wmma_direct_load`).
__device__ __forceinline__ void hs_opt_load(HsOptStage& p, const uint4* __restrict__ qv4, const uint2* __restrict__ gv,
                                            uint32_t V, uint32_t G, uint32_t rt, uint32_t tstr, uint32_t c,
                                            uint32_t l_idx, uint32_t k_half) {
#pragma unroll
    for (uint32_t t = 0u; t < 2u; ++t) {
        const uint32_t rr = rt + t * tstr + l_idx;
        const bool     ok = rr < V;
        const uint64_t ro = ok ? static_cast<uint64_t>(rr) : 0ULL;
        const uint64_t qi = ro * G + static_cast<uint64_t>(c) * 4u + k_half;  // uint4 index of group 4c + k_half
        p.q[t][0] = ok ? qv4[qi] : make_uint4(0u, 0u, 0u, 0u);
        p.q[t][1] = ok ? qv4[qi + 2u] : make_uint4(0u, 0u, 0u, 0u);
        p.gs[t]   = ok ? gv[ro * (G >> 2) + c] : make_uint2(0u, 0u);
    }
}

// Activation fragments of chunk c (row l_idx, half k_half of groups 4c .. 4c + 3), shared by both tiles.
__device__ __forceinline__ void hs_opt_load_a(uint4 (&av)[4], const uint4* __restrict__ a_row, bool a_ok, uint32_t c,
                                              uint32_t k_half) {
#pragma unroll
    for (uint32_t gq = 0u; gq < 4u; ++gq) {
        av[gq] = a_ok ? a_row[(c * 4u + gq) * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
    }
}

// Half-wave exchange -> the legacy per-lane B fragments. Pair p: lane k_half 0 holds group 2p (all 16 B), lane
// k_half 1 holds group 2p + 1. k_half 0 needs {g2p.x, g2p.y} (own) and {g2p+1.x, g2p+1.y} (partner); k_half 1 needs
// {g2p.z, g2p.w} (partner) and {g2p+1.z, g2p+1.w} (own). Each lane sends the half it does NOT keep. MUST be executed by
// all 32 lanes (callers only branch wave-uniformly around it).
__device__ __forceinline__ void hs_opt_unpack(uint2 (&q)[4], const uint4 (&own)[2], uint32_t k_half) {
#pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        const uint4    o  = own[p];
        const uint32_t s0 = k_half ? o.x : o.z;  // sent to the partner lane
        const uint32_t s1 = k_half ? o.y : o.w;
        const uint32_t k0 = k_half ? o.z : o.x;  // kept
        const uint32_t k1 = k_half ? o.w : o.y;
        const uint32_t r0 = __shfl_xor(s0, 16);
        const uint32_t r1 = __shfl_xor(s1, 16);
        q[2u * p]      = k_half ? make_uint2(r0, r1) : make_uint2(k0, k1);
        q[2u * p + 1u] = k_half ? make_uint2(k0, k1) : make_uint2(r0, r1);
    }
}

// One 128-column chunk of ONE tile: `hs_wmma_direct_chunk_qa` restricted to accumulators j < JM (identical ops and order
// for every computed j).
template <uint32_t JM>
__device__ __forceinline__ void hs_opt_chunk(float (&acc)[8], const uint2 (&q)[4], const uint2& gsw, const uint4 (&a)[4],
                                             const float* s_gsum_t, uint32_t c, uint32_t k_half) {
    static_assert(JM == 4u || JM == 8u, "JM in {4, 8}");
    constexpr uint32_t kM = 0x0F0F0F0Fu;
#pragma unroll
    for (uint32_t gl = 0u; gl < 4u; ++gl) {
        const uint32_t g  = c * 4u + gl;
        const uint32_t w0 = q[gl].x;
        const uint32_t w1 = q[gl].y;
        const uint32_t gw = (gl < 2u) ? gsw.x : gsw.y;
        const uint32_t gs = (gl & 1u) ? (gw >> 16) : (gw & 0xFFFFu);
        v8i32 sd = {0, 0, 0, 0, 0, 0, 0, 0};
        sd = wmma_i32_iu8(make_uint2(a[gl].x, a[gl].y), make_uint2(w0 & kM, (w0 >> 4) & kM), sd);
        sd = wmma_i32_iu8(make_uint2(a[gl].z, a[gl].w), make_uint2(w1 & kM, (w1 >> 4) & kM), sd);

        float        gsum[JM];
        const float4 gA = *reinterpret_cast<const float4*>(s_gsum_t + g * 16u + k_half * 8u);
        gsum[0] = gA.x; gsum[1] = gA.y; gsum[2] = gA.z; gsum[3] = gA.w;
        if constexpr (JM > 4u) {
            const float4 gB = *reinterpret_cast<const float4*>(s_gsum_t + g * 16u + k_half * 8u + 4u);
            gsum[4] = gB.x; gsum[5] = gB.y; gsum[6] = gB.z; gsum[7] = gB.w;
        }
        const float lo_f = static_cast<float>(gs & 0xFFu);
        const float sp_f = static_cast<float>(gs >> 8);
        const float spk  = sp_f * kHsInv15;
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) acc[j] += (lo_f * gsum[j] + spk * static_cast<float>(sd[j]));
    }
}

template <uint32_t JM>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_screen_wmma_opt(const HsScreenArgs args) {
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16];
    __shared__ __attribute__((aligned(16))) float s_segT[8][16];
    __shared__ __attribute__((aligned(16))) float s_scal[4][16];
    __shared__ uint32_t s_bb[8][16];
    __shared__ uint32_t s_bi[8][16];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t V      = args.V;
    const uint32_t G      = args.G;
    const uint32_t Mact   = args.Mact;
    const uint64_t Vp     = args.Vp;

    for (uint32_t i = tid; i < (kHsGMax / 4u) * 16u; i += 256u) {
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsumT[g][m] = (m < Mact && g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    if (tid < 128u) {
        const uint32_t s = tid >> 4;
        const uint32_t m = tid & 15u;
        s_segT[s][m] = (m < Mact) ? args.a_seg[m * 8u + s] : 0.0f;
    }
    if (tid < 64u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();  // prologue only: the main loop below has no barrier and no LDS writes

    float    bv[JM];
    uint32_t bi[JM];
#pragma unroll
    for (uint32_t j = 0u; j < JM; ++j) {
        bv[j] = __uint_as_float(kHsNanBits);
        bi[j] = kHsNoId;
    }

    // Per-tile bound epilogue: the exact op sequence of `k_exl3_hs_screen_wmma` for every row m = 8 k_half + j < Mact.
    auto epilogue = [&](const float (&acc)[8], uint32_t rt) {
        const uint32_t r    = rt + l_idx;
        const bool     r_ok = r < V;
        const uint64_t rr   = r_ok ? static_cast<uint64_t>(r) : 0ULL;
        const uint4    b4   = r_ok ? *reinterpret_cast<const uint4*>(args.beta16 + rr * 8u) : make_uint4(0u, 0u, 0u, 0u);
        const float    sr   = r_ok ? args.s_row[r] : 0.0f;
        const float    wl2  = r_ok ? __half2float(__ushort_as_half(args.wl2[r])) : 0.0f;
        const uint32_t bw[4] = {b4.x, b4.y, b4.z, b4.w};
        float          pb[JM];
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) pb[j] = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t hb   = (s & 1u) ? (bw[s >> 1] >> 16) : (bw[s >> 1] & 0xFFFFu);
            const float    beta = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
#pragma unroll
            for (uint32_t j = 0u; j < JM; ++j) pb[j] += s_segT[s][k_half * 8u + j] * beta;
        }
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) {
            const uint32_t m = k_half * 8u + j;
            if (m < Mact && r_ok) {
                float       val = 0.0f;
                const float u   = exl3_hs_upper_bound(acc[j], s_scal[1][m], s_scal[0][m], sr, wl2, pb[j], s_scal[2][m],
                                                      s_scal[3][m], val);
                hs_store_u(args.u_buf, args.u16, static_cast<uint64_t>(m) * Vp + r, u);
                if (ink_argmax_better(val, r, bv[j], bi[j])) {
                    bv[j] = val;
                    bi[j] = r;
                }
            }
        }
    };

    const uint4*   qv4   = reinterpret_cast<const uint4*>(args.q4);
    const uint2*   gv    = reinterpret_cast<const uint2*>(args.gs16);
    const bool     a_ok  = l_idx < Mact;
    const uint4*   a_row = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * kExl3HsMaxK);
    const uint32_t nch   = G >> 2;
    const uint32_t tstr  = gridDim.x * 128u;  // tile stride (legacy order: r0, r0 + tstr, r0 + 2 tstr, ..)
    const uint32_t pstr  = 2u * tstr;         // tile-pair stride

    uint32_t   r0    = (blockIdx.x * 8u + wave) * 16u;
    uint32_t   ld_r0 = r0;  // load cursor: (tile pair, chunk) of the next stage to fetch
    uint32_t   ld_c  = 0u;
    HsOptStage nxt{};
    if (ld_r0 < V) hs_opt_load(nxt, qv4, gv, V, G, ld_r0, tstr, ld_c, l_idx, k_half);
    if (++ld_c == nch) { ld_c = 0u; ld_r0 += pstr; }

    for (; r0 < V; r0 += pstr) {
        const bool two = (r0 + tstr) < V;  // wave-uniform: second tile of the pair exists
        float      acc0[8], acc1[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc0[j] = 0.0f;
            acc1[j] = 0.0f;
        }
        for (uint32_t c = 0u; c < nch; ++c) {
            const HsOptStage cur = nxt;
            if (ld_r0 < V) hs_opt_load(nxt, qv4, gv, V, G, ld_r0, tstr, ld_c, l_idx, k_half);
            if (++ld_c == nch) { ld_c = 0u; ld_r0 += pstr; }
            uint4 av[4];
            hs_opt_load_a(av, a_row, a_ok, c, k_half);
            uint2 q[4];
            hs_opt_unpack(q, cur.q[0], k_half);
            hs_opt_chunk<JM>(acc0, q, cur.gs[0], av, &s_gsumT[0][0], c, k_half);
            if (two) {
                hs_opt_unpack(q, cur.q[1], k_half);
                hs_opt_chunk<JM>(acc1, q, cur.gs[1], av, &s_gsumT[0][0], c, k_half);
            }
        }
        epilogue(acc0, r0);
        if (two) epilogue(acc1, r0 + tstr);
    }

#pragma unroll
    for (uint32_t j = 0u; j < JM; ++j) {
        uint32_t bits = __float_as_uint(bv[j]);
        uint32_t uid  = bi[j];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const uint32_t ob = __shfl_xor(bits, off);
            const uint32_t ou = __shfl_xor(uid, off);
            hs_argmax_merge(bits, uid, ob, ou);
        }
        if (l_idx == 0u) {
            s_bb[wave][k_half * 8u + j] = bits;
            s_bi[wave][k_half * 8u + j] = uid;
        }
    }
    lds_barrier();  // epilogue only (cross-wave seed reduction); JM == 4 => Mact <= 4: only slots 0..3 are read
    if (tid < 16u && tid < Mact) {
        uint32_t best_bits = s_bb[0][tid];
        uint32_t best_id   = s_bi[0][tid];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_id, s_bb[w][tid], s_bi[w][tid]);
        args.seed_ids[tid * kHsSeedCap + blockIdx.x]    = best_id;
        args.seed_approx[tid * kHsSeedCap + blockIdx.x] = best_bits;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// [P16-W3] HeadScreen WMMA V2 4-bit bound screen (`MAGNETO_EXL3_HS_WMMA_V2`, default 1; `0` = the [P14-W3] direct kernel
// `k_exl3_hs_screen_wmma<JM>` above, bit-identical `u_buf`, per-block seeds and outputs).
//
// The [P14-W3] kernel issues 4 x b64 weight loads per (row tile, chunk) at a 16 B stride (each lane touches 8 B of every
// 16 B group of its row). V2 keeps that kernel's grid, (row tile -> wave -> block) assignment, one-tile-per-iteration
// control flow and 2-deep WEIGHT prefetch ring, but
//   (1) loads the weights as uint4: lane (l_idx, k_half) fetches the FULL 16 B of groups 4c + k_half and 4c + 2 + k_half
//       (2 x b128 instead of 4 x b64; the two half-waves of a row read 32 contiguous bytes per load) and the half-waves
//       swap the 8 B halves the other one needs (`hs_opt_unpack`, 4 x `__shfl_xor(.., 16)`), which reproduces EXACTLY the
//       legacy per-lane `w0` / `w1` operands -> identical i32 dots and identical `acc += lo * gsum + spk * sd` chain;
//   (2) double-buffers the activation fragments too: chunk c + 1's four uint4 (L0-resident, identical for every row
//       tile) are issued while chunk c is consumed (`an` -> `av`), wrapping to chunk 0 for the next tile;
//   (3) computes only accumulators j < JM (JM = 4 when Mact <= 4, see `hs_launch_screen`): `hs_opt_chunk<JM>`.
// One tile per iteration (not the OPT kernel's two) keeps the live set at 2 x 10 weight VGPRs + 16 activation VGPRs +
// 8 acc + 2 JM bv / bi + epilogue temporaries: no spill pressure at `__launch_bounds__(256, 2)`. No LDS write and no
// barrier in the main loop (prologue / epilogue barriers only). The epilogue is the OPT kernel's (the exact op sequence of
// the legacy kernel for every row m = 8 k_half + j < Mact).
// ---------------------------------------------------------------------------------------------------------------
struct HsV2Stage {
    uint4 q[2];  // [pair p]: this lane's FULL 16 B of group 4c + 2p + k_half of row (tile, l_idx)
    uint2 gs;    // 4 x u16 gscale codes of groups 4c .. 4c + 3 (x = groups 0 | 1, y = groups 2 | 3)
};

// Zero-spill: the masked-off hand of every conditional load is a prvalue (see `hs_wmma_direct_load`).
__device__ __forceinline__ void hs_v2_load(HsV2Stage& p, const uint4* __restrict__ qv4, const uint2* __restrict__ gv,
                                           uint32_t V, uint32_t G, uint32_t rt, uint32_t c, uint32_t l_idx,
                                           uint32_t k_half) {
    const uint32_t rr = rt + l_idx;
    const bool     ok = rr < V;
    const uint64_t ro = ok ? static_cast<uint64_t>(rr) : 0ULL;
    const uint64_t qi = ro * G + static_cast<uint64_t>(c) * 4u + k_half;  // uint4 index of group 4c + k_half
    p.q[0] = ok ? qv4[qi] : make_uint4(0u, 0u, 0u, 0u);
    p.q[1] = ok ? qv4[qi + 2u] : make_uint4(0u, 0u, 0u, 0u);
    p.gs   = ok ? gv[ro * (G >> 2) + c] : make_uint2(0u, 0u);
}

template <uint32_t JM>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_screen_wmma_v2(const HsScreenArgs args) {
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16];
    __shared__ __attribute__((aligned(16))) float s_segT[8][16];
    __shared__ __attribute__((aligned(16))) float s_scal[4][16];
    __shared__ uint32_t s_bb[8][16];
    __shared__ uint32_t s_bi[8][16];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t V      = args.V;
    const uint32_t G      = args.G;
    const uint32_t Mact   = args.Mact;
    const uint64_t Vp     = args.Vp;

    for (uint32_t i = tid; i < (kHsGMax / 4u) * 16u; i += 256u) {
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsumT[g][m] = (m < Mact && g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    if (tid < 128u) {
        const uint32_t s = tid >> 4;
        const uint32_t m = tid & 15u;
        s_segT[s][m] = (m < Mact) ? args.a_seg[m * 8u + s] : 0.0f;
    }
    if (tid < 64u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();  // prologue only: the main loop below has no barrier and no LDS writes

    float    bv[JM];
    uint32_t bi[JM];
#pragma unroll
    for (uint32_t j = 0u; j < JM; ++j) {
        bv[j] = __uint_as_float(kHsNanBits);
        bi[j] = kHsNoId;
    }

    const uint4*   qv4   = reinterpret_cast<const uint4*>(args.q4);
    const uint2*   gv    = reinterpret_cast<const uint2*>(args.gs16);
    const bool     a_ok  = l_idx < Mact;
    const uint4*   a_row = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * kExl3HsMaxK);
    const uint32_t nch   = G >> 2;
    const uint32_t tstr  = gridDim.x * 128u;

    uint32_t   r0    = (blockIdx.x * 8u + wave) * 16u;
    uint32_t   ld_r0 = r0;  // load cursor: (row tile, chunk) of the next weight stage to fetch
    uint32_t   ld_c  = 0u;
    HsV2Stage  p0{}, p1{};  // 2-deep WEIGHT prefetch ring
    if (ld_r0 < V) hs_v2_load(p0, qv4, gv, V, G, ld_r0, ld_c, l_idx, k_half);
    if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }
    if (ld_r0 < V) hs_v2_load(p1, qv4, gv, V, G, ld_r0, ld_c, l_idx, k_half);
    if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }
    uint4 an[4];  // activation fragments of the NEXT chunk (chunk 0 of the first tile here)
    hs_opt_load_a(an, a_row, a_ok, 0u, k_half);

    for (; r0 < V; r0 += tstr) {
        const uint32_t r    = r0 + l_idx;
        const bool     r_ok = r < V;

        float acc[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

        for (uint32_t c = 0u; c < nch; ++c) {
            const HsV2Stage cur = p0;
            p0 = p1;
            if (ld_r0 < V) hs_v2_load(p1, qv4, gv, V, G, ld_r0, ld_c, l_idx, k_half);
            if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }
            uint4 av[4];
#pragma unroll
            for (uint32_t gq = 0u; gq < 4u; ++gq) av[gq] = an[gq];
            hs_opt_load_a(an, a_row, a_ok, (c + 1u == nch) ? 0u : (c + 1u), k_half);
            uint2 q[4];
            hs_opt_unpack(q, cur.q, k_half);
            hs_opt_chunk<JM>(acc, q, cur.gs, av, &s_gsumT[0][0], c, k_half);
        }

        // Per-row bound inputs are loaded only now (not live across the main loop): the OPT kernel's epilogue.
        const uint64_t rr   = r_ok ? static_cast<uint64_t>(r) : 0ULL;
        const uint4    b4   = r_ok ? *reinterpret_cast<const uint4*>(args.beta16 + rr * 8u) : make_uint4(0u, 0u, 0u, 0u);
        const float    sr   = r_ok ? args.s_row[r] : 0.0f;
        const float    wl2  = r_ok ? __half2float(__ushort_as_half(args.wl2[r])) : 0.0f;
        const uint32_t bw[4] = {b4.x, b4.y, b4.z, b4.w};
        float          pb[JM];
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) pb[j] = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t hb   = (s & 1u) ? (bw[s >> 1] >> 16) : (bw[s >> 1] & 0xFFFFu);
            const float    beta = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
#pragma unroll
            for (uint32_t j = 0u; j < JM; ++j) pb[j] += s_segT[s][k_half * 8u + j] * beta;
        }
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) {
            const uint32_t m = k_half * 8u + j;
            if (m < Mact && r_ok) {
                float       val = 0.0f;
                const float u   = exl3_hs_upper_bound(acc[j], s_scal[1][m], s_scal[0][m], sr, wl2, pb[j], s_scal[2][m],
                                                      s_scal[3][m], val);
                hs_store_u(args.u_buf, args.u16, static_cast<uint64_t>(m) * Vp + r, u);
                if (ink_argmax_better(val, r, bv[j], bi[j])) {
                    bv[j] = val;
                    bi[j] = r;
                }
            }
        }
    }

#pragma unroll
    for (uint32_t j = 0u; j < JM; ++j) {
        uint32_t bits = __float_as_uint(bv[j]);
        uint32_t uid  = bi[j];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const uint32_t ob = __shfl_xor(bits, off);
            const uint32_t ou = __shfl_xor(uid, off);
            hs_argmax_merge(bits, uid, ob, ou);
        }
        if (l_idx == 0u) {
            s_bb[wave][k_half * 8u + j] = bits;
            s_bi[wave][k_half * 8u + j] = uid;
        }
    }
    lds_barrier();  // epilogue only (cross-wave seed reduction); JM == 4 => Mact <= 4: only slots 0..3 are read
    if (tid < 16u && tid < Mact) {
        uint32_t best_bits = s_bb[0][tid];
        uint32_t best_id   = s_bi[0][tid];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_id, s_bb[w][tid], s_bi[w][tid]);
        args.seed_ids[tid * kHsSeedCap + blockIdx.x]    = best_id;
        args.seed_approx[tid * kHsSeedCap + blockIdx.x] = best_bits;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// [P21-W2] HeadScreen WMMA 4-bit bound screen, register-lean twin of `k_exl3_hs_screen_wmma_v2` (`MAGNETO_EXL3_HS_OCC_P21`, default 1;
// `0` = V2). V2 measured 248 VGPRs (1 workgroup / WGP): the 2-deep weight ring (`p0`, `p1`) + the copied stage `cur` (30 VGPRs), the
// double-buffered activation fragments (`an` + `av`, 32), and the compiler free to hoist all four groups' WMMA results `sd` (4 x 8)
// and `gsum` reads (4 x 8) ahead of their FP chains under the loose `__launch_bounds__(256, 2)` (= `amdgpu-waves-per-eu` 2, a 256-VGPR
// budget). P21 keeps V2's grid, row tile -> wave -> block assignment, tile / chunk loop, `hs_v2_load` / `hs_opt_load_a` /
// `hs_opt_unpack` operands and EVERY FP expression, and changes only what is live at once:
//   (1) 1-deep weight prefetch: `cur` = `p0`, then `p0` <- stage (c + 1) (the load is in flight across chunk c's 8 WMMAs);
//   (2) single activation buffer: chunk c's four uint4 are requested at the top of chunk c (L0-resident: the same `Mact x K` panel for
//       every wave of the block), not one chunk ahead;
//   (3) `hs_p21_chunk` = `hs_opt_chunk` textually, plus a `sched_barrier` after each of the 4 groups so at most one group's `sd` /
//       `gsum` / `lo` / `spk` set is live (the per-group FP chain order is unchanged; `sched_barrier` only constrains the scheduler);
//   (4) `__launch_bounds__(256, 4)` (= `amdgpu-waves-per-eu` 4 = 16 waves / WGP = 2 workgroups / WGP).
// Live set (JM = 8): acc 8 + bv / bi 16 + cur 10 + p0 10 + av 16 + q 8 + one group (sd 8 + gsum 8 + 3) + ~20 addresses / loop state
// ~= 107 VGPRs (JM = 4: ~95). No main-loop barrier, no main-loop LDS write; LDS = V2's 5,888 B (static); epilogue (per-tile bound,
// `u_buf` store, argmax, cross-wave seed reduction behind ONE `lds_barrier()`) is V2's verbatim -> bit-identical `u_buf`, per-block
// seeds and outputs for every `Mact` / JM (4 and 8) / K (`K % 128 == 0`, K <= 2048) / V (tail tiles).
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t JM>
__device__ __forceinline__ void hs_p21_chunk(float (&acc)[8], const uint2 (&q)[4], const uint2& gsw, const uint4 (&a)[4],
                                             const float* s_gsum_t, uint32_t c, uint32_t k_half) {
    static_assert(JM == 4u || JM == 8u, "JM in {4, 8}");
    constexpr uint32_t kM = 0x0F0F0F0Fu;
#pragma unroll
    for (uint32_t gl = 0u; gl < 4u; ++gl) {
        const uint32_t g  = c * 4u + gl;
        const uint32_t w0 = q[gl].x;
        const uint32_t w1 = q[gl].y;
        const uint32_t gw = (gl < 2u) ? gsw.x : gsw.y;
        const uint32_t gs = (gl & 1u) ? (gw >> 16) : (gw & 0xFFFFu);
        v8i32 sd = {0, 0, 0, 0, 0, 0, 0, 0};
        sd = wmma_i32_iu8(make_uint2(a[gl].x, a[gl].y), make_uint2(w0 & kM, (w0 >> 4) & kM), sd);
        sd = wmma_i32_iu8(make_uint2(a[gl].z, a[gl].w), make_uint2(w1 & kM, (w1 >> 4) & kM), sd);

        float        gsum[JM];
        const float4 gA = *reinterpret_cast<const float4*>(s_gsum_t + g * 16u + k_half * 8u);
        gsum[0] = gA.x; gsum[1] = gA.y; gsum[2] = gA.z; gsum[3] = gA.w;
        if constexpr (JM > 4u) {
            const float4 gB = *reinterpret_cast<const float4*>(s_gsum_t + g * 16u + k_half * 8u + 4u);
            gsum[4] = gB.x; gsum[5] = gB.y; gsum[6] = gB.z; gsum[7] = gB.w;
        }
        const float lo_f = static_cast<float>(gs & 0xFFu);
        const float sp_f = static_cast<float>(gs >> 8);
        const float spk  = sp_f * kHsInv15;
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) acc[j] += (lo_f * gsum[j] + spk * static_cast<float>(sd[j]));
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0); // one group's operands live at a time (scheduling fence only, no instruction)
#endif
    }
}

template <uint32_t JM>
__global__ __launch_bounds__(256, 4)
void k_exl3_hs_screen_wmma_p21(const HsScreenArgs args) {
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16];
    __shared__ __attribute__((aligned(16))) float s_segT[8][16];
    __shared__ __attribute__((aligned(16))) float s_scal[4][16];
    __shared__ uint32_t s_bb[8][16];
    __shared__ uint32_t s_bi[8][16];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t V      = args.V;
    const uint32_t G      = args.G;
    const uint32_t Mact   = args.Mact;
    const uint64_t Vp     = args.Vp;

    for (uint32_t i = tid; i < (kHsGMax / 4u) * 16u; i += 256u) {
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsumT[g][m] = (m < Mact && g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    if (tid < 128u) {
        const uint32_t s = tid >> 4;
        const uint32_t m = tid & 15u;
        s_segT[s][m] = (m < Mact) ? args.a_seg[m * 8u + s] : 0.0f;
    }
    if (tid < 64u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();  // prologue only: the main loop below has no barrier and no LDS writes

    float    bv[JM];
    uint32_t bi[JM];
#pragma unroll
    for (uint32_t j = 0u; j < JM; ++j) {
        bv[j] = __uint_as_float(kHsNanBits);
        bi[j] = kHsNoId;
    }

    const uint4*   qv4   = reinterpret_cast<const uint4*>(args.q4);
    const uint2*   gv    = reinterpret_cast<const uint2*>(args.gs16);
    const bool     a_ok  = l_idx < Mact;
    const uint4*   a_row = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * kExl3HsMaxK);
    const uint32_t nch   = G >> 2;
    const uint32_t tstr  = gridDim.x * 128u;

    uint32_t  r0    = (blockIdx.x * 8u + wave) * 16u;
    uint32_t  ld_r0 = r0;  // load cursor: (row tile, chunk) of the next weight stage to fetch
    uint32_t  ld_c  = 0u;
    HsV2Stage p0{};        // 1-deep WEIGHT prefetch (V2: 2-deep)
    if (ld_r0 < V) hs_v2_load(p0, qv4, gv, V, G, ld_r0, ld_c, l_idx, k_half);
    if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }

    for (; r0 < V; r0 += tstr) {
        const uint32_t r    = r0 + l_idx;
        const bool     r_ok = r < V;

        float acc[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

        for (uint32_t c = 0u; c < nch; ++c) {
            const HsV2Stage cur = p0;
            if (ld_r0 < V) hs_v2_load(p0, qv4, gv, V, G, ld_r0, ld_c, l_idx, k_half);
            if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }
            uint4 av[4];  // chunk c's activation fragments (single buffer)
            hs_opt_load_a(av, a_row, a_ok, c, k_half);
            uint2 q[4];
            hs_opt_unpack(q, cur.q, k_half);
            hs_p21_chunk<JM>(acc, q, cur.gs, av, &s_gsumT[0][0], c, k_half);
        }

        // Per-row bound inputs are loaded only now (not live across the main loop): V2's epilogue verbatim.
        const uint64_t rr   = r_ok ? static_cast<uint64_t>(r) : 0ULL;
        const uint4    b4   = r_ok ? *reinterpret_cast<const uint4*>(args.beta16 + rr * 8u) : make_uint4(0u, 0u, 0u, 0u);
        const float    sr   = r_ok ? args.s_row[r] : 0.0f;
        const float    wl2  = r_ok ? __half2float(__ushort_as_half(args.wl2[r])) : 0.0f;
        const uint32_t bw[4] = {b4.x, b4.y, b4.z, b4.w};
        float          pb[JM];
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) pb[j] = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t hb   = (s & 1u) ? (bw[s >> 1] >> 16) : (bw[s >> 1] & 0xFFFFu);
            const float    beta = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
#pragma unroll
            for (uint32_t j = 0u; j < JM; ++j) pb[j] += s_segT[s][k_half * 8u + j] * beta;
        }
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) {
            const uint32_t m = k_half * 8u + j;
            if (m < Mact && r_ok) {
                float       val = 0.0f;
                const float u   = exl3_hs_upper_bound(acc[j], s_scal[1][m], s_scal[0][m], sr, wl2, pb[j], s_scal[2][m],
                                                      s_scal[3][m], val);
                hs_store_u(args.u_buf, args.u16, static_cast<uint64_t>(m) * Vp + r, u);
                if (ink_argmax_better(val, r, bv[j], bi[j])) {
                    bv[j] = val;
                    bi[j] = r;
                }
            }
        }
    }

#pragma unroll
    for (uint32_t j = 0u; j < JM; ++j) {
        uint32_t bits = __float_as_uint(bv[j]);
        uint32_t uid  = bi[j];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const uint32_t ob = __shfl_xor(bits, off);
            const uint32_t ou = __shfl_xor(uid, off);
            hs_argmax_merge(bits, uid, ob, ou);
        }
        if (l_idx == 0u) {
            s_bb[wave][k_half * 8u + j] = bits;
            s_bi[wave][k_half * 8u + j] = uid;
        }
    }
    lds_barrier();  // epilogue only (cross-wave seed reduction); JM == 4 => Mact <= 4: only slots 0..3 are read
    if (tid < 16u && tid < Mact) {
        uint32_t best_bits = s_bb[0][tid];
        uint32_t best_id   = s_bi[0][tid];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_id, s_bb[w][tid], s_bi[w][tid]);
        args.seed_ids[tid * kHsSeedCap + blockIdx.x]    = best_id;
        args.seed_approx[tid * kHsSeedCap + blockIdx.x] = best_bits;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// [P16-W10] HeadScreen WMMA W10 4-bit bound screen (`MAGNETO_EXL3_HS_SCREEN_W10`, default 1; `0` = `k_exl3_hs_screen_wmma_v2`),
// `Mact <= 8` only (chunks of 5..8 rows -- the DFlash2 M = 8 verify step -- and, with WMMA_TUNED, Mact <= 4 at JM = 4).
//
// V2 re-reads the activation fragments of every (tile, chunk) from global memory: each lane (l_idx, k_half) loads 4 x b128 at
// `a_i8 + l_idx * 8192`, i.e. 16 distinct 16 B pieces on 8 cache lines per instruction, ~64 times per tile, and keeps two
// copies (`an`, `av` = 32 VGPRs) live. The whole int8 activation panel of one chunk is only `Mact * K <= 16 KiB`, so W10
// stages it ONCE per block in LDS (`s_a[g][k_half][row]`, rows >= Mact zero-filled == V2's `a_ok == false` zero operand) and
// every wmma group reads its fragment with ONE conflict-free `ds_load_b128` (a half-wave's 8 live rows x 16 B = 128 B =
// all 32 banks). The per-tile `beta16` / `s_row` / `wl2` loads are issued at the TOP of the tile so their HBM latency hides
// behind the whole chunk loop. The weight ring is 3-deep (`p0, p1, p2`: 3 chunks of `q4` + `gs16` in flight, across tile
// boundaries via the (`ld_r0`, `ld_c`) cursor; prefetch order only, no arithmetic change; the 10 VGPRs / stage are paid for by
// the 32 `an` / `av` VGPRs V2 no longer holds -- register count and occupancy to be confirmed by the `PRIV/VSP/SSP` and
// VGPR readout of the next GPU build). Everything else (grid, row-tile -> wave -> block assignment, `hs_opt_unpack`,
// per-group `acc[j] += lo * gsum[j] + spk * sd[j]` chain, epilogue op sequence, argmax merge order) is V2's -> bit-identical
// `u_buf`, per-block seeds and outputs. LDS: 16 KiB + 5.75 KiB = 22 KiB (<= 32 KiB for `__launch_bounds__(256, 2)`).
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t JM>
__device__ __forceinline__ void hs_w10_chunk(float (&acc)[8], const uint2 (&q)[4], const uint2& gsw,
                                             const uint4* s_a_lane, bool a_ok, const float* s_gsum_t, uint32_t c,
                                             uint32_t k_half) {
    static_assert(JM == 4u || JM == 8u, "JM in {4, 8}");
    constexpr uint32_t kM = 0x0F0F0F0Fu;
#pragma unroll
    for (uint32_t gl = 0u; gl < 4u; ++gl) {
        const uint32_t g  = c * 4u + gl;
        const uint32_t w0 = q[gl].x;
        const uint32_t w1 = q[gl].y;
        const uint32_t gw = (gl < 2u) ? gsw.x : gsw.y;
        const uint32_t gs = (gl & 1u) ? (gw >> 16) : (gw & 0xFFFFu);
        const uint4    a  = a_ok ? s_a_lane[g * 16u] : make_uint4(0u, 0u, 0u, 0u);
        v8i32 sd = {0, 0, 0, 0, 0, 0, 0, 0};
        sd = wmma_i32_iu8(make_uint2(a.x, a.y), make_uint2(w0 & kM, (w0 >> 4) & kM), sd);
        sd = wmma_i32_iu8(make_uint2(a.z, a.w), make_uint2(w1 & kM, (w1 >> 4) & kM), sd);

        float        gsum[JM];
        const float4 gA = *reinterpret_cast<const float4*>(s_gsum_t + g * 16u + k_half * 8u);
        gsum[0] = gA.x; gsum[1] = gA.y; gsum[2] = gA.z; gsum[3] = gA.w;
        if constexpr (JM > 4u) {
            const float4 gB = *reinterpret_cast<const float4*>(s_gsum_t + g * 16u + k_half * 8u + 4u);
            gsum[4] = gB.x; gsum[5] = gB.y; gsum[6] = gB.z; gsum[7] = gB.w;
        }
        const float lo_f = static_cast<float>(gs & 0xFFu);
        const float sp_f = static_cast<float>(gs >> 8);
        const float spk  = sp_f * kHsInv15;
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) acc[j] += (lo_f * gsum[j] + spk * static_cast<float>(sd[j]));
    }
}

template <uint32_t JM>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_screen_wmma_w10(const HsScreenArgs args) {
    __shared__ __attribute__((aligned(16))) uint4 s_a[kHsGMax / 4u][2][8];  // 16 KiB: [group][k_half][row m < 8]
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16];
    __shared__ __attribute__((aligned(16))) float s_segT[8][16];
    __shared__ __attribute__((aligned(16))) float s_scal[4][16];
    __shared__ uint32_t s_bb[8][16];
    __shared__ uint32_t s_bi[8][16];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t V      = args.V;
    const uint32_t G      = args.G;
    const uint32_t Mact   = args.Mact;  // <= 8 (host gate)
    const uint64_t Vp     = args.Vp;

    for (uint32_t i = tid; i < (kHsGMax / 4u) * 16u; i += 256u) {
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsumT[g][m] = (m < Mact && g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    if (tid < 128u) {
        const uint32_t s = tid >> 4;
        const uint32_t m = tid & 15u;
        s_segT[s][m] = (m < Mact) ? args.a_seg[m * 8u + s] : 0.0f;
    }
    if (tid < 64u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    // Activation panel: row m, uint4 v (= group v / 2, half v & 1). Coalesced 16 B loads along a row; rows >= Mact -> 0.
    const uint32_t nv = G * 2u;
    for (uint32_t m = 0u; m < 8u; ++m) {  // block-uniform trip count
        const uint4* const src = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(m) * kExl3HsMaxK);
        for (uint32_t v = tid; v < nv; v += 256u) {
            s_a[v >> 1][v & 1u][m] = (m < Mact) ? src[v] : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    lds_barrier();  // prologue only: the main loop below has no barrier and no LDS writes

    float    bv[JM];
    uint32_t bi[JM];
#pragma unroll
    for (uint32_t j = 0u; j < JM; ++j) {
        bv[j] = __uint_as_float(kHsNanBits);
        bi[j] = kHsNoId;
    }

    const uint4*   qv4   = reinterpret_cast<const uint4*>(args.q4);
    const uint2*   gv    = reinterpret_cast<const uint2*>(args.gs16);
    const bool     a_ok  = l_idx < 8u && l_idx < Mact;
    const uint4*   a_ln  = &s_a[0][0][0] + (k_half * 8u + (l_idx & 7u));  // + g * 16 = s_a[g][k_half][l_idx & 7]
    const uint32_t nch   = G >> 2;
    const uint32_t tstr  = gridDim.x * 128u;

    uint32_t   r0    = (blockIdx.x * 8u + wave) * 16u;
    uint32_t   ld_r0 = r0;  // load cursor: (row tile, chunk) of the next weight stage to fetch
    uint32_t   ld_c  = 0u;
    HsV2Stage  p0{}, p1{}, p2{};  // 3-deep WEIGHT prefetch ring (LDS-staged activations free V2's `an` / `av` VGPRs)
    if (ld_r0 < V) hs_v2_load(p0, qv4, gv, V, G, ld_r0, ld_c, l_idx, k_half);
    if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }
    if (ld_r0 < V) hs_v2_load(p1, qv4, gv, V, G, ld_r0, ld_c, l_idx, k_half);
    if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }
    if (ld_r0 < V) hs_v2_load(p2, qv4, gv, V, G, ld_r0, ld_c, l_idx, k_half);
    if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }

    for (; r0 < V; r0 += tstr) {
        const uint32_t r    = r0 + l_idx;
        const bool     r_ok = r < V;

        // Per-row bound inputs: issued here so their latency hides behind the chunk loop (identical values / use as V2).
        const uint64_t rr  = r_ok ? static_cast<uint64_t>(r) : 0ULL;
        const uint4    b4  = r_ok ? *reinterpret_cast<const uint4*>(args.beta16 + rr * 8u) : make_uint4(0u, 0u, 0u, 0u);
        const float    sr  = r_ok ? args.s_row[r] : 0.0f;
        const float    wl2 = r_ok ? __half2float(__ushort_as_half(args.wl2[r])) : 0.0f;

        float acc[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

        for (uint32_t c = 0u; c < nch; ++c) {
            const HsV2Stage cur = p0;
            p0 = p1;
            p1 = p2;
            if (ld_r0 < V) hs_v2_load(p2, qv4, gv, V, G, ld_r0, ld_c, l_idx, k_half);
            if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }
            uint2 q[4];
            hs_opt_unpack(q, cur.q, k_half);
            hs_w10_chunk<JM>(acc, q, cur.gs, a_ln, a_ok, &s_gsumT[0][0], c, k_half);
        }

        const uint32_t bw[4] = {b4.x, b4.y, b4.z, b4.w};
        float          pb[JM];
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) pb[j] = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t hb   = (s & 1u) ? (bw[s >> 1] >> 16) : (bw[s >> 1] & 0xFFFFu);
            const float    beta = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
#pragma unroll
            for (uint32_t j = 0u; j < JM; ++j) pb[j] += s_segT[s][k_half * 8u + j] * beta;
        }
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) {
            const uint32_t m = k_half * 8u + j;
            if (m < Mact && r_ok) {
                float       val = 0.0f;
                const float u   = exl3_hs_upper_bound(acc[j], s_scal[1][m], s_scal[0][m], sr, wl2, pb[j], s_scal[2][m],
                                                      s_scal[3][m], val);
                hs_store_u(args.u_buf, args.u16, static_cast<uint64_t>(m) * Vp + r, u);
                if (ink_argmax_better(val, r, bv[j], bi[j])) {
                    bv[j] = val;
                    bi[j] = r;
                }
            }
        }
    }

#pragma unroll
    for (uint32_t j = 0u; j < JM; ++j) {
        uint32_t bits = __float_as_uint(bv[j]);
        uint32_t uid  = bi[j];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const uint32_t ob = __shfl_xor(bits, off);
            const uint32_t ou = __shfl_xor(uid, off);
            hs_argmax_merge(bits, uid, ob, ou);
        }
        if (l_idx == 0u) {
            s_bb[wave][k_half * 8u + j] = bits;
            s_bi[wave][k_half * 8u + j] = uid;
        }
    }
    lds_barrier();  // epilogue only (cross-wave seed reduction); JM == 4 => Mact <= 4: only slots 0..3 are read
    if (tid < 16u && tid < Mact) {
        uint32_t best_bits = s_bb[0][tid];
        uint32_t best_id   = s_bi[0][tid];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_id, s_bb[w][tid], s_bi[w][tid]);
        args.seed_ids[tid * kHsSeedCap + blockIdx.x]    = best_id;
        args.seed_approx[tid * kHsSeedCap + blockIdx.x] = best_bits;
    }
}

template <int NI>
struct Hs2RowRegs {
    uint2    q[NI];
    uint32_t gs[NI];
    float    beta;
    float    sr;
    float    wl2;
};

template <int NI>
__device__ __forceinline__ void hs2_load_row(Hs2RowRegs<NI>& d, const HsScreenArgs& a, uint32_t r, uint32_t lane) {
    const bool      valid = r < a.V;
    const uint64_t  rr    = valid ? static_cast<uint64_t>(r) : 0ULL;
    const uint2*    qrow  = reinterpret_cast<const uint2*>(a.q4) + rr * a.G;
    const uint8_t*  crow  = reinterpret_cast<const uint8_t*>(a.gs16) + rr * a.G; // [P13-W2] u8 Lloyd-Max step codes
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const uint32_t g  = lane + 32u * static_cast<uint32_t>(i);
        const bool     ok = valid && (g < a.G);
        d.q[i]  = ok ? qrow[g] : make_uint2(0u, 0u);
        d.gs[i] = ok ? static_cast<uint32_t>(crow[g]) : 0u;
    }
    d.beta = (valid && lane < 8u) ? __half2float(__ushort_as_half(a.beta16[rr * 8u + lane])) : 0.0f;
    d.sr   = valid ? a.s_row[r] : 0.0f;
    d.wl2  = valid ? __half2float(__ushort_as_half(a.wl2[r])) : 0.0f;
}

template <int NI>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs2_screen_m1(const HsScreenArgs args) {
    __shared__ float    s_bv[8];
    __shared__ uint32_t s_bi[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t V    = args.V;
    const uint32_t G    = args.G;

    float gsr[NI];
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const uint32_t g = lane + 32u * static_cast<uint32_t>(i);
        gsr[i] = (g < G) ? args.a_gsum[g] : 0.0f;
    }
    const float anl       = (lane < 8u) ? args.a_seg[lane] : 0.0f;
    const float scale_a   = args.m_scal[0];
    const float slop_d    = args.m_scal[32];
    const float ex_margin = args.m_scal[48];

    uint32_t areg[NI][8];
    const uint4* a16 = reinterpret_cast<const uint4*>(args.a_i8);
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const uint32_t g  = lane + 32u * static_cast<uint32_t>(i);
        uint4          v0 = make_uint4(0u, 0u, 0u, 0u);
        uint4          v1 = make_uint4(0u, 0u, 0u, 0u);
        if (g < G) {
            v0 = a16[2u * g];
            v1 = a16[2u * g + 1u];
        }
        areg[i][0] = v0.x; areg[i][1] = v0.y; areg[i][2] = v0.z; areg[i][3] = v0.w;
        areg[i][4] = v1.x; areg[i][5] = v1.y; areg[i][6] = v1.z; areg[i][7] = v1.w;
    }

    float    bv = __uint_as_float(kHsNanBits);
    uint32_t bi = kHsNoId;

    auto process = [&](const Hs2RowRegs<NI>& cur, uint32_t r) {
        // [P13-W2] D = (1/6) * sum_g code_g * (2 * sum(a q) - 3 * gsum_g); the per-group term is an exact small
        // integer in FP32 (|.| < 2^15), `code / 6` and the running sum add <= G + 8 roundings (inside `slop_d`).
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const uint32_t g = lane + 32u * static_cast<uint32_t>(i);
            if (g < G) {
                const int32_t sd  = hs2_group_sdot(cur.q[i], areg[i]);
                const float   sdp = 2.0f * static_cast<float>(sd) - 3.0f * gsr[i];
                acc += (static_cast<float>(cur.gs[i]) * kHsInv6) * sdp;
            }
        }
        float pb = (lane < 8u) ? anl * cur.beta : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor(acc, off);
            pb  += __shfl_xor(pb, off);
        }
        float       val = 0.0f;
        const float u   = exl3_hs_upper_bound(acc, 0.0f, scale_a, cur.sr, cur.wl2, pb, slop_d, ex_margin, val);
        if (lane == 0u) hs_store_u(args.u_buf, args.u16, r, u);
        if (ink_argmax_better(val, r, bv, bi)) {
            bv = val;
            bi = r;
        }
    };

    const uint32_t tw = gridDim.x * 8u;
    uint32_t       r  = blockIdx.x * 8u + wave;
    if constexpr (NI <= 4) {
        Hs2RowRegs<NI> cur;
        hs2_load_row<NI>(cur, args, r, lane);
        while (r < V) {
            Hs2RowRegs<NI> nxt;
            hs2_load_row<NI>(nxt, args, r + tw, lane);
            process(cur, r);
            cur = nxt;
            r += tw;
        }
    } else {
        while (r < V) {
            Hs2RowRegs<NI> cur;
            hs2_load_row<NI>(cur, args, r, lane);
            process(cur, r);
            r += tw;
        }
    }

    if (lane == 0u) {
        s_bv[wave] = bv;
        s_bi[wave] = bi;
    }
    lds_barrier();
    if (tid == 0u) {
        uint32_t best_bits = __float_as_uint(s_bv[0]);
        uint32_t best_id   = s_bi[0];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_id, __float_as_uint(s_bv[w]), s_bi[w]);
        args.seed_ids[blockIdx.x]    = best_id;
        args.seed_approx[blockIdx.x] = best_bits;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Codebook-generic exact 128-column block dot.
//   kMul24 == false (`codebook == 2u`, mul1 `0x83DCD12D`): the proven `exl3_dev::exact_dot_block_128<KB>`.
//   kMul24 == true  (`codebook == 3u`, EXL3-INT8 mul24 `0x00DCD12D`): same tile-word prefetch and `had128_sg` + `svh`
//   epilogue, `mul24_decode2_f16` state decode, AND the `mul24` WMMA B-fragment ELEMENT MAP (state j of lane l ->
//   k = 8 * (l >> 4) + j, n = l & 15): per lane ONE column over 8 contiguous k (4-step `fdot2` chain per tile), then
//   `mul24_col_reduce`. Op-for-op identical to `exl3_gemv_mr_kernel<KB, MR, true>` (`exl3_mul1_simt.hip`) and to
//   `exl3_dev::exact_dot_block_128<KB, true>` -> 0-bit-diff rescoring. The 16-bit trellis state extraction is
//   codebook independent. HeadScreen tables are built from `launch_exl3_reconstruct_rot_f16`, which applies the same
//   codebook-selected element map (`exl3_mul1_wmma.hip`); no other kernel in this TU decodes trellis tiles.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t KB>
__device__ __forceinline__ void hs_exact_dot_block_128_mul24(const __half* __restrict__ x_rot,
                                                             const uint32_t* __restrict__ trellis,
                                                             const __half* __restrict__ svh,
                                                             float (&sm)[128],
                                                             uint32_t nb,
                                                             uint32_t K,
                                                             uint32_t N) {
    constexpr uint32_t NW   = 8u * KB;
    const uint32_t     tid  = threadIdx.x;
    const uint32_t     wave = tid >> 5;
    const uint32_t     lane = tid & 31u;
    const uint32_t     nt   = nb * 8u + wave;
    const uint32_t     NTc  = N >> 4;
    const uint32_t     KT   = K >> 4;
    const Mul1Lane     lm   = make_mul1_lane_map<KB>(lane);
    const uint32_t     r0   = tile_lane_k0<true>(lane); // `mul24` B-fragment map: 8 * (lane >> 4), column lane & 15
    const uint64_t     tstr = static_cast<uint64_t>(NTc) * NW;
    const uint32_t*    tp   = trellis + static_cast<uint64_t>(nt) * NW;
    const __half*      xk   = x_rot + r0;

    float    a0 = 0.0f, a1 = 0.0f;
    uint32_t am0, am1, bm0 = 0u, bm1 = 0u;
    load_tile_words<KB>(tp, lane, am0, am1);
    if (KT > 1u) load_tile_words<KB>(tp + tstr, lane, bm0, bm1);

    auto dot_one = [&](uint32_t m0, uint32_t m1, const __half* xp) __attribute__((always_inline)) {
        uint32_t v[8];
        extract_mul1_states<KB>(m0, m1, lm, lane, v);
        __half2 o[4];
        o[0] = mul24_decode2_f16(v[0], v[1]);
        o[1] = mul24_decode2_f16(v[2], v[3]);
        o[2] = mul24_decode2_f16(v[4], v[5]);
        o[3] = mul24_decode2_f16(v[6], v[7]);
        // o[i] = (k r0 + 2i, r0 + 2i + 1 | n = lane & 15): ONE column, 8 contiguous k -> one 4-step `fdot2` chain.
        a0 = fdot2(o[0], *reinterpret_cast<const __half2*>(xp), a0);
        a0 = fdot2(o[1], *reinterpret_cast<const __half2*>(xp + 2u), a0);
        a0 = fdot2(o[2], *reinterpret_cast<const __half2*>(xp + 4u), a0);
        a0 = fdot2(o[3], *reinterpret_cast<const __half2*>(xp + 6u), a0);
    };

    for (uint32_t i = 0u; i < KT; i += 2u) {
        uint32_t nam0 = 0u, nam1 = 0u, nbm0 = 0u, nbm1 = 0u;
        if (i + 2u < KT) load_tile_words<KB>(tp + static_cast<uint64_t>(i + 2u) * tstr, lane, nam0, nam1);
        if (i + 3u < KT) load_tile_words<KB>(tp + static_cast<uint64_t>(i + 3u) * tstr, lane, nbm0, nbm1);
        dot_one(am0, am1, xk + static_cast<uint64_t>(i) * 16u);
        if (i + 1u < KT) {
            dot_one(bm0, bm1, xk + static_cast<uint64_t>(i + 1u) * 16u);
        }
        am0 = nam0; am1 = nam1;
        bm0 = nbm0; bm1 = nbm1;
    }

    // Add the two k-halves of every column, then re-emit the quad-owner layout the epilogue below consumes
    // ((lane & 3) == 0 lanes: a0 = column lane >> 2, a1 = column (lane >> 2) + 8).
    mul24_col_reduce(a0, a1, lane);

    if ((lane & 3u) == 0u) {
        sm[wave * 16u + (lane >> 2)]      = a0;
        sm[wave * 16u + (lane >> 2) + 8u] = a1;
    }
    lds_barrier();
    if (wave == 0u) {
        const uint32_t c4 = lane * 4u;
        const float4   sv = ld_f16x4(svh + nb * 128u + c4);
        const float4   p  = *reinterpret_cast<const float4*>(&sm[c4]);
        const float4   h  = had128_sg(p, lane);
        *reinterpret_cast<float4*>(&sm[c4]) = make_float4(h.x * sv.x, h.y * sv.y, h.z * sv.z, h.w * sv.w);
    }
    lds_barrier();
}

template <uint32_t KB, bool kMul24>
__device__ __forceinline__ void hs_exact_dot(const __half* __restrict__ x_rot,
                                             const uint32_t* __restrict__ trellis,
                                             const __half* __restrict__ svh,
                                             float (&sm)[128],
                                             uint32_t nb,
                                             uint32_t K,
                                             uint32_t N) {
    if constexpr (kMul24) {
        hs_exact_dot_block_128_mul24<KB>(x_rot, trellis, svh, sm, nb, K, N);
    } else {
        exact_dot_block_128<KB>(x_rot, trellis, svh, sm, nb, K, N);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Top-8 seed selection + Exact EXL3 seed eval + Filter + Exact Rescore + Exact Block Fallback
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_pick_top8_seeds(HsWs ws, uint32_t nb) {
    __shared__ uint32_t s_vb[512];
    __shared__ uint32_t s_id[512];
    __shared__ uint32_t s_wb[8];
    __shared__ uint32_t s_wi[8];
    __shared__ uint32_t s_ws[8];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid == 0u) {
        ws.cand_cnt[m] = 0u;
        ws.need_fb[m]  = ink_isfinite(ws.m_scal[48u + m]) ? 0u : 1u;
        ws.late_fb[m]  = 0u;
        // [P28] `k_exl3_hs_rescore_p28` (launched later in this same chunk, after a kernel boundary) accumulates this row's
        // distinct-block count in `dd_cur[kHsP28CntWord + m]` and draws its last-arriver ticket on `dd_cur[kHsP28TicketWord]`. It
        // self-resets both to 0 on exit, but a caller may poison the whole workspace between calls (e.g. a 0x5A / 0x01 memset of
        // `ws_dev` before the next pipeline call): a poisoned ticket < the grid size would mis-elect the last arriver, a poisoned
        // counter would corrupt `uniq_blks`. Clearing them here, once per pipeline chunk and before the rescore, makes the P28 rescore
        // independent of the workspace's prior contents. Rows >= mc are never touched by the rescore. Plain stores suffice: the kernel
        // boundary orders them before the rescore's agent-scope atomics. Harmless for P28 = 0 (these words are unused there).
        ws.dd_cur[kHsP28CntWord + m] = 0u;
        if (m == 0u) ws.dd_cur[kHsP28TicketWord] = 0u;
    }
    {   // [P14-W3b] clear this row's candidate block flags (consumed by the filters -> dedup compaction of this call)
        uint4* const fw = reinterpret_cast<uint4*>(ws.dd_bflag + static_cast<uint64_t>(m) * kHsDdLdsBlks);
        for (uint32_t i = tid; i < kHsDdLdsBlks / 16u; i += 256u) fw[i] = make_uint4(0u, 0u, 0u, 0u);
    }

    s_vb[tid]        = (tid < nb) ? ws.seed_approx[m * kHsSeedCap + tid] : kHsNanBits;
    s_id[tid]        = (tid < nb) ? ws.seed_ids[m * kHsSeedCap + tid] : kHsNoId;
    s_vb[256u + tid] = (256u + tid < nb) ? ws.seed_approx[m * kHsSeedCap + 256u + tid] : kHsNanBits;
    s_id[256u + tid] = (256u + tid < nb) ? ws.seed_ids[m * kHsSeedCap + 256u + tid] : kHsNoId;
    lds_barrier();

    for (uint32_t it = 0u; it < kHsTopSeeds; ++it) {
        const uint32_t va = s_vb[tid], ia = s_id[tid];
        const uint32_t vb = s_vb[256u + tid], ib = s_id[256u + tid];
        const bool     tb = ink_argmax_better(__uint_as_float(vb), ib, __uint_as_float(va), ia);
        uint32_t       mv = tb ? vb : va;
        uint32_t       mi = tb ? ib : ia;
        uint32_t       ms = tb ? (256u + tid) : tid;

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t ov = __shfl_xor(mv, off);
            const uint32_t oi = __shfl_xor(mi, off);
            const uint32_t os = __shfl_xor(ms, off);
            if (ink_argmax_better(__uint_as_float(ov), oi, __uint_as_float(mv), mi)) {
                mv = ov; mi = oi; ms = os;
            }
        }
        if (lane == 0u) {
            s_wb[wave] = mv; s_wi[wave] = mi; s_ws[wave] = ms;
        }
        lds_barrier();
        if (tid == 0u) {
            uint32_t fv = s_wb[0], fi = s_wi[0], fs = s_ws[0];
#pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (ink_argmax_better(__uint_as_float(s_wb[w]), s_wi[w], __uint_as_float(fv), fi)) {
                    fv = s_wb[w]; fi = s_wi[w]; fs = s_ws[w];
                }
            }
            ws.eval_ids[m * kHsTopSeeds + it] = fi;
            if (fs < 512u) {
                s_vb[fs] = kHsNanBits;
                s_id[fs] = kHsNoId;
            }
            (void)fv;
        }
        lds_barrier();
    }
}

template <uint32_t KB, bool kMul24>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_eval_top8(const __half* __restrict__ x_rot,
                         const uint32_t* __restrict__ trellis,
                         const __half* __restrict__ svh,
                         HsWs ws,
                         uint32_t K,
                         uint32_t V,
                         uint32_t m_off) {
    __shared__ __attribute__((aligned(16))) float sm[128];
    const uint32_t s = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (s >= kHsTopSeeds || ws.need_fb[m] != 0u) {
        if (threadIdx.x == 0u && s < kHsTopSeeds) ws.eval_bits[m * kHsTopSeeds + s] = kHsNanBits;
        return;
    }
    const uint32_t id = ws.eval_ids[m * kHsTopSeeds + s];
    if (id >= V) {
        if (threadIdx.x == 0u) ws.eval_bits[m * kHsTopSeeds + s] = kHsNanBits;
        return;
    }
    hs_exact_dot<KB, kMul24>(x_rot + static_cast<uint64_t>(m + m_off) * K, trellis, svh, sm, id >> 7, K, V);
    if (threadIdx.x == 0u) {
        ws.eval_bits[m * kHsTopSeeds + s] = __float_as_uint(sm[id & 127u]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// [P29-W2] TP = 2 cross-rank seed-threshold exchange (`MAGNETO_EXL3_HS_P2P_SEED_P29W2`, see the header for the contract).
//
// ONE wave32 (`dim3(1) x dim3(32)`, no LDS, no barrier), launched between `k_exl3_hs_eval_top8` and the filter of the chunk:
//   1. lane m < mc: local best seed `(bb, bi)` = the `hs_argmax_merge` of `eval_bits / eval_ids[m][0..7]` (ascending s). The merge is a
//      strict total order on valid (value, id) pairs, so `bb` is bit-identical to the filters' `hs_wave_argmax` seed `s_sb`.
//   2. epoch `seq = ++seq_dev` (device-side: a HipGraph replay advances it without host involvement), slot = seq & 1 (ping-pong: the
//      peer of step s + 1 writes the OTHER slot, and step s + 2 cannot start before this rank's flag s + 1 is posted, i.e. after this
//      kernel finished reading slot s & 1).
//   3. posted P2P write of the per-row local seed bits (NaN for fallback / invalid rows) into the peer's `local_seed_buf[slot]`, SYSTEM
//      release fence (every lane: covers the wave's payload store), SYSTEM release store `peer_flag[slot] = seq` (lane 0).
//   4. lane 0 polls `local_flag[slot]` (relaxed SYSTEM loads; back-to-back for the first 64 polls, then `s_sleep(1)` every 64th poll)
//      while it is < seq, at most `spin_limit` polls (0 = `kHsP2PSpinDefault`). The peer value is used only if the flag equals seq
//      EXACTLY (a newer epoch = desynchronized peer -> local fallback); then one SYSTEM acquire fence on every lane.
//   5. `filter_seed_bits[m]` = the peer value iff (peer acknowledged && local seed valid && peer value finite && peer > local as
//      IEEE floats), else the local `bb`. This kernel is the ONLY sanitizer: the stored value is always either `bb` (== the filters'
//      local seed bits) or a finite value strictly above it, so the filters and every rescore read the identical threshold.
// Only this kernel uses SYSTEM-scope fences / atomics; every compute kernel of this file is unchanged in that respect.
constexpr uint64_t kHsP2PSpinDefault = 200000000ull;

struct HsP2PSeedArgs {
    const uint32_t* need_fb;          // [16]
    const uint32_t* eval_bits;        // [16][8]
    const uint32_t* eval_ids;         // [16][8]
    uint32_t*       filter_seed_bits; // [16] output threshold bits
    uint32_t*       local_seed_buf;   // [2][max_rows] written by the peer
    uint32_t*       peer_seed_buf;    // [2][max_rows] the peer's `local_seed_buf`
    uint64_t*       local_flag;       // [2] written by the peer
    uint64_t*       peer_flag;        // [2] the peer's `local_flag`
    uint64_t*       seq_dev;          // [1] own epoch counter
    uint64_t        spin_limit;       // 0 = kHsP2PSpinDefault
    uint32_t        max_rows;         // slot stride of the seed buffers (>= mc)
    uint32_t        mc;               // rows of this chunk (<= kHsRows, <= max_rows)
};

__global__ __launch_bounds__(32)
void k_exl3_hs_p2p_seed_max(const HsP2PSeedArgs a) {
    const uint32_t lane = threadIdx.x;
    const uint32_t mc   = a.mc;

    // (1) local best exact seed of row `lane`
    uint32_t bb  = kHsNanBits;
    uint32_t bi  = kHsNoId;
    uint32_t nfb = 1u;
    if (lane < mc) {
        nfb = a.need_fb[lane];
        if (nfb == 0u) {
#pragma unroll
            for (uint32_t s = 0u; s < kHsTopSeeds; ++s) {
                hs_argmax_merge(bb, bi, a.eval_bits[lane * kHsTopSeeds + s], a.eval_ids[lane * kHsTopSeeds + s]);
            }
        }
    }
    const float    lval      = __uint_as_float(bb);
    const bool     local_ok  = (lane < mc) && (nfb == 0u) && (bi != kHsNoId) && ink_isfinite(lval);
    const uint32_t send_bits = local_ok ? bb : kHsNanBits;

    // (2) device-side epoch (HipGraph-replay invariant), broadcast from lane 0
    uint32_t seq_lo = 0u;
    uint32_t seq_hi = 0u;
    if (lane == 0u) {
        const uint64_t s = *a.seq_dev + 1ull;
        *a.seq_dev       = s;
        seq_lo           = static_cast<uint32_t>(s);
        seq_hi           = static_cast<uint32_t>(s >> 32);
    }
    seq_lo                = static_cast<uint32_t>(__shfl(static_cast<int>(seq_lo), 0));
    seq_hi                = static_cast<uint32_t>(__shfl(static_cast<int>(seq_hi), 0));
    const uint64_t seq    = (static_cast<uint64_t>(seq_hi) << 32) | static_cast<uint64_t>(seq_lo);
    const uint32_t slot   = static_cast<uint32_t>(seq & 1ull);
    const uint64_t s_base = static_cast<uint64_t>(slot) * a.max_rows;

    // (3) posted P2P payload write + SYSTEM release flag
    if (lane < mc) a.peer_seed_buf[s_base + lane] = send_bits;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");  // "" = system scope
#else
    __threadfence_system();
#endif
    if (lane == 0u) __hip_atomic_store(a.peer_flag + slot, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

    // (4) bounded SYSTEM poll (lane 0) + acquire
    uint32_t got_peer = 0u;
    if (lane == 0u) {
        const uint64_t limit = (a.spin_limit != 0ull) ? a.spin_limit : kHsP2PSpinDefault;
        uint64_t       spins = 0ull;
        uint64_t       f     = __hip_atomic_load(a.local_flag + slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        got_peer             = 1u;
        while (f < seq) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
            if (spins >= 64ull && (spins & 63ull) == 63ull) __builtin_amdgcn_s_sleep(1);
#endif
            if (++spins >= limit) {
                got_peer = 0u;  // timeout: graceful fallback to the local seed
                break;
            }
            f = __hip_atomic_load(a.local_flag + slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        if (f != seq) got_peer = 0u;  // older (timeout) or NEWER (desynchronized peer) epoch: never trust that payload
    }
    got_peer = static_cast<uint32_t>(__shfl(static_cast<int>(got_peer), 0));
    if (got_peer != 0u) {
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");  // "" = system scope
#else
        __threadfence_system();
#endif
    }

    // (5) threshold: strict IEEE float `>` (raw uint32 order is inverted for negative floats)
    if (lane < mc) {
        uint32_t fbits = bb;
        if (got_peer != 0u && local_ok) {
            const uint32_t pbits = __hip_atomic_load(a.local_seed_buf + s_base + lane, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const float    pval  = __uint_as_float(pbits);
            if (ink_isfinite(pval) && (pval > lval)) fbits = pbits;
        }
        a.filter_seed_bits[lane] = fbits;
    }
}

// [P14-W3b] `ovf_ok != 0` (the dedup rescore is active, == `mark_u4` of the refine filter): a candidate list longer than
// `kHsCandCap` is NOT a fallback. Every predicate row also sets its block flag `dd_bflag[m][r >> 7]`, the dedup
// compaction queues exactly the flagged blocks and the dedup rescore re-applies the unchanged predicate
// `!(u_buf[m][r] < seed)` per lane, so the rescored SET is the complete predicate set however long it is (only the
// truncated `cand_ids` list, which the dedup path no longer reads, is capped). `ovf_ok == 0` (legacy per-candidate
// rescore reads `cand_ids`): overflow still routes the row to the exact full-vocabulary fallback (`late_fb`).
// [P29-W2] `use_filter_seed != 0` (cross-rank exchange active for this chunk): the candidate predicate uses the exchanged threshold
// `ws.filter_seed_bits[m]` (>= the local seed, written by `k_exl3_hs_p2p_seed_max`) instead of the local seed value; the LOCAL seed is
// still what `seed_bits / seed_uid` record (argmax fallback) and what decides `late_fb`. `use_filter_seed == 0`: unchanged.
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_filter(HsWs ws, uint32_t V, uint32_t Vp, uint32_t ovf_ok, uint32_t use_filter_seed) {
    __shared__ uint32_t s_sb;
    __shared__ uint32_t s_si;
    const uint32_t m = blockIdx.y;
    if (ws.need_fb[m] != 0u) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (wave == 0u) {
        uint32_t bb = kHsNanBits;
        uint32_t bi = kHsNoId;
        if (lane < kHsTopSeeds) {
            bb = ws.eval_bits[m * kHsTopSeeds + lane];
            bi = ws.eval_ids[m * kHsTopSeeds + lane];
        }
        hs_wave_argmax(bb, bi);
        if (lane == 0u) {
            s_sb = bb;
            s_si = bi;
        }
    }
    lds_barrier();
    const uint32_t sbits    = s_sb;
    const uint32_t sid      = s_si;
    const float    seed_val = __uint_as_float(sbits);
    if (sid == kHsNoId || !ink_isfinite(seed_val)) {
        if (tid == 0u) ws.late_fb[m] = 1u;
        return;
    }
    if (blockIdx.x == 0u && tid == 0u) {
        ws.seed_bits[m] = sbits;
        ws.seed_uid[m]  = sid;
    }
    // [P29-W2] candidate threshold (the non-finite guard never fires: `k_exl3_hs_p2p_seed_max` stores `sbits` or a finite larger value)
    float thr_val = seed_val;
    if (use_filter_seed != 0u) {
        const float f = __uint_as_float(ws.filter_seed_bits[m]);
        thr_val       = ink_isfinite(f) ? f : seed_val;
    }

    const uint64_t urow  = static_cast<uint64_t>(m) * Vp;  // [P28] element index of row m (F32 or FP16 view)
    uint32_t*      cand  = ws.cand_ids + m * kHsCandCap;
    uint8_t*       bflag = ws.dd_bflag + static_cast<uint64_t>(m) * kHsDdLdsBlks;
    const uint32_t nvec  = Vp >> 2;
    const uint32_t tw    = gridDim.x * 8u;
    const uint32_t wg    = blockIdx.x * 8u + wave;
    for (uint32_t base = wg * 32u; base < nvec; base += tw * 32u) {
        const uint32_t idx   = base + lane;
        const bool     valid = idx < nvec;
        const float4   u4    = valid ? hs_load_u4(ws.u_buf, ws.u16, urow + static_cast<uint64_t>(idx) * 4u)
                                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float    uu[4] = {u4.x, u4.y, u4.z, u4.w};
        bool           any   = false;  // `base` is a multiple of 32 -> this wave pass covers exactly block `base / 32`
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t rr   = idx * 4u + e;
            const bool     pred = valid && (rr < V) && !(uu[e] < thr_val);
            const uint32_t mask = static_cast<uint32_t>(__ballot(pred ? 1 : 0));
            if (mask != 0u) {
                any                  = true;
                const uint32_t cnt   = static_cast<uint32_t>(__popc(mask));
                uint32_t       slot0 = 0u;
                if (lane == 0u) slot0 = atomicAdd(&ws.cand_cnt[m], cnt);
                slot0               = static_cast<uint32_t>(__shfl(static_cast<int>(slot0), 0));
                const uint32_t slot = slot0 + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                if (pred && slot < kHsCandCap) cand[slot] = rr;
                if (lane == 0u && slot0 + cnt > kHsCandCap && ovf_ok == 0u) ws.late_fb[m] = 1u;
            }
        }
        const uint32_t nb = base >> 5;
        if (lane == 0u && any && nb < kHsDdLdsBlks) bflag[nb] = static_cast<uint8_t>(1u);
    }
}

// Hierarchical filter for the 2-bit screens: `u_buf` holds the LOOSE 2-bit upper bounds (`~5x` the 4-bit error
// norm). Rows with `!(u2 < seed)` are NOT appended directly (that overflowed `kHsCandCap` on real vocabularies and
// forced a full-vocab exact fallback); instead each survivor is re-bounded with the TIGHT 4-bit table
// (`args.q4` = q4, `args.beta16` = beta4) and only `!(u4 < seed)` rows join the candidate list. Every row that can
// beat `seed` has `u2 >= exact >= seed` AND `u4 >= exact >= seed`, so exactness is preserved. The list is bounded at
// 4-bit PRECISION (worst case = one 4-bit scan); it is expected to stay near the 4-bit baseline `cand_cnt` but is not
// guaranteed to be a subset of it (the seed comes from the 2-bit approximate top-8, which may be weaker). Unmeasured.
// Seed / overflow semantics are copied verbatim from `k_exl3_hs_filter`.
//
// [12-9A] `mark_u4 != 0` (dedup rescore only): a 2-bit survivor the 4-bit bound REJECTS gets `u_buf[m][r] = u4`
// (`< seed`). Afterwards `!(u_buf[m][r] < seed)` holds for EXACTLY the rows appended to `cand_ids` (same predicate
// the plain filter leaves behind), which is the membership test `k_exl3_hs_rescore_dedup_p1` applies per lane.
// Race-free: `u_buf[m][r]` is read only by the one wave that owns `idx = r / 4`, and that wave already holds the
// whole `float4` in registers. `mark_u4 == 0` is the untouched legacy behaviour.
// [P14-W3b] Every appended row (also past `kHsCandCap`) sets `dd_bflag[m][r >> 7]`; with `mark_u4 != 0` an overflow is
// no longer a fallback (see `k_exl3_hs_filter`).
// [P28] `ws.u16 != 0`: `u_buf` holds FP16 round-up 2-bit bounds (read back exactly). The 4-bit test itself stays FP32
// (`!(u4 < seed)`, unchanged), and a REJECTED survivor is marked with FP16 -inf (0xFC00) instead of `u4`: a rounded-up `u4`
// could land at or above `seed` and silently re-admit the row in the rescore. -inf keeps the rescore membership == the appended set.
// [P29-W2] `use_filter_seed != 0`: the u2 pre-filter, the 4-bit append test AND the `mark_u4` reject test all use the SAME exchanged
// threshold `thr_val` (so `!(u_buf[m][r] < thr)` still holds for exactly the appended rows); seed / `late_fb` semantics stay local.
template <int NI>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_filter_refine4(const HsScreenArgs args, HsWs ws, uint32_t mark_u4, uint32_t use_filter_seed) {
    __shared__ uint32_t s_sb;
    __shared__ uint32_t s_si;
    const uint32_t m = blockIdx.y;
    if (ws.need_fb[m] != 0u) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t V    = args.V;
    const uint32_t Vp   = args.Vp;
    const uint32_t G    = args.G;

    if (wave == 0u) {
        uint32_t bb = kHsNanBits;
        uint32_t bi = kHsNoId;
        if (lane < kHsTopSeeds) {
            bb = ws.eval_bits[m * kHsTopSeeds + lane];
            bi = ws.eval_ids[m * kHsTopSeeds + lane];
        }
        hs_wave_argmax(bb, bi);
        if (lane == 0u) {
            s_sb = bb;
            s_si = bi;
        }
    }
    lds_barrier();
    const uint32_t sbits    = s_sb;
    const uint32_t sid      = s_si;
    const float    seed_val = __uint_as_float(sbits);
    if (sid == kHsNoId || !ink_isfinite(seed_val)) {
        if (tid == 0u) ws.late_fb[m] = 1u;
        return;
    }
    if (blockIdx.x == 0u && tid == 0u) {
        ws.seed_bits[m] = sbits;
        ws.seed_uid[m]  = sid;
    }
    // [P29-W2] candidate threshold (see `k_exl3_hs_filter`)
    float thr_val = seed_val;
    if (use_filter_seed != 0u) {
        const float f = __uint_as_float(ws.filter_seed_bits[m]);
        thr_val       = ink_isfinite(f) ? f : seed_val;
    }

    // Per-row activation state (identical layout/indexing to `k_exl3_hs_screen<1, NI>` rows, indexed by `m`).
    float gsr[NI];
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const uint32_t g = lane + 32u * static_cast<uint32_t>(i);
        gsr[i] = (g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    const float anl       = (lane < 8u) ? args.a_seg[m * 8u + lane] : 0.0f;
    const float scale_a   = args.m_scal[m];
    const float suma_f    = args.m_scal[16u + m];
    const float slop_d    = args.m_scal[32u + m];
    const float ex_margin = args.m_scal[48u + m];

    uint32_t     areg[NI][8];
    const uint4* a16 = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(m) * kExl3HsMaxK);
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const uint32_t g  = lane + 32u * static_cast<uint32_t>(i);
        uint4          v0 = make_uint4(0u, 0u, 0u, 0u);
        uint4          v1 = make_uint4(0u, 0u, 0u, 0u);
        if (g < G) {
            v0 = a16[2u * g];
            v1 = a16[2u * g + 1u];
        }
        areg[i][0] = v0.x; areg[i][1] = v0.y; areg[i][2] = v0.z; areg[i][3] = v0.w;
        areg[i][4] = v1.x; areg[i][5] = v1.y; areg[i][6] = v1.z; areg[i][7] = v1.w;
    }

    const uint64_t urow = static_cast<uint64_t>(m) * Vp;  // [P28] element index of row m (F32 or FP16 view)
    uint32_t*      cand = ws.cand_ids + m * kHsCandCap;
    const uint32_t nvec = Vp >> 2;
    const uint32_t tw   = gridDim.x * 8u;
    const uint32_t wg   = blockIdx.x * 8u + wave;
    for (uint32_t base = wg * 32u; base < nvec; base += tw * 32u) {
        const uint32_t idx   = base + lane;
        const bool     valid = idx < nvec;
        const float4   u4    = valid ? hs_load_u4(ws.u_buf, ws.u16, urow + static_cast<uint64_t>(idx) * 4u)
                                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float    uu[4] = {u4.x, u4.y, u4.z, u4.w};
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t rr   = idx * 4u + e;
            const bool     pred = valid && (rr < V) && !(uu[e] < thr_val);
            uint32_t       mask = static_cast<uint32_t>(__ballot(pred ? 1 : 0));
            while (mask != 0u) {   // wave-uniform: every lane iterates the same survivors
                const uint32_t src = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= (mask - 1u);
                const uint32_t r = (base + src) * 4u + e;

                // `r < V` is guaranteed (`pred`). Stream the 4-bit row per group instead of materializing
                // `HsRowRegs<NI>` (same accumulation order as `k_exl3_hs_screen<1, NI>`; no dynamic reg indexing).
                const uint4*    qrow = reinterpret_cast<const uint4*>(args.q4) + static_cast<uint64_t>(r) * G;
                const uint16_t* grow = args.gs16 + static_cast<uint64_t>(r) * G;
                float           acc  = 0.0f;
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const uint32_t g = lane + 32u * static_cast<uint32_t>(i);
                    if (g < G) {
                        const uint4    qv   = qrow[g];
                        const uint32_t gs   = static_cast<uint32_t>(grow[g]);
                        const int32_t  sd   = hs_group_sdot(qv, areg[i]);
                        const float    lo_f = static_cast<float>(gs & 0xFFu);
                        const float    sp_f = static_cast<float>(gs >> 8);
                        acc += lo_f * gsr[i];
                        acc += (sp_f * kHsInv15) * static_cast<float>(sd);
                    }
                }
                const float beta = (lane < 8u) ? __half2float(__ushort_as_half(args.beta16[static_cast<uint64_t>(r) * 8u + lane]))
                                               : 0.0f;
                const float sr   = args.s_row[r];
                const float wl2  = __half2float(__ushort_as_half(args.wl2[r]));
                float       pb   = (lane < 8u) ? anl * beta : 0.0f;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc += __shfl_xor(acc, off);
                    pb  += __shfl_xor(pb, off);
                }
                float       val = 0.0f;
                const float u   = exl3_hs_upper_bound(acc, suma_f, scale_a, sr, wl2, pb, slop_d, ex_margin, val);
                if (lane == 0u && !(u < thr_val)) {
                    const uint32_t slot = atomicAdd(&ws.cand_cnt[m], 1u);
                    if (slot < kHsCandCap) {
                        cand[slot] = r;
                    } else if (mark_u4 == 0u) {  // [P14-W3b] overflow is only a fallback for the legacy rescore
                        ws.late_fb[m] = 1u;
                    }
                    if ((r >> 7) < kHsDdLdsBlks) ws.dd_bflag[static_cast<uint64_t>(m) * kHsDdLdsBlks + (r >> 7)] = 1u;
                }
                if (lane == 0u && mark_u4 != 0u && (u < thr_val)) {
                    if (ws.u16 != 0u) {
                        reinterpret_cast<uint16_t*>(ws.u_buf)[urow + r] = static_cast<uint16_t>(0xFC00u);  // [P28] FP16 -inf
                    } else {
                        ws.u_buf[urow + r] = u;
                    }
                }
            }
        }
    }
}

// LEGACY exact rescore (`MAGNETO_EXL3_HS_DEDUP=0` A/B twin, and V > 1,048,576): one full `[K, 128]` block dot per
// CANDIDATE on a per-row `dim3(64, mc)` grid. Kept byte-for-byte; see `k_exl3_hs_rescore_dedup_p1` for the default.
template <uint32_t KB, bool kMul24>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_rescore_p1(const __half* __restrict__ x_rot,
                          const uint32_t* __restrict__ trellis,
                          const __half* __restrict__ svh,
                          HsWs ws,
                          uint32_t K,
                          uint32_t V,
                          uint32_t m_off) {
    __shared__ __attribute__((aligned(16))) float sm[128];
    const uint32_t m = blockIdx.y;
    if ((ws.need_fb[m] | ws.late_fb[m]) != 0u) return;
    const uint32_t raw_cnt = ws.cand_cnt[m];
    const uint32_t cnt     = (raw_cnt < kHsCandCap) ? raw_cnt : kHsCandCap;

    uint32_t bb = kHsNanBits;
    uint32_t bi = kHsNoId;
    for (uint32_t c = blockIdx.x; c < cnt; c += gridDim.x) {
        const uint32_t id = ws.cand_ids[m * kHsCandCap + c];
        if (id < V) {
            hs_exact_dot<KB, kMul24>(x_rot + static_cast<uint64_t>(m + m_off) * K, trellis, svh, sm, id >> 7, K, V);
            if (threadIdx.x == 0u) {
                hs_argmax_merge(bb, bi, __float_as_uint(sm[id & 127u]), id);
            }
        }
    }
    if (threadIdx.x == 0u) {
        ws.fb_bits[m * kHsFbBlocks + blockIdx.x] = bb;
        ws.fb_uid[m * kHsFbBlocks + blockIdx.x]  = bi;
    }
}

__global__ __launch_bounds__(64, 2)
void k_exl3_hs_rescore_p2(HsWs ws, int32_t* __restrict__ out_ids, uint32_t* __restrict__ out_vals_u32) {
    const uint32_t m = blockIdx.x;
    if ((ws.need_fb[m] | ws.late_fb[m]) != 0u) return;
    const uint32_t tid = threadIdx.x;
    uint32_t       bb  = (tid < kHsRescoreBlks) ? ws.fb_bits[m * kHsFbBlocks + tid] : kHsNanBits;
    uint32_t       bi  = (tid < kHsRescoreBlks) ? ws.fb_uid[m * kHsFbBlocks + tid] : kHsNoId;

    // Cross-half-wave via __shfl_xor(off=1..16) inside each wave + 2-float shared merge
    __shared__ uint32_t sb[2];
    __shared__ uint32_t si[2];
    hs_wave_argmax(bb, bi);
    if ((tid & 31u) == 0u) {
        sb[tid >> 5] = bb;
        si[tid >> 5] = bi;
    }
    lds_barrier();
    if (tid == 0u) {
        uint32_t fb = sb[0];
        uint32_t fi = si[0];
        hs_argmax_merge(fb, fi, sb[1], si[1]);
        hs_argmax_merge(fb, fi, ws.seed_bits[m], ws.seed_uid[m]);
        out_ids[m]      = (fi == kHsNoId) ? 0 : static_cast<int32_t>(fi);
        out_vals_u32[m] = (fi == kHsNoId) ? kHsNanBits : fb;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// [12-9A] Block-deduplicated + load-balanced exact rescore (default; `MAGNETO_EXL3_HS_DEDUP=0` -> legacy above).
//
// The legacy rescore runs one full `[K, 128]` exact block dot per candidate TOKEN and keeps 1 of its 128 outputs, on
// a per-row `dim3(64, mc)` grid: a row with thousands of candidates (more candidates than the vocabulary has
// 128-blocks) recomputes the same blocks over and over on 64 serial block slots while the other rows' slots idle.
//
//   1. `k_exl3_hs_rescore_compact` (`dim3(mc)`): row m flags the blocks `id >> 7` of its candidates in LDS (idempotent
//      byte stores, no atomics) and emits each flagged block ONCE as `(m << 28) | nb` into its own queue segment
//      (dense, ascending nb: ballot + per-wave popcount prefix -> fully deterministic queue). `filter` and `cand_ids`
//      are untouched. Fallback rows (`need_fb | late_fb`) queue nothing.
//   2. `k_exl3_hs_rescore_dedup_p1` (ONE flat `dim3(grid)`, fixed at launch -> HipGraph-capture invariant): every
//      block pops tasks off a global atomic cursor until the queue is drained, so the work of a heavy row spreads
//      over the whole grid. Each `(m, nb)` runs `hs_exact_dot` exactly once and merges the lanes of `sm[0..127]` that
//      ARE candidates: `!(u_buf[m][nb * 128 + c] < seed[m])`. That is the very predicate (same floats, same seed
//      bits) `k_exl3_hs_filter` appended `cand_ids` with (`k_exl3_hs_filter_refine4` re-establishes it via
//      `mark_u4`), so the merged (row, id, value) SET is identical to the legacy candidate scan -- independent of how
//      tight or rigorous the upper bound is.
//   3. `k_exl3_hs_rescore_dedup_p2` (`dim3(mc)`): per-row reduction over the grid's partial argmaxes + the seed.
//
// 0-bit-diff vs legacy: the value of token `id` for row m is `sm[id & 127]` of the same deterministic
// `hs_exact_dot(row m, block id >> 7)` in both paths, and `ink_argmax_better` is a strict total order (NaN / `NoId`
// never win, ties -> lower id), so the argmax of a set does not depend on which block popped which task, on the
// merge order, or on the grid size. No global atomics touch results; the only atomic is the task cursor.
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_rescore_compact(HsWs ws, uint32_t V, uint32_t seg) {
    __shared__ uint32_t s_wcnt[8];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nb_v = V >> 7;
    const uint32_t nblk = (nb_v < kHsDdLdsBlks) ? nb_v : kHsDdLdsBlks; // host only launches this for V / 128 <= cap

    if (m == 0u && tid == 0u) ws.dd_cur[0] = 0u; // rescore task cursor (consumed by the NEXT kernel)

    uint32_t total = 0u;
    if ((ws.need_fb[m] | ws.late_fb[m]) == 0u) { // block-uniform
        // [P14-W3b] Block flags straight from the filters (`dd_bflag`, complete even past `kHsCandCap`): the same block
        // set the old `cand_ids` scan produced whenever the list fit, and the full predicate's block set when it did not.
        const uint8_t* const fl = ws.dd_bflag + static_cast<uint64_t>(m) * kHsDdLdsBlks;

        uint32_t* const tasks = ws.dd_tasks + m * seg;
        for (uint32_t b0 = 0u; b0 < nblk; b0 += 256u) { // block-uniform trip count
            const uint32_t nb   = b0 + tid;
            const bool     hit  = (nb < nblk) && (fl[nb] != 0u);
            const uint32_t mask = static_cast<uint32_t>(__ballot(hit ? 1 : 0));
            if (lane == 0u) s_wcnt[wave] = static_cast<uint32_t>(__popc(mask));
            lds_barrier();
            uint32_t before = 0u, pass = 0u;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const uint32_t wc = s_wcnt[w];
                before += (w < wave) ? wc : 0u;
                pass   += wc;
            }
            const uint32_t slot = total + before + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
            if (hit && slot < seg) tasks[slot] = (m << kHsDdRowShift) | nb;
            total += pass;
            lds_barrier(); // `s_wcnt` is rewritten by the next pass
        }
    }
    if (tid == 0u) ws.dd_cnt[m] = (total < seg) ? total : seg;
}

// [P29-W2] `thr_bits` = the filters' candidate threshold (`ws.seed_bits`, or `ws.filter_seed_bits` when the cross-rank exchange is
// active): used ONLY for the per-lane membership re-test. The final seed merge (`k_exl3_hs_rescore_dedup_p2`) keeps the local seed.
template <uint32_t KB, bool kMul24>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_rescore_dedup_p1(const __half* __restrict__ x_rot,
                                const uint32_t* __restrict__ trellis,
                                const __half* __restrict__ svh,
                                HsWs ws,
                                uint32_t K,
                                uint32_t V,
                                uint32_t Vp,
                                uint32_t m_off,
                                uint32_t mc,
                                uint32_t seg,
                                const uint32_t* __restrict__ thr_bits) {
    __shared__ __attribute__((aligned(16))) float sm[128];
    __shared__ uint32_t s_task;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Wave 0, lane j: running exact argmax of row j over every task THIS block popped (rows interleave freely).
    uint32_t bb = kHsNanBits;
    uint32_t bi = kHsNoId;
    for (;;) {
        if (tid == 0u) {
            const uint32_t t    = atomicAdd(ws.dd_cur, 1u);
            uint32_t       task = kHsNoId;
            uint32_t       lo   = 0u;
            for (uint32_t j = 0u; j < mc; ++j) { // flat task index -> (row segment, offset); at most one j matches
                const uint32_t c = ws.dd_cnt[j];
                if (t >= lo && (t - lo) < c) task = ws.dd_tasks[j * seg + (t - lo)];
                lo += c;
            }
            s_task = task;
        }
        // Publishes `s_task`, and orders wave 0's `sm` reads of the previous task before the next task's `sm` writes.
        lds_barrier();
        const uint32_t task = s_task;
        if (task == kHsNoId) break; // block-uniform: queue drained

        const uint32_t m  = task >> kHsDdRowShift;
        const uint32_t nb = task & kHsDdBlkMask;
        hs_exact_dot<KB, kMul24>(x_rot + static_cast<uint64_t>(m + m_off) * K, trellis, svh, sm, nb, K, V);
        if (wave == 0u) {
            const uint32_t c4    = lane * 4u;
            const uint32_t id0   = nb * 128u + c4;
            const float    seed  = __uint_as_float(thr_bits[m]);  // [P29-W2] membership threshold (== the filter's)
            const float4   u4    = hs_load_u4(ws.u_buf, ws.u16, static_cast<uint64_t>(m) * Vp + id0);
            const float4   e4    = *reinterpret_cast<const float4*>(&sm[c4]);
            const float    uu[4] = {u4.x, u4.y, u4.z, u4.w};
            const float    ev[4] = {e4.x, e4.y, e4.z, e4.w};
            uint32_t       tb    = kHsNanBits;
            uint32_t       ti    = kHsNoId;
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                // Candidate membership == the filter predicate (`cand_ids` holds exactly these ids of row m).
                if (!(uu[e] < seed)) hs_argmax_merge(tb, ti, __float_as_uint(ev[e]), id0 + e);
            }
            hs_wave_argmax(tb, ti); // every lane now holds this block's candidate argmax (or the canonical "none")
            if (lane == m) hs_argmax_merge(bb, bi, tb, ti);
        }
    }
    if (tid < mc) { // wave 0 lanes; every grid block writes every row slot, so `p2` never reads stale partials
        ws.dd_bits[tid * kHsDdGridMax + blockIdx.x] = bb;
        ws.dd_uid[tid * kHsDdGridMax + blockIdx.x]  = bi;
    }
}

__global__ __launch_bounds__(256, 2)
void k_exl3_hs_rescore_dedup_p2(HsWs ws,
                                int32_t* __restrict__ out_ids,
                                uint32_t* __restrict__ out_vals_u32,
                                uint32_t grid) {
    __shared__ uint32_t s_b[8];
    __shared__ uint32_t s_i[8];
    const uint32_t m = blockIdx.x;
    if ((ws.need_fb[m] | ws.late_fb[m]) != 0u) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    uint32_t bb = kHsNanBits;
    uint32_t bi = kHsNoId;
    for (uint32_t b = tid; b < grid; b += 256u) {
        hs_argmax_merge(bb, bi, ws.dd_bits[m * kHsDdGridMax + b], ws.dd_uid[m * kHsDdGridMax + b]);
    }
    hs_wave_argmax(bb, bi);
    if (lane == 0u) {
        s_b[wave] = bb;
        s_i[wave] = bi;
    }
    lds_barrier();
    if (tid == 0u) {
        uint32_t fb = s_b[0];
        uint32_t fi = s_i[0];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(fb, fi, s_b[w], s_i[w]);
        hs_argmax_merge(fb, fi, ws.seed_bits[m], ws.seed_uid[m]);
        out_ids[m]      = (fi == kHsNoId) ? 0 : static_cast<int32_t>(fi);
        out_vals_u32[m] = (fi == kHsNoId) ? kHsNanBits : fb;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// [P13-W2] CROSS-ROW block dedup for M >= 2 chunks (`MAGNETO_EXL3_HS_XROW_DEDUP`, default ON).
//
// The per-row dedup above evaluates every distinct (row, block) once, but the SAME 128-column block is still decoded
// again for every row that holds a candidate in it (the rows of one verify chunk share most of their candidate
// blocks). Here the queue is keyed by the BLOCK only:
//   1. `k_exl3_hs_rescore_compact_x` (ONE block): every non-fallback row ORs its bit into a u16 row mask per block
//      (LDS `atomicOr`), then ONE ascending-`nb` ballot scan emits the unique blocks as `(row_mask << 16) | nb`
//      (nb < 2^13, so a task never equals `kHsNoId`) and the per-row distinct-block counts `dd_cnt[m]`
//      (identical semantics to the per-row compact kernel: `uniq_blks` is the same number in both modes).
//   2. `k_exl3_hs_rescore_dedup_p1_x` (flat grid, atomic cursor): a popped task decodes each trellis tile ONCE and
//      feeds every row in `row_mask` through that row's OWN `fdot2` chain (`hs_exact_dot_rows`: per row exactly the
//      op sequence of `hs_exact_dot` -- same tile order, same chain, same column reduce, same `had128_sg * svh`
//      epilogue). Rows never share an accumulator, so each row's value for token `id` is bit-identical to
//      `sm[id & 127]` of `hs_exact_dot(row m, block id >> 7)` -> 0-bit-diff vs the per-row rescore AND the legacy one.
//      Candidate membership is the unchanged filter predicate `!(u_buf[m][id] < seed[m])`.
//   3. `k_exl3_hs_rescore_dedup_p2` (unchanged): per-row reduction over the grid's partials + the seed.
// ---------------------------------------------------------------------------------------------------------------
// `NR` ([P15-W3]): rows the accumulators / `sm` cover (16 = legacy; 8 when the chunk has mc <= 8 rows, so `rmask` has no
// bit >= 8). Per-row op sequence independent of NR -> bit-identical row values.
template <uint32_t KB, bool kMul24, uint32_t NR = kHsRows>
__device__ __forceinline__ void hs_exact_dot_rows(const __half* __restrict__ x_rot,
                                                  const uint32_t* __restrict__ trellis,
                                                  float (&sm)[NR][128],
                                                  uint32_t nb,
                                                  uint32_t K,
                                                  uint32_t N,
                                                  uint32_t rmask) {
    static_assert(NR >= 1u && NR <= kHsRows, "NR rows of one HeadScreen chunk");
    constexpr uint32_t NW   = 8u * KB;
    const uint32_t     tid  = threadIdx.x;
    const uint32_t     wave = tid >> 5;
    const uint32_t     lane = tid & 31u;
    const uint32_t     nt   = nb * 8u + wave;
    const uint32_t     NTc  = N >> 4;
    const uint32_t     KT   = K >> 4;
    const Mul1Lane     lm   = make_mul1_lane_map<KB>(lane);
    const uint32_t     r0   = tile_lane_k0<kMul24>(lane);
    const uint64_t     tstr = static_cast<uint64_t>(NTc) * NW;
    const uint32_t*    tp   = trellis + static_cast<uint64_t>(nt) * NW;
    const __half*      xk   = x_rot + r0;

    float a0[NR], a1[NR];
#pragma unroll
    for (uint32_t rw = 0u; rw < NR; ++rw) {
        a0[rw] = 0.0f;
        a1[rw] = 0.0f;
    }
    uint32_t am0, am1, bm0 = 0u, bm1 = 0u;
    load_tile_words<KB>(tp, lane, am0, am1);
    if (KT > 1u) load_tile_words<KB>(tp + tstr, lane, bm0, bm1);

    auto dot_one = [&](uint32_t m0, uint32_t m1, uint32_t koff) __attribute__((always_inline)) {
        __half2 o[4];
        if constexpr (kMul24) {
            uint32_t v[8];
            extract_mul1_states<KB>(m0, m1, lm, lane, v);
            o[0] = mul24_decode2_f16(v[0], v[1]);
            o[1] = mul24_decode2_f16(v[2], v[3]);
            o[2] = mul24_decode2_f16(v[4], v[5]);
            o[3] = mul24_decode2_f16(v[6], v[7]);
        } else {
            tile_decode_f16<KB, false>(m0, m1, lm, lane, o);
        }
#pragma unroll
        for (uint32_t rw = 0u; rw < NR; ++rw) {
            if (((rmask >> rw) & 1u) != 0u) { // block-uniform
                // ONE live base pointer (`xk`); the row offset `rw * K + koff` is a 32-bit element offset (16 * 8192 < 2^32).
                const __half* xp = xk + (rw * K + koff);
                if constexpr (kMul24) {
                    a0[rw] = fdot2(o[0], *reinterpret_cast<const __half2*>(xp), a0[rw]);
                    a0[rw] = fdot2(o[1], *reinterpret_cast<const __half2*>(xp + 2u), a0[rw]);
                    a0[rw] = fdot2(o[2], *reinterpret_cast<const __half2*>(xp + 4u), a0[rw]);
                    a0[rw] = fdot2(o[3], *reinterpret_cast<const __half2*>(xp + 6u), a0[rw]);
                } else {
                    const __half2 xl = *reinterpret_cast<const __half2*>(xp);
                    const __half2 xh = *reinterpret_cast<const __half2*>(xp + 8u);
                    a0[rw] = fdot2(o[0], xl, a0[rw]);
                    a0[rw] = fdot2(o[1], xh, a0[rw]);
                    a1[rw] = fdot2(o[2], xl, a1[rw]);
                    a1[rw] = fdot2(o[3], xh, a1[rw]);
                }
            }
        }
    };

    for (uint32_t i = 0u; i < KT; i += 2u) {
        uint32_t nam0 = 0u, nam1 = 0u, nbm0 = 0u, nbm1 = 0u;
        if (i + 2u < KT) load_tile_words<KB>(tp + static_cast<uint64_t>(i + 2u) * tstr, lane, nam0, nam1);
        if (i + 3u < KT) load_tile_words<KB>(tp + static_cast<uint64_t>(i + 3u) * tstr, lane, nbm0, nbm1);
        dot_one(am0, am1, i * 16u);
        if (i + 1u < KT) {
            dot_one(bm0, bm1, (i + 1u) * 16u);
        }
        am0 = nam0; am1 = nam1;
        bm0 = nbm0; bm1 = nbm1;
    }

#pragma unroll
    for (uint32_t rw = 0u; rw < NR; ++rw) {
        if (((rmask >> rw) & 1u) != 0u) {
            if constexpr (kMul24) {
                mul24_col_reduce(a0[rw], a1[rw], lane);
            } else {
                a0[rw] += __shfl_xor(a0[rw], 1, 32);
                a0[rw] += __shfl_xor(a0[rw], 2, 32);
                a1[rw] += __shfl_xor(a1[rw], 1, 32);
                a1[rw] += __shfl_xor(a1[rw], 2, 32);
            }
            if ((lane & 3u) == 0u) {
                sm[rw][wave * 16u + (lane >> 2)]      = a0[rw];
                sm[rw][wave * 16u + (lane >> 2) + 8u] = a1[rw];
            }
        }
    }
    lds_barrier();
}

__global__ __launch_bounds__(256, 2)
void k_exl3_hs_rescore_compact_x(HsWs ws, uint32_t V, uint32_t mc) {
    __shared__ uint32_t s_msk[kHsDdLdsBlks / 2u]; // u16 row mask per 128-column block, two per word (16 KiB)
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_rcnt[8][kHsRows];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nb_v = V >> 7;
    const uint32_t nblk = (nb_v < kHsDdLdsBlks) ? nb_v : kHsDdLdsBlks; // host only launches this for V / 128 <= cap

    if (tid == 0u) ws.dd_cur[0] = 0u; // rescore task cursor (consumed by the NEXT kernel)
    for (uint32_t i = tid; i < ((nblk + 1u) >> 1); i += 256u) s_msk[i] = 0u;
    lds_barrier();

    // [P14-W3b] Row masks from the filters' block flags (`dd_bflag`, complete even past `kHsCandCap`), not from the
    // truncated `cand_ids` lists: identical masks whenever every list fit, the full predicate's blocks otherwise.
    for (uint32_t m = 0u; m < mc; ++m) { // block-uniform
        if ((ws.need_fb[m] | ws.late_fb[m]) != 0u) continue; // fallback rows contribute no mask bits
        const uint8_t* const fl = ws.dd_bflag + static_cast<uint64_t>(m) * kHsDdLdsBlks;
        for (uint32_t nb = tid; nb < nblk; nb += 256u) {
            if (fl[nb] != 0u) atomicOr(&s_msk[nb >> 1], (1u << m) << ((nb & 1u) * 16u));
        }
    }
    lds_barrier();

    uint32_t* const tasks = ws.dd_tasks;
    uint32_t        total = 0u;
    uint32_t        rc    = 0u; // lane r < 16 of every wave: this wave's distinct-block count of row r
    for (uint32_t b0 = 0u; b0 < nblk; b0 += 256u) { // block-uniform trip count
        const uint32_t nb  = b0 + tid;
        const uint32_t msk = (nb < nblk) ? ((s_msk[nb >> 1] >> ((nb & 1u) * 16u)) & 0xFFFFu) : 0u;
        const bool     hit = (msk != 0u);
        const uint32_t bal = static_cast<uint32_t>(__ballot(hit ? 1 : 0));
        if (lane == 0u) s_wcnt[wave] = static_cast<uint32_t>(__popc(bal));
#pragma unroll
        for (uint32_t r = 0u; r < kHsRows; ++r) {
            const uint32_t bm = static_cast<uint32_t>(__ballot(((msk >> r) & 1u) != 0u ? 1 : 0));
            if (lane == r) rc += static_cast<uint32_t>(__popc(bm));
        }
        lds_barrier();
        uint32_t before = 0u, pass = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t wc = s_wcnt[w];
            before += (w < wave) ? wc : 0u;
            pass   += wc;
        }
        const uint32_t slot = total + before + static_cast<uint32_t>(__popc(bal & ((1u << lane) - 1u)));
        if (hit) tasks[slot] = (msk << 16) | nb; // slot < nblk <= 16 * hs_dd_seg(V)
        total += pass;
        lds_barrier(); // `s_wcnt` is rewritten by the next pass
    }
    if (lane < kHsRows) s_rcnt[wave][lane] = rc;
    lds_barrier();
    if (tid < mc) {
        uint32_t u = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) u += s_rcnt[w][tid];
        ws.dd_cnt[tid] = u;
    }
    if (tid == 0u) ws.dd_cur[1] = total; // queue length (own 256 B slot shared with the cursor)
}

// Slim kernel args (only what `k_exl3_hs_rescore_dedup_p1_x` touches): the full `HsWs` (21 pointers) cost ~42 SGPRs
// and spilled (SSP > 0).
struct HsDedupXArgs {
    // [16] candidate-membership threshold ONLY (`!(u < seed)` per lane; never merged as a fallback -- `k_exl3_hs_rescore_dedup_p2`
    // merges the local `ws.seed_bits / seed_uid`). [P29-W2] = `ws.filter_seed_bits` when the cross-rank exchange is active.
    const uint32_t* seed_bits;
    uint32_t*       dd_cur;    // [0] task cursor, [1] queue length
    const uint32_t* dd_tasks;
    uint32_t*       dd_bits;
    uint32_t*       dd_uid;
    const float*    u_buf;
    uint32_t        mc;
    uint32_t        K;
    uint32_t        V;
    uint32_t        Vp;
    uint32_t        u16;  // [P28] `u_buf` width (see `hs_load_u4`)
};

template <uint32_t KB, bool kMul24>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_rescore_dedup_p1_x(const __half* __restrict__ x_rot,
                                  const uint32_t* __restrict__ trellis,
                                  const __half* __restrict__ svh,
                                  const HsDedupXArgs ws) {
    const uint32_t K  = ws.K;
    const uint32_t V  = ws.V;
    const uint32_t Vp = ws.Vp;
    const uint32_t mc = ws.mc;
    __shared__ __attribute__((aligned(16))) float sm[kHsRows][128];
    __shared__ uint32_t s_task;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Wave w merges rows w and w + 8; their running exact argmax lives in registers (lane-uniform).
    uint32_t bb_lo = kHsNanBits, bi_lo = kHsNoId;
    uint32_t bb_hi = kHsNanBits, bi_hi = kHsNoId;
    const uint32_t n_tasks = ws.dd_cur[1];
    for (;;) {
        if (tid == 0u) {
            const uint32_t t = atomicAdd(ws.dd_cur, 1u);
            s_task           = (t < n_tasks) ? ws.dd_tasks[t] : kHsNoId;
        }
        // Publishes `s_task`, and orders this block's `sm` reads of the previous task before the next task's writes.
        lds_barrier();
        const uint32_t task = s_task;
        if (task == kHsNoId) break; // block-uniform: queue drained

        const uint32_t nb    = task & 0xFFFFu;
        const uint32_t rmask = task >> 16;
        hs_exact_dot_rows<KB, kMul24>(x_rot, trellis, sm, nb, K, V, rmask);

        const uint32_t c4  = lane * 4u;
        const uint32_t id0 = nb * 128u + c4;
        const float4   sv  = ld_f16x4(svh + nb * 128u + c4);
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t m = wave + 8u * h;
            if (((rmask >> m) & 1u) != 0u) { // wave-uniform
                const float4 p  = *reinterpret_cast<const float4*>(&sm[m][c4]);
                const float4 hh = had128_sg(p, lane);
                const float  ev[4] = {hh.x * sv.x, hh.y * sv.y, hh.z * sv.z, hh.w * sv.w};
                const float  seed  = __uint_as_float(ws.seed_bits[m]);
                const float4 u4    = hs_load_u4(ws.u_buf, ws.u16, static_cast<uint64_t>(m) * Vp + id0);
                const float  uu[4] = {u4.x, u4.y, u4.z, u4.w};
                uint32_t     tb    = kHsNanBits;
                uint32_t     ti    = kHsNoId;
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    // Candidate membership == the filter predicate (`cand_ids` holds exactly these ids of row m).
                    if (!(uu[e] < seed)) hs_argmax_merge(tb, ti, __float_as_uint(ev[e]), id0 + e);
                }
                hs_wave_argmax(tb, ti); // every lane now holds this block's candidate argmax (or the canonical "none")
                if (h == 0u) {
                    hs_argmax_merge(bb_lo, bi_lo, tb, ti);
                } else {
                    hs_argmax_merge(bb_hi, bi_hi, tb, ti);
                }
            }
        }
    }
    // Every grid block writes every row slot (< mc), so `p2` never reads stale partials.
    if (lane == 0u) {
        if (wave < mc) {
            ws.dd_bits[wave * kHsDdGridMax + blockIdx.x] = bb_lo;
            ws.dd_uid[wave * kHsDdGridMax + blockIdx.x]  = bi_lo;
        }
        if (wave + 8u < mc) {
            ws.dd_bits[(wave + 8u) * kHsDdGridMax + blockIdx.x] = bb_hi;
            ws.dd_uid[(wave + 8u) * kHsDdGridMax + blockIdx.x]  = bi_hi;
        }
    }
}

// [P15-W3] OPT twin of `k_exl3_hs_rescore_dedup_p1_x` (`MAGNETO_EXL3_HS_OPT`, default 0, "1" opts in):
//   * Task prefetch: thread 0 pops the NEXT task (queue atomic + task-word load) right after the current task is
//     published, and stores it into the other LDS slot only after the current task's block dot, so the two dependent
//     global round trips overlap the trellis decode instead of stalling the whole block at the top of every task. The
//     top-of-loop barrier still publishes the slot AND orders this task's `sm` reads before the next task's writes.
//     Slot reuse is safe: slot s ^ 1 was last read right after the previous barrier, and is written after the current one.
//   * `NR` = 8 when the chunk has mc <= 8 rows: half the per-row accumulators (16 fewer VGPRs) and half the `sm` LDS.
// Every popped task is processed by the block that popped it (none lost; the final pop of each block returns the
// "drained" word). The per-(row, block) partial argmax is order-independent (total order of `ink_argmax_better`), and
// the queue is consumed in a timing-dependent order already, so the outputs are bit-identical to the legacy kernel.
template <uint32_t KB, bool kMul24, uint32_t NR>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_rescore_dedup_p1_x_pf(const __half* __restrict__ x_rot,
                                     const uint32_t* __restrict__ trellis,
                                     const __half* __restrict__ svh,
                                     const HsDedupXArgs ws) {
    static_assert(NR == 8u || NR == kHsRows, "NR in {8, 16}");
    const uint32_t K  = ws.K;
    const uint32_t V  = ws.V;
    const uint32_t Vp = ws.Vp;
    const uint32_t mc = ws.mc;
    __shared__ __attribute__((aligned(16))) float sm[NR][128];
    __shared__ uint32_t s_task[2];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Wave w merges rows w (and w + 8 when NR == 16); the running exact argmax lives in registers (lane-uniform).
    uint32_t bb_lo = kHsNanBits, bi_lo = kHsNoId;
    uint32_t bb_hi = kHsNanBits, bi_hi = kHsNoId;
    const uint32_t n_tasks = ws.dd_cur[1];
    if (tid == 0u) {
        const uint32_t t = atomicAdd(ws.dd_cur, 1u);
        s_task[0]        = (t < n_tasks) ? ws.dd_tasks[t] : kHsNoId;
    }
    uint32_t slot = 0u;
    for (;;) {
        lds_barrier();  // publishes s_task[slot]; orders the previous task's `sm` reads before this task's writes
        const uint32_t task = s_task[slot];
        if (task == kHsNoId) break;  // block-uniform: queue drained

        uint32_t nxt = kHsNoId;  // thread 0 only: next task word (consumed after the block dot)
        if (tid == 0u) {
            const uint32_t t = atomicAdd(ws.dd_cur, 1u);
            nxt              = (t < n_tasks) ? ws.dd_tasks[t] : kHsNoId;
        }

        const uint32_t nb    = task & 0xFFFFu;
        const uint32_t rmask = task >> 16;
        hs_exact_dot_rows<KB, kMul24, NR>(x_rot, trellis, sm, nb, K, V, rmask);

        const uint32_t c4  = lane * 4u;
        const uint32_t id0 = nb * 128u + c4;
        const float4   sv  = ld_f16x4(svh + nb * 128u + c4);
#pragma unroll
        for (uint32_t h = 0u; h < NR / 8u; ++h) {
            const uint32_t m = wave + 8u * h;
            if (((rmask >> m) & 1u) != 0u) { // wave-uniform
                const float4 p  = *reinterpret_cast<const float4*>(&sm[m][c4]);
                const float4 hh = had128_sg(p, lane);
                const float  ev[4] = {hh.x * sv.x, hh.y * sv.y, hh.z * sv.z, hh.w * sv.w};
                const float  seed  = __uint_as_float(ws.seed_bits[m]);
                const float4 u4    = hs_load_u4(ws.u_buf, ws.u16, static_cast<uint64_t>(m) * Vp + id0);
                const float  uu[4] = {u4.x, u4.y, u4.z, u4.w};
                uint32_t     tb    = kHsNanBits;
                uint32_t     ti    = kHsNoId;
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    if (!(uu[e] < seed)) hs_argmax_merge(tb, ti, __float_as_uint(ev[e]), id0 + e);
                }
                hs_wave_argmax(tb, ti);
                if (h == 0u) {
                    hs_argmax_merge(bb_lo, bi_lo, tb, ti);
                } else {
                    hs_argmax_merge(bb_hi, bi_hi, tb, ti);
                }
            }
        }
        if (tid == 0u) s_task[slot ^ 1u] = nxt;  // published by the next top-of-loop barrier
        slot ^= 1u;
    }
    if (lane == 0u) {
        if (wave < mc) {
            ws.dd_bits[wave * kHsDdGridMax + blockIdx.x] = bb_lo;
            ws.dd_uid[wave * kHsDdGridMax + blockIdx.x]  = bi_lo;
        }
        if (wave + 8u < mc) {  // never true for NR == 8 (mc <= 8): bb_hi / bi_hi stay "none" there
            ws.dd_bits[(wave + 8u) * kHsDdGridMax + blockIdx.x] = bb_hi;
            ws.dd_uid[(wave + 8u) * kHsDdGridMax + blockIdx.x]  = bi_hi;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// [P28] Single-pass exact rescore (`MAGNETO_EXL3_HS_MALL_P28`, default on; only when the dedup rescore is active): ONE launch replaces
// `k_exl3_hs_rescore_compact[_x]` -> `k_exl3_hs_rescore_dedup_p1[_x[_pf]]` -> `k_exl3_hs_rescore_dedup_p2`.
//   * Work split: grid block b statically owns the 128-column blocks nb = b, b + gridDim.x, ... (block-uniform loop). Its row mask is
//     read straight from the filters' `dd_bflag` bytes (the [P14-W3b] complete predicate block set, also past `kHsCandCap`) of the
//     non-fallback rows -- the same per-(row, block) set the compaction kernels queue, so no compaction, task queue or atomic cursor is
//     needed. Per-block worst case = ceil(V / 128 / grid) block dots, equal to the queue's worst case with every block flagged.
//   * Per flagged nb: `hs_exact_dot_rows` decodes each trellis tile once for every row of the mask (per row exactly `hs_exact_dot`'s op
//     sequence), then wave w merges rows w and w + 8 over the lanes whose token passes the UNCHANGED predicate `!(u_buf[m][id] < seed)`
//     (`hs_load_u4` reads the active width) -- verbatim `k_exl3_hs_rescore_dedup_p1_x`.
//   * Reduction in the same launch: every block stores its per-row partials (all rows < mc, "none" when idle), release-fences at agent
//     scope (write-back only), and draws a ticket (`dd_cur[kHsP28TicketWord]`, relaxed agent-scope fetch-add; NO acquire fence, so no
//     `global_inv`). The last arriver resets the ticket, reads every partial through agent-scope atomic loads (L2, never a stale L0 line),
//     merges the seed exactly like `k_exl3_hs_rescore_dedup_p2` and writes `(id, value bits)` of every non-fallback row, plus the
//     per-row distinct-block count `dd_cnt` (accumulated in the self-resetting `dd_cur[kHsP28CntWord + m]` scratch).
// 0-bit-diff: the evaluated (row, block) set and each value are those of the dedup chain; `ink_argmax_better` is a strict total order,
// so neither the static split nor the reduction grouping can change the result.
struct HsP28Args {
    const uint32_t* need_fb;   // [16]
    const uint32_t* late_fb;   // [16]
    const uint8_t*  dd_bflag;  // [16][kHsDdLdsBlks]
    const uint32_t* seed_bits; // [16] LOCAL seed: final argmax fallback merge only
    const uint32_t* seed_uid;  // [16]
    // [P29-W2] [16] candidate-membership threshold (`seed_lo` / `seed_hi`): `seed_bits`, or `filter_seed_bits` when the cross-rank
    // exchange is active (identical to the filters' threshold).
    const uint32_t* filter_seed_bits;
    const float*    u_buf;     // F32 or FP16 view (`u16`)
    uint32_t*       dd_cur;    // [kHsP28TicketWord] ticket, [kHsP28CntWord + m] distinct-block scratch (both self-resetting)
    uint32_t*       dd_cnt;    // [16] `uniq_blks` stats
    uint32_t*       dd_bits;   // [16][kHsDdGridMax] partial argmax value bits
    uint32_t*       dd_uid;    // [16][kHsDdGridMax] partial argmax ids
    int32_t*        out_ids;   // chunk outputs (+ m0)
    uint32_t*       out_vals;
    uint32_t        mc;
    uint32_t        K;
    uint32_t        V;
    uint32_t        Vp;
    uint32_t        u16;
};

template <uint32_t KB, bool kMul24, uint32_t NR>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_rescore_p28(const __half* __restrict__ x_rot,
                           const uint32_t* __restrict__ trellis,
                           const __half* __restrict__ svh,
                           const HsP28Args a) {
    static_assert(NR == 8u || NR == kHsRows, "NR in {8, 16}");
    __shared__ __attribute__((aligned(16))) float sm[NR][128];
    __shared__ uint32_t s_last;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K    = a.K;
    const uint32_t V    = a.V;
    const uint32_t Vp   = a.Vp;
    const uint32_t mc   = a.mc;
    const uint32_t nb_v = V >> 7;
    const uint32_t nblk = (nb_v < kHsDdLdsBlks) ? nb_v : kHsDdLdsBlks;  // host only launches this for V / 128 <= cap

    // Rows that take part (block-uniform): m < mc and not routed to the exact full-vocabulary fallback.
    uint32_t vmask = 0u;
    for (uint32_t m = 0u; m < mc; ++m) {
        if ((a.need_fb[m] | a.late_fb[m]) == 0u) vmask |= (1u << m);
    }
    // Wave w merges rows w (lo) and w + 8 (hi); their seeds and running exact argmax live in registers (wave-uniform).
    const uint32_t m_lo    = wave;
    const uint32_t m_hi    = wave + 8u;
    const float    seed_lo = (((vmask >> m_lo) & 1u) != 0u) ? __uint_as_float(a.filter_seed_bits[m_lo]) : 0.0f;
    const float    seed_hi = (NR > 8u && ((vmask >> m_hi) & 1u) != 0u) ? __uint_as_float(a.filter_seed_bits[m_hi]) : 0.0f;
    uint32_t       bb_lo = kHsNanBits, bi_lo = kHsNoId, cnt_lo = 0u;
    uint32_t       bb_hi = kHsNanBits, bi_hi = kHsNoId, cnt_hi = 0u;

    for (uint32_t nb = blockIdx.x; nb < nblk; nb += gridDim.x) {  // block-uniform trip count
        uint32_t rmask = 0u;
        for (uint32_t m = 0u; m < mc; ++m) {  // block-uniform (same bytes read by every thread)
            if (((vmask >> m) & 1u) != 0u && a.dd_bflag[static_cast<uint64_t>(m) * kHsDdLdsBlks + nb] != 0u) rmask |= (1u << m);
        }
        if (rmask == 0u) continue;  // block-uniform

        hs_exact_dot_rows<KB, kMul24, NR>(x_rot, trellis, sm, nb, K, V, rmask);  // ends with an LDS-only barrier

        const uint32_t c4  = lane * 4u;
        const uint32_t id0 = nb * 128u + c4;
        const float4   sv  = ld_f16x4(svh + nb * 128u + c4);
#pragma unroll
        for (uint32_t h = 0u; h < NR / 8u; ++h) {
            const uint32_t m = wave + 8u * h;
            if (((rmask >> m) & 1u) != 0u) {  // wave-uniform
                const float4 p     = *reinterpret_cast<const float4*>(&sm[m][c4]);
                const float4 hh    = had128_sg(p, lane);
                const float  ev[4] = {hh.x * sv.x, hh.y * sv.y, hh.z * sv.z, hh.w * sv.w};
                const float  seed  = (h == 0u) ? seed_lo : seed_hi;
                const float4 u4    = hs_load_u4(a.u_buf, a.u16, static_cast<uint64_t>(m) * Vp + id0);
                const float  uu[4] = {u4.x, u4.y, u4.z, u4.w};
                uint32_t     tb    = kHsNanBits;
                uint32_t     ti    = kHsNoId;
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    // Candidate membership == the filter predicate (`cand_ids` holds exactly these ids of row m).
                    if (!(uu[e] < seed)) hs_argmax_merge(tb, ti, __float_as_uint(ev[e]), id0 + e);
                }
                hs_wave_argmax(tb, ti);  // every lane now holds this block's candidate argmax (or the canonical "none")
                if (h == 0u) {
                    hs_argmax_merge(bb_lo, bi_lo, tb, ti);
                    ++cnt_lo;
                } else {
                    hs_argmax_merge(bb_hi, bi_hi, tb, ti);
                    ++cnt_hi;
                }
            }
        }
        lds_barrier();  // every wave's `sm` reads of this nb complete before the next nb's dot overwrites `sm`
    }

    // Per-row partials: every grid block writes every row slot < mc ("none" when it evaluated nothing), so the reduction below never
    // reads a stale partial. Distinct-block counts go to the self-resetting scratch words (agent-scope atomics, L2).
    if (lane == 0u) {
        if (m_lo < mc) {
            a.dd_bits[m_lo * kHsDdGridMax + blockIdx.x] = bb_lo;
            a.dd_uid[m_lo * kHsDdGridMax + blockIdx.x]  = bi_lo;
            if (cnt_lo != 0u) {
                (void)__hip_atomic_fetch_add(a.dd_cur + kHsP28CntWord + m_lo, cnt_lo, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if (m_hi < mc) {  // never true for NR == 8 (mc <= 8): the hi accumulators stay "none" / 0 there
            a.dd_bits[m_hi * kHsDdGridMax + blockIdx.x] = bb_hi;
            a.dd_uid[m_hi * kHsDdGridMax + blockIdx.x]  = bi_hi;
            if (cnt_hi != 0u) {
                (void)__hip_atomic_fetch_add(a.dd_cur + kHsP28CntWord + m_hi, cnt_hi, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }

    // Zero-`global_inv` last-arriver ticket (the `w4_moe_fin_ticket` protocol of exl3_w4a8_wmma.hip).
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    if (tid == 0u) {
        uint32_t* const tk    = a.dd_cur + kHsP28TicketWord;
        const uint32_t  limit = gridDim.x;
        const uint32_t  v     = __hip_atomic_load(tk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (v >= limit) (void)atomicCAS(tk, v, 0u);  // sanitize a poisoned counter (never happens in a healthy run)
        const bool last = __hip_atomic_fetch_add(tk, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == (limit - 1u);
        if (last) __hip_atomic_store(tk, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        s_last = last ? 1u : 0u;
    }
    lds_barrier();
    if (s_last == 0u) return;  // block-uniform

    // Last arriver: `k_exl3_hs_rescore_dedup_p2`'s per-row reduction (+ seed merge) for rows w and w + 8 of wave w.
#pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t m = wave + 8u * h;
        if (m < mc) {  // wave-uniform
            if (((vmask >> m) & 1u) != 0u) {
                uint32_t bb = kHsNanBits;
                uint32_t bi = kHsNoId;
                for (uint32_t b = lane; b < gridDim.x; b += 32u) {
                    const uint32_t ob = __hip_atomic_load(a.dd_bits + m * kHsDdGridMax + b, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    const uint32_t ou = __hip_atomic_load(a.dd_uid + m * kHsDdGridMax + b, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    hs_argmax_merge(bb, bi, ob, ou);
                }
                hs_wave_argmax(bb, bi);
                if (lane == 0u) {
                    hs_argmax_merge(bb, bi, a.seed_bits[m], a.seed_uid[m]);
                    a.out_ids[m]  = (bi == kHsNoId) ? 0 : static_cast<int32_t>(bi);
                    a.out_vals[m] = (bi == kHsNoId) ? kHsNanBits : bb;
                }
            }
            if (lane == 0u) {  // `uniq_blks` (0 for fallback rows, like the compaction kernels), scratch reset for the next launch
                uint32_t* const cw = a.dd_cur + kHsP28CntWord + m;
                a.dd_cnt[m]        = __hip_atomic_load(cw, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(cw, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// [P28] Device instance of `exl3_hs_f16_ceil_bits` for `exl3_hs_f16_ceil_for_test`.
__global__ __launch_bounds__(256)
void k_exl3_hs_f16_ceil_test(const uint32_t* __restrict__ in, uint16_t* __restrict__ out, uint32_t n) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < n; i += gridDim.x * 256u) out[i] = exl3_hs_f16_ceil_bits(in[i]);
}

__global__ __launch_bounds__(32, 1)
void k_exl3_hs_force_fallback(HsWs ws, uint32_t M) {
    const uint32_t t = threadIdx.x;
    if (t < M) {
        ws.need_fb[t] = 1u;
        ws.late_fb[t] = 0u;
    }
}

template <uint32_t KB, bool kMul24>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_fallback_p1(const __half* __restrict__ x_rot,
                           const uint32_t* __restrict__ trellis,
                           const __half* __restrict__ svh,
                           HsWs ws,
                           uint32_t V,
                           uint32_t K,
                           uint32_t m_off) {
    // Early exit for every row that was rescored normally (`need_fb == 0 && late_fb == 0`): the launch is part of the
    // fixed graph, but a no-op block costs one flag load. A row only pays the full `V / 128` block scan (~200+ us at
    // V = 248K, one row on `fb_blks` blocks) when it is a REAL fallback (non-finite activations / seed, or a candidate
    // list above `kHsCandCap`).
    const uint32_t m = blockIdx.y;
    if ((ws.need_fb[m] | ws.late_fb[m]) == 0u) return;
    __shared__ __attribute__((aligned(16))) float sm[128];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t nnb  = V >> 7;
    uint32_t       bb   = kHsNanBits;
    uint32_t       bi   = kHsNoId;
    for (uint32_t nb = blockIdx.x; nb < nnb; nb += gridDim.x) {
        hs_exact_dot<KB, kMul24>(x_rot + static_cast<uint64_t>(m + m_off) * K, trellis, svh, sm, nb, K, V);
        if (tid < 32u) {
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t c = k * 32u + lane;
                hs_argmax_merge(bb, bi, __float_as_uint(sm[c]), nb * 128u + c);
            }
        }
        lds_barrier();
    }
    if (tid < 32u) {
        hs_wave_argmax(bb, bi);
        if (tid == 0u) {
            ws.fb_bits[m * kHsFbBlocks + blockIdx.x] = bb;
            ws.fb_uid[m * kHsFbBlocks + blockIdx.x]  = bi;
        }
    }
}

__global__ __launch_bounds__(128, 2)
void k_exl3_hs_fallback_p2(HsWs ws,
                           int32_t* __restrict__ out_ids,
                           uint32_t* __restrict__ out_vals_u32,
                           uint32_t fb_blks) {
    const uint32_t m = blockIdx.x;
    if ((ws.need_fb[m] | ws.late_fb[m]) == 0u) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint32_t s_b[4];
    __shared__ uint32_t s_i[4];

    uint32_t bb = kHsNanBits;
    uint32_t bi = kHsNoId;
    if (tid < fb_blks) {
        bb = ws.fb_bits[m * kHsFbBlocks + tid];
        bi = ws.fb_uid[m * kHsFbBlocks + tid];
    }
    hs_wave_argmax(bb, bi);
    if (lane == 0u) {
        s_b[wave] = bb;
        s_i[wave] = bi;
    }
    lds_barrier();
    if (tid == 0u) {
        uint32_t fb = s_b[0];
        uint32_t fi = s_i[0];
#pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) hs_argmax_merge(fb, fi, s_b[w], s_i[w]);
        out_ids[m]      = (fi == kHsNoId) ? 0 : static_cast<int32_t>(fi);
        out_vals_u32[m] = (fi == kHsNoId) ? kHsNanBits : fb;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Fast 4-bit IU8 WMMA Top-16 for DFlash2 (top-240 approximate -> sort top-64 [2-bit: rescore all 240, no sort] -> exact EXL3 rescore -> top-16)
// ---------------------------------------------------------------------------------------------------------------
// LEGACY (`MAGNETO_EXL3_HS_WMMA_DIRECT=0`) LDS-transpose twin of the [P14-W3] direct-register `k_exl3_hs_top16_wmma`.
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_top16_wmma_lds(const HsScreenArgs args) {
    __shared__ uint4    s_q[8][16][4];
    __shared__ uint16_t s_gs[8][16][4];
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16];
    __shared__ __attribute__((aligned(16))) float s_scal[2][16];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t V      = args.V;
    const uint32_t G      = args.G;
    const uint32_t Mact   = args.Mact;

    for (uint32_t i = tid; i < (kHsGMax / 4u) * 16u; i += 256u) {
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsumT[g][m] = (m < Mact && g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    if (tid < 32u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();

    const uint4*    qv    = reinterpret_cast<const uint4*>(args.q4);
    const uint16_t* g16   = args.gs16;
    const bool      a_ok  = l_idx < Mact;
    const uint4*    a_row = reinterpret_cast<const uint4*>(
        args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * kExl3HsMaxK);
    const uint32_t nch  = G >> 2;
    const uint32_t tstr = gridDim.x * 128u;
    const uint32_t ld_r = lane >> 2;
    const uint32_t ld_g = lane & 3u;
    const uint32_t qsw  = (l_idx >> 1) & 3u;

    auto load_chunk = [&](HsWmmaPrefetch& p, uint32_t rt, uint32_t c) {
#pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t rr  = rt + it * 8u + ld_r;
            const bool     ok  = rr < V;
            const uint64_t idx = static_cast<uint64_t>(ok ? rr : 0u) * G + c * 4u + ld_g;
            p.q[it]  = ok ? qv[idx] : make_uint4(0u, 0u, 0u, 0u);
            p.gs[it] = ok ? static_cast<uint32_t>(g16[idx]) : 0u;
        }
#pragma unroll
        for (uint32_t gq = 0u; gq < 4u; ++gq) {
            p.a[gq] = a_ok ? a_row[(c * 4u + gq) * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    uint32_t r0 = (blockIdx.x * 8u + wave) * 16u;
    HsWmmaPrefetch pf{};
    if (r0 < V) load_chunk(pf, r0, 0u);

    constexpr uint32_t kM = 0x0F0F0F0Fu;
    for (; r0 < V; r0 += tstr) {
        const uint32_t r    = r0 + l_idx;
        const bool     r_ok = r < V;
        const float    sr   = r_ok ? args.s_row[r] : 0.0f;

        float acc[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

        for (uint32_t c = 0u; c < nch; ++c) {
#pragma unroll
            for (uint32_t it = 0u; it < 2u; ++it) {
                const uint32_t rw = it * 8u + ld_r;
                s_q[wave][rw][ld_g ^ ((rw >> 1) & 3u)] = pf.q[it];
                s_gs[wave][rw][ld_g]                   = static_cast<uint16_t>(pf.gs[it]);
            }
            wave_lds_fence();
            const uint4 av[4] = {pf.a[0], pf.a[1], pf.a[2], pf.a[3]};

            {
                const bool     more = (c + 1u) < nch;
                const uint32_t nr0  = more ? r0 : (r0 + tstr);
                const uint32_t nc   = more ? (c + 1u) : 0u;
                if (nr0 < V) load_chunk(pf, nr0, nc);
            }

#pragma unroll
            for (uint32_t gl = 0u; gl < 4u; ++gl) {
                const uint32_t g  = c * 4u + gl;
                const uint4    w  = s_q[wave][l_idx][gl ^ qsw];
                const uint32_t gs = static_cast<uint32_t>(s_gs[wave][l_idx][gl]);
                const uint32_t w0 = k_half ? w.z : w.x;
                const uint32_t w1 = k_half ? w.w : w.y;
                v8i32 sd = {0, 0, 0, 0, 0, 0, 0, 0};
                sd = wmma_i32_iu8(make_uint2(av[gl].x, av[gl].y), make_uint2(w0 & kM, (w0 >> 4) & kM), sd);
                sd = wmma_i32_iu8(make_uint2(av[gl].z, av[gl].w), make_uint2(w1 & kM, (w1 >> 4) & kM), sd);

                const float4 gA = *reinterpret_cast<const float4*>(&s_gsumT[g][k_half * 8u]);
                const float4 gB = *reinterpret_cast<const float4*>(&s_gsumT[g][k_half * 8u + 4u]);
                const float  gsum[8] = {gA.x, gA.y, gA.z, gA.w, gB.x, gB.y, gB.z, gB.w};
                const float  lo_f = static_cast<float>(gs & 0xFFu);
                const float  sp_f = static_cast<float>(gs >> 8);
                const float  spk  = sp_f * kHsInv15;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) acc[j] += (lo_f * gsum[j] + spk * static_cast<float>(sd[j]));
            }
        }

        const float4 c0 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u]);
        const float4 c1 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u + 4u]);
        const float4 d0 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u]);
        const float4 d1 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u + 4u]);
        const float  scm[8]   = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const float  sum_m[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t m = k_half * 8u + j;
            if (m < Mact && r_ok) {
                const float D   = acc[j] - 127.5f * sum_m[j];
                const float val = ((scm[j] * kHsU8ToNorm) * sr) * D;
                args.u_buf[static_cast<uint64_t>(m) * args.Vp + r] = ink_isfinite(val) ? val : -__builtin_inff();
            }
        }
    }
}

// [P14-W3] Direct-register DFlash2 4-bit top-16 screen (default): the `k_exl3_hs_screen_wmma` main loop (no LDS staging,
// no barrier in the loop, 2-deep prefetch) + the unchanged approximate-score epilogue -> bit-identical `u_buf` vs
// `k_exl3_hs_top16_wmma_lds`.
template <uint32_t JM>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_top16_wmma(const HsScreenArgs args) {
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16];
    __shared__ __attribute__((aligned(16))) float s_scal[2][16];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t V      = args.V;
    const uint32_t G      = args.G;
    const uint32_t Mact   = args.Mact;

    for (uint32_t i = tid; i < (kHsGMax / 4u) * 16u; i += 256u) {
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsumT[g][m] = (m < Mact && g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    if (tid < 32u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();  // prologue only

    const uint2* qv    = reinterpret_cast<const uint2*>(args.q4);
    const uint2* gv    = reinterpret_cast<const uint2*>(args.gs16);
    const bool   a_ok  = l_idx < Mact;
    const uint4* a_row = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * kExl3HsMaxK);
    const uint32_t nch  = G >> 2;
    const uint32_t tstr = gridDim.x * 128u;

    uint32_t     r0    = (blockIdx.x * 8u + wave) * 16u;
    uint32_t     ld_r0 = r0;
    uint32_t     ld_c  = 0u;
    HsWmmaDirect p0{}, p1{};
    if (ld_r0 < V) hs_wmma_direct_load(p0, qv, gv, a_row, a_ok, V, G, ld_r0, ld_c, l_idx, k_half);
    if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }
    if (ld_r0 < V) hs_wmma_direct_load(p1, qv, gv, a_row, a_ok, V, G, ld_r0, ld_c, l_idx, k_half);
    if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }

    for (; r0 < V; r0 += tstr) {
        const uint32_t r    = r0 + l_idx;
        const bool     r_ok = r < V;
        const float    sr   = r_ok ? args.s_row[r] : 0.0f;

        float acc[8];
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) acc[j] = 0.0f;

        for (uint32_t c = 0u; c < nch; ++c) {
            const HsWmmaDirect cur = p0;
            p0 = p1;
            if (ld_r0 < V) hs_wmma_direct_load(p1, qv, gv, a_row, a_ok, V, G, ld_r0, ld_c, l_idx, k_half);
            if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }
            hs_wmma_direct_chunk<JM>(acc, cur, &s_gsumT[0][0], c, k_half);
        }

        const float4 c0 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u]);
        const float4 c1 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u + 4u]);
        const float4 d0 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u]);
        const float4 d1 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u + 4u]);
        const float  scm[8]   = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const float  sum_m[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) {
            const uint32_t m = k_half * 8u + j;
            if (m < Mact && r_ok) {
                const float D   = acc[j] - 127.5f * sum_m[j];
                const float val = ((scm[j] * kHsU8ToNorm) * sr) * D;
                args.u_buf[static_cast<uint64_t>(m) * args.Vp + r] = ink_isfinite(val) ? val : -__builtin_inff();
            }
        }
    }
}

// [P16-W10] 4-bit top-16 twin of `k_exl3_hs_screen_wmma_w10` (`MAGNETO_EXL3_HS_SCREEN_W10`, `Mact <= 8`): the int8 activations
// are staged ONCE per block in LDS (`s_a[g][k_half][row m < 8]`, rows >= Mact zero-filled), the weights use V2's uint4 loads +
// `hs_opt_unpack` + `hs_w10_chunk` with a 3-deep `HsV2Stage` ring (3 chunks of `q4` + `gs16` in flight, across tile
// boundaries), and `s_row` is fetched at the top of the tile. The approximate-score epilogue is `k_exl3_hs_top16_wmma`'s,
// op for op -> bit-identical `u_buf`. LDS: 16 KiB `s_a` + 4 KiB `s_gsumT` + 128 B `s_scal` = 20.125 KiB (<= 32 KiB for
// `__launch_bounds__(256, 2)`). Lanes 16..31 (`k_half == 1`) own rows m = 8 + j >= 8 >= Mact whose scores are never stored,
// but they still execute `hs_opt_unpack` / `wmma_i32_iu8` (wave32 cross-lane ops) with zero activations.
template <uint32_t JM>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_top16_wmma_w10(const HsScreenArgs args) {
    __shared__ __attribute__((aligned(16))) uint4 s_a[kHsGMax / 4u][2][8];  // [group][k_half][row m < 8]
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16];
    __shared__ __attribute__((aligned(16))) float s_scal[2][16];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t V      = args.V;
    const uint32_t G      = args.G;
    const uint32_t Mact   = args.Mact;  // <= 8 (host gate)

    for (uint32_t i = tid; i < (kHsGMax / 4u) * 16u; i += 256u) {
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsumT[g][m] = (m < Mact && g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    if (tid < 32u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    // Activation panel: row m, uint4 v (= group v / 2, half v & 1). Coalesced 16 B loads along a row; rows >= Mact -> 0.
    const uint32_t nv = G * 2u;
    for (uint32_t m = 0u; m < 8u; ++m) {  // block-uniform trip count
        const uint4* const src = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(m) * kExl3HsMaxK);
        for (uint32_t v = tid; v < nv; v += 256u) {
            s_a[v >> 1][v & 1u][m] = (m < Mact) ? src[v] : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    lds_barrier();  // prologue only: the main loop below has no barrier and no LDS writes

    const uint4*   qv4   = reinterpret_cast<const uint4*>(args.q4);
    const uint2*   gv    = reinterpret_cast<const uint2*>(args.gs16);
    const bool     a_ok  = l_idx < 8u && l_idx < Mact;
    const uint4*   a_ln  = &s_a[0][0][0] + (k_half * 8u + (l_idx & 7u));  // + g * 16 = s_a[g][k_half][l_idx & 7]
    const uint32_t nch   = G >> 2;
    const uint32_t tstr  = gridDim.x * 128u;

    uint32_t   r0    = (blockIdx.x * 8u + wave) * 16u;
    uint32_t   ld_r0 = r0;  // load cursor: (row tile, chunk) of the next weight stage to fetch
    uint32_t   ld_c  = 0u;
    HsV2Stage  p0{}, p1{}, p2{};  // 3-deep WEIGHT prefetch ring
    if (ld_r0 < V) hs_v2_load(p0, qv4, gv, V, G, ld_r0, ld_c, l_idx, k_half);
    if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }
    if (ld_r0 < V) hs_v2_load(p1, qv4, gv, V, G, ld_r0, ld_c, l_idx, k_half);
    if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }
    if (ld_r0 < V) hs_v2_load(p2, qv4, gv, V, G, ld_r0, ld_c, l_idx, k_half);
    if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }

    for (; r0 < V; r0 += tstr) {
        const uint32_t r    = r0 + l_idx;
        const bool     r_ok = r < V;
        const float    sr   = r_ok ? args.s_row[r] : 0.0f;

        float acc[8];
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) acc[j] = 0.0f;

        for (uint32_t c = 0u; c < nch; ++c) {
            const HsV2Stage cur = p0;
            p0 = p1;
            p1 = p2;
            if (ld_r0 < V) hs_v2_load(p2, qv4, gv, V, G, ld_r0, ld_c, l_idx, k_half);
            if (++ld_c == nch) { ld_c = 0u; ld_r0 += tstr; }
            uint2 q[4];
            hs_opt_unpack(q, cur.q, k_half);
            hs_w10_chunk<JM>(acc, q, cur.gs, a_ln, a_ok, &s_gsumT[0][0], c, k_half);
        }

        const float4 c0 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u]);
        const float4 c1 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u + 4u]);
        const float4 d0 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u]);
        const float4 d1 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u + 4u]);
        const float  scm[8]   = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const float  sum_m[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) {
            const uint32_t m = k_half * 8u + j;
            if (m < Mact && r_ok) {
                const float D   = acc[j] - 127.5f * sum_m[j];
                const float val = ((scm[j] * kHsU8ToNorm) * sr) * D;
                args.u_buf[static_cast<uint64_t>(m) * args.Vp + r] = ink_isfinite(val) ? val : -__builtin_inff();
            }
        }
    }
}

// [P15-W3] OPT DFlash2 4-bit top-16 screen (`MAGNETO_EXL3_HS_OPT`, default 0, "1" opts in): the `k_exl3_hs_screen_wmma_opt` main
// loop (uint4 half-wave-exchange loads, 2 tiles per iteration sharing the activation fetch, double-buffered stage,
// JM row trimming) + the unchanged approximate-score epilogue -> bit-identical `u_buf` vs `k_exl3_hs_top16_wmma`.
template <uint32_t JM>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_top16_wmma_opt(const HsScreenArgs args) {
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16];
    __shared__ __attribute__((aligned(16))) float s_scal[2][16];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t V      = args.V;
    const uint32_t G      = args.G;
    const uint32_t Mact   = args.Mact;
    const uint64_t Vp     = args.Vp;

    for (uint32_t i = tid; i < (kHsGMax / 4u) * 16u; i += 256u) {
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsumT[g][m] = (m < Mact && g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    if (tid < 32u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();  // prologue only

    // Per-tile approximate-score epilogue: the exact op sequence of `k_exl3_hs_top16_wmma`.
    auto epilogue = [&](const float (&acc)[8], uint32_t rt) {
        const uint32_t r    = rt + l_idx;
        const bool     r_ok = r < V;
        const float    sr   = r_ok ? args.s_row[r] : 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < JM; ++j) {
            const uint32_t m = k_half * 8u + j;
            if (m < Mact && r_ok) {
                const float D   = acc[j] - 127.5f * s_scal[1][m];
                const float val = ((s_scal[0][m] * kHsU8ToNorm) * sr) * D;
                args.u_buf[static_cast<uint64_t>(m) * Vp + r] = ink_isfinite(val) ? val : -__builtin_inff();
            }
        }
    };

    const uint4*   qv4   = reinterpret_cast<const uint4*>(args.q4);
    const uint2*   gv    = reinterpret_cast<const uint2*>(args.gs16);
    const bool     a_ok  = l_idx < Mact;
    const uint4*   a_row = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * kExl3HsMaxK);
    const uint32_t nch   = G >> 2;
    const uint32_t tstr  = gridDim.x * 128u;
    const uint32_t pstr  = 2u * tstr;

    uint32_t   r0    = (blockIdx.x * 8u + wave) * 16u;
    uint32_t   ld_r0 = r0;
    uint32_t   ld_c  = 0u;
    HsOptStage nxt{};
    if (ld_r0 < V) hs_opt_load(nxt, qv4, gv, V, G, ld_r0, tstr, ld_c, l_idx, k_half);
    if (++ld_c == nch) { ld_c = 0u; ld_r0 += pstr; }

    for (; r0 < V; r0 += pstr) {
        const bool two = (r0 + tstr) < V;
        float      acc0[8], acc1[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc0[j] = 0.0f;
            acc1[j] = 0.0f;
        }
        for (uint32_t c = 0u; c < nch; ++c) {
            const HsOptStage cur = nxt;
            if (ld_r0 < V) hs_opt_load(nxt, qv4, gv, V, G, ld_r0, tstr, ld_c, l_idx, k_half);
            if (++ld_c == nch) { ld_c = 0u; ld_r0 += pstr; }
            uint4 av[4];
            hs_opt_load_a(av, a_row, a_ok, c, k_half);
            uint2 q[4];
            hs_opt_unpack(q, cur.q[0], k_half);
            hs_opt_chunk<JM>(acc0, q, cur.gs[0], av, &s_gsumT[0][0], c, k_half);
            if (two) {
                hs_opt_unpack(q, cur.q[1], k_half);
                hs_opt_chunk<JM>(acc1, q, cur.gs[1], av, &s_gsumT[0][0], c, k_half);
            }
        }
        epilogue(acc0, r0);
        if (two) epilogue(acc1, r0 + tstr);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 2-bit (Plasm-inspired) IU8 WMMA variants. `q2` = 8 B per 32-weight group (see `hs2_group_sdot` layout):
// k_half 0 -> w2.x holds k=0..15, k_half 1 -> w2.y holds k=16..31; each 2-bit field is masked to 0..3 per byte.
// ---------------------------------------------------------------------------------------------------------------
struct HsWmma2Prefetch {
    uint2    q[2];
    uint32_t gs[2];
    uint4    a[4];
};

// [P13-W2] ONE decode for every 2-bit WMMA kernel (`k_exl3_hs_screen2_wmma<false>` bound screen, `<true>` DFlash2
// top-16 screen, legacy `_lds` twin): `sd[j] = sum_k a[j][k] * (2 q[k] - 3)` over one 32-column group (2 WMMAs,
// signed x signed int8, exact in i32). `wp` = the 16 q of this half-wave (k_half 0: k 0..15, 1: k 16..31).
__device__ __forceinline__ v8i32 hs2_wmma_group(const uint4& av, uint32_t wp) {
    v8i32 sd = {0, 0, 0, 0, 0, 0, 0, 0};
    sd = hs_wmma_i32_ss(make_uint2(av.x, av.y), make_uint2(hs2_b_signed<0u>(wp), hs2_b_signed<2u>(wp)), sd);
    sd = hs_wmma_i32_ss(make_uint2(av.z, av.w), make_uint2(hs2_b_signed<4u>(wp), hs2_b_signed<6u>(wp)), sd);
    return sd;
}

// LEGACY (Phase 10B, `MAGNETO_EXL3_HS_2BIT_MULTI=2`) multi-row (M = 2..16) exact-upper-bound screen over the 2-bit
// table. Mirrors `k_exl3_hs_screen_wmma`: `args.q4` = q2 table, `args.beta16` = beta2 table ([V, 8] FP16),
// `exl3_hs_upper_bound` + seeds unchanged. Per 128-column chunk it transposes q2 / gscale through wave-private LDS and
// folds the bias in FP32 per 32-column group; kept only as the A/B twin of the [12-3] 1-pass kernel below.
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_screen2_wmma_lds(const HsScreenArgs args) {
    __shared__ uint2    s_q2[8][16][5];
    __shared__ uint16_t s_gs[8][16][4];
    __shared__ __attribute__((aligned(16))) float s_segT[8][16];
    __shared__ __attribute__((aligned(16))) float s_scal[4][16];
    __shared__ uint32_t s_bb[8][16];
    __shared__ uint32_t s_bi[8][16];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t V      = args.V;
    const uint32_t G      = args.G;
    const uint32_t Mact   = args.Mact;

    if (tid < 128u) {
        const uint32_t s = tid >> 4;
        const uint32_t m = tid & 15u;
        s_segT[s][m] = (m < Mact) ? args.a_seg[m * 8u + s] : 0.0f;
    }
    if (tid < 64u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();

    float    bv[8];
    uint32_t bi[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        bv[j] = __uint_as_float(kHsNanBits);
        bi[j] = kHsNoId;
    }

    const uint2*    qv    = reinterpret_cast<const uint2*>(args.q4);
    const uint8_t*  g8    = reinterpret_cast<const uint8_t*>(args.gs16); // [P13-W2] u8 step codes [V][G]
    const bool      a_ok  = l_idx < Mact;
    const uint4*    a_row = reinterpret_cast<const uint4*>(
        args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * kExl3HsMaxK);
    const uint32_t nch  = G >> 2;
    const uint32_t tstr = gridDim.x * 128u;
    const uint32_t ld_r = lane >> 2;
    const uint32_t ld_g = lane & 3u;

    auto load_chunk = [&](HsWmma2Prefetch& p, uint32_t rt, uint32_t c) {
#pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t rr  = rt + it * 8u + ld_r;
            const bool     ok  = rr < V;
            const uint64_t idx = static_cast<uint64_t>(ok ? rr : 0u) * G + c * 4u + ld_g;
            p.q[it]  = ok ? qv[idx] : make_uint2(0u, 0u);
            p.gs[it] = ok ? static_cast<uint32_t>(g8[idx]) : 0u;
        }
#pragma unroll
        for (uint32_t gq = 0u; gq < 4u; ++gq) {
            p.a[gq] = a_ok ? a_row[(c * 4u + gq) * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    uint32_t        r0 = (blockIdx.x * 8u + wave) * 16u;
    HsWmma2Prefetch pf{};
    if (r0 < V) load_chunk(pf, r0, 0u);

    for (; r0 < V; r0 += tstr) {
        const uint32_t r    = r0 + l_idx;
        const bool     r_ok = r < V;
        const uint64_t rr   = r_ok ? static_cast<uint64_t>(r) : 0ULL;
        const uint4    b4   = r_ok ? *reinterpret_cast<const uint4*>(args.beta16 + rr * 8u) : make_uint4(0u, 0u, 0u, 0u);
        const float    sr   = r_ok ? args.s_row[r] : 0.0f;
        const float    wl2  = r_ok ? __half2float(__ushort_as_half(args.wl2[r])) : 0.0f;

        float acc[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

        for (uint32_t c = 0u; c < nch; ++c) {
#pragma unroll
            for (uint32_t it = 0u; it < 2u; ++it) {
                const uint32_t rw = it * 8u + ld_r;
                s_q2[wave][rw][ld_g] = pf.q[it];
                s_gs[wave][rw][ld_g] = static_cast<uint16_t>(pf.gs[it]);
            }
            wave_lds_fence();
            const uint4 av[4] = {pf.a[0], pf.a[1], pf.a[2], pf.a[3]};

            {
                const bool     more = (c + 1u) < nch;
                const uint32_t nr0  = more ? r0 : (r0 + tstr);
                const uint32_t nc   = more ? (c + 1u) : 0u;
                if (nr0 < V) load_chunk(pf, nr0, nc);
            }

#pragma unroll
            for (uint32_t gl = 0u; gl < 4u; ++gl) {
                const uint2    w2 = s_q2[wave][l_idx][gl];
                const uint32_t cd = static_cast<uint32_t>(s_gs[wave][l_idx][gl]);
                const v8i32    sd = hs2_wmma_group(av[gl], k_half ? w2.y : w2.x);
                const float    cs = static_cast<float>(cd) * kHsInv6;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) acc[j] += cs * static_cast<float>(sd[j]);
            }
        }

        const uint32_t bw[4] = {b4.x, b4.y, b4.z, b4.w};
        float pb[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) pb[j] = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t hb   = (s & 1u) ? (bw[s >> 1] >> 16) : (bw[s >> 1] & 0xFFFFu);
            const float    beta = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
            const float4   sA   = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u]);
            const float4   sB   = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u + 4u]);
            const float    sg[8] = {sA.x, sA.y, sA.z, sA.w, sB.x, sB.y, sB.z, sB.w};
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) pb[j] += sg[j] * beta;
        }
        float scm[8], slp[8], exm[8];
        {
            const float4 c0 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u]);
            const float4 c1 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u + 4u]);
            const float4 e0 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u]);
            const float4 e1 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u + 4u]);
            const float4 f0 = *reinterpret_cast<const float4*>(&s_scal[3][k_half * 8u]);
            const float4 f1 = *reinterpret_cast<const float4*>(&s_scal[3][k_half * 8u + 4u]);
            scm[0] = c0.x; scm[1] = c0.y; scm[2] = c0.z; scm[3] = c0.w; scm[4] = c1.x; scm[5] = c1.y; scm[6] = c1.z; scm[7] = c1.w;
            slp[0] = e0.x; slp[1] = e0.y; slp[2] = e0.z; slp[3] = e0.w; slp[4] = e1.x; slp[5] = e1.y; slp[6] = e1.z; slp[7] = e1.w;
            exm[0] = f0.x; exm[1] = f0.y; exm[2] = f0.z; exm[3] = f0.w; exm[4] = f1.x; exm[5] = f1.y; exm[6] = f1.z; exm[7] = f1.w;
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t m = k_half * 8u + j;
            if (m < Mact && r_ok) {
                float       val = 0.0f;
                const float u   = exl3_hs_upper_bound(acc[j], 0.0f, scm[j], sr, wl2, pb[j], slp[j], exm[j], val);
                hs_store_u(args.u_buf, args.u16, static_cast<uint64_t>(m) * args.Vp + r, u);
                if (ink_argmax_better(val, r, bv[j], bi[j])) {
                    bv[j] = val;
                    bi[j] = r;
                }
            }
        }
    }

#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint32_t bits = __float_as_uint(bv[j]);
        uint32_t uid  = bi[j];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const uint32_t ob = __shfl_xor(bits, off);
            const uint32_t ou = __shfl_xor(uid, off);
            hs_argmax_merge(bits, uid, ob, ou);
        }
        if (l_idx == 0u) {
            s_bb[wave][k_half * 8u + j] = bits;
            s_bi[wave][k_half * 8u + j] = uid;
        }
    }
    lds_barrier();
    if (tid < 16u && tid < Mact) {
        uint32_t best_bits = s_bb[0][tid];
        uint32_t best_id   = s_bi[0][tid];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_id, s_bb[w][tid], s_bi[w][tid]);
        args.seed_ids[tid * kHsSeedCap + blockIdx.x]    = best_id;
        args.seed_approx[tid * kHsSeedCap + blockIdx.x] = best_bits;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// [12-3] Fast 1-pass 2-bit IU8 WMMA screen for M = 2..16 (K <= 2048, default for `MAGNETO_EXL3_HS_2BIT_MULTI`).
// Same inputs / outputs / bound as the legacy kernel above (`args.q4` = q2, `args.beta16` = beta2, rigorous
// `exl3_hs_upper_bound`, per-block argmax seeds); only the way `acc` is produced changes:
//
//   [P13-W2] Lloyd-Max representation (see `k_exl3_hs_build_chunk`): per 32-column group g of vocab row n the weights
//   are SYMMETRIC `s[n][g] * (q - 1.5)`, q in 0..3, with a u8 step code per group (`s = code / 382.5` in normalized
//   units, `code / 3` in u8-weight units). The `-1.5 * sum(x)` bias rides inside the integer dot as signed int8
//   `2 q - 3` (signed x signed WMMA, `hs2_wmma_group`), so one group costs 2 WMMAs and NO bias term at all:
//       D[m][n] = (1 / 6) * sum_g code[n][g] * sdp[m][n][g],   sdp = sum_k a[m][k] * (2 q[n][k] - 3)
//   The global `127.5 * sum_a` recentering of the old asymmetric form is gone (`exl3_hs_upper_bound` gets sum_m = 0).
//
//   * Zero-shuffle unpack: lane (n = lane & 15, k_half) loads the 32 B of q2 (4 groups) and the 4 B of step codes of
//     ITS OWN vocab row straight into registers (16 B / 4 B loads, 1-chunk-ahead prefetch) and unpacks with
//     shift / mask / add / xor -- no LDS transpose, no LDS traffic in the main loop, no per-group bias FMAs.
//   * Integer code fold: `S2[m] += code[g] * sdp[g][m]` in i32 (|S2| <= 64 * 255 * 3 * 32 * 127 < 2^28); ONE
//     int -> float conversion and ONE multiply (`* 1/6`) per vocab row and output.
//   `D` carries a single FP32 rounding (<= 2^-23 * |D|), strictly inside the `slop_d` budget
//   ((G + 8) * 255 * 2^-23 * l1) that `k_exl3_hs_prep_a` derives for the per-group FP32 accumulation, so `u` stays a
//   rigorous upper bound and the pipeline stays 0-bit-diff.
//
//   `kTop16 == true` is the DFlash2 draft-head screen (`k_exl3_hs_top16_wmma_2bit`): the SAME body (loop and decode;
//   `hs2_wmma_body<false>` = `k_exl3_hs_screen2_wmma`), but the epilogue just writes the approximate score `val` for
//   `k_exl3_hs_top16_pick` -- no
//   bound / seed / segment-norm state at all (`args.beta16`, `wl2`, `a_seg`, `a_gsum`, `seed_*` stay null/unread).
// ---------------------------------------------------------------------------------------------------------------
struct HsWmma2Direct {
    uint4    qa;  // q2 of groups 4c, 4c + 1 (x / z = columns 0..15, y / w = columns 16..31 of each group)
    uint4    qb;  // q2 of groups 4c + 2, 4c + 3
    uint32_t gs;  // 4 x u8 Lloyd-Max step codes (byte gl <-> group 4c + gl)
    uint4    a[4];
};

template <bool kTop16>
__device__ __forceinline__ void hs2_wmma_body(const HsScreenArgs& args) {
    [[maybe_unused]] __shared__ __attribute__((aligned(16))) float s_segT[kTop16 ? 1 : 8][16];
    __shared__ __attribute__((aligned(16))) float s_scal[kTop16 ? 1 : 4][16];
    [[maybe_unused]] __shared__ uint32_t s_bb[kTop16 ? 1 : 8][16];
    [[maybe_unused]] __shared__ uint32_t s_bi[kTop16 ? 1 : 8][16];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t V      = args.V;
    const uint32_t G      = args.G;
    const uint32_t Mact   = args.Mact;
    const bool     a_ok   = l_idx < Mact;

    if constexpr (!kTop16) {
        if (tid < 128u) {
            const uint32_t s = tid >> 4;
            const uint32_t m = tid & 15u;
            s_segT[s][m] = (m < Mact) ? args.a_seg[m * 8u + s] : 0.0f;
        }
        if (tid < 64u) {
            const uint32_t f = tid >> 4;
            const uint32_t m = tid & 15u;
            s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
        }
    } else {
        if (tid < 16u) s_scal[0][tid] = (tid < Mact) ? args.m_scal[tid] : 0.0f; // scale_a only
    }
    lds_barrier();

    [[maybe_unused]] float    bv[8];
    [[maybe_unused]] uint32_t bi[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        bv[j] = __uint_as_float(kHsNanBits);
        bi[j] = kHsNoId;
    }

    const uint4*     qv    = reinterpret_cast<const uint4*>(args.q4);       // [V][G / 2] (2 groups per uint4)
    const uint32_t*  c4    = reinterpret_cast<const uint32_t*>(args.gs16);  // [V][G / 4] (4 u8 codes per uint32)
    const uint4*     a_row = reinterpret_cast<const uint4*>(
        args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * kExl3HsMaxK);
    const uint32_t nch  = G >> 2;
    const uint32_t tstr = gridDim.x * 128u;

    // Zero-spill: the masked-off hand of every `cond ? <global uint4> : <zero>` below MUST be the prvalue
    // `make_uint4(...)`, never a named local. Two lvalue hands make the conditional an lvalue, i.e. a
    // `select(cond, global ptr, &local)` that SROA cannot promote -> the local stays in private scratch (PRIV != 0).
    auto load_chunk = [&](HsWmma2Direct& p, uint32_t rt, uint32_t c) {
        const uint32_t rr = rt + l_idx;
        const bool     ok = rr < V;
        const uint64_t ro = ok ? static_cast<uint64_t>(rr) : 0ULL;
        const uint64_t qi = ro * (G >> 1) + c * 2u;
        p.qa = ok ? qv[qi] : make_uint4(0u, 0u, 0u, 0u);
        p.qb = ok ? qv[qi + 1u] : make_uint4(0u, 0u, 0u, 0u);
        p.gs = ok ? c4[ro * (G >> 2) + c] : 0u;
#pragma unroll
        for (uint32_t gq = 0u; gq < 4u; ++gq) {
            p.a[gq] = a_ok ? a_row[(c * 4u + gq) * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    uint32_t      r0 = (blockIdx.x * 8u + wave) * 16u;
    HsWmma2Direct pf{};
    if (r0 < V) load_chunk(pf, r0, 0u);

    for (; r0 < V; r0 += tstr) {
        const uint32_t r    = r0 + l_idx;
        const bool     r_ok = r < V;
        const float    sr   = r_ok ? args.s_row[r] : 0.0f;

        v8i32 s2 = {0, 0, 0, 0, 0, 0, 0, 0};  // sum_g code[g] * sdp[g][m]

        for (uint32_t c = 0u; c < nch; ++c) {
            const HsWmma2Direct cur = pf;
            {
                const bool     more = (c + 1u) < nch;
                const uint32_t nr0  = more ? r0 : (r0 + tstr);
                const uint32_t nc   = more ? (c + 1u) : 0u;
                if (nr0 < V) load_chunk(pf, nr0, nc);
            }

            const uint32_t wq[4] = {k_half ? cur.qa.y : cur.qa.x, k_half ? cur.qa.w : cur.qa.z,
                                    k_half ? cur.qb.y : cur.qb.x, k_half ? cur.qb.w : cur.qb.z};
#pragma unroll
            for (uint32_t gl = 0u; gl < 4u; ++gl) {
                const v8i32   sd = hs2_wmma_group(cur.a[gl], wq[gl]);
                const int32_t s  = static_cast<int32_t>((cur.gs >> (8u * gl)) & 0xFFu);
                const v8i32   sv = {s, s, s, s, s, s, s, s};
                s2 += sd * sv;
            }
        }

        // D = (1 / 6) * S2: the only FP32 rounding of the accumulator (S2 itself is an exact i32).
        float acc[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = static_cast<float>(s2[j]) * kHsInv6;

        if constexpr (kTop16) {
            const float4 c0 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u]);
            const float4 c1 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u + 4u]);
            const float  scm[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t m = k_half * 8u + j;
                if (m < Mact && r_ok) {
                    const float val = ((scm[j] * kHsU8ToNorm) * sr) * acc[j];
                    args.u_buf[static_cast<uint64_t>(m) * args.Vp + r] = ink_isfinite(val) ? val : -__builtin_inff();
                }
            }
        } else {
            const uint64_t rr  = r_ok ? static_cast<uint64_t>(r) : 0ULL;
            const uint4    b4  = r_ok ? *reinterpret_cast<const uint4*>(args.beta16 + rr * 8u) : make_uint4(0u, 0u, 0u, 0u);
            const float    wl2 = r_ok ? __half2float(__ushort_as_half(args.wl2[r])) : 0.0f;
            const uint32_t bw[4] = {b4.x, b4.y, b4.z, b4.w};
            float pb[8];
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) pb[j] = 0.0f;
#pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint32_t hb   = (s & 1u) ? (bw[s >> 1] >> 16) : (bw[s >> 1] & 0xFFFFu);
                const float    beta = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
                const float4   sA   = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u]);
                const float4   sB   = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u + 4u]);
                const float    sg[8] = {sA.x, sA.y, sA.z, sA.w, sB.x, sB.y, sB.z, sB.w};
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) pb[j] += sg[j] * beta;
            }
            float scm[8], slp[8], exm[8];
            {
                const float4 c0 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u]);
                const float4 c1 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u + 4u]);
                const float4 e0 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u]);
                const float4 e1 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u + 4u]);
                const float4 f0 = *reinterpret_cast<const float4*>(&s_scal[3][k_half * 8u]);
                const float4 f1 = *reinterpret_cast<const float4*>(&s_scal[3][k_half * 8u + 4u]);
                scm[0] = c0.x; scm[1] = c0.y; scm[2] = c0.z; scm[3] = c0.w; scm[4] = c1.x; scm[5] = c1.y; scm[6] = c1.z; scm[7] = c1.w;
                slp[0] = e0.x; slp[1] = e0.y; slp[2] = e0.z; slp[3] = e0.w; slp[4] = e1.x; slp[5] = e1.y; slp[6] = e1.z; slp[7] = e1.w;
                exm[0] = f0.x; exm[1] = f0.y; exm[2] = f0.z; exm[3] = f0.w; exm[4] = f1.x; exm[5] = f1.y; exm[6] = f1.z; exm[7] = f1.w;
            }
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t m = k_half * 8u + j;
                if (m < Mact && r_ok) {
                    float       val = 0.0f;
                    const float u   = exl3_hs_upper_bound(acc[j], 0.0f, scm[j], sr, wl2, pb[j], slp[j], exm[j], val);
                    hs_store_u(args.u_buf, args.u16, static_cast<uint64_t>(m) * args.Vp + r, u);
                    if (ink_argmax_better(val, r, bv[j], bi[j])) {
                        bv[j] = val;
                        bi[j] = r;
                    }
                }
            }
        }
    }

    if constexpr (!kTop16) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t bits = __float_as_uint(bv[j]);
            uint32_t uid  = bi[j];
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const uint32_t ob = __shfl_xor(bits, off);
                const uint32_t ou = __shfl_xor(uid, off);
                hs_argmax_merge(bits, uid, ob, ou);
            }
            if (l_idx == 0u) {
                s_bb[wave][k_half * 8u + j] = bits;
                s_bi[wave][k_half * 8u + j] = uid;
            }
        }
        lds_barrier();
        if (tid < 16u && tid < Mact) {
            uint32_t best_bits = s_bb[0][tid];
            uint32_t best_id   = s_bi[0][tid];
#pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_id, s_bb[w][tid], s_bi[w][tid]);
            args.seed_ids[tid * kHsSeedCap + blockIdx.x]    = best_id;
            args.seed_approx[tid * kHsSeedCap + blockIdx.x] = best_bits;
        }
    }
}

// Both kernels run the SAME body (same loop, same `hs2_wmma_group` decode) -> the bound screen and the DFlash2 top-16
// screen decode identically by construction; separate symbols keep per-kernel profiling by name.
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_screen2_wmma(const HsScreenArgs args) {
    hs2_wmma_body<false>(args);
}

__global__ __launch_bounds__(256, 2)
void k_exl3_hs_top16_wmma_2bit(const HsScreenArgs args) {
    hs2_wmma_body<true>(args);
}

__global__ __launch_bounds__(256, 2)
void k_exl3_hs_top16_pick(HsWs ws, uint32_t V, uint32_t Vp) {
    __shared__ uint32_t s_vb[512];
    __shared__ uint32_t s_id[512];
    __shared__ uint32_t s_wb[8];
    __shared__ uint32_t s_wi[8];
    __shared__ uint32_t s_ws[8];

    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float4*  ub      = reinterpret_cast<const float4*>(ws.u_buf + static_cast<uint64_t>(m) * Vp);
    const uint32_t nvec    = (V + 3u) >> 2;
    const uint32_t per_blk = (nvec + gridDim.x - 1u) / gridDim.x;
    const uint32_t v0      = blockIdx.x * per_blk;
    const uint32_t v1      = (v0 + per_blk < nvec) ? (v0 + per_blk) : nvec;

    uint32_t b0 = kHsNanBits, i0 = kHsNoId;
    uint32_t b1 = kHsNanBits, i1 = kHsNoId;
    auto push2 = [&](uint32_t vb, uint32_t id) {
        if (ink_argmax_better(__uint_as_float(vb), id, __uint_as_float(b0), i0)) {
            b1 = b0; i1 = i0; b0 = vb; i0 = id;
        } else if (ink_argmax_better(__uint_as_float(vb), id, __uint_as_float(b1), i1)) {
            b1 = vb; i1 = id;
        }
    };

    for (uint32_t vi = v0 + tid; vi < v1; vi += 256u) {
        const float4   u4    = ub[vi];
        const uint32_t r0    = vi * 4u;
        const float    uu[4] = {u4.x, u4.y, u4.z, u4.w};
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t rr = r0 + e;
            if (rr < V) push2(__float_as_uint(uu[e]), rr);
        }
    }

    s_vb[tid]        = b0; s_id[tid]        = i0;
    s_vb[256u + tid] = b1; s_id[256u + tid] = i1;
    lds_barrier();

    uint32_t* dst_ids  = ws.cand_ids + static_cast<uint64_t>(m) * kHsCandCap + blockIdx.x * kHsTop16PerBlk;
    uint32_t* dst_bits = ws.cand_ids + static_cast<uint64_t>(m) * kHsCandCap + 256u + blockIdx.x * kHsTop16PerBlk;

    for (uint32_t it = 0u; it < kHsTop16PerBlk; ++it) {
        const uint32_t va = s_vb[tid], ia = s_id[tid];
        const uint32_t vb = s_vb[256u + tid], ib = s_id[256u + tid];
        const bool     take_b = ink_argmax_better(__uint_as_float(vb), ib, __uint_as_float(va), ia);
        uint32_t       mv = take_b ? vb : va;
        uint32_t       mi = take_b ? ib : ia;
        uint32_t       ms = take_b ? (256u + tid) : tid;

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t ov = __shfl_xor(mv, off);
            const uint32_t oi = __shfl_xor(mi, off);
            const uint32_t os = __shfl_xor(ms, off);
            if (ink_argmax_better(__uint_as_float(ov), oi, __uint_as_float(mv), mi)) {
                mv = ov; mi = oi; ms = os;
            }
        }
        if (lane == 0u) {
            s_wb[wave] = mv; s_wi[wave] = mi; s_ws[wave] = ms;
        }
        lds_barrier();

        if (tid == 0u) {
            uint32_t fv = s_wb[0], fi = s_wi[0], fs = s_ws[0];
#pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (ink_argmax_better(__uint_as_float(s_wb[w]), s_wi[w], __uint_as_float(fv), fi)) {
                    fv = s_wb[w]; fi = s_wi[w]; fs = s_ws[w];
                }
            }
            dst_ids[it]  = fi;
            dst_bits[it] = fv;
            if (fs < 512u) {
                s_vb[fs] = kHsNanBits;
                s_id[fs] = kHsNoId;
            }
        }
        lds_barrier();
    }
}

__global__ __launch_bounds__(256, 2)
void k_exl3_hs_top16_sort(HsWs ws, uint32_t num_cands, uint32_t n_resc) {
    __shared__ uint32_t s_vb[256];
    __shared__ uint32_t s_id[256];
    const uint32_t m   = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    uint32_t* const src_ids  = ws.cand_ids + static_cast<uint64_t>(m) * kHsCandCap;
    uint32_t* const src_bits = src_ids + 256u;
    s_vb[tid] = (tid < num_cands) ? src_bits[tid] : kHsNanBits;
    s_id[tid] = (tid < num_cands) ? src_ids[tid] : kHsNoId;
    lds_barrier();

    for (uint32_t k = 2u; k <= 256u; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            const uint32_t ixj = tid ^ j;
            if (ixj > tid) {
                const uint32_t bt = s_vb[tid], it = s_id[tid];
                const uint32_t bo = s_vb[ixj], io = s_id[ixj];
                const bool     o_better = ink_argmax_better(__uint_as_float(bo), io, __uint_as_float(bt), it);
                const bool     desc     = ((tid & k) == 0u);
                if ((desc && o_better) || (!desc && !o_better)) {
                    s_vb[tid] = bo; s_id[tid] = io;
                    s_vb[ixj] = bt; s_id[ixj] = it;
                }
            }
            lds_barrier();
        }
    }
    if (tid < n_resc) {
        src_ids[tid] = s_id[tid];
    }
}

template <uint32_t KB, bool kMul24>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_top16_rescore_blocks(const __half* __restrict__ x_rot,
                                    const uint32_t* __restrict__ trellis,
                                    const __half* __restrict__ svh,
                                    HsWs ws,
                                    uint32_t K,
                                    uint32_t V,
                                    uint32_t n_resc) {
    __shared__ __attribute__((aligned(16))) float sm[128];
    const uint32_t c  = blockIdx.x;
    const uint32_t m  = blockIdx.y;
    // [12-9A] `dim3(64, M)` is exactly `2048 k` waves for M in {4, 8, 16}; the launcher pads `gridDim.x` out of the
    // stall band (`avoid_2048_wave_stall`) and the padding blocks leave here before touching anything.
    if (c >= n_resc) return;
    uint32_t* const cands = ws.cand_ids + static_cast<uint64_t>(m) * kHsCandCap;
    const uint32_t  id    = cands[c];
    if (id < V) {
        hs_exact_dot<KB, kMul24>(x_rot + static_cast<uint64_t>(m) * K, trellis, svh, sm, id >> 7, K, V);
        if (threadIdx.x == 0u) {
            cands[256u + c] = __float_as_uint(sm[id & 127u]);
        }
    } else if (threadIdx.x == 0u) {
        cands[256u + c] = kHsNanBits;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// [P16-W10] Cross-row block-dedup exact rescore of the top-16 path (`MAGNETO_EXL3_HS_TOP16_DEDUP`, default 1).
// `k_exl3_hs_top16_rescore_blocks` decodes a WHOLE 128-column trellis block (K / 16 tiles x 8 waves) per (row, candidate)
// just to read ONE scalar, although the candidates of one row (and of all M rows) pile up in few distinct blocks. Here
//   1. `k_exl3_hs_top16_dedup_compact` (ONE block): LDS histogram over the (<= 16 x 240) candidate slots keyed by
//      `nb = id >> 7`: low 16 bits = slot count, high 16 bits = row mask. A deterministic ascending-`nb` scan (wave ballot +
//      wave scan) emits the compact worklist `tasks[u] = (rmask << 16) | nb`, `offs[u] = (beg << 16) | cnt` and the item
//      list `items[k] = (m << 16) | (c << 8) | col` (`col = id & 127`); out-of-range candidate slots (`id >= V`) are
//      masked to NaN bits right here. The worklist uses `HsWs` regions that are dead in the top-16 path
//      (`seed_ids`, `seed_approx`, `dd_bits`: 8192 words each >= 3840 slots; `dd_cur`: cursor + length) -> the workspace layout
//      and `exl3_hs_workspace_bytes` are UNCHANGED, `u_buf` is untouched.
//   2. `k_exl3_hs_top16_rescore_dedup`: a flat grid of blocks pulls unique blocks off the `dd_cur` cursor (the
//      `k_exl3_hs_rescore_dedup_p1_x_pf` skeleton: next-task prefetch, top-of-loop barrier). One decode per unique block via
//      `hs_exact_dot_rows` (rows of the mask only, per-row `fdot2` order == `hs_exact_dot`), Hadamard + `svh` per row on its
//      own wave, then every (row, candidate) item of the block reads its column out of LDS and stores the exact FP32 bits
//      to `cand_ids[m][256 + c]` -> bit-identical to the legacy per-candidate rescore. Every (m, c) slot appears at most
//      once in `items`, so the scatter has no write conflicts.
// LDS: compact 32,704 B, rescore NR * 512 B (+ 8 B). Launch grids depend only on (M, V, n_resc): HipGraph-capture safe.
// ---------------------------------------------------------------------------------------------------------------
constexpr uint32_t kHsTop16DdBlks = 8160u;  // 128-column blocks the compact kernel keeps in LDS (V <= 1,044,480)
static_assert(kHsTop16DdBlks * 4u + 64u <= 32768u, "compact kernel LDS <= 32 KiB");
static_assert(kHsTop16PoolMax <= 256u && kHsRows * kHsTop16PoolMax <= kHsSeedCap * kHsRows,
              "top-16 worklist fits the seed_ids / seed_approx / dd_bits regions (16 x 512 words)");

struct HsTop16DdArgs {
    uint32_t* cand_ids;  // [16][kHsCandCap]: ids at [0, n_resc), exact score bits written at [256, 256 + n_resc)
    uint32_t* tasks;     // [u]: (rmask << 16) | nb          (HsWs::seed_ids region)
    uint32_t* offs;      // [u]: (beg << 16) | cnt           (HsWs::seed_approx region)
    uint32_t* items;     // [k]: (m << 16) | (c << 8) | col  (HsWs::dd_bits region)
    uint32_t* dd_cur;    // [0] overflow / pop cursor, [1] number of unique blocks
    uint32_t  M, n_resc, K, V;
};

__global__ __launch_bounds__(256, 2)
void k_exl3_hs_top16_dedup_compact(const HsTop16DdArgs a) {
    __shared__ uint32_t s_pair[kHsTop16DdBlks];  // per block: [15:0] slot count, [31:16] row mask; later the item cursor
    __shared__ uint32_t s_wu[8];
    __shared__ uint32_t s_wi[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t V    = a.V;
    const uint32_t nb_v = V >> 7;
    const uint32_t nblk = (nb_v < kHsTop16DdBlks) ? nb_v : kHsTop16DdBlks;  // host only launches this for V / 128 <= cap

    if (tid == 0u) a.dd_cur[0] = 0u;  // pop cursor (consumed by the NEXT kernel)
    for (uint32_t i = tid; i < nblk; i += 256u) s_pair[i] = 0u;
    lds_barrier();

    for (uint32_t m = 0u; m < a.M; ++m) {  // block-uniform
        uint32_t* const row = a.cand_ids + static_cast<uint64_t>(m) * kHsCandCap;
        for (uint32_t c = tid; c < a.n_resc; c += 256u) {  // n_resc <= 240: score slots [256, ..) never alias the ids read here
            const uint32_t id = row[c];
            if (id < V) {
                const uint32_t nb = id >> 7;
                atomicAdd(&s_pair[nb], 1u);                // count <= 3840 < 2^16: never carries into the mask half
                atomicOr(&s_pair[nb], 1u << (16u + m));    // mask half only
            } else {
                row[256u + c] = kHsNanBits;
            }
        }
    }
    lds_barrier();

    const uint32_t lane_lt = (1u << lane) - 1u;
    uint32_t       total_u = 0u;  // unique blocks emitted so far
    uint32_t       total_i = 0u;  // items laid out so far
    for (uint32_t b0 = 0u; b0 < nblk; b0 += 256u) {  // block-uniform trip count
        const uint32_t nb     = b0 + tid;
        const uint32_t p      = (nb < nblk) ? s_pair[nb] : 0u;
        const uint32_t cnt    = p & 0xFFFFu;
        const uint32_t rmask  = p >> 16;
        const bool     hit    = (cnt != 0u);
        const uint32_t bal    = static_cast<uint32_t>(__ballot(hit ? 1 : 0));
        uint32_t       incl   = cnt;  // wave-inclusive scan of the slot counts
#pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1) {
            const uint32_t t = __shfl_up(incl, off, 32);
            if (lane >= off) incl += t;
        }
        if (lane == 31u) {
            s_wu[wave] = static_cast<uint32_t>(__popc(bal));
            s_wi[wave] = incl;
        }
        lds_barrier();
        uint32_t bef_u = 0u, bef_i = 0u, pass_u = 0u, pass_i = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t wu = s_wu[w];
            const uint32_t wi = s_wi[w];
            bef_u += (w < wave) ? wu : 0u;
            bef_i += (w < wave) ? wi : 0u;
            pass_u += wu;
            pass_i += wi;
        }
        if (hit) {
            const uint32_t slot = total_u + bef_u + static_cast<uint32_t>(__popc(bal & lane_lt));
            const uint32_t base = total_i + bef_i + (incl - cnt);
            a.tasks[slot] = (rmask << 16) | nb;
            a.offs[slot]  = (base << 16) | cnt;
            s_pair[nb]    = base;  // becomes the item cursor of this block
        }
        total_u += pass_u;
        total_i += pass_i;
        lds_barrier();  // `s_wu` / `s_wi` are rewritten by the next pass; orders the cursor writes before the scatter
    }

    for (uint32_t m = 0u; m < a.M; ++m) {
        const uint32_t* const row = a.cand_ids + static_cast<uint64_t>(m) * kHsCandCap;
        for (uint32_t c = tid; c < a.n_resc; c += 256u) {
            const uint32_t id = row[c];
            if (id < V) {
                const uint32_t pos = atomicAdd(&s_pair[id >> 7], 1u);
                a.items[pos]       = (m << 16) | (c << 8) | (id & 127u);
            }
        }
    }
    if (tid == 0u) a.dd_cur[1] = total_u;  // queue length (own 256 B slot shared with the cursor)
}

// ---------------------------------------------------------------------------------------------------------------
// [P29-W4] `MAGNETO_EXL3_HS_TOP16_FUSE_P29W4` (default 1; exactly "0" = the legacy kernels above): barrier-lean top-16 pick
// and a fused sort + dedup compaction. Bit-identical outputs:
//   * `k_exl3_hs_top16_pick_p29w4`: the SAME per-thread top-2 scan as `k_exl3_hs_top16_pick` (same `vi` stride, same `push2`),
//     so the 512-slot pool is the legacy pool: valid items (non-NaN value, id != kHsNoId, ids unique: the blocks / threads
//     partition the vocabulary) plus identical `(kHsNanBits, kHsNoId)` sentinels (`push2` never admits a NaN / kHsNoId item).
//     On such a pool `ink_argmax_better` is a strict total order (sentinels are indistinguishable), so the legacy
//     16 x (block argmax + remove) sequence is the top-16 of the pool in descending order, sentinel-padded. Here every wave
//     extracts the top-16 of its 64 slots with 16 register rounds (`hs_wave_argmax` + pop of the winning lane's head; zero
//     barriers), the 8 x 16 survivors go to LDS (ONE `lds_barrier`), and wave 0 extracts the top-16 of those 128 the same
//     way (lane l holds 4 consecutive = descending entries of wave l / 4's list). top-16(pool) = top-16(union of the per-wave
//     top-16s) -> identical `(id, bits)` in identical slots. 1 barrier (legacy: 33).
//   * `k_exl3_hs_top16_sort_p29w4` (one wave per row: M == 1 or the dedup rescore inactive) and
//     `k_exl3_hs_top16_sort_compact_p29w4` (ONE block: replaces `k_exl3_hs_top16_sort` + `k_exl3_hs_top16_dedup_compact`):
//     each row is sorted by ONE wave in registers (lane l holds elements 8 l .. 8 l + 7) running EXACTLY the legacy bitonic
//     network (same (k, j) stage order, same pairs / directions / `ink_argmax_better` swap predicate; strides < 8 inside a
//     lane, strides >= 8 via `__shfl_xor`) -> bit-identical sorted ids for ANY input (NaN / sentinel ties included). The
//     compaction then works from the sorted ids kept in registers (wave w owns rows w and w + 8): the legacy LDS histogram
//     (same atomics), a per-wave-segment ascending-`nb` scan (2 passes, ONE barrier, instead of 2 barriers per 256 blocks)
//     emitting the SAME `tasks` / `offs` / queue length, and the legacy item scatter. 4 barriers in total (legacy: 36 in the
//     sort + 2 + 2 * ceil(V / 32768) in the compaction, and one more launch). As in the legacy kernel, the ORDER of the items
//     inside one block's `[beg, beg + cnt)` range follows LDS-atomic arrival (unspecified in both); the rescore writes each
//     item to its own `(m, c)` slot, so scores / ids / values are bit-identical regardless.
// Launch grids depend only on (M, V, n_resc): HipGraph-capture safe. The env is read once per process.
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_top16_pick_p29w4(HsWs ws, uint32_t V, uint32_t Vp) {
    __shared__ __attribute__((aligned(16))) uint32_t s_cb[8u * kHsTop16PerBlk];
    __shared__ __attribute__((aligned(16))) uint32_t s_ci[8u * kHsTop16PerBlk];

    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float4*  ub      = reinterpret_cast<const float4*>(ws.u_buf + static_cast<uint64_t>(m) * Vp);
    const uint32_t nvec    = (V + 3u) >> 2;
    const uint32_t per_blk = (nvec + gridDim.x - 1u) / gridDim.x;
    const uint32_t v0      = blockIdx.x * per_blk;
    const uint32_t v1      = (v0 + per_blk < nvec) ? (v0 + per_blk) : nvec;

    // Per-thread top-2: verbatim `k_exl3_hs_top16_pick` (same slots -> the same 512-entry pool).
    uint32_t b0 = kHsNanBits, i0 = kHsNoId;
    uint32_t b1 = kHsNanBits, i1 = kHsNoId;
    auto push2 = [&](uint32_t vb, uint32_t id) {
        if (ink_argmax_better(__uint_as_float(vb), id, __uint_as_float(b0), i0)) {
            b1 = b0; i1 = i0; b0 = vb; i0 = id;
        } else if (ink_argmax_better(__uint_as_float(vb), id, __uint_as_float(b1), i1)) {
            b1 = vb; i1 = id;
        }
    };

    for (uint32_t vi = v0 + tid; vi < v1; vi += 256u) {
        const float4   u4    = ub[vi];
        const uint32_t r0    = vi * 4u;
        const float    uu[4] = {u4.x, u4.y, u4.z, u4.w};
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t rr = r0 + e;
            if (rr < V) push2(__float_as_uint(uu[e]), rr);
        }
    }

    // Wave top-16 of its 64 pool slots. (b0, i0) is never worse than (b1, i1), so a lane's head is its best remaining slot;
    // the (unique) owner of a winning VALID id pops its head. Round `it`'s winner is kept by lane `it`.
    uint32_t kb = kHsNanBits, ki = kHsNoId;
#pragma unroll
    for (uint32_t it = 0u; it < kHsTop16PerBlk; ++it) {
        uint32_t wb = b0, wi = i0;
        hs_wave_argmax(wb, wi);
        if (lane == it) {
            kb = wb;
            ki = wi;
        }
        if (wi != kHsNoId && i0 == wi) {
            b0 = b1; i0 = i1;
            b1 = kHsNanBits; i1 = kHsNoId;
        }
    }
    if (lane < kHsTop16PerBlk) {
        s_cb[wave * kHsTop16PerBlk + lane] = kb;
        s_ci[wave * kHsTop16PerBlk + lane] = ki;
    }
    lds_barrier();
    if (wave != 0u) return;

    // Wave 0: top-16 of the 8 x 16 survivors. Lane l holds entries 4 l .. 4 l + 3 = ranks 4 (l & 3) .. + 3 of wave l / 4.
    const uint4 cb4 = *reinterpret_cast<const uint4*>(&s_cb[lane * 4u]);
    const uint4 ci4 = *reinterpret_cast<const uint4*>(&s_ci[lane * 4u]);
    uint32_t    h0b = cb4.x, h1b = cb4.y, h2b = cb4.z, h3b = cb4.w;
    uint32_t    h0i = ci4.x, h1i = ci4.y, h2i = ci4.z, h3i = ci4.w;
    uint32_t    ob = kHsNanBits, oi = kHsNoId;
#pragma unroll
    for (uint32_t it = 0u; it < kHsTop16PerBlk; ++it) {
        uint32_t wb = h0b, wi = h0i;
        hs_wave_argmax(wb, wi);
        if (lane == it) {
            ob = wb;
            oi = wi;
        }
        if (wi != kHsNoId && h0i == wi) {
            h0b = h1b; h0i = h1i;
            h1b = h2b; h1i = h2i;
            h2b = h3b; h2i = h3i;
            h3b = kHsNanBits; h3i = kHsNoId;
        }
    }
    if (lane < kHsTop16PerBlk) {
        uint32_t* const row = ws.cand_ids + static_cast<uint64_t>(m) * kHsCandCap;
        row[blockIdx.x * kHsTop16PerBlk + lane]        = oi;
        row[256u + blockIdx.x * kHsTop16PerBlk + lane] = ob;
    }
}

// One compare-exchange of `k_exl3_hs_top16_sort`: (lo, hi) = (element i, element i ^ j), i < i ^ j, desc = (i & k) == 0.
// Returns whether the pair swaps (legacy: `(desc && o_better) || (!desc && !o_better)`, o_better = hi beats lo).
__device__ __forceinline__ bool hs_p29w4_swap(uint32_t lb, uint32_t li, uint32_t hb, uint32_t hi, bool desc) {
    const bool o_better = ink_argmax_better(__uint_as_float(hb), hi, __uint_as_float(lb), li);
    return desc ? o_better : !o_better;
}

// Stage (k = K, j = J) of the legacy 256-element bitonic network on one wave's registers, element i = 8 * lane + r.
template <uint32_t K, uint32_t J>
__device__ __forceinline__ void hs_p29w4_sort_stage(uint32_t (&vb)[8], uint32_t (&vi)[8], uint32_t lane) {
    if constexpr (J >= 8u) {
        // Partner i ^ J lives in lane ^ (J / 8), same r. Both lanes evaluate the same (lo, hi) predicate.
        constexpr int kLx   = static_cast<int>(J >> 3);
        const bool    is_lo = (lane & (J >> 3)) == 0u;
        const bool    desc  = ((lane * 8u) & K) == 0u;  // K > J >= 8: bit K of i is a lane bit
#pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t ob = __shfl_xor(vb[r], kLx);
            const uint32_t oi = __shfl_xor(vi[r], kLx);
            const bool     sw = is_lo ? hs_p29w4_swap(vb[r], vi[r], ob, oi, desc) : hs_p29w4_swap(ob, oi, vb[r], vi[r], desc);
            vb[r]             = sw ? ob : vb[r];
            vi[r]             = sw ? oi : vi[r];
        }
    } else {
#pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            if ((r & J) == 0u) {
                const uint32_t p    = r | J;
                const bool     desc = (((lane * 8u) | r) & K) == 0u;
                if (hs_p29w4_swap(vb[r], vi[r], vb[p], vi[p], desc)) {
                    const uint32_t tb = vb[r], ti = vi[r];
                    vb[r] = vb[p]; vi[r] = vi[p];
                    vb[p] = tb;    vi[p] = ti;
                }
            }
        }
    }
}

template <uint32_t K, uint32_t J>
__device__ __forceinline__ void hs_p29w4_sort_k(uint32_t (&vb)[8], uint32_t (&vi)[8], uint32_t lane) {
    hs_p29w4_sort_stage<K, J>(vb, vi, lane);
    if constexpr (J > 1u) hs_p29w4_sort_k<K, (J >> 1)>(vb, vi, lane);
}

template <uint32_t K>
__device__ __forceinline__ void hs_p29w4_sort_from(uint32_t (&vb)[8], uint32_t (&vi)[8], uint32_t lane) {
    hs_p29w4_sort_k<K, (K >> 1)>(vb, vi, lane);
    if constexpr (K < 256u) hs_p29w4_sort_from<(K << 1)>(vb, vi, lane);
}

// Descending 256-element sort of one wave's registers: `k_exl3_hs_top16_sort`'s network, stage for stage.
__device__ __forceinline__ void hs_p29w4_wave_sort256(uint32_t (&vb)[8], uint32_t (&vi)[8], uint32_t lane) {
    hs_p29w4_sort_from<2u>(vb, vi, lane);
}

// Row pool in the legacy sort's slot order: slot i < num_cands -> (bits [256 + i], id [i]), else the sentinel.
__device__ __forceinline__ void hs_p29w4_load_row(const uint32_t* row, uint32_t num_cands, uint32_t lane, uint32_t (&vb)[8],
                                                  uint32_t (&vi)[8]) {
    const uint32_t i0 = lane * 8u;
    if (i0 + 8u <= num_cands) {  // 32 B aligned: row base is 32 KiB aligned, + 1 KiB for the bits
        const uint4* const pi = reinterpret_cast<const uint4*>(row + i0);
        const uint4* const pb = reinterpret_cast<const uint4*>(row + 256u + i0);
        const uint4        a0 = pi[0], a1 = pi[1], c0 = pb[0], c1 = pb[1];
        vi[0] = a0.x; vi[1] = a0.y; vi[2] = a0.z; vi[3] = a0.w; vi[4] = a1.x; vi[5] = a1.y; vi[6] = a1.z; vi[7] = a1.w;
        vb[0] = c0.x; vb[1] = c0.y; vb[2] = c0.z; vb[3] = c0.w; vb[4] = c1.x; vb[5] = c1.y; vb[6] = c1.z; vb[7] = c1.w;
    } else {
#pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const bool ok = (i0 + r) < num_cands;
            vi[r]         = ok ? row[i0 + r] : kHsNoId;
            vb[r]         = ok ? row[256u + i0 + r] : kHsNanBits;
        }
    }
}

// Legacy sort epilogue: ids of slots [0, n_resc) (the bits are never written back).
__device__ __forceinline__ void hs_p29w4_store_ids(uint32_t* row, uint32_t n_resc, uint32_t lane, const uint32_t (&vi)[8]) {
    const uint32_t i0 = lane * 8u;
    if (i0 + 8u <= n_resc) {
        uint4* const p = reinterpret_cast<uint4*>(row + i0);
        p[0]           = make_uint4(vi[0], vi[1], vi[2], vi[3]);
        p[1]           = make_uint4(vi[4], vi[5], vi[6], vi[7]);
    } else {
#pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (i0 + r < n_resc) row[i0 + r] = vi[r];
        }
    }
}

// Sort only (grid M x 32 threads, zero barriers): `k_exl3_hs_top16_sort` when the dedup compaction does not run (M == 1 /
// dedup rescore off).
__global__ __launch_bounds__(32)
void k_exl3_hs_top16_sort_p29w4(HsWs ws, uint32_t num_cands, uint32_t n_resc) {
    const uint32_t  lane = threadIdx.x;
    uint32_t* const row  = ws.cand_ids + static_cast<uint64_t>(blockIdx.x) * kHsCandCap;
    uint32_t        vb[8], vi[8];
    hs_p29w4_load_row(row, num_cands, lane, vb, vi);
    hs_p29w4_wave_sort256(vb, vi, lane);
    hs_p29w4_store_ids(row, n_resc, lane, vi);
}

// (1) of `k_exl3_hs_top16_sort_compact_p29w4`: row m's ids for this lane's slots 8 lane .. 8 lane + 7 -- sorted (and written
// back for slots < n_resc, the legacy sort epilogue) when `do_sort`, else as stored. kHsNoId for m >= M (wave-uniform).
__device__ __forceinline__ void hs_p29w4_row_ids(const HsTop16DdArgs& a, uint32_t m, uint32_t num_cands, uint32_t do_sort, uint32_t lane,
                                                 uint32_t (&ids)[8]) {
#pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) ids[r] = kHsNoId;
    if (m >= a.M) return;
    uint32_t* const row = a.cand_ids + static_cast<uint64_t>(m) * kHsCandCap;
    if (do_sort != 0u) {
        uint32_t vb[8];
        hs_p29w4_load_row(row, num_cands, lane, vb, ids);
        hs_p29w4_wave_sort256(vb, ids, lane);
        hs_p29w4_store_ids(row, a.n_resc, lane, ids);
    } else {
#pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t c = lane * 8u + r;
            ids[r]           = (c < a.n_resc) ? row[c] : kHsNoId;
        }
    }
}

// (2): the legacy histogram (commutative atomics -> the same s_pair words); out-of-range slots get NaN score bits.
__device__ __forceinline__ void hs_p29w4_hist_row(const HsTop16DdArgs& a, uint32_t (&s_pair)[kHsTop16DdBlks], uint32_t m, uint32_t lane,
                                                  const uint32_t (&ids)[8]) {
    if (m >= a.M) return;
    uint32_t* const row = a.cand_ids + static_cast<uint64_t>(m) * kHsCandCap;
#pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t c = lane * 8u + r;
        if (c < a.n_resc) {  // n_resc <= 240: score slots [256, ..) never alias the ids
            const uint32_t id = ids[r];
            if (id < a.V) {
                const uint32_t nb = id >> 7;
                atomicAdd(&s_pair[nb], 1u);              // count <= 3840 < 2^16: never carries into the mask half
                atomicOr(&s_pair[nb], 1u << (16u + m));  // mask half only
            } else {
                row[256u + c] = kHsNanBits;
            }
        }
    }
}

// (4): the legacy item scatter (s_pair[nb] = the block's item cursor).
__device__ __forceinline__ void hs_p29w4_scatter_row(const HsTop16DdArgs& a, uint32_t (&s_pair)[kHsTop16DdBlks], uint32_t m, uint32_t lane,
                                                     const uint32_t (&ids)[8]) {
    if (m >= a.M) return;
#pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t c = lane * 8u + r;
        if (c < a.n_resc) {
            const uint32_t id = ids[r];
            if (id < a.V) {
                const uint32_t pos = atomicAdd(&s_pair[id >> 7], 1u);
                a.items[pos]       = (m << 16) | (c << 8) | (id & 127u);
            }
        }
    }
}

// `k_exl3_hs_top16_sort` (iff `do_sort`) + `k_exl3_hs_top16_dedup_compact` in ONE block (grid 1 x 256; same `HsTop16DdArgs`).
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_top16_sort_compact_p29w4(const HsTop16DdArgs a, uint32_t num_cands, uint32_t do_sort) {
    __shared__ uint32_t s_pair[kHsTop16DdBlks];  // per block: [15:0] slot count, [31:16] row mask; later the item cursor
    __shared__ uint32_t s_wu[8];
    __shared__ uint32_t s_wi[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nb_v = a.V >> 7;
    const uint32_t nblk = (nb_v < kHsTop16DdBlks) ? nb_v : kHsTop16DdBlks;  // host only launches this for V / 128 <= cap

    if (tid == 0u) a.dd_cur[0] = 0u;  // pop cursor (consumed by the NEXT kernel)
    for (uint32_t i = tid; i < nblk; i += 256u) s_pair[i] = 0u;

    // (1) Wave w sorts rows w and w + 8 in registers (wave-uniform `m < M`; no barrier) and keeps their ids for (2) / (4).
    uint32_t ida[8], idb[8];
    hs_p29w4_row_ids(a, wave, num_cands, do_sort, lane, ida);
    hs_p29w4_row_ids(a, wave + 8u, num_cands, do_sort, lane, idb);
    lds_barrier();  // s_pair zeroed

    // (2) Histogram.
    hs_p29w4_hist_row(a, s_pair, wave, lane, ida);
    hs_p29w4_hist_row(a, s_pair, wave + 8u, lane, idb);
    lds_barrier();

    // (3) Ascending-`nb` compaction. Wave w scans the contiguous segment [w * seg, min((w + 1) * seg, nblk)) (seg a multiple of
    // 32, 8 * seg >= nblk): pass 1 sums its hit / item counts, ONE barrier publishes the 8 wave totals, pass 2 emits `tasks` /
    // `offs` at the exclusive prefix (wave ballot + wave scan, as the legacy pass) and turns s_pair[nb] into the block's item
    // cursor. Every nb gets the legacy slot (= # hit blocks below nb) and base (= # items below nb).
    const uint32_t seg = ((nblk + 255u) >> 8) << 5;
    const uint32_t sb  = wave * seg;
    const uint32_t se  = (sb + seg < nblk) ? (sb + seg) : nblk;  // se <= sb: empty segment
    uint32_t       lu  = 0u, li = 0u;
    for (uint32_t nb = sb + lane; nb < se; nb += 32u) {
        const uint32_t cnt = s_pair[nb] & 0xFFFFu;
        lu += (cnt != 0u) ? 1u : 0u;
        li += cnt;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lu += __shfl_xor(lu, off);
        li += __shfl_xor(li, off);
    }
    if (lane == 0u) {
        s_wu[wave] = lu;
        s_wi[wave] = li;
    }
    lds_barrier();
    uint32_t run_u = 0u, run_i = 0u, total_u = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t wu = s_wu[w];
        const uint32_t wi = s_wi[w];
        run_u += (w < wave) ? wu : 0u;
        run_i += (w < wave) ? wi : 0u;
        total_u += wu;
    }
    const uint32_t lane_lt = (1u << lane) - 1u;
    for (uint32_t b0 = sb; b0 < se; b0 += 32u) {  // wave-uniform trip count
        const uint32_t nb    = b0 + lane;
        const uint32_t p     = (nb < se) ? s_pair[nb] : 0u;
        const uint32_t cnt   = p & 0xFFFFu;
        const uint32_t rmask = p >> 16;
        const bool     hit   = (cnt != 0u);
        const uint32_t bal   = static_cast<uint32_t>(__ballot(hit ? 1 : 0));
        uint32_t       incl  = cnt;  // wave-inclusive scan of the slot counts
#pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1) {
            const uint32_t t = __shfl_up(incl, off, 32);
            if (lane >= off) incl += t;
        }
        if (hit) {
            const uint32_t slot = run_u + static_cast<uint32_t>(__popc(bal & lane_lt));
            const uint32_t base = run_i + (incl - cnt);
            a.tasks[slot] = (rmask << 16) | nb;
            a.offs[slot]  = (base << 16) | cnt;
            s_pair[nb]    = base;  // becomes the item cursor of this block (only this lane touches nb in this pass)
        }
        run_u += static_cast<uint32_t>(__popc(bal));
        run_i += static_cast<uint32_t>(__shfl(static_cast<int>(incl), 31));
    }
    lds_barrier();  // cursor writes before the scatter

    // (4) Item scatter.
    hs_p29w4_scatter_row(a, s_pair, wave, lane, ida);
    hs_p29w4_scatter_row(a, s_pair, wave + 8u, lane, idb);
    if (tid == 0u) a.dd_cur[1] = total_u;  // queue length (own 256 B slot shared with the cursor)
}

template <uint32_t KB, bool kMul24, uint32_t NR>
__global__ __launch_bounds__(256, 2)
void k_exl3_hs_top16_rescore_dedup(const __half* __restrict__ x_rot,
                                   const uint32_t* __restrict__ trellis,
                                   const __half* __restrict__ svh,
                                   const HsTop16DdArgs a) {
    static_assert(NR == 8u || NR == kHsRows, "NR in {8, 16}");
    __shared__ __attribute__((aligned(16))) float sm[NR][128];
    __shared__ uint32_t s_task[2];

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t K       = a.K;
    const uint32_t V       = a.V;
    const uint32_t n_tasks = a.dd_cur[1];

    if (tid == 0u) {
        const uint32_t t = atomicAdd(a.dd_cur, 1u);
        s_task[0]        = (t < n_tasks) ? t : kHsNoId;
    }
    uint32_t slot = 0u;
    for (;;) {
        lds_barrier();  // publishes s_task[slot]; orders the previous task's scatter reads of `sm` before this task's writes
        const uint32_t u = s_task[slot];
        if (u == kHsNoId) break;  // block-uniform: queue drained

        uint32_t nxt = kHsNoId;  // thread 0 only: next unique-block index (consumed after this block dot)
        if (tid == 0u) {
            const uint32_t t = atomicAdd(a.dd_cur, 1u);
            nxt              = (t < n_tasks) ? t : kHsNoId;
        }

        const uint32_t task  = a.tasks[u];
        const uint32_t ow    = a.offs[u];
        const uint32_t nb    = task & 0xFFFFu;
        const uint32_t rmask = task >> 16;
        const uint32_t beg   = ow >> 16;
        const uint32_t end   = beg + (ow & 0xFFFFu);
        hs_exact_dot_rows<KB, kMul24, NR>(x_rot, trellis, sm, nb, K, V, rmask);  // ends with a barrier

        // Wave w finishes rows w (and w + 8): Hadamard + svh in place, only on the lanes' own 4 floats (no cross-wave hazard).
        const uint32_t c4 = lane * 4u;
        const float4   sv = ld_f16x4(svh + nb * 128u + c4);
#pragma unroll
        for (uint32_t h = 0u; h < NR / 8u; ++h) {
            const uint32_t m = wave + 8u * h;
            if (((rmask >> m) & 1u) != 0u) {  // wave-uniform
                const float4 p  = *reinterpret_cast<const float4*>(&sm[m][c4]);
                const float4 hh = had128_sg(p, lane);
                *reinterpret_cast<float4*>(&sm[m][c4]) = make_float4(hh.x * sv.x, hh.y * sv.y, hh.z * sv.z, hh.w * sv.w);
            }
        }
        lds_barrier();

        for (uint32_t k = beg + tid; k < end; k += 256u) {
            const uint32_t item = a.items[k];
            const uint32_t col  = item & 127u;
            const uint32_t c    = (item >> 8) & 0xFFu;
            const uint32_t m    = item >> 16;
            a.cand_ids[static_cast<uint64_t>(m) * kHsCandCap + 256u + c] = __float_as_uint(sm[m][col]);
        }
        if (tid == 0u) s_task[slot ^ 1u] = nxt;  // published by the next top-of-loop barrier
        slot ^= 1u;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// [P16-W13] `MAGNETO_EXL3_HS_TOP16_W13` (default 1; "0" = W12b `k_exl3_hs_top16_rescore_dedup` + `kHsDdGridDef`):
//   1. `hs_exact_dot_rows_w13` masks `rmask` to `NR` bits and specializes single-row blocks (`kcnt == 1`) with
//      coalesced 16 B (`uint4`) `x_rot` loads on `kMul24` while keeping the 2-tiles-ahead trellis prefetch and
//      unrolled `NR` fallback (`vgpr_count=54..68` for `NR == 8`, `PRIV=0, VSP=0, SSP=0`, `global_inv=0`).
//   2. `k_exl3_hs_top16_rescore_dedup_w13` raises `__launch_bounds__(256, NR == 8u ? 4 : 2)` (`sm[8][128]` = 4 KiB
//      LDS) and skips `svh` loads on waves whose row bit is clear in `rmask`, while `hs_launch_top16_rescore` scales
//      `dd_grid` up to `kHsDdGridMax` (`503` blocks after `hs_dd_grid_sanitize`) so max CUs stay occupied without
//      `2048 +- 64` wave stall.
// Per-row `fdot2` / reduction / Hadamard order is identical to `hs_exact_dot_rows` -> 0-bit-diff.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t KB, bool kMul24>
__device__ __forceinline__ void hs_decode_tile_f16(uint32_t m0, uint32_t m1, const Mul1Lane& lm, uint32_t lane,
                                                   __half2 (&o)[4]) {
    if constexpr (kMul24) {
        uint32_t v[8];
        extract_mul1_states<KB>(m0, m1, lm, lane, v);
        o[0] = mul24_decode2_f16(v[0], v[1]);
        o[1] = mul24_decode2_f16(v[2], v[3]);
        o[2] = mul24_decode2_f16(v[4], v[5]);
        o[3] = mul24_decode2_f16(v[6], v[7]);
    } else {
        tile_decode_f16<KB, false>(m0, m1, lm, lane, o);
    }
}

template <bool kMul24>
__device__ __forceinline__ void hs_dot_row_f16_vec(const __half* xp, const __half2 (&o)[4], float& a0, float& a1) {
    if constexpr (kMul24) {
        const uint4 xu = *reinterpret_cast<const uint4*>(xp);
        a0             = fdot2(o[0], __builtin_bit_cast(__half2, xu.x), a0);
        a0             = fdot2(o[1], __builtin_bit_cast(__half2, xu.y), a0);
        a0             = fdot2(o[2], __builtin_bit_cast(__half2, xu.z), a0);
        a0             = fdot2(o[3], __builtin_bit_cast(__half2, xu.w), a0);
    } else {
        const __half2 xl = *reinterpret_cast<const __half2*>(xp);
        const __half2 xh = *reinterpret_cast<const __half2*>(xp + 8u);
        a0               = fdot2(o[0], xl, a0);
        a0               = fdot2(o[1], xh, a0);
        a1               = fdot2(o[2], xl, a1);
        a1               = fdot2(o[3], xh, a1);
    }
}

template <bool kMul24>
__device__ __forceinline__ void hs_dot_row_f16(const __half* xp, const __half2 (&o)[4], float& a0, float& a1) {
    if constexpr (kMul24) {
        a0 = fdot2(o[0], *reinterpret_cast<const __half2*>(xp), a0);
        a0 = fdot2(o[1], *reinterpret_cast<const __half2*>(xp + 2u), a0);
        a0 = fdot2(o[2], *reinterpret_cast<const __half2*>(xp + 4u), a0);
        a0 = fdot2(o[3], *reinterpret_cast<const __half2*>(xp + 6u), a0);
    } else {
        const __half2 xl = *reinterpret_cast<const __half2*>(xp);
        const __half2 xh = *reinterpret_cast<const __half2*>(xp + 8u);
        a0               = fdot2(o[0], xl, a0);
        a0               = fdot2(o[1], xh, a0);
        a1               = fdot2(o[2], xl, a1);
        a1               = fdot2(o[3], xh, a1);
    }
}

template <bool kMul24, uint32_t NR>
__device__ __forceinline__ void hs_reduce_store_row(float (&sm)[NR][128], uint32_t rw, uint32_t wave, uint32_t lane,
                                                    float a0, float a1) {
    if constexpr (kMul24) {
        mul24_col_reduce(a0, a1, lane);
    } else {
        a0 += __shfl_xor(a0, 1, 32);
        a0 += __shfl_xor(a0, 2, 32);
        a1 += __shfl_xor(a1, 1, 32);
        a1 += __shfl_xor(a1, 2, 32);
    }
    if ((lane & 3u) == 0u) {
        sm[rw][wave * 16u + (lane >> 2)]      = a0;
        sm[rw][wave * 16u + (lane >> 2) + 8u] = a1;
    }
}

template <uint32_t KB, bool kMul24, uint32_t NR>
__device__ __forceinline__ void hs_exact_dot_rows_w13(const __half* __restrict__ x_rot,
                                                      const uint32_t* __restrict__ trellis,
                                                      float (&sm)[NR][128],
                                                      uint32_t nb,
                                                      uint32_t K,
                                                      uint32_t N,
                                                      uint32_t rmask) {
    static_assert(NR >= 1u && NR <= kHsRows, "NR rows of one HeadScreen chunk");
    rmask &= (1u << NR) - 1u;
    if (rmask == 0u) {
        lds_barrier();
        return;
    }
    constexpr uint32_t NW   = 8u * KB;
    const uint32_t     tid  = threadIdx.x;
    const uint32_t     wave = tid >> 5;
    const uint32_t     lane = tid & 31u;
    const uint32_t     nt   = nb * 8u + wave;
    const uint32_t     NTc  = N >> 4;
    const uint32_t     KT   = K >> 4;
    const Mul1Lane     lm   = make_mul1_lane_map<KB>(lane);
    const uint32_t     r0l  = tile_lane_k0<kMul24>(lane);
    const uint64_t     tstr = static_cast<uint64_t>(NTc) * NW;
    const uint32_t*    tp   = trellis + static_cast<uint64_t>(nt) * NW;
    const __half*      xk   = x_rot + r0l;

    const uint32_t kcnt = static_cast<uint32_t>(__popc(rmask));
    if (kcnt == 1u) {
        const uint32_t r0 = static_cast<uint32_t>(__ffs(static_cast<int>(rmask)) - 1);
        float          a0 = 0.0f, a1 = 0.0f;
        uint32_t       am0, am1, bm0 = 0u, bm1 = 0u;
        load_tile_words<KB>(tp, lane, am0, am1);
        if (KT > 1u) load_tile_words<KB>(tp + tstr, lane, bm0, bm1);
        auto dot1 = [&](uint32_t m0, uint32_t m1, uint32_t koff) __attribute__((always_inline)) {
            __half2 o[4];
            hs_decode_tile_f16<KB, kMul24>(m0, m1, lm, lane, o);
            hs_dot_row_f16_vec<kMul24>(xk + (r0 * K + koff), o, a0, a1);
        };
        for (uint32_t i = 0u; i < KT; i += 2u) {
            uint32_t nam0 = 0u, nam1 = 0u, nbm0 = 0u, nbm1 = 0u;
            if (i + 2u < KT) load_tile_words<KB>(tp + static_cast<uint64_t>(i + 2u) * tstr, lane, nam0, nam1);
            if (i + 3u < KT) load_tile_words<KB>(tp + static_cast<uint64_t>(i + 3u) * tstr, lane, nbm0, nbm1);
            dot1(am0, am1, i * 16u);
            if (i + 1u < KT) dot1(bm0, bm1, (i + 1u) * 16u);
            am0 = nam0; am1 = nam1;
            bm0 = nbm0; bm1 = nbm1;
        }
        hs_reduce_store_row<kMul24, NR>(sm, r0, wave, lane, a0, a1);
    } else {
        float a0[NR], a1[NR];
#pragma unroll
        for (uint32_t rw = 0u; rw < NR; ++rw) {
            a0[rw] = 0.0f;
            a1[rw] = 0.0f;
        }
        uint32_t am0, am1, bm0 = 0u, bm1 = 0u;
        load_tile_words<KB>(tp, lane, am0, am1);
        if (KT > 1u) load_tile_words<KB>(tp + tstr, lane, bm0, bm1);
        auto dot_gen = [&](uint32_t m0, uint32_t m1, uint32_t koff) __attribute__((always_inline)) {
            __half2 o[4];
            hs_decode_tile_f16<KB, kMul24>(m0, m1, lm, lane, o);
#pragma unroll
            for (uint32_t rw = 0u; rw < NR; ++rw) {
                if (((rmask >> rw) & 1u) != 0u) {
                    hs_dot_row_f16<kMul24>(xk + (rw * K + koff), o, a0[rw], a1[rw]);
                }
            }
        };
        for (uint32_t i = 0u; i < KT; i += 2u) {
            uint32_t nam0 = 0u, nam1 = 0u, nbm0 = 0u, nbm1 = 0u;
            if (i + 2u < KT) load_tile_words<KB>(tp + static_cast<uint64_t>(i + 2u) * tstr, lane, nam0, nam1);
            if (i + 3u < KT) load_tile_words<KB>(tp + static_cast<uint64_t>(i + 3u) * tstr, lane, nbm0, nbm1);
            dot_gen(am0, am1, i * 16u);
            if (i + 1u < KT) {
                dot_gen(bm0, bm1, (i + 1u) * 16u);
            }
            am0 = nam0; am1 = nam1;
            bm0 = nbm0; bm1 = nbm1;
        }
#pragma unroll
        for (uint32_t rw = 0u; rw < NR; ++rw) {
            if (((rmask >> rw) & 1u) != 0u) {
                hs_reduce_store_row<kMul24, NR>(sm, rw, wave, lane, a0[rw], a1[rw]);
            }
        }
    }
    lds_barrier();
}

template <uint32_t KB, bool kMul24, uint32_t NR>
__global__ __launch_bounds__(256, (NR == 8u ? 4 : 2))
void k_exl3_hs_top16_rescore_dedup_w13(const __half* __restrict__ x_rot,
                                       const uint32_t* __restrict__ trellis,
                                       const __half* __restrict__ svh,
                                       const HsTop16DdArgs a) {
    static_assert(NR == 8u || NR == kHsRows, "NR in {8, 16}");
    __shared__ __attribute__((aligned(16))) float sm[NR][128];
    __shared__ uint32_t s_task[2];

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t K       = a.K;
    const uint32_t V       = a.V;
    const uint32_t n_tasks = a.dd_cur[1];

    if (tid == 0u) {
        const uint32_t t = atomicAdd(a.dd_cur, 1u);
        s_task[0]        = (t < n_tasks) ? t : kHsNoId;
    }
    uint32_t slot = 0u;
    for (;;) {
        lds_barrier();  // publishes s_task[slot]; orders the previous task's scatter reads of `sm` before this task's writes
        const uint32_t u = s_task[slot];
        if (u == kHsNoId) break;  // block-uniform: queue drained

        uint32_t nxt = kHsNoId;  // thread 0 only: next unique-block index (consumed after this block dot)
        if (tid == 0u) {
            const uint32_t t = atomicAdd(a.dd_cur, 1u);
            nxt              = (t < n_tasks) ? t : kHsNoId;
        }

        const uint32_t task  = a.tasks[u];
        const uint32_t ow    = a.offs[u];
        const uint32_t nb    = task & 0xFFFFu;
        const uint32_t rmask = task >> 16;
        const uint32_t beg   = ow >> 16;
        const uint32_t end   = beg + (ow & 0xFFFFu);
        hs_exact_dot_rows_w13<KB, kMul24, NR>(x_rot, trellis, sm, nb, K, V, rmask);  // ends with a barrier

        // Wave w finishes rows w (and w + 8): Hadamard + svh in place, only on the lanes' own 4 floats (no cross-wave hazard).
        const uint32_t c4      = lane * 4u;
        const bool     need_sv = (((rmask >> wave) & 1u) != 0u) || (NR == 16u && (((rmask >> (wave + 8u)) & 1u) != 0u));
        if (need_sv) {  // wave-uniform
            const float4 sv = ld_f16x4(svh + nb * 128u + c4);
#pragma unroll
            for (uint32_t h = 0u; h < NR / 8u; ++h) {
                const uint32_t m = wave + 8u * h;
                if (((rmask >> m) & 1u) != 0u) {  // wave-uniform
                    const float4 p  = *reinterpret_cast<const float4*>(&sm[m][c4]);
                    const float4 hh = had128_sg(p, lane);
                    *reinterpret_cast<float4*>(&sm[m][c4]) = make_float4(hh.x * sv.x, hh.y * sv.y, hh.z * sv.z, hh.w * sv.w);
                }
            }
        }
        lds_barrier();

        for (uint32_t k = beg + tid; k < end; k += 256u) {
            const uint32_t item = a.items[k];
            const uint32_t col  = item & 127u;
            const uint32_t c    = (item >> 8) & 0xFFu;
            const uint32_t m    = item >> 16;
            a.cand_ids[static_cast<uint64_t>(m) * kHsCandCap + 256u + c] = __float_as_uint(sm[m][col]);
        }
        if (tid == 0u) s_task[slot ^ 1u] = nxt;  // published by the next top-of-loop barrier
        slot ^= 1u;
    }
}

// `NJ` = 32-slot rows per lane: 2 for the 64-wide 4-bit rescore (identical op sequence to the original two-register
// version), 8 for the 2-bit rescore (up to 256 slots; slots >= `n_resc` are masked to "none").
template <uint32_t NJ>
__global__ __launch_bounds__(32, 4)
void k_exl3_hs_top16_finish(HsWs ws, int32_t* __restrict__ out_ids, float* __restrict__ out_vals, uint32_t n_resc) {
    const uint32_t        m     = blockIdx.x;
    const uint32_t        lane  = threadIdx.x;
    const uint32_t* const cands = ws.cand_ids + static_cast<uint64_t>(m) * kHsCandCap;

    uint32_t cid[NJ], cvb[NJ];
#pragma unroll
    for (uint32_t j = 0u; j < NJ; ++j) {
        const uint32_t slot = lane + 32u * j;
        const bool     ok   = slot < n_resc;
        cid[j] = ok ? cands[slot] : kHsNoId;
        cvb[j] = ok ? cands[256u + slot] : kHsNanBits;
    }
    int32_t* oi  = out_ids  + static_cast<uint64_t>(m) * 16u;
    float*   ov  = out_vals + static_cast<uint64_t>(m) * 16u;
#pragma unroll
    for (uint32_t it = 0u; it < 16u; ++it) {
        uint32_t bb = cvb[0];
        uint32_t bi = cid[0];
#pragma unroll
        for (uint32_t j = 1u; j < NJ; ++j) {
            if (ink_argmax_better(__uint_as_float(cvb[j]), cid[j], __uint_as_float(bb), bi)) {
                bb = cvb[j];
                bi = cid[j];
            }
        }
        hs_wave_argmax(bb, bi);
        bb = static_cast<uint32_t>(__shfl(static_cast<int>(bb), 0));
        bi = static_cast<uint32_t>(__shfl(static_cast<int>(bi), 0));
        if (lane == 0u) {
            oi[it] = (bi == kHsNoId) ? 0 : static_cast<int32_t>(bi);
            ov[it] = (bi == kHsNoId) ? -3.0e38f : __uint_as_float(bb);
        }
        if (bi != kHsNoId) {
#pragma unroll
            for (uint32_t j = 0u; j < NJ; ++j) {
                if (cid[j] == bi) { cvb[j] = kHsNanBits; cid[j] = kHsNoId; }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host Helpers
// ---------------------------------------------------------------------------------------------------------------

// [P29-W5] Top-16 finish dispatch. `nj == 0` = production bucket NJ = ceil(n_resc / 32) rounded up to {2, 3, 4, 8}
// (n_resc <= 64 -> <2u>, <= 96 -> <3u>, <= 128 -> <4u>, else <8u>; was <2u> / <8u> only, so 65..128 paid the 256-slot
// scan). `nj in {2, 3, 4, 8}` forces that instantiation (tests). Slots >= n_resc are masked to "none" and
// `ink_argmax_better` is a strict total order, so every NJ with 32 * NJ >= n_resc yields bit-identical `[M, 16]` ids /
// values. Returns false (nothing launched) when the forced NJ cannot cover n_resc or is not instantiated.
bool hs_launch_top16_finish(hipStream_t s, const HsWs& ws, uint32_t M, uint32_t n_resc, uint32_t nj,
                            int32_t* out_ids, float* out_vals) {
    if (nj == 0u) nj = (n_resc <= 64u) ? 2u : (n_resc <= 96u) ? 3u : (n_resc <= 128u) ? 4u : 8u;
    if (32u * nj < n_resc) return false;
    switch (nj) {
    case 2u:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_top16_finish<2u>), dim3(M), dim3(32), 0, s, ws, out_ids, out_vals, n_resc);
        return true;
    case 3u:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_top16_finish<3u>), dim3(M), dim3(32), 0, s, ws, out_ids, out_vals, n_resc);
        return true;
    case 4u:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_top16_finish<4u>), dim3(M), dim3(32), 0, s, ws, out_ids, out_vals, n_resc);
        return true;
    case 8u:
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_top16_finish<8u>), dim3(M), dim3(32), 0, s, ws, out_ids, out_vals, n_resc);
        return true;
    default:
        return false;
    }
}

uint32_t hs_screen_blocks(uint32_t V) noexcept {
    uint32_t nb = (V + 63u) / 64u;
    nb = (nb > kHsScreenBlkMax) ? kHsScreenBlkMax : nb;
    nb = (nb == 0u) ? 1u : nb;
    nb = avoid_2048_wave_stall(nb, 1u, 256u);
    return (nb > kHsSeedCap) ? kHsSeedCap : nb;
}

uint32_t hs_group_bucket(uint32_t G) noexcept {
    return (G <= 32u) ? 1u : (G <= 64u) ? 2u : (G <= 128u) ? 4u : 8u;
}

uint32_t hs_wmma_min_m() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* e = std::getenv("MAGNETO_EXL3_HS_WMMA_MIN_M");
        if (e == nullptr || *e == '\0') return 4u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(e, &end, 10);
        if (end == e) return 4u;
        return (x > 1000ul) ? 1000u : static_cast<uint32_t>(x);
    }();
    return v;
}

// [P14-W3] `MAGNETO_EXL3_HS_WMMA_DIRECT` (default 1): 4-bit WMMA screens (`k_exl3_hs_screen_wmma`,
// `k_exl3_hs_top16_wmma`) use the direct-register main loop; `0` selects the legacy LDS-transpose `_lds` twins
// (bit-identical results). Unlike the other switches it is read on EVERY launch (one `getenv`, negligible next to the
// launch itself) so tests can A/B both kernels in one process with `setenv`; never flip it while a captured HipGraph
// that contains a HeadScreen launch is alive (the graph keeps the kernel it was captured with).
bool hs_wmma_direct_enabled() noexcept {
    const char* e = std::getenv("MAGNETO_EXL3_HS_WMMA_DIRECT");
    return !(e != nullptr && e[0] == '0');
}

// [P15-W3] `MAGNETO_EXL3_HS_OPT` (default 0 = off; "1" opts in): the OPT kernels `k_exl3_hs_screen_wmma_opt<JM>`,
// `k_exl3_hs_top16_wmma_opt<JM>` (whenever the direct-register main loop is selected) and
// `k_exl3_hs_rescore_dedup_p1_x_pf<.., NR>` (cross-row dedup rescore). Bit-identical results either way. Read ONCE per
// process (HipGraph-capture invariant); `exl3_hs_set_opt_override_for_test` overrides it (host-side, between launches,
// never while a captured graph containing a HeadScreen launch is alive).
std::atomic<int> g_hs_opt_override{-1};  // -1 = env/default, 0 = off, 1 = on

bool hs_opt_enabled() noexcept {
    const int o = g_hs_opt_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool v = []() {
        const char* e = std::getenv("MAGNETO_EXL3_HS_OPT");
        return (e != nullptr && e[0] == '1');
    }();
    return v;
}

std::atomic<int> g_hs_tuned_override{-1};

bool hs_wmma_tuned_enabled() noexcept {
    const int o = g_hs_tuned_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;  // MAGNETO_EXL3_HS_WMMA_TUNED (default 1): JM-trimmed direct kernels
    static const bool v = []() {
        const char* e = std::getenv("MAGNETO_EXL3_HS_WMMA_TUNED");
        return !(e != nullptr && e[0] == '0');
    }();
    return v;
}

// [P16-W3] `MAGNETO_EXL3_HS_WMMA_V2` (default 1; "0" = the [P14-W3] direct kernel): the 4-bit WMMA bound screen
// (`hs_launch_screen`, M >= 4) runs `k_exl3_hs_screen_wmma_v2<JM>` (uint4 weight loads + half-wave exchange, double-buffered
// weights and activations). Bit-identical `u_buf`, seeds and outputs either way. Precedence in `hs_launch_screen`:
// WMMA_DIRECT=0 (`_lds` twin) > HS_OPT=1 (OPT kernel) > WMMA_V2 (default) > the [P14-W3] direct kernel. Read ONCE per process
// (HipGraph-capture invariant); the test override (-1 = env/default, 0 = off, 1 = on) is host-side only and must not be
// flipped while a captured graph containing a HeadScreen launch is alive.
std::atomic<int> g_hs_v2_override{-1};

bool hs_wmma_v2_enabled() noexcept {
    const int o = g_hs_v2_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool v = []() {
        const char* e = std::getenv("MAGNETO_EXL3_HS_WMMA_V2");
        return !(e != nullptr && e[0] == '0');
    }();
    return v;
}

// [P16-W10] `MAGNETO_EXL3_HS_SCREEN_W10` (default 0 since P16-W11, opt-in "1"; off = `k_exl3_hs_screen_wmma_v2`): `Mact <= 8` chunks of the V2 bound screen
// run `k_exl3_hs_screen_wmma_w10` (activation panel staged once in LDS). Bit-identical `u_buf` / seeds / outputs. Read ONCE per
// process (HipGraph-capture invariant); the test override is host-side only (-1 = env/default, 0 = off, 1 = on).
std::atomic<int> g_hs_w10_override{-1};

bool hs_screen_w10_enabled() noexcept {
    const int o = g_hs_w10_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool v = []() {
        const char* e = std::getenv("MAGNETO_EXL3_HS_SCREEN_W10");
        return e != nullptr && e[0] == '1';  // [P16-W11] opt-in: W10 screen (591.9us) is slower than wmma_v2 (556.6us)
    }();
    return v;
}

// [P21-W2] `MAGNETO_EXL3_HS_OCC_P21` (default 1; "0" = `k_exl3_hs_screen_wmma_v2`): the V2 bound-screen branch of `hs_launch_screen` runs
// the register-lean `k_exl3_hs_screen_wmma_p21<JM>` (same JM choice, same grid). Bit-identical `u_buf` / seeds / outputs. Read ONCE per
// process (HipGraph-capture invariant); the atomic test override is host-side only (-1 = env/default, 0 = off, > 0 = on).
std::atomic<int>      g_hs_occ_p21_override{-1};
std::atomic<uint64_t> g_hs_occ_p21_launches{0u};

bool hs_occ_p21_enabled() noexcept {
    const int o = g_hs_occ_p21_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool v = []() {
        const char* e = std::getenv("MAGNETO_EXL3_HS_OCC_P21");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}

uint32_t hs_pick_mt(uint32_t mc, uint32_t K) noexcept {
    if (mc >= hs_wmma_min_m() && (K & 127u) == 0u && K <= 2048u && mc <= 16u) return 16u;
    if (mc >= 2u && K <= 4096u) return 4u;
    return 1u;
}

template <int MT, int NI>
void hs_launch_screen_t(hipStream_t s, uint32_t nb, const HsScreenArgs& a) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_screen<MT, NI>), dim3(nb), dim3(256), 0, s, a);
}

void hs_launch_screen2_m1(hipStream_t s, uint32_t ni, uint32_t nb, const HsScreenArgs& a) {
    if (ni <= 1u)      hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs2_screen_m1<1>), dim3(nb), dim3(256), 0, s, a);
    else if (ni == 2u) hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs2_screen_m1<2>), dim3(nb), dim3(256), 0, s, a);
    else if (ni == 4u) hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs2_screen_m1<4>), dim3(nb), dim3(256), 0, s, a);
    else               hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs2_screen_m1<8>), dim3(nb), dim3(256), 0, s, a);
}

void hs_launch_screen(hipStream_t s, uint32_t mt, uint32_t ni, uint32_t nb, const HsScreenArgs& a) {
    if (a.Mact >= hs_wmma_min_m() && (a.K & 127u) == 0u && a.K <= 2048u && a.Mact <= 16u) {
        // Precedence: WMMA_DIRECT=0 forces the legacy `_lds` twin; otherwise OPT (opt-in HS_OPT=1) or the [P14-W3] direct kernel.
        // Same grid `nb` for all three (per-block seeds are indexed by blockIdx.x).
        if (!hs_wmma_direct_enabled()) {
            hipLaunchKernelGGL(k_exl3_hs_screen_wmma_lds, dim3(nb), dim3(256), 0, s, a);
        } else if (hs_opt_enabled()) {
            if (a.Mact <= 4u) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_screen_wmma_opt<4u>), dim3(nb), dim3(256), 0, s, a);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_screen_wmma_opt<8u>), dim3(nb), dim3(256), 0, s, a);
            }
        } else if (hs_wmma_v2_enabled() && hs_screen_w10_enabled() && a.Mact <= 8u) {  // [P16-W10] LDS-staged activations
            if (a.Mact <= 4u && hs_wmma_tuned_enabled()) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_screen_wmma_w10<4u>), dim3(nb), dim3(256), 0, s, a);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_screen_wmma_w10<8u>), dim3(nb), dim3(256), 0, s, a);
            }
        } else if (hs_wmma_v2_enabled() && hs_occ_p21_enabled()) {  // [P21-W2] register-lean V2 twin (default)
            if (a.Mact <= 4u && hs_wmma_tuned_enabled()) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_screen_wmma_p21<4u>), dim3(nb), dim3(256), 0, s, a);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_screen_wmma_p21<8u>), dim3(nb), dim3(256), 0, s, a);
            }
            g_hs_occ_p21_launches.fetch_add(1u, std::memory_order_relaxed);
        } else if (hs_wmma_v2_enabled()) {  // [P16-W3] V2; WMMA_V2=0 = the [P14-W3] kernel below
            if (a.Mact <= 4u && hs_wmma_tuned_enabled()) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_screen_wmma_v2<4u>), dim3(nb), dim3(256), 0, s, a);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_screen_wmma_v2<8u>), dim3(nb), dim3(256), 0, s, a);
            }
        } else {
            if (a.Mact <= 4u && hs_wmma_tuned_enabled()) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_screen_wmma<4u>), dim3(nb), dim3(256), 0, s, a);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_screen_wmma<8u>), dim3(nb), dim3(256), 0, s, a);
            }
        }
        return;
    }
    if (mt == 4u) {
        if (ni <= 1u)      hs_launch_screen_t<4, 1>(s, nb, a);
        else if (ni == 2u) hs_launch_screen_t<4, 2>(s, nb, a);
        else               hs_launch_screen_t<4, 4>(s, nb, a);
    } else {
        if (ni <= 1u)      hs_launch_screen_t<1, 1>(s, nb, a);
        else if (ni == 2u) hs_launch_screen_t<1, 2>(s, nb, a);
        else if (ni == 4u) hs_launch_screen_t<1, 4>(s, nb, a);
        else               hs_launch_screen_t<1, 8>(s, nb, a);
    }
}

template <uint32_t KB, bool kMul24>
void hs_launch_exact_evals(hipStream_t s, uint32_t mc, const __half* xr, const uint32_t* tr, const __half* svh,
                           const HsWs& ws, uint32_t K, uint32_t V, uint32_t m_off, uint32_t fb_blks) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_eval_top8<KB, kMul24>), dim3(kHsTopSeeds, mc), dim3(256), 0, s, xr, tr,
                       svh, ws, K, V, m_off);
    (void)fb_blks;
}

// Candidate filter: plain `u >= seed` append (4-bit screens) or 2-bit -> 4-bit hierarchical refine.
// `mark_u4` (dedup rescore only) makes the refine filter leave the plain-filter membership predicate in `u_buf`.
// [P29-W2] `use_filter_seed` (cross-rank exchange active for this chunk): threshold = `ws.filter_seed_bits` instead of the local seed.
void hs_launch_filter(hipStream_t s, uint32_t fx, uint32_t mc, const HsWs& ws, uint32_t V, uint32_t Vp, bool refine,
                      uint32_t ni, const HsScreenArgs& a4, uint32_t mark_u4, uint32_t use_filter_seed) {
    if (!refine) {
        // [P14-W3b] `mark_u4` == "dedup rescore active" == candidate-list overflow is tolerated (no `late_fb`).
        hipLaunchKernelGGL(k_exl3_hs_filter, dim3(fx, mc), dim3(256), 0, s, ws, V, Vp, mark_u4, use_filter_seed);
    } else if (ni <= 1u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_filter_refine4<1>), dim3(fx, mc), dim3(256), 0, s, a4, ws,
                           mark_u4, use_filter_seed);
    } else if (ni == 2u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_filter_refine4<2>), dim3(fx, mc), dim3(256), 0, s, a4, ws,
                           mark_u4, use_filter_seed);
    } else if (ni == 4u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_filter_refine4<4>), dim3(fx, mc), dim3(256), 0, s, a4, ws,
                           mark_u4, use_filter_seed);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_filter_refine4<8>), dim3(fx, mc), dim3(256), 0, s, a4, ws,
                           mark_u4, use_filter_seed);
    }
}

// [P29-W2] `MAGNETO_EXL3_HS_P2P_SEED_P29W2` (default 1; exactly "0" disables): cross-rank seed-threshold exchange of
// `launch_exl3_hs_pipeline` (only with a valid `Exl3HsP2PSeed`). Read ONCE per process (HipGraph-capture invariant); the atomic test
// override is host-side only (-1 = env/default, 0 = off, != 0 = on).
std::atomic<int>      g_hs_p2p_seed_p29w2_override{-1};
std::atomic<uint64_t> g_hs_p2p_seed_p29w2_launches{0u};

bool hs_p2p_seed_p29w2_enabled() noexcept {
    const int o = g_hs_p2p_seed_p29w2_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool v = []() {
        const char* e = std::getenv("MAGNETO_EXL3_HS_P2P_SEED_P29W2");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

// [P29-W2] Exchange launch (graph-invariant: every argument is a fixed device address or a launch-time constant).
void hs_launch_p2p_seed_max(hipStream_t s, uint32_t mc, const HsWs& ws, const Exl3HsP2PSeed& p) {
    HsP2PSeedArgs a{};
    a.need_fb          = ws.need_fb;
    a.eval_bits        = ws.eval_bits;
    a.eval_ids         = ws.eval_ids;
    a.filter_seed_bits = ws.filter_seed_bits;
    a.local_seed_buf   = p.local_seed_buf;
    a.peer_seed_buf    = p.peer_seed_buf;
    a.local_flag       = p.local_flag;
    a.peer_flag        = p.peer_flag;
    a.seq_dev          = p.seq_dev;
    a.spin_limit       = p.spin_limit;
    a.max_rows         = p.max_rows;
    a.mc               = mc;
    hipLaunchKernelGGL(k_exl3_hs_p2p_seed_max, dim3(1), dim3(32), 0, s, a);
    g_hs_p2p_seed_p29w2_launches.fetch_add(1u, std::memory_order_relaxed);
}

// [P28] `MAGNETO_EXL3_HS_MALL_P28` (default 0 opt-in after A/B pruning; non-empty != "0" enables): FP16 round-up `u_buf` + the single-pass rescore
// `k_exl3_hs_rescore_p28`. Read ONCE per process (HipGraph-capture invariant); the atomic test override is host-side only
// (-1 = env/default, 0 = off, > 0 = on).
std::atomic<int>      g_hs_mall_p28_override{-1};
std::atomic<uint64_t> g_hs_p28_rescore_launches{0u};

bool hs_mall_p28_enabled() noexcept {
    const int o = g_hs_mall_p28_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool v = []() {
        const char* e = std::getenv("MAGNETO_EXL3_HS_MALL_P28");
        return e != nullptr && e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

// [P28] Single-pass rescore launch (`dd_grid` = the process-constant dedup grid, so the captured launch never changes).
// [P29-W2] `thr_bits` = the filters' candidate threshold (membership only); the fallback merge keeps the local `seed_bits / seed_uid`.
template <uint32_t KB, bool kMul24>
void hs_launch_rescore_p28(hipStream_t s, uint32_t mc, const __half* xr_c, const uint32_t* tr, const __half* svh, const HsWs& ws,
                           int32_t* ids_c, uint32_t* vals_c, uint32_t K, uint32_t V, uint32_t Vp, uint32_t dd_grid,
                           const uint32_t* thr_bits) {
    HsP28Args pa{};
    pa.need_fb   = ws.need_fb;
    pa.late_fb   = ws.late_fb;
    pa.dd_bflag  = ws.dd_bflag;
    pa.seed_bits = ws.seed_bits;
    pa.seed_uid  = ws.seed_uid;
    pa.filter_seed_bits = thr_bits;
    pa.u_buf     = ws.u_buf;
    pa.dd_cur    = ws.dd_cur;
    pa.dd_cnt    = ws.dd_cnt;
    pa.dd_bits   = ws.dd_bits;
    pa.dd_uid    = ws.dd_uid;
    pa.out_ids   = ids_c;
    pa.out_vals  = vals_c;
    pa.mc        = mc;
    pa.K         = K;
    pa.V         = V;
    pa.Vp        = Vp;
    pa.u16       = ws.u16;
    if (mc <= 8u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_rescore_p28<KB, kMul24, 8u>), dim3(dd_grid), dim3(256), 0, s, xr_c, tr, svh,
                           pa);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_rescore_p28<KB, kMul24, kHsRows>), dim3(dd_grid), dim3(256), 0, s, xr_c, tr,
                           svh, pa);
    }
    g_hs_p28_rescore_launches.fetch_add(1u, std::memory_order_relaxed);
}

// `dd_grid != 0`: [12-9A] compact -> flat dedup rescore (`dim3(dd_grid)`) -> per-row reduce ([P28] `p28`: ONE single-pass launch).
// `dd_grid == 0`: legacy per-candidate rescore. Every grid here is a launch-time constant (`mc`, V and the process-wide modes only), so
// the launch sequence is identical on every step of a captured HipGraph; counts, the cursor and the P28 ticket live in `HsWs`.
// [P29-W2] `use_filter_seed` (cross-rank exchange active for this chunk): every rescore's candidate-MEMBERSHIP threshold is
// `ws.filter_seed_bits` (the exact threshold the filter used); every final seed merge (`dedup_p2`, `p2`, the P28 last arriver) keeps the
// LOCAL `ws.seed_bits / seed_uid`. The legacy per-candidate rescore reads the filtered `cand_ids` directly (no threshold needed).
template <uint32_t KB, bool kMul24>
void hs_launch_exact_rescore(hipStream_t s, uint32_t mc, const __half* xr, const uint32_t* tr, const __half* svh,
                             const HsWs& ws, int32_t* ids_c, uint32_t* vals_c, uint32_t K, uint32_t V, uint32_t Vp,
                             uint32_t m_off, uint32_t fb_blks, uint32_t dd_grid, bool xrow, bool p28, bool use_filter_seed) {
    const uint32_t* const thr_bits = use_filter_seed ? ws.filter_seed_bits : ws.seed_bits;
    if (dd_grid != 0u && p28) {
        hs_launch_rescore_p28<KB, kMul24>(s, mc, xr + static_cast<uint64_t>(m_off) * K, tr, svh, ws, ids_c, vals_c, K, V, Vp,
                                          dd_grid, thr_bits);
    } else if (dd_grid != 0u) {
        if (xrow) { // [P13-W2] cross-row block dedup: ONE decode per unique block for all rows holding a candidate in it
            hipLaunchKernelGGL(k_exl3_hs_rescore_compact_x, dim3(1), dim3(256), 0, s, ws, V, mc);
            HsDedupXArgs xa{};
            xa.seed_bits = thr_bits;  // membership threshold only
            xa.dd_cur    = ws.dd_cur;
            xa.dd_tasks  = ws.dd_tasks;
            xa.dd_bits   = ws.dd_bits;
            xa.dd_uid    = ws.dd_uid;
            xa.u_buf     = ws.u_buf;
            xa.mc        = mc;
            xa.K         = K;
            xa.V         = V;
            xa.Vp        = Vp;
            xa.u16       = ws.u16;
            const __half* const xr_c = xr + static_cast<uint64_t>(m_off) * K;
            if (!hs_opt_enabled()) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_rescore_dedup_p1_x<KB, kMul24>), dim3(dd_grid), dim3(256), 0,
                                   s, xr_c, tr, svh, xa);
            } else if (mc <= 8u) {  // [P15-W3] task prefetch + 8-row accumulators
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_rescore_dedup_p1_x_pf<KB, kMul24, 8u>), dim3(dd_grid),
                                   dim3(256), 0, s, xr_c, tr, svh, xa);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_rescore_dedup_p1_x_pf<KB, kMul24, kHsRows>), dim3(dd_grid),
                                   dim3(256), 0, s, xr_c, tr, svh, xa);
            }
        } else {
            const uint32_t seg = hs_dd_seg(V);
            hipLaunchKernelGGL(k_exl3_hs_rescore_compact, dim3(mc), dim3(256), 0, s, ws, V, seg);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_rescore_dedup_p1<KB, kMul24>), dim3(dd_grid), dim3(256), 0, s,
                               xr, tr, svh, ws, K, V, Vp, m_off, mc, seg, thr_bits);
        }
        hipLaunchKernelGGL(k_exl3_hs_rescore_dedup_p2, dim3(mc), dim3(256), 0, s, ws, ids_c, vals_c, dd_grid);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_rescore_p1<KB, kMul24>), dim3(kHsRescoreBlks, mc), dim3(256), 0, s,
                           xr, tr, svh, ws, K, V, m_off);
        hipLaunchKernelGGL(k_exl3_hs_rescore_p2, dim3(mc), dim3(64), 0, s, ws, ids_c, vals_c);
    }
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_fallback_p1<KB, kMul24>), dim3(fb_blks, mc), dim3(256), 0, s, xr, tr,
                       svh, ws, V, K, m_off);
    hipLaunchKernelGGL(k_exl3_hs_fallback_p2, dim3(mc), dim3(128), 0, s, ws, ids_c, vals_c, fb_blks);
}

// [P16-W10] `MAGNETO_EXL3_HS_TOP16_DEDUP` (default 1; "0" = per-candidate `k_exl3_hs_top16_rescore_blocks`). Read ONCE per
// process (HipGraph-capture invariant); the test override is host-side only (-1 = env/default, 0 = off, 1 = on).
std::atomic<int> g_hs_top16_dedup_override{-1};

bool hs_top16_dedup_enabled() noexcept {
    const int o = g_hs_top16_dedup_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool v = []() {
        const char* e = std::getenv("MAGNETO_EXL3_HS_TOP16_DEDUP");
        return !(e != nullptr && e[0] == '0');
    }();
    return v;
}

// [P16-W13] `MAGNETO_EXL3_HS_TOP16_W13` (default 0, opt-in "1"; `0` = W12b `k_exl3_hs_top16_rescore_dedup`). Read ONCE per
// process (HipGraph-capture invariant); the test override is host-side only (-1 = env/default, 0 = off, 1 = on).
std::atomic<int> g_hs_top16_w13_override{-1};

bool hs_top16_w13_enabled() noexcept {
    const int o = g_hs_top16_w13_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool v = []() {
        const char* e = std::getenv("MAGNETO_EXL3_HS_TOP16_W13");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return v;
}

uint32_t hs_dd_grid_sanitize(uint32_t g) noexcept;  // defined below (steps out of the 2048 k +- 64 wave stall bands)

// [P29-W4] `MAGNETO_EXL3_HS_TOP16_FUSE_P29W4` (pruned to opt-in default 0 after A/B; non-empty non-'0' opts in). Read ONCE per
// process (HipGraph-capture invariant); the test override is host-side only (-1 = env/default, 0 = off, other = on). The counter
// is the number of P29W4 kernel enqueues (pick + sort / sort_compact; a captured graph counts its launches once, at capture).
std::atomic<int>      g_hs_top16_fuse_p29w4_override{-1};
std::atomic<uint64_t> g_hs_top16_fuse_p29w4_launches{0u};

bool hs_top16_fuse_p29w4_enabled() noexcept {
    const int o = g_hs_top16_fuse_p29w4_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool v = []() {
        const char* e = std::getenv("MAGNETO_EXL3_HS_TOP16_FUSE_P29W4");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}

// The cross-row dedup top-16 rescore (`*_dedup_compact` -> `k_exl3_hs_top16_rescore_dedup[_w13]`) runs for (M, V, n_resc).
bool hs_top16_dd_applies(uint32_t M, uint32_t V, uint32_t n_resc) noexcept {
    return hs_top16_dedup_enabled() && M >= 2u && M <= kHsRows && (V >> 7) <= kHsTop16DdBlks && n_resc <= kHsTop16PoolMax;
}

HsTop16DdArgs hs_top16_dd_args(const HsWs& ws, uint32_t M, uint32_t n_resc, uint32_t K, uint32_t V) noexcept {
    HsTop16DdArgs da{};
    da.cand_ids = ws.cand_ids;
    da.tasks    = ws.seed_ids;     // dead in the top-16 path (16 x 512 words)
    da.offs     = ws.seed_approx;  // dead in the top-16 path
    da.items    = ws.dd_bits;      // dead in the top-16 path
    da.dd_cur   = ws.dd_cur;
    da.M        = M;
    da.n_resc   = n_resc;
    da.K        = K;
    da.V        = V;
    return da;
}

// Top-16 candidate selection after the approximate screen: pick (240-candidate pool), sort to the best `n_resc` when
// `n_resc < 240`, and -- P29W4 with `dd` -- the dedup worklist in the SAME launch as the sort. Returns true iff the dedup
// worklist was built here (the rescore launcher then skips `k_exl3_hs_top16_dedup_compact`).
bool hs_top16_select(hipStream_t s, const HsWs& ws, uint32_t M, uint32_t V, uint32_t Vp, uint32_t n_resc, bool dd, bool fuse) {
    const uint32_t num_cands = kHsTop16PoolMax;
    const bool     do_sort   = n_resc < num_cands;  // 240: no sort (the finish kernel ranks the exact values anyway)
    if (!fuse) {
        hipLaunchKernelGGL(k_exl3_hs_top16_pick, dim3(kHsTop16Blks, M), dim3(256), 0, s, ws, V, Vp);
        if (do_sort) hipLaunchKernelGGL(k_exl3_hs_top16_sort, dim3(M), dim3(256), 0, s, ws, num_cands, n_resc);
        return false;
    }
    hipLaunchKernelGGL(k_exl3_hs_top16_pick_p29w4, dim3(kHsTop16Blks, M), dim3(256), 0, s, ws, V, Vp);
    uint64_t n_launch = 1u;
    bool     built    = false;
    if (dd) {
        const HsTop16DdArgs da = hs_top16_dd_args(ws, M, n_resc, 0u, V);  // K is not read by the compaction
        hipLaunchKernelGGL(k_exl3_hs_top16_sort_compact_p29w4, dim3(1), dim3(256), 0, s, da, num_cands, do_sort ? 1u : 0u);
        ++n_launch;
        built = true;
    } else if (do_sort) {
        hipLaunchKernelGGL(k_exl3_hs_top16_sort_p29w4, dim3(M), dim3(32), 0, s, ws, num_cands, n_resc);
        ++n_launch;
    }
    g_hs_top16_fuse_p29w4_launches.fetch_add(n_launch, std::memory_order_relaxed);
    return built;
}

template <uint32_t KB, bool kMul24>
void hs_launch_top16_rescore(hipStream_t s, uint32_t M, const __half* xr, const uint32_t* tr, const __half* svh,
                             const HsWs& ws, uint32_t K, uint32_t V, uint32_t n_resc, bool dd, bool dd_built) {
    if (dd) {
        const HsTop16DdArgs da = hs_top16_dd_args(ws, M, n_resc, K, V);
        if (!dd_built) hipLaunchKernelGGL(k_exl3_hs_top16_dedup_compact, dim3(1), dim3(256), 0, s, da);
        // At most min(M * n_resc, V / 128) unique blocks. A grid >= that runs one block per task with no overflow pops; a
        // smaller one pulls the rest off the cursor. Both are launch-time constants of (M, V, n_resc).
        const uint32_t max_tasks = std::min<uint32_t>(M * n_resc, V >> 7);
        if (hs_top16_w13_enabled()) {
            const uint32_t grid = hs_dd_grid_sanitize(std::min<uint32_t>(max_tasks, kHsDdGridMax));
            if (M <= 8u) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_top16_rescore_dedup_w13<KB, kMul24, 8u>), dim3(grid),
                                   dim3(256), 0, s, xr, tr, svh, da);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_top16_rescore_dedup_w13<KB, kMul24, kHsRows>), dim3(grid),
                                   dim3(256), 0, s, xr, tr, svh, da);
            }
        } else {
            const uint32_t grid = hs_dd_grid_sanitize(std::min<uint32_t>(max_tasks, kHsDdGridDef));
            if (M <= 8u) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_top16_rescore_dedup<KB, kMul24, 8u>), dim3(grid),
                                   dim3(256), 0, s, xr, tr, svh, da);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_top16_rescore_dedup<KB, kMul24, kHsRows>), dim3(grid),
                                   dim3(256), 0, s, xr, tr, svh, da);
            }
        }
        return;
    }
    // 64 x M x 8 waves is a multiple of 2048 for M in {4, 8, 16}: pad x out of the dispatch-stall band
    // (`avoid_2048_wave_stall` handles every `n_resc`, e.g. 240 x 16 x 8 = 30720 = 15 x 2048).
    const uint32_t gx = avoid_2048_wave_stall(n_resc, M, 256u);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_top16_rescore_blocks<KB, kMul24>), dim3(gx, M), dim3(256), 0, s, xr,
                       tr, svh, ws, K, V, n_resc);
}

// Compile-time (k_bits, codebook) tag for the explicit dispatch below.
template <uint32_t KB, bool kMul24>
struct HsCb {
    static constexpr uint32_t kb    = KB;
    static constexpr bool     mul24 = kMul24;
};

constexpr uint32_t kHsCodebookMul1  = 2u; // `0x83DCD12D`
constexpr uint32_t kHsCodebookMul24 = 3u; // EXL3-INT8 `0x00DCD12D`

// Explicit {4, 5, 6, 8} x {mul1 (2), mul24 (3)} dispatch. Returns false (and runs nothing) for anything else:
// an unsupported `k_bits` / `codebook` must NEVER silently decode as another width.
template <typename F>
bool hs_dispatch_cb(const Exl3LinearView& w, F&& f) {
    const uint32_t cb = static_cast<uint32_t>(w.codebook);
    if (cb == kHsCodebookMul1) {
        switch (w.k_bits) {
            case 4u: f(HsCb<4u, false>{}); return true;
            case 5u: f(HsCb<5u, false>{}); return true;
            case 6u: f(HsCb<6u, false>{}); return true;
            case 8u: f(HsCb<8u, false>{}); return true;
            default: return false;
        }
    }
    if (cb == kHsCodebookMul24) {
        switch (w.k_bits) {
            case 4u: f(HsCb<4u, true>{}); return true;
            case 5u: f(HsCb<5u, true>{}); return true;
            case 6u: f(HsCb<6u, true>{}); return true;
            case 8u: f(HsCb<8u, true>{}); return true;
            default: return false;
        }
    }
    return false;
}

// Test overrides: -1 = env/default, 0 = force off, 1 = force on.
std::atomic<int> g_hs_top16_2bit_override{-1};
std::atomic<int> g_hs_multi_2bit_override{-1};

bool hs_env_flag(const char* name, bool def) noexcept {
    const char* e = std::getenv(name);
    if (e == nullptr || *e == '\0') return def;
    return e[0] != '0';
}

// [P16-W7] Smallest local vocabulary for which the 2-bit top-16 screen is the unset-env default.
// [P29-W4] 100000 (was 200000): the TP = 2 124,160-row shard now takes the 2-bit screen by default too.
constexpr uint32_t kHsTop16TwoBitMinVocab = 100000u;

bool hs_top16_2bit_enabled() noexcept {
    const int o = g_hs_top16_2bit_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    // Default OFF (4-bit screen + 64-wide rescore); MAGNETO_EXL3_HS_TOP16_2BIT=1 enables the 2-bit top-240 screen +
    // exact rescore of all 240 (q2 tables are then built at load time). Only active when q2_data != nullptr.
    static const bool v = hs_env_flag("MAGNETO_EXL3_HS_TOP16_2BIT", false);
    return v;
}

// [P16-W7] Vocab-aware 2-bit top-16 policy. Precedence: test override > explicit env (`MAGNETO_EXL3_HS_TOP16_2BIT`
// set and non-empty: "0" off, anything else on, same parse as `hs_env_flag`) > default `vocab_local >= 100000`
// ([P29-W4]: ON for both the 1x 248,320-row shard and the TP=2 124,160-row shard). The env is read ONCE per process
// (HipGraph-capture invariant).
bool hs_top16_2bit_enabled_for_vocab(uint32_t vocab_local) noexcept {
    const int o = g_hs_top16_2bit_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const int env = []() -> int {
        const char* e = std::getenv("MAGNETO_EXL3_HS_TOP16_2BIT");
        if (e == nullptr || *e == '\0') return -1;
        return (e[0] != '0') ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    return vocab_local >= kHsTop16TwoBitMinVocab;
}

// [P13-W2] Exact-rescore width of the 2-bit top-16 path: `MAGNETO_EXL3_HS_TOP16_2BIT_RESCORE` (clamped to [64, 240]; read
// once per process). [P29-W4] Unset-env default `kHsTop16Rescore2Def` = 96 (was 240). The 4-bit path always rescores 64.
// Test override (host-side, between launches): <= 0 = env/default, > 0 = forced width (same clamp).
std::atomic<int> g_hs_top16_rescore2_override{0};

constexpr uint32_t hs_top16_rescore2_clamp(unsigned long x) noexcept {
    const uint32_t xv = (x > kHsTop16PoolMax) ? kHsTop16PoolMax : static_cast<uint32_t>(x);
    return (xv < kHsTop16Rescore) ? kHsTop16Rescore : xv;
}

uint32_t hs_top16_rescore2() noexcept {
    const int o = g_hs_top16_rescore2_override.load(std::memory_order_relaxed);
    if (o > 0) return hs_top16_rescore2_clamp(static_cast<unsigned long>(o));
    static const uint32_t v = []() -> uint32_t {
        const char* e = std::getenv("MAGNETO_EXL3_HS_TOP16_2BIT_RESCORE");
        if (e == nullptr || *e == '\0') return kHsTop16Rescore2Def;
        char* end = nullptr;
        const unsigned long x = std::strtoul(e, &end, 10);
        if (end == e) return kHsTop16Rescore2Def;
        return hs_top16_rescore2_clamp(x);
    }();
    return v;
}

// Multi-row (M >= 2) 2-bit screen mode: 0 = off (4-bit screens), 1 = [12-3] 1-pass integer kernel
// `k_exl3_hs_screen2_wmma` (default), 2 = legacy LDS-transpose kernel `k_exl3_hs_screen2_wmma_lds`.
// Both 2-bit kernels feed the same 4-bit refine filter. Env `MAGNETO_EXL3_HS_2BIT_MULTI` in {0, 1, 2}.
uint32_t hs_multi_2bit_mode() noexcept {
    const int o = g_hs_multi_2bit_override.load(std::memory_order_relaxed);
    if (o >= 0) return static_cast<uint32_t>(o);
    static const uint32_t v = []() -> uint32_t {
        const char* e = std::getenv("MAGNETO_EXL3_HS_2BIT_MULTI");
        if (e == nullptr || *e == '\0') return 1u;
        return (e[0] == '0') ? 0u : ((e[0] == '2') ? 2u : 1u);
    }();
    return v;
}

// [12-9A] Dedup rescore mode. `MAGNETO_EXL3_HS_DEDUP` (default 1; `0` = legacy per-candidate rescore) and
// `MAGNETO_EXL3_HS_DEDUP_GRID` (flat rescore grid in 256-thread blocks, default 480, clamped to [1, 512]) are read
// ONCE per process, so the launch sequence of a captured HipGraph never changes afterwards. The test overrides are
// host-side only and must not be flipped while a graph that contains the pipeline is alive.
std::atomic<int> g_hs_dedup_override{-1};     // -1 = env/default, 0 = legacy, 1 = dedup
std::atomic<int> g_hs_dedup_grid_override{0}; //  0 = env/default, > 0 = forced grid

bool hs_dedup_enabled() noexcept {
    const int o = g_hs_dedup_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool v = hs_env_flag("MAGNETO_EXL3_HS_DEDUP", true);
    return v;
}

// [P13-W2] `MAGNETO_EXL3_HS_2BIT_M1` (default 0): single-row (chunk `mc == 1`) 2-bit screen `k_exl3_hs2_screen_m1`.
// Off by default: with the 4-bit tables present a single row is screened at 4-bit precision (the 2-bit table's memory
// advantage only pays off for the multi-row WMMA screen). `MAGNETO_EXL3_HS_XROW_DEDUP` (default 1): cross-row block
// dedup for `mc >= 2` chunks of the dedup rescore. Both are read once per process (HipGraph-capture invariant).
std::atomic<int> g_hs_m1_2bit_override{-1};
std::atomic<int> g_hs_xrow_override{-1};

bool hs_m1_2bit_enabled() noexcept {
    const int o = g_hs_m1_2bit_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool v = hs_env_flag("MAGNETO_EXL3_HS_2BIT_M1", false);
    return v;
}

bool hs_xrow_enabled() noexcept {
    const int o = g_hs_xrow_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool v = hs_env_flag("MAGNETO_EXL3_HS_XROW_DEDUP", true);
    return v;
}

// Clamp to the `dd_bits` / `dd_uid` stride and step DOWN (never past the stride) out of the `2048 k +- 64` wave
// dispatch-stall bands (256-thread blocks = 8 waves: 248..264 and 504..512 blocks).
uint32_t hs_dd_grid_sanitize(uint32_t g) noexcept {
    g = (g == 0u) ? 1u : ((g > kHsDdGridMax) ? kHsDdGridMax : g);
    while (g > 1u) {
        const uint32_t waves = g * 8u;
        const uint32_t rem   = waves & 2047u;
        if (waves >= 1984u && (rem <= 64u || rem >= 1984u)) {
            --g;
        } else {
            break;
        }
    }
    return g;
}

uint32_t hs_dd_grid() noexcept {
    const int o = g_hs_dedup_grid_override.load(std::memory_order_relaxed);
    if (o > 0) return hs_dd_grid_sanitize(static_cast<uint32_t>(o));
    static const uint32_t v = []() -> uint32_t {
        uint32_t    g = kHsDdGridDef;
        const char* e = std::getenv("MAGNETO_EXL3_HS_DEDUP_GRID");
        if (e != nullptr && *e != '\0') {
            char*               end = nullptr;
            const unsigned long x   = std::strtoul(e, &end, 10);
            if (end != e && x != 0ul) g = (x > kHsDdGridMax) ? kHsDdGridMax : static_cast<uint32_t>(x);
        }
        return hs_dd_grid_sanitize(g);
    }();
    return v;
}

// Flat dedup rescore grid for vocabulary V, or 0 = legacy rescore (dedup disabled, or more 128-column blocks than
// the compact kernel can flag in LDS).
uint32_t hs_dd_active_grid(uint32_t V) noexcept {
    return (hs_dedup_enabled() && (V >> 7) <= kHsDdLdsBlks) ? hs_dd_grid() : 0u;
}

// `view` can be decoded by the exact SIMT path (`k_exl3_hs_fallback_p1` & co.): codebook / k_bits supported, non-null
// trellis + svh, K/N multiples of 128. NO upper bound on K: the exact full-vocab fallback works for any such K, only
// the screening tables (`K <= kExl3HsMaxK`) need the bound.
bool hs_view_decodable(const Exl3LinearView& w) noexcept {
    const uint32_t cb = static_cast<uint32_t>(w.codebook);
    const bool cb_ok = (cb == kHsCodebookMul1 || cb == kHsCodebookMul24);
    const bool kb_ok = (w.k_bits == 4u || w.k_bits == 5u || w.k_bits == 6u || w.k_bits == 8u);
    return cb_ok && kb_ok && w.trellis_i16 != nullptr && w.svh_f16 != nullptr && w.K != 0u && w.N != 0u &&
           (w.K & 127u) == 0u && (w.N & 127u) == 0u;
}

} // namespace

bool exl3_hs_view_supported(const Exl3LinearView& w) noexcept {
    return hs_view_decodable(w) && w.K <= kExl3HsMaxK;
}

// ================================================================================================================
// Public Host API (`exl3_head_screen.hpp`)
// ================================================================================================================
void exl3_hs_set_mode_override_for_test(int top16_2bit, int multi_2bit) noexcept {
    g_hs_top16_2bit_override.store(top16_2bit < 0 ? -1 : (top16_2bit != 0 ? 1 : 0), std::memory_order_relaxed);
    g_hs_multi_2bit_override.store(multi_2bit < 0 ? -1 : (multi_2bit == 2 ? 2 : (multi_2bit != 0 ? 1 : 0)),
                                   std::memory_order_relaxed);
}

void exl3_hs_set_dedup_override_for_test(int dedup, int grid_blocks) noexcept {
    g_hs_dedup_override.store(dedup < 0 ? -1 : (dedup != 0 ? 1 : 0), std::memory_order_relaxed);
    g_hs_dedup_grid_override.store(grid_blocks > 0 ? grid_blocks : 0, std::memory_order_relaxed);
}

void exl3_hs_set_w2_override_for_test(int m1_2bit, int xrow_dedup) noexcept {
    g_hs_m1_2bit_override.store(m1_2bit < 0 ? -1 : (m1_2bit != 0 ? 1 : 0), std::memory_order_relaxed);
    g_hs_xrow_override.store(xrow_dedup < 0 ? -1 : (xrow_dedup != 0 ? 1 : 0), std::memory_order_relaxed);
}

void exl3_hs_set_opt_override_for_test(int opt) noexcept {
    g_hs_opt_override.store(opt < 0 ? -1 : (opt != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool exl3_hs_opt_active() noexcept { return hs_opt_enabled(); }

void exl3_hs_set_wmma_tuned_override_for_test(int v) noexcept {
    g_hs_tuned_override.store(v < 0 ? -1 : (v != 0 ? 1 : 0), std::memory_order_relaxed);
}

void exl3_hs_set_wmma_v2_override_for_test(int v) noexcept {
    g_hs_v2_override.store(v < 0 ? -1 : (v != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool exl3_hs_wmma_v2_active() noexcept { return hs_wmma_v2_enabled(); }

void exl3_hs_set_screen_w10_override_for_test(int v) noexcept {
    g_hs_w10_override.store(v < 0 ? -1 : (v != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool exl3_hs_screen_w10_active() noexcept { return hs_screen_w10_enabled(); }

void exl3_hs_set_occ_p21_override_for_test(int v) noexcept {
    g_hs_occ_p21_override.store(v < 0 ? -1 : (v != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool exl3_hs_occ_p21_active() noexcept { return hs_occ_p21_enabled(); }

uint64_t exl3_hs_occ_p21_launch_count_for_test() noexcept { return g_hs_occ_p21_launches.load(std::memory_order_relaxed); }

void exl3_hs_reset_occ_p21_launch_count_for_test() noexcept { g_hs_occ_p21_launches.store(0u, std::memory_order_relaxed); }

void exl3_hs_set_top16_dedup_override_for_test(int v) noexcept {
    g_hs_top16_dedup_override.store(v < 0 ? -1 : (v != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool exl3_hs_top16_dedup_active() noexcept { return hs_top16_dedup_enabled(); }

void exl3_hs_set_top16_w13_override_for_test(int v) noexcept {
    g_hs_top16_w13_override.store(v < 0 ? -1 : (v != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool exl3_hs_top16_w13_enabled() noexcept { return hs_top16_w13_enabled(); }

bool exl3_hs_top16_2bit_active() noexcept { return hs_top16_2bit_enabled(); }

bool exl3_hs_top16_2bit_for_vocab(uint32_t vocab_local) noexcept { return hs_top16_2bit_enabled_for_vocab(vocab_local); }

void exl3_hs_set_mall_p28_override_for_test(int v) noexcept {
    g_hs_mall_p28_override.store(v < 0 ? -1 : (v != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool exl3_hs_mall_p28_active() noexcept { return hs_mall_p28_enabled(); }

uint64_t exl3_hs_p28_rescore_launch_count_for_test() noexcept { return g_hs_p28_rescore_launches.load(std::memory_order_relaxed); }

void exl3_hs_reset_p28_rescore_launch_count_for_test() noexcept { g_hs_p28_rescore_launches.store(0u, std::memory_order_relaxed); }

void exl3_hs_set_p2p_seed_p29w2_override_for_test(int v) noexcept {
    g_hs_p2p_seed_p29w2_override.store(v < 0 ? -1 : (v != 0 ? 1 : 0), std::memory_order_relaxed);
}

int exl3_hs_get_p2p_seed_p29w2_override_for_test() noexcept { return g_hs_p2p_seed_p29w2_override.load(std::memory_order_relaxed); }

bool exl3_hs_p2p_seed_p29w2_active() noexcept { return hs_p2p_seed_p29w2_enabled(); }

uint64_t exl3_hs_p2p_seed_p29w2_launches_for_test() noexcept { return g_hs_p2p_seed_p29w2_launches.load(std::memory_order_relaxed); }

void exl3_hs_reset_p2p_seed_p29w2_launches_for_test() noexcept { g_hs_p2p_seed_p29w2_launches.store(0u, std::memory_order_relaxed); }

void exl3_hs_set_top16_fuse_p29w4_override_for_test(int v) noexcept {
    g_hs_top16_fuse_p29w4_override.store(v < 0 ? -1 : (v != 0 ? 1 : 0), std::memory_order_relaxed);
}

int exl3_hs_get_top16_fuse_p29w4_override_for_test() noexcept { return g_hs_top16_fuse_p29w4_override.load(std::memory_order_relaxed); }

bool exl3_hs_top16_fuse_p29w4_active() noexcept { return hs_top16_fuse_p29w4_enabled(); }

uint64_t exl3_hs_top16_fuse_p29w4_launch_count_for_test() noexcept {
    return g_hs_top16_fuse_p29w4_launches.load(std::memory_order_relaxed);
}

void exl3_hs_reset_top16_fuse_p29w4_launch_count_for_test() noexcept {
    g_hs_top16_fuse_p29w4_launches.store(0u, std::memory_order_relaxed);
}

void exl3_hs_set_top16_rescore2_override_for_test(int n) noexcept {
    g_hs_top16_rescore2_override.store(n > 0 ? n : 0, std::memory_order_relaxed);
}

uint32_t exl3_hs_top16_rescore2() noexcept { return hs_top16_rescore2(); }

Exl3HsTop16WsOffsets exl3_hs_top16_ws_offsets_for_test(uint32_t V, uint32_t M) noexcept {
    Exl3HsTop16WsOffsets o;
    if (V == 0u || M == 0u || M > kHsRows) return o;
    const HsLayout L = hs_layout(V, M);
    o.u_buf          = L.u_buf;
    o.cand_ids       = L.cand_ids;
    o.tasks          = L.seed_ids;
    o.offs           = L.seed_approx;
    o.items          = L.dd_bits;
    o.dd_cur         = L.dd_cur;
    o.Vp             = static_cast<uint32_t>(hs_vpad(V));
    o.cand_stride    = kHsCandCap;
    o.pool           = kHsTop16PoolMax;
    return o;
}

int exl3_hs_top16_select_for_test(void* stream, void* ws_dev, uint32_t V, uint32_t M, uint32_t n_resc, int fuse) {
    if (ws_dev == nullptr || M == 0u || M > kHsRows || V < 128u || (V & 127u) != 0u || n_resc == 0u || n_resc > kHsTop16PoolMax) {
        return -1;
    }
    hipStream_t    s  = static_cast<hipStream_t>(stream);
    const HsWs     ws = hs_bind(ws_dev, V, M);
    const uint32_t Vp = static_cast<uint32_t>(hs_vpad(V));
    const bool     f  = (fuse < 0) ? hs_top16_fuse_p29w4_enabled() : (fuse != 0);
    const bool     dd = hs_top16_dd_applies(M, V, n_resc);
    const bool     built = hs_top16_select(s, ws, M, V, Vp, n_resc, dd, f);
    if (dd && !built) {
        const HsTop16DdArgs da = hs_top16_dd_args(ws, M, n_resc, 0u, V);
        hipLaunchKernelGGL(k_exl3_hs_top16_dedup_compact, dim3(1), dim3(256), 0, s, da);
    }
    return dd ? 1 : 0;
}

int exl3_hs_top16_finish_for_test(void* stream, void* ws_dev, uint32_t V, uint32_t M, uint32_t n_resc, uint32_t nj,
                                  void* out_ids_i32, void* out_vals_f32) {
    if (ws_dev == nullptr || out_ids_i32 == nullptr || out_vals_f32 == nullptr || M == 0u || M > kHsRows || V < 128u ||
        (V & 127u) != 0u || n_resc == 0u || n_resc > kHsTop16PoolMax) {
        return -1;
    }
    hipStream_t s  = static_cast<hipStream_t>(stream);
    const HsWs  ws = hs_bind(ws_dev, V, M);
    return hs_launch_top16_finish(s, ws, M, n_resc, nj, static_cast<int32_t*>(out_ids_i32), static_cast<float*>(out_vals_f32))
               ? 0 : -1;
}

void exl3_hs_f16_ceil_for_test(void* stream, const void* in_f32_bits, void* out_u16, uint32_t n) {
    if (n == 0u || in_f32_bits == nullptr || out_u16 == nullptr) return;
    uint32_t gx = (n + 255u) / 256u;
    gx          = (gx > 1024u) ? 1024u : gx;
    gx          = avoid_2048_wave_stall(gx, 1u, 256u);
    hipLaunchKernelGGL(k_exl3_hs_f16_ceil_test, dim3(gx), dim3(256), 0, static_cast<hipStream_t>(stream),
                       static_cast<const uint32_t*>(in_f32_bits), static_cast<uint16_t*>(out_u16), n);
}

Exl3HsTableSizes exl3_hs_table_sizes(uint32_t V, uint32_t K) noexcept {
    Exl3HsTableSizes t;
    if (V == 0u || K == 0u) return t;
    const uint64_t groups = (static_cast<uint64_t>(K) + 31ULL) / 32ULL;
    t.q4_bytes     = hs_align256(static_cast<uint64_t>(V) * ((static_cast<uint64_t>(K) + 1ULL) / 2ULL));
    t.gscale_bytes = hs_align256(static_cast<uint64_t>(V) * groups * 2ULL);
    t.beta_bytes   = hs_align256(static_cast<uint64_t>(V) * 8ULL * sizeof(uint16_t));
    t.srow_bytes   = hs_align256(static_cast<uint64_t>(V) * sizeof(float));
    t.wl2_bytes    = hs_align256(static_cast<uint64_t>(V) * sizeof(uint16_t));
    t.total_bytes  = t.q4_bytes + t.gscale_bytes + t.beta_bytes + t.srow_bytes + t.wl2_bytes;
    return t;
}

Exl3Hs2TableSizes exl3_hs2_table_sizes(uint32_t V, uint32_t K) noexcept {
    Exl3Hs2TableSizes t;
    if (V == 0u || K == 0u) return t;
    // [P13-W2] q2 payload + the per-group Lloyd-Max step codes live in the SAME buffer (callers allocate `q2_bytes` only).
    t.q2_bytes    = hs2_payload_bytes(V, K) + hs2_code_bytes(V, K);
    t.beta_bytes  = hs_align256(static_cast<uint64_t>(V) * 8ULL * sizeof(uint16_t));
    t.total_bytes = t.q2_bytes + t.beta_bytes;
    return t;
}

uint64_t exl3_hs_workspace_bytes(uint32_t M, uint32_t V) noexcept {
    const uint32_t rows = (M == 0u) ? 1u : ((M > kHsRows) ? kHsRows : M);
    const uint32_t v    = (V == 0u) ? 262144u : V;
    return hs_layout(v, rows).total;
}

void launch_exl3_hs_build(void* stream,
                          const Exl3LinearView& w,
                          void* chunk_w_f16_scratch,
                          uint32_t chunk_n,
                          void* q4_out,
                          void* gscale_u8_out,
                          void* beta_f16_out,
                          void* srow_f32_out,
                          void* wl2_f16_out,
                          void* q2_out,
                          void* beta2_f16_out) {
    // `launch_exl3_reconstruct_rot_f16` decodes with `w.k_bits` / `w.codebook` (mul1 / mul24, KB 4/5/6/8); the
    // table itself is scale-agnostic (normalized per-row `srow`), so build only needs the view to be decodable.
    if (!exl3_hs_view_supported(w) || chunk_w_f16_scratch == nullptr) {
        return;
    }
    const uint32_t c_n = ((chunk_n == 0u ? 16384u : chunk_n) & ~127u);
    const uint32_t step = (c_n == 0u) ? 128u : c_n;
    hipStream_t    s    = static_cast<hipStream_t>(stream);
    for (uint32_t n0 = 0u; n0 < w.N; n0 += step) {
        const uint32_t cn = (w.N - n0 < step) ? (w.N - n0) : step;
        launch_exl3_reconstruct_rot_f16(stream, w, chunk_w_f16_scratch, n0, cn);
        const uint32_t gx = avoid_2048_wave_stall((cn + 31u) / 32u, 1u, 256u);
        uint8_t* const q2p = static_cast<uint8_t*>(q2_out);
        hipLaunchKernelGGL(k_exl3_hs_build_chunk, dim3(gx), dim3(256), 0, s,
                           static_cast<const uint16_t*>(chunk_w_f16_scratch),
                           static_cast<const uint16_t*>(w.suh_f16),
                           static_cast<uint8_t*>(q4_out),
                           static_cast<uint16_t*>(gscale_u8_out),
                           static_cast<uint16_t*>(beta_f16_out),
                           static_cast<float*>(srow_f32_out),
                           static_cast<uint16_t*>(wl2_f16_out),
                           q2p,
                           (q2p != nullptr) ? (q2p + hs2_payload_bytes(w.N, w.K)) : static_cast<uint8_t*>(nullptr),
                           static_cast<uint16_t*>(beta2_f16_out),
                           w.K, n0, cn);
    }
}

void launch_exl3_hs_pipeline(void* stream,
                             const void* x_bf16,
                             const Exl3LinearView& w,
                             const void* q4_data,
                             const void* gscale_u8,
                             const void* beta_f16,
                             const void* srow_f32,
                             const void* wl2_f16,
                             void* ws_dev,
                             void* x_rot_f16_scratch,
                             void* out_ids_i32,
                             void* out_vals_f32,
                             uint32_t M,
                             const void* q2_data,
                             const void* beta2_f16,
                             void* /*full_logits_fb_scratch*/,
                             const Exl3HsP2PSeed* p2p_seed) {
    const uint32_t V = w.N;
    const uint32_t K = w.K;
    if (M == 0u || V == 0u || K == 0u || (V & 127u) != 0u || (K & 127u) != 0u) return;
    // Reject unsupported `k_bits` / `codebook` BEFORE any launch (previously every unknown `k_bits` silently
    // decoded as KB=8).
    // Decodable check only (no `K <= kExl3HsMaxK`): `screen_ok` below routes K > 8192 to the exact fallback.
    if (!hs_view_decodable(w) || w.suh_f16 == nullptr) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    launch_exl3_had128_bf16_to_f16(stream, x_bf16, w.suh_f16, x_rot_f16_scratch, M, K);

    const __half*   xr        = static_cast<const __half*>(x_rot_f16_scratch);
    const uint32_t* tr        = static_cast<const uint32_t*>(w.trellis_i16);
    const __half*   svh       = static_cast<const __half*>(w.svh_f16);
    const __half*   suh       = static_cast<const __half*>(w.suh_f16);
    const float*    srow      = static_cast<const float*>(srow_f32);
    const uint16_t* wl2       = static_cast<const uint16_t*>(wl2_f16);
    // [P13-W2] Whether a q2 / beta2 table is usable at all (the Lloyd-Max step codes live inside `q2_data`; the 4-bit
    // `gscale` is only needed by the 4-bit screens and the refine filter).
    const bool      has_q2    = (K <= kExl3HsMaxK) && q2_data != nullptr && beta2_f16 != nullptr && srow != nullptr &&
                                wl2 != nullptr;
    const bool      has_q4    = q4_data != nullptr && beta_f16 != nullptr && gscale_u8 != nullptr;
    // Multi-row 2-bit screen (default ON = 1-pass WMMA kernel; `MAGNETO_EXL3_HS_2BIT_MULTI=0` disables, `=2`
    // selects the legacy LDS-transpose kernel): both WMMA kernels are limited to K <= 2048 (G <= 64 groups: i32
    // accumulators). Active for every chunk with `mc >= 2` whenever `q2_data != nullptr`.
    const uint32_t  multi2_mode = hs_multi_2bit_mode();
    const bool      multi2_ok   = (M >= 2u) && has_q2 && K <= 2048u && multi2_mode != 0u;
    // Single-row (chunk `mc == 1`) 2-bit screen is DECOUPLED from the multi-row one: only with
    // `MAGNETO_EXL3_HS_2BIT_M1=1`, or as the fallback when the 4-bit tables were not passed.
    const bool      m1_2bit_ok  = has_q2 && (hs_m1_2bit_enabled() || !has_q4);
    const bool      xrow_on     = hs_xrow_enabled();
    // Without the 4-bit tables every chunk must be covered by a 2-bit screen: M == 1 -> the single-row one, M >= 2 ->
    // the multi-row one (+ the single-row one for a `mc == 1` tail chunk, which `m1_2bit_ok` grants whenever q4 is absent).
    const bool      screen_ok = (K <= kExl3HsMaxK) && srow != nullptr && wl2 != nullptr &&
                                (has_q4 || (M == 1u ? m1_2bit_ok : multi2_ok));

    const uint32_t Vp   = static_cast<uint32_t>(hs_vpad(V));
    const uint32_t G    = K >> 5;
    const uint32_t nb   = hs_screen_blocks(V);
    const uint32_t nvec = Vp >> 2;
    uint32_t       fx0  = (nvec + 255u) / 256u;
    fx0 = (fx0 > kHsFilterBlkMax) ? kHsFilterBlkMax : fx0;
    fx0 = (fx0 == 0u) ? 1u : fx0;
    // [12-9A] 0 = legacy per-candidate rescore, else the flat grid of the block-deduplicated rescore.
    const uint32_t dd_grid = hs_dd_active_grid(V);
    // [P28] FP16 round-up bounds in `u_buf` + (when `dd_grid != 0`) the single-pass rescore. Process-wide mode (graph-invariant).
    const bool     p28     = hs_mall_p28_enabled();
    // [P29-W2] TP = 2 cross-rank seed-threshold exchange (knob + a valid exchange descriptor; the per-chunk `mc <= max_rows` test is below).
    const bool     p2p_on  = hs_p2p_seed_p29w2_enabled() && p2p_seed != nullptr && p2p_seed->valid();

    for (uint32_t m0 = 0u; m0 < M; m0 += kHsRows) {
        const uint32_t mc      = ((M - m0) < kHsRows) ? (M - m0) : kHsRows;
        HsWs           ws      = hs_bind(ws_dev, V, mc);
        ws.u16                 = p28 ? 1u : 0u;
        const uint16_t* x_c    = static_cast<const uint16_t*>(x_bf16) + static_cast<uint64_t>(m0) * K;
        int32_t*        ids_c  = static_cast<int32_t*>(out_ids_i32) + m0;
        uint32_t*       vals_c = static_cast<uint32_t*>(out_vals_f32) + m0;
        const uint32_t  fb_blks = (mc == 8u || mc == 16u) ? 92u : kHsFbBlocks;

        if (screen_ok) {
            hipLaunchKernelGGL(k_exl3_hs_prep_a, dim3(mc), dim3(256), 0, s, x_c, xr,
                               reinterpret_cast<const __half*>(suh), ws, K, m0);
            const uint32_t mt = hs_pick_mt(mc, K);
            const uint32_t ni = hs_group_bucket(G);
            bool screened_2bit = false;
            // [P13-W2] `gs16` of the 2-bit kernels = the u8 Lloyd-Max step codes at the tail of `q2_data`.
            const uint16_t* const sc2 =
                has_q2 ? reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(q2_data) + hs2_payload_bytes(V, K))
                       : nullptr;
            if (mc == 1u && m1_2bit_ok) {
                screened_2bit = true;
                HsScreenArgs a{};
                a.a_i8        = ws.a_i8;
                a.q4          = static_cast<const uint8_t*>(q2_data);
                a.gs16        = sc2;
                a.beta16      = static_cast<const uint16_t*>(beta2_f16);
                a.s_row       = srow;
                a.wl2         = wl2;
                a.a_gsum      = ws.a_gsum;
                a.a_seg       = ws.a_seg;
                a.m_scal      = ws.m_scal;
                a.seed_ids    = ws.seed_ids;
                a.seed_approx = ws.seed_approx;
                a.u_buf       = ws.u_buf;
                a.V = V; a.Vp = Vp; a.K = K; a.G = G; a.Mact = 1u;
                a.u16         = ws.u16;
                hs_launch_screen2_m1(s, ni, nb, a);
            } else if (mc >= 2u && multi2_ok) {
                screened_2bit = true;
                HsScreenArgs a{};
                a.a_i8        = ws.a_i8;
                a.q4          = static_cast<const uint8_t*>(q2_data);
                a.gs16        = sc2;
                a.beta16      = static_cast<const uint16_t*>(beta2_f16);
                a.s_row       = srow;
                a.wl2         = wl2;
                a.a_gsum      = ws.a_gsum;
                a.a_seg       = ws.a_seg;
                a.m_scal      = ws.m_scal;
                a.seed_ids    = ws.seed_ids;
                a.seed_approx = ws.seed_approx;
                a.u_buf       = ws.u_buf;
                a.V = V; a.Vp = Vp; a.K = K; a.G = G; a.Mact = mc;
                a.u16         = ws.u16;
                if (multi2_mode == 2u) {
                    hipLaunchKernelGGL(k_exl3_hs_screen2_wmma_lds, dim3(nb), dim3(256), 0, s, a);
                } else {
                    hipLaunchKernelGGL(k_exl3_hs_screen2_wmma, dim3(nb), dim3(256), 0, s, a);
                }
            } else {
                for (uint32_t ms = 0u; ms < mc; ms += mt) {
                    HsScreenArgs a{};
                    a.a_i8        = ws.a_i8 + static_cast<uint64_t>(ms) * kExl3HsMaxK;
                    a.q4          = static_cast<const uint8_t*>(q4_data);
                    a.gs16        = static_cast<const uint16_t*>(gscale_u8);
                    a.beta16      = static_cast<const uint16_t*>(beta_f16);
                    a.s_row       = srow;
                    a.wl2         = wl2;
                    a.a_gsum      = ws.a_gsum + static_cast<uint64_t>(ms) * kHsGMax;
                    a.a_seg       = ws.a_seg + static_cast<uint64_t>(ms) * 8u;
                    a.m_scal      = ws.m_scal + ms;
                    a.seed_ids    = ws.seed_ids + static_cast<uint64_t>(ms) * kHsSeedCap;
                    a.seed_approx = ws.seed_approx + static_cast<uint64_t>(ms) * kHsSeedCap;
                    // [P28] row `ms` of the active width: `ms * Vp` FP16 elements (8 B aligned: Vp % 4 == 0) or F32 elements.
                    a.u_buf       = (ws.u16 != 0u)
                                        ? reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(ws.u_buf) + static_cast<uint64_t>(ms) * Vp)
                                        : ws.u_buf + static_cast<uint64_t>(ms) * Vp;
                    a.V = V; a.Vp = Vp; a.K = K; a.G = G;
                    a.Mact = ((mc - ms) < mt) ? (mc - ms) : mt;
                    a.u16  = ws.u16;
                    hs_launch_screen(s, mt, ni, nb, a);
                }
            }
            hipLaunchKernelGGL(k_exl3_hs_pick_top8_seeds, dim3(mc), dim3(256), 0, s, ws, nb);
            (void)hs_dispatch_cb(w, [&](auto cb) {
                (void)cb;
                hs_launch_exact_evals<decltype(cb)::kb, decltype(cb)::mul24>(s, mc, xr, tr, svh, ws, K, V, m0,
                                                                              fb_blks);
            });
            // [P29-W2] cross-rank exchange of the exact local seeds -> `ws.filter_seed_bits` (read by the filter + rescore below).
            const bool use_p2p_seed = p2p_on && mc <= p2p_seed->max_rows;
            if (use_p2p_seed) hs_launch_p2p_seed_max(s, mc, ws, *p2p_seed);
            const uint32_t fx = avoid_2048_wave_stall(fx0, mc, 256u);
            // 2-bit screens hand the loose `u2` bounds to the 4-bit refine filter (needs the 4-bit tables).
            const bool refine = screened_2bit && has_q4;
            HsScreenArgs a4{};
            if (refine) {
                a4.a_i8   = ws.a_i8;
                a4.q4     = static_cast<const uint8_t*>(q4_data);
                a4.gs16   = static_cast<const uint16_t*>(gscale_u8);
                a4.beta16 = static_cast<const uint16_t*>(beta_f16);
                a4.s_row  = srow;
                a4.wl2    = wl2;
                a4.a_gsum = ws.a_gsum;
                a4.a_seg  = ws.a_seg;
                a4.m_scal = ws.m_scal;
                a4.u_buf  = ws.u_buf;
                a4.V = V; a4.Vp = Vp; a4.K = K; a4.G = G; a4.Mact = mc;
            }
            hs_launch_filter(s, fx, mc, ws, V, Vp, refine, ni, a4, (dd_grid != 0u) ? 1u : 0u, use_p2p_seed ? 1u : 0u);
            (void)hs_dispatch_cb(w, [&](auto cb) {
                (void)cb;
                hs_launch_exact_rescore<decltype(cb)::kb, decltype(cb)::mul24>(
                    s, mc, xr, tr, svh, ws, ids_c, vals_c, K, V, Vp, m0, fb_blks, dd_grid,
                    xrow_on && mc >= 2u && dd_grid != 0u, p28, use_p2p_seed);
            });
        } else {
            hipLaunchKernelGGL(k_exl3_hs_force_fallback, dim3(1), dim3(32), 0, s, ws, mc);
            (void)hs_dispatch_cb(w, [&](auto cb) {
                (void)cb;
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_fallback_p1<decltype(cb)::kb, decltype(cb)::mul24>),
                                   dim3(fb_blks, mc), dim3(256), 0, s, xr, tr, svh, ws, V, K, m0);
            });
            hipLaunchKernelGGL(k_exl3_hs_fallback_p2, dim3(mc), dim3(128), 0, s, ws, ids_c, vals_c, fb_blks);
        }

        static const bool hs_stats_on = []() {
            const char* e = std::getenv("MAGNETO_EXL3_HS_STATS");
            return e != nullptr && e[0] == '1';
        }();
        if (hs_stats_on && screen_ok) {
            static std::atomic<uint32_t> stats_calls{0u};
            hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
            if (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st == hipStreamCaptureStatusNone) {
                const uint32_t call_id = stats_calls.fetch_add(1u, std::memory_order_relaxed);
                if (call_id < 32u) {
                    (void)hipStreamSynchronize(s);
                    uint32_t c_cnt[kHsRows]{}, n_fb[kHsRows]{}, l_fb[kHsRows]{}, u_blk[kHsRows]{};
                    (void)hipMemcpyAsync(c_cnt, ws.cand_cnt, mc * sizeof(uint32_t), hipMemcpyDeviceToHost, s);
                    (void)hipMemcpyAsync(n_fb, ws.need_fb, mc * sizeof(uint32_t), hipMemcpyDeviceToHost, s);
                    (void)hipMemcpyAsync(l_fb, ws.late_fb, mc * sizeof(uint32_t), hipMemcpyDeviceToHost, s);
                    if (dd_grid != 0u) {
                        (void)hipMemcpyAsync(u_blk, ws.dd_cnt, mc * sizeof(uint32_t), hipMemcpyDeviceToHost, s);
                    }
                    (void)hipStreamSynchronize(s);
                    for (uint32_t rm = 0u; rm < mc; ++rm) {
                        // `uniq_blk` = exact block dots the dedup rescore ran for this row (legacy runs `cand_cnt`).
                        std::fprintf(stderr,
                                     "[exl3_hs_stats] call=%u m=%u/%u use_2bit=%u cand_cnt=%u need_fb=%u late_fb=%u "
                                     "uniq_blk=%u dedup_grid=%u\n",
                                     call_id, rm, mc, (mc == 1u ? m1_2bit_ok : multi2_ok) ? 1u : 0u, c_cnt[rm], n_fb[rm],
                                     l_fb[rm],
                                     u_blk[rm], dd_grid);
                    }
                }
            }
        }
    }
}

void exl3_hs_read_row_stats(void* stream, const void* ws_dev, uint32_t V, uint32_t row, Exl3HsRowStats* out) {
    if (out == nullptr || ws_dev == nullptr || V == 0u || row >= kHsRows) return;
    const HsWs  ws = hs_bind(const_cast<void*>(ws_dev), V, kHsRows);
    hipStream_t s  = static_cast<hipStream_t>(stream);
    (void)hipMemcpyAsync(&out->cand_cnt, ws.cand_cnt + row, sizeof(uint32_t), hipMemcpyDeviceToHost, s);
    (void)hipMemcpyAsync(&out->need_fb, ws.need_fb + row, sizeof(uint32_t), hipMemcpyDeviceToHost, s);
    (void)hipMemcpyAsync(&out->late_fb, ws.late_fb + row, sizeof(uint32_t), hipMemcpyDeviceToHost, s);
    // `dd_cnt` is only written by the dedup rescore; report 0 when the current mode would not have run it.
    out->uniq_blks = 0u;
    if (hs_dd_active_grid(V) != 0u) {
        (void)hipMemcpyAsync(&out->uniq_blks, ws.dd_cnt + row, sizeof(uint32_t), hipMemcpyDeviceToHost, s);
    }
    (void)hipStreamSynchronize(s);
}

bool exl3_hs_top16_supported(uint32_t M, uint32_t V, uint32_t K) noexcept {
    return M >= 1u && M <= kHsRows && V >= 128u && (V & 127u) == 0u && K >= 128u && (K & 127u) == 0u && K <= 2048u;
}

void launch_exl3_hs_top16_wmma(void* stream,
                               const void* x_bf16,
                               const Exl3LinearView& w,
                               const void* q4_data,
                               const void* gscale_u8,
                               const void* srow_f32,
                               void* ws_dev,
                               void* x_rot_f16_scratch,
                               void* out_ids_i32,
                               void* out_vals_f32,
                               uint32_t M,
                               const void* q2_data) {
    const uint32_t V = w.N;
    const uint32_t K = w.K;
    // Actual shape constraint is `exl3_hs_top16_supported` (K <= 2048: LDS group-sum table), plus a decodable view.
    if (!exl3_hs_top16_supported(M, V, K) || !hs_view_decodable(w) || w.suh_f16 == nullptr ||
        q4_data == nullptr || gscale_u8 == nullptr || srow_f32 == nullptr || ws_dev == nullptr) {
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    launch_exl3_had128_bf16_to_f16(stream, x_bf16, w.suh_f16, x_rot_f16_scratch, M, K);

    const HsWs     ws = hs_bind(ws_dev, V, M);
    const uint32_t Vp = static_cast<uint32_t>(hs_vpad(V));
    const uint32_t G  = K >> 5;
    const uint32_t nb = hs_screen_blocks(V);

    hipLaunchKernelGGL(k_exl3_hs_prep_a, dim3(M), dim3(256), 0, s,
                       static_cast<const uint16_t*>(x_bf16),
                       static_cast<const __half*>(x_rot_f16_scratch),
                       static_cast<const __half*>(w.suh_f16),
                       ws, K, 0u);

    HsScreenArgs a{};
    a.a_i8   = ws.a_i8;
    a.q4     = static_cast<const uint8_t*>(q4_data);
    a.gs16   = static_cast<const uint16_t*>(gscale_u8);
    a.s_row  = static_cast<const float*>(srow_f32);
    a.a_gsum = ws.a_gsum;
    a.m_scal = ws.m_scal;
    a.u_buf  = ws.u_buf;
    a.V = V; a.Vp = Vp; a.K = K; a.G = G; a.Mact = M;
    const bool two_bit = (q2_data != nullptr && hs_top16_2bit_enabled_for_vocab(V));
    if (two_bit) {
        // [P13-W2] `k_exl3_hs_top16_wmma_2bit` shares its body (loop + decode) with `k_exl3_hs_screen2_wmma`;
        // `a.gs16` = the u8 Lloyd-Max step codes at the tail of the q2 buffer, nothing else is read.
        a.q4   = static_cast<const uint8_t*>(q2_data);
        a.gs16 = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(q2_data) + hs2_payload_bytes(V, K));
        hipLaunchKernelGGL(k_exl3_hs_top16_wmma_2bit, dim3(nb), dim3(256), 0, s, a);
    } else if (!hs_wmma_direct_enabled()) {
        hipLaunchKernelGGL(k_exl3_hs_top16_wmma_lds, dim3(nb), dim3(256), 0, s, a);
    } else if (hs_opt_enabled()) {  // [P15-W3] OPT (opt-in via HS_OPT=1); bit-identical `u_buf`
        if (M <= 4u) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_top16_wmma_opt<4u>), dim3(nb), dim3(256), 0, s, a);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_top16_wmma_opt<8u>), dim3(nb), dim3(256), 0, s, a);
        }
    } else if (hs_screen_w10_enabled() && M <= 8u) {  // [P16-W10] LDS-staged activations, 3-deep weight ring
        if (M <= 4u && hs_wmma_tuned_enabled()) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_top16_wmma_w10<4u>), dim3(nb), dim3(256), 0, s, a);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_top16_wmma_w10<8u>), dim3(nb), dim3(256), 0, s, a);
        }
    } else {
        if (M <= 4u && hs_wmma_tuned_enabled()) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_top16_wmma<4u>), dim3(nb), dim3(256), 0, s, a);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_exl3_hs_top16_wmma<8u>), dim3(nb), dim3(256), 0, s, a);
        }
    }

    // 4-bit screen: exact-rescore the 64 best approximate candidates. 2-bit screen (~5x noisier): rescore
    // `hs_top16_rescore2()` ([P29-W5] default 64, was 96 -> sorted; 240 = the whole pool, no sort is needed -- the finish kernel
    // ranks the exact values anyway). [P29-W4] `hs_top16_select`: legacy pick / sort, or the P29W4 pick + fused sort /
    // dedup compaction. Grid shapes are launch-time constants (HipGraph-capture invariant).
    const uint32_t n_resc   = two_bit ? hs_top16_rescore2() : kHsTop16Rescore;
    const bool     dd       = hs_top16_dd_applies(M, V, n_resc);
    const bool     dd_built = hs_top16_select(s, ws, M, V, Vp, n_resc, dd, hs_top16_fuse_p29w4_enabled());

    const __half*   xr  = static_cast<const __half*>(x_rot_f16_scratch);
    const uint32_t* tr  = static_cast<const uint32_t*>(w.trellis_i16);
    const __half*   svh = static_cast<const __half*>(w.svh_f16);
    (void)hs_dispatch_cb(w, [&](auto cb) {
        (void)cb;
        hs_launch_top16_rescore<decltype(cb)::kb, decltype(cb)::mul24>(s, M, xr, tr, svh, ws, K, V, n_resc, dd, dd_built);
    });
    (void)hs_launch_top16_finish(s, ws, M, n_resc, 0u, static_cast<int32_t*>(out_ids_i32), static_cast<float*>(out_vals_f32));
}

} // namespace magneto::kernels
