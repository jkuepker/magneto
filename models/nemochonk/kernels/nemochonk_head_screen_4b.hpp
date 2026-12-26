#pragma once

// models/nemochonk/kernels/nemochonk_head_screen_4b.hpp -- [NC-W6] rigorous 4-bit (INT4, per-group g = 128 affine)
// HeadScreen over the per-row FP8 E4M3FN lm_head. Greedy (argmax) only; ids and value BITS equal
// launch_nc_gemv(FP8 lm_head, F32 out) + launch_nc_argmax_f32.
//
// PURE C++20 (AGENTS.md rule 3). Kernels live in nemochonk_head_screen_4b.hip (IEEE-strict TU).
//
// Table (per row v): 4-bit codes c in [0, 15], (lo_g, step_g) BF16 per group of 128 elements, so that
// q[v, k] ~= lo_g + step_g * c[v, k]; eps_row[v] >= ||s q - s w_approx||_2 (measured in FP64, rounded up) and a
// screening coefficient bound[v] >= eps_row[v] that also covers the FP32 rounding of BOTH the exact GEMV chain and the
// approximate score. Per step: ub[m, v] = s_hat + bound[v] * ||x[m]||; lb[m] = max(best approximate lower bound, EXACT
// logit of that row); rows with !(ub < lb) are rescored exactly. A row of x goes to the full exact scan instead
// (overflow[m] = 1) when 0 or more than kNcHs4CandCap rows survive, or when ||x[m]|| is non-finite / tiny / huge.
//
// WHEN IT PRUNES: the bound is Cauchy-Schwarz. A uniform 4-bit code leaves eps_row ~= 0.10 ||w|| on Gaussian rows, and a
// random row's cos(x, w) has sigma 1 / sqrt(K). At K = 3072 and V = 131072 a winner therefore needs cos(x, w_top) of
// about 0.17 or more; below that every step pays for the screen AND the full scan.

#include "magneto/hip_ctx.hpp"

#include <cstdint>

namespace magneto::nemochonk {

inline constexpr uint32_t kNcHs4MaxRows      = 4u;
inline constexpr uint32_t kNcHs4CandCap      = 64u;
inline constexpr uint32_t kNcHs4Group        = 128u;   // elements per (lo, step)
inline constexpr uint32_t kNcHs4MaxK         = 4096u;  // x [M, K] is staged in LDS
inline constexpr uint32_t kNcHs4ScanBlocks   = 384u;   // 3 rounds of 2 WGs / CU x 64 CUs
inline constexpr uint32_t kNcHs4FilterBlocks = 64u;

constexpr uint64_t nc_hs4_align256(uint64_t b) noexcept { return (b + 255u) & ~uint64_t(255u); }

// Table byte offsets: codes U32 [V][K / 8] (element e = k % 8 of a word: byte e % 4, low nibble for e < 4, high nibble
// otherwise), params U32 [V][K / 128] (BF16 lo in the low half, BF16 step in the high half), meta F32x2 [V]
// {bound, scale}, eps F32 [V] (eps_row in dequantized units). bound = eps = +inf marks a row that is always a candidate
// (NaN codes, non-finite or |scale| > 1e15).
struct NcFp8Hs4TableLayout {
    uint64_t codes = 0, params = 0, meta = 0, eps = 0, bytes = 0;
};
constexpr NcFp8Hs4TableLayout nc_fp8_hs4_table_layout(uint32_t V, uint32_t K) noexcept {
    NcFp8Hs4TableLayout l{};
    l.codes  = 0u;
    l.params = l.codes + nc_hs4_align256(uint64_t(V) * (K / 2u));
    l.meta   = l.params + nc_hs4_align256(uint64_t(V) * (K / kNcHs4Group) * 4u);
    l.eps    = l.meta + nc_hs4_align256(uint64_t(V) * 8u);
    l.bytes  = l.eps + nc_hs4_align256(uint64_t(V) * 4u);
    return l;
}
constexpr uint64_t nc_fp8_hs4_table_bytes(uint32_t V, uint32_t K) noexcept { return nc_fp8_hs4_table_layout(V, K).bytes; }

// Per-step scratch byte offsets (every region a step reads is written earlier in the same step). overflow U32 [4]
// (1 = row used the full scan) and count U32 [4] (rows that passed the filter; meaningless when x was rejected or the
// screen is off) sit at fixed offsets for stats / tests; lb F32 [4] and xinfo F32x4 [4] {||x|| up, ok, 0, 0} likewise.
struct NcFp8Hs4ScratchLayout {
    uint64_t overflow = 0, count = 0, lb = 0, xinfo = 0, seed = 0, cand = 0, cand_val = 0, bcount = 0, blist = 0,
             ub = 0, logits = 0, bytes = 0;
};
constexpr NcFp8Hs4ScratchLayout nc_fp8_hs4_scratch_layout(uint32_t M, uint32_t V) noexcept {
    NcFp8Hs4ScratchLayout l{};
    l.overflow = 0u;
    l.count    = 16u;
    l.lb       = 32u;
    l.xinfo    = 64u;
    l.seed     = 256u;
    l.cand     = l.seed + nc_hs4_align256(uint64_t(kNcHs4ScanBlocks) * kNcHs4MaxRows * 8u);
    l.cand_val = l.cand + nc_hs4_align256(uint64_t(kNcHs4MaxRows) * kNcHs4CandCap * 4u);
    l.bcount   = l.cand_val + nc_hs4_align256(uint64_t(kNcHs4MaxRows) * kNcHs4CandCap * 4u);
    l.blist    = l.bcount + nc_hs4_align256(uint64_t(kNcHs4FilterBlocks) * kNcHs4MaxRows * 4u);
    l.ub       = l.blist + nc_hs4_align256(uint64_t(kNcHs4FilterBlocks) * kNcHs4MaxRows * kNcHs4CandCap * 4u);
    l.logits   = l.ub + nc_hs4_align256(uint64_t(M) * V * 4u);
    l.bytes    = l.logits + nc_hs4_align256(uint64_t(M) * V * 4u);
    return l;
}
constexpr uint64_t nc_fp8_hs4_scratch_bytes(uint32_t M_max, uint32_t V) noexcept {
    return nc_fp8_hs4_scratch_layout(M_max, V).bytes;
}

// Load-time build. w_q U8 [V, K] (16 B aligned), w_scale F32 [V], table >= nc_fp8_hs4_table_bytes(V, K) (16 B aligned).
// 0 < K <= kNcHs4MaxK, K % 128 == 0.
Status launch_nc_fp8_hs4_build(HipStream& stream, DeviceView w_q, DeviceView w_scale, uint32_t V, uint32_t K,
                               DeviceView table);

// Per-step screened argmax. x_bf16 [M, K] (16 B aligned), 1 <= M <= kNcHs4MaxRows (M == 0: no-op), the same w_q /
// w_scale the table was built from, scratch >= nc_fp8_hs4_scratch_bytes(M, V) (16 B aligned). Capturable: fixed grids
// from (M, K, V), no host reads of device data, no allocations. With the screen disabled (knob below) every row takes
// the full exact scan and `table` is not used (may be invalid).
Status launch_nc_fp8_head_screen_4b_argmax(HipStream& stream, DeviceView x_bf16, uint32_t M, uint32_t K, DeviceView w_q,
                                           DeviceView w_scale, uint32_t V, DeviceView table, DeviceView scratch,
                                           DeviceView out_ids_i32, DeviceView out_vals_f32);

// MAGNETO_NC_HEAD_SCREEN_4B_W6 (opt-in, default off; "1" = on; pruned from default after live 95B TP=2 A/B showed
// 16.0%/23.3% real-traffic row overflow + 205.5 MiB/rank table overhead -> -5.3%/-12.8% decode). Read by the launcher,
// so a captured graph keeps the setting it was captured with. Test override: -1 = env / default, 0 = off, 1 = on.
bool nc_head_screen_4b_w6_enabled() noexcept;
void nc_set_head_screen_4b_w6_override_for_test(int mode) noexcept;

} // namespace magneto::nemochonk
