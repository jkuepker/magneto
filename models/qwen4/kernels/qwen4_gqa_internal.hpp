#pragma once

// models/qwen4/kernels/qwen4_gqa_internal.hpp — private glue between the IEEE-strict GQA/QSA TU
// (`qwen4_gqa_qsa.hip`: split-K Class X decode attention, QSA) and the fast-math Class F TU
// (`qwen4_gqa_wmma.hip`: BF16 WMMA dense FlashAttention + sparse QSA-list prefill). Pure C++20 (no HIP headers);
// included only by those
// two `.hip` TUs.

#include "qwen4_kernels.hpp"

#include <cstdint>

namespace magneto::qwen4::detail {

// ---- FP8 (OCP E4M3, "fn": s1.e4.m3, bias 7, no Inf, 0x7F / 0xFF = NaN) paged-KV codec -------------------------------
// Exact integer bit manipulation (no FTZ / fast-math dependence, no pointer-cast UB: `__builtin_bit_cast` only).
// `constexpr` => implicitly host + device for clang HIP, so the same code is unit-testable on the host.
//   max finite 0x7E = 448; subnormals (e == 0) = m * 2^-9; round-to-nearest-even.
// Encode is KV-cache safe: NaN -> +0 and +-Inf / |x| >= 448 -> +-448 (0x7E), so it NEVER emits a 0x7F / 0xFF NaN byte.
inline constexpr float kKvE4m3Max  = 448.0f;
inline constexpr float kKvScaleMin = 1.0e-12f;

constexpr float q4_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t b7   = static_cast<uint32_t>(b) & 0x7Fu;
    if (b7 == 0x7Fu) return __builtin_bit_cast(float, sign | 0x7FC00000u);  // NaN
    const uint32_t e = b7 >> 3;
    const uint32_t m = b7 & 7u;
    if (e == 0u) {  // subnormal / zero: m * 2^-9 (exact in FP32)
        return __builtin_bit_cast(float, sign | __builtin_bit_cast(uint32_t, static_cast<float>(m) * 0x1p-9f));
    }
    return __builtin_bit_cast(float, sign | ((b7 + (120u << 3)) << 20));  // (e + 120) << 23 | m << 20
}

constexpr uint8_t q4_f32_to_e4m3(float x) noexcept {
    const uint32_t u    = __builtin_bit_cast(uint32_t, x);
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t a    = u & 0x7FFFFFFFu;
    if (a > 0x7F800000u) return 0u;                                    // NaN -> +0
    if (a >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);   // |x| >= 448 (incl. Inf) -> +-448: clamp BEFORE rounding
    const uint32_t e32 = a >> 23;
    if (a < 0x3C800000u) {                                             // |x| < 2^-6: subnormal range, units of 2^-9
        if (e32 < 117u) return static_cast<uint8_t>(sign);             // < 2^-10 (and FP32 subnormals): (signed) zero
        const uint32_t sig  = (a & 0x007FFFFFu) | 0x00800000u;        // 24-bit significand
        const uint32_t sh   = 141u - e32;                              // 21 .. 24
        const uint32_t q    = sig >> sh;
        const uint32_t rem  = sig & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1u);
        const uint32_t up   = (rem > half || (rem == half && (q & 1u) != 0u)) ? 1u : 0u;
        return static_cast<uint8_t>(sign | (q + up));                  // q + up <= 8 (0x08 == min normal)
    }
    const uint32_t keep = (a >> 20) & 7u;
    const uint32_t rem  = a & 0xFFFFFu;
    const uint32_t up   = (rem > 0x80000u || (rem == 0x80000u && (keep & 1u) != 0u)) ? 1u : 0u;
    const uint32_t code = (((e32 - 120u) << 3) | keep) + up;           // mantissa carry rolls into the exponent; max 0x7E
    return static_cast<uint8_t>(sign | code);
}

// ---- Saturated IEEE-754 binary16 scale helpers for WHT-128 K8/V4 (`--kv-dtype wht-q4`) ------------------------------
// Exact bit-for-bit match with `armature::cache::WhtKvCodec` (`to_f16_sat` / `from_f16`):
//   - non-positive or NaN -> 0
//   - >= 65504.0f -> 0x7BFF (max finite FP16, saturating instead of emitting Inf)
//   - subnormals (< 2^-14) rounded to nearest even in units of 2^-24 (pure integer bit math, constexpr host + device)
constexpr uint16_t q4_f32_to_f16_sat(float f) noexcept {
    if (!(f > 0.0f)) return 0u;
    if (f >= 65504.0f) return 0x7BFFu;
    const uint32_t abs = __builtin_bit_cast(uint32_t, f);
    if (abs < 0x38800000u) {
        if (abs <= 0x33000000u) return 0u;  // <= 2^-25 (half of min subnormal 2^-24; ties to even = 0)
        const uint32_t e32  = abs >> 23;
        const uint32_t sig  = (abs & 0x007FFFFFu) | 0x00800000u;
        const uint32_t sh   = 126u - e32;   // 14..24
        const uint32_t q    = sig >> sh;
        const uint32_t rem  = sig & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1u);
        const uint32_t up   = (rem > half || (rem == half && (q & 1u) != 0u)) ? 1u : 0u;
        return static_cast<uint16_t>(q + up);
    }
    const uint32_t r = abs + 0x0FFFu + ((abs >> 13) & 1u) - 0x38000000u;
    const uint32_t q = r >> 13;
    return static_cast<uint16_t>(q < 0x7BFFu ? q : 0x7BFFu);
}

constexpr float q4_f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x03FFu;
    if (exp == 0u) {
        const float v = static_cast<float>(man) * 0x1.0p-24f;
        return sign != 0u ? -v : v;
    }
    if (exp == 31u) return sign != 0u ? -65504.0f : 65504.0f;
    return __builtin_bit_cast(float, sign | ((exp + 112u) << 23) | (man << 13));
}

static_assert(q4_f32_to_f16_sat(0.0f) == 0u && q4_f32_to_f16_sat(-3.0f) == 0u &&
                  q4_f32_to_f16_sat(1.0f) == 0x3C00u && q4_f32_to_f16_sat(65504.0f) == 0x7BFFu &&
                  q4_f32_to_f16_sat(1.0e9f) == 0x7BFFu && q4_f32_to_f16_sat(0x1.0p-24f) == 1u &&
                  q4_f32_to_f16_sat(0x1.0p-25f) == 0u && q4_f32_to_f16_sat(1.5f * 0x1.0p-24f) == 2u &&
                  q4_f32_to_f16_sat(2.5f * 0x1.0p-24f) == 2u && q4_f16_to_f32(0x3C00u) == 1.0f &&
                  q4_f16_to_f32(0x7BFFu) == 65504.0f && q4_f16_to_f32(1u) == 0x1.0p-24f,
              "WHT-Q4 FP16 scale codec");

// Query rows per Class F block (one WMMA column tile).
inline constexpr uint32_t kGqaWmmaRows = 16u;

struct GqaClassFArgs {
    void*           stream     = nullptr;  // hipStream_t
    const uint16_t* q          = nullptr;  // BF16 [T, nq, 256]
    const uint16_t* gate       = nullptr;  // BF16 [T, nq, 256]
    const uint8_t*  k_cache    = nullptr;
    const uint8_t*  v_cache    = nullptr;
    const int32_t*  page_table = nullptr;
    const int32_t*  tok_pos    = nullptr;
    const int32_t*  tok_slot   = nullptr;
    const int32_t*  cu_seqlens = nullptr;  // I32 [num_seqs + 1], cu_seqlens[num_seqs] == num_tokens
    uint16_t*       out        = nullptr;  // BF16 [T, nq, 256]
    uint64_t        page_stride = 0;
    uint32_t        max_pages = 0, page_tokens = 0;
    uint32_t        num_tokens = 0, num_seqs = 0, nq = 0, nkv = 0;
    // FP8 KV (PagedKvView::kv_fp8): k_cache / v_cache hold E4M3 bytes, scales are F32 [page][scale_stride floats].
    // INT8 KV (PagedKvView::kv_q8, mutually exclusive with kv_fp8): same 1 B / element + scale layout, symmetric int8.
    bool            kv_fp8       = false;
    const float*    k_scales     = nullptr;
    const float*    v_scales     = nullptr;
    uint64_t        scale_stride = 0;      // F32 elements between consecutive physical pages of the scale slabs
    bool            kv_q8        = false;  // appended after the FP8 fields
};

// Dense causal BF16 WMMA attention * sigmoid(gate). Enqueue-only, capturable (fixed upper-bound grid
// ceil(T / 16) + num_seqs chunk slots with a device-side early exit).
Status gqa_class_f_run(const GqaClassFArgs& a);

// ---- Class F sparse (QSA list) prefill: BF16 WMMA over an explicit per-token key list -------------------------
// Taken by launch_gqa_paged_attn_gate when rows_exact == false, T >= kGqaSparseWmmaMinTokens, nq == 8 * nkv and
// head_dim == 256 (everything else keeps the Class X split-K path).
inline constexpr uint32_t kGqaSparseWmmaMinTokens = 16u;
inline constexpr uint32_t kGqaSparseWmmaRatio     = 8u;  // Q heads per KV head (WMMA columns 0..7)

struct GqaSparseWmmaArgs {
    void*           stream     = nullptr;  // hipStream_t
    const uint16_t* q          = nullptr;  // BF16 [T, nq, 256]
    const uint16_t* gate       = nullptr;  // BF16 [T, nq, 256]
    const uint8_t*  k_cache    = nullptr;
    const uint8_t*  v_cache    = nullptr;
    const int32_t*  page_table = nullptr;
    const int32_t*  tok_pos    = nullptr;
    const int32_t*  tok_slot   = nullptr;
    const int32_t*  cu_seqlens = nullptr;  // optional I32 [num_seqs + 1] for 16-query grouped union-merge path
    const int32_t*  sel        = nullptr;  // I32 [T, sel_stride] ascending positions
    const int32_t*  sel_count  = nullptr;  // I32 [T]
    uint16_t*       out        = nullptr;  // BF16 [T, nq, 256]
    uint64_t        page_stride = 0;
    uint32_t        max_pages = 0, page_tokens = 0;
    uint32_t        num_tokens = 0, num_seqs = 0, sel_stride = 0, nq = 0, nkv = 0;
    // FP8 KV (PagedKvView::kv_fp8): k_cache / v_cache hold E4M3 bytes, scales are F32 [page][scale_stride floats].
    // INT8 KV (PagedKvView::kv_q8, mutually exclusive with kv_fp8): same 1 B / element + scale layout, symmetric int8.
    bool            kv_fp8       = false;
    const float*    k_scales     = nullptr;
    const float*    v_scales     = nullptr;
    uint64_t        scale_stride = 0;      // F32 elements between consecutive physical pages of the scale slabs
    bool            kv_q8        = false;  // appended after the FP8 fields
};

// out[t, h] = softmax(q k^T / 16 over sel[t, 0 .. sel_count[t])) v * sigmoid(gate). One block per (token, KV head),
// all 8 Q heads of the KV head share every 16-key K/V tile (FP32 online softmax and O accumulation; NEVER FP8).
// Rows with slot < 0, pos < 0 or an empty list write zeros. Enqueue-only, capturable, no workspace.
Status gqa_sparse_wmma_run(const GqaSparseWmmaArgs& a);

// ---- [P21-W1] split-D grouped sparse QSA (MAGNETO_Q4_GQA_SPLITD_P21, default 1) -------------------------------------------
// k_gqa_sparse_wmma_grouped_p21 splits head_dim 256 across 2 waves per Q head (128 dims each) and packs 4 Q heads per
// 256-thread workgroup, so the grid has nkv * (ratio / 4) rows. Supported geometry: ratio = nq / nkv a multiple of 4 (>= 4)
// and nkv * (ratio / 4) <= 65535 (grid y); everything else keeps W15 / W17 unchanged. Pure host / device constexpr predicate
// (HipGraph-invariant: depends on host shapes only).
inline constexpr uint32_t kGqaSplitDP21HeadsPerBlock = 4u;

constexpr bool gqa_splitd_p21_geometry_ok(uint32_t nq, uint32_t nkv) noexcept {
    if (nkv == 0u || nq == 0u || nq % nkv != 0u) return false;
    const uint32_t ratio = nq / nkv;
    return ratio >= kGqaSplitDP21HeadsPerBlock && ratio % kGqaSplitDP21HeadsPerBlock == 0u &&
           static_cast<uint64_t>(nkv) * (ratio / kGqaSplitDP21HeadsPerBlock) <= 65535u;
}
static_assert(gqa_splitd_p21_geometry_ok(16u, 2u) && gqa_splitd_p21_geometry_ok(8u, 1u) &&  // TP=1 / TP=2 (ratio 8)
                  gqa_splitd_p21_geometry_ok(8u, 2u) && gqa_splitd_p21_geometry_ok(4u, 1u) &&  // ratio 4
                  !gqa_splitd_p21_geometry_ok(4u, 2u) && !gqa_splitd_p21_geometry_ok(6u, 1u) &&  // ratio 2 / 6
                  !gqa_splitd_p21_geometry_ok(8u, 0u) && !gqa_splitd_p21_geometry_ok(6u, 4u),   // nkv 0 / nq % nkv
              "P21 geometry predicate");

// ---- [P22-W2] decode fusions (MAGNETO_Q4_GQA_DECODE_FUSE_P22, default 1) -------------------------------------------------------
//   (a) k_qsa_score_select_fused_p22 = k_qsa_score_opt + k_qsa_select_opt in ONE launch (the score grid; the LAST-arriving x-block
//       of a sparse row runs the select for that row; dense / invalid rows are selected by x-block 0, no counter touched);
//   (b) k_gqa_attn_split<kKvMode, true> = k_gqa_attn_split + k_gqa_attn_combine in ONE launch (the LAST-arriving split WG of a
//       multi-split (t, kv head) row runs the ascending-split combine for its Q heads; single-split / empty rows finish in place).
// Both are 0-bit-diff vs the unfused pair and rows_exact. The arrival counters CANNOT live in the caller's scratch: the graph's
// `a_attn_ws` / `a_scores` sit in the attention phase of the workspace UNION (aliased by the GDN / PLE / MoE phases, never zeroed),
// so they are module-scope `__device__` arrays in qwen4_gqa_qsa.hip: zero at code-object load (one instance PER DEVICE), every
// launch's last arriver resets its word -> 0 again when the kernel retires (HipGraph replay safe, no memset). Contract: at most one
// in-flight fused launch per device (the same contract as qwen4_router.hip's g_rtf_ticket; all qwen4 attention runs on the rank's
// single compute stream). Geometry bounds (host-checked, else the unfused launches run, bit-identical):
inline constexpr uint32_t kGqaDecodeFuseP22MaxTokens = 16u;  // T <= 16 (decode / verify)
inline constexpr uint32_t kGqaDecodeFuseP22MaxKv     = 64u;  // split counters: [16][64] words

constexpr bool gqa_decode_fuse_p22_attn_geometry_ok(uint32_t num_tokens, uint32_t nkv) noexcept {
    return num_tokens >= 1u && num_tokens <= kGqaDecodeFuseP22MaxTokens && nkv >= 1u && nkv <= kGqaDecodeFuseP22MaxKv;
}
constexpr bool gqa_decode_fuse_p22_qsa_geometry_ok(uint32_t num_tokens) noexcept {
    return num_tokens >= 1u && num_tokens <= kGqaDecodeFuseP22MaxTokens;
}
static_assert(gqa_decode_fuse_p22_attn_geometry_ok(1u, 1u) && gqa_decode_fuse_p22_attn_geometry_ok(16u, 2u) &&
                  !gqa_decode_fuse_p22_attn_geometry_ok(17u, 1u) && !gqa_decode_fuse_p22_attn_geometry_ok(0u, 1u) &&
                  !gqa_decode_fuse_p22_attn_geometry_ok(4u, 65u) && gqa_decode_fuse_p22_qsa_geometry_ok(16u) &&
                  !gqa_decode_fuse_p22_qsa_geometry_ok(17u),
              "P22 geometry predicates");

} // namespace magneto::qwen4::detail

namespace magneto::qwen4 {

// [P21-W1] test hooks (defined in qwen4_gqa_wmma.hip; redeclared verbatim by models/qwen4/tests/test_p21_w1_gqa.inc).
//   override: -1 = env / default (MAGNETO_Q4_GQA_SPLITD_P21 != "0" -> on, unpinned production dispatch only), 0 = off
//   (W15 / W17 unchanged), > 0 = P21 wherever W15 / W17 would run (all KV modes, also on a pinned / forced-W15 dispatch).
//   Host-side only: must not flip while a graph of the attention is alive. The counter counts enqueues / captures, not
//   replays. env_enabled returns the cached (first-read) env value; geometry_ok = detail::gqa_splitd_p21_geometry_ok.
void     qwen4_gqa_set_splitd_p21_override_for_test(int mode);
uint64_t qwen4_gqa_splitd_p21_launches_for_test();
void     qwen4_gqa_reset_splitd_p21_launches_for_test();
bool     qwen4_gqa_splitd_p21_env_enabled_for_test();
bool     qwen4_gqa_splitd_p21_geometry_ok_for_test(uint32_t nq, uint32_t nkv);

// [P22-W2] MAGNETO_Q4_GQA_DECODE_FUSE_P22 hooks (defined in qwen4_gqa_qsa.hip; redeclared verbatim by
// models/qwen4/tests/test_p22_w2_router_qsa.inc). No qwen4_graph.cpp change: the fusions engage inside the existing entry points
//   (a) launch_qsa_index_and_select[_ex] / launch_qsa_score_select_p18: ctx > 2051, 1 <= T <= 16, QSA_7B_OPT on and the score
//       kernel the unfused path would run is k_qsa_score_opt (i.e. NOT the T >= 16 && MAGNETO_Q4_GQA_W12 WMMA score);
//   (b) launch_gqa_paged_attn_gate / launch_gqa_dense_attn_gate when they take the Class X split-K path with 1 <= T <= 16 and
//       1 <= nkv <= 64.
// override: -1 = env / default (MAGNETO_Q4_GQA_DECODE_FUSE_P22 != "0" -> on), 0 = off (unfused pairs), > 0 = on. Host-side only
// (must not flip while a graph of the attention is alive). Counters count fused enqueues / captures, never replays.
void     qwen4_gqa_set_decode_fuse_p22_override_for_test(int mode);
bool     q4_gqa_decode_fuse_p22_enabled() noexcept;
uint64_t qwen4_gqa_decode_fuse_p22_qsa_launches_for_test() noexcept;
uint64_t qwen4_gqa_decode_fuse_p22_attn_launches_for_test() noexcept;
void     qwen4_gqa_reset_decode_fuse_p22_launches_for_test() noexcept;

// [P24-W2] MAGNETO_Q4_PF_QSA_BQ4_P24 hooks (defined in qwen4_gqa_wmma.hip; used by models/qwen4/tests/test_p24_w2_qsa.inc).
// Integer mode: default 1 = kBQ=4 (k_gqa_sparse_wmma_bq4_p24, 128T / 4 waves, 2 head-groups x 2 D-waves), 2 = kBQ=8
// (k_gqa_sparse_wmma_bq8_p24, 256T / 8 waves, 4 head-pairs x 2 D-waves), 0 = fall through to P23 kBQ=16.
// override: -1 = env / default (unpinned production dispatch only), 0 = off (P23 / W15), 1 = bq4, 2 = bq8 (> 0 forces the
// chosen mode wherever the W15 slot is reached and geometry fits: nq == 8 * nkv, hd == 256, sel && sel_count != nullptr).
// Host-side only: must not flip while a graph of the attention is alive. Counters count enqueues / captures, never replays.
void     qwen4_gqa_set_pf_qsa_bq4_p24_override_for_test(int mode);
int      qwen4_gqa_get_pf_qsa_bq4_p24_override_for_test();
int      qwen4_gqa_pf_qsa_bq4_p24_env_mode_for_test();
uint64_t qwen4_gqa_pf_qsa_bq4_p24_launches_for_test();
uint64_t qwen4_gqa_pf_qsa_bq4_p24_mode_launches_for_test(int mode);
void     qwen4_gqa_reset_pf_qsa_bq4_p24_launches_for_test();

// [P27] MAGNETO_Q4_PF_QSA_P27 hooks (defined in qwen4_gqa_wmma.hip; used by models/qwen4/tests/test_p27b_nonmoe_pf.inc).
// Default 1 (exactly "0" disables, env read once and cached). In the W15 / W17 / P23 slot of the grouped sparse QSA prefill (reached
// when P20 / P21 / BQ4_P24 do not take it), with nq == 8 * nkv and sel / sel_count != nullptr, P27 issues TWO launches:
// k_gqa_sparse_wmma_grouped_p23<.., kDenseOnly = true> (exact-dense 16-token blocks, bit-identical to P23 -- the QSA exact-dense
// <= 2051 output is unchanged) and k_gqa_sparse_wmma_bq8_p27 (sparse chunks as two 8-token union blocks, 4 head pairs x 2 key halves
// per 256-thread block, per-key-half online softmax merged once per block; FP32 rounding differences vs P23 only).
// override: -1 = env / default (unpinned production dispatch only: yields to any pinned 7b / W10 / W12 / W15 / W17 / P20 / P21 / P23 /
// BQ4_P24 test override), 0 = off (P23 / W15 / W17 exactly as before), > 0 = on wherever the slot is reached and the geometry fits.
// Host-side only: must not flip while a graph of the attention is alive. The counter counts enqueue pairs / captures, never replays;
// the W15 (and W17) slot counters keep counting the slot.
void     qwen4_gqa_set_pf_qsa_p27_override_for_test(int mode);
int      qwen4_gqa_get_pf_qsa_p27_override_for_test();
bool     qwen4_gqa_pf_qsa_p27_env_enabled_for_test();
uint64_t qwen4_gqa_pf_qsa_p27_launches_for_test();
void     qwen4_gqa_reset_pf_qsa_p27_launches_for_test();

} // namespace magneto::qwen4
