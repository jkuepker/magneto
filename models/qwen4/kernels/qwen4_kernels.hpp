#pragma once

// models/qwen4/kernels/qwen4_kernels.hpp — Host-callable launchers for the reference-grade gfx1201 Qwen4
// kernels (`Qwen/Qwen4-35B-A3B-FP8`, TP=2 local shapes by default). Spec: docs/plans/2026-12-04-architecture.md
// §3.2-3.7; G0-Q tests: models/qwen4/tests/test_qwen4_kernels_gpu.cpp.
//
// PURE C++20 (zero HIP headers, zero device code): `models/qwen4/src/*.cpp` include this file only. Every
// tensor is a `DeviceView`; every launcher enqueues on `stream` and returns a `Status` (argument
// validation -> InvalidArgument, `hipGetLastError` -> BackendError). Launchers never synchronize, allocate
// or read device memory on the host, so all of them are HipGraph-capturable: per-step values (positions,
// slots, sequence lengths, routing) live in device arrays (`Q4Batch`), and the only host scalars are
// shape capacities that are fixed for a captured graph.
//
// Conventions:
//   - BF16 tensors are raw `uint16_t` bit patterns; FP8 tensors are OCP `F8_E4M3FN` bytes (bias 7, no inf,
//     0x7F/0xFF = NaN, subnormals for E == 0), i.e. `torch.float8_e4m3fn`. The kernels decode FP8 with an
//     explicit bit-level helper (never `__hip_fp8_e4m3_fnuz`).
//   - Row-major everywhere. "[T, ...]" tensors are indexed by the token row t in [0, num_tokens).
//   - All normalization / gate / softplus / exp / state math is FP32; BF16 outputs are rounded once (RNE).
//   - Every kernel is compiled IEEE-strict (`-fno-fast-math -ffp-contract=off`, see cmake/HipR9700.cmake)
//     and is `rows_exact`: token row t uses the same instruction and reduction order for every batch size,
//     so a row computed in an R-row launch is bit-identical to the same row computed alone.
//   - Device pointers that feed 16 B vector loads must be 16 B aligned (validated).

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <cstdint>

namespace magneto::qwen4 {

// ============================================================================
// 0. Shapes, constants & shared descriptors
// ============================================================================
inline constexpr uint32_t kQ4Hidden          = 2048;     // hidden_size
inline constexpr uint32_t kQ4HcCount         = 4;        // mHC streams
inline constexpr uint32_t kQ4HcLowrank       = 256;      // mHC low rank
inline constexpr float    kQ4RmsEps          = 1e-6f;    // every RMSNorm variant
inline constexpr float    kQ4RopeTheta       = 10000000.0f;
inline constexpr uint32_t kQ4RotaryDim       = 64;       // int(256 * 0.25); shared by GQA and the QSA indexer
inline constexpr uint32_t kQ4GqaHeadDim      = 256;
inline constexpr uint32_t kQ4GdnHeadDim      = 128;
inline constexpr uint32_t kQ4GdnConvK        = 4;        // GDN causal depthwise conv (dilation 1)
inline constexpr uint32_t kQ4GdnConvHistory  = 3;        // K - 1 rows of conv state
inline constexpr uint32_t kQ4GdnChunk        = 64;       // chunk-64 WY prefill
inline constexpr uint32_t kQ4PleConvK        = 4;        // PLE dilated conv
inline constexpr uint32_t kQ4PleConvDilation = 3;
inline constexpr uint32_t kQ4PleConvHistory  = 9;        // (K - 1) * dilation rows of conv state
inline constexpr uint32_t kQ4QsaHeads        = 4;        // indexer Q heads (1 KV head)
inline constexpr uint32_t kQ4QsaHeadDim      = 128;
inline constexpr uint32_t kQ4QsaCompress     = 4;        // tokens per compressed key group
inline constexpr uint32_t kQ4QsaTopkGroups   = 512;      // budget 2048 tokens
inline constexpr uint32_t kQ4QsaMaxSelected  = kQ4QsaTopkGroups * kQ4QsaCompress + (kQ4QsaCompress - 1); // 2051
inline constexpr uint32_t kQ4MoeTopk         = 8;
inline constexpr uint32_t kQ4MoeMaxExperts   = 256;
inline constexpr uint32_t kQ4Fp8Block        = 128;      // weight_scale_inv block edge (128 x 128)

enum class Q4DType : uint8_t { BF16 = 0, F32 = 1 };

constexpr uint64_t q4_dtype_bytes(Q4DType t) noexcept { return t == Q4DType::BF16 ? 2u : 4u; }
constexpr uint64_t q4_align256(uint64_t b) noexcept { return (b + 255u) & ~uint64_t(255u); }

// A family of fixed-size per-slot state records (conv history, GDN `S`, QSA buffers): record `i` lives at
// `base + i * stride_bytes` (`IStatePool` regions / spec-versioned row copies are addressed by index).
struct SlotStateView {
    DeviceView base;
    uint64_t   stride_bytes = 0;
};

// Ragged token batch. Host scalars are capacities; all per-step content lives in device I32 arrays, so one
// captured graph serves every step with the same (num_tokens, num_seqs).
//   - Tokens of one sequence are contiguous rows [cu_seqlens[s], cu_seqlens[s+1]) in ascending position.
//   - `seq_state_in[s]`  : state record read before the sequence's first token (-1 => zero history/state).
//   - `tok_state_out[t]` : state record written with the state AFTER token t (-1 => not written). Decode:
//     in == out == slot. Prefill: only the last token writes. Spec verify: row r writes row-version r.
//     Recurrent/conv kernels read every input record before writing any output record of the same
//     (sequence, channel/column), so in-place (in == out) is safe.
//   - `tok_pos[t]` : absolute position (RoPE, causal bound, KV slot, QSA groups). `tok_slot[t]`: row of the
//     paged-KV page table and index of the per-slot QSA buffers.
struct Q4Batch {
    uint32_t   num_tokens = 0;
    uint32_t   num_seqs   = 0;
    DeviceView cu_seqlens;     // I32 [num_seqs + 1]  (conv / GDN kernels)
    DeviceView seq_state_in;   // I32 [num_seqs]      (conv / GDN kernels)
    DeviceView tok_state_out;  // I32 [num_tokens]    (conv / GDN kernels)
    DeviceView tok_pos;        // I32 [num_tokens]    (GQA / QSA kernels)
    DeviceView tok_slot;       // I32 [num_tokens]    (GQA / QSA kernels)
};

// ============================================================================
// 1. RMSNorm variants (`qwen4_rmsnorm.hip`, §3.2) — FP32 math, eps = 1e-6, one rounding at the end.
// ============================================================================
// Zero-centered `Qwen4MoeTextRMSNorm`: y = x * rsqrt(mean_g(x^2) + eps) * (1 + w), per contiguous group of
// `group_size` elements; `w` is BF16 [weight_groups * group_size] and group g uses
// w[(g % weight_groups) * group_size + c] (weight_groups = 1: one vector shared by all groups; = hc: per-stream). Any group size >= 1 (single wave
// for group_size <= 256, 8-wave block + LDS reduction above). x: BF16|F32, y: BF16|F32 (may alias x when
// the dtypes match).
Status launch_zero_centered_rmsnorm(HipStream& stream, const DeviceView& x, Q4DType x_dtype,
                                    const DeviceView& w, const DeviceView& y, Q4DType y_dtype,
                                    uint32_t num_groups, uint32_t group_size, float eps = kQ4RmsEps,
                                    uint32_t weight_groups = 1u);
// BF16 -> BF16 and BF16 -> F32 shorthands.
Status launch_zero_centered_rmsnorm_bf16(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                         const DeviceView& y, uint32_t num_groups, uint32_t group_size,
                                         float eps = kQ4RmsEps, uint32_t weight_groups = 1u);
Status launch_zero_centered_rmsnorm_f32(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                        const DeviceView& y_f32, uint32_t num_groups, uint32_t group_size,
                                        float eps = kQ4RmsEps, uint32_t weight_groups = 1u);

// One-centered gated `Qwen4MoeTextRMSNormGated` (ONLY `linear_attn.norm`):
//   y = (x * rsqrt(mean_g(x^2) + eps) * w) * sigmoid(z);  x, z, y BF16 [num_groups * group_size], w BF16 [group_size].
Status launch_gated_rmsnorm_bf16(HipStream& stream, const DeviceView& x, const DeviceView& z,
                                 const DeviceView& w, const DeviceView& y, uint32_t num_groups,
                                 uint32_t group_size = kQ4GdnHeadDim, float eps = kQ4RmsEps);
bool q4_gated_rms_hadq_w14_enabled() noexcept;
Status launch_gated_rmsnorm_had_quant_w14(HipStream& stream, const DeviceView& x, const DeviceView& z,
                                          const DeviceView& w, const DeviceView& suh_f16, const DeviceView& dense_ws,
                                          uint32_t T, uint32_t nv, float eps, uint64_t a_i8_off,
                                          uint64_t a_scale_off, uint64_t done_off, uint64_t done_bytes);
void q4_set_gdn_rms_fitq_p17_override_for_test(int mode);
bool q4_gdn_rms_fitq_p17_enabled() noexcept;
Status launch_q4_gdn_gated_rmsnorm_fitq_quant_p17(HipStream& stream, const DeviceView& o, const DeviceView& z,
                                                  const DeviceView& norm_w, const DeviceView& sign_in_u32,
                                                  const DeviceView& a_i8_out, const DeviceView& amax_out,
                                                  const DeviceView& suma_out, uint32_t T, uint32_t nv, float eps);
// FITQ 2.0 twin: fuses GDN gated RMSNorm + `rot_in == 128` block-128 dynamic A8 quantization (`nv in {16, 32}`,
// `kQ4GdnHeadDim == 128`, 0-bit-diff vs `launch_gated_rmsnorm_bf16` + `launch_fitq2_rotate_quant_a8_b128`).
Status launch_q4_gdn_gated_rmsnorm_fitq2_quant(HipStream& stream, const DeviceView& o, const DeviceView& z,
                                               const DeviceView& norm_w, const DeviceView& sign_in_u32,
                                               const DeviceView& a_i8_out, const DeviceView& scale_blk_out,
                                               const DeviceView& wsuma_out, uint32_t T, uint32_t nv, float eps);

// Greedy argmax of F32 logits [num_rows, vocab_local] -> out_ids I32 [num_rows] (rank-local column index),
// out_vals F32 [num_rows] (the winning value). NaN is treated as -inf (never beats a finite value), ties pick
// the lowest index, an all-non-finite row yields index 0 -- identical to `Qwen4Graph::greedy()`'s host loop.
// Graph-capturable. One workgroup per row.
Status launch_q4_argmax_f32(HipStream& stream, const DeviceView& logits_f32, const DeviceView& out_ids,
                            const DeviceView& out_vals, uint32_t num_rows, uint32_t vocab_local);

// DFlash2 target-tap capture into the token-major interleaved tap buffer dst BF16 [T, num_taps, H]:
//   mode 0 (Copy)    dst[t, tap_idx, :] = src[t, :]                       (src BF16 [T, H])
//   mode 1 (Stream0) dst[t, tap_idx, :] = src[t, 0, :]                    (src BF16 [T, hc, H])
//   mode 2 (Mean)    dst[t, tap_idx, :] = bf16_rne(mean_s src[t, s, :])   (src BF16 [T, hc, H], F32 sum in stream order)
// Pure elementwise, no private arrays, graph-capturable.
enum class Q4TapSrc : uint32_t { Copy = 0, Stream0 = 1, Mean = 2 };
Status launch_q4_capture_tap_bf16(HipStream& stream, const DeviceView& src, const DeviceView& dst, uint32_t num_tokens,
                                  uint32_t hidden, uint32_t hc, uint32_t num_taps, uint32_t tap_idx, Q4TapSrc mode);

// One output of a fused multi-projection launch: y[T, n] = x @ w[n, K]^T (BF16 w, BF16 or F32 y).
struct MultiLinearTarget {
    DeviceView w;
    DeviceView y;
    uint32_t   n = 0;
};

// Fused `y_i = x @ w_i^T` for 1..4 projections sharing one BF16 x [T, K] (K % 8 == 0): a single launch with the
// EXACT `launch_dense_gemv_bf16` reduction order (2 rows / wave32, MB in {1,4,8,16}), so every output element is
// bit-identical to the separate dense launches and rows_exact (row t of T rows == the row alone). All outputs
// share `f32_out`. Graph-capturable.
Status launch_q4_multi_linear_bf16(HipStream& stream, const DeviceView& x, const MultiLinearTarget* targets,
                                   uint32_t count, uint32_t T, uint32_t K, bool f32_out);

// Fused Split-K (8 waves across K) tiny-N dual projection: y_a = x @ w_a^T, y_b = x @ w_b^T (BF16 in & out,
// 2 * N blocks of 256 threads). Deterministic fixed wave-ascending reduction -> rows_exact (0-bit-diff across T).
Status launch_q4_gdn_ab_bf16(HipStream& stream, const DeviceView& x, const DeviceView& w_a, const DeviceView& w_b,
                             const DeviceView& y_a, const DeviceView& y_b, uint32_t T, uint32_t N, uint32_t K);
bool q4_gdn_ab_hadq_w14_enabled() noexcept;
Status launch_q4_gdn_ab_had_quant_w14(HipStream& stream, const DeviceView& x, const DeviceView& w_a,
                                      const DeviceView& w_b, const DeviceView& suh_f16, const DeviceView& y_a,
                                      const DeviceView& y_b, const DeviceView& dense_ws, uint32_t T, uint32_t N,
                                      uint32_t K, uint64_t a_i8_off, uint64_t a_scale_off, uint64_t done_off,
                                      uint64_t done_bytes);

// [P13-W3] rows_exact split-K BF16-WMMA MoE router: y[m, n] (F32) = x[m, k] @ w[n, k]^T for m <= 16, n % 16 == 0
// (production n = 256 experts), k == 2048 (kQ4Hidden), x / w BF16, 16 B aligned. ONE launch, grid n / 16 blocks of
// split_k in {4, 8} waves (default 8): wave w owns K slice [w * k / split_k, (w + 1) * k / split_k), streams its weight
// row slice (4 x 16 B contiguous per lane per 64-K group, the matching x slice as the B operand, all loads issued before
// the first WMMA) through v_wmma_f32_16x16x16_bf16 into ONE FP32 accumulator chain, and the split_k partials are merged
// in ascending wave order through LDS (zero atomics, zero workspace). Padded token columns are zero B operands, so row t
// of an m-row launch is 0-bit-diff vs the same row alone and vs any other m (M = 1 == 4 == 8 == 16). FP32 accumulation
// of exact BF16 products: ~1e-6 relative vs an FP64 reference (differs from the hipBLASLt / GEMV router in the last
// ulps only). The launcher is unconditional; callers select it with q4_router_wmma_enabled().
Status launch_q4_router_bf16_wmma(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& y_f32,
                                  uint32_t m, uint32_t n = 256u, uint32_t k = kQ4Hidden, uint32_t split_k = 8u);
// MAGNETO_Q4_ROUTER_WMMA (default 0; "1" enables; read once and cached).
bool q4_router_wmma_enabled() noexcept;
// Test hook: -1 = env / default, 0 = off, non-zero = on.
void q4_router_set_wmma_override_for_test(int mode);

// [P14-W2] rows_exact split-K SIMT MoE router (IEEE-strict, qwen4_router.hip): y[m, n] (F32) = x[m, k] @ w[n, k]^T for
// 1 <= m <= 16, n % 4 == 0 (n <= 65536), k == 2048; x / w BF16 16 B aligned, y 4 B aligned. ONE launch, grid n / 4 blocks
// (+ stall-window padding) of 256 threads: wave w owns K slice [256 w, 256 w + 256), lane 8 e + kl owns expert n0 + e and
// 32 K of the slice; per (token, expert) one exact FP32 fmaf chain (BF16 products are exact) -> 8-lane butterfly -> the 8
// wave partials summed ascending through LDS. Row t is 0-bit-diff for every m (rows_exact); |y - dense GEMV| ~ 1e-6
// relative (a different fixed FP32 order than launch_dense_gemv_bf16 / launch_q4_multi_linear_bf16). Graph-capturable.
Status launch_q4_router_bf16_fast(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& y_f32,
                                  uint32_t m, uint32_t n = 256u, uint32_t k = kQ4Hidden);
// MAGNETO_Q4_ROUTER_FAST (default 0; "1" enables; read once and cached). The launcher above is unconditional: router
// callers (Qwen4Graph::router_bf16) select it with this knob.
bool q4_router_fast_enabled() noexcept;
// Test hook: -1 = env / default, 0 = off, non-zero = on.
void q4_router_set_fast_override_for_test(int mode);

// [P14-W2] Same contract as launch_moe_topk_softmax restricted to num_experts == 256, 1 <= topk <= 8: one wave per token
// row (4 rows per block). ids AND weights are bit-identical to launch_moe_topk_softmax for every input, including ties
// (lowest expert id first), NaN / +-inf logits (the reference's -1 ids / sentinel weights are reproduced) and both
// norm_topk_prob settings. Graph-capturable.
Status launch_q4_topk_softmax_fast(HipStream& stream, const DeviceView& logits, const DeviceView& topk_ids,
                                   const DeviceView& topk_w, uint32_t num_tokens, uint32_t num_experts = kQ4MoeMaxExperts,
                                   uint32_t topk = kQ4MoeTopk, bool norm_topk_prob = true);
// [P15-W2] MAGNETO_Q4_TOPK_FAST (default 1; "0" disables; read once and cached): selects launch_q4_topk_softmax_fast for
// E == 256, topk <= 8 independently of MAGNETO_Q4_ROUTER_FAST (whose non-exact router changes logits). The launcher above
// is unconditional and bit-identical to launch_moe_topk_softmax, so enabling it never changes ids / weights.
bool q4_topk_fast_enabled() noexcept;
// Test hook: -1 = env / default, 0 = off, non-zero = on.
void q4_topk_set_fast_override_for_test(int mode);

// [P15-W2] High-CU split-K SIMT router with the EXACT IEEE-FP32 K-summation order of dense_gemv_bf16_p12_kernel
// (launch_dense_gemv_bf16 / the rows_exact linear_bf16 router fallback, F32 out): logits are 0-bit-diff vs that GEMV for
// every input (incl. signed zeros, inf / NaN propagation), at any m. y[m, n] (F32) = x[m, k] @ w[n, k]^T for 1 <= m <= 16,
// n % 4 == 0 (n <= 65536), k == 2048; x / w BF16 16 B aligned, y 4 B aligned. ONE launch, grid n / 4 blocks (64 WGs at
// n = 256, + stall-window padding) of 8 waves: wave w computes the w-th term (8-element chunk 32 w + l, plain multiply +
// 7 fmaf) of every dense lane chain l, the terms are replayed from 0.0f in ascending w through LDS, then the dense xor 1..16
// butterfly. rows_exact (row t of an m-row launch == the row alone). Graph-capturable.
Status launch_q4_router_bf16_exact_fast(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                        const DeviceView& y_f32, uint32_t m, uint32_t n = 256u, uint32_t k = kQ4Hidden);
// MAGNETO_Q4_ROUTER_EXACT_FAST (default 1; "0" disables; read once and cached). The launcher is unconditional; router
// callers (Qwen4Graph::router_bf16) may select it with this knob ONLY in place of the rows_exact dense-GEMV fallback
// (linear_bf16 rows_exact = true -> launch_dense_gemv_bf16: identical logits), in <= 16-row chunks; the !rows_exact
// fallback is hipBLASLt (different order).
bool q4_router_exact_fast_enabled() noexcept;
// Test hook: -1 = env / default, 0 = off, non-zero = on.
void q4_router_set_exact_fast_override_for_test(int mode);

// [P16-W2] Fused exact router + top-k / softmax, ONE launch (replaces launch_q4_router_bf16_exact_fast +
// launch_q4_topk_softmax_fast for m <= 16): logits = launch_q4_router_bf16_exact_fast's (0-bit-diff vs the rows_exact dense
// GEMV), ids / weights = launch_q4_topk_softmax_fast's (== launch_moe_topk_softmax, ties / NaN / inf included). Supported:
// 1 <= m <= 16, n == 256 (experts), k == 2048, 1 <= topk <= 8; x / w 16 B aligned, logits / ids / weights 4 B aligned.
// `logits_f32` ([m, 256] F32) is REQUIRED -- not optional: it is the staging buffer the last-finishing workgroup reads back
// for the top-k tail; afterwards it holds the exact logits (callers that do not need them may pass any scratch of that size,
// e.g. the existing router logits buffer). Implementation: last-block ticket (static __device__ counter, reset by the last
// block; agent-scope relaxed atomics, no acquire fence / global_inv). ONE in-flight fused launch per device (not safe for two
// concurrent streams on the same device). Graph-capturable.
Status launch_q4_router_topk_bf16_exact(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                        const DeviceView& logits_f32, const DeviceView& topk_ids,
                                        const DeviceView& topk_w, uint32_t m, uint32_t n = 256u, uint32_t k = kQ4Hidden,
                                        uint32_t topk = kQ4MoeTopk, bool norm_topk_prob = true);
// MAGNETO_Q4_ROUTER_TOPK_FUSED (default 1; "0" disables; read once and cached). Callers (Qwen4Graph) select the fused
// launcher with this knob together with q4_router_exact_fast_enabled() && q4_topk_fast_enabled()-equivalent conditions.
bool q4_router_topk_fused_enabled() noexcept;
// Test hook: -1 = env / default, 0 = off, non-zero = on.
void q4_router_set_topk_fused_override_for_test(int mode);

// [P19-W2] MAGNETO_Q4_GDN_SUBCHUNK_P19 (qwen4_gdn_wmma.hip; default 1, "0" disables): the GDN chunk64 prefill's default sub-chunk size for
// long single-sequence prefills is 1024 tokens instead of 512 when neither MAGNETO_Q4_GDN_PREFILL_SUBCHUNK nor the sub-chunk test override
// picks one (falls back to 512 when the workspace cannot hold a 1024-token slice + the carry buffer). Outputs / final S are bit-identical
// for every sub-chunk size. Read once on the host (never inside a graph). Test hook: -1 = env / default (on), 0 = off, other = on.
// `qwen4_gdn_prefill_subchunk_for_test()` = the sub-chunk size in effect right now (override / env / P19 default; 0 = no sub-chunking).
void     qwen4_gdn_set_subchunk_p19_override_for_test(int mode);
uint32_t qwen4_gdn_prefill_subchunk_for_test() noexcept;

// [P16-W15] 64-WG fused BF16-WMMA router + top-k/softmax (`rows_exact`, M = 1..16, E = 256, K = 2048, 1 <= topk <= 8).
// Uses a caller-provided persistent self-resetting workspace (`q4_router_wmma_fused_w15_ws_bytes()` bytes, zeroed at init).
void     q4_router_set_wmma_fused_w15_override_for_test(int mode);
bool     q4_router_wmma_fused_w15_enabled() noexcept;
uint64_t q4_router_wmma_fused_w15_launches_for_test() noexcept;
uint64_t q4_router_wmma_fused_w15_ws_bytes() noexcept;
Status   launch_q4_router_topk_bf16_wmma_w15(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                             const DeviceView& lg, const DeviceView& ids, const DeviceView& wts,
                                             const DeviceView& wmma_ws, uint32_t m, uint32_t n = 256u,
                                             uint32_t k = kQ4Hidden, uint32_t topk = kQ4MoeTopk, bool renorm = true);

// [P16-W2] MAGNETO_Q4_HC_PREFILL_1PASS (default 0; "1" enables the 1-pass RMSNorm-linearity down + bm64 up sequence;
// default 0 = two-kernel P9C f16_bm64 down + f16 up sequence, whose up kernel is bm64 or bm32 per MAGNETO_Q4_HC_UP_BM64;
// read once and cached):
// Class F prefill (hc_collapse_f_wmma, T >= 256 or the f16 override) takes the single-pass RMSNorm-linearity down kernel
// (ONE pass over h: per-stream sum(h^2) + direct BF16 WMMA of h * (1 + w); r_inv applied per stream to the accumulators) and the
// BM = 64 direct-BF16 up + mix kernel. Test hook: -1 = env / default, 0 = off, non-zero = on.
bool q4_hc_prefill_1pass_enabled() noexcept;
void hc_set_prefill_1pass_override_for_test(int mode);

// [P16-W6] MAGNETO_Q4_HC_UP_BM64 (default 1; "0" disables; read once and cached): in the legacy two-kernel prefill sequence
// (f16 WMMA enabled, !q4_hc_prefill_1pass_enabled()) the up + mix launch is k_hc_up_mix_wmma_f16_bm64 (64-token tile) instead of
// k_hc_up_mix_wmma_f16_bm32. The down kernel and its r_inv / d outputs are unchanged. Test hook: -1 = env / default,
// 0 = off, non-zero = on.
bool q4_hc_up_bm64_enabled() noexcept;
void hc_set_up_bm64_override_for_test(int mode);

// [P16-W7] MAGNETO_Q4_HC_PREFILL_W7 (default 1; "0" = the Wave 6 k_hc_norm_down_wmma_f16_bm64 + k_hc_up_mix_wmma_f16_bm64 / bm32 pair;
// read once and cached): in the legacy two-kernel prefill sequence (hc_collapse_f_wmma with f16 WMMA enabled and
// !q4_hc_prefill_1pass_enabled(); hc == 4, H == 2048, lowrank % 16 == 0 && <= 256) the down + up launches are
// k_hc_norm_down_wmma_f16_bm32_w7 (BM = 32 tokens, grid ceil(T / 32) = 128 blocks at T = 4096 => 2 WG / CU, 32 accumulator VGPRs,
// W_down straight into registers, double-buffered activation staging, ONE block barrier per 64-wide K chunk) and
// k_hc_up_mix_wmma_f16_bm32_w7 (d staged once for all four streams behind ONE block barrier, W_up straight into registers).
// Same r_inv / d / inj / x layouts and the same chunk-scaled FP16 recipe: x / d agree with Wave 6 to FP16 chunk-scaling
// rounding, r_inv / inj to FP32 rounding; deterministic. Test hook: -1 = env / default, 0 = Wave 6, non-zero = W7; any explicit
// 0 / 1 also lowers the fused-WMMA minimum token count to 64 (like hc_set_prefill_1pass_override_for_test; production T < 256
// stays on hipBLASLt).
bool q4_hc_prefill_w7_enabled() noexcept;
void hc_set_prefill_w7_override_for_test(int mode);

// [P16-W7] MAGNETO_Q4_HC_MT_WMMA (default 0, opt-in; "1" enables; read once and cached): rows_exact decode mHC at M = T = 5..16 (hc == 4,
// H == 2048, lowrank == 256, per-row INT8 shadows, 16 B aligned views) when neither the explicit WMMA-exact mode
// (MAGNETO_Q4_HC_WMMA_EXACT = 1 / 2) nor the native int8_w32 path (MAGNETO_Q4_HC_INT8_DIRECT) applies: the Class X collapse /
// write + collapse / read-from-hn run an EXACT (hi, lo) BF16 WMMA sequence on the INT8 shadows (W_down read once for all <= 16
// tokens by a Split-K = 8 WMMA down: k_hc_down_x_i8_mt_wmma_p1 (+ the exact SIMT-order W_inj dots, direct to inj) ->
// k_hc_down_x_i8_mt_wmma_p2 (ascending split sum + scale + silu), then k_hc_up_mix_x_i8_mt_wmma). NO atomic counter / done slice
// (launch_hc_read_from_hn on TP = 2 never zeroes one). M = 1..4 and M >= 17 are untouched (SIMT vec16 path). The reduction order
// is independent of M and of the token column (inactive token columns are masked to zero), so a row of an M = 5..16 launch is
// 0-bit-diff vs the same row in any other M in 5..16 launch; inj is 0-bit-diff vs the SIMT path; dws / x differ from the SIMT
// path only by FP32 reassociation (rel_l2 << 2e-3). Test hook: -1 = env / default, 0 = off, non-zero = on.
bool q4_hc_mt_wmma_enabled() noexcept;
void hc_set_mt_wmma_override_for_test(int mode);

// Fast-math BF16-WMMA dense linear for !rows_exact medium batches M in [9, 16], N <= 4096, K % 128 == 0.
// N >= 1024 && (N & 31) == 0 runs a single-launch block-local 4-way K-split (workspace unused).
// N < 1024 && (N & 15) == 0 && (K & 511) == 0 runs Split-K=4 into workspace (>= 4 * M * N * 4 B).
constexpr uint64_t q4_linear_bm16_workspace_bytes(uint32_t max_m = 16u, uint32_t max_sk_n = 1024u) noexcept {
    return q4_align256(4ULL * max_m * max_sk_n * sizeof(float));
}
Status launch_q4_linear_bf16_wmma_bm16(HipStream& stream, const DeviceView& x, const DeviceView& w,
                                       const DeviceView& y, const DeviceView& workspace, uint32_t m, uint32_t n,
                                       uint32_t k, bool f32_out);

// ============================================================================
// 2. mHC 4-stream hyper-connections (`qwen4_mhc.hip`, §3.3)
// ============================================================================
struct HcWeights {
    DeviceView norm_w;     // BF16 [hc * H]           hc_norm (zero-centered; stream s reads w[s*H + c], weight_groups = hc)
    DeviceView w_down;     // BF16 [lowrank, hc * H]
    DeviceView w_up;       // BF16 [hc * H, lowrank]
    DeviceView w_inj;      // BF16 [hc, hc * H]       (ignored by launch_hc_mixer)
    // Optional per-row symmetric INT8 shadows for Class X (decode/verify); Class F (prefill) uses BF16 above.
    DeviceView w_down_i8;  // I8   [lowrank, hc * H]
    DeviceView w_down_s;   // F32  [lowrank]
    DeviceView w_up_i8;    // I8   [hc * H, lowrank]
    DeviceView w_up_s;     // F32  [hc * H]
    uint32_t   hidden  = kQ4Hidden;
    uint32_t   hc      = kQ4HcCount;
    uint32_t   lowrank = kQ4HcLowrank;
    // [12-8] Optional NATIVE EXL3-INT8 `int8_w32` mix weights: group-32 symmetric INT8 with one F16 scale per 32
    // consecutive columns of a row, `w[r, c] = f16(scale[r, c / 32]) * q[r, c]` (the checkpoint bytes of
    // `<module>.int8_w32` / `.int8_w32_scales`, or `launch_hc_quantize_w32` output). When all four are valid and the
    // geometry is the production one (`hc_w32_supported`), Class X (decode / verify / MTP, any T) runs the `sudot4`
    // kernels on them and ignores the per-row shadows above; Class F (prefill) keeps reading the BF16 tensors.
    // Appended AFTER `lowrank` with default initializers so positional `HcWeights{...}` initializers stay valid.
    DeviceView w_down_q  = {};  // I8   [lowrank, hc * H]
    DeviceView w_down_qs = {};  // F16  [lowrank, hc * H / 32]
    DeviceView w_up_q    = {};  // I8   [hc * H, lowrank]
    DeviceView w_up_qs   = {};  // F16  [hc * H, lowrank / 32]
};

// Startup per-row symmetric INT8 quantization (`rows x cols` BF16 -> `rows x cols` I8 + `rows` F32 scales).
Status launch_hc_quantize_i8(HipStream& stream, const DeviceView& w_bf16, const DeviceView& w_i8,
                             const DeviceView& w_scale_f32, uint32_t rows, uint32_t cols);

// ---- [12-8] Native `int8_w32` (group-32 INT8 + F16 scales) mHC mix weights -----------------------------------
// `int8_w32` group size: columns per F16 scale (== `kExl3Int8GroupSize` of the EXL3 loader).
inline constexpr uint32_t kQ4HcW32Group = 32;

// Startup group-32 symmetric INT8 quantization of a BF16 matrix (MAGNETO_Q4_HC_QUANT_Q8=1; `cols % 32 == 0`,
// 16 B aligned views): per 32 consecutive columns of a row, the GGML `Q8_0` form of
// `pack_exl3_int8.py::f16_to_q8_0` (IEEE RNE for the F16 scale):
//   d = f16_rne(amax / 127),  q[i] = clamp(rint(w[i] * (1 / f32(d))), -127, 127)   (d == 0 -> q = 0).
// `w_q` I8 [rows, cols], `w_scale_f16` F16 [rows, cols / 32]. LOSSY vs the BF16 source (opt-in only).
Status launch_hc_quantize_w32(HipStream& stream, const DeviceView& w_bf16, const DeviceView& w_q,
                              const DeviceView& w_scale_f16, uint32_t rows, uint32_t cols);

// MAGNETO_Q4_HC_INT8_DIRECT (default 1): run Class X on the native `int8_w32` tensors of an `HcWeights` that carries
// them. `0` ignores them (per-row INT8 shadow / BF16 kernels, exactly the pre-[12-8] dispatch). Read once and cached;
// the launch sequence is a pure function of the static config (HipGraph-invariant).
bool hc_int8_direct_enabled() noexcept;

// MAGNETO_Q4_HC_QUANT_Q8 (default 0, opt-in): the graph quantizes the F16 / BF16 mHC mix weights that have NO native
// `int8_w32` tensor (v3, EXL3-INT8 layers 0..19, MTP) to `int8_w32` at load (`launch_hc_quantize_w32`) so the whole
// model runs the native kernels. LOSSY: changes logits; the default keeps those modules bit-identical.
bool hc_quant_q8_enabled() noexcept;

// True when Class X will run the native `int8_w32` kernels for `w`: MAGNETO_Q4_HC_INT8_DIRECT on, all four native
// views present / large enough / 16 B aligned, hc == 4, hidden == 2048, lowrank == 256, 16 B aligned `norm_w` (and
// `w_inj` when `with_inj`). Otherwise Class X uses the per-row shadows / BF16 tensors as before.
bool hc_w32_supported(const HcWeights& w, bool with_inj) noexcept;

// Scratch of the native path, appended to the Class X scratch: the RMSNorm output quantized to 16 bit per 32-column
// group -- hq U8 [T, hc*H / 32, 64] (per group: 32 high bytes (signed), then 32 low bytes (unsigned)) and
// ha F32 [T, hc*H / 32] (the group's quantization step, hn ~= ha * (256 * hi + lo)).
constexpr uint64_t hc_w32_scratch_bytes(uint32_t num_tokens, uint32_t hidden = kQ4Hidden,
                                        uint32_t hc = kQ4HcCount) noexcept {
    const uint64_t k = uint64_t(hc) * hidden;
    return q4_align256(uint64_t(num_tokens) * k * 2u) +
           q4_align256(uint64_t(num_tokens) * ((k + kQ4HcW32Group - 1u) / kQ4HcW32Group) * 4u);
}

// Byte offset of that scratch inside the Class X workspace == the pre-[12-8] Class X scratch size:
// hn F32 [T, hc*H] + d F32 [T, lowrank + hc].
constexpr uint64_t hc_w32_scratch_offset(uint32_t num_tokens, uint32_t hidden = kQ4Hidden, uint32_t hc = kQ4HcCount,
                                         uint32_t lowrank = kQ4HcLowrank) noexcept {
    return q4_align256(uint64_t(num_tokens) * hc * hidden * 4u) +
           q4_align256(uint64_t(num_tokens) * (lowrank + hc) * 4u);
}

// [P14-W2] Bytes of the WMMA-exact p1 "done" counter slice (U32 [64], one per row tile; <= 17 used) carried by every
// mHC workspace (Class X: after the split-K partials inside the w32 scratch; Class F-i8: after them inside the u region).
// The norm launch that precedes p1 zeroes it and the elected p1 blocks reset their entry, so it needs no host init and
// there is no device-global state: concurrent launches with distinct workspaces are independent.
inline constexpr uint64_t kQ4HcDoneBytes = 256;

// Scratch for the Class X launch_hc_read / launch_hc_mixer: hn F32 [T, hc*H] + d F32 [T, lowrank + hc]
// (+ [12-8] the native int8_w32 activation scratch; the hn / d offsets are unchanged) + [P14-W2] kQ4HcDoneBytes of
// slack covering the done slice. At the production geometry this is ~50 KiB / token, still below
// hc_class_f_workspace_bytes() (~66 KiB / token).
constexpr uint64_t hc_workspace_bytes(uint32_t num_tokens, uint32_t hidden = kQ4Hidden, uint32_t hc = kQ4HcCount,
                                      uint32_t lowrank = kQ4HcLowrank) noexcept {
    return hc_w32_scratch_offset(num_tokens, hidden, hc, lowrank) + hc_w32_scratch_bytes(num_tokens, hidden, hc) +
           kQ4HcDoneBytes;
}

// h[t, s, :] = x[t, :] for every stream s.  x BF16 [T, H] -> h BF16 [T, hc, H].
Status launch_hc_enter(HipStream& stream, const DeviceView& x, const DeviceView& h,
                       uint32_t num_tokens, uint32_t hidden = kQ4Hidden, uint32_t hc = kQ4HcCount);

// Embedding gather (replaces per-token d2d row copies): x_out[t, :] = table[token_ids[t], :]. table BF16 [V, H],
// token_ids I32 [T] (device, pre-validated < V by the host), x_out BF16 [T, H]. H % 8 == 0, 16 B aligned views.
Status launch_embed_gather(HipStream& stream, const DeviceView& table, const DeviceView& token_ids,
                           const DeviceView& x_out, uint32_t num_tokens, uint32_t hidden = kQ4Hidden);

// Fused embedding gather + `enter`: x_out[t, :] = table[ids[t], :] AND h_out[t, s, :] = the same row for all s.
// One launch, bit-identical to launch_embed_gather followed by launch_hc_enter.
Status launch_hc_enter_embed(HipStream& stream, const DeviceView& table, const DeviceView& token_ids,
                             const DeviceView& x_out, const DeviceView& h_out, uint32_t num_tokens,
                             uint32_t hidden = kQ4Hidden, uint32_t hc = kQ4HcCount);

// hn = hc_norm(h) (FP32); d = silu((W_down @ hn) / hc); a = sigmoid(W_up @ d); x = mean_s(a[s] * hn[s]);
// inj = 2 * sigmoid((W_inj @ hn) / hc).  h BF16 [T, hc, H] -> x BF16 [T, H], inj F32 [T, hc].
// Class X (this function, IEEE-strict SIMT, multi-wave K-split, weight reuse over <= 16 tokens): a token row is
// bit-identical for any num_tokens / position in the batch (decode, verify, MTP) and any geometry works.
// Prefill uses the Class F twins below (launch_hc_read_f / launch_hc_mixer_f) when hc_class_f_supported().
Status launch_hc_read(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                      const DeviceView& inj_out, const DeviceView& workspace, uint32_t num_tokens,
                      float eps = kQ4RmsEps);

// In place: h[t, s, d] = bf16(float(h[t, s, d]) + inj[t, s] * float(y[t, d])).  y BF16|F32 [T, H].
Status launch_hc_write(HipStream& stream, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                       const DeviceView& inj, uint32_t num_tokens, uint32_t hidden = kQ4Hidden,
                       uint32_t hc = kQ4HcCount);

// Exit collapse `hyper_connection_mixer` (use_combine=False): the read half without `inj`.
Status launch_hc_mixer(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                       const DeviceView& workspace, uint32_t num_tokens, float eps = kQ4RmsEps);

// ---- [12-3] / [12-7] Fused hc_write + hc_read (Class X decode / verify, num_tokens <= 16) ----------------------
// Bit-identical (h, inj, x_out: 0-bit-diff) to
//     launch_hc_write(stream, h, y, y_dtype, inj, T, w.hidden, w.hc);    // h += inj * y with the PREVIOUS gains
//     launch_hc_read(stream, w, h, x_out, inj, workspace, T, eps);      // collapse of the updated h, NEW gains -> inj
// with the write + RMSNorm work shared. MAGNETO_Q4_HC_FUSE_WRITE_NORM selects how:
//   1 (default, [12-7]): `k_hc_write_norm_x` -- one block per (stream, token) writes h in place and emits hn F32, i.e.
//       the write and the norm statistics are computed exactly ONCE -- followed by the unfused vec16 down and
//       up + mix kernels. 3 launches at any T (unfused: 3 at T == 1 with a heavier down kernel, 4 at T >= 2).
//   2 ([12-3] legacy, A/B only -- measured LOSS at T = 8): `k_hc_write_norm_down_x_i8` (all 130 down blocks re-derive
//       bf16(h + inj * y) + norm from the read-only live buffers and stage them) and the vec16 up + mix kernel, which
//       also commits the staged residual / gains over `h` / `inj`. 2 launches.
//   0: the unfused sequence above.
// `inj` is in/out. Fused only when `hc_write_read_supported()`; otherwise the call runs the unfused sequence above,
// so it is always valid where that sequence is. Launches only (HipGraph-capture safe). `y` must not alias `workspace`.
// [12-8] When `hc_w32_supported(w, true)` the fused call is the NATIVE int8_w32 sequence instead (any knob value but
// 0): `k_hc_norm_w32_x` (write in place + RMSNorm + 16-bit activation quantization, once) -> `k_hc_down_w32` ->
// `k_hc_up_mix_w32`, bit-identical to launch_hc_write + the native launch_hc_read.
inline constexpr uint32_t kQ4HcWriteReadMaxTokens = 16;

// Class X scratch (hc_workspace_bytes) + staging (mode 2 only): h' BF16 [T, hc*H] + inj' F32 [T, hc].
constexpr uint64_t hc_write_read_workspace_bytes(uint32_t num_tokens, uint32_t hidden = kQ4Hidden,
                                                 uint32_t hc = kQ4HcCount, uint32_t lowrank = kQ4HcLowrank) noexcept {
    return hc_workspace_bytes(num_tokens, hidden, hc, lowrank) +
           q4_align256(uint64_t(num_tokens) * hc * hidden * 2u) + q4_align256(uint64_t(num_tokens) * hc * 4u);
}

// MAGNETO_Q4_HC_FUSE_WRITE_NORM != 0 (default 1 = [12-7] split; 2 = [12-3] legacy; read once and cached).
bool hc_fuse_write_norm_enabled() noexcept;

// ---- [P13-W3] rows_exact single-read split-K WMMA mHC (Class X T in [1, 16] + Class F-i8 T in [9, 16]) -----------
// MAGNETO_Q4_HC_WMMA_EXACT (default "0" since [P14b] = the pre-P13 SIMT vec16 Class X dispatch and the 4-split Class F-i8
// kernels; "1" / "2" opt in, see the modes below; read once and cached). On: for the production geometry (hc == 4, H == 2048, lowrank == 256, per-row INT8
// shadows present, 16 B aligned h / norm_w / x_out / shadows) launch_hc_read / launch_hc_mixer at ANY T (16-token
// groups, one weight pass per group; T <= 16 is a single pass), launch_hc_write_read (T <= 16) and launch_hc_read_f /
// launch_hc_mixer_f (Class F-i8, T in [9, 16]) all run ONE kernel sequence on an F32 hn:
//   p1: grid (lowrank / 16 [+ 1 inj tile], 16 K-splits) x 4 waves -- the 2 MiB W_down shadow is read exactly once for ALL
//       T = 1..16 (each lane streams 4 x 16 B of its weight row, activations are split hi + lo BF16 in registers, no
//       LDS in the main loop); p2: ascending 16-split reduction + scale + silu (+ inj gains); up + mix: W_up WMMA
//       (weights preloaded before the dws LDS stage), sigmoid * hn, ascending stream mean.
// The K-reduction order (8 WMMA K-steps per wave -> 4 waves ascending -> 16 splits ascending; up: 16 K-steps, 4
// streams ascending) depends on neither T nor the token's column, and padded token columns are zero, so row t of a
// T-row launch is 0-bit-diff vs the same row alone (T == 1 runs the SAME kernels, never a separate T == 1 order), and
// Class X == Class F-i8 for the same row. Not bit-identical to the SIMT vec16 / BF16 paths (different, fixed order).
// MAGNETO_Q4_HC_I8_WMMA_HILO=0 (hi-only BF16 activations) now applies to this rows_exact decode path too (default 1).
// Modes of MAGNETO_Q4_HC_WMMA_EXACT (read once and cached):
//   unset / "0" / other (DEFAULT since [P14b], mode 0): off -- SIMT vec16 Class X (T == 1: fused norm + down
//       k_hc_norm_down_x_i8_t1_vec16 or write_norm -> k_hc_down_x_i8_t1_vec16; T >= 2: k_hc_down_x_i8_vec16_mt (4 rows /
//       WG) + k_hc_up_mix_x_i8_mt_vec16), 4-split Class F-i8; rows_exact across ALL T (T == 1 == row t of T >= 2) and
//       faster than mode 2 at T = 2..16. [P14-W2]'s default mode 2 broke [hc_t1_6j] and T = 0 spec parity.
//   "1" (mode 1, opt-in): every T (the P13-W3 sequence; T == 1 runs the same WMMA kernels => rows_exact across ALL T).
//   "2" (mode 2, opt-in): T >= 2 only; T == 1 keeps the fused SIMT path. CAUTION: a T == 1 row is then NOT
//       bit-identical to the same row inside a T >= 2 launch (SIMT vs WMMA order) -- never use with spec decoding.
// [P14-W2] The split-K reduction (former p2) is fused into p1: the last block of a row tile (16 splits x every 16-token
// group), elected by an atomic counter in a kQ4HcDoneBytes slice of the caller's `workspace` (zeroed by the preceding
// norm launch, reset by the elected block; no device globals), sums the 16 partials in ascending split order for every
// token and applies the scale + EXACT silu_f32 (dws) / 2 * sigmoid_f32 (inj); up + mix uses the exact sigmoid_f32 too.
// Launches on different streams are independent as long as they use different workspaces.
bool hc_wmma_exact_enabled() noexcept;
// True when the dispatch above applies to this call (hc_wmma_exact_enabled() && geometry / alignment; any T in
// [1, 65535] in mode 1, T in [2, 65535] in mode 2, never in the default mode 0, for launch_hc_read / launch_hc_mixer;
// callers with their own T bounds add them).
bool hc_wmma_exact_supported(const HcWeights& w, const DeviceView& h, const DeviceView& x_out, uint32_t num_tokens,
                             bool with_inj) noexcept;
// ---- [P14] pairing an external "write + norm" launch (k_p2p::launch_p2p_allreduce_hc_write_norm: h += inj * y in place,
// hn F32 [T, hc*H] at workspace + 0, zeroes `done_buf` if non-null) with the post-norm collapse ----
// True iff the shadow Class X path applies (!native int8_w32) and: 1 <= T <= 32, H == 2048, hc == 4, lowrank == 256, valid
// norm_w / w_down_i8 / w_down_s / w_up_i8 / w_up_s / w_inj views, h / norm_w / x_out 16 B aligned.
bool hc_p2p_write_norm_supported(const HcWeights& w, const DeviceView& h, const DeviceView& x_out,
                                 uint32_t num_tokens) noexcept;
// Byte offset inside the mHC workspace (>= hc_workspace_bytes) of the WMMA-exact U32 done[kQ4HcDoneBytes / 4] counter
// slice: pass workspace.dev_ptr + this as the norm launch's done_buf (must be zero when the collapse starts; only read
// when the WMMA-exact path is active, harmless otherwise).
uint64_t hc_wmma_done_offset_bytes(uint32_t num_tokens, uint32_t hidden = kQ4Hidden, uint32_t hc = kQ4HcCount,
                                   uint32_t lowrank = kQ4HcLowrank) noexcept;
// Post-norm half of hc_collapse (read with inj): hn already at workspace + 0 -> down (+ new gains into inj_out) -> up + mix
// into x_out, the same launches as the unfused collapse of the same mode (WMMA-exact sequence when
// hc_wmma_exact_supported, else the SIMT vec16 / mt kernels), so with a bitwise-equal hn the result is 0-bit-diff vs
// launch_hc_read. Requires hc_p2p_write_norm_supported-style geometry; workspace >= hc_workspace_bytes(T).
Status launch_hc_read_from_hn(HipStream& stream, const HcWeights& w, const DeviceView& x_out, const DeviceView& inj_out,
                              const DeviceView& workspace, uint32_t num_tokens);
// In-place-free norm only: hn = hc_norm(h) via k_hc_norm_w32_x (0-bit-diff vs the norm launch_hc_read runs for this
// geometry) written at workspace + 0, plus the done-slice zeroing. Reference producer for launch_hc_read_from_hn.
Status launch_hc_norm_w32_x(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& workspace,
                            uint32_t num_tokens, float eps = kQ4RmsEps);
// Test hook: -1 = env / default (mode 0), 0 = off, 2 = T >= 2 only, any other non-zero = every T (mode 1).
void hc_set_wmma_exact_override_for_test(int mode);

// ---- [P15-W2] MAGNETO_Q4_HC_MT8 (default 1; "0" = the pre-P15 mt kernels; read once and cached) ------------------------
// Inside the default (mode 0) SIMT vec16 mtile Class X dispatch (hc == 4, H == 2048, lowrank % 4 == 0, per-row INT8
// shadows, 16 B aligned views; MAGNETO_Q4_HC_T1_VEC16 / MAGNETO_Q4_HC_X_MTILE on):
//   - launch_hc_read / launch_hc_mixer at T = 2..16 run k_hc_norm_down_x_i8_mt_vec16 (below) + up + mix: 2 launches
//     instead of norm + down + up + mix;
//   - every T >= 2 down (also the fused write + read and launch_hc_read_from_hn) runs k_hc_down_x_i8_mt8_vec16 (W_down
//     register-resident for the whole 16-token group, 2-token register batches + a 1 remainder, 2 KiB LDS);
//   - T >= 2 up + mix runs k_hc_up_mix_x_i8_mt_lds4_vec16 (W_up register-resident for the group, ONE 4 KiB dws stage of
//     4 tokens with register prefetch of the next stage, instead of a 16 KiB stage of all 16 tokens).
// Every per-(row, token) instruction / reduction order is that of the mode-0 kernels, so x / inj / hn / d are 0-bit-diff
// vs MAGNETO_Q4_HC_MT8=0 and rows_exact (T == 1 == row t of T >= 2) holds.
// NOTE [P15-W2b]: at T <= 16 MAGNETO_Q4_HC_MT_OPT (below, default 1) takes precedence for the down (T >= 2) and up + mix
// launches; MT8=0 alone only restores the pre-P15 kernels there together with MAGNETO_Q4_HC_MT_OPT=0.
bool hc_mt8_enabled() noexcept;
// Test hook: -1 = env / default, 0 = off, non-zero = on.
void hc_set_mt8_override_for_test(int mode);

// ---- [P15-W2b] MAGNETO_Q4_HC_MT_OPT (default 1; "0" = the stage-1 P15-W2 kernels above; read once and cached) ----------
// Occupancy / latency rework of the Class X SIMT vec16 decode kernels (mode-0 dispatch, hc == 4, H == 2048, per-row INT8
// shadows, 16 B aligned views), T <= 16 only:
//   - T = 2..16 down (launch_down_x_i8: the fused write + read, launch_hc_read_from_hn, and launch_hc_read /
//     launch_hc_mixer whenever the fused norm + down is not taken) runs k_hc_down_x_i8_opt_vec16: activation-stationary
//     (hn of a 2-token tile register-resident, W_down rows streamed with a 1-row register prefetch, so the INT8 -> F32
//     weight conversion is shared by the tile's tokens), grid (lowrank / rpb [+ 1 W_inj block], ceil(T / 2)) with rpb in
//     {16, 8, 4, 2} picked from T so the grid has >= ~128 workgroups (was 65 x 1 for every T <= 16);
//   - T = 1..16 up + mix runs k_hc_up_mix_x_i8_rd4_vec16: 4-wave workgroups of 8 hidden columns x a 4-token tile, grid
//     (H / 8, ceil(T / 4)) (was 128 x 1), every global operand (W_up, scales, hn, dws) issued up front, dws read straight
//     from global (no LDS stage, no barrier; replaces k_hc_up_mix_x_i8_mt_lds4_vec16 and, at T == 1,
//     k_hc_up_mix_x_i8_t1_vec16 whose W_up stream loads were serialized behind its dws LDS stage);
//   - the fused write + read's k_hc_write_norm_x issues its norm_w load before the write instead of after the 2nd barrier.
// Per (row, token) every instruction / reduction order is that of the stage-1 kernels, so x / inj / hn / d / h are
// 0-bit-diff vs MAGNETO_Q4_HC_MT_OPT=0 and rows_exact (T == 1 == row t of T >= 2) holds.
bool hc_mt_opt_enabled() noexcept;
// Test hook: -1 = env / default, 0 = off (stage-1 baseline), non-zero = on.
void hc_set_mt_opt_override_for_test(int mode);

// ---- [P16-W6] MAGNETO_Q4_HC_MT_WIDE (default 1; "0" = the MT_OPT kernels above; read once and cached) --------------------
// Within the MT_OPT dispatch (T = 5..16 only, hc == 4, H == 2048, lowrank % 4 == 0, 16 B aligned views): the down
// (launch_down_x_i8) runs k_hc_down_x_i8_wide_vec16 (weight-stationary: kR W_down rows register-resident for an 8-token group, so
// W_down is read once for T <= 8 and twice for T <= 16 instead of ceil(T / 2) times) and the up + mix runs
// k_hc_up_mix_x_i8_rd16_vec16 (one workgroup column sweep over all <= 16 tokens, W_up read once). "0" falls back to
// k_hc_down_x_i8_opt_vec16 / k_hc_up_mix_x_i8_rd4_vec16. Per (row, token) every instruction / reduction order is that of the
// MT_OPT kernels => x / inj / hn / d 0-bit-diff vs MT_WIDE = 0 and rows_exact (T == 1 == row t of T >= 2) holds.
// Test hook: -1 = env / default, 0 = off, non-zero = on.
bool q4_hc_mt_wide_enabled() noexcept;
void hc_set_mt_wide_override_for_test(int mode);
// [P16-W15] MAGNETO_Q4_HC_DEC_W15 (default 1; "0" disables): T=2..16 single-read 64-WG down + pre-unpacked up_mix.
void     qwen4_hc_set_dec_w15_override_for_test(int mode);
bool     q4_hc_dec_w15_enabled() noexcept;
uint64_t qwen4_hc_dec_w15_launches_for_test() noexcept;
uint64_t qwen4_hc_dec_w15_down_launches_for_test() noexcept;
uint64_t qwen4_hc_dec_w15_up_launches_for_test() noexcept;
void     qwen4_hc_reset_dec_w15_launches_for_test() noexcept;
// [P17-W3] BM=16 INT8 WMMA mHC decode/verify (T = 5..16) and W16 prefill mHC prefetch overrides (-1=env, 0=off, 1=on).
void     q4_set_hc_dec_wmma_p17_override_for_test(int mode);
void     q4_set_hc_pf_w3_p17_override_for_test(int mode);
// ---- [P17-W1] MAGNETO_Q4_HC_DU_64WG_P17 (default 1; "0" disables; read once and cached) ----------------------------------------
// ONE 64-workgroup co-resident launch (k_hc_du_64wg_p17) for the Class X decode / verify collapse at T = 1..16 (hc == 4, H == 2048,
// lowrank == 256, per-row INT8 shadows): [write h += inj * y in place +] RMSNorm -> W_down (+ W_inj) -> silu / sigmoid -> W_up ->
// stream mean, with an agent-scope (L2-only) self-resetting grid barrier between the phases (see qwen4_mhc.hip). h, hn, dws, inj and
// x_out are 0-bit-diff vs the separate launches (rows_exact, T == 1 == row t of T >= 2); the HC weights are streamed nontemporal.
// launch_hc_read / launch_hc_mixer / launch_hc_write_read / launch_hc_read_from_hn take it automatically where the default mode-0
// SIMT vec16 dispatch would run (not under WMMA-exact / MT_WMMA / native int8_w32, not with MAGNETO_Q4_HC_{T1_VEC16,X_MTILE,MT_OPT,
// MT_WIDE,DEC_W10} off) and the device can hold 64 WGs co-resident; otherwise the old sequence runs unchanged. Enqueue-only, the
// launch sequence is a pure function of the static config (HipGraph invariant; the barrier word idles at 0 after every launch).
// REQUIRES: no other kernel that fills every CU may run concurrently with it on the same device (64 WGs must be co-resident).
bool     q4_hc_du_64wg_p17_enabled() noexcept;
void     qwen4_hc_set_du_64wg_p17_override_for_test(int mode);  // -1 = env / default (on), 0 = off, non-zero = on
uint64_t qwen4_hc_du_64wg_p17_launches_for_test() noexcept;     // host enqueues of k_hc_du_64wg_p17 (a captured graph counts once)
void     qwen4_hc_reset_du_64wg_p17_launches_for_test() noexcept;
// True when launch_hc_du_64wg_p17 accepts the call (knob on, geometry / alignment / knobs of the dispatch above, device residency).
// `y` == nullptr: plain collapse (`h` read-only; `inj` may be null = mixer); else h += inj * y first (inj in / out, required).
// `h` empty (dev_ptr == nullptr, `y` == nullptr): hn is already at workspace + 0 (TP=2 P2P write + norm), inj required.
bool hc_du_64wg_p17_supported(const HcWeights& w, const DeviceView& h, const DeviceView* y, Q4DType y_dtype,
                              const DeviceView* inj, const DeviceView& x_out, const DeviceView& workspace,
                              uint32_t num_tokens) noexcept;
// Runs the fused launch directly (InvalidArgument when !hc_du_64wg_p17_supported). Workspace = hc_workspace_bytes(T) (hn at +0, d
// after it, the barrier word in the last 8 B of the kQ4HcDoneBytes slice at hc_wmma_done_offset_bytes(T)).
Status launch_hc_du_64wg_p17(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView* y, Q4DType y_dtype,
                             const DeviceView* inj, const DeviceView& x_out, const DeviceView& workspace,
                             uint32_t num_tokens, float eps = kQ4RmsEps);
// ---- [P17-W1] MAGNETO_Q4_PF_HC_SP_P17 (default 1; "0" disables; read once and cached): sequence-parallel prefill HC ----------------
// Row-slice entry points of the Class F INT8 WMMA collapse (launch_hc_read_f / launch_hc_mixer_f / launch_hc_write_read_f): TP=2 ranks
// each run the collapse on HALF of the M prefill tokens (rows [row_off, row_off + row_cnt) of the FULL-M tensors) and exchange the BF16
// result rows with launch_p2p_exchange_rows_bf16 (core/kernels/p2p_allreduce.hpp), outside any HipGraph (prefill is eager).
// `h`, `x_out`, `inj_out`, `y` are the FULL [full_tokens, ...] buffers (only the slice is read / written); `workspace` is
// hc_class_f_workspace_bytes(row_cnt). Rows are 0-bit-diff vs the full-M launch (the BM = 32 / 64 tile variant is keyed on
// `full_tokens`, row_off % 64 == 0 keeps every tile identical, row_cnt >= kQ4HcSpMinRows keeps the same fused W16 dispatch).
// Unsupported calls (knob off, geometry, W16 off, alignment / size rules) return InvalidArgument without enqueuing anything.
inline constexpr uint32_t kQ4HcSpMinRows  = 256;  // smallest slice that still takes the fused Class F dispatch of a full launch
inline constexpr uint32_t kQ4HcSpRowAlign = 64;   // row_off granularity (the largest tile BM)
bool q4_pf_hc_sp_p17_enabled() noexcept;
void qwen4_set_pf_hc_sp_p17_override_for_test(int mode);  // -1 = env / default (on), 0 = off, non-zero = on
// Balanced split of `full_tokens` for rank 0 / 1: rank 0 = rows [0, m0), rank 1 = rows [m0, full) with m0 = full / 2 rounded UP to
// kQ4HcSpRowAlign. Returns false (outputs still set) when either slice is shorter than kQ4HcSpMinRows.
inline bool q4_hc_sp_split(uint32_t full_tokens, uint32_t rank, uint32_t* row_off, uint32_t* row_cnt) noexcept {
    const uint32_t m0 = ((full_tokens / 2u + kQ4HcSpRowAlign - 1u) / kQ4HcSpRowAlign) * kQ4HcSpRowAlign;
    *row_off          = (rank == 0u) ? 0u : (m0 < full_tokens ? m0 : full_tokens);
    *row_cnt          = (rank == 0u) ? (m0 < full_tokens ? m0 : full_tokens) : (full_tokens > m0 ? full_tokens - m0 : 0u);
    return m0 >= kQ4HcSpMinRows && full_tokens > m0 && full_tokens - m0 >= kQ4HcSpMinRows;
}
bool hc_sp_rows_supported_p17(const HcWeights& w, uint32_t full_tokens, uint32_t row_off, uint32_t row_cnt) noexcept;
// read (inj_out != nullptr: new gains -> inj_out rows) / mixer (inj_out == nullptr) on the slice.
Status launch_hc_read_f_rows_p17(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                                 const DeviceView& x_out, const DeviceView* inj_out, const DeviceView& workspace,
                                 uint32_t full_tokens, uint32_t row_off, uint32_t row_cnt, float eps = kQ4RmsEps);
// write (h += inj * y, y BF16 / F32 [full_tokens, H]) + read on the slice; inj rows in / out.
Status launch_hc_write_read_f_rows_p17(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                                       const DeviceView& y, Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                                       const DeviceView& workspace, uint32_t full_tokens, uint32_t row_off, uint32_t row_cnt,
                                       float eps = kQ4RmsEps);
// [P16-W16] MAGNETO_Q4_HC_PREFILL_I8_W16 (default 1; "0" disables): 383-TOPS INT8 WMMA Class F mHC prefill.
void     qwen4_hc_set_prefill_i8_w16_override_for_test(int mode);
bool     q4_hc_prefill_i8_w16_enabled() noexcept;
uint64_t qwen4_hc_prefill_i8_w16_launches_for_test() noexcept;
void     qwen4_hc_reset_w16_launches_for_test() noexcept;
// Fused k_hc_norm_w32_x + k_hc_down_x_i8_vec16_mt<4> (one launch; independent of MAGNETO_Q4_HC_MT8, but returns
// InvalidArgument unless hc_norm_down_mt_supported, which also requires MAGNETO_Q4_HC_T1_VEC16 / MAGNETO_Q4_HC_X_MTILE on,
// i.e. the dispatch whose order it reproduces): hn = hc_norm(h) F32 at workspace + 0
// (bit-identical to launch_hc_norm_w32_x), d = silu((W_down_i8 hn) * s / 4) F32 [T, lowrank] at workspace +
// align256(T * hc * H * 4) (the hc_read d slot), and, when inj_out is non-empty, inj = 2 sigmoid((W_inj hn) / 4) F32
// [T, 4] -- all 0-bit-diff vs the unfused pair and vs the T == 1 fused kernel for the same row. Every workgroup computes
// the exact inv_rms of the group's (token, stream) rows one wave per row (the 256-thread k_rmsnorm order replayed by
// 8 virtual threads per lane: no LDS, no barrier), then forms hn on the fly from 16 B residual loads; 2.3 KiB LDS.
// Requires hc_norm_down_mt_supported (1 <= T <= 16) and workspace >= hc_workspace_bytes(T).
bool hc_norm_down_mt_supported(const HcWeights& w, const DeviceView& h, uint32_t num_tokens) noexcept;
Status launch_hc_norm_down_x_i8_mt(HipStream& stream, const HcWeights& w, const DeviceView& h,
                                   const DeviceView& inj_out, const DeviceView& workspace, uint32_t num_tokens,
                                   float eps = kQ4RmsEps);

// True when launch_hc_write_read takes the fused path: knob on, 1 <= T <= 16, hc == 4, H == 2048, lowrank % 16 == 0
// (<= 256), INT8 shadows present, 16 B aligned views, workspace >= hc_write_read_workspace_bytes(), and the unfused
// Class X dispatch would run the vec16-order kernels (MAGNETO_Q4_HC_T1_VEC16 != 0; T >= 2: MAGNETO_Q4_HC_X_MTILE != 0)
// OR the [P13-W3] WMMA sequence (hc_wmma_exact_supported(): then the vec16 / mtile knobs are irrelevant, mode 2 behaves
// like mode 1 and the fused call is write_norm -> WMMA down (p1 + p2) -> WMMA up + mix, 0-bit-diff vs the unfused pair).
bool hc_write_read_supported(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                             const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                             uint32_t num_tokens) noexcept;

Status launch_hc_write_read(HipStream& stream, const HcWeights& w, const DeviceView& h, const DeviceView& y,
                            Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                            const DeviceView& workspace, uint32_t num_tokens, float eps = kQ4RmsEps);

// ---- Class F (prefill, rows_exact == false): hipBLASLt hi/lo split GEMMs ------------------------------------
// hn is split into hn_hi = bf16(hn), hn_lo = bf16(hn - hi); z = hi . W^T + lo . W^T as two BF16 -> F32 GEMMs into the
// same F32 buffer (alpha = 1, beta = 0 then 1). The same split feeds d = silu(z / hc) -> W_up. inj uses a SIMT
// F32 x BF16 kernel. ~1e-5 rel_l2 vs FP64 on x / inj. Row results depend on T (hipBLASLt tiling): never use for
// decode / verify / MTP (rows_exact paths stay on Class X).
inline constexpr uint32_t kQ4HcClassFMinTokens = 16;

// True when Class F supports the geometry (hc == 4, hc*hidden and lowrank multiples of 16) and T >= 16.
inline constexpr bool hc_class_f_supported(uint32_t num_tokens, uint32_t hidden, uint32_t hc,
                                           uint32_t lowrank) noexcept {
    return num_tokens >= kQ4HcClassFMinTokens && hc == 4u && hidden != 0u && lowrank != 0u &&
           ((uint64_t(hc) * hidden) % 16u) == 0u && (lowrank % 16u) == 0u;
}

// Class F workspace layout (byte offsets, all 256-aligned): hn F32 [T, K] | hn_hi, hn_lo BF16 [T, K] (u_raw F32 [T, K]
// aliases hi|lo: dead after the down GEMMs) | d_raw F32 [T, lowrank] | d_hi, d_lo BF16 [T, lowrank]; K = hc * hidden.
struct HcClassFLayout {
    uint64_t hn = 0, hi = 0, lo = 0, u = 0, draw = 0, dhi = 0, dlo = 0, total = 0;
};
constexpr HcClassFLayout hc_class_f_layout(uint32_t num_tokens, uint32_t hidden = kQ4Hidden,
                                           uint32_t hc = kQ4HcCount, uint32_t lowrank = kQ4HcLowrank) noexcept {
    HcClassFLayout l;
    const uint64_t tk = uint64_t(num_tokens) * hc * hidden, tl = uint64_t(num_tokens) * lowrank;
    uint64_t       off = 0;
    l.hn = off;
    off += q4_align256(tk * 4u);
    l.hi = off;
    l.u  = off;
    const uint64_t half = q4_align256(tk * 2u), ub = q4_align256(tk * 4u);
    l.lo = off + half;
    off += (2u * half > ub) ? 2u * half : ub;
    l.draw = off;
    off += q4_align256(tl * 4u);
    l.dhi = off;
    off += q4_align256(tl * 2u);
    l.dlo = off;
    off += q4_align256(tl * 2u);
    l.total = off + kQ4HcDoneBytes;  // [P14-W2] slack for the WMMA-exact done slice (placed inside the u region)
    return l;
}
constexpr uint64_t hc_class_f_workspace_bytes(uint32_t num_tokens, uint32_t hidden = kQ4Hidden,
                                              uint32_t hc = kQ4HcCount, uint32_t lowrank = kQ4HcLowrank) noexcept {
    return hc_class_f_layout(num_tokens, hidden, hc, lowrank).total;
}

// Same contract as launch_hc_read / launch_hc_mixer (BF16 h [T, hc, H] -> x BF16 [T, H], inj F32 [T, hc]); the caller
// guarantees hc_class_f_supported(...). Enqueue-only, HipGraph-capturable.
Status launch_hc_read_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                        const DeviceView& x_out, const DeviceView& inj_out, const DeviceView& workspace,
                        uint32_t num_tokens, float eps = kQ4RmsEps);
bool q4_hc_write_down_w14_enabled() noexcept;
bool hc_write_read_f_supported(const HcWeights& w, const DeviceView& h, const DeviceView& y, Q4DType y_dtype,
                               const DeviceView& inj, const DeviceView& x_out, const DeviceView& workspace,
                               uint32_t num_tokens) noexcept;
Status launch_hc_write_read_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                              const DeviceView& y, Q4DType y_dtype, const DeviceView& inj, const DeviceView& x_out,
                              const DeviceView& workspace, uint32_t num_tokens, float eps = kQ4RmsEps);
Status launch_hc_mixer_f(HipStream& stream, HipBlasLtContext& blt, const HcWeights& w, const DeviceView& h,
                         const DeviceView& x_out, const DeviceView& workspace, uint32_t num_tokens,
                         float eps = kQ4RmsEps);

// ============================================================================
// 3. PLE n-gram embedding GPU path (`qwen4_ple.hip`, §3.4). key_proj / value_proj run in hipBLASLt.
// ============================================================================
// e_bf16[i] = bf16(e4m3fn(e_fp8[i]) * weight_scale)  (host-gathered table rows, U8 [n] -> BF16 [n]).
Status launch_ple_fp8_to_bf16(HipStream& stream, const DeviceView& e_fp8, const DeviceView& e_bf16,
                              uint64_t num_elems, float weight_scale);

// k = norm_key(key_proj_out.view(hc, H)); q = norm_query(h)   (zero-centered, group H per stream, rounded to BF16)
// norm_key_w / norm_query_w are BF16 [hc * H]: stream s uses w[s * H + c].
// g = sum_d(k * q) / sqrt(H); g = sign(g) * sqrt(max(|g|, 1e-6)); gv[t, s, :] = sigmoid(g) * v[t, :].
//   k_proj BF16 [T, hc*H], h BF16 [T, hc, H], v BF16 [T, H] -> gv BF16 [T, hc, H].
Status launch_ple_gate_gv(HipStream& stream, const DeviceView& k_proj, const DeviceView& h,
                          const DeviceView& v, const DeviceView& norm_key_w, const DeviceView& norm_query_w,
                          const DeviceView& gv_out, uint32_t num_tokens, uint32_t hidden = kQ4Hidden,
                          uint32_t hc = kQ4HcCount, float eps = kQ4RmsEps);

// Scratch for launch_ple_dilated_conv_add: norm_conv(gv) BF16 [T, hc*H].
constexpr uint64_t ple_conv_workspace_bytes(uint32_t num_tokens, uint32_t hidden = kQ4Hidden,
                                            uint32_t hc = kQ4HcCount) noexcept {
    return q4_align256(uint64_t(num_tokens) * hc * hidden * 2u);
}

// xn = norm_conv(gv) (zero-centered, group H per stream, BF16; norm_conv_w BF16 [hc * H], stream s uses w[s * H + c]); c = silu(conv1d_dilated(xn)) (depthwise causal over
// C = hc*H channels, K = 4, dilation 3, conv_w BF16 [C, 4], no bias); h += gv + c (FP32, one rounding).
// conv_state records: BF16 [9, C] = the last 9 xn rows, oldest first (`batch.seq_state_in/tok_state_out`).
Status launch_ple_dilated_conv_add(HipStream& stream, const Q4Batch& batch, const DeviceView& h,
                                   const DeviceView& gv, const DeviceView& norm_conv_w, const DeviceView& conv_w,
                                   const SlotStateView& conv_state, const DeviceView& workspace,
                                   uint32_t hidden = kQ4Hidden, uint32_t hc = kQ4HcCount, float eps = kQ4RmsEps);

// ============================================================================
// 4. Gated DeltaNet (`qwen4_gdn.hip`, §3.5) — TP=2 local heads by default.
// ============================================================================
struct GdnDims {
    uint32_t num_k_heads = 8;               // local Q/K heads (16 / tp)
    uint32_t num_v_heads = 16;              // local V heads (32 / tp)
    uint32_t head_dim    = kQ4GdnHeadDim;   // must be 128
    // [P16-W13] true iff the q / k passed to launch_gdn_chunk64_prefill are repeat_interleave'd by nv / nk (what
    // launch_gdn_conv_qk_beta_g produces), i.e. the rows of v-heads (r * j .. r * j + r - 1) are bit-identical. Enables the KV-head
    // pair prep (MAGNETO_Q4_GDN_PREP_W13) when nv == 2 * nk. Leave false for arbitrary q / k.
    bool     qk_repeated_by_ratio = false;

    constexpr uint32_t q_dim() const noexcept { return num_k_heads * head_dim; }
    constexpr uint32_t v_dim() const noexcept { return num_v_heads * head_dim; }
    constexpr uint32_t conv_channels() const noexcept { return 2u * q_dim() + v_dim(); } // Q | K | V
};

// Scratch for launch_gdn_conv_qk_beta_g: silu(conv(qkv)) BF16 [T, conv_channels].
constexpr uint64_t gdn_conv_workspace_bytes(uint32_t num_tokens, const GdnDims& d) noexcept {
    return q4_align256(uint64_t(num_tokens) * d.conv_channels() * 2u);
}

// qkv = bf16(silu(causal_depthwise_conv1d_k4(qkv_raw)))  (conv_w BF16 [C, 4], conv records BF16 [3, C]);
// q, k = repeat_interleave(num_v/num_k) over heads; FP32 L2-norm x * rsqrt(sum x^2 + 1e-6); q *= 1/sqrt(128);
// beta = sigmoid(b_raw); g = -exp(A_log) * softplus(a_raw + dt_bias).
//   qkv_raw BF16 [T, C]; a_raw, b_raw BF16 [T, nv]; A_log, dt_bias BF16 [nv]
//   -> q, k, v F32 [T, nv, 128]; beta, g F32 [T, nv].
Status launch_gdn_conv_qk_beta_g(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                 const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state,
                                 const DeviceView& q_out, const DeviceView& k_out, const DeviceView& v_out,
                                 const DeviceView& beta_out, const DeviceView& g_out, const DeviceView& workspace);

// Exact FP32 recurrent step (decode / verify, rows_exact), per token in sequence order:
//   S *= exp(g); kv = S^T k; delta = (v - kv) * beta; S += k (x) delta; o = S^T q.
// State records: F32 [nv, 128(k), 128(v)]. o BF16 [T, nv, 128].
Status launch_gdn_recurrent_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                 const DeviceView& q, const DeviceView& k, const DeviceView& v,
                                 const DeviceView& beta, const DeviceView& g,
                                 const SlotStateView& state, const DeviceView& o_out);

// Single-launch fused T=1/seq GDN decode (conv1d+SiLU -> Q/K L2-norm + beta/g -> recurrent step), 0-bit-diff
// vs launch_gdn_conv_qk_beta_g + launch_gdn_recurrent_step. Requires `batch.num_tokens == batch.num_seqs`.
Status launch_gdn_fused_t1_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw,
                                const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out);

// ---- [P14b] k_gdn_qk_norm fused into the recurrent step (decode / verify) -----------------------------------------
// Conv half of launch_gdn_conv_qk_beta_g only: conv_out = silu(causal_depthwise_conv1d_k4(qkv_raw)) BF16 [T, C] written
// to the head of `workspace` (>= gdn_conv_workspace_bytes), conv records updated exactly as there (same kernels).
Status launch_gdn_conv_only(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& qkv_raw,
                            const DeviceView& conv_w, const SlotStateView& conv_state, const DeviceView& workspace);
// Recurrent step that reads the conv output directly: per token the 256-WG / 1-wave kernel computes the repeated q / k
// heads' FP32 L2-norm (q * 1/sqrt(128)), v, beta = sigmoid_f32(b), g = -exp(A_log) * softplus_f32(a + dt_bias) with
// k_gdn_qk_norm's expressions, so (state, o) are 0-bit-diff vs launch_gdn_conv_qk_beta_g + launch_gdn_recurrent_step on
// the same conv_out, for any T / num_seqs (one launch, no F32 q / k / v / beta / g round trip). conv_out BF16 [T, C]
// (8 B aligned), a_raw / b_raw BF16 [T, nv], A_log / dt_bias BF16 [nv]; state / o_out as launch_gdn_recurrent_step.
// The launcher is unconditional; callers select it with q4_gdn_fuse_qknorm_enabled(). Graph-capturable.
Status launch_gdn_recurrent_step_from_conv(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                           const DeviceView& conv_out, const DeviceView& a_raw,
                                           const DeviceView& b_raw, const DeviceView& A_log,
                                           const DeviceView& dt_bias, const SlotStateView& state,
                                           const DeviceView& o_out);
// MAGNETO_Q4_GDN_FUSE_QKNORM (default 1; "0" disables; read once and cached).
bool q4_gdn_fuse_qknorm_enabled() noexcept;
// Test hook: -1 = env / default, 0 = off, non-zero = on.
void gdn_set_fuse_qknorm_override_for_test(int mode);

// ---- [P15-W2] conv1d + qk-norm + recurrent step in ONE launch (decode / verify / MTP, <= 16 tokens) ----------------------
// Same inputs / outputs / record semantics as launch_gdn_conv_qk_beta_g + launch_gdn_recurrent_step (conv records updated
// at every tok_state_out[t] >= 0 with the rolling window, causal across t = 0 .. T-1 of each sequence; recurrent records
// likewise; o BF16 [T, nv, 128]) and 0-bit-diff vs them (conv records, recurrent records, o) for any batch layout.
// Fused (gdn_fused_mt_step_supported && q4_gdn_fuse_conv_mt_enabled()): grid (nk, num_seqs) x 16 waves; workgroup (hk, s)
// owns every conv channel of k-head hk (race-free when seq_state_in == tok_state_out), stages the conv / qk-norm /
// beta / g of all the sequence's tokens in 32 KiB LDS, then runs the 256-WG recurrent body with one wave per (v-head,
// 16-column v tile), no barriers. Otherwise (knob off / unsupported shape) the call runs launch_gdn_conv_only +
// launch_gdn_recurrent_step_from_conv with `workspace` (>= gdn_conv_workspace_bytes(T, dims); unused when fused), so it
// is valid wherever those are. Graph-capturable (the path is a pure function of host shapes + the cached knob).
bool gdn_fused_mt_step_supported(const Q4Batch& batch, const GdnDims& dims) noexcept;  // 1 <= T <= 16, nv / nk in {1, 2}
Status launch_gdn_fused_mt_step(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                const DeviceView& qkv_raw, const DeviceView& a_raw, const DeviceView& b_raw,
                                const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out,
                                const DeviceView& workspace);
// MAGNETO_Q4_GDN_FUSE_CONV_MT (default 1; "0" disables; read once and cached).
bool q4_gdn_fuse_conv_mt_enabled() noexcept;
// Test hook: -1 = env / default, 0 = off, non-zero = on.
void gdn_set_fuse_conv_mt_override_for_test(int mode);
// [P16-W12] MAGNETO_Q4_GDN_STEP_W12 (default 1; "0" disables; read once and cached): the fused step above runs the
// token-capacity-specialized kernel (LDS / prefetch sized for 1 / 4 / 8 / 16 tokens) and the prefill fused conv + qk-norm
// prefetches the next token's raw row. 0-bit-diff vs the knob off.
bool q4_gdn_step_w12_enabled() noexcept;
// Test hook: -1 = env / default, 0 = off, non-zero = on.
void gdn_set_step_w12_override_for_test(int mode);

// Scratch for launch_gdn_chunk64_prefill: W, U F32 [T, nv, 128] and P F32 [T, nv, 64] (row of token t inside its
// sequence chunk, chunk-relative columns j), laid out back to back.
constexpr uint64_t gdn_chunk64_workspace_bytes(uint32_t num_tokens, const GdnDims& d) noexcept {
    return q4_align256(uint64_t(num_tokens) * d.num_v_heads * (2u * d.head_dim + kQ4GdnChunk) * 4u);
}

// Chunk-64 parallel WY prefill (Class F; any T >= 1 per sequence; the tail chunk behaves exactly like padding with
// g = k = v = beta = 0). Pass 1 computes L, A = (I-L)^-1, W, U, P for ALL chunks in parallel into `workspace`;
// pass 2 sweeps the chunks per (sequence, head, 16-column v tile). Only `tok_state_out` of each sequence's LAST
// token is honored (chunked form has no per-token states). Same state/output layouts as launch_gdn_recurrent_step.
// Fixed-capacity grids (ceil(T/64) + num_seqs chunk slots, device-side early exit): HipGraph-safe.
Status launch_gdn_chunk64_prefill(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                  const DeviceView& q, const DeviceView& k, const DeviceView& v,
                                  const DeviceView& beta, const DeviceView& g,
                                  const SlotStateView& state, const DeviceView& o_out,
                                  const DeviceView& workspace);
// [P16-W12] MAGNETO_Q4_GDN_SCAN_W12 (default 0; "1" enables -> k_gdn_chunk_scan_w12; default 0 -> k_gdn_chunk_scan<6u, true, true>; read once and cached):
// FAST_PREFILL=4 + W8 scan stage on the 2-blocks / CU k_gdn_chunk_scan_w12 (0-bit-diff S / o).
bool q4_gdn_scan_w12_enabled() noexcept;
// Test hook: -1 = env / default, 0 = off, non-zero = on.
void gdn_set_scan_w12_override_for_test(int mode);
// [P16-W13] MAGNETO_Q4_GDN_PREP_W13 (default 1; "0" disables -> k_gdn_chunk_prep_w10; read once and cached): the W10 prep stage runs
// k_gdn_chunk_prep_w13_pair (one block per KV-head pair: K K^T / Q K^T and the K tile computed once for both heads) when
// GdnDims::qk_repeated_by_ratio && nv == 2 * nk (0-bit-diff W / U / P / o / S vs the knob off); otherwise unchanged.
bool q4_gdn_prep_w13_enabled() noexcept;
// Test hook: -1 = env / default, 0 = off, non-zero = on.
void gdn_set_prep_w13_override_for_test(int mode);
// [P16-W15] MAGNETO_Q4_GDN_W15 (default 1; 0=off, 1=prep+scan, 2=prep, 3=scan).
void     gdn_set_w15_override_for_test(int mode);
int      qwen4_gdn_w15_mode_for_test() noexcept;
uint64_t qwen4_gdn_w15_prep_launches_for_test();
uint64_t qwen4_gdn_w15_scan_launches_for_test();
void     qwen4_gdn_reset_w15_launches_for_test();
// [P16-W16] MAGNETO_Q4_GDN_W16 (default 1; 0=off, 1=prep+scan, 2=prep, 3=scan): output-only 1x FP16 WMMA (0-bit-diff S).
void     gdn_set_w16_override_for_test(int mode);
int      qwen4_gdn_w16_mode_for_test() noexcept;
uint64_t qwen4_gdn_w16_prep_launches_for_test();
uint64_t qwen4_gdn_w16_scan_launches_for_test();
void     qwen4_gdn_reset_w16_launches_for_test();

// Single-pass one-wave-per-tile reference of the same math (slow; G0-Q test oracle, no workspace).
Status launch_gdn_chunk64_prefill_ref(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
                                      const DeviceView& q, const DeviceView& k, const DeviceView& v,
                                      const DeviceView& beta, const DeviceView& g,
                                      const SlotStateView& state, const DeviceView& o_out);

// ============================================================================
// 5. GQA (full attention) + QSA sparse indexer (`qwen4_gqa_qsa.hip`, §3.6)
// ============================================================================
struct GqaDims {
    uint32_t num_q_heads  = 8;              // local (16 / tp)
    uint32_t num_kv_heads = 1;              // local (2 / tp)
    uint32_t head_dim     = kQ4GqaHeadDim;  // must be 256
    uint32_t rotary_dim   = kQ4RotaryDim;   // must be 64 (NeoX rotate_half on dims [0, 64))
    float    rope_theta   = kQ4RopeTheta;
};

// Paged KV: physical page p of `k`/`v` starts at `p * page_stride_bytes` and holds
// [page_tokens][kv_heads][head_dim]. Token position `pos` of slot `s` lives in physical page
// page_table[s * max_pages + pos / page_tokens], row pos % page_tokens.
//   kv_fp8 == false (default): K / V elements are BF16 (2 B); the scale fields below are unused (empty / 0).
//   kv_fp8 == true : K / V elements are OCP E4M3 bytes (1 B, NaN-safe, |q| <= 448) with ONE F32 scale per
//                    (physical page, token row, kv head): K ~= e4m3(k_q) * k_scales[...]. Scale layout (per kv layer):
//                    [num_pages][scale_page_stride_bytes / 4]; entry (row * kv_heads + kvh) of page p lives at byte
//                    p * scale_page_stride_bytes + (row * kv_heads + kvh) * 4. Attention math is unchanged: the
//                    kernels dequantize into BF16 (RNE) and run the same BF16 WMMA / FP32-accumulate paths.
//   kv_q8  == true : K / V elements are symmetric INT8 (1 B, two's complement, codes in [-127, 127]) with the SAME
//                    1 B / element row layout and the SAME per-(page, row, kvh) F32 scale layout as kv_fp8:
//                    K ~= int8_q * k_scales[...], scale = max(amax / 127, 1e-12). kv_fp8 && kv_q8 is invalid (the
//                    launchers return InvalidArgument).
//   kv_wht_q4 == true : WHT-128 K8/V4 (`--kv-dtype wht-q4`, `KVDtype::WHT_KQ8B16_VQ4B32`), matching
//                    `armature::cache::WhtKvCodec(WhtKvFormat::K8V4)` byte-for-byte on two contiguous 128-element
//                    blocks ([0..127], [128..255]):
//                      K: normalized Block-128 WHT -> symmetric INT8 per 16 elems (256 B codes) + 16 FP16 scales (32 B,
//                         saturated at 65504.0f) in `k_scales` (`scale_page_stride_bytes` >= page_tokens * nkv * 32).
//                      V: unrotated symmetric INT4 per 32 elems (128 B nibble-packed, low nibble even, code + 8) +
//                         8 FP16 scales (16 B, saturated at 65504.0f) in `v_scales` (`v_scale_page_stride_bytes` >=
//                         page_tokens * nkv * 16). V data uses `v_page_stride_bytes` (>= page_tokens * nkv * 128).
//                    Mutually exclusive with `kv_fp8` and `kv_q8`.
// The new fields are appended last so existing aggregate initializers keep working.
struct PagedKvView {
    DeviceView k;
    DeviceView v;
    uint64_t   page_stride_bytes = 0;       // K (and V for BF16/FP8/Q8) data page stride
    uint32_t   page_tokens       = 256;
    DeviceView page_table;                  // I32 [num_slots, max_pages]
    uint32_t   max_pages         = 0;       // row stride of page_table (elements)
    bool       kv_fp8            = false;   // OCP E4M3 K / V + per-(page, row, kvh) F32 scales
    DeviceView k_scales;                    // F32 (fp8/q8) or F16 [num_pages][scale_page_stride_bytes / 2] (wht_q4)
    DeviceView v_scales;                    // F32 (fp8/q8) or F16 [num_pages][v_scale_page_stride_bytes / 2] (wht_q4)
    uint64_t   scale_page_stride_bytes = 0; // K (and V for fp8/q8) scale page stride, 256 B aligned
    bool       kv_q8             = false;   // symmetric INT8 K / V; exclusive with kv_fp8 / kv_wht_q4
    bool       kv_wht_q4         = false;   // WHT-128 K8 b16 + V4 b32 (FP16 scales); exclusive with kv_fp8 / kv_q8
    uint64_t   v_page_stride_bytes       = 0; // V data page stride for kv_wht_q4 (0 => page_stride_bytes / 2)
    uint64_t   v_scale_page_stride_bytes = 0; // V scale page stride for kv_wht_q4 (0 => scale_page_stride_bytes / 2)
};

// qg BF16 [T, nq, 2*hd] -> q = q_norm(qg[..., :hd]) + RoPE, gate = qg[..., hd:]; k = k_norm(k_raw) + RoPE;
// v = v_raw. q_norm/k_norm are zero-centered (group hd) and rounded to BF16 before RoPE; RoPE is NeoX
// rotate_half on dims [0, rotary_dim) at tok_pos[t] (inv_freq = theta^(-2i/rotary_dim), FP32 cos/sin);
// dims [rotary_dim, hd) pass through bit-unchanged. k, v are written into the paged cache (kv.kv_fp8: quantized to
// E4M3 with a per-(token, kv head) F32 scale = max(amax / 448, 1e-12), K and V separately; non-finite inputs never
// produce an E4M3 NaN byte; kv.kv_q8: symmetric INT8 in [-127, 127] with scale = max(amax * (1 / 127), 1e-12),
// non-finite inputs encode to 0).
//   k_raw, v_raw BF16 [T, nkv, hd] -> q_out, gate_out BF16 [T, nq, hd].
// [P14b] Vectorized (lane = 8 contiguous dims, 16 B loads / stores; 1-wave workgroups for T <= 16): qg, k_raw, v_raw,
// q_norm_w, k_norm_w, q_out and gate_out must be 16 B aligned (InvalidArgument otherwise). The RMS sum of squares runs
// in a different (fixed, row-local) FP32 order than before P14b, so q / K may differ from older builds by <= 1 BF16 ulp;
// rows_exact (row t independent of T) is unchanged.
Status launch_gqa_split_q_gate_rope(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                    const DeviceView& qg, const DeviceView& k_raw, const DeviceView& v_raw,
                                    const DeviceView& q_norm_w, const DeviceView& k_norm_w,
                                    const PagedKvView& kv, const DeviceView& q_out, const DeviceView& gate_out,
                                    float eps = kQ4RmsEps);

// Split-K decode attention bounds: a row's token list is cut into at most kQ4GqaMaxSplits row-local splits
// (length 256 while count <= 2304, else ceil(count / 9) rounded up to 32), merged in ascending split order.
constexpr uint32_t kQ4GqaMaxSplits = 9u;

// Scratch of the split-K path: part F32 [T, nq, kQ4GqaMaxSplits, 256 + 2] (256 accumulators, running max m, sum l).
constexpr uint64_t gqa_attn_workspace_bytes(uint32_t num_tokens, const GqaDims& d) noexcept {
    return q4_align256(uint64_t(num_tokens) * d.num_q_heads * kQ4GqaMaxSplits * (kQ4GqaHeadDim + 2u) * 4u);
}

// out = softmax(q k^T / sqrt(hd)) v * sigmoid(gate) over an explicit ascending token list
// sel_idx[t, 0 .. sel_count[t]) (I32 [T, sel_stride], I32 [T]). q, gate, out BF16 [T, nq, hd].
// Class X split-K (grid (T, nkv, 9), 32-position K/V LDS tiles shared by the nq/nkv Q heads of a KV head, FP32
// online softmax, ascending-split combine): the result of a row depends only on its own (slot, pos, list), never
// on T, R or the host (1 == R, eager == graph). `workspace` >= gqa_attn_workspace_bytes(T, dims) (required).
// `rows_exact` is accepted for symmetry; a sparse list always takes the split-K path.
Status launch_gqa_paged_attn_gate(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                  const DeviceView& q, const DeviceView& gate, const PagedKvView& kv,
                                  const DeviceView& sel_idx, const DeviceView& sel_count, uint32_t sel_stride,
                                  const DeviceView& out, const DeviceView& workspace, bool rows_exact);

// Dense causal entry point over the implicit list [0, tok_pos[t]].
//   rows_exact == true : the SAME split-K kernel as the sparse entry point, so a sparse call whose list is
//                        [0 .. tok_pos[t]] (every QSA selection with L <= 2051) is bit-identical to this.
//   rows_exact == false: Class F prefill: BF16 WMMA FlashAttention (FP32 accumulation, 16 query rows x nq/nkv
//                        heads per block, fused sigmoid(gate)); contract: batch.cu_seqlens covers every token
//                        (cu_seqlens[num_seqs] == num_tokens; not host-checkable). With num_seqs == 0 it falls
//                        back to split-K. Not bit-identical to the split-K path (same math, different fixed
//                        accumulation order).
Status launch_gqa_dense_attn_gate(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                  const DeviceView& q, const DeviceView& gate, const PagedKvView& kv,
                                  const DeviceView& out, const DeviceView& workspace, bool rows_exact);

// Serial one-wave-per-(token, Q head) reference of the same math (slow; G0-Q oracle, no workspace).
Status launch_gqa_paged_attn_gate_ref(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                      const DeviceView& q, const DeviceView& gate, const PagedKvView& kv,
                                      const DeviceView& sel_idx, const DeviceView& sel_count, uint32_t sel_stride,
                                      const DeviceView& out);
Status launch_gqa_dense_attn_gate_ref(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                      const DeviceView& q, const DeviceView& gate, const PagedKvView& kv,
                                      const DeviceView& out);
// [P16-W15] MAGNETO_Q4_GQA_W15 (default 1; "0" disables): V-prefetch + log2 exp2f sparse prefill.
void     qwen4_gqa_set_w15_override_for_test(int mode);
uint64_t qwen4_gqa_w15_launches_for_test();
void     qwen4_gqa_reset_w15_launches_for_test();
// [P16-W16] MAGNETO_Q4_GQA_W16 (default 1; "0" disables): kBK=64 single-launch sparse + dense prefill.
void     qwen4_gqa_set_w16_override_for_test(int mode);
uint64_t qwen4_gqa_w16_launches_for_test();
void     qwen4_gqa_reset_w16_launches_for_test();

struct QsaDims {
    uint32_t num_heads   = kQ4QsaHeads;     // must be 4
    uint32_t head_dim    = kQ4QsaHeadDim;   // must be 128
    uint32_t rotary_dim  = kQ4RotaryDim;    // must be 64
    float    rope_theta  = kQ4RopeTheta;
};

// Per-slot QSA buffers (record index = tok_slot[t]):
//   ik_pending : BF16 [16, 128] normalized ik ring (kQ4QsaPendingSlots entries, 4096 B), ring index pos & 15
//                (a 16-row verify window wraps the ring cleanly without self-aliasing, hence the repair
//                of the committed entries after a partial commit).
//   ik_groups  : BF16 [max_groups, 128] compressed keys: bf16(RoPE_64(bf16(mean of the group's 4
//                normalized ik), position 4g)).
struct QsaBuffers {
    SlotStateView ik_pending;
    SlotStateView ik_groups;
    uint32_t      max_groups = 0;           // capacity: max_model_len / 4
};

// Indexer + selection for every token t (position p = tok_pos[t], L = p + 1):
//   iq = RoPE_64(q_layernorm(iq_raw), p) [4, 128]; ik = k_layernorm(ik_raw) [128]; groups completed by this
//   batch are compressed into `ik_groups` (pending tokens from earlier calls come from `ik_pending`).
//   score[g] = sum_h max(0, iq_h . ik_groups[g]) / sqrt(128) for complete groups g < n_c = L / 4.
//   L <= 2051: sel = [0, p] (exact dense). Otherwise [P2-pin]: the current token's group is always kept
//   (forced when complete; it is the incomplete tail otherwise), the remaining complete groups are ranked by
//   (score desc, group index asc) to fill 512 groups total, plus the incomplete tail [4 n_c, p]. The list
//   is emitted in ascending token order (sel_count <= 2051).
//   iqk_raw BF16 [T, (4 + 1) * 128] (index_qk_proj output: iq heads | ik).
//   Outputs: iq_out BF16 [T, 4, 128], ik_out BF16 [T, 128] (normalized, unrotated), scores F32
//   [T, max_groups] (only written for L > 2051), sel_idx I32 [T, 2051], sel_count I32 [T].
// `max_ctx_tokens` is an upper bound on L over the batch (grid sizing; a captured graph passes the slot
// capacity, 0 => max_groups * 4).
Status launch_qsa_index_and_select(HipStream& stream, const Q4Batch& batch, const QsaDims& dims,
                                   const DeviceView& iqk_raw, const DeviceView& q_ln_w, const DeviceView& k_ln_w,
                                   const QsaBuffers& bufs, const DeviceView& iq_out, const DeviceView& ik_out,
                                   const DeviceView& scores, const DeviceView& sel_idx,
                                   const DeviceView& sel_count, uint32_t max_ctx_tokens = 0,
                                   float eps = kQ4RmsEps);
// [P16-W16] Ex variant allowing skip_select (skips k_qsa_select* when ctx <= 2051 and dense GQA runs) + fused T<=16 update.
Status launch_qsa_index_and_select_ex(HipStream& stream, const Q4Batch& batch, const QsaDims& dims,
                                      const DeviceView& iqk_raw, const DeviceView& q_ln_w, const DeviceView& k_ln_w,
                                      const QsaBuffers& bufs, const DeviceView& iq_out, const DeviceView& ik_out,
                                      const DeviceView& scores, const DeviceView& sel_idx,
                                      const DeviceView& sel_count, uint32_t max_ctx_tokens, float eps,
                                      bool skip_select);
bool     qsa_fuse_w16_enabled() noexcept;
void     qsa_set_fuse_w16_override_for_test(int mode);
uint64_t qsa_fuse_w16_launches_for_test();
void     qsa_reset_fuse_w16_launches_for_test();

// ============================================================================
// 6. MoE: router, FP8 routed experts, BF16 shared expert (`qwen4_moe_fp8.hip`, §3.7)
// ============================================================================
// FP32 softmax over E experts (E % 32 == 0, E <= 256), top-k by probability (ties -> lowest expert id),
// optional renormalization w_k = p_k / sum(p_topk) (norm_topk_prob). logits F32 [T, E] ->
// topk_ids I32 [T, k], topk_w F32 [T, k] (descending probability).
Status launch_moe_topk_softmax(HipStream& stream, const DeviceView& logits, const DeviceView& topk_ids,
                               const DeviceView& topk_w, uint32_t num_tokens, uint32_t num_experts = kQ4MoeMaxExperts,
                               uint32_t topk = kQ4MoeTopk, bool norm_topk_prob = true);

// Exact 128x128 block dequant (G0-Q): out[n, k] = e4m3fn(w[n, k]) * scale_inv[n / 128, k / 128] (one FP32
// rounding; NaN codes propagate). w U8 [rows, cols], scale_inv F32 [ceil(rows/128), ceil(cols/128)].
Status launch_fp8_block_dequant_f32(HipStream& stream, const DeviceView& w_fp8, const DeviceView& scale_inv,
                                    const DeviceView& out_f32, uint32_t rows, uint32_t cols);

// Fused router + bucketing for small batches (T <= kQ4MoeNSplitMaxTokens, E % 32 == 0, E <= 256, K <= 8): ONE launch
// produces exactly what launch_moe_topk_softmax + the bucketing of launch_moe_fp8_routed produce: topk_ids / topk_w AND
// the meta block (cnt / offsets / act / scal), pair_pos, sorted and tile list inside `workspace` (the same
// moe_routed_workspace_bytes(T, K, ...) scratch later passed to launch_moe_fp8_routed with prebucketed = true, which
// skips its own bucket launch). Slot order inside an expert may differ from the unfused path (LDS atomics);
// consumers are slot-invariant.
inline constexpr uint32_t kQ4MoeNSplitMaxTokens = 16;
Status launch_moe_topk_and_bucket(HipStream& stream, const DeviceView& logits, const DeviceView& topk_ids,
                                  const DeviceView& topk_w, const DeviceView& workspace, uint32_t num_tokens,
                                  uint32_t num_experts = kQ4MoeMaxExperts, uint32_t topk = kQ4MoeTopk,
                                  bool norm_topk_prob = true);

// Routed experts, stacked per expert (TP-local intermediate I = moe_intermediate_size / tp):
struct MoeFp8Experts {
    DeviceView gate_w;    // U8  [E, I, H]
    DeviceView gate_s;    // F32 [E, I/128, H/128]
    DeviceView up_w;      // U8  [E, I, H]
    DeviceView up_s;      // F32 [E, I/128, H/128]
    DeviceView down_w;    // U8  [E, H, I]
    DeviceView down_s;    // F32 [E, H/128, I/128]
    uint32_t   num_experts = kQ4MoeMaxExperts;
    uint32_t   hidden      = kQ4Hidden;     // multiple of 128
    uint32_t   inter       = 256;           // multiple of 128 (256 for TP=2, 512 for TP=1)
};

// ---- routed-MoE scratch layout (shared by the launcher, graph carving and the G0-Q tests) ----
// The launcher processes tokens in chunks of <= kQ4MoeChunkTokens, so scratch is sized for one chunk.
inline constexpr uint32_t kQ4MoeChunkTokens = 2048;
inline constexpr uint32_t kQ4MoeTileM       = 32;   // Class F M-tile (sorted pair rows per tile)
// Meta block (u32): cnt[256] | offsets[257 (+3 pad)] | act_e[256] | scal[8] (scal[0] = n_act, [1] = num_tiles).
inline constexpr uint32_t kQ4MoeMetaCnt  = 0;
inline constexpr uint32_t kQ4MoeMetaOffs = 256;
inline constexpr uint32_t kQ4MoeMetaAct  = 516;
inline constexpr uint32_t kQ4MoeMetaScal = 772;
inline constexpr uint32_t kQ4MoeMetaInts = 780;

// Upper bound of the Class F tile list: sum_e ceil(cnt_e / BM) <= n_active + floor(pairs / BM).
constexpr uint32_t moe_max_tiles(uint64_t pairs, uint32_t num_experts) noexcept {
    const uint64_t na = pairs < num_experts ? pairs : num_experts;
    return static_cast<uint32_t>(na + pairs / kQ4MoeTileM);
}

struct MoeRoutedWsLayout {
    uint64_t meta, pair_pos, sorted, tiles, mid, part, total;
};
constexpr MoeRoutedWsLayout moe_routed_ws_layout(uint32_t num_tokens, uint32_t topk, uint32_t inter,
                                                 uint32_t hidden = kQ4Hidden) noexcept {
    const uint64_t tc    = num_tokens < kQ4MoeChunkTokens ? num_tokens : kQ4MoeChunkTokens;
    const uint64_t pairs = tc * topk;
    MoeRoutedWsLayout l{};
    uint64_t off = 0;
    l.meta     = off; off += q4_align256(uint64_t(kQ4MoeMetaInts) * 4u);
    l.pair_pos = off; off += q4_align256(pairs * 4u);
    l.sorted   = off; off += q4_align256(pairs * 4u);
    l.tiles    = off; off += q4_align256(uint64_t(moe_max_tiles(pairs, kQ4MoeMaxExperts)) * 8u);
    l.mid      = off; off += q4_align256(pairs * inter * 2u);                   // BF16 [pair, I]
    l.part     = off; off += q4_align256(pairs * hidden * 4u);                  // F32 [pair, H] unweighted down
    l.total    = off;
    return l;
}

// Scratch for launch_moe_fp8_routed (one <= 2048-token chunk): device-side bucketing (cnt / offsets / active
// experts / sorted pairs / Class F tile list), mid BF16 [pair, I], unweighted down partials F32 [pair, H]
// (zero float atomics; combined in ascending k).
constexpr uint64_t moe_routed_workspace_bytes(uint32_t num_tokens, uint32_t topk, uint32_t inter,
                                              uint32_t hidden = kQ4Hidden) noexcept {
    return moe_routed_ws_layout(num_tokens, topk, inter, hidden).total;
}

// out[t, :] = sum_k w_k * down_e(bf16(silu(gate_e . x) * (up_e . x)))  (FP32, k ascending).
// x BF16 [T, H], out F32 [T, H] (the TP partial; AllReduce + shared expert follow). Tokens are processed in
// <= 2048-row chunks; routing is bucketed on the device (no host readback), so the launch is capturable.
//   rows_exact == true  (Class X, IEEE-strict SIMT, decode/verify): one wave per output row, weights cached in
//     registers across all pairs of an expert; each dot accumulates FP32 per 128-wide K block scaled by that
//     block's weight_scale_inv. Row t is bit-identical for every batch size. Requires H <= 2048, I <= 512.
//   rows_exact == false (Class F, fast-math, prefill): grouped BF16 WMMA (v_wmma_f32_16x16x16_bf16) with exact in-register
//     FP8->BF16 weight dequant; x / mid stay BF16, block scales applied in FP32.
// Ids outside [0, E) are skipped (contribute 0).
Status launch_moe_fp8_routed(HipStream& stream, const DeviceView& x, const DeviceView& topk_ids,
                             const DeviceView& topk_w, const MoeFp8Experts& experts, const DeviceView& out_f32,
                             const DeviceView& workspace, uint32_t num_tokens, uint32_t topk = kQ4MoeTopk,
                             bool rows_exact = true, bool prebucketed = false);

// [P26] Offline calibration helpers (qwen4_moe_fp8.hip + qwen4_calib.hip): byte offsets into `m_routed_ws` and
// BF16 Gram accumulation kernels for gate/up (`H_in`) and routed `down_proj` (`H_down`).
void   moe_routed_ws_offs_and_mid(uint32_t num_tokens, uint32_t topk, uint32_t inter, uint32_t hidden,
                                  uint64_t* off_offs, uint64_t* off_sorted, uint64_t* off_mid) noexcept;
Status launch_q4_calib_gram_bf16(HipStream& stream, const DeviceView& x_bf16, const DeviceView& out_h_f32,
                                 uint32_t rows, uint32_t dim);
Status launch_q4_calib_moe_down_gram_bf16(HipStream& stream, const DeviceView& mid0_bf16,
                                          const DeviceView& mid1_bf16, const DeviceView& offs_u32,
                                          const DeviceView& sorted_u32, const DeviceView& out_h_f32,
                                          const DeviceView& out_counts_u64, uint32_t num_experts,
                                          uint32_t inter_local);

struct MoeSharedExpert {
    DeviceView gate_w;    // BF16 [I, H]
    DeviceView up_w;      // BF16 [I, H]
    DeviceView down_w;    // BF16 [H, I]
    DeviceView gate_inp;  // BF16 [H]   shared_expert_gate (replicated across TP ranks)
    uint32_t   hidden = kQ4Hidden;          // multiple of 8
    uint32_t   inter  = 256;                // TP-local, multiple of 8
};

// Scratch for launch_moe_shared_combine: mid BF16 [T, I] + gate F32 [T]. The Class F (hipBLASLt) route
// additionally uses gate/up F32 [T, I] and the shared-down output F32 [T, H] (offsets below).
constexpr uint64_t moe_shared_ws_off_gate_f32(uint32_t num_tokens, uint32_t inter) noexcept {
    return q4_align256(uint64_t(num_tokens) * inter * 2u) + q4_align256(uint64_t(num_tokens) * 4u);
}
constexpr uint64_t moe_shared_ws_off_up_f32(uint32_t num_tokens, uint32_t inter) noexcept {
    return moe_shared_ws_off_gate_f32(num_tokens, inter) + q4_align256(uint64_t(num_tokens) * inter * 4u);
}
constexpr uint64_t moe_shared_ws_off_down_f32(uint32_t num_tokens, uint32_t inter) noexcept {
    return moe_shared_ws_off_up_f32(num_tokens, inter) + q4_align256(uint64_t(num_tokens) * inter * 4u);
}
constexpr uint64_t moe_shared_ws_wmma_bytes(uint32_t num_tokens, uint32_t inter) noexcept {
    return moe_shared_ws_off_gate_f32(num_tokens, inter) + 2u * q4_align256(4ull * num_tokens * inter * 4u);
}
constexpr uint64_t moe_shared_workspace_bytes(uint32_t num_tokens, uint32_t inter,
                                              uint32_t hidden = kQ4Hidden) noexcept {
    const uint64_t class_f = moe_shared_ws_off_down_f32(num_tokens, inter) + q4_align256(uint64_t(num_tokens) * hidden * 4u);
    const uint64_t wmma    = moe_shared_ws_wmma_bytes(num_tokens, inter);
    return class_f > wmma ? class_f : wmma;
}

// out = routed + sigmoid(gate_inp . x) * down_s(bf16(silu(gate_s . x) * (up_s . x)))  (FP32, one rounding
// for BF16 output). routed F32 [T, H] (may be empty => 0); out BF16|F32 [T, H] (may alias routed for F32).
// This entry point is the bitwise-exact scalar GEMV route (always rows_exact semantics; `rows_exact` is
// accepted for API symmetry). Prefill (rows_exact == false) callers use the hipBLASLt route instead: three
// GEMMs (F32 outputs) + launch_moe_shared_act + launch_moe_shared_scale_add below.
Status launch_moe_shared_combine(HipStream& stream, const DeviceView& x, const MoeSharedExpert& shared,
                                 const DeviceView& routed_f32, const DeviceView& out, Q4DType out_dtype,
                                 const DeviceView& workspace, uint32_t num_tokens, bool rows_exact = true);

// Class F shared-expert elementwise stages:
//   mid[t, i] = bf16(silu(gate[t, i]) * up[t, i]);  sgate[t] = sigmoid(gate_inp . x[t]).
// gate / up F32 [T, I]; x BF16 [T, H]; gate_inp BF16 [H]; mid BF16 [T, I]; sgate F32 [T].
Status launch_moe_shared_act(HipStream& stream, const DeviceView& gate_f32, const DeviceView& up_f32,
                             const DeviceView& x, const DeviceView& gate_inp, const DeviceView& mid,
                             const DeviceView& sgate, uint32_t num_tokens, uint32_t hidden, uint32_t inter);
// out = routed + sgate[t] * shared[t, :]  (FP32; routed may be empty => 0; out may alias routed).
Status launch_moe_shared_scale_add(HipStream& stream, const DeviceView& routed_f32, const DeviceView& shared_f32,
                                   const DeviceView& sgate, const DeviceView& out, Q4DType out_dtype,
                                   uint32_t num_tokens, uint32_t hidden);

// =====================================================================================================================
// [P18-W2] Macro-fusions / launch consolidation for decode / verify (R = 1..8). Every knob: default ON, "0" disables, read ONCE per
// process (HipGraph-invariant); the *_override_for_test hook wins (-1 env / default, 0 off, non-zero on; host-side only, never while
// a captured graph that used the knob is alive). Every fused path is 0-bit-diff vs the unfused sequence it replaces (outputs, state).
// =====================================================================================================================

// ---- MAGNETO_Q4_GDN_AB_MT_P18: k_q4_gdn_ab_bf16 + the GDN step in ONE launch --------------------------------------------------
// The gdn_in_a / gdn_in_b projections (x [T, 2048] BF16 @ w_a / w_b [nv, 2048]^T -> BF16 [T, nv], the aligned K == 2048 order of
// launch_q4_gdn_ab_bf16: per 256-chunk bf_dot8_f4 -> wave32_sum, 8 chunk sums ascending, BF16 RNE) are computed inside the step
// kernel by its otherwise idle waves, so no `a` / `b` buffers are written or read. Requires: knob on, `hidden == 2048`, x / w_a / w_b
// 16 B aligned and large enough, plus (t1) num_tokens == num_seqs and nv / nk <= 4, or (mt) gdn_fused_mt_step_supported (1 <= T <= 16,
// nv / nk in {1, 2}). The caller keeps its own dispatch order: T == num_seqs && q4_gdn_fused_t1_enabled() -> t1 launcher, else
// q4_gdn_fuse_conv_mt_enabled() -> mt launcher; anything else (and unsupported shapes) keeps launch_q4_gdn_ab_bf16 + the old step.
void     gdn_set_ab_mt_p18_override_for_test(int mode);
bool     q4_gdn_ab_mt_p18_enabled() noexcept;
uint64_t q4_gdn_ab_mt_p18_launches_for_test() noexcept;  // host enqueues of either fused launcher (a captured graph counts once)
void     q4_gdn_ab_mt_p18_reset_launches_for_test() noexcept;
bool gdn_ab_t1_step_p18_supported(const Q4Batch& batch, const GdnDims& dims, const DeviceView& x, const DeviceView& w_a,
                                  const DeviceView& w_b, uint32_t hidden) noexcept;
bool gdn_ab_mt_step_p18_supported(const Q4Batch& batch, const GdnDims& dims, const DeviceView& x, const DeviceView& w_a,
                                  const DeviceView& w_b, uint32_t hidden) noexcept;
// Same outputs as launch_q4_gdn_ab_bf16(x, w_a, w_b, a, b) + launch_gdn_fused_t1_step / launch_gdn_fused_mt_step(qkv_raw, a, b, ...).
Status launch_gdn_ab_t1_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out);
Status launch_gdn_ab_mt_step_p18(HipStream& stream, const Q4Batch& batch, const GdnDims& dims, const DeviceView& x,
                                 const DeviceView& w_a, const DeviceView& w_b, uint32_t hidden, const DeviceView& qkv_raw,
                                 const DeviceView& conv_w, const DeviceView& A_log, const DeviceView& dt_bias,
                                 const SlotStateView& conv_state, const SlotStateView& state, const DeviceView& o_out);

// ---- MAGNETO_Q4_ROUTER_P18: one-ticket router + top-k tail ------------------------------------------------------------------
// launch_q4_router_topk_bf16_wmma_w15 runs this kernel automatically while the knob is on (identical arguments / workspace, so
// qwen4_graph.cpp needs NO change); launch_q4_router_topk_p18 forces it. 0-bit-diff logits / ids / weights vs the w15 kernel.
void     q4_router_set_p18_override_for_test(int mode);
bool     q4_router_p18_enabled() noexcept;
uint64_t q4_router_p18_launches_for_test() noexcept;
Status   launch_q4_router_topk_p18(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                   const DeviceView& ids, const DeviceView& wts, const DeviceView& wmma_ws, uint32_t m,
                                   uint32_t n = 256u, uint32_t k = kQ4Hidden, uint32_t topk = kQ4MoeTopk, bool renorm = true);

// ---- MAGNETO_Q4_GQA_FUSE_P18: launch_gqa_split_q_gate_rope + the QSA update in ONE launch (T <= 16) --------------------------
// Replaces launch_gqa_split_q_gate_rope + the norm_rope / compress / pending half of launch_qsa_index_and_select_ex (the W16 fused
// update). `eps` is used for both the GQA q/k RMSNorm and the QSA indexer norm (the graph passes the same eps to both today).
// launch_qsa_score_select_p18 is the score + select half of launch_qsa_index_and_select_ex (Ok without launching when
// skip_select && max_ctx_tokens <= 2051, like the original).
void     gqa_set_fuse_p18_override_for_test(int mode);
bool     q4_gqa_fuse_p18_enabled() noexcept;
uint64_t q4_gqa_fuse_p18_launches_for_test() noexcept;
void     q4_gqa_fuse_p18_reset_launches_for_test() noexcept;
bool     gqa_rope_qsa_update_p18_supported(const Q4Batch& batch) noexcept;
Status launch_gqa_rope_qsa_update_p18(HipStream& stream, const Q4Batch& batch, const GqaDims& dims, const DeviceView& qg,
                                      const DeviceView& k_raw, const DeviceView& v_raw, const DeviceView& q_norm_w,
                                      const DeviceView& k_norm_w, const PagedKvView& kv, const DeviceView& q_out,
                                      const DeviceView& gate_out, float eps, const QsaDims& qdims,
                                      const DeviceView& iqk_raw, const DeviceView& idx_q_ln, const DeviceView& idx_k_ln,
                                      const QsaBuffers& bufs, const DeviceView& iq_out, const DeviceView& ik_out);
Status launch_qsa_score_select_p18(HipStream& stream, const Q4Batch& batch, const QsaBuffers& bufs, const DeviceView& iq_out,
                                   const DeviceView& scores, const DeviceView& sel_idx, const DeviceView& sel_count,
                                   uint32_t max_ctx_tokens, bool skip_select);

// ---- MAGNETO_Q4_HC_DOWN_P18 / MAGNETO_Q4_HC_UP_P18: T = 5..8 decode / verify mHC down + up (inside launch_hc_read / launch_hc_mixer /
// launch_hc_write_read / launch_hc_read_from_hn via their launch_down_x_i8 / launch_up_mix_x_i8 dispatch -- NO graph change) -----------
// DOWN: k_hc_down_x_i8_wide_p18 = k_hc_down_x_i8_wide_vec16<4u> with the 4 W_inj rows moved from one 4-row tail workgroup into hc
// single-row workgroups (68 WGs at lowrank = 256, one residency wave at __launch_bounds__(256, 2)); applies when the default W10
// dispatch would run <4u> (T = 5..8, hc == 4, K = 8192, lowrank % 4 == 0, lowrank / 4 + hc <= 128; the opt-in W12 / W15 and the P17
// WMMA down keep precedence). UP: k_hc_up_mix_x_i8_lds_p18 = k_hc_up_mix_x_i8_rd16_vec16_w10<true> with the dws tile staged in LDS
// (T = 5..8, lowrank == 256, hidden % 16 == 0). Both 0-bit-diff vs the kernels they replace. Counters are host enqueue counts.
void     q4_set_hc_down_p18_override_for_test(int mode);
void     q4_set_hc_up_p18_override_for_test(int mode);
bool     q4_hc_down_p18_enabled() noexcept;
bool     q4_hc_up_p18_enabled() noexcept;
uint64_t q4_hc_down_p18_launches_for_test() noexcept;
uint64_t q4_hc_up_p18_launches_for_test() noexcept;
void     q4_hc_p18_reset_launches_for_test() noexcept;

namespace detail {

// Fixed-capacity grids must avoid 2048*k +- 64 waves (ROCm/TheRock#8634): returns `rows' >= rows` such that
// blocks_per_row * rows' * waves_per_block is outside every stall window. The extra rows early-exit on the
// device. Deterministic in host shapes only, so it is HipGraph-safe.
inline uint32_t moe_grid_avoid_stall(uint64_t blocks_per_row, uint32_t rows, uint32_t waves_per_block) noexcept {
    if (rows == 0u) rows = 1u;
    // If waves-per-row is a multiple of 2048, no row count can leave the window: nothing to fix by growing rows.
    if (blocks_per_row == 0u || waves_per_block == 0u || ((blocks_per_row * waves_per_block) & 2047u) == 0u)
        return rows;
    for (uint32_t it = 0; it < 4096u; ++it, ++rows) {
        const uint64_t waves = blocks_per_row * rows * waves_per_block;
        const uint64_t r     = waves & 2047u;
        if (waves < 1984u || (r > 64u && r < 1984u)) return rows;
    }
    return rows;
}

} // namespace detail

} // namespace magneto::qwen4
