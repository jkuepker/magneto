#pragma once

// models/qwen4/kernels/qwen4_kernels.hpp — Host-callable launchers for the reference-grade gfx1201 Qwen4
// kernels (`Qwen/Qwen4-35B-A3B-FP8`, TP=2 local shapes by default). Spec: docs/plans/2026-12-04-architecture.md
// §3.2-3.7; G0-Q tests: models/qwen4/tests/test_qwen4_kernels_gpu.cpp.
//
// PURE C++20 (zero HIP headers, zero device code): `models/qwen4/src/*.cpp` include this file only. Every
// tensor is a `DeviceView`; every launcher enqueues on `stream` and returns a `Status` (argument
// validation -> InvalidArgument, `hipGetLastError` -> HipError). Launchers never synchronize, allocate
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

// ============================================================================
// 2. mHC 4-stream hyper-connections (`qwen4_mhc.hip`, §3.3)
// ============================================================================
struct HcWeights {
    DeviceView norm_w;   // BF16 [hc * H]           hc_norm (zero-centered; stream s reads w[s*H + c], weight_groups = hc)
    DeviceView w_down;   // BF16 [lowrank, hc * H]
    DeviceView w_up;     // BF16 [hc * H, lowrank]
    DeviceView w_inj;    // BF16 [hc, hc * H]       (ignored by launch_hc_mixer)
    uint32_t   hidden  = kQ4Hidden;
    uint32_t   hc      = kQ4HcCount;
    uint32_t   lowrank = kQ4HcLowrank;
};

// Scratch for launch_hc_read / launch_hc_mixer: hn F32 [T, hc*H] + d F32 [T, lowrank + hc].
constexpr uint64_t hc_workspace_bytes(uint32_t num_tokens, uint32_t hidden = kQ4Hidden, uint32_t hc = kQ4HcCount,
                                      uint32_t lowrank = kQ4HcLowrank) noexcept {
    return q4_align256(uint64_t(num_tokens) * hc * hidden * 4u) +
           q4_align256(uint64_t(num_tokens) * (lowrank + hc) * 4u);
}

// h[t, s, :] = x[t, :] for every stream s.  x BF16 [T, H] -> h BF16 [T, hc, H].
Status launch_hc_enter(HipStream& stream, const DeviceView& x, const DeviceView& h,
                       uint32_t num_tokens, uint32_t hidden = kQ4Hidden, uint32_t hc = kQ4HcCount);

// hn = hc_norm(h) (FP32); d = silu((W_down @ hn) / hc); a = sigmoid(W_up @ d); x = mean_s(a[s] * hn[s]);
// inj = 2 * sigmoid((W_inj @ hn) / hc).  h BF16 [T, hc, H] -> x BF16 [T, H], inj F32 [T, hc].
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

// Chunk-64 parallel WY prefill (any T >= 1 per sequence; the tail chunk behaves exactly like padding with
// g = k = v = beta = 0). Only `tok_state_out` of each sequence's LAST token is honored (chunked form has no
// per-token states). Same state/output layouts as launch_gdn_recurrent_step.
Status launch_gdn_chunk64_prefill(HipStream& stream, const Q4Batch& batch, const GdnDims& dims,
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

// Paged BF16 KV: physical page p of `k`/`v` starts at `p * page_stride_bytes` and holds
// [page_tokens][kv_heads][head_dim]. Token position `pos` of slot `s` lives in physical page
// page_table[s * max_pages + pos / page_tokens], row pos % page_tokens.
struct PagedKvView {
    DeviceView k;
    DeviceView v;
    uint64_t   page_stride_bytes = 0;
    uint32_t   page_tokens       = 256;
    DeviceView page_table;                  // I32 [num_slots, max_pages]
    uint32_t   max_pages         = 0;       // row stride of page_table (elements)
};

// qg BF16 [T, nq, 2*hd] -> q = q_norm(qg[..., :hd]) + RoPE, gate = qg[..., hd:]; k = k_norm(k_raw) + RoPE;
// v = v_raw. q_norm/k_norm are zero-centered (group hd) and rounded to BF16 before RoPE; RoPE is NeoX
// rotate_half on dims [0, rotary_dim) at tok_pos[t] (inv_freq = theta^(-2i/rotary_dim), FP32 cos/sin);
// dims [rotary_dim, hd) pass through bit-unchanged. k, v are written into the paged cache.
//   k_raw, v_raw BF16 [T, nkv, hd] -> q_out, gate_out BF16 [T, nq, hd].
Status launch_gqa_split_q_gate_rope(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                    const DeviceView& qg, const DeviceView& k_raw, const DeviceView& v_raw,
                                    const DeviceView& q_norm_w, const DeviceView& k_norm_w,
                                    const PagedKvView& kv, const DeviceView& q_out, const DeviceView& gate_out,
                                    float eps = kQ4RmsEps);

// out = softmax(q k^T / sqrt(hd)) v * sigmoid(gate) over an explicit ascending token list
// sel_idx[t, 0 .. sel_count[t]) (I32 [T, sel_stride], I32 [T]). One wave32 per Q head, zero LDS, FP32 online
// softmax in list order. q, gate, out BF16 [T, nq, hd].
Status launch_gqa_paged_attn_gate(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                  const DeviceView& q, const DeviceView& gate, const PagedKvView& kv,
                                  const DeviceView& sel_idx, const DeviceView& sel_count, uint32_t sel_stride,
                                  const DeviceView& out);

// Exact dense causal entry point: the SAME kernel over the implicit list [0, tok_pos[t]]. A sparse call whose
// list is [0 .. tok_pos[t]] (every QSA selection with L <= 2051) is bit-identical to this.
Status launch_gqa_dense_attn_gate(HipStream& stream, const Q4Batch& batch, const GqaDims& dims,
                                  const DeviceView& q, const DeviceView& gate, const PagedKvView& kv,
                                  const DeviceView& out);

struct QsaDims {
    uint32_t num_heads   = kQ4QsaHeads;     // must be 4
    uint32_t head_dim    = kQ4QsaHeadDim;   // must be 128
    uint32_t rotary_dim  = kQ4RotaryDim;    // must be 64
    float    rope_theta  = kQ4RopeTheta;
};

// Per-slot QSA buffers (record index = tok_slot[t]):
//   ik_pending : BF16 [4, 128] normalized ik of the slot's incomplete group, ring index pos % 4.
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

// Scratch for launch_moe_fp8_routed: mid BF16 [T, topk, I].
constexpr uint64_t moe_routed_workspace_bytes(uint32_t num_tokens, uint32_t topk, uint32_t inter) noexcept {
    return q4_align256(uint64_t(num_tokens) * topk * inter * 2u);
}

// out[t, :] = sum_k w_k * down_e(bf16(silu(gate_e . x) * (up_e . x)))  (FP32, k ascending).
// Each dot accumulates FP32 per 128-wide K block, scaled by that block's weight_scale_inv. x BF16 [T, H],
// out F32 [T, H] (the TP partial; AllReduce + shared expert follow).
Status launch_moe_fp8_routed(HipStream& stream, const DeviceView& x, const DeviceView& topk_ids,
                             const DeviceView& topk_w, const MoeFp8Experts& experts, const DeviceView& out_f32,
                             const DeviceView& workspace, uint32_t num_tokens, uint32_t topk = kQ4MoeTopk);

struct MoeSharedExpert {
    DeviceView gate_w;    // BF16 [I, H]
    DeviceView up_w;      // BF16 [I, H]
    DeviceView down_w;    // BF16 [H, I]
    DeviceView gate_inp;  // BF16 [H]   shared_expert_gate (replicated across TP ranks)
    uint32_t   hidden = kQ4Hidden;          // multiple of 8
    uint32_t   inter  = 256;                // TP-local, multiple of 8
};

// Scratch for launch_moe_shared_combine: mid BF16 [T, I] + gate F32 [T].
constexpr uint64_t moe_shared_workspace_bytes(uint32_t num_tokens, uint32_t inter) noexcept {
    return q4_align256(uint64_t(num_tokens) * inter * 2u) + q4_align256(uint64_t(num_tokens) * 4u);
}

// out = routed + sigmoid(gate_inp . x) * down_s(bf16(silu(gate_s . x) * (up_s . x)))  (FP32, one rounding
// for BF16 output). routed F32 [T, H] (may be empty => 0); out BF16|F32 [T, H] (may alias routed for F32).
Status launch_moe_shared_combine(HipStream& stream, const DeviceView& x, const MoeSharedExpert& shared,
                                 const DeviceView& routed_f32, const DeviceView& out, Q4DType out_dtype,
                                 const DeviceView& workspace, uint32_t num_tokens);

} // namespace magneto::qwen4
