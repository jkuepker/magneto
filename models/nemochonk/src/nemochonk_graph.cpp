// models/nemochonk/src/nemochonk_graph.cpp — NemoChonkGraph (TP = 1 / 2). See nemochonk_graph.hpp for the
// equations. Pure C++20 host TU: zero HIP headers; zero runtime allocations inside `forward()` (one DeviceArena
// per rank + pinned staging, all sized at create()).

#include "nemochonk_graph.hpp"
#include "nemochonk_c2r1_helpers.hpp"
#include "nemochonk_spec_helpers.hpp"
#include "nemochonk_r1_helpers.hpp"
#include "nemochonk_r2_helpers.hpp"
#include "nemochonk_r4_helpers.hpp"
#include "nemochonk_w12_helpers.hpp"

#include "nemochonk/config.hpp"
#include "nemochonk/weights_nemochonk.hpp"
#include "nemochonk_dsa_moe.hpp"
#include "nemochonk_gdp_wmma.hpp"
#include "nemochonk_head_screen_4b.hpp"
#include "nemochonk_linear.hpp"
#include "nemochonk_mqa_wmma.hpp"
#include "nemochonk_mtp_ops.hpp"
#include "nemochonk_p2p.hpp"
#include "nemochonk_trunk_w6_wmma.hpp"
#include "nemochonk_trunk_wmma.hpp"
#include "nemochonk_wide_gdp.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>

#define NC_TRY(expr)                              \
    do {                                          \
        ::magneto::Status _nc_st = (expr);        \
        if (!_nc_st.ok()) return _nc_st;          \
    } while (0)

namespace magneto::nemochonk {

namespace {

Status bad(const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, "nemochonk_graph: " + m); }
Status fmt_err(const std::string& m) { return Status::Err(ErrorCode::FormatError, "nemochonk_graph: " + m); }

constexpr uint64_t kBf16 = 2, kF32 = 4, kI32 = 4;

uint64_t align256(uint64_t b) { return nc_align256(b); }

// Env knobs (read at create(); a set variable overrides the option).
bool env_set(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0';
}
bool env_flag(const char* name, bool dflt) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return dflt;
    return e[0] != '0';
}
uint32_t env_u32(const char* name, uint32_t dflt) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return dflt;
    return uint32_t(std::strtoul(e, nullptr, 10));
}

DeviceView tail(const DeviceView& v, uint64_t off) { return v.slice(off, std::numeric_limits<uint64_t>::max()); }

bool aligned16(const DeviceView& v) noexcept { return (v.gpu_addr() & 15u) == 0u; }

// Int offsets of one step-descriptor region inside the blob (layout: tok | pos | slot | seq | tso (rows each) | cu
// (S + 1) | seq_slot | seq_state_in (S each)).
struct NcBlobOffs {
    uint32_t tok = 0, pos = 0, slot = 0, seq = 0, tso = 0, cu = 0, sslot = 0, sin = 0;
};

// Device views of the step descriptor blob (see Impl::forward).
struct NcStepDesc {
    DeviceView token_ids;      // I32 [T]
    DeviceView tok_pos;        // I32 [T]   absolute position
    DeviceView tok_slot;       // I32 [T]   slot (page-table row)
    DeviceView tok_seq;        // I32 [T]   sequence index within the step
    DeviceView tok_state_out;  // I32 [T]   recurrent record written after token t (-1 = none)
    DeviceView cu_seqlens;     // I32 [S + 1]
    DeviceView seq_slot;       // I32 [S]
    DeviceView seq_state_in;   // I32 [S]   recurrent record read (-1 = zero state)
    uint32_t   num_tokens = 0;
    uint32_t   num_seqs   = 0;
    uint32_t   max_ctx    = 0;     // max (pos + 1) over the step
    bool       sparse     = false; // max_ctx > index_topk: the DSA indexer runs (rows with pos + 1 <= topk stay dense)
    uint32_t   idx_stride = 0;     // indexer scores stride (>= max_ctx; power-of-two bucket for T <= 64 steps so a
                                   // captured HipGraph serves every context inside its bucket)
};

SlotStateView slot_state(const NcRecordView& r) noexcept { return SlotStateView{r.layer0, r.record_stride}; }

// =====================================================================================================================
// Kernel adapter — every call site in this file goes through `nck::*` (thin, typed wrappers over
// nemochonk_wide_gdp.hpp / nemochonk_dsa_moe.hpp).
// =====================================================================================================================
namespace nck {

inline Status wide_init(HipStream& st, const DeviceView& x, const DeviceView& streams, uint32_t T, uint32_t S,
                        uint32_t dim) {
    return launch_wide_residual_init(st, x, streams, T, S, dim);
}

[[maybe_unused]] inline Status wide_read_rmsnorm(HipStream& st, const DeviceView& streams, const DeviceView& read_logits,
                                const DeviceView& norm_w, const DeviceView& out, uint32_t T, uint32_t S, uint32_t dim,
                                float eps) {
    return launch_wide_residual_read_rmsnorm(st, streams, read_logits, norm_w, out, T, S, dim, eps);
}

[[maybe_unused]] inline Status wide_write(HipStream& st, const DeviceView& streams, const DeviceView& update, const DeviceView& extra,
                         const NcWideResidualViews& wr, float max_forget, uint32_t T, uint32_t S, uint32_t dim) {
    return launch_wide_residual_write(st, streams, update, extra, wr.write_logits, wr.retention_logits, max_forget, T,
                                      S, dim);
}

inline Status rmsnorm_bf16(HipStream& st, const DeviceView& x, const DeviceView& w, const DeviceView& out,
                           uint32_t rows, uint32_t cols, float eps) {
    return launch_rmsnorm_bf16(st, x, w, out, rows, cols, eps);
}

inline Status layernorm_bf16(HipStream& st, const DeviceView& x, const DeviceView& w, const DeviceView& b,
                             const DeviceView& out, uint32_t rows, uint32_t cols, float eps) {
    return launch_layernorm_bf16(st, x, w, b, out, rows, cols, eps);
}

inline Status embed_gather_tp(HipStream& st, const DeviceView& ids, const DeviceView& embed_local,
                              const DeviceView& out, uint32_t T, uint32_t dim, uint32_t vbegin, uint32_t vend) {
    return launch_embed_gather_tp(st, ids, embed_local, out, T, dim, vbegin, vend);
}

inline Status pack_qkv(HipStream& st, const DeviceView& q, const DeviceView& k, const DeviceView& v,
                       const DeviceView& out, uint32_t T, uint32_t qd, uint32_t kd, uint32_t vd) {
    return launch_pack_qkv_bf16(st, q, k, v, out, T, qd, kd, vd);
}

inline Status split_cols4_bf16(HipStream& st, const DeviceView& in, const DeviceView& o0, const DeviceView& o1,
                               const DeviceView& o2, const DeviceView& o3, uint32_t T, uint32_t d0, uint32_t d1,
                               uint32_t d2, uint32_t d3) {
    return launch_split_cols4_bf16(st, in, o0, o1, o2, o3, T, d0, d1, d2, d3);
}
[[maybe_unused]] inline Status split_qkv(HipStream& st, const DeviceView& in, const DeviceView& q, const DeviceView& k,
                        const DeviceView& v, uint32_t T, uint32_t qd, uint32_t kd, uint32_t vd) {
    return launch_split_qkv_bf16(st, in, q, k, v, T, qd, kd, vd);
}

[[maybe_unused]] inline Status gdp_conv1d_silu(HipStream& st, const DeviceView& qkv, const NcBlockViews& b, const NcRecordView& cs,
                              const NcStepDesc& d, const DeviceView& out, uint32_t qd, uint32_t kd, uint32_t vd,
                              uint32_t K) {
    return launch_gdp_conv1d_silu(st, qkv, b.gdp_q_conv, b.gdp_k_conv, b.gdp_v_conv, out, slot_state(cs), d.cu_seqlens,
                                  d.seq_state_in, d.tok_state_out, d.num_tokens, d.num_seqs, qd, kd, vd, K);
}

inline Status gdp_householder(HipStream& st, const DeviceView& q, const DeviceView& k, const DeviceView& v,
                              const DeviceView& decay, const DeviceView& beta, const NcBlockViews& b,
                              const NcRecordView& ss, const NcStepDesc& d, const DeviceView& out, uint32_t nh,
                              uint32_t hr, uint32_t dec_stride = 0u, uint32_t beta_stride = 0u) {
    return launch_gdp_householder_step(st, q, k, v, decay, beta, b.gdp_A_log, b.gdp_dt_bias, slot_state(ss),
                                       d.cu_seqlens, d.seq_state_in, d.tok_state_out, out, d.num_tokens, d.num_seqs, nh,
                                       hr, kNcGdpDk, kNcGdpDv, kNcL2Eps, dec_stride, beta_stride);
}

// [NC-W4] chunked WY prefill on BF16 WMMA: drop-in for gdp_householder (same contract, prefill gates).
inline Status gdp_householder_wmma(HipStream& st, const DeviceView& q, const DeviceView& k, const DeviceView& v,
                                   const DeviceView& decay, const DeviceView& beta, const NcBlockViews& b,
                                   const NcRecordView& ss, const NcStepDesc& d, const DeviceView& out, uint32_t nh,
                                   uint32_t hr, uint32_t dec_stride = 0u, uint32_t beta_stride = 0u) {
    return launch_gdp_householder_prefill_wmma(st, q, k, v, decay, beta, b.gdp_A_log, b.gdp_dt_bias, slot_state(ss),
                                               d.cu_seqlens, d.seq_state_in, d.tok_state_out, out, d.num_tokens,
                                               d.num_seqs, nh, hr, kNcGdpDk, kNcGdpDv, kNcL2Eps, dec_stride,
                                               beta_stride);
}

// [NC-W5] 2-pass chunk-parallel WY prefill on BF16 WMMA (drop-in for gdp_householder; needs scratch workspace).
inline Status gdp_householder_wmma_w5(HipStream& st, const DeviceView& q, const DeviceView& k, const DeviceView& v,
                                      const DeviceView& decay, const DeviceView& beta, const NcBlockViews& b,
                                      const NcRecordView& ss, const NcStepDesc& d, const DeviceView& out,
                                      const DeviceView& workspace, uint32_t nh, uint32_t hr,
                                      uint32_t dec_stride = 0u, uint32_t beta_stride = 0u) {
    return launch_nc_gdp_prefill_wmma_w5(st, q, k, v, decay, beta, b.gdp_A_log, b.gdp_dt_bias, slot_state(ss),
                                         d.cu_seqlens, d.seq_state_in, d.tok_state_out, out, workspace, d.num_tokens,
                                         d.num_seqs, nh, hr, kNcGdpDk, kNcGdpDv, kNcL2Eps, dec_stride, beta_stride);
}

inline Status gdp_gated_rmsnorm(HipStream& st, const DeviceView& o, const DeviceView& gate, const DeviceView& w,
                                const DeviceView& out, uint32_t T, uint32_t nh, uint32_t hd, float eps,
                                uint32_t gate_stride = 0u) {
    return launch_gdp_gated_rmsnorm(st, o, gate, w, out, T, nh, hd, eps, gate_stride);
}

inline Status clamped_relu2(HipStream& st, const DeviceView& x, const DeviceView& out, uint64_t n, float c) {
    return launch_clamped_relu2_bf16(st, x, out, n, c);
}

inline Status moe_router_topk(HipStream& st, const DeviceView& logits, const DeviceView& bias, const DeviceView& ids,
                              const DeviceView& w, uint32_t T, uint32_t E, uint32_t k, float scale,
                              bool bias_on_logits) {
    return launch_moe_router_topk(st, logits, bias, ids, w, T, E, k, scale, bias_on_logits);
}

inline Status mxfp4_moe_forward(HipStream& st, const DeviceView& z, const DeviceView& ids, const DeviceView& w,
                                const NcBlockViews& b, const DeviceView& workspace, const DeviceView& out, uint32_t T,
                                uint32_t E, uint32_t k, uint32_t latent, uint32_t inter_local, float clamp) {
    return launch_mxfp4_moe_forward(st, z, b.moe_w1_blocks, b.moe_w1_scales, b.moe_w2_blocks, b.moe_w2_scales, ids, w,
                                    workspace, out, T, E, k, latent, inter_local, clamp);
}

// [NC-W5] small-M (2 <= T <= 32) expert-deduplicated MXFP4 MoE (0-bit-diff vs mxfp4_moe_forward).
inline Status mxfp4_moe_small_dedup(HipStream& st, const DeviceView& z, const DeviceView& ids, const DeviceView& w,
                                    const NcBlockViews& b, const DeviceView& workspace,
                                    const DeviceView& dedup_scratch, const DeviceView& out, uint32_t T, uint32_t E,
                                    uint32_t k, uint32_t latent, uint32_t inter_local, float clamp) {
    return launch_mxfp4_moe_small_dedup(st, z, b.moe_w1_blocks, b.moe_w1_scales, b.moe_w2_blocks, b.moe_w2_scales, ids,
                                        w, workspace, dedup_scratch, out, T, E, k, latent, inter_local, clamp);
}

inline Status mxfp4_moe_forward_grouped(HipStream& st, const DeviceView& z, const DeviceView& ids, const DeviceView& w,
                                        const NcBlockViews& b, const DeviceView& workspace, const DeviceView& out,
                                        uint32_t T, uint32_t E, uint32_t k, uint32_t latent, uint32_t inter_local,
                                        float clamp) {
    return launch_mxfp4_moe_forward_grouped(st, z, b.moe_w1_blocks, b.moe_w1_scales, b.moe_w2_blocks, b.moe_w2_scales,
                                            ids, w, workspace, out, T, E, k, latent, inter_local, clamp);
}

// [NC-W4] FP8-WMMA grouped MoE: same contract / workspace / geometry predicate as mxfp4_moe_forward_grouped.
inline Status mxfp4_moe_forward_grouped_fp8(HipStream& st, const DeviceView& z, const DeviceView& ids,
                                            const DeviceView& w, const NcBlockViews& b, const DeviceView& workspace,
                                            const DeviceView& out, uint32_t T, uint32_t E, uint32_t k, uint32_t latent,
                                            uint32_t inter_local, float clamp) {
    return launch_mxfp4_moe_forward_grouped_fp8(st, z, b.moe_w1_blocks, b.moe_w1_scales, b.moe_w2_blocks,
                                                b.moe_w2_scales, ids, w, workspace, out, T, E, k, latent, inter_local,
                                                clamp);
}

// [NC-W10] FP8-WMMA grouped MoE with Stage-1 E4M3 + per-32 F32 scale `inter` (0-bit identical, ~3.56x smaller `inter`).
inline Status mxfp4_moe_forward_grouped_fp8_e4m3(HipStream& st, const DeviceView& z, const DeviceView& ids,
                                                 const DeviceView& w, const NcBlockViews& b,
                                                 const DeviceView& workspace, const DeviceView& out, uint32_t T,
                                                 uint32_t E, uint32_t k, uint32_t latent, uint32_t inter_local,
                                                 float clamp) {
    return launch_mxfp4_moe_forward_grouped_fp8_e4m3_inter(st, z, b.moe_w1_blocks, b.moe_w1_scales, b.moe_w2_blocks,
                                                           b.moe_w2_scales, ids, w, workspace, out, T, E, k, latent,
                                                           inter_local, clamp);
}

inline Status dsa_kv_cache_write(HipStream& st, const DeviceView& k, const DeviceView& v, const DeviceView& ik,
                                 const NcDsaCacheView& c, const NcStepDesc& d, uint32_t hd, uint32_t ihd) {
    return launch_dsa_kv_cache_write(st, k, v, ik, c.k, c.v, c.ik, c.page_table, d.tok_slot, d.tok_pos, d.num_tokens,
                                     c.max_pages_per_slot, c.page_tokens, hd, ihd, c.ks, c.vs, c.iks);
}

inline Status gdp_conv1d_silu_split(HipStream& st, const DeviceView& qkv, const NcBlockViews& b, const NcRecordView& cs,
                                    const NcStepDesc& d, const DeviceView& q, const DeviceView& k, const DeviceView& v,
                                    uint32_t qd, uint32_t kd, uint32_t vd, uint32_t K, uint32_t in_stride = 0u) {
    return launch_gdp_conv1d_silu_split(st, qkv, b.gdp_q_conv, b.gdp_k_conv, b.gdp_v_conv, q, k, v, slot_state(cs),
                                        d.cu_seqlens, d.seq_state_in, d.tok_state_out, d.num_tokens, d.num_seqs, qd,
                                        kd, vd, K, in_stride);
}

// Rows [r0, r0 + n) of the step (q_idx / w_idx / tok_slot / tok_pos / out_topk_pos are row-sliced by the caller).
inline Status dsa_indexer_topk(HipStream& st, const DeviceView& qi, const DeviceView& wi, const NcDsaCacheView& c,
                               const DeviceView& tok_slot, const DeviceView& tok_pos, const DeviceView& scores,
                               uint32_t scores_stride, const DeviceView& out_topk_pos, uint32_t n, uint32_t ih,
                               uint32_t ihd, uint32_t topk, float weights_scale) {
    return launch_dsa_indexer_topk(st, qi, wi, c.ik, c.page_table, tok_slot, tok_pos, scores, scores_stride,
                                   out_topk_pos, n, c.max_pages_per_slot, c.page_tokens, ih, ihd, topk, weights_scale,
                                   c.iks);
}

// [NC-W10] Tiled BF16 WMMA indexer scoring (Pass A); caller runs `launch_dsa_indexer_select`.
inline Status dsa_indexer_scores_wmma(HipStream& st, const DeviceView& qi, const DeviceView& wi, const NcDsaCacheView& c,
                                      const DeviceView& tok_slot, const DeviceView& tok_pos, const DeviceView& scores,
                                      uint32_t scores_stride, uint32_t n, uint32_t ih, uint32_t ihd, uint32_t topk,
                                      float weights_scale) {
    return launch_dsa_indexer_scores_wmma(st, qi, wi, c.ik, c.page_table, tok_slot, tok_pos, scores, scores_stride, n,
                                          c.max_pages_per_slot, c.page_tokens, ih, ihd, topk, weights_scale, c.iks);
}

// `topk_pos` empty => exact dense attention over [0, pos_t] for every row.
inline Status dsa_sparse_mqa(HipStream& st, const DeviceView& q, const NcDsaCacheView& c, const NcStepDesc& d,
                             const DeviceView& topk_pos, const DeviceView& out, uint32_t nq, uint32_t hd,
                             uint32_t topk, const DeviceView& splitk_scratch = {}) {
    const float scale = 1.0f / std::sqrt(float(hd));
    return launch_dsa_sparse_mqa(st, q, c.k, c.v, c.page_table, d.tok_slot, d.tok_pos, topk_pos, out, d.num_tokens,
                                 c.max_pages_per_slot, c.page_tokens, nq, hd, topk, scale, c.ks, c.vs, splitk_scratch);
}

// [NC-W4 / NC-W10] BF16-WMMA prefill MQA: drop-in for dsa_sparse_mqa (same contract, prefill gates).
inline Status dsa_mqa_wmma(HipStream& st, const DeviceView& q, const NcDsaCacheView& c, const NcStepDesc& d,
                           const DeviceView& topk_pos, const DeviceView& out, uint32_t nq, uint32_t hd, uint32_t topk,
                           bool topk_sorted_unique = false) {
    const float scale = 1.0f / std::sqrt(float(hd));
    return launch_dsa_mqa_prefill_wmma(st, q, c.k, c.v, c.page_table, d.tok_slot, d.tok_pos, topk_pos, out,
                                       d.num_tokens, c.max_pages_per_slot, c.page_tokens, nq, hd, topk, scale, c.ks,
                                       c.vs, topk_sorted_unique);
}

} // namespace nck

// =====================================================================================================================
// View binding core: ONE size table shared by the name-lookup path (tests) and the loader-slot path (checkpoint).
// =====================================================================================================================
struct NcBindSource {
    // View of `slot` for block `block` (-1 = global); `rel` = name relative to "layers.{i}." for BlockExtra.
    std::function<DeviceView(int32_t block, NemoChonkSlot slot, std::string_view rel)> get;
    // Human-readable name for error messages.
    std::function<std::string(int32_t block, NemoChonkSlot slot, std::string_view rel)> name;
    // Optional fused GDP wqkv (name-lookup path only).
    std::function<DeviceView(int32_t block)> fused_wqkv;
};

bool is_ffn_side_slot(NemoChonkSlot s) noexcept {
    using S = NemoChonkSlot;
    return s == S::FfnNorm || s == S::FfnReadLogit || s == S::FfnWriteLogit || s == S::FfnRetentionLogit ||
           s == S::DenseW1 || s == S::DenseW2 || s == S::DenseW3;
}

Status bind_core(const NemoChonkDims& dims, uint32_t tp, const NcBindSource& src, const NcPackWqkvFn* pack_wqkv,
                 NemoChonkRankViews* out, bool allow_host_embed = false) {
    if (out == nullptr || !src.get || !src.name) return bad("bind: null out / source");
    NC_TRY(dims.validate(tp));
    using S = NemoChonkSlot;
    // Every view is checked against its exact TP-LOCAL byte size (BF16 = 2 B, F32 = 4 B, U8 = 1 B; a view up to the
    // next 256 B is accepted) and sliced to exactly that size. A wrong dtype or an un-sharded tensor fails here.
    std::string err;
    auto check = [&](DeviceView v, const std::string& nm, uint64_t bytes) -> DeviceView {
        if (!err.empty()) return DeviceView{};
        if (!v.valid()) {
            err = "missing tensor '" + nm + "'";
            return DeviceView{};
        }
        if (v.size < bytes || v.size > align256(bytes)) {
            err = "tensor '" + nm + "' has " + std::to_string(v.size) + " bytes, expected " + std::to_string(bytes) +
                  " (TP-local, tp=" + std::to_string(tp) + ")";
            return DeviceView{};
        }
        return v.slice(0, bytes);
    };
    auto need = [&](int32_t b, S s, uint64_t bytes, std::string_view rel = {}) -> DeviceView {
        if (!err.empty()) return DeviceView{};
        return check(src.get(b, s, rel), src.name(b, s, rel), bytes);
    };
    auto absent = [&](int32_t b, S s, const char* why) {
        if (err.empty() && src.get(b, s, {}).valid()) err = "tensor '" + src.name(b, s, {}) + "' unsupported: " + why;
    };

    const uint64_t dim  = dims.dim;
    const uint64_t nres = dims.num_residuals;
    NemoChonkRankViews rv;
    if (!allow_host_embed) {
        rv.embed = need(-1, S::TokEmbeddings, uint64_t(dims.vocab_local(tp)) * dim * kBf16);
    }
    rv.output         = need(-1, S::OutputWeight, uint64_t(dims.vocab_local(tp)) * dim * kBf16);
    rv.final_norm     = need(-1, S::NormWeight, dim * kBf16);
    rv.readout_logits = need(-1, S::WideResidualReadLogit, nres * kF32);
    rv.blocks.resize(dims.blocks.size());

    for (const NcBlock& b : dims.blocks) {
        if (!err.empty()) break;
        NcBlockViews& v  = rv.blocks[b.block_idx];
        const int32_t bi = int32_t(b.block_idx);
        v.attn_wr.read_logits      = need(bi, S::AttReadLogit, nres * kF32);
        v.attn_wr.write_logits     = need(bi, S::AttWriteLogit, nres * kF32);
        v.attn_wr.retention_logits = need(bi, S::AttRetentionLogit, nres * kF32);
        v.attention_norm           = need(bi, S::AttNorm, dim * kBf16);
        if (b.mixer == NcMixerKind::Gdp) {
            const uint64_t nh = dims.gdp_heads_local(tp), hr = dims.gdp_householder, od = dims.gdp_o_dim_local(tp);
            const uint64_t qd = dims.gdp_q_dim_local(tp), kd = dims.gdp_k_dim_local(tp), vd = dims.gdp_v_dim_local(tp);
            const uint64_t K  = dims.gdp_conv_kernel;
            v.gdp_wq = need(bi, S::GdpWq, qd * dim * kBf16);
            v.gdp_wk = need(bi, S::GdpWk, kd * dim * kBf16);
            v.gdp_wv = need(bi, S::GdpWv, vd * dim * kBf16);
            if (const DeviceView fused = src.fused_wqkv ? src.fused_wqkv(bi) : DeviceView{}; fused.valid()) {
                v.gdp_wqkv = check(fused, "block " + std::to_string(bi) + " fused wqkv", (qd + kd + vd) * dim * kBf16);
            } else if (pack_wqkv != nullptr && *pack_wqkv && err.empty()) {
                NC_TRY((*pack_wqkv)(b.block_idx, v.gdp_wq, v.gdp_wk, v.gdp_wv, &v.gdp_wqkv));
                v.gdp_wqkv = check(v.gdp_wqkv, "block " + std::to_string(bi) + " packed wqkv", (qd + kd + vd) * dim * kBf16);
            }
            v.gdp_wo_gate = need(bi, S::GdpWoGate, od * dim * kBf16);
            v.gdp_w_decay = need(bi, S::GdpWDecay, nh * dim * kBf16);
            v.gdp_w_beta  = need(bi, S::GdpWBeta, nh * hr * dim * kBf16);
            v.gdp_q_conv  = need(bi, S::GdpQConv1d, qd * K * kBf16);
            v.gdp_k_conv  = need(bi, S::GdpKConv1d, kd * K * kBf16);
            v.gdp_v_conv  = need(bi, S::GdpVConv1d, vd * K * kBf16);
            v.gdp_A_log   = need(bi, S::GdpALog, nh * kF32);
            v.gdp_dt_bias = need(bi, S::GdpDtBias, nh * kF32);
            // o_norm: per-channel [nv_local * dv] (real checkpoint, row-split) or shared [dv] (replicated).
            if (err.empty()) {
                const DeviceView on = src.get(bi, S::GdpONorm, {});
                const uint64_t   full = od * kBf16, shared = uint64_t(dims.gdp_v_head_dim) * kBf16;
                v.gdp_o_norm = check(on, src.name(bi, S::GdpONorm, {}), on.valid() && on.size >= full ? full : shared);
            }
            v.gdp_wo = need(bi, S::GdpWo, dim * od * kBf16);
        } else {
            const uint64_t qd = uint64_t(dims.dsa_heads_local(tp)) * dims.dsa_head_dim;
            const uint64_t kd = uint64_t(dims.dsa_kv_heads) * dims.dsa_head_dim;
            const uint64_t ih = dims.index_heads, ihd = dims.index_head_dim;
            v.dsa_wq           = need(bi, S::DsaWq, qd * dim * kBf16);
            v.dsa_wk           = need(bi, S::DsaWk, kd * dim * kBf16);
            v.dsa_wv           = need(bi, S::DsaWv, kd * dim * kBf16);
            v.dsa_wo           = need(bi, S::DsaWo, dim * qd * kBf16);
            v.idx_wq_b         = need(bi, S::BlockExtra, ih * ihd * dim * kBf16, "attention.indexer.wq_b.weight");
            v.idx_wk           = need(bi, S::BlockExtra, ihd * dim * kBf16, "attention.indexer.wk.weight");
            v.idx_weights_proj = need(bi, S::BlockExtra, ih * dim * kBf16, "attention.indexer.weights_proj.weight");
            v.idx_q_norm_w     = need(bi, S::BlockExtra, dim * kBf16, "attention.indexer.q_input_norm.weight");
            v.idx_q_norm_b     = need(bi, S::BlockExtra, dim * kBf16, "attention.indexer.q_input_norm.bias");
            v.idx_k_norm_w     = need(bi, S::BlockExtra, ihd * kBf16, "attention.indexer.k_norm.weight");
            v.idx_k_norm_b     = need(bi, S::BlockExtra, ihd * kBf16, "attention.indexer.k_norm.bias");
        }
        if (!b.has_ffn()) continue;
        v.ffn_wr.read_logits      = need(bi, S::FfnReadLogit, nres * kF32);
        v.ffn_wr.write_logits     = need(bi, S::FfnWriteLogit, nres * kF32);
        v.ffn_wr.retention_logits = need(bi, S::FfnRetentionLogit, nres * kF32);
        v.ffn_norm                = need(bi, S::FfnNorm, dim * kBf16);
        if (b.ffn == NcFfnKind::Dense) {
            const uint64_t hl = dims.hidden_local(tp);
            v.ffn_w1 = need(bi, S::DenseW1, hl * dim * kBf16);
            v.ffn_w2 = need(bi, S::DenseW2, dim * hl * kBf16);
            absent(bi, S::DenseW3, "gated (w3) dense FFN; NemoChonk uses clamped_relu2(w1 x)");
        } else {
            const uint64_t E = dims.num_experts, lat = dims.expert_latent_dim, il = dims.expert_hidden_local(tp);
            const uint64_t sl = dims.shared_hidden_local(tp);
            v.moe_reader_logits = need(bi, S::ShortcutReadLogit, nres * kF32);
            v.moe_pre_norm      = need(bi, S::ShortcutMoePreNorm, dim * kBf16);
            v.moe_gate          = need(bi, S::MoeGate, E * dim * kBf16);
            v.moe_router_bias   = need(bi, S::MoeRouterBiases, E * kF32);
            v.moe_down_proj     = need(bi, S::RoutedExpertDownProj, lat * dim * kBf16);
            v.moe_expert_norm   = need(bi, S::RoutedExpertNorm, lat * kBf16);
            v.moe_up_proj       = need(bi, S::RoutedExpertUpProj, dim * lat * kBf16);
            v.moe_w1_blocks     = need(bi, S::ExpertsW1, E * il * lat / 2u);
            v.moe_w1_scales     = need(bi, S::ExpertsW1Scale, E * il * lat / kNcMxfp4Block);
            v.moe_w2_blocks     = need(bi, S::ExpertsW2, E * lat * il / 2u);
            v.moe_w2_scales     = need(bi, S::ExpertsW2Scale, E * lat * il / kNcMxfp4Block);
            v.shared_w1         = need(bi, S::SharedW1, sl * dim * kBf16);
            v.shared_w2         = need(bi, S::SharedW2, dim * sl * kBf16);
            absent(bi, S::SharedW3, "gated (w3) shared expert; NemoChonk uses clamped_relu2(w1 x)");
        }
    }
    if (!err.empty()) return fmt_err(err);
    *out = std::move(rv);
    return Status::Ok();
}

// MTP views (TP-local, exact sizes). get_blk(slot, rel): an mtp_layers.0 tensor (rel = name relative to the layer for
// BlockExtra); get_glob(name): "mtp_norm_e.weight" | "mtp_norm_h.weight" | "mtp_norm.weight" | "mtp_linear.half0" |
// "mtp_linear.half1" (the [dim, dim] column halves; TP = 2: half0 = this rank's half).
Status bind_mtp_core(const NemoChonkDims& D, uint32_t tp, const std::function<DeviceView(NemoChonkSlot, std::string_view)>& get_blk,
                     const std::function<DeviceView(std::string_view)>& get_glob, NcMtpViews* out) {
    using S = NemoChonkSlot;
    std::string err;
    auto check = [&](DeviceView v, const std::string& nm, uint64_t bytes) -> DeviceView {
        if (!err.empty()) return DeviceView{};
        if (!v.valid()) {
            err = "missing MTP tensor '" + nm + "'";
            return DeviceView{};
        }
        if (v.size < bytes || v.size > align256(bytes)) {
            err = "MTP tensor '" + nm + "' has " + std::to_string(v.size) + " bytes, expected " + std::to_string(bytes);
            return DeviceView{};
        }
        return v.slice(0, bytes);
    };
    auto blk = [&](S s, uint64_t bytes, std::string_view rel = {}) {
        return check(get_blk(s, rel), "mtp_layers.0 " + std::string(rel.empty() ? nemochonk_slot_name(s) : rel), bytes);
    };
    const uint64_t dim = D.dim, qd = uint64_t(D.dsa_heads_local(tp)) * D.dsa_head_dim, kd = uint64_t(D.dsa_kv_heads) * D.dsa_head_dim;
    const uint64_t ih = D.index_heads, ihd = D.index_head_dim, E = D.num_experts, lat = D.expert_latent_dim;
    const uint64_t il = D.expert_hidden_local(tp), sl = D.shared_hidden_local(tp);
    NcMtpViews m;
    NcBlockViews& v    = m.blk;
    v.attention_norm   = blk(S::AttNorm, dim * kBf16);
    v.ffn_norm         = blk(S::FfnNorm, dim * kBf16);
    v.dsa_wq           = blk(S::DsaWq, qd * dim * kBf16);
    v.dsa_wk           = blk(S::DsaWk, kd * dim * kBf16);
    v.dsa_wv           = blk(S::DsaWv, kd * dim * kBf16);
    v.dsa_wo           = blk(S::DsaWo, dim * qd * kBf16);
    v.idx_wq_b         = blk(S::BlockExtra, ih * ihd * dim * kBf16, "attention.indexer.wq_b.weight");
    v.idx_wk           = blk(S::BlockExtra, ihd * dim * kBf16, "attention.indexer.wk.weight");
    v.idx_weights_proj = blk(S::BlockExtra, ih * dim * kBf16, "attention.indexer.weights_proj.weight");
    v.idx_q_norm_w     = blk(S::BlockExtra, dim * kBf16, "attention.indexer.q_input_norm.weight");
    v.idx_q_norm_b     = blk(S::BlockExtra, dim * kBf16, "attention.indexer.q_input_norm.bias");
    v.idx_k_norm_w     = blk(S::BlockExtra, ihd * kBf16, "attention.indexer.k_norm.weight");
    v.idx_k_norm_b     = blk(S::BlockExtra, ihd * kBf16, "attention.indexer.k_norm.bias");
    v.moe_pre_norm     = blk(S::ShortcutMoePreNorm, dim * kBf16);
    v.moe_gate         = blk(S::MoeGate, E * dim * kBf16);
    v.moe_router_bias  = blk(S::MoeRouterBiases, E * kF32);
    v.moe_down_proj    = blk(S::RoutedExpertDownProj, lat * dim * kBf16);
    v.moe_expert_norm  = blk(S::RoutedExpertNorm, lat * kBf16);
    v.moe_up_proj      = blk(S::RoutedExpertUpProj, dim * lat * kBf16);
    v.moe_w1_blocks    = blk(S::ExpertsW1, E * il * lat / 2u);
    v.moe_w1_scales    = blk(S::ExpertsW1Scale, E * il * lat / kNcMxfp4Block);
    v.moe_w2_blocks    = blk(S::ExpertsW2, E * lat * il / 2u);
    v.moe_w2_scales    = blk(S::ExpertsW2Scale, E * lat * il / kNcMxfp4Block);
    v.shared_w1        = blk(S::SharedW1, sl * dim * kBf16);
    v.shared_w2        = blk(S::SharedW2, dim * sl * kBf16);
    m.norm_e           = check(get_glob("mtp_norm_e.weight"), "mtp_norm_e.weight", dim * kBf16);
    m.norm_h           = check(get_glob("mtp_norm_h.weight"), "mtp_norm_h.weight", dim * kBf16);
    m.norm             = check(get_glob("mtp_norm.weight"), "mtp_norm.weight", dim * kBf16);
    m.lin[0]           = check(get_glob("mtp_linear.half0"), "mtp_linear (half 0)", dim * dim * kBf16);
    if (tp == 1u) m.lin[1] = check(get_glob("mtp_linear.half1"), "mtp_linear (half 1)", dim * dim * kBf16);
    if (!err.empty()) return fmt_err(err);
    *out = std::move(m);
    return Status::Ok();
}

// Exact-size view of a loaded tensor (shape x dtype size; the allocation may be rounded up).
DeviceView exact_view(const NemoChonkTensor* t) noexcept {
    if (t == nullptr || !t->valid()) return DeviceView{};
    uint64_t n = t->shape.empty() ? 0u : 1u;
    for (uint64_t d : t->shape) n *= d;
    const uint64_t bytes = n * safetensors_dtype_size(t->dtype);
    if (bytes == 0u || bytes > t->buf.size()) return t->view();   // let the size check report it
    return t->view().slice(0, bytes);
}

} // namespace

// =====================================================================================================================
// NemoChonkDims / names / config adapter
// =====================================================================================================================
std::string_view NcNames::rel_name(NemoChonkSlot s) noexcept {
    using S = NemoChonkSlot;
    switch (s) {
        case S::TokEmbeddings:         return kEmbed;
        case S::OutputWeight:          return kOutput;
        case S::NormWeight:            return kNorm;
        case S::WideResidualReadLogit: return kReadout;
        case S::AttNorm:               return "attention_norm.weight";
        case S::AttReadLogit:          return "attention_connection.reader.read_logit";
        case S::AttWriteLogit:         return "attention_connection.writer.write_logit";
        case S::AttRetentionLogit:     return "attention_connection.writer.discount.retention_logit";
        case S::GdpWq:                 return "attention.wq.weight";
        case S::GdpWk:                 return "attention.wk.weight";
        case S::GdpWv:                 return "attention.wv.weight";
        case S::GdpWoGate:             return "attention.wo_gate.weight";
        case S::GdpQConv1d:            return "attention.q_conv1d.weight";
        case S::GdpKConv1d:            return "attention.k_conv1d.weight";
        case S::GdpVConv1d:            return "attention.v_conv1d.weight";
        case S::GdpWDecay:             return "attention.w_decay.weight";
        case S::GdpWBeta:              return "attention.w_beta.weight";
        case S::GdpALog:               return "attention.decay.A_log";
        case S::GdpDtBias:             return "attention.decay.dt_bias";
        case S::GdpONorm:              return "attention.o_norm.weight";
        case S::GdpWo:                 return "attention.wo.weight";
        case S::DsaWq:                 return "attention.wq.weight";
        case S::DsaWk:                 return "attention.wk.weight";
        case S::DsaWv:                 return "attention.wv.weight";
        case S::DsaWo:                 return "attention.wo.weight";
        case S::FfnNorm:               return "ffn_norm.weight";
        case S::FfnReadLogit:          return "ffn_connection.reader.read_logit";
        case S::FfnWriteLogit:         return "ffn_connection.writer.write_logit";
        case S::FfnRetentionLogit:     return "ffn_connection.writer.discount.retention_logit";
        case S::DenseW1:               return "ffn.ffn.w1.weight";
        case S::DenseW2:               return "ffn.ffn.w2.weight";
        case S::DenseW3:               return "ffn.ffn.w3.weight";
        case S::MoeGate:               return "gate.weight";
        case S::MoeRouterBiases:       return "router_biases";
        case S::RoutedExpertDownProj:  return "routed_expert_down_proj.weight";
        case S::RoutedExpertNorm:      return "routed_expert_norm.weight";
        case S::RoutedExpertUpProj:    return "routed_expert_up_proj.weight";
        case S::ShortcutMoePreNorm:    return "shortcut_moe_pre_norm.weight";
        case S::ShortcutReadLogit:     return "shortcut_moe_reader.read_logit";
        case S::SharedW1:              return "shared_experts.w1.weight";
        case S::SharedW2:              return "shared_experts.w2.weight";
        case S::SharedW3:              return "shared_experts.w3.weight";
        case S::ExpertsW1:             return kExpertsW1;
        case S::ExpertsW1Scale:        return kExpertsW1Scale;
        case S::ExpertsW2:             return kExpertsW2;
        case S::ExpertsW2Scale:        return kExpertsW2Scale;
        case S::BlockExtra:
        case S::Mtp:
        case S::Count:                 return {};
    }
    return {};
}

Status dims_from_config(const NemoChonkConfig& c, NemoChonkDims* d) {
    if (d == nullptr) return bad("dims_from_config: null out");
    d->dim                   = c.dim;
    d->vocab_size            = c.vocab_size;
    d->hidden_dim            = c.hidden_dim;
    d->rms_eps               = float(c.rms_norm_eps);
    d->num_residuals         = c.num_residuals;
    d->max_forget            = float(c.wide_residual_max_forget);
    d->gdp_qk_heads          = c.gdp.n_qk_heads;
    d->gdp_v_heads           = c.gdp.n_v_heads;
    d->gdp_qk_head_dim       = c.gdp.qk_head_dim;
    d->gdp_v_head_dim        = c.gdp.v_head_dim;
    d->gdp_householder       = c.gdp.num_householder;
    d->gdp_conv_kernel       = c.gdp.conv_kernel_size;
    d->dsa_heads             = c.dsa.n_heads;
    d->dsa_kv_heads          = c.dsa.n_kv_heads;
    d->dsa_head_dim          = c.dsa.head_dim;
    d->index_heads           = c.dsa.index_n_heads;
    d->index_head_dim        = c.dsa.index_head_dim;
    d->index_topk            = c.dsa.index_topk;
    d->indexer_eps           = float(c.dsa.indexer_norm_eps);
    d->num_experts           = c.moe.num_experts;
    d->moe_topk              = c.moe.topk;
    d->routed_scale          = float(c.moe.routed_scale);
    d->expert_hidden_dim     = c.moe.expert_hidden_dim;
    d->expert_latent_dim     = c.moe.expert_latent_dim;
    d->shared_hidden_dim     = c.moe.expert_hidden_dim;   // overridden from the loaded shared_experts.w1 shape
    d->tanh_clamp            = float(c.squared_relu_tanh_clamp_scale > 0.0 ? c.squared_relu_tanh_clamp_scale
                                                                          : c.moe.activation_tanh_clamp_scale);
    d->router_bias_on_logits = c.moe.router_bias_space == "logits" || c.moe.router_bias_space == "logit";
    return NemoChonkDims::parse_pattern(c.hybrid_layer_pattern, &d->blocks);
}

Status NemoChonkDims::parse_pattern(std::string_view pattern, std::vector<NcBlock>* out) {
    if (out == nullptr) return bad("parse_pattern: null out");
    out->clear();
    uint32_t n_gdp = 0, n_dsa = 0, n_dense = 0, n_moe = 0;
    for (uint32_t i = 0; i < uint32_t(pattern.size()); ++i) {
        const char c = pattern[i];
        if (c == 'M' || c == '*') {
            NcBlock b;
            b.block_idx      = uint32_t(out->size());
            b.mixer_sublayer = i;
            b.mixer          = c == 'M' ? NcMixerKind::Gdp : NcMixerKind::Dsa;
            b.mixer_ordinal  = c == 'M' ? n_gdp++ : n_dsa++;
            out->push_back(b);
        } else if (c == '-' || c == 'E') {
            if (out->empty()) return bad("hybrid_layer_pattern: FFN sublayer before the first mixer");
            NcBlock& b = out->back();
            if (b.has_ffn()) return bad("hybrid_layer_pattern: two FFN sublayers in one block");
            b.ffn_sublayer = i;
            b.ffn          = c == '-' ? NcFfnKind::Dense : NcFfnKind::Moe;
            b.ffn_ordinal  = c == '-' ? n_dense++ : n_moe++;
        } else {
            return bad(std::string("hybrid_layer_pattern: unknown symbol '") + c + "'");
        }
    }
    if (out->empty()) return bad("hybrid_layer_pattern: no mixer sublayers");
    return Status::Ok();
}

uint32_t NemoChonkDims::num_gdp_layers() const noexcept {
    return uint32_t(std::count_if(blocks.begin(), blocks.end(), [](const NcBlock& b) { return b.mixer == NcMixerKind::Gdp; }));
}
uint32_t NemoChonkDims::num_dsa_layers() const noexcept {
    return uint32_t(std::count_if(blocks.begin(), blocks.end(), [](const NcBlock& b) { return b.mixer == NcMixerKind::Dsa; }));
}
uint32_t NemoChonkDims::num_moe_layers() const noexcept {
    return uint32_t(std::count_if(blocks.begin(), blocks.end(), [](const NcBlock& b) { return b.ffn == NcFfnKind::Moe; }));
}
uint32_t NemoChonkDims::num_dense_layers() const noexcept {
    return uint32_t(std::count_if(blocks.begin(), blocks.end(), [](const NcBlock& b) { return b.ffn == NcFfnKind::Dense; }));
}

Status NemoChonkDims::validate(uint32_t tp) const {
    if (tp != 1u && tp != 2u) return bad("tp must be 1 or 2");
    if (dim == 0u || vocab_size == 0u || blocks.empty()) return bad("dims: empty model");
    if (vocab_size % tp != 0u) return bad("vocab_size must divide by tp");
    if (num_residuals == 0u || num_residuals > 8u) return bad("num_residuals must be in [1, 8]");
    if (!(max_forget >= 0.0f && max_forget <= 1.0f)) return bad("wide residual max_forget must be in [0, 1]");
    if (!(rms_eps > 0.0f)) return bad("rms_norm_eps must be > 0");
    if (num_gdp_layers() > 0u) {
        if (gdp_qk_heads != gdp_v_heads) return bad("GDP: n_qk_heads must equal n_v_heads");
        if (gdp_qk_head_dim != kNcGdpDk || gdp_v_head_dim != kNcGdpDv) return bad("GDP: head dims must be 128 / 64");
        if (gdp_v_heads % tp != 0u) return bad("GDP: heads must divide by tp");
        if (gdp_householder == 0u || gdp_householder > 3u) return bad("GDP: num_householder must be in [1, 3]");
        if (gdp_conv_kernel != 4u) return bad("GDP: conv_kernel_size must be 4");
    }
    if (num_dsa_layers() > 0u) {
        if (dsa_heads % tp != 0u) return bad("DSA: q heads must divide by tp");
        if (dsa_kv_heads != 1u) return bad("DSA: MQA requires n_kv_heads == 1 (replicated)");
        if (dsa_head_dim != 128u && dsa_head_dim != 256u) return bad("DSA: head_dim must be 128 or 256");
        if (index_topk == 0u || index_heads == 0u || index_heads > kNcIdxMaxHeads) {
            return bad("DSA: indexer topk / heads invalid (heads in [1, 8])");
        }
        if (index_head_dim == 0u || index_head_dim % 8u != 0u || index_head_dim > kNcIdxMaxHeadDim) {
            return bad("DSA: indexer head_dim must be a multiple of 8 and <= 256");
        }
        if (!(indexer_eps > 0.0f)) return bad("DSA: indexer norm eps must be > 0");
    }
    if (num_dense_layers() > 0u && (hidden_dim == 0u || hidden_dim % tp != 0u)) {
        return bad("dense hidden_dim must be > 0 and divide by tp");
    }
    if ((num_dense_layers() > 0u || num_moe_layers() > 0u) && !(tanh_clamp > 0.0f)) {
        return bad("squared_relu_tanh_clamp_scale must be > 0");
    }
    if (num_moe_layers() > 0u) {
        if (num_experts == 0u || num_experts > kNcRouterMaxExperts) return bad("MoE: num_experts must be in [1, 512]");
        if (moe_topk == 0u || moe_topk > std::min(num_experts, kNcRouterMaxTopk)) return bad("MoE: invalid topk");
        if (expert_hidden_dim % (tp * kNcMxfp4Block) != 0u) return bad("MoE: expert_hidden_dim / tp must be % 32");
        if (expert_hidden_local(tp) == 0u || expert_hidden_local(tp) > kNcMoeMaxDim) {
            return bad("MoE: expert_hidden_dim / tp must be in [32, 4096]");
        }
        if (expert_latent_dim == 0u || expert_latent_dim % kNcMxfp4Block != 0u || expert_latent_dim > kNcMoeMaxDim) {
            return bad("MoE: expert_latent_dim must be a multiple of 32 and <= 4096");
        }
        if (shared_hidden_dim == 0u || shared_hidden_dim % tp != 0u) return bad("MoE: shared_hidden_dim must divide by tp");
    }
    return Status::Ok();
}

// =====================================================================================================================
// View binding (public entry points)
// =====================================================================================================================
Status bind_rank_views(const NemoChonkDims& dims, uint32_t tp, const NcTensorLookup& lookup,
                       const NcPackWqkvFn& pack_wqkv, NemoChonkRankViews* out) {
    if (!lookup) return bad("bind_rank_views: null lookup");
    NC_TRY(dims.validate(tp));
    auto name = [&dims](int32_t b, NemoChonkSlot s, std::string_view rel) -> std::string {
        if (b < 0) return std::string(NcNames::rel_name(s));
        const NcBlock& blk = dims.blocks[size_t(b)];
        if (s == NemoChonkSlot::BlockExtra) return NcNames::layer(blk.mixer_sublayer, rel);
        const uint32_t sub = is_ffn_side_slot(s) ? blk.ffn_key_sublayer() : blk.mixer_sublayer;
        return NcNames::layer(sub, NcNames::rel_name(s));
    };
    NcBindSource src;
    src.name       = name;
    src.get        = [&](int32_t b, NemoChonkSlot s, std::string_view rel) { return lookup(name(b, s, rel)); };
    src.fused_wqkv = [&](int32_t b) {
        return lookup(NcNames::layer(dims.blocks[size_t(b)].mixer_sublayer, NcNames::kGdpWqkv));
    };
    NC_TRY(bind_core(dims, tp, src, &pack_wqkv, out));
    // Optional MTP module (names: mtp_norm_{e,h}.weight, mtp_norm.weight, synthetic mtp_linear.half{0,1} TP-local
    // column halves, mtp_layers.0.<trunk block names incl. packed experts.w{1,2}.{blocks,scales}>).
    if (lookup("mtp_norm_e.weight").valid()) {
        auto get_blk = [&](NemoChonkSlot s, std::string_view rel) {
            return lookup("mtp_layers.0." + std::string(s == NemoChonkSlot::BlockExtra ? rel : NcNames::rel_name(s)));
        };
        auto get_glob = [&](std::string_view n) { return lookup(std::string(n)); };
        NC_TRY(bind_mtp_core(dims, tp, get_blk, get_glob, &out->mtp));
    }
    return Status::Ok();
}

Status bind_rank_views_from_weights(const NemoChonkDims& dims, const NemoChonkDeviceWeights& w,
                                    NemoChonkRankViews* out) {
    if (out == nullptr) return bad("bind_rank_views_from_weights: null out");
    const uint32_t tp = w.tp;
    NC_TRY(dims.validate(tp));
    if (w.blocks.size() != dims.blocks.size()) return fmt_err("weights: block count differs from the pattern");
    for (const NcBlock& b : dims.blocks) {
        const NemoChonkBlockSpec& sp = w.blocks[b.block_idx].spec;
        if (sp.mixer_sublayer != b.mixer_sublayer || sp.is_dsa != (b.mixer == NcMixerKind::Dsa) ||
            sp.is_moe != (b.ffn == NcFfnKind::Moe) || sp.is_dense != (b.ffn == NcFfnKind::Dense)) {
            return fmt_err("weights: block " + std::to_string(b.block_idx) + " spec differs from the pattern");
        }
    }
    // `slot()` / `global_slot()` are non-const accessors returning member pointers; the weights are only read here.
    auto& mw = const_cast<NemoChonkDeviceWeights&>(w);
    NcBindSource src;
    src.get = [&mw](int32_t b, NemoChonkSlot s, std::string_view rel) -> DeviceView {
        if (b < 0) return exact_view(mw.global_slot(s));
        NemoChonkBlockWeights& bw = mw.blocks[size_t(b)];
        return exact_view(s == NemoChonkSlot::BlockExtra ? bw.find_extra(rel) : bw.slot(s));
    };
    src.name = [&dims](int32_t b, NemoChonkSlot s, std::string_view rel) -> std::string {
        if (b < 0) return std::string(nemochonk_slot_name(s));
        const NcBlock& blk = dims.blocks[size_t(b)];
        if (s == NemoChonkSlot::BlockExtra) return NcNames::layer(blk.mixer_sublayer, rel);
        return "block " + std::to_string(b) + " (layers." + std::to_string(blk.mixer_sublayer) + ") " +
               std::string(nemochonk_slot_name(s));
    };
    const bool use_host_embed = static_cast<bool>(w.host_tok_embeddings);
    if (use_host_embed) {
        const uint64_t expect = uint64_t(dims.vocab_size) * dims.dim;
        if (w.host_tok_embeddings->size() != expect) {
            return fmt_err("weights: host_tok_embeddings element count mismatch");
        }
    }
    NemoChonkRankViews rv;
    NC_TRY(bind_core(dims, tp, src, nullptr, &rv, use_host_embed));
    rv.host_embed  = w.host_tok_embeddings;
    rv.vocab_begin = w.v_begin;
    rv.vocab_end   = w.v_end;
    *out = std::move(rv);
    return Status::Ok();
}

bool nc_adaptive_mtp_enabled() noexcept { return !env_flag("MAGNETO_NO_NC_ADAPTIVE_MTP", false); }
bool nc_w8_embed_host_chain_enabled() noexcept { return !env_flag("MAGNETO_NO_NC_W8_EMBED_HOST_CHAIN", false); }
bool nc_w9_p2p_mixmoe_enabled() noexcept { return !env_flag("MAGNETO_NO_NC_W9_P2P_MIXMOE", false); }
bool nc_w9_mtp_p2p3_enabled() noexcept { return !env_flag("MAGNETO_NO_NC_W9_MTP_P2P3", false); }
bool nc_w9_sparse_ffn_enabled() noexcept {
    if (env_flag("MAGNETO_NO_NC_W9_SPARSE_FFN", false)) return false;
    return env_flag("MAGNETO_NC_W9_SPARSE_FFN", false);
}
bool nc_w9_morph_spec_enabled() noexcept { return !env_flag("MAGNETO_NO_NC_W9_MORPH_SPEC", false); }
bool nc_w10_chunk4k_enabled() noexcept { return !env_flag("MAGNETO_NO_NC_W10_CHUNK4K", false); }

NemoChonkGraphOptions NemoChonkGraphOptions::from_engine(const EngineConfig& e) {
    NemoChonkGraphOptions o;
    o.tp               = e.tp_size == 2u ? 2u : 1u;
    o.device_ids[0]    = e.device_id;
    o.device_ids[1]    = e.tp_peer_device_id >= 0 ? e.tp_peer_device_id : e.device_id + 1;
    o.max_slots        = std::clamp<uint32_t>(e.max_num_seqs, 1u, kNcMaxBatchSeqs);
    o.max_model_len    = e.max_model_len;
    // [NC-W10] With Stage-1 E4M3 `inter` + disjoint scratch slab, a 4096-row prefill chunk fits in the existing
    // 768 MiB arena / 224 MiB MoE workspace (zero KV page loss, 1 expert-weight sweep per 4K instead of 2).
    // Promote the engine's default 2048 chunk to 4096 unless rolled back (MAGNETO_NO_NC_W10_CHUNK4K=1 /
    // MAGNETO_NO_NC_W10_MOE_E4M3_INTER=1) or strict_rows_exact is set; explicit non-2048 --prefill-chunk is honored.
    const bool promote_4k = e.prefill_chunk == 2048u && !e.strict_rows_exact && nc_w10_chunk4k_enabled() &&
                            nc_w10_moe_e4m3_inter_enabled();
    o.max_tokens       = promote_4k ? 4096u : std::max<uint32_t>(16u, e.prefill_chunk);
    // [R1] Leave room for a <= 128-row prompt tail on top of a 4096-row chunk, so a templated 4K prompt needs one trunk
    // pass. Only when the grown chunk still is ONE MoE pass inside the unchanged MoE workspace.
    if (o.max_tokens == kNcR1TailBaseRows && !e.strict_rows_exact && nc_w10_moe_e4m3_inter_enabled() &&
        nc_r1_tail_absorb_enabled()) {
        const NemoChonkDims D;   // released geometry
        o.prefill_base_tokens = o.max_tokens;
        o.max_tokens += nc_r1_tail_absorb_rows(o.max_tokens, o.moe_workspace_bytes, [&](uint32_t rows) {
            return mxfp4_moe_grouped_fp8_e4m3_workspace_bytes(rows, D.moe_topk, D.expert_hidden_local(o.tp),
                                                              D.expert_latent_dim, D.num_experts);
        });
    }
    o.logits_rows      = std::max<uint32_t>(64u, o.max_slots);
    o.page_tokens      = e.kv_page_tokens ? e.kv_page_tokens : 256u;
    o.kv_budget_bytes  = uint64_t(e.kv_budget_mb) << 20;
    o.enable_snapshots = e.enable_ring_snapshots;
    o.scratch_records  = 0u;   // the engine never checkpoints / rolls back (no speculative decoding yet)
    o.use_hip_graphs   = e.use_hip_graphs;                        // --no-hip-graphs
    o.trunk_fp8        = !env_flag("MAGNETO_NC_TRUNK_BF16", false); // tier fp8+mxfp4 (default) vs bf16+mxfp4
    o.lm_head_fp8      = env_flag("MAGNETO_NC_LM_HEAD_FP8", true);
    // strict rows-exact: keep every MoE row on the T-invariant SIMT path (grouped WMMA rows differ in FP32 rounding).
    o.strict_rows_exact = e.strict_rows_exact;
    if (e.strict_rows_exact) o.moe_grouped_min_tokens = 0u;
    o.kv_fp8 = e.kv_fp8;   // --kv-dtype fp8
    // --spec mtp: built-in MTP, K = --spec-k chained drafts (1..3, default 3).
    if (e.spec.mode == SpecMode::Mtp) {
        o.mtp_depth = std::clamp<uint32_t>(e.spec.max_draft_k == 0u ? kNcMtpMaxDepth : e.spec.max_draft_k, 1u,
                                           kNcMtpMaxDepth);
    }
    o.embed_host = env_flag("MAGNETO_NC_EMBED_HOST", false);
    return o;
}

// =====================================================================================================================
// TP = 2 paired HipGraph launch: rank 1's hipGraphLaunch is submitted by a persistent per-graph worker thread
// CONCURRENTLY with rank 0's on the caller (the qwen4 [P21-W4] pattern, private copy: nemochonk never links qwen4).
// A ~40-block paired-AllReduce graph spends ~100+ us of host time in hipGraphLaunch; serial submission would start
// GPU 1 that much later and park GPU 0 inside its first AllReduce. Jobs are synchronous (the caller returns after BOTH
// launches returned on the host), capture is never parallelized, the worker is owned by the graph's Impl (no
// process-global state) and joined in its destructor. Pre-woken at the top of an eligible forward so the futex wake-up
// overlaps host staging.
// =====================================================================================================================
namespace {

inline void nc_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

class NcTp2Launcher {
public:
    using JobFn = Status (*)(void* ctx);

    NcTp2Launcher() = default;
    ~NcTp2Launcher() { stop(); }
    NcTp2Launcher(const NcTp2Launcher&)            = delete;
    NcTp2Launcher& operator=(const NcTp2Launcher&) = delete;

    bool start() noexcept {
        try {
            th_ = std::thread([this]() { loop(); });
            return true;
        } catch (...) {
            return false;
        }
    }

    void stop() noexcept {
        if (!th_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_relaxed);
        }
        cv_.notify_all();
        th_.join();
    }

    void prewake() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++wake_;
        }
        cv_.notify_one();
    }

    // fn1(ctx1) on the worker and fn0(ctx0) on the calling thread, concurrently; returns after both returned.
    void run_pair(JobFn fn0, void* ctx0, JobFn fn1, void* ctx1, Status* st0, Status* st1) noexcept {
        uint64_t seq = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_  = fn1;
            ctx_ = ctx1;
            seq  = posted_.load(std::memory_order_relaxed) + 1u;
            posted_.store(seq, std::memory_order_release);
        }
        cv_.notify_one();
        *st0 = run_job(fn0, ctx0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(200);
        while (done_.load(std::memory_order_acquire) < seq && std::chrono::steady_clock::now() < deadline) {
            for (int i = 0; i < 32; ++i) nc_cpu_relax();
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return done_.load(std::memory_order_relaxed) >= seq; });
        *st1 = result_;
    }

private:
    static Status run_job(JobFn fn, void* ctx) noexcept {
        if (fn == nullptr) return Status::Ok();
        try {
            return fn(ctx);
        } catch (...) {
            return Status::Err(ErrorCode::BackendError, "nemochonk_graph: TP=2 launcher job threw");
        }
    }

    void loop() noexcept {
        uint64_t seen = 0u, seen_wake = 0u;
        auto     spin_until = std::chrono::steady_clock::now();
        for (;;) {
            while (posted_.load(std::memory_order_acquire) == seen && !stop_.load(std::memory_order_relaxed) &&
                   std::chrono::steady_clock::now() < spin_until) {
                for (int i = 0; i < 64; ++i) nc_cpu_relax();
            }
            JobFn    fn  = nullptr;
            void*    ctx = nullptr;
            uint64_t job = 0u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_relaxed) || posted_.load(std::memory_order_relaxed) != seen ||
                           wake_ != seen_wake;
                });
                if (posted_.load(std::memory_order_relaxed) == seen) {
                    if (stop_.load(std::memory_order_relaxed)) return;
                    seen_wake  = wake_;
                    spin_until = std::chrono::steady_clock::now() + std::chrono::microseconds(2000);
                    continue;
                }
                job = posted_.load(std::memory_order_relaxed);
                fn  = fn_;
                ctx = ctx_;
            }
            Status st = run_job(fn, ctx);
            {
                std::lock_guard<std::mutex> lk(mu_);
                result_ = std::move(st);
                fn_     = nullptr;
                ctx_    = nullptr;
                done_.store(job, std::memory_order_release);
            }
            cv_done_.notify_one();
            seen       = job;
            spin_until = std::chrono::steady_clock::now() + std::chrono::microseconds(100);
        }
    }

    std::thread             th_;
    std::mutex              mu_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    std::atomic<uint64_t>   posted_{0u};
    std::atomic<uint64_t>   done_{0u};
    std::atomic<bool>       stop_{false};
    uint64_t                wake_   = 0u;
    JobFn                   fn_     = nullptr;
    void*                   ctx_    = nullptr;
    Status                  result_ = Status::Ok();
};

struct NcLaunchJob {
    HipDevice*          dev  = nullptr;
    HipStream*          st   = nullptr;
    const HipGraphExec* exec = nullptr;
};

Status nc_launch_job(void* p) {
    const auto* j = static_cast<const NcLaunchJob*>(p);
    if (Status s = j->dev->set_current(); !s.ok()) return s;
    return j->st->launch_graph(*j->exec);
}

// A projection: BF16 weight view and/or its FP8 overlay (FP8 wins when valid).
struct NcLinW {
    DeviceView  w;
    NcQuantView q;
};

NcGemvSeg nc_seg(const NcLinW& l, const DeviceView& out, uint32_t n, uint32_t ldc = 0u, bool f32 = false) {
    NcGemvSeg s;
    if (l.q.valid()) {
        s.w     = l.q.q;
        s.scale = l.q.scale;
        s.fp8   = true;
    } else {
        s.w = l.w;
    }
    s.out     = out;
    s.n       = n;
    s.ldc     = ldc;
    s.out_f32 = f32;
    return s;
}

// Max rows of a captured (decode / verify) step: 64 sequences x R <= 4.
constexpr uint32_t kNcGraphMaxRows = kNcMaxBatchSeqs * kNcExactMaxRows;

} // namespace

// =====================================================================================================================
// Workspace / Impl
// =====================================================================================================================
struct NemoChonkGraph::Workspace {
    std::unique_ptr<DeviceArena> arena;
    DeviceView blob;                                                  // I32 step descriptor (fixed address)
    DeviceView x_embed, streams, xn, sc, xf, mix_out, ffn_out, shared_out, routed;
    DeviceView mixmoe;                                                // [mp * latent | mp * dim] (mix_out = tail)
    DeviceView qkv, qkvg, gq, gk, gv, gate, dec, beta, db, o, y;      // GDP
    DeviceView dq, dk, dv, qi_in, qi, ki_raw, ki, wi, topk_pos, scores, attn_o;   // DSA
    DeviceView dsa_cat;   // [C2R1] concat projection scratch: aliases [topk_pos .. attn_o] (written only afterwards)
    DeviceView ffn_h, ffn_a;                                          // dense FFN hidden
    DeviceView shared_h, shared_a;                                    // MoE shared-expert hidden (may alias ffn_h/ffn_a)
    DeviceView scratch_slab;                                          // [NC-W10] disjoint phase-shared scratch backing
    DeviceView mtp_stash;      // [R1 lazy MTP] [max_slots * kNcR1MtpStashRows, dim] BF16 saved trunk hidden rows
    DeviceView router_logits, topk_ids, topk_w, z, moe_ws, moe_yn;                 // MoE (moe_y: Impl::moe_y_at)
    DeviceView xr, lg_in, logits;                                     // head
    DeviceView wdq;                                                   // FP8 -> BF16 dequant scratch (M > 16 GEMMs)
    // MTP (mtp_on): trunk hidden rows normed by mtp_norm_h (every trunk forward), gathered MTP h input, en, x0, h1,
    // h2, the TP = 1 second mtp_linear partial, and the next-depth normed h.
    DeviceView mtp_hn, mtp_hin, mtp_en, mtp_x0, mtp_h1, mtp_h2, mtp_p, mtp_hnext;
    DeviceView am;                                                    // device argmax: I32 ids [rows_capp] | F32 vals
    // [NC-W4] trunk W8A8 prefill (trunk_fp8_w4 / trunk_fp8_w5): per-row E4M3FN activations U8 [mp, max_k] + F32 scales [mp].
    DeviceView x_fp8, x_scale;
    // [NC-W5] scratch views (aliased onto moe_ws whenever moe_ws is large enough so mp stays 2048).
    DeviceView   gdp_wy_ws;
    DeviceView   mqa_splitk_ws;
    DeviceView   moe_dedup_ws;
    DeviceView   hs_scratch;
    DeviceBuffer hs_table;   // persistent 2-bit FP8 HeadScreen table (~98.5 MiB/rank when enabled)
    // [nc-w4-mtp-chain] device drafts I32 [kNcMtpMaxDepth * max_seqs] (column-major, one D2H per chain).
    DeviceView chain_out;
    // [NC-W6 Research] Early-Reject lm_head scratch (256 B: 64 B summary [0..64) + U32 active_rows [64..68)).
    DeviceView er_ws;
    PinnedBuffer chain_host;                                          // D2H chain drafts
    PinnedBuffer stage;                                               // H2D step blob
    PinnedBuffer embed_stage;                                         // H2D host-gathered embeddings (embed_host only)
    DeviceView   host_embed_dev;                                      // zero-copy mapped [V, dim] BF16 host table (embed_host chain)
    PinnedBuffer logits_host;                                         // D2H logits shard [rows_cap, V_local] F32
    PinnedBuffer am_host;                                             // D2H argmax rows (ids | vals)
    k_p2p::P2PAllReduceState ar;
};

// One paired (per-rank) HipGraph of a pure decode step shape.
struct NcPairedGraph {
    std::array<std::unique_ptr<HipGraphExec>, kNcMaxTpRanks> g{};
    uint32_t seen     = 0;      // eager executions so far (warm-up)
    bool     disabled = false;  // capture failed: this key stays eager
};

struct NemoChonkGraph::Impl {
    explicit Impl(NemoChonkGraph& graph) : g(graph) {}

    NemoChonkGraph&        g;
    std::vector<Workspace> ws;
    uint32_t mp        = 0;   // padded max rows of every activation buffer
    uint32_t rows_cap  = 0;   // logits rows capacity (unpadded)
    uint32_t rows_capp = 0;   // padded
    uint32_t max_seqs  = 0;
    uint32_t moe_rows     = 0;   // rows per MoE launch (E4M3-inter when enabled, else F32-inter)
    uint32_t moe_rows_f32 = 0;   // rows per SIMT / F32-inter MoE launch (fits in moe_ws)
    uint64_t score_bytes  = 0;   // indexer scratch bytes (>= max_model_len * 4)
    uint32_t off_tok = 0, off_pos = 0, off_slot = 0, off_seq = 0, off_tso = 0, off_cu = 0, off_sslot = 0, off_sin = 0;
    uint32_t off_seeds = 0;   // [NC-W6 Research] 64-entry Early-Reject seed vocab IDs inside step blob
    uint32_t blob_ints = 0;   // trunk / catch-up descriptor region (what forward / mtp_forward upload)
    // [nc-w4-mtp-chain] (mtp_on) regions after blob_ints: the S-row chained-step descriptor, the catch-up h-row gather
    // codes [mp] and the catch-up last-row codes [max_seqs]; blob_ints_all = the whole blob (one chain H2D).
    NcBlobOffs chain_off;
    uint32_t   off_hcodes = 0, off_lcodes = 0, blob_ints_all = 0;
    uint32_t   off_cpos = 0;   // [R1] positions of a KV-only step's draft rows [max_seqs]
    std::vector<int32_t>    blob_host;
    std::vector<NcLogitRow> rows;
    std::vector<uint32_t>   row_tok;
    uint32_t num_rows    = 0;
    uint32_t last_tokens = 0;
    uint64_t steps       = 0;
    uint64_t tokens      = 0;
    uint64_t ar_calls    = 0;
    uint64_t prepinned   = 0;
    uint64_t ws_bytes    = 0;
    bool     poisoned    = false;   // TP = 2 step failed mid-protocol (see forward)

    // Phase 2 Wave 1 state.
    bool     gemv_on             = true;
    bool     embed_host          = false; // host-RAM tok_embeddings (gather + async H2D into x_embed)
    bool     embed_host_chain_on = true;  // latched at init: !MAGNETO_NO_NC_W8_EMBED_HOST_CHAIN
    std::vector<HostMappedRegistration> host_embed_regs; // RAII hipHostRegister guards for zero-copy MTP chain reads
    bool     fuse_mix_moe        = false; // TP = 2 MoE blocks: one P2P AllReduce over [moe_y | mix_out]
    bool     exact        = false;  // current step is rows-exact (see nc_r2_seq_exact)
    // Per-sequence token counts for the current forward/mtp_forward step (empty or size 1 => single-seq).
    std::vector<uint32_t> cur_seq_lens;
    // MTP
    bool     mtp_on            = false;
    uint32_t mtp_layer         = 0;      // DSA cache layer index of the MTP layer (== trunk DSA layer count)
    bool     mtp_swap_eh       = false;  // MAGNETO_NC_MTP_SWAP_EH: concat order [h | e] instead of [e | h]
    bool     mtp_post_norm_h   = true;   // MAGNETO_NC_MTP_POST_NORM_H (default 1): h = post-final-norm hidden
    bool     mtp_moe_post_attn = false;  // MAGNETO_NC_MTP_MOE_POST_ATTN: shortcut MoE reads h1 instead of x0
    std::vector<uint32_t> mtp_prev_last;  // previous mtp_forward: row of each sequence's last token
    std::vector<int32_t>  mtp_blob;       // host MTP step descriptor
    uint64_t mtp_steps = 0, mtp_rows = 0, exact_steps = 0, mtp_graph_steps = 0, mtp_eager_ineligible = 0;
    bool     graphs_on       = false;
    bool     ragged_graph_on = true;   // Wave 12 default ON; opt-out MAGNETO_NO_NC_W12_RAGGED_GRAPH=1
    bool     dev_argmax      = true;
    bool     moe_grouped     = false;  // geometry supported AND enabled
    uint32_t moe_min_t       = 0;
    uint32_t warmup          = 1;
    uint64_t wdq_bytes       = 0;      // largest FP8-overlaid trunk weight as BF16 (dequant scratch)
    bool     logits_on_host  = false;  // logits_host holds the last forward's rows
    bool     am_on_host      = false;  // am_host holds the last forward's per-rank argmax rows
    uint64_t graph_hits = 0, graph_misses = 0, graph_captures = 0, graph_capture_failures = 0, eager_ineligible = 0;
    uint64_t greedy_dev_steps = 0, moe_grouped_launches = 0;
    // Bounded LRU caches (<= 64 entries each) for uniform + ragged trunk, MTP forward, and MTP chain HipGraphs.
    NcBoundedGraphCache<NcTrunkGraphKey, NcPairedGraph, NcTrunkGraphKeyHash>       trunk_graphs{kNcW12MaxGraphCacheEntries};
    NcBoundedGraphCache<NcMtpGraphKey, NcPairedGraph, NcMtpGraphKeyHash>           mtp_graphs{kNcW12MaxGraphCacheEntries};
    std::unique_ptr<NcTp2Launcher>                                                 launcher;   // TP = 2 + HipGraphs
    NcBoundedGraphCache<NcMtpChainGraphKey, NcPairedGraph, NcMtpChainGraphKeyHash> chain_graphs{kNcW12MaxGraphCacheEntries};

    // ---- Phase 2 Wave 4 knobs (env, read ONCE at create(); default on) ----
    bool p2p_wide_w4  = true;   // MAGNETO_NC_P2P_WIDE_W4: TP = 2 decode AllReduce + wide write fused (1wg channel)
    bool p2p_bulk_w4  = true;   // MAGNETO_NC_P2P_BULK_W4: TP = 2 eager prefill AllReduces on the copy-engine bulk channel
    bool gdp_wmma_w4  = false;  // MAGNETO_NC_GDP_WMMA_W4 (opt-in): GDP chunked WY WMMA (pruned from default: rank-3 regression + tp=1 test_graph sensitivity)
    bool mqa_wmma_w4  = true;   // MAGNETO_NC_MQA_WMMA_W4: DSA MQA prefill on BF16 WMMA
    bool moe_fp8_w4   = true;   // MAGNETO_NC_MOE_FP8_W4: grouped MoE prefill on FP8 WMMA
    bool trunk_fp8_w4 = false;  // MAGNETO_NC_TRUNK_FP8_W4 (opt-in): W8A8 hipBLASLt GEMMs (pruned: ROCm 10.2 gfx1201 non-determinism/hangs + 2048->1984 chunk shrink)
    // ---- Phase 2 Wave 5 knobs (read ONCE at create(); default on) ----
    bool gdp_wmma_w5       = true;  // MAGNETO_NC_GDP_WMMA_W5: 2-pass parallel chunked WY GDP BF16-WMMA prefill
    bool trunk_fp8_w5      = true;  // MAGNETO_NC_TRUNK_FP8_W5: deterministic native FP8xFP8 WMMA trunk prefill
    bool mqa_splitk_w5     = true;  // MAGNETO_NC_MQA_SPLITK_W5: Split-K DSA decode MQA (T <= 16)
    bool moe_dedup_w5      = true;  // MAGNETO_NC_MOE_DEDUP_W5: small-M (2 <= T <= 32) expert-dedup MXFP4 decode MoE
    bool head_screen_w5    = false; // MAGNETO_NC_HEAD_SCREEN_W5 (opt-in): rigorous 2-bit/FP8 lm_head HeadScreen (M <= 4)
    // ---- Phase 2 Wave 6 knobs (read ONCE at create()) ----
    bool trunk_fp8_w6      = true;  // MAGNETO_NC_TRUNK_FP8_W6: 24 KiB XOR-swizzled LDS + 4x4 super-tile FP8 WMMA trunk
    bool head_screen_4b_w6 = false; // MAGNETO_NC_HEAD_SCREEN_4B_W6 (opt-in): rigorous 4-bit (INT4 g128) FP8 HeadScreen (pruned: 16-23% real overflow -> -5.3%/-12.8% decode)
    bool hs4_stats         = false; // MAGNETO_NC_HEAD_SCREEN_4B_STATS=1: log rank-0 overflow/candidate counts
    // ---- Phase 2 Wave 9 knobs (latched ONCE at create(); MAGNETO_NO_NC_W9_*=1 rolls back individually) ----
    bool p2p_mixmoe_w9     = true;  // !MAGNETO_NO_NC_W9_P2P_MIXMOE: fused 1-WG P2P [mix_out|moe_y] + wide write + norms
    bool mtp_p2p3_w9       = true;  // !MAGNETO_NO_NC_W9_MTP_P2P3: collapse mtp_body 4 -> 3 P2P AllReduces
    bool sparse_ffn_w9     = true;  // !MAGNETO_NO_NC_W9_SPARSE_FFN: fused clamped_relu2 + activation-sparse W2 GEMV
    // ---- Phase 2 Wave 10 prefill roofline knobs (latched ONCE at create(); MAGNETO_NO_NC_W10_*=1 rolls back) ----
    bool moe_e4m3_inter_w10 = true; // !MAGNETO_NO_NC_W10_MOE_E4M3_INTER: Stage-1 E4M3 + per-32 scale `inter` (4K in 224 MiB)
    bool idx_wmma_w10       = true; // !MAGNETO_NO_NC_W10_IDX_WMMA: BF16 WMMA DSA indexer scoring (T >= 64)
    bool wide_fp8_w10       = true; // !MAGNETO_NO_NC_W10_WIDE_FP8: fused k_nc_wide_fused + FP8 row quantization
    // ---- Round 2 (latched ONCE at create(); MAGNETO_NO_NC_R2_*=1 rolls back) ----
    bool mtp_kv_graph_r2 = true;    // !MAGNETO_NO_NC_R2_CAL_GATE: KV-only MTP catch-ups of T <= 16 rows run as HipGraphs
    bool pf_overlap_r2   = true;    // !MAGNETO_NO_NC_R2_PF_OVERLAP: prefill MoE AllReduces on the auxiliary stream
    // ---- Round 3 (latched ONCE at create(); MAGNETO_NO_NC_R3_*=1 rolls back) ----
    bool dsa_concat_c2r1  = true;   // !MAGNETO_NO_NC_C2R1_DSA_CONCAT: [wq|wk|wv|idx_wk] FP8 concat
    bool gdp_concat_r3    = true;   // !MAGNETO_NO_NC_R3_GDP_CONCAT: [wq|wk|wv|wo_gate] FP8 + [w_decay|w_beta] BF16 concat
    bool shared_ar_ovl_r3 = true;   // !MAGNETO_NO_NC_R3_SHARED_AR_OVL: overlap MoE shared_out AR on aux_stream
    struct PfOverlapEvents {
        std::unique_ptr<HipEvent> mix_in, mix_out, y_in, y_out, sh_in, sh_out;  // partial ready (main) / reduced (aux)
    };
    std::array<PfOverlapEvents, kNcMaxTpRanks> pf_ev{};           // empty unless init_overlap() succeeded on both ranks
    uint64_t pf_overlap_blocks = 0;
    bool     profile_env       = false;   // MAGNETO_NC_PROFILE=1
    bool     prof_on           = false;   // the current forward is a profiled prefill
    NcPfPhase prof_cur         = NcPfPhase::Other;
    std::chrono::steady_clock::time_point prof_t{};
    NcPrefillProfile prof;

    // Charges the time since the last boundary to the current phase and enters `next`. Returns the phase it left.
    NcPfPhase prof_phase(NcPfPhase next) {
        const NcPfPhase prev = prof_cur;
        if (!prof_on) return prev;
        (void)each([&](uint32_t r) { return stream(r).synchronize(); });   // an error resurfaces at the step's own sync
        const auto now = std::chrono::steady_clock::now();
        prof.add(prev, std::chrono::duration<double, std::milli>(now - prof_t).count());
        prof_t   = now;
        prof_cur = next;
        return prev;
    }

    // One MTP prefill catch-up (its P2P included), timed from `t0` to now; the streams are drained.
    void profile_mtp(const char* what, uint32_t T, std::chrono::steady_clock::time_point t0) const {
        if (!profile_env || small(T)) return;
        NcPrefillProfile p;
        p.add(NcPfPhase::Mtp, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        std::fprintf(stderr, "%s\n", p.format(what, T).c_str());
    }

    uint64_t hs4_stat_steps = 0, hs4_stat_rows = 0, hs4_stat_ovf = 0, hs4_stat_cands = 0;
    bool hs_active_step    = false; // current forward() step uses HeadScreen inside run_body (writes am, skips logits)
    bool hs_used_last      = false; // last forward() deferred full w.logits via HeadScreen / Early-Reject
    bool er_active_step    = false; // current forward() step uses Speculative Prefix Early-Rejection lm_head
    uint64_t er_steps      = 0;
    std::vector<std::vector<int32_t>>                   slot_recent;
    std::vector<std::array<int32_t, kNcVerifyMaxRows>>  slot_verify_toks;
    std::vector<uint8_t>                                slot_verify_len;

    void append_slot_recent(uint32_t slot, std::span<const int32_t> toks) {
        if (slot >= slot_recent.size() || toks.empty()) return;
        std::vector<int32_t>& r = slot_recent[slot];
        if (toks.size() >= kNcEarlyRejectMaxSeeds) {
            r.assign(toks.end() - std::ptrdiff_t(kNcEarlyRejectMaxSeeds), toks.end());
            return;
        }
        const size_t keep = std::min<size_t>(r.size(), kNcEarlyRejectMaxSeeds - toks.size());
        if (keep < r.size()) r.erase(r.begin(), r.end() - std::ptrdiff_t(keep));
        r.insert(r.end(), toks.begin(), toks.end());
    }
    uint32_t fp8_max_k = 0;     // x_fp8 row capacity (max K over FP8 overlays, multiple of 16; 0 = no W8A8 scratch)
    uint64_t trunk_fp8_gemms = 0;
    // Per-rank "x_fp8 / x_scale hold quantize(x[0 .. M), K)" key, only trusted by an mm() call that passes reuse_x
    // (every reuse_x = false call clears it first): see mm().
    struct Fp8XKey {
        const void* ptr = nullptr;
        uint32_t    M = 0, K = 0;
    };
    std::array<Fp8XKey, kNcMaxTpRanks> fp8x{};

    uint32_t tp() const noexcept { return g.opts_.tp; }
    HipStream& stream(uint32_t r) const noexcept { return g.devices_[r]->compute_stream(); }
    HipStream& aux_stream(uint32_t r) const noexcept { return g.devices_[r]->transfer_stream(); }   // idle after loading
    const NemoChonkDims& d() const noexcept { return g.dims_; }

    // hipBLASLt M bucketing: exact for decode-sized M, 64-row buckets above (every bucket is pre-pinned).
    uint32_t gemm_rows(uint32_t T) const noexcept {
        if (T <= 16u) return T;
        return std::min<uint32_t>(mp, (T + 63u) / 64u * 64u);
    }

    // GEMV (instead of hipBLASLt) for decode-sized steps, and for EVERY row count on rows-exact steps (16-row passes).
    bool small(uint32_t T) const noexcept { return gemv_on && (T <= kNcGemvMaxRows || exact); }

    // launch_nc_gemv over T rows in 16-row passes (rows m0 .. m0 + 15 of x / every per-segment x and output): the
    // per-row arithmetic of the GEMV never depends on M, so any T is row-invariant.
    Status gemv(HipStream& s, const DeviceView& x, uint32_t T, uint32_t K, const NcGemvSeg* segs, uint32_t n) {
        if (T <= kNcGemvMaxRows) return launch_nc_gemv(s, x, T, K, segs, n);
        std::array<NcGemvSeg, kNcGemvMaxSegs> c{};
        for (uint32_t m0 = 0; m0 < T; m0 += kNcGemvMaxRows) {
            const uint32_t m = std::min<uint32_t>(kNcGemvMaxRows, T - m0);
            for (uint32_t i = 0; i < n; ++i) {
                c[i]                = segs[i];
                const uint64_t ks   = segs[i].k != 0u ? segs[i].k : K;
                const uint64_t ldc  = segs[i].ldc != 0u ? segs[i].ldc : segs[i].n;
                const uint64_t eb   = segs[i].out_f32 ? kF32 : kBf16;
                c[i].out            = tail(segs[i].out, uint64_t(m0) * ldc * eb);
                if (segs[i].x.valid()) c[i].x = tail(segs[i].x, uint64_t(m0) * ks * kBf16);
            }
            NC_TRY(launch_nc_gemv(s, x.valid() ? tail(x, uint64_t(m0) * K * kBf16) : DeviceView{}, m, K, c.data(), n));
        }
        return Status::Ok();
    }

    // [W9] Fused clamped_relu2 + 0-bit activation-sparse GEMV in 16-row passes (row-invariant across any T).
    Status gemv_relu2_sparse(HipStream& s, const DeviceView& x_raw, const NcLinW& lw, const DeviceView& out, uint32_t T,
                             uint32_t N, uint32_t K, float clamp) {
        const bool       fp8 = lw.q.valid();
        const DeviceView w   = fp8 ? lw.q.q : lw.w;
        const DeviceView sc  = fp8 ? lw.q.scale : DeviceView{};
        for (uint32_t m0 = 0; m0 < T; m0 += kNcGemvMaxRows) {
            const uint32_t m = std::min<uint32_t>(kNcGemvMaxRows, T - m0);
            NC_TRY(launch_nc_gemv_relu2_sparse(s, tail(x_raw, uint64_t(m0) * K * kBf16), m, K, w, sc,
                                               tail(out, uint64_t(m0) * N * kBf16), N, fp8, clamp));
        }
        return Status::Ok();
    }

    // Indexer scores stride: >= max_ctx; power-of-two buckets for graph-sized steps (T <= 64) so one captured graph
    // serves every context inside its bucket (k_nc_idx_scores / select early-exit beyond tok_pos + 1).
    uint32_t idx_stride(uint32_t max_ctx, uint32_t T) const noexcept {
        uint64_t s = (uint64_t(max_ctx) + 63u) / 64u * 64u;
        if (T <= kNcGraphMaxRows) {
            uint64_t p = 64u;
            while (p < max_ctx) p <<= 1u;
            s = p;
        }
        return uint32_t(std::min<uint64_t>(g.opts_.max_model_len, s));
    }

    // W8A8 eligibility of one FP8-overlaid projection (BF16 output only: gfx1201 hipBLASLt has no FP8 -> F32 with
    // OUTER_VEC scales). Rows-exact steps keep the dequant path (their GEMMs only run with the GEMV disabled).
    bool fp8_gemm_ok(const NcLinW& l, uint32_t r, uint32_t M, uint32_t K, bool f32) const noexcept {
        return trunk_fp8_w4 && l.q.valid() && !f32 && !exact && K % 16u == 0u && K <= fp8_max_k &&
               uint64_t(M) * K <= ws[r].x_fp8.size && uint64_t(M) * kF32 <= ws[r].x_scale.size;
    }

    // [NC-W5 / NC-W6] Deterministic native FP8xFP8 WMMA eligibility (no M padding needed, K % 32 == 0, N % 16 == 0).
    bool fp8_wmma_w5_ok(const NcLinW& l, uint32_t r, uint32_t T, uint32_t N, uint32_t K, bool f32) const noexcept {
        const bool ok_shape =
            trunk_fp8_w6 ? nc_trunk_fp8_wmma_w6_supported(T, N, K) : nc_trunk_fp8_wmma_supported(T, N, K);
        return (trunk_fp8_w6 || trunk_fp8_w5) && l.q.valid() && !f32 && !exact && ok_shape && K <= fp8_max_k &&
               uint64_t(T) * K <= ws[r].x_fp8.size && uint64_t(T) * kF32 <= ws[r].x_scale.size;
    }

    // [NC-W6 / NC-W5] Rigorous FP8 HeadScreen eligibility for greedy argmax on 1 <= n <= 4 rows.
    bool head_screen_ok(uint32_t r, uint32_t n) const noexcept {
        if (!g.views_[r].output_q.valid() || !ws[r].hs_table.valid() || !ws[r].hs_scratch.valid()) return false;
        if (head_screen_4b_w6) {
            return n >= 1u && n <= kNcHs4MaxRows && d().dim <= kNcHs4MaxK && (d().dim % kNcHs4Group) == 0u;
        }
        return head_screen_w5 && n >= 1u && n <= kNcHsMaxRows && d().dim <= kNcHsMaxK && (d().dim % 16u) == 0u;
    }

    // [NC-W10] True iff `fp8x[r]` already holds quantized `(x, T, K)` (e.g. from fused wide_residual_fused).
    bool fp8x_matches(uint32_t r, const DeviceView& x, uint32_t T, uint32_t K) const noexcept {
        const Fp8XKey& c = fp8x[r];
        return c.ptr != nullptr && c.ptr == x.dev_ptr && c.M == T && c.K == K;
    }

    // [C2R1] Rows [off, off + cols) of the concatenated DSA FP8 projection as a weight.
    NcLinW dsa_concat_lin(const NcBlockViews& v, uint32_t off, uint32_t cols) const noexcept {
        const uint64_t dim = d().dim;
        return NcLinW{{}, NcQuantView{v.dsa_wqkvik_q.q.slice(uint64_t(off) * dim, uint64_t(cols) * dim),
                                      v.dsa_wqkvik_q.scale.slice(uint64_t(off) * kF32, uint64_t(cols) * kF32)}};
    }
    // True iff mm() will serve a [T, cols] concatenated projection with the native FP8 WMMA into `dsa_cat`.
    bool dsa_concat_ok(uint32_t r, const NcBlockViews& v, const NcDsaConcatPlan& cp, uint32_t T,
                       uint32_t cols) const noexcept {
        if (!dsa_concat_c2r1 || !cp.ok() || !v.dsa_wqkvik_q.valid() || small(T)) return false;
        if (nc_dsa_concat_bytes(T, cols) > ws[r].dsa_cat.size) return false;
        const NcLinW l = dsa_concat_lin(v, cp.cols() - cols, cols);
        return fp8_wmma_w5_ok(l, r, T, cols, d().dim, false);
    }

    // [NC-W10] True iff `launch_wide_residual_fused` on rank `r` can emit per-row E4M3 + scale for read 0 straight into
    // `w.x_fp8` / `w.x_scale` (prefill only, never decode / rows-exact).
    bool can_fuse_wide_fp8(uint32_t r, uint32_t T) const noexcept {
        const uint32_t   dim = d().dim;
        const Workspace& w   = ws[r];
        return wide_fp8_w10 && (trunk_fp8_w6 || trunk_fp8_w5) && !small(T) && !exact && dim <= 4096u &&
               (dim % 16u) == 0u && dim <= fp8_max_k && w.x_fp8.valid() && w.x_scale.valid() &&
               uint64_t(T) * dim <= w.x_fp8.size && uint64_t(T) * kF32 <= w.x_scale.size && aligned16(w.x_fp8) &&
               aligned16(w.streams);
    }

    void attach_wide_fp8(uint32_t r, uint32_t T, NcWideRead* rd0) const noexcept {
        if (rd0 == nullptr || !can_fuse_wide_fp8(r, T) || !aligned16(rd0->norm_w) || !aligned16(rd0->out)) return;
        const Workspace& w = ws[r];
        rd0->fp8_q         = w.x_fp8.slice(0, uint64_t(T) * d().dim);
        rd0->fp8_scale     = w.x_scale.slice(0, uint64_t(T) * kF32);
    }

    // out[T, N] = x[T, K] @ W^T: GEMV (T <= 16), else [NC-W5] native deterministic FP8 WMMA, else [NC-W4] hipBLASLt W8A8,
    // else hipBLASLt BF16 (FP8 weights dequantized into `wdq` first; also the fallback).
    // reuse_x: the caller guarantees the PREVIOUS mm() on this rank read the same x and nothing wrote x since, so a
    // matching (x, M, K) quantization still in x_fp8 is reused. reuse_x = false always clears that key first.
    Status mm(uint32_t r, const DeviceView& x, const NcLinW& l, const DeviceView& out, uint32_t T, uint32_t N,
              uint32_t K, bool f32, bool reuse_x = false) {
        if (!reuse_x) fp8x[r] = Fp8XKey{};
        if (small(T)) {
            const NcGemvSeg s = nc_seg(l, out, N, 0u, f32);
            return gemv(stream(r), x, T, K, &s, 1u);
        }
        if (fp8_wmma_w5_ok(l, r, T, N, K, f32)) {
            Workspace&       w  = ws[r];
            const DeviceView xq = w.x_fp8.slice(0, uint64_t(T) * K);
            const DeviceView xs = w.x_scale.slice(0, uint64_t(T) * kF32);
            const Fp8XKey&   c  = fp8x[r];
            bool             ok = c.ptr == x.dev_ptr && c.M == T && c.K == K && c.ptr != nullptr;
            if (!ok) {
                fp8x[r] = Fp8XKey{};
                ok      = launch_nc_fp8_quantize_rows(stream(r), x.slice(0, uint64_t(T) * K * kBf16), xq, xs, T, K).ok();
                if (ok) fp8x[r] = Fp8XKey{x.dev_ptr, T, K};
            }
            if (ok) {
                const Status wst =
                    trunk_fp8_w6
                        ? launch_nc_trunk_fp8_wmma_w6(stream(r), xq, xs, l.q.q, l.q.scale, out, T, N, K)
                        : launch_nc_trunk_fp8_wmma(stream(r), xq, xs, l.q.q, l.q.scale, out, T, N, K);
                if (wst.ok()) {
                    if (r == 0u) ++trunk_fp8_gemms;
                    return Status::Ok();
                }
                if (wst.code != ErrorCode::InvalidArgument && wst.code != ErrorCode::Unsupported) return wst;
            }
        }
        const uint32_t M = gemm_rows(T);
        if (fp8_gemm_ok(l, r, M, K, f32)) {
            Workspace&       w  = ws[r];
            const DeviceView xq = w.x_fp8.slice(0, uint64_t(M) * K);
            const DeviceView xs = w.x_scale.slice(0, uint64_t(M) * kF32);   // exactly M floats (M = 1: scalar mode)
            const Fp8XKey&   c  = fp8x[r];
            bool             ok = c.ptr == x.dev_ptr && c.M == M && c.K == K && c.ptr != nullptr;
            if (!ok) {
                fp8x[r] = Fp8XKey{};
                ok      = launch_nc_fp8_quantize_rows(stream(r), x.slice(0, uint64_t(M) * K * kBf16), xq, xs, M, K).ok();
                if (ok) fp8x[r] = Fp8XKey{x.dev_ptr, M, K};
            }
            if (ok) {
                HipBlasLtContext& bl = g.devices_[r]->blaslt();
                if (bl.gemm_fp8_to_bf16(stream(r), xq, l.q.q, xs, l.q.scale, out, M, N, K, false, true, 1.0f, 0.0f).ok()) {
                    if (r == 0u) ++trunk_fp8_gemms;
                    return Status::Ok();
                }
            }
            // Quantize / W8A8 GEMM rejected before enqueuing anything: the BF16 dequant path below.
        }
        if (l.q.valid()) {
            const uint64_t b = uint64_t(N) * K * kBf16;
            if (b > ws[r].wdq.size) return bad("FP8 dequant scratch too small");
            NC_TRY(launch_nc_fp8_dequant_bf16(stream(r), l.q.q, l.q.scale, ws[r].wdq, N, K));
            return gemm(r, x, ws[r].wdq.slice(0, b), out, M, N, K, f32);
        }
        return gemm(r, x, l.w, out, M, N, K, f32);
    }

    // lm_head rows [0, n) of x -> logits (F32, ld V_local): GEMV passes of <= 16 rows (always for an FP8 head),
    // else hipBLASLt BF16 on the padded bucket.
    Status head(uint32_t r, const DeviceView& x, uint32_t n) {
        const NemoChonkRankViews& rv = g.views_[r];
        const uint32_t            Vl = d().vocab_local(tp()), dim = d().dim;
        if (rv.output_q.valid() || small(n)) {
            const NcLinW l{rv.output, rv.output_q};
            for (uint32_t i0 = 0; i0 < n; i0 += kNcGemvMaxRows) {
                const uint32_t  m = std::min<uint32_t>(kNcGemvMaxRows, n - i0);
                const NcGemvSeg s = nc_seg(l, tail(ws[r].logits, uint64_t(i0) * Vl * kF32), Vl, 0u, true);
                NC_TRY(launch_nc_gemv(stream(r), tail(x, uint64_t(i0) * dim * kBf16), m, dim, &s, 1u));
            }
            return Status::Ok();
        }
        const uint32_t Mh = n <= 16u ? n : std::min<uint32_t>(rows_capp, (n + 63u) / 64u * 64u);
        return gemm(r, x, rv.output, ws[r].logits, Mh, Vl, dim, true);
    }

    // [NC-W5] Rigorous FP8 HeadScreen greedy argmax (or full head + launch_nc_argmax_f32 fallback).
    Status head_and_argmax(uint32_t r, const DeviceView& x, uint32_t n) {
        Workspace&                w  = ws[r];
        HipStream&                s  = stream(r);
        const NemoChonkRankViews& rv = g.views_[r];
        const uint32_t            Vl = d().vocab_local(tp()), dim = d().dim;
        const uint64_t            ab = uint64_t(rows_capp) * kI32;
        if (head_screen_ok(r, n)) {
            if (head_screen_4b_w6) {
                return launch_nc_fp8_head_screen_4b_argmax(s, x, n, dim, rv.output_q.q, rv.output_q.scale, Vl,
                                                           w.hs_table.view(), w.hs_scratch, w.am.slice(0, ab),
                                                           w.am.slice(ab, ab));
            }
            return launch_nc_fp8_head_screen_argmax(s, x, n, dim, rv.output_q.q, rv.output_q.scale, Vl,
                                                    w.hs_table.view(), w.hs_scratch, w.am.slice(0, ab),
                                                    w.am.slice(ab, ab));
        }
        NC_TRY(head(r, x, n));
        return launch_nc_argmax_f32(s, w.logits, n, Vl, Vl, w.am.slice(0, ab), w.am.slice(ab, ab));
    }

    // Enqueues one segment per rank (rank 0 first). Each rank's device is made current before its segment, like
    // qwen4 (hipBLASLt handles / launches follow the calling thread's current device).
    template <class F>
    Status each(F&& f) {
        for (uint32_t r = 0; r < tp(); ++r) {
            if (tp() > 1u) NC_TRY(g.devices_[r]->set_current());
            NC_TRY(f(r));
        }
        return Status::Ok();
    }

    Status gemm(uint32_t r, const DeviceView& a, const DeviceView& w, const DeviceView& c, uint32_t M, uint32_t N,
                uint32_t K, bool f32_out, float alpha = 1.0f) {
        HipBlasLtContext& bl = g.devices_[r]->blaslt();
        return f32_out ? bl.gemm_bf16_to_f32(stream(r), a, w, c, M, N, K, false, true, alpha, 0.0f)
                       : bl.gemm_bf16_to_bf16(stream(r), a, w, c, M, N, K, false, true, alpha, 0.0f);
    }

    // [R4] Deterministic row-invariant dispatch for tiny BF16 hipBLASLt projections (`v.gdp_w_db`, `v.moe_gate`,
    // `v.idx_weights_proj`) so multi-sequence packed prefill (`S > 1`, e.g. 4x1024) never drifts 1 ULP from
    // unpacked solo prefill (`S = 1`, 1024) due to hipBLASLt Split-K tile selection changing between M=1024 and M=4096.
    Status gemm_row_invariant(uint32_t r, const DeviceView& a, const DeviceView& w, const DeviceView& c, uint32_t T,
                              uint32_t N, uint32_t K, bool f32_out) {
        const bool multi_seq = cur_seq_lens.size() > 1u;
        if (!multi_seq && !g.opts_.strict_rows_exact) {
            return gemm(r, a, w, c, gemm_rows(T), N, K, f32_out);
        }
        const std::array<uint32_t, 1> solo{T};
        const std::span<const uint32_t> lens =
            multi_seq ? std::span<const uint32_t>(cur_seq_lens.data(), cur_seq_lens.size())
                      : std::span<const uint32_t>(solo.data(), 1u);
        const auto plan = nc_plan_per_seq_small_proj(lens, mp, N, K, f32_out, gemv_on, g.opts_.strict_rows_exact);
        const uint64_t out_eb = f32_out ? kF32 : kBf16;
        for (const NcPerSeqGemmPlanItem& it : plan) {
            const DeviceView xi = tail(a, uint64_t(it.row_off) * K * kBf16);
            const DeviceView oi = tail(c, uint64_t(it.row_off) * N * out_eb);
            if (it.path == NcSmallProjPath::Gemv || !aligned16(xi) || !aligned16(oi)) {
                const NcGemvSeg seg = nc_seg(NcLinW{w, {}}, oi, N, 0u, f32_out);
                NC_TRY(gemv(stream(r), xi, it.rows, K, &seg, 1u));
            } else {
                NC_TRY(gemm(r, xi, w, oi, it.gemm_m, N, K, f32_out));
            }
        }
        return Status::Ok();
    }

    // Paired TP = 2 AllReduce: rank 0 then rank 1 are enqueued back to back (each rank's preceding segment was
    // already enqueued by the caller's `each`), so both streams issue the same call sequence and the host never
    // blocks on a spinning kernel. TP = 1: no-op (never loopback: that would compute x + x).
    Status allreduce(DeviceView Workspace::*buf, uint64_t elems) {
        std::array<DeviceView, kNcMaxTpRanks> v{};
        for (uint32_t r = 0; r < tp(); ++r) v[r] = ws[r].*buf;
        return allreduce_views(v, elems);
    }
    Status allreduce_views(const std::array<DeviceView, kNcMaxTpRanks>& v, uint64_t elems) {
        if (tp() == 1u || elems == 0u) return Status::Ok();
        ++ar_calls;
        return each([&](uint32_t r) {
            k_p2p::P2PAllReduceArgs a;
            a.input     = v[r];
            a.output    = v[r];
            a.num_elems = elems;
            a.in_dtype  = k_p2p::P2PDType::BF16;
            a.out_dtype = k_p2p::P2PDType::BF16;
            return k_p2p::launch_p2p_allreduce(stream(r), ws[r].ar, a);
        });
    }
    // In-place BF16 AllReduce of a [T, hidden] payload (rows 0..T-1 of each v[r]). TP = 2 + p2p_bulk_w4: the eager
    // prefill copy-engine bulk channel when BOTH ranks support it (T >= 256, not capturing, fits the slot; a pure
    // function of symmetric inputs, decided before enqueuing), else the main-channel launch_p2p_allreduce. Bit-identical.
    Status allreduce_shaped(const std::array<DeviceView, kNcMaxTpRanks>& v, uint32_t T, uint32_t hidden) {
        if (tp() == 1u || T == 0u || hidden == 0u) return Status::Ok();
        const NcPfPhase outer = prof_phase(NcPfPhase::P2P);
        const Status    st    = allreduce_shaped_impl(v, T, hidden);
        (void)prof_phase(outer);
        return st;
    }
    Status allreduce_shaped_impl(const std::array<DeviceView, kNcMaxTpRanks>& v, uint32_t T, uint32_t hidden) {
        const uint64_t bytes = uint64_t(T) * hidden * kBf16;
        if (p2p_bulk_w4 && tp() == 2u && T >= kNcP2PBulkMinTokens) {
            bool bulk = true;
            for (uint32_t r = 0; r < tp() && bulk; ++r) {
                bulk = v[r].size >= bytes && aligned16(v[r]) && nc_p2p_bulk_bf16_supported(stream(r), ws[r].ar, T, hidden);
            }
            if (bulk) {
                ++ar_calls;
                return each([&](uint32_t r) {
                    const DeviceView x = v[r].slice(0, bytes);
                    return launch_nc_p2p_allreduce_bulk_bf16(stream(r), ws[r].ar, x, x, T, hidden);
                });
            }
        }
        return allreduce_views(v, uint64_t(T) * hidden);
    }
    Status allreduce_shaped(DeviceView Workspace::*buf, uint32_t T, uint32_t hidden) {
        std::array<DeviceView, kNcMaxTpRanks> v{};
        for (uint32_t r = 0; r < tp(); ++r) v[r] = ws[r].*buf;
        return allreduce_shaped(v, T, hidden);
    }

    // [R2] Prefill MoE blocks at TP = 2: may mix_out and moe_y be reduced on the auxiliary stream while the main stream runs
    // the routed and the shared experts? Pure function of symmetric inputs, decided before anything is enqueued.
    // Same P2P state, same bulk channel, no extra VRAM: the two streams never have an AllReduce in flight at the same time,
    // because every aux AllReduce starts behind an event of the main stream and the main stream waits for it before its next
    // AllReduce (the shared-expert one).
    // No deadlock, even if a spinning kernel keeps every other queue of its GPU from running: an AllReduce stays whole on
    // ONE queue per rank (post and wait are one kernel, see launch_nc_p2p_allreduce_bulk_bf16), both ranks submit in the same
    // order, and a spin only waits for the peer's post of the same call (which precedes the peer's own wait) or for its ack
    // of an earlier one.
    bool pf_overlap_ok(uint32_t T) {
        if (!pf_overlap_r2 || prof_on || tp() != 2u || !p2p_bulk_w4 || small(T) || T < kNcP2PBulkMinTokens) return false;
        const uint32_t dim = d().dim, lat = d().expert_latent_dim;
        for (uint32_t r = 0; r < tp(); ++r) {
            const Workspace& w = ws[r];
            if (pf_ev[r].y_out == nullptr || pf_ev[r].sh_out == nullptr || stream(r).is_capturing()) return false;
            if (w.ar.copy_stream != nullptr && w.ar.copy_stream->native_handle() == aux_stream(r).native_handle()) return false;
            if (!aligned16(w.mix_out) || !aligned16(w.shared_out) || !aligned16(moe_y_at(r, T)) ||
                !nc_p2p_bulk_bf16_supported(aux_stream(r), w.ar, T, dim) ||
                !nc_p2p_bulk_bf16_supported(aux_stream(r), w.ar, T, lat)) {
                return false;
            }
        }
        return true;
    }
    // In-place AllReduce of v[r] = [T, hidden] on the auxiliary streams, behind everything enqueued on the main streams so
    // far; `done` fires when it finished. The buffers must stay untouched until the main stream waited for `done`.
    Status allreduce_aux(const std::array<DeviceView, kNcMaxTpRanks>& v, uint32_t T, uint32_t hidden,
                         std::unique_ptr<HipEvent> PfOverlapEvents::*ready, std::unique_ptr<HipEvent> PfOverlapEvents::*done) {
        ++ar_calls;
        return each([&](uint32_t r) {
            HipStream&       a  = aux_stream(r);
            const HipEvent&  in = *(pf_ev[r].*ready);
            const DeviceView x  = v[r].slice(0, uint64_t(T) * hidden * kBf16);
            NC_TRY(stream(r).record_event(in));
            NC_TRY(a.wait_event(in));
            NC_TRY(launch_nc_p2p_allreduce_bulk_bf16(a, ws[r].ar, x, x, T, hidden));
            return a.record_event(*(pf_ev[r].*done));
        });
    }

    // Wide-residual write (+ reads) whose update `reduce` (a Workspace member, nullptr = already reduced / TP = 1) still
    // needs the TP AllReduce: `build(r, &wr, rd)` fills rank r's write / reads and returns num_reads. TP = 2 +
    // p2p_wide_w4 + nc_p2p_wide_fused_supported on both ranks (decode T <= 16) + every pointer 16 B aligned: ONE fused
    // launch_nc_p2p_allreduce_wide_fused per rank (1wg channel); the reduced buffer is put in write.update (the other
    // operand -- if any -- in write.extra: update + extra is one commutative FP32 add, so the swap is bit-exact).
    // Otherwise: allreduce_shaped(reduce) + launch_wide_residual_fused (the reference 2-launch sequence).
    template <class Build>
    Status wide_write_ar(DeviceView Workspace::*reduce, uint32_t T, Build&& build) {
        const NemoChonkDims& D   = d();
        const uint32_t       S   = D.num_residuals;
        const uint32_t       dim = D.dim;
        const float          eps = D.rms_eps;
        if (reduce != nullptr && tp() == 2u && p2p_wide_w4) {
            std::array<NcWideWrite, kNcMaxTpRanks>                                 wr{};
            std::array<std::array<NcWideRead, kNcWideMaxReads>, kNcMaxTpRanks>     rd{};
            std::array<uint32_t, kNcMaxTpRanks>                                    nr{};
            bool                                                                   ok = true;
            for (uint32_t r = 0; r < tp(); ++r) {
                nr[r]               = build(r, &wr[r], rd[r].data());
                const DeviceView& u = ws[r].*reduce;
                if (wr[r].update.dev_ptr != u.dev_ptr) std::swap(wr[r].update, wr[r].extra);
                ok = ok && wr[r].update.dev_ptr == u.dev_ptr && nr[r] == nr[0] &&
                     nc_p2p_wide_fused_supported(ws[r].ar, T, S, dim, nr[r]) && aligned16(ws[r].streams) &&
                     aligned16(wr[r].update) && (!wr[r].extra.valid() || aligned16(wr[r].extra));
                for (uint32_t i = 0; i < nr[r] && ok; ++i) ok = aligned16(rd[r][i].norm_w) && aligned16(rd[r][i].out);
            }
            if (ok) {
                ++ar_calls;
                for (uint32_t r = 0; r < tp(); ++r) fp8x[r] = Fp8XKey{};
                return each([&](uint32_t r) {
                    return launch_nc_p2p_allreduce_wide_fused(stream(r), ws[r].ar, ws[r].streams, wr[r], rd[r].data(),
                                                              nr[r], T, S, dim, eps);
                });
            }
        }
        if (reduce != nullptr) NC_TRY(allreduce_shaped(reduce, T, dim));
        return each([&](uint32_t r) {
            NcWideWrite                             wr{};
            std::array<NcWideRead, kNcWideMaxReads> rd{};
            const uint32_t                          nr = build(r, &wr, rd.data());
            fp8x[r]                                    = Fp8XKey{};
            NC_TRY(launch_wide_residual_fused(stream(r), ws[r].streams, &wr, rd.data(), nr, T, S, dim, eps));
            if (nr > 0u && rd[0].fp8_q.valid()) fp8x[r] = Fp8XKey{rd[0].out.dev_ptr, T, dim};
            return Status::Ok();
        });
    }

    NcStepDesc desc(uint32_t r, uint32_t T, uint32_t S, uint32_t max_ctx, bool sparse, uint32_t stride) const {
        NcBlobOffs o;
        o.tok = off_tok, o.pos = off_pos, o.slot = off_slot, o.seq = off_seq, o.tso = off_tso, o.cu = off_cu;
        o.sslot = off_sslot, o.sin = off_sin;
        return desc_at(r, o, T, S, max_ctx, sparse, stride);
    }
    NcStepDesc desc_at(uint32_t r, const NcBlobOffs& o, uint32_t T, uint32_t S, uint32_t max_ctx, bool sparse,
                       uint32_t stride) const {
        const DeviceView& b = ws[r].blob;
        NcStepDesc        s;
        s.token_ids     = b.slice(uint64_t(o.tok) * kI32, uint64_t(T) * kI32);
        s.tok_pos       = b.slice(uint64_t(o.pos) * kI32, uint64_t(T) * kI32);
        s.tok_slot      = b.slice(uint64_t(o.slot) * kI32, uint64_t(T) * kI32);
        s.tok_seq       = b.slice(uint64_t(o.seq) * kI32, uint64_t(T) * kI32);
        s.tok_state_out = b.slice(uint64_t(o.tso) * kI32, uint64_t(T) * kI32);
        s.cu_seqlens    = b.slice(uint64_t(o.cu) * kI32, uint64_t(S + 1u) * kI32);
        s.seq_slot      = b.slice(uint64_t(o.sslot) * kI32, uint64_t(S) * kI32);
        s.seq_state_in  = b.slice(uint64_t(o.sin) * kI32, uint64_t(S) * kI32);
        s.num_tokens    = T;
        s.num_seqs      = S;
        s.max_ctx       = max_ctx;
        s.sparse        = sparse;
        s.idx_stride    = stride;
        return s;
    }

    // DSA cache of one layer with an EXACT [max_slots, max_pages] page-table view (the kernels derive num_slots
    // from its size).
    NcDsaCacheView dsa_cache(uint32_t r, uint32_t ordinal) const {
        NcDsaCacheView c = g.pool_->dsa_cache(r, ordinal);
        c.page_table     = c.page_table.slice(0, uint64_t(g.opts_.max_slots) * c.max_pages_per_slot * kI32);
        return c;
    }

    Status init_workspace();
    Status init_allreduce();
    void   init_overlap();
    Status prepin();
    Status run_block(const NcBlock& b, std::span<const NcStepDesc> dsc, uint32_t T, const NcBlock* next,
                     bool head_read);
    uint32_t next_reads(uint32_t r, const NcBlock* next, bool head_read, NcWideRead* out, uint32_t T_for_fp8 = 0u);
    uint32_t moe_gemv_segs(uint32_t r, const NcBlockViews& v, NcGemvSeg* sg);
    Status   dsa_mixer(uint32_t r, const NcBlockViews& v, uint32_t layer, const NcStepDesc& sd, uint32_t T,
                       const NcGemvSeg* extra, uint32_t n_extra, bool kv_done = false);
    Status   dsa_kv_rows(uint32_t r, const NcBlockViews& v, uint32_t layer, const NcStepDesc& sd, uint32_t T);
    Status   moe_routed(uint32_t r, const NcBlockViews& v, uint32_t T, bool gemv_done, const DeviceView& my);
    Status   moe_up_shared(uint32_t r, const NcBlockViews& v, uint32_t T, const DeviceView& my,
                           bool moe_yn_done = false, const HipEvent* my_ready = nullptr);
    // `kv_only` [R1]: all T rows only fill the MTP cache; `kv_tail` describes the n_logit_rows draft rows (rows
    // off_lcodes of T) the rest of the layer runs on.
    Status   mtp_body(std::span<const NcStepDesc> dsc, uint32_t T, uint32_t n_logit_rows, bool dev_host_embed = false,
                      bool kv_only = false, std::span<const NcStepDesc> kv_tail = {});
    NcStepDesc kv_tail_desc(uint32_t r, uint32_t nd, uint32_t max_ctx, bool sparse) const {
        NcBlobOffs o = chain_off;
        o.pos        = off_cpos;
        return desc_at(r, o, nd, nd, max_ctx, sparse, idx_stride(max_ctx, nd));
    }
    // Row k of the one-row-per-sequence descriptor: the chained steps (token / position written on device) and, with
    // position `pos` (off_cpos), the draft rows of a KV-only step.
    void put_tail_row(uint32_t k, uint32_t slot, uint32_t pos) {
        const NcBlobOffs& c      = chain_off;
        blob_host[c.cu]          = 0;
        blob_host[c.tok + k]     = 0;
        blob_host[c.pos + k]     = 0;
        blob_host[c.slot + k]    = int32_t(slot);
        blob_host[c.seq + k]     = int32_t(k);
        blob_host[c.tso + k]     = -1;
        blob_host[c.cu + k + 1u] = int32_t(k + 1u);
        blob_host[c.sslot + k]   = int32_t(slot);
        blob_host[c.sin + k]     = -1;
        blob_host[off_cpos + k]  = int32_t(pos);
    }
    uint32_t stash_rows_total() const noexcept { return max_seqs * kNcR1MtpStashRows; }
    // The hidden-row sources of a non-chained sequence lie inside the stash / the last trunk forward.
    bool     mtp_h_ok(const NcMtpSeq& q) const noexcept {
        return q.h_row >= 0 && q.stash_rows <= q.tokens.size() &&
               uint64_t(q.stash_off) + q.stash_rows <= kNcR1MtpStashRows &&
               uint64_t(q.h_row) + q.tokens.size() - q.stash_rows <= last_tokens;
    }
    Status   mtp_stash(std::span<const NcMtpStash> copies);
    Status   mtp_forward(const NcMtpRequest& req, std::span<int32_t> out_drafts);
    Status   mtp_forward_chain(const NcMtpRequest& req, uint32_t chain_depth, std::span<int32_t> out_drafts_col_major);
    // Routed MoE latent rows of a T-token step: the T * latent elements IMMEDIATELY BEFORE mix_out inside `mixmoe`,
    // so [moe_y | mix_out rows 0..T-1] is one contiguous P2P AllReduce payload (zero copies).
    // Unfused (fuse_mix_moe off): moe_y lives at the 256 B aligned head of mixmoe instead, so its P2P view is 16 B
    // aligned for any latent width / T.
    DeviceView moe_y_at(uint32_t r, uint32_t T) const {
        const uint64_t lat = d().num_moe_layers() ? d().expert_latent_dim : 0u;
        const uint64_t cap = uint64_t(mp) * lat * kBf16, n = uint64_t(T) * lat * kBf16;
        return ws[r].mixmoe.slice(fuse_mix_moe ? cap - n : 0u, n);
    }
    // The fused AllReduce payload [moe_y rows 0..T-1 | mix_out rows 0..T-1]: T * (latent + dim) BF16, contiguous.
    // Starts at (mp - T) * latent * 2 B: a multiple of 16 B because fuse_mix_moe requires latent % 8 == 0.
    DeviceView mixmoe_at(uint32_t r, uint32_t T) const {
        const uint64_t lat = d().expert_latent_dim;
        const uint64_t cap = uint64_t(mp) * lat * kBf16, n = uint64_t(T) * lat * kBf16;
        return ws[r].mixmoe.slice(cap - n, n + uint64_t(T) * d().dim * kBf16);
    }
    // Everything from the embedding to the lm_head logits rows (device only: capturable).
    Status run_body(std::span<const NcStepDesc> dsc, uint32_t T);
    Status replay(const NcPairedGraph& pg);
    Status run_graphed(NcPairedGraph* pg, const std::function<Status()>& body, const char* what);
    Status forward(const NcForwardRequest& req, NcForwardResult* out);
    Status ensure_host_logits();

    ~Impl() {
        if (launcher) launcher->stop();
    }
};

Status NemoChonkGraph::Impl::init_workspace() {
    const NemoChonkDims& D = d();
    const uint32_t       t = tp();
    rows_cap  = std::max<uint32_t>(1u, g.opts_.logits_rows);
    rows_capp = rows_cap <= 16u ? rows_cap : (rows_cap + 63u) / 64u * 64u;
    max_seqs  = g.opts_.max_slots;

    const uint64_t dim     = D.dim;
    const uint64_t nres    = D.num_residuals;
    const bool     has_gdp = D.num_gdp_layers() > 0u;
    const bool     has_dsa = D.num_dsa_layers() > 0u;
    const bool     has_moe = D.num_moe_layers() > 0u;
    const uint64_t qd      = has_gdp ? D.gdp_q_dim_local(t) : 0u;
    const uint64_t kd      = has_gdp ? D.gdp_k_dim_local(t) : 0u;
    const uint64_t vd      = has_gdp ? D.gdp_v_dim_local(t) : 0u;
    const uint64_t C       = qd + kd + vd;
    const uint64_t odim    = has_gdp ? D.gdp_o_dim_local(t) : 0u;
    const uint64_t nh      = has_gdp ? D.gdp_heads_local(t) : 0u;
    const uint64_t hr      = has_gdp ? D.gdp_householder : 0u;
    const uint64_t dqd     = has_dsa ? uint64_t(D.dsa_heads_local(t)) * D.dsa_head_dim : 0u;
    const uint64_t hd      = has_dsa ? uint64_t(D.dsa_kv_heads) * D.dsa_head_dim : 0u;
    const uint64_t ihd     = has_dsa ? D.index_head_dim : 0u;
    const uint64_t ih      = has_dsa ? D.index_heads : 0u;
    const uint64_t topk    = has_dsa ? D.index_topk : 0u;
    const uint64_t hid_den = D.num_dense_layers() ? D.hidden_local(t) : 0u;
    const uint64_t hid_shr = has_moe ? D.shared_hidden_local(t) : 0u;
    const uint64_t E       = has_moe ? D.num_experts : 0u;
    const uint64_t K       = has_moe ? D.moe_topk : 0u;
    const uint64_t lat     = has_moe ? D.expert_latent_dim : 0u;
    const uint64_t il      = has_moe ? D.expert_hidden_local(t) : 0u;
    const uint64_t Vl      = D.vocab_local(t);
    const uint64_t ctx     = g.opts_.max_model_len;

    // FP8 dequant scratch: the largest FP8-overlaid trunk projection as BF16 (prefill hipBLASLt operand). W8A8
    // activation scratch (trunk_fp8_w4): the largest K (= q bytes / rows) of those projections, rounded up to 16.
    wdq_bytes = 0;
    uint64_t max_k = 0;
    auto     overlay = [&](const NcQuantView& q) {
        if (!q.valid()) return;
        wdq_bytes = std::max<uint64_t>(wdq_bytes, q.q.size * kBf16);
        const uint64_t n = q.scale.size / kF32;
        if (n > 0u) max_k = std::max<uint64_t>(max_k, q.q.size / n);
    };
    for (const NemoChonkRankViews& rv : g.views_) {
        for (const NcBlockViews& bv : rv.blocks) {
            for (const NcQuantView& q : bv.q) overlay(q);
        }
        if (mtp_on) {   // MTP projections + mtp_linear halves (prefill catch-up GEMMs)
            for (const NcQuantView& q : rv.mtp.blk.q) overlay(q);
            for (const NcQuantView& q : rv.mtp.lin_q) overlay(q);
        }
    }
    fp8_max_k = (trunk_fp8_w4 || trunk_fp8_w5 || trunk_fp8_w6) && max_k > 0u ? uint32_t((max_k + 15u) / 16u * 16u) : 0u;
    if (fp8_max_k == 0u) {
        trunk_fp8_w4 = false;
        trunk_fp8_w5 = false;
        trunk_fp8_w6 = false;
    }

    const bool has_w5_gdp =
        has_gdp && gdp_wmma_w5 && nc_gdp_wmma_w5_supported(uint32_t(hr), kNcGdpDk, kNcGdpDv);
    const bool has_w5_mqa   = (has_dsa || mtp_on) && mqa_splitk_w5;
    const bool has_w5_dedup = (has_moe || mtp_on) && moe_dedup_w5;
    const bool has_w6_hs4 =
        head_screen_4b_w6 && g.views_[0].output_q.valid() && D.dim <= kNcHs4MaxK && (D.dim % kNcHs4Group) == 0u;
    const bool has_w5_hs =
        !has_w6_hs4 && head_screen_w5 && g.views_[0].output_q.valid() && D.dim <= kNcHsMaxK && (D.dim % 16u) == 0u;
    const bool     has_any_hs = has_w6_hs4 || has_w5_hs;
    const uint64_t mqa_splitk_b =
        has_w5_mqa ? nc_dsa_mqa_splitk_scratch_bytes(kNcMqaSplitkMaxTokens, uint32_t(D.dsa_heads_local(t)),
                                                     uint32_t(D.dsa_head_dim))
                   : 0u;
    const uint64_t moe_dedup_b =
        has_w5_dedup ? nc_mxfp4_moe_small_dedup_scratch_bytes(kNcMoeSmallDedupMaxTokens, uint32_t(K)) : 0u;
    const uint64_t hs_scratch_b = has_w6_hs4 ? nc_fp8_hs4_scratch_bytes(kNcHs4MaxRows, uint32_t(Vl))
                                : has_w5_hs  ? nc_fp8_hs_scratch_bytes(kNcHsMaxRows, uint32_t(Vl))
                                             : 0u;

    struct Item {
        DeviceView Workspace::*v;
        uint64_t                bytes;
    };
    const bool use_e4m3_moe = moe_grouped && moe_fp8_w4 && moe_e4m3_inter_w10;
    // Disjoint phase-shared scratch slab bytes for row capacity `M` (every sub-slice 256 B aligned):
    //   GDP mixer (never in MTP)     : qkv | gq | gk | gv | gate | dec | beta | o | y
    //   MTP prefix + DSA mixer       : [mtp_hin/h1 | mtp_x0/h2] | dq | dk | dv | qi_in | qi | ki_raw | ki | wi | topk_pos | attn_o
    //   MTP prefix + embed/step1-2   : [mtp_hin/h1 | mtp_x0/h2] | x_embed | mtp_en | mtp_p
    //   Dense FFN (never in MTP)     : ffn_h | ffn_a | ffn_out
    //   MTP prefix + MoE FFN         : [mtp_hin/h1 | mtp_x0/h2] | routed | shared_out | shared_h | shared_a
    auto scratch_slab_bytes = [&](uint64_t M) -> uint64_t {
        const uint64_t rb     = align256(M * dim * kBf16);
        const uint64_t mtp_pf = mtp_on ? 2u * rb : 0u;
        const uint64_t b_gdp  = has_gdp
                                    ? (align256(M * C * kBf16) + align256(M * qd * kBf16) + align256(M * kd * kBf16) +
                                       align256(M * vd * kBf16) + align256(M * odim * kBf16) +
                                       align256(M * nh * kBf16) + align256(M * nh * hr * kBf16) +
                                       align256(M * odim * kBf16) + align256(M * odim * kBf16))
                                    : 0u;
        const uint64_t b_emb  = mtp_pf + rb + (mtp_on ? rb + (t == 1u ? rb : 0u) : 0u);
        const uint64_t b_dsa  = (has_dsa || mtp_on)
                                    ? (mtp_pf + align256(M * dqd * kBf16) + align256(M * hd * kBf16) +
                                       align256(M * hd * kBf16) + align256(M * dim * kBf16) +
                                       align256(M * ih * ihd * kBf16) + align256(M * ihd * kBf16) +
                                       align256(M * ihd * kBf16) + align256(M * ih * kBf16) +
                                       align256(M * topk * kI32) + align256(M * dqd * kBf16))
                                    : 0u;
        const uint64_t b_den  = hid_den > 0u ? (2u * align256(M * hid_den * kBf16) + rb) : 0u;
        const uint64_t b_moe  = has_moe ? (mtp_pf + 2u * rb + 2u * align256(M * hid_shr * kBf16)) : 0u;
        return std::max({b_gdp, b_emb, b_dsa, b_den, b_moe});
    };

    // Every buffer as a function of the padded row capacity `M`. The indexer scores ([rows, ctx] F32) and the MoE
    // workspace are capped separately; their kernels run in row chunks.
    auto plan = [&](uint64_t M, std::vector<Item>* items, uint32_t* moe_rows_out, uint32_t* moe_rows_f32_out,
                    uint64_t* score_bytes_out) {
        const uint64_t sb = has_dsa ? std::max<uint64_t>(ctx * kF32, std::min<uint64_t>(g.opts_.indexer_scores_bytes,
                                                                                         M * ctx * kF32))
                                    : 0u;
        auto moe_bytes_f32 = [&](uint64_t rows) -> uint64_t {
            return mxfp4_moe_chunk_workspace_bytes(uint32_t(rows), uint32_t(K), uint32_t(il), uint32_t(lat),
                                                   uint32_t(E), moe_grouped, false);
        };
        auto moe_bytes_active = [&](uint64_t rows) -> uint64_t {
            return mxfp4_moe_chunk_workspace_bytes(uint32_t(rows), uint32_t(K), uint32_t(il), uint32_t(lat),
                                                   uint32_t(E), moe_grouped, use_e4m3_moe);
        };
        uint64_t mr = 0, mr_f32 = 0, moe_alloc = 0;
        if (has_moe) {
            mr = mxfp4_moe_plan_chunk_rows(uint32_t(M), g.opts_.moe_workspace_bytes, uint32_t(K), uint32_t(il),
                                           uint32_t(lat), uint32_t(E), moe_grouped, use_e4m3_moe);
            moe_alloc = moe_bytes_active(mr);
            // Guarantee SIMT / F32 fallback fits in moe_alloc (at least 16 rows for decode/verify).
            const uint64_t f32_min = moe_bytes_f32(std::min<uint64_t>(16u, std::max<uint64_t>(16u, M)));
            if (moe_alloc < f32_min) moe_alloc = f32_min;
            mr_f32 = mxfp4_moe_plan_chunk_rows(uint32_t(M), moe_alloc, uint32_t(K), uint32_t(il), uint32_t(lat),
                                               uint32_t(E), moe_grouped, false);
        }
        *moe_rows_out     = uint32_t(mr);
        *moe_rows_f32_out = uint32_t(mr_f32);
        *score_bytes_out  = sb;
        // blob layout: tok | pos | slot | seq | tok_state_out (M each) | cu (S + 1) | seq_slot | seq_state_in (S each)
        // | er_seeds (64) [+ MTP chain: chained-step descriptor (8 S + 1) | catch-up h-row codes (M) | last-row codes (S)
        // | KV-only draft-row positions (S)]
        const uint64_t ms   = max_seqs;
        const uint64_t blob =
            (5u * M + 3u * ms + 1u + kNcEarlyRejectMaxSeeds + (mtp_on ? 8u * ms + 1u + M + 2u * ms : 0u)) * kI32;
        const bool alias_wdq = has_moe && moe_alloc >= wdq_bytes;
        *items = {
            {&Workspace::blob, blob},
            {&Workspace::streams, M * nres * dim * kBf16},
            // Always-on disjoint arena aliasing: `w.xf` aliases `w.xn` (mixer and FFN never execute concurrently) and
            // `scratch_slab` shares strictly disjoint phase temporaries (GDP / embed / DSA / dense / MoE / MTP).
            {&Workspace::xn, M * dim * kBf16},
            {&Workspace::sc, has_moe ? M * dim * kBf16 : 0u},
            {&Workspace::mixmoe, M * (dim + lat) * kBf16},
            {&Workspace::scratch_slab, scratch_slab_bytes(M)},
            {&Workspace::scores, sb},
            {&Workspace::router_logits, M * E * kF32},     {&Workspace::topk_ids, M * K * kI32},
            {&Workspace::topk_w, M * K * kF32},            {&Workspace::z, M * lat * kBf16},
            {&Workspace::moe_ws, moe_alloc},               {&Workspace::moe_yn, M * lat * kBf16},
            {&Workspace::xr, M * dim * kBf16},             {&Workspace::lg_in, uint64_t(rows_capp) * dim * kBf16},
            {&Workspace::logits, uint64_t(rows_capp) * Vl * kF32},
            {&Workspace::wdq, alias_wdq ? 0u : wdq_bytes}, {&Workspace::am, uint64_t(rows_capp) * 2u * kI32},
            {&Workspace::mtp_hn, mtp_on ? M * dim * kBf16 : 0u},
            {&Workspace::mtp_hnext, mtp_on ? M * dim * kBf16 : 0u},
            // [NC-W5 / W10] Scratch views alias onto `moe_ws` whenever `moe_ws` is large enough.
            {&Workspace::x_fp8, (fp8_max_k && !(has_moe && moe_alloc >= align256(M * fp8_max_k) + align256(M * kF32)))
                                    ? M * fp8_max_k
                                    : 0u},
            {&Workspace::x_scale,
             (fp8_max_k && !(has_moe && moe_alloc >= align256(M * fp8_max_k) + align256(M * kF32))) ? M * kF32 : 0u},
            {&Workspace::gdp_wy_ws,
             (has_w5_gdp && !(has_moe && moe_alloc >= nc_gdp_wy_w5_workspace_bytes(uint32_t(M), uint32_t(nh),
                                                                                   uint32_t(ms))))
                 ? nc_gdp_wy_w5_workspace_bytes(uint32_t(M), uint32_t(nh), uint32_t(ms))
                 : 0u},
            {&Workspace::mqa_splitk_ws, (has_w5_mqa && !(has_moe && moe_alloc >= mqa_splitk_b)) ? mqa_splitk_b : 0u},
            {&Workspace::moe_dedup_ws, moe_dedup_b},
            {&Workspace::hs_scratch, (has_any_hs && !(has_moe && moe_alloc >= hs_scratch_b)) ? hs_scratch_b : 0u},
            {&Workspace::chain_out, mtp_on ? uint64_t(kNcMtpMaxDepth) * ms * kI32 : 0u},
            {&Workspace::er_ws, 256u},
            {&Workspace::mtp_stash, mtp_on ? uint64_t(stash_rows_total()) * dim * kBf16 : 0u},
        };
        uint64_t total = 0;
        for (const Item& it : *items) total += align256(it.bytes);
        return total;
    };

    // Lower the prefill chunk (64-row steps) until the arena fits the per-rank budget.
    const uint32_t     req_tokens = g.opts_.max_tokens;
    std::vector<Item>  items;
    uint64_t           total = 0;
    mp = std::max<uint32_t>(16u, (req_tokens + 63u) / 64u * 64u);
    for (;;) {
        total = plan(mp, &items, &moe_rows, &moe_rows_f32, &score_bytes);
        if (total <= g.opts_.workspace_budget_bytes || mp <= 64u) break;
        mp -= 64u;
    }
    if (mp < req_tokens) {
        g.opts_.max_tokens = mp;
        std::fprintf(stderr,
                     "nemochonk_graph: max_tokens (prefill chunk) lowered %u -> %u to fit the %llu MiB workspace budget\n",
                     req_tokens, mp, static_cast<unsigned long long>(g.opts_.workspace_budget_bytes >> 20));
    }
    std::fprintf(stderr,
                 "nemochonk_graph: workspace %.1f MiB/rank (prefill_chunk=%u, moe_rows=%u/%u, e4m3_inter=%d)\n",
                 double(total) / double(1ULL << 20), mp, moe_rows, moe_rows_f32, use_e4m3_moe ? 1 : 0);

    off_tok   = 0;
    off_pos   = off_tok + mp;
    off_slot  = off_pos + mp;
    off_seq   = off_slot + mp;
    off_tso   = off_seq + mp;
    off_cu    = off_tso + mp;
    off_sslot = off_cu + max_seqs + 1u;
    off_sin   = off_sslot + max_seqs;
    off_seeds = off_sin + max_seqs;
    blob_ints = off_seeds + kNcEarlyRejectMaxSeeds;
    blob_ints_all = blob_ints;
    if (mtp_on) {
        NcBlobOffs& c = chain_off;
        c.tok         = blob_ints;
        c.pos         = c.tok + max_seqs;
        c.slot        = c.pos + max_seqs;
        c.seq         = c.slot + max_seqs;
        c.tso         = c.seq + max_seqs;
        c.cu          = c.tso + max_seqs;
        c.sslot       = c.cu + max_seqs + 1u;
        c.sin         = c.sslot + max_seqs;
        off_hcodes    = c.sin + max_seqs;
        off_lcodes    = off_hcodes + mp;
        off_cpos      = off_lcodes + max_seqs;
        blob_ints_all = off_cpos + max_seqs;
    }
    blob_host.assign(blob_ints_all, 0);
    rows.reserve(rows_cap);
    row_tok.reserve(rows_cap);
    slot_recent.assign(max_seqs, {});
    slot_verify_toks.assign(max_seqs, {});
    slot_verify_len.assign(max_seqs, 0u);

    ws.resize(t);
    for (uint32_t r = 0; r < t; ++r) {
        Workspace& w   = ws[r];
        HipDevice& dev = *g.devices_[r];
        NC_TRY(dev.set_current());
        NC_TRY(DeviceArena::create(dev, total + kDeviceArenaAlign, &w.arena));
        for (const Item& it : items) {
            w.*(it.v) = DeviceView{};
            if (it.bytes == 0u) continue;
            NC_TRY(w.arena->alloc(it.bytes, kDeviceArenaAlign, &(w.*(it.v))));
        }
        // mix_out = the [mp, dim] tail of mixmoe (the latent head [mp, latent] holds moe_y, see moe_y_at).
        w.mix_out = tail(w.mixmoe, uint64_t(mp) * lat * kBf16);
        // [NC-W10] w.xf aliases w.xn (mixer and FFN never overlap) and disjoint phases carve `w.scratch_slab`.
        w.xf = w.xn;
        {
            const uint64_t rb     = align256(uint64_t(mp) * dim * kBf16);
            const uint64_t mtp_pf = mtp_on ? 2u * rb : 0u;
            auto carve = [&](uint64_t& off, uint64_t bytes) -> DeviceView {
                if (bytes == 0u) return DeviceView{};
                const DeviceView v = w.scratch_slab.slice(off, bytes);
                off += align256(bytes);
                return v;
            };
            if (mtp_on) {
                w.mtp_hin = w.scratch_slab.slice(0u, uint64_t(mp) * dim * kBf16);
                w.mtp_h1  = w.mtp_hin;  // mtp_hin dead after step 2; mtp_h1 written at end of step 3
                w.mtp_x0  = w.scratch_slab.slice(rb, uint64_t(mp) * dim * kBf16);
                w.mtp_h2  = w.mtp_x0;   // mtp_x0 dead after step 3; mtp_h2 written in step 5
            }
            // Embedding / MTP step 1-2
            {
                uint64_t off = mtp_pf;
                w.x_embed    = carve(off, uint64_t(mp) * dim * kBf16);
                if (mtp_on) {
                    w.mtp_en = carve(off, uint64_t(mp) * dim * kBf16);
                    if (t == 1u) w.mtp_p = carve(off, uint64_t(mp) * dim * kBf16);
                }
            }
            // GDP mixer (never runs in MTP)
            if (has_gdp) {
                uint64_t       off    = 0u;
                const uint64_t qkv_b  = align256(uint64_t(mp) * C * kBf16);
                const uint64_t gate_b = align256(uint64_t(mp) * odim * kBf16);
                w.qkvg                = w.scratch_slab.slice(off, qkv_b + gate_b);
                w.qkv                 = carve(off, uint64_t(mp) * C * kBf16);
                w.gate                = carve(off, uint64_t(mp) * odim * kBf16);
                w.gq                  = carve(off, uint64_t(mp) * qd * kBf16);
                w.gk                  = carve(off, uint64_t(mp) * kd * kBf16);
                w.gv                  = carve(off, uint64_t(mp) * vd * kBf16);
                const uint64_t dec_b  = align256(uint64_t(mp) * nh * kBf16);
                const uint64_t beta_b = align256(uint64_t(mp) * nh * hr * kBf16);
                w.db                  = w.scratch_slab.slice(off, dec_b + beta_b);
                w.dec                 = carve(off, uint64_t(mp) * nh * kBf16);
                w.beta                = carve(off, uint64_t(mp) * nh * hr * kBf16);
                w.o                   = carve(off, uint64_t(mp) * odim * kBf16);
                w.y                   = carve(off, uint64_t(mp) * odim * kBf16);
            }
            // DSA mixer (trunk + MTP; sits past mtp_h1 / mtp_x0)
            if (has_dsa || mtp_on) {
                uint64_t off = mtp_pf;
                w.dq         = carve(off, uint64_t(mp) * dqd * kBf16);
                w.dk         = carve(off, uint64_t(mp) * hd * kBf16);
                w.dv         = carve(off, uint64_t(mp) * hd * kBf16);
                w.qi_in      = carve(off, uint64_t(mp) * dim * kBf16);
                w.qi         = carve(off, uint64_t(mp) * ih * ihd * kBf16);
                w.ki_raw     = carve(off, uint64_t(mp) * ihd * kBf16);
                w.ki         = carve(off, uint64_t(mp) * ihd * kBf16);
                w.wi         = carve(off, uint64_t(mp) * ih * kBf16);
                const uint64_t cat_off = off;
                w.topk_pos   = carve(off, uint64_t(mp) * topk * kI32);
                w.attn_o     = carve(off, uint64_t(mp) * dqd * kBf16);
                if (off > cat_off) w.dsa_cat = w.scratch_slab.slice(cat_off, off - cat_off);
            }
            // Dense FFN (never runs in MTP)
            if (hid_den > 0u) {
                uint64_t off = 0u;
                w.ffn_h      = carve(off, uint64_t(mp) * hid_den * kBf16);
                w.ffn_a      = carve(off, uint64_t(mp) * hid_den * kBf16);
                w.ffn_out    = carve(off, uint64_t(mp) * dim * kBf16);
            }
            // MoE FFN (trunk + MTP; sits past mtp_h1 / mtp_h2)
            if (has_moe) {
                uint64_t off = mtp_pf;
                w.routed     = carve(off, uint64_t(mp) * dim * kBf16);
                w.shared_out = carve(off, uint64_t(mp) * dim * kBf16);
                w.shared_h   = carve(off, uint64_t(mp) * hid_shr * kBf16);
                w.shared_a   = carve(off, uint64_t(mp) * hid_shr * kBf16);
            }
        }
        // [NC-W5 / W10] Bind aliased scratch views onto moe_ws (dead outside moe_routed kernel loop).
        if (wdq_bytes > 0u && !w.wdq.valid() && w.moe_ws.size >= wdq_bytes) {
            w.wdq = w.moe_ws.slice(0u, wdq_bytes);
        }
        if (fp8_max_k > 0u && !w.x_fp8.valid()) {
            const uint64_t xb = uint64_t(mp) * fp8_max_k;
            const uint64_t sb = uint64_t(mp) * kF32;
            if (w.moe_ws.size >= align256(xb) + align256(sb)) {
                w.x_fp8   = w.moe_ws.slice(0u, xb);
                w.x_scale = w.moe_ws.slice(align256(xb), sb);
            }
        }
        if (has_w5_gdp && !w.gdp_wy_ws.valid()) {
            const uint64_t gb = nc_gdp_wy_w5_workspace_bytes(mp, uint32_t(nh), max_seqs);
            if (w.moe_ws.size >= gb) w.gdp_wy_ws = w.moe_ws.slice(0u, gb);
        }
        if (has_w5_mqa && !w.mqa_splitk_ws.valid() && w.moe_ws.size >= mqa_splitk_b) {
            w.mqa_splitk_ws = w.moe_ws.slice(0u, mqa_splitk_b);
        }
        if (has_any_hs && !w.hs_scratch.valid() && w.moe_ws.size >= hs_scratch_b) {
            w.hs_scratch = w.moe_ws.slice(0u, hs_scratch_b);
        }
        // Build persistent FP8 HeadScreen table once at create() (W6 4-bit ~205.5 MiB/rank or W5 2-bit ~98.5 MiB/rank).
        if (has_w6_hs4 && g.views_[r].output_q.valid()) {
            const uint64_t tb = nc_fp8_hs4_table_bytes(uint32_t(Vl), uint32_t(dim));
            NC_TRY(dev.alloc_device(tb, &w.hs_table));
            NC_TRY(launch_nc_fp8_hs4_build(stream(r), g.views_[r].output_q.q, g.views_[r].output_q.scale, uint32_t(Vl),
                                           uint32_t(dim), w.hs_table.view()));
        } else if (has_w5_hs && g.views_[r].output_q.valid()) {
            const uint64_t tb = nc_fp8_hs_table_bytes(uint32_t(Vl), uint32_t(dim));
            NC_TRY(dev.alloc_device(tb, &w.hs_table));
            NC_TRY(launch_nc_fp8_hs_build(stream(r), g.views_[r].output_q.q, g.views_[r].output_q.scale, uint32_t(Vl),
                                          uint32_t(dim), w.hs_table.view()));
        }
        // Zero everything once so padded GEMM rows never read uninitialised (possibly non-finite) bytes.
        NC_TRY(stream(r).memset_async(w.arena->base_view(), 0u, w.arena->used_bytes()));
        NC_TRY(dev.alloc_pinned(uint64_t(blob_ints_all) * kI32, &w.stage));
        if (embed_host) NC_TRY(dev.alloc_pinned(uint64_t(mp) * dim * kBf16, &w.embed_stage));
        if (mtp_on) NC_TRY(dev.alloc_pinned(uint64_t(kNcMtpMaxDepth) * max_seqs * kI32, &w.chain_host));
        NC_TRY(dev.alloc_pinned(uint64_t(rows_capp) * Vl * kF32, &w.logits_host));
        NC_TRY(dev.alloc_pinned(uint64_t(rows_capp) * 2u * kI32, &w.am_host));
        NC_TRY(stream(r).synchronize());
        ws_bytes = total;
    }
    // [nc-w8-embed-host-chain] Zero-copy map `host_embed` into each rank's GPU address space so `mtp_forward_chain`
    // can gather drafted token rows directly inside a captured HipGraph (0 B extra VRAM, 0 host syncs, 0 AllReduce).
    // If registration fails on a restricted/non-HMM host, fall back gracefully to the per-depth host gather path.
    if (embed_host && embed_host_chain_on) {
        Status map_st = Status::Ok();
        for (uint32_t r = 0; r < t && map_st.ok(); ++r) {
            const auto& vec = g.views_[r].host_embed;
            if (!vec || vec->empty()) {
                map_st = bad("embed_host mapping: empty host_embed");
                break;
            }
            const void*    ptr   = vec->data();
            const uint64_t bytes = uint64_t(vec->size()) * sizeof(uint16_t);
            const HostMappedRegistration* reg = nullptr;
            if (r > 0u && ptr == g.views_[0].host_embed->data() && !host_embed_regs.empty()) {
                reg = &host_embed_regs[0];
            } else {
                HostMappedRegistration nr;
                map_st = HostMappedRegistration::register_host(ptr, bytes, &nr);
                if (map_st.ok()) {
                    host_embed_regs.push_back(std::move(nr));
                    reg = &host_embed_regs.back();
                }
            }
            if (map_st.ok() && reg != nullptr) {
                map_st = reg->device_view_for(g.devices_[r]->caps().device_id, &ws[r].host_embed_dev);
            }
        }
        if (!map_st.ok()) {
            std::fprintf(stderr,
                         "nemochonk_graph: embed_host zero-copy mapping unavailable (%s); "
                         "mtp_forward_chain will use per-depth fallback\n",
                         map_st.message.c_str());
            for (uint32_t r = 0; r < t; ++r) ws[r].host_embed_dev = DeviceView{};
            host_embed_regs.clear();
        }
    }
    return Status::Ok();
}

Status NemoChonkGraph::Impl::init_allreduce() {
    if (tp() != 2u) return Status::Ok();
    HipDevice&    d0  = *g.devices_[0];
    HipDevice&    d1  = *g.devices_[1];
    const int32_t id0 = d0.caps().device_id, id1 = d1.caps().device_id;
    if (id0 != id1) {   // idempotent in the HAL (hipErrorPeerAccessAlreadyEnabled is OK)
        NC_TRY(d0.set_current());
        NC_TRY(d0.enable_peer_access(id1));
        NC_TRY(d1.set_current());
        NC_TRY(d1.enable_peer_access(id0));
    }
    const NemoChonkDims& D       = d();
    // Largest single call: the fused [moe_y | mix_out] payload of a MoE block (mp * (latent + dim) BF16).
    const uint64_t       cols    = uint64_t(D.dim) + (D.num_moe_layers() ? D.expert_latent_dim : 0u);
    const uint64_t       payload = uint64_t(mp) * cols * kBf16;
    for (uint32_t r = 0; r < 2u; ++r) {
        NC_TRY(g.devices_[r]->set_current());
        NC_TRY(k_p2p::p2p_allreduce_create(*g.devices_[r], int32_t(r), payload, g.opts_.p2p_blocks, &ws[r].ar));
        ws[r].ar.spin_limit = g.opts_.p2p_spin_limit;
    }
    return k_p2p::p2p_allreduce_connect(ws[0].ar, ws[1].ar);
}

// [R2] Events of the prefill overlap. All or nothing on both ranks; without them prefill keeps the serial AllReduce order.
void NemoChonkGraph::Impl::init_overlap() {
    if (!pf_overlap_r2 || tp() != 2u || d().num_moe_layers() == 0u) return;
    const Status st = each([&](uint32_t r) {
        for (std::unique_ptr<HipEvent>* e :
             {&pf_ev[r].mix_in, &pf_ev[r].mix_out, &pf_ev[r].y_in, &pf_ev[r].y_out, &pf_ev[r].sh_in,
              &pf_ev[r].sh_out}) {
            NC_TRY(stream(r).create_event(false, e));
        }
        return Status::Ok();
    });
    if (st.ok()) return;
    std::fprintf(stderr, "nemochonk_graph: prefill AllReduce overlap off (%s)\n", st.message.c_str());
    for (PfOverlapEvents& e : pf_ev) e = PfOverlapEvents{};
    pf_overlap_r2 = false;
}

// Runs every (M bucket, N, K, out dtype) GEMM shape of the model once at startup so hipBLASLt selects and pins its
// algos before serving (HIPBLAS_COMPUTE_32F is the context's only compute type).
Status NemoChonkGraph::Impl::prepin() {
    if (!g.opts_.prepin_blaslt) return Status::Ok();
    const NemoChonkDims& D = d();
    const uint32_t       t = tp();
    struct Shape {
        uint32_t n = 0, k = 0, max_m = 0;
        bool     f32 = false;
        bool     fp8 = false;   // W8A8 (trunk_fp8_w4): FP8 x FP8 -> BF16 with outer-vec scales
        bool operator<(const Shape& o) const noexcept {
            return std::tie(n, k, max_m, f32, fp8) < std::tie(o.n, o.k, o.max_m, o.f32, o.fp8);
        }
        bool operator==(const Shape& o) const noexcept {
            return n == o.n && k == o.k && max_m == o.max_m && f32 == o.f32 && fp8 == o.fp8;
        }
    };
    // B is the REAL bound weight of each GEMM site (so the lm_head shard and every projection are pinned exactly
    // as served); A / C are startup-only scratch buffers.
    struct Site {
        Shape      s;
        DeviceView w;
        DeviceView w_scale;   // fp8 only: F32 [n]
    };
    const uint32_t dim = D.dim;
    for (uint32_t r = 0; r < t; ++r) {
        const NemoChonkRankViews& rv = g.views_[r];
        std::vector<Site>         sites;
        // FP8-overlaid projections run hipBLASLt on the dequant scratch (same shape, same pinned algo), plus -- when the
        // W8A8 path can serve them (trunk_fp8_w4, BF16 out, K % 16 == 0) -- their FP8 x FP8 shape. The dequant shape
        // stays pinned: it is the per-call fallback.
        auto add = [&](const DeviceView& w, uint32_t n, uint32_t k, bool f32, uint32_t max_m,
                       const NcQuantView* q = nullptr) {
            Site x;
            x.s.n = n, x.s.k = k, x.s.max_m = max_m, x.s.f32 = f32;
            x.w   = q != nullptr && q->valid() ? ws[r].wdq.slice(0, uint64_t(n) * k * kBf16) : w;
            if (!x.w.valid()) return;
            sites.push_back(x);
            if (q != nullptr && q->valid() && trunk_fp8_w4 && !f32 && k % 16u == 0u && k <= fp8_max_k) {
                Site y    = x;
                y.s.fp8   = true;
                y.w       = q->q;
                y.w_scale = q->scale;
                sites.push_back(y);
            }
        };
        for (const NcBlock& b : D.blocks) {
            const NcBlockViews& v = rv.blocks[b.block_idx];
            if (b.mixer == NcMixerKind::Gdp) {
                if (v.gdp_wqkv.valid()) {
                    add(v.gdp_wqkv, D.gdp_conv_channels_local(t), dim, false, mp);
                } else {
                    add(v.gdp_wq, D.gdp_q_dim_local(t), dim, false, mp, &v.q[kNcLinGdpWq]);
                    add(v.gdp_wk, D.gdp_k_dim_local(t), dim, false, mp, &v.q[kNcLinGdpWk]);
                    add(v.gdp_wv, D.gdp_v_dim_local(t), dim, false, mp, &v.q[kNcLinGdpWv]);
                }
                add(v.gdp_wo_gate, D.gdp_o_dim_local(t), dim, false, mp, &v.q[kNcLinGdpWoGate]);
                add(v.gdp_w_decay, D.gdp_heads_local(t), dim, false, mp);
                add(v.gdp_w_beta, D.gdp_heads_local(t) * D.gdp_householder, dim, false, mp);
                if (v.gdp_w_db.valid()) {
                    add(v.gdp_w_db, D.gdp_heads_local(t) * (1u + D.gdp_householder), dim, false, mp);
                }
                add(v.gdp_wo, dim, D.gdp_o_dim_local(t), false, mp, &v.q[kNcLinGdpWo]);
            } else {
                add(v.dsa_wq, D.dsa_heads_local(t) * D.dsa_head_dim, dim, false, mp, &v.q[kNcLinDsaWq]);
                add(v.dsa_wk, D.dsa_kv_heads * D.dsa_head_dim, dim, false, mp, &v.q[kNcLinDsaWk]);
                add(v.idx_wq_b, D.index_heads * D.index_head_dim, dim, false, mp, &v.q[kNcLinIdxWqB]);
                add(v.idx_wk, D.index_head_dim, dim, false, mp, &v.q[kNcLinIdxWk]);
                add(v.idx_weights_proj, D.index_heads, dim, false, mp);
                add(v.dsa_wo, dim, D.dsa_heads_local(t) * D.dsa_head_dim, false, mp, &v.q[kNcLinDsaWo]);
            }
            if (b.ffn == NcFfnKind::Dense) {
                add(v.ffn_w1, D.hidden_local(t), dim, false, mp, &v.q[kNcLinFfnW1]);
                add(v.ffn_w2, dim, D.hidden_local(t), false, mp, &v.q[kNcLinFfnW2]);
            } else if (b.ffn == NcFfnKind::Moe) {
                add(v.moe_gate, D.num_experts, dim, true, mp);
                add(v.moe_down_proj, D.expert_latent_dim, dim, false, mp, &v.q[kNcLinMoeDown]);
                add(v.moe_up_proj, dim, D.expert_latent_dim, false, mp, &v.q[kNcLinMoeUp]);
                add(v.shared_w1, D.shared_hidden_local(t), dim, false, mp, &v.q[kNcLinSharedW1]);
                add(v.shared_w2, dim, D.shared_hidden_local(t), false, mp, &v.q[kNcLinSharedW2]);
            }
        }
        // An FP8 lm_head always runs the GEMV (no hipBLASLt shape to pin).
        if (!rv.output_q.valid()) add(rv.output, D.vocab_local(t), dim, true, rows_capp);
        // MTP layer (prefill catch-up runs the trunk-sized hipBLASLt shapes, plus mtp_linear's [dim, dim] halves).
        if (mtp_on) {
            const NcMtpViews&   m = rv.mtp;
            const NcBlockViews& v = m.blk;
            for (uint32_t h = 0; h < (t == 1u ? 2u : 1u); ++h) add(m.lin[h], dim, dim, false, mp, &m.lin_q[h]);
            add(v.dsa_wq, D.dsa_heads_local(t) * D.dsa_head_dim, dim, false, mp, &v.q[kNcLinDsaWq]);
            add(v.dsa_wk, D.dsa_kv_heads * D.dsa_head_dim, dim, false, mp, &v.q[kNcLinDsaWk]);
            add(v.dsa_wv, D.dsa_kv_heads * D.dsa_head_dim, dim, false, mp, &v.q[kNcLinDsaWv]);
            add(v.idx_wq_b, D.index_heads * D.index_head_dim, dim, false, mp, &v.q[kNcLinIdxWqB]);
            add(v.idx_wk, D.index_head_dim, dim, false, mp, &v.q[kNcLinIdxWk]);
            add(v.idx_weights_proj, D.index_heads, dim, false, mp);
            add(v.dsa_wo, dim, D.dsa_heads_local(t) * D.dsa_head_dim, false, mp, &v.q[kNcLinDsaWo]);
            add(v.moe_gate, D.num_experts, dim, true, mp);
            add(v.moe_down_proj, D.expert_latent_dim, dim, false, mp, &v.q[kNcLinMoeDown]);
            add(v.moe_up_proj, dim, D.expert_latent_dim, false, mp, &v.q[kNcLinMoeUp]);
            add(v.shared_w1, D.shared_hidden_local(t), dim, false, mp, &v.q[kNcLinSharedW1]);
            add(v.shared_w2, dim, D.shared_hidden_local(t), false, mp, &v.q[kNcLinSharedW2]);
        }
        std::stable_sort(sites.begin(), sites.end(), [](const Site& x, const Site& y) { return x.s < y.s; });
        sites.erase(std::unique(sites.begin(), sites.end(), [](const Site& x, const Site& y) { return x.s == y.s; }),
                    sites.end());

        uint64_t a_bytes = 0, c_bytes = 0;
        for (const Site& x : sites) {
            a_bytes = std::max<uint64_t>(a_bytes, uint64_t(x.s.max_m) * x.s.k * kBf16);
            c_bytes = std::max<uint64_t>(c_bytes, uint64_t(x.s.max_m) * x.s.n * kF32);
        }
        HipDevice& dev = *g.devices_[r];
        NC_TRY(dev.set_current());
        DeviceBuffer a, c;   // startup-only scratch (freed before the state pool is sized)
        NC_TRY(dev.alloc_device(align256(a_bytes), &a));
        NC_TRY(dev.alloc_device(align256(c_bytes), &c));
        NC_TRY(stream(r).memset_async(a.view(), 0u, a.size()));
        DeviceBuffer sa;   // W8A8 activation scales (zeros; startup only)
        if (trunk_fp8_w4) {
            NC_TRY(dev.alloc_device(align256(uint64_t(mp) * kF32), &sa));
            NC_TRY(stream(r).memset_async(sa.view(), 0u, sa.size()));
        }
        for (const Site& x : sites) {
            if (x.s.fp8 && !trunk_fp8_w4) continue;   // an earlier W8A8 shape was rejected: dequant path only
            // exactly the M values gemm_rows() / the head can produce: 1..16 (only when the GEMV is off), then
            // multiples of 64
            for (uint32_t m = gemv_on ? 64u : 1u; m <= x.s.max_m;) {
                if (x.s.fp8) {
                    HipBlasLtContext& bl = dev.blaslt();
                    const Status      fs = bl.gemm_fp8_to_bf16(stream(r), a.view().slice(0, uint64_t(m) * x.s.k), x.w,
                                                               sa.view().slice(0, uint64_t(m) * kF32), x.w_scale,
                                                               c.view(), m, x.s.n, x.s.k, false, true, 1.0f, 0.0f);
                    if (!fs.ok()) {
                        std::fprintf(stderr,
                                     "nemochonk_graph: W8A8 hipBLASLt GEMM unavailable (M=%u N=%u K=%u: %s); "
                                     "MAGNETO_NC_TRUNK_FP8_W4 off (FP8 -> BF16 dequant + BF16 GEMM)\n",
                                     m, x.s.n, x.s.k, fs.message.c_str());
                        trunk_fp8_w4 = false;
                        break;
                    }
                } else {
                    NC_TRY(gemm(r, a.view(), x.w, c.view(), m, x.s.n, x.s.k, x.s.f32));
                }
                ++prepinned;
                m = m < 16u ? m + 1u : (m < 64u ? 64u : m + 64u);
            }
        }
        NC_TRY(stream(r).synchronize());
    }
    return Status::Ok();
}

// =====================================================================================================================
// One block (mixer + optional FFN). Every `each` enqueues one segment on rank 0 then rank 1; every AllReduce sits
// between two segments, so both ranks always issue identical P2P call sequences.
// =====================================================================================================================
// The reads the NEXT consumer of the streams needs: block `next`'s mixer input (+ its shortcut-MoE input, taken from
// the same PRE-mixer streams), or the head readout (`head_read`), or nothing.
uint32_t NemoChonkGraph::Impl::next_reads(uint32_t r, const NcBlock* next, bool head_read, NcWideRead* out,
                                          uint32_t T_for_fp8) {
    Workspace&                w  = ws[r];
    const NemoChonkRankViews& rv = g.views_[r];
    if (next != nullptr) {
        const NcBlockViews& v = rv.blocks[next->block_idx];
        out[0]                = NcWideRead{v.attn_wr.read_logits, v.attention_norm, w.xn};
        if (T_for_fp8 > 0u) {
            const bool next_uses_fp8 = next->mixer == NcMixerKind::Gdp
                                           ? (v.q[kNcLinGdpWq].valid() || v.q[kNcLinGdpWoGate].valid())
                                           : v.q[kNcLinDsaWq].valid();
            if (next_uses_fp8) attach_wide_fp8(r, T_for_fp8, &out[0]);
        }
        if (!next->is_moe()) return 1u;
        out[1] = NcWideRead{v.moe_reader_logits, v.moe_pre_norm, w.sc};
        return 2u;
    }
    // Last block: the head readout (xr) and, with MTP, the trunk hidden rows normed by mtp_norm_h for EVERY row, in the
    // same pass over the streams. Default (the checkpoint wiring, MAGNETO_NC_MTP_POST_NORM_H=1): hn =
    // mtp_norm_h(xr = final_norm(readout)) as a chained second read; opt-out (=0): hn = rmsnorm(readout mix) * mtp_norm_h.
    uint32_t n = 0;
    if (head_read || (mtp_on && mtp_post_norm_h)) out[n++] = NcWideRead{rv.readout_logits, rv.final_norm, w.xr};
    if (mtp_on) out[n++] = NcWideRead{rv.readout_logits, rv.mtp.norm_h, w.mtp_hn, /*chain_prev=*/mtp_post_norm_h};
    return n;
}

Status NemoChonkGraph::Impl::run_block(const NcBlock& b, std::span<const NcStepDesc> dsc, uint32_t T,
                                       const NcBlock* next, bool head_read) {
    const NemoChonkDims& D   = d();
    const uint32_t       t   = tp();
    const uint32_t       dim = D.dim;
    const uint32_t       M   = gemm_rows(T);
    const float          eps = D.rms_eps;
    const float          mf  = D.max_forget;
    const bool           sm  = small(T);
    auto V = [&](uint32_t r) -> const NcBlockViews& { return g.views_[r].blocks[b.block_idx]; };
    // The block's inputs (xn, and sc for a shortcut-MoE block, both from the PRE-mixer streams) were produced by the
    // previous fused wide-residual step (run_body for block 0).

    // MoE geometry (shortcut MoE: the routed branch depends only on sc, so it runs BEFORE the mixer AllReduce and its
    // latent partial is reduced in the SAME P2P call: [moe_y | mix_out] is one contiguous buffer).
    const uint32_t lat = b.is_moe() ? D.expert_latent_dim : 0u;
    (void)M;

    const bool overlap = b.is_moe() && pf_overlap_ok(T);

    // ---- 1. mixer (the small-T GEMV group also carries the MoE router + down-projection) ----
    (void)prof_phase(b.mixer == NcMixerKind::Gdp ? NcPfPhase::Gdp : NcPfPhase::Dsa);
    if (b.mixer == NcMixerKind::Gdp) {
        const uint32_t qd = D.gdp_q_dim_local(t), kd = D.gdp_k_dim_local(t), vd = D.gdp_v_dim_local(t);
        const uint32_t C  = qd + kd + vd;
        const uint32_t od = D.gdp_o_dim_local(t);
        const uint32_t nh = D.gdp_heads_local(t);
        const uint32_t hr = D.gdp_householder;
        const bool     gdp_wmma =
            gdp_wmma_w4 && T > kNcGemvMaxRows && gdp_householder_prefill_wmma_supported(hr, kNcGdpDk, kNcGdpDv);
        const bool     gdp_wmma5 =
            gdp_wmma_w5 && T > kNcGemvMaxRows && nc_gdp_wmma_w5_supported(hr, kNcGdpDk, kNcGdpDv);
        NC_TRY(each([&](uint32_t r) {
            Workspace&          w  = ws[r];
            const NcBlockViews& v  = V(r);
            HipStream&          s  = stream(r);
            const NcRecordView  cs = g.pool_->gdp_conv(r, b.mixer_ordinal);
            const NcRecordView  ss = g.pool_->gdp_state(r, b.mixer_ordinal);
            const NcLinW        lq{v.gdp_wq, v.q[kNcLinGdpWq]}, lk{v.gdp_wk, v.q[kNcLinGdpWk]};
            const NcLinW        lv{v.gdp_wv, v.q[kNcLinGdpWv]}, lg{v.gdp_wo_gate, v.q[kNcLinGdpWoGate]};
            bool use_qkvg = false;
            bool use_db   = false;
            if (sm) {
                // ONE grouped GEMV: q | k | v straight into the packed qkv rows (no pack_qkv), gate, decay, beta
                // (+ MoE router gate and latent down-projection over sc).
                std::array<NcGemvSeg, kNcGemvMaxSegs> sg{};
                uint32_t                              n = 0;
                if (v.gdp_wqkv.valid()) {
                    sg[n++] = nc_seg(NcLinW{v.gdp_wqkv, {}}, w.qkv, C);
                } else {
                    sg[n++] = nc_seg(lq, w.qkv, qd, C);
                    sg[n++] = nc_seg(lk, tail(w.qkv, uint64_t(qd) * kBf16), kd, C);
                    sg[n++] = nc_seg(lv, tail(w.qkv, uint64_t(qd + kd) * kBf16), vd, C);
                }
                sg[n++] = nc_seg(lg, w.gate, od);
                sg[n++] = nc_seg(NcLinW{v.gdp_w_decay, {}}, w.dec, nh);
                sg[n++] = nc_seg(NcLinW{v.gdp_w_beta, {}}, w.beta, nh * hr);
                if (b.is_moe()) n += moe_gemv_segs(r, V(r), sg.data() + n);
                NC_TRY(gemv(s, w.xn, T, dim, sg.data(), n));
            } else {
                // Back-to-back projections of xn (nothing writes xn in between): reuse fused FP8 quant if present.
                const bool xn_hit = fp8x_matches(r, w.xn, T, dim);
                use_qkvg          = gdp_concat_r3 && !v.gdp_wqkv.valid() && v.gdp_wqkvg_q.valid() &&
                           fp8_wmma_w5_ok(NcLinW{{}, v.gdp_wqkvg_q}, r, T, C + od, dim, false);
                use_db = gdp_concat_r3 && v.gdp_w_db.valid() && !exact;
                if (use_qkvg) {
                    // [R3] Single concatenated FP8 WMMA [wq|wk|wv|wo_gate] -> w.qkvg [T, C + od] (eliminates 3 GEMMs +
                    // pack_qkv; 0-bit identical when qd, kd, vd, od % 128 == 0).
                    NC_TRY(mm(r, w.xn, NcLinW{{}, v.gdp_wqkvg_q}, w.qkvg, T, C + od, dim, false, /*reuse_x=*/xn_hit));
                } else if (v.gdp_wqkv.valid()) {
                    NC_TRY(gemm(r, w.xn, v.gdp_wqkv, w.qkv, M, C, dim, false));
                    NC_TRY(mm(r, w.xn, lg, w.gate, T, od, dim, false, /*reuse_x=*/xn_hit));
                } else {
                    NC_TRY(mm(r, w.xn, lq, w.gq, T, qd, dim, false, /*reuse_x=*/xn_hit));
                    NC_TRY(mm(r, w.xn, lk, w.gk, T, kd, dim, false, /*reuse_x=*/true));
                    NC_TRY(mm(r, w.xn, lv, w.gv, T, vd, dim, false, /*reuse_x=*/true));
                    NC_TRY(mm(r, w.xn, lg, w.gate, T, od, dim, false, /*reuse_x=*/true));
                    NC_TRY(nck::pack_qkv(s, w.gq, w.gk, w.gv, w.qkv, T, qd, kd, vd));
                }
                if (use_db) {
                    NC_TRY(gemm_row_invariant(r, w.xn, v.gdp_w_db, w.db, T, nh + nh * hr, dim, false));
                } else {
                    NC_TRY(gemm_row_invariant(r, w.xn, v.gdp_w_decay, w.dec, T, nh, dim, false));
                    NC_TRY(gemm_row_invariant(r, w.xn, v.gdp_w_beta, w.beta, T, nh * hr, dim, false));
                }
            }
            // conv1d + SiLU writes q / k / v straight into the Householder layouts (no split_qkv copy; reads strided
            // [q|k|v] directly from w.qkvg when use_qkvg is active).
            const DeviceView conv_in = use_qkvg ? w.qkvg : w.qkv;
            const uint32_t   conv_ld = use_qkvg ? (C + od) : 0u;
            NC_TRY(nck::gdp_conv1d_silu_split(s, conv_in, v, cs, dsc[r], w.gq, w.gk, w.gv, qd, kd, vd,
                                              D.gdp_conv_kernel, conv_ld));
            const DeviceView dec_v  = use_db ? w.db : w.dec;
            const DeviceView beta_v = use_db ? tail(w.db, uint64_t(nh) * kBf16) : w.beta;
            const uint32_t   db_ld  = use_db ? (nh + nh * hr) : 0u;
            // Prefill (never rows-exact): [NC-W5] 2-pass parallel chunked WY on BF16 WMMA, else [NC-W4] 1-pass,
            // else exact recurrent step (falling back cleanly before enqueuing anything).
            bool wy = false;
            if (gdp_wmma5 && !sm && !exact && w.gdp_wy_ws.valid()) {
                fp8x[r] = Fp8XKey{};   // gdp_wy_ws may alias x_fp8 via moe_ws
                const Status gst = nck::gdp_householder_wmma_w5(s, w.gq, w.gk, w.gv, dec_v, beta_v, v, ss, dsc[r], w.o,
                                                                w.gdp_wy_ws, nh, hr, db_ld, db_ld);
                if (!gst.ok() && gst.code != ErrorCode::InvalidArgument && gst.code != ErrorCode::Unsupported) return gst;
                wy = gst.ok();
            }
            if (!wy && gdp_wmma && !sm && !exact) {
                const Status gst = nck::gdp_householder_wmma(s, w.gq, w.gk, w.gv, dec_v, beta_v, v, ss, dsc[r], w.o, nh,
                                                             hr, db_ld, db_ld);
                if (!gst.ok() && gst.code != ErrorCode::InvalidArgument && gst.code != ErrorCode::Unsupported) return gst;
                wy = gst.ok();
            }
            if (!wy) {
                NC_TRY(nck::gdp_householder(s, w.gq, w.gk, w.gv, dec_v, beta_v, v, ss, dsc[r], w.o, nh, hr, db_ld,
                                            db_ld));
            }
            const DeviceView gate_v  = use_qkvg ? tail(w.qkvg, uint64_t(C) * kBf16) : w.gate;
            const uint32_t   gate_ld = use_qkvg ? (C + od) : 0u;
            NC_TRY(nck::gdp_gated_rmsnorm(s, w.o, gate_v, v.gdp_o_norm, w.y, T, nh, D.gdp_v_head_dim, eps, gate_ld));
            return mm(r, w.y, NcLinW{v.gdp_wo, v.q[kNcLinGdpWo]}, w.mix_out, T, dim, od, false);
        }));
    } else {
        const uint32_t nq     = D.dsa_heads_local(t);
        (void)nq;
        NC_TRY(each([&](uint32_t r) {
            std::array<NcGemvSeg, 2> extra{};
            const uint32_t           ne = (b.is_moe() && sm) ? moe_gemv_segs(r, V(r), extra.data()) : 0u;
            return dsa_mixer(r, V(r), b.mixer_ordinal, dsc[r], T, extra.data(), ne);
        }));
    }
    // [R2] The routed MoE reads only sc and writes only moe_y: reduce mix_out next to it.
    if (overlap) {
        NC_TRY(allreduce_aux({ws[0].mix_out, ws[1].mix_out}, T, dim, &PfOverlapEvents::mix_in, &PfOverlapEvents::mix_out));
        ++pf_overlap_blocks;
    }
    // ---- 2. routed shortcut MoE (sc only): router + experts -> moe_y, BEFORE the mixer AllReduce ----
    if (b.is_moe()) {
        (void)prof_phase(NcPfPhase::MoeRouted);
        NC_TRY(each([&](uint32_t r) { return moe_routed(r, V(r), T, /*gemv_done=*/sm, moe_y_at(r, T)); }));
    }
    // [R2] The shared expert needs only mix_out: reduce moe_y next to it (moe_up_shared waits for y_out). Both reductions are
    // element-wise, so splitting [moe_y | mix_out] in two calls changes no bit.
    if (overlap) {
        NC_TRY(allreduce_aux({moe_y_at(0u, T), moe_y_at(1u, T)}, T, lat, &PfOverlapEvents::y_in, &PfOverlapEvents::y_out));
        NC_TRY(each([&](uint32_t r) { return stream(r).wait_event(*pf_ev[r].mix_out); }));
    }
    (void)prof_phase(NcPfPhase::Residual);

    // ---- 3 & 4. MoE blocks: [W9] 1-WG fused P2P [mix_out|moe_y] + wide write + xf & moe_yn norms when eligible ----
    bool mixmoe_fused_done = false;
    if (!overlap && b.is_moe() && fuse_mix_moe && p2p_mixmoe_w9 && p2p_wide_w4 && t == 2u) {
        std::array<NcWideWrite, kNcMaxTpRanks> wr{};
        std::array<NcWideRead, kNcMaxTpRanks>  rd{};
        bool                                   ok = true;
        for (uint32_t r = 0; r < t; ++r) {
            Workspace&          w  = ws[r];
            const NcBlockViews& v  = V(r);
            const DeviceView    my = moe_y_at(r, T);
            wr[r]                  = NcWideWrite{w.mix_out, DeviceView{}, v.attn_wr.write_logits,
                                v.attn_wr.retention_logits, mf};
            rd[r]                  = NcWideRead{v.ffn_wr.read_logits, v.ffn_norm, w.xf};
            ok                     = ok && nc_p2p_mixmoe_wide_norm_supported(w.ar, T, D.num_residuals, dim, lat, 1u) &&
                 aligned16(w.streams) && aligned16(wr[r].update) && aligned16(my) && aligned16(rd[r].norm_w) &&
                 aligned16(rd[r].out);
        }
        if (ok) {
            ++ar_calls;
            NC_TRY(each([&](uint32_t r) {
                Workspace&          w = ws[r];
                const NcBlockViews& v = V(r);
                return launch_nc_p2p_mixmoe_wide_norm_fused(stream(r), w.ar, w.streams, wr[r], &rd[r], 1u,
                                                            moe_y_at(r, T), v.moe_expert_norm, w.moe_yn, T,
                                                            D.num_residuals, dim, lat, eps);
            }));
            mixmoe_fused_done = true;
        }
    }

    if (!mixmoe_fused_done) {
        // ---- 3. MoE blocks: mixer AllReduce (fused with the routed latent [moe_y | mix_out]) ----
        // (Dense / no-FFN blocks: the mix_out AllReduce directly feeds the step-4 write, see wide_write_ar.)
        if (overlap) {
            // both halves are on the auxiliary stream
        } else if (b.is_moe() && fuse_mix_moe) {
            std::array<DeviceView, kNcMaxTpRanks> v{};
            for (uint32_t r = 0; r < t; ++r) v[r] = mixmoe_at(r, T);
            NC_TRY(allreduce_shaped(v, T, lat + dim));
        } else if (b.is_moe()) {
            NC_TRY(allreduce_shaped(&Workspace::mix_out, T, dim));
            std::array<DeviceView, kNcMaxTpRanks> v{};
            for (uint32_t r = 0; r < t; ++r) v[r] = moe_y_at(r, T);
            NC_TRY(allreduce_shaped(v, T, lat));
        }

        // ---- 4. mixer write, fused with the FFN read (or, without an FFN, with the next consumer's reads); for
        //      non-MoE blocks preceded by the mix_out AllReduce (TP = 2 decode: one fused P2P launch) ----
        NC_TRY(wide_write_ar(b.is_moe() ? nullptr : &Workspace::mix_out, T,
                             [&](uint32_t r, NcWideWrite* wr, NcWideRead* rd) -> uint32_t {
                                 Workspace&          w = ws[r];
                                 const NcBlockViews& v = V(r);
                                 *wr = NcWideWrite{w.mix_out, DeviceView{}, v.attn_wr.write_logits,
                                                   v.attn_wr.retention_logits, mf};
                                 if (b.has_ffn()) {
                                     rd[0] = NcWideRead{v.ffn_wr.read_logits, v.ffn_norm, w.xf};
                                     const bool ffn_fp8 = b.ffn == NcFfnKind::Dense ? v.q[kNcLinFfnW1].valid()
                                                                                    : v.q[kNcLinSharedW1].valid();
                                     if (ffn_fp8) attach_wide_fp8(r, T, &rd[0]);
                                     return 1u;
                                 }
                                 return next_reads(r, next, head_read, rd, T);
                             }));
    }
    if (!b.has_ffn()) return Status::Ok();

    // ---- 5. FFN ----
    (void)prof_phase(b.ffn == NcFfnKind::Dense ? NcPfPhase::Dense : NcPfPhase::MoeShared);
    const bool shared_ovl = overlap && shared_ar_ovl_r3;
    if (b.ffn == NcFfnKind::Dense) {
        const uint32_t hl = D.hidden_local(t);
        NC_TRY(each([&](uint32_t r) {
            Workspace&          w = ws[r];
            const NcBlockViews& v = V(r);
            HipStream&          s = stream(r);
            NC_TRY(mm(r, w.xf, NcLinW{v.ffn_w1, v.q[kNcLinFfnW1]}, w.ffn_h, T, hl, dim, false,
                      /*reuse_x=*/fp8x_matches(r, w.xf, T, dim)));
            const NcLinW     l2{v.ffn_w2, v.q[kNcLinFfnW2]};
            const DeviceView w2v = l2.q.valid() ? l2.q.q : l2.w;
            if (sm && sparse_ffn_w9 && (hl % 16u == 0u) && D.tanh_clamp > 0.0f && aligned16(w.ffn_h) && aligned16(w2v)) {
                return gemv_relu2_sparse(s, w.ffn_h, l2, w.ffn_out, T, dim, hl, D.tanh_clamp);
            }
            NC_TRY(nck::clamped_relu2(s, w.ffn_h, w.ffn_a, uint64_t(T) * hl, D.tanh_clamp));
            return mm(r, w.ffn_a, l2, w.ffn_out, T, dim, hl, false);
        }));
    } else if (shared_ovl) {
        // [R3] Overlap shared_out PCIe AllReduce on aux_stream behind rmsnorm_bf16 + moe_up_proj.
        // Strict FIFO on aux_stream: mix_out -> moe_y -> shared_out (rank-symmetric, deadlock-free, 0-bit exact).
        const uint32_t sl = D.shared_hidden_local(t);
        NC_TRY(each([&](uint32_t r) {
            Workspace&          w = ws[r];
            const NcBlockViews& v = V(r);
            HipStream&          s = stream(r);
            NC_TRY(mm(r, w.xf, NcLinW{v.shared_w1, v.q[kNcLinSharedW1]}, w.shared_h, T, sl, dim, false,
                      /*reuse_x=*/fp8x_matches(r, w.xf, T, dim)));
            NC_TRY(nck::clamped_relu2(s, w.shared_h, w.shared_a, uint64_t(T) * sl, D.tanh_clamp));
            return mm(r, w.shared_a, NcLinW{v.shared_w2, v.q[kNcLinSharedW2]}, w.shared_out, T, dim, sl, false);
        }));
        NC_TRY(allreduce_aux({ws[0].shared_out, ws[1].shared_out}, T, dim, &PfOverlapEvents::sh_in,
                             &PfOverlapEvents::sh_out));
        NC_TRY(each([&](uint32_t r) {
            Workspace&          w = ws[r];
            const NcBlockViews& v = V(r);
            HipStream&          s = stream(r);
            NC_TRY(s.wait_event(*pf_ev[r].y_out));
            NC_TRY(nck::rmsnorm_bf16(s, moe_y_at(r, T), v.moe_expert_norm, w.moe_yn, T, lat, eps));
            NC_TRY(mm(r, w.moe_yn, NcLinW{v.moe_up_proj, v.q[kNcLinMoeUp]}, w.routed, T, dim, lat, false));
            return s.wait_event(*pf_ev[r].sh_out);
        }));
    } else {
        // routed up-projection (replicated) + shared expert on the POST-mixer streams (xf).
        NC_TRY(each([&](uint32_t r) {
            return moe_up_shared(r, V(r), T, moe_y_at(r, T), mixmoe_fused_done, overlap ? pf_ev[r].y_out.get() : nullptr);
        }));
    }

    // ---- 6. FFN AllReduce (dense: ffn_out; MoE: the shared-expert partial -- `routed` is replicated) + FFN write,
    //      fused with the next consumer's reads (next block's xn [+ sc], or the head readout) ----
    const bool moe = b.ffn == NcFfnKind::Moe;
    (void)prof_phase(NcPfPhase::Residual);
    DeviceView Workspace::*ffn_ar = moe ? (shared_ovl ? nullptr : &Workspace::shared_out) : &Workspace::ffn_out;
    return wide_write_ar(ffn_ar, T,
                         [&](uint32_t r, NcWideWrite* wr, NcWideRead* rd) -> uint32_t {
                             Workspace&          w = ws[r];
                             const NcBlockViews& v = V(r);
                             *wr = NcWideWrite{moe ? w.routed : w.ffn_out, moe ? w.shared_out : DeviceView{},
                                               v.ffn_wr.write_logits, v.ffn_wr.retention_logits, mf};
                             return next_reads(r, next, head_read, rd, T);
                         });
}

// =====================================================================================================================
// Shared mixer / MoE pieces (trunk blocks and the MTP layer)
// =====================================================================================================================
// Router gate (F32 logits) + latent down-projection over sc, as two GEMV segments.
uint32_t NemoChonkGraph::Impl::moe_gemv_segs(uint32_t r, const NcBlockViews& v, NcGemvSeg* sg) {
    Workspace&           w = ws[r];
    const NemoChonkDims& D = d();
    sg[0]   = nc_seg(NcLinW{v.moe_gate, {}}, w.router_logits, D.num_experts, 0u, true);
    sg[1]   = nc_seg(NcLinW{v.moe_down_proj, v.q[kNcLinMoeDown]}, w.z, D.expert_latent_dim);
    sg[0].x = sg[1].x = w.sc;
    sg[0].k = sg[1].k = D.dim;
    return 2u;
}

// [R1] The cache-filling part of dsa_mixer alone: k, v and indexer-k projections of xn -> KV rows. Same kernels, T and
// (shared) FP8 quantization of xn as the full mixer, whose q / indexer-q / weights outputs never feed these rows.
Status NemoChonkGraph::Impl::dsa_kv_rows(uint32_t r, const NcBlockViews& v, uint32_t layer, const NcStepDesc& sd,
                                         uint32_t T) {
    const NemoChonkDims& D   = d();
    const uint32_t       dim = D.dim, hd = D.dsa_head_dim, ihd = D.index_head_dim, kvd = D.dsa_kv_heads * hd;
    Workspace&           w   = ws[r];
    HipStream&           s   = stream(r);
    const NcLinW lk{v.dsa_wk, v.q[kNcLinDsaWk]}, lv{v.dsa_wv, v.q[kNcLinDsaWv]}, lik{v.idx_wk, v.q[kNcLinIdxWk]};
    if (small(T)) {
        const std::array<NcGemvSeg, 3> sg{nc_seg(lk, w.dk, kvd), nc_seg(lv, w.dv, kvd), nc_seg(lik, w.ki_raw, ihd)};
        NC_TRY(gemv(s, w.xn, T, dim, sg.data(), 3u));
    } else if (const NcDsaConcatPlan cp{D.dsa_heads_local(tp()) * hd, kvd, kvd, ihd};
               dsa_concat_ok(r, v, cp, T, cp.kv_cols())) {
        NC_TRY(mm(r, w.xn, dsa_concat_lin(v, cp.off_k(), cp.kv_cols()), w.dsa_cat, T, cp.kv_cols(), dim, false));
        NC_TRY(nck::split_cols4_bf16(s, w.dsa_cat, w.dk, w.dv, w.ki_raw, DeviceView{}, T, cp.k, cp.v, cp.ik, 0u));
    } else {
        NC_TRY(mm(r, w.xn, lk, w.dk, T, kvd, dim, false));
        NC_TRY(mm(r, w.xn, lv, w.dv, T, kvd, dim, false, /*reuse_x=*/true));
        NC_TRY(mm(r, w.xn, lik, w.ki_raw, T, ihd, dim, false, /*reuse_x=*/true));
    }
    NC_TRY(nck::layernorm_bf16(s, w.ki_raw, v.idx_k_norm_w, v.idx_k_norm_b, w.ki, T, ihd, D.indexer_eps));
    return nck::dsa_kv_cache_write(s, w.dk, w.dv, w.ki, dsa_cache(r, layer), sd, hd, ihd);
}

// DSA mixer xn -> mix_out (pre-AllReduce partial) on cache layer `layer`; `extra` GEMV segments ride along the
// small-T projection launch. `kv_done`: this step's cache rows were already written by dsa_kv_rows (never rewrite them
// here: another T may take another kernel path and change their bits).
Status NemoChonkGraph::Impl::dsa_mixer(uint32_t r, const NcBlockViews& v, uint32_t layer, const NcStepDesc& sd,
                                       uint32_t T, const NcGemvSeg* extra, uint32_t n_extra, bool kv_done) {
    const NemoChonkDims& D      = d();
    const uint32_t       t      = tp();
    const uint32_t       dim    = D.dim;
    const uint32_t       nq     = D.dsa_heads_local(t);
    const uint32_t       nkv    = D.dsa_kv_heads;
    const uint32_t       hd     = D.dsa_head_dim;
    const uint32_t       ih     = D.index_heads;
    const uint32_t       ihd    = D.index_head_dim;
    const uint32_t       topk   = D.index_topk;
    const float          wscale = 1.0f / std::sqrt(float(ih * ihd));
    Workspace&           w      = ws[r];
    HipStream&           s      = stream(r);
    const NcDsaCacheView cache  = dsa_cache(r, layer);
    const NcLinW lq{v.dsa_wq, v.q[kNcLinDsaWq]}, lk{v.dsa_wk, v.q[kNcLinDsaWk]}, lv{v.dsa_wv, v.q[kNcLinDsaWv]};
    const NcLinW lik{v.idx_wk, v.q[kNcLinIdxWk]}, liq{v.idx_wq_b, v.q[kNcLinIdxWqB]};
    const NcLinW liw{v.idx_weights_proj, {}};
    if (sd.sparse) {
        NC_TRY(nck::layernorm_bf16(s, w.xn, v.idx_q_norm_w, v.idx_q_norm_b, w.qi_in, T, dim, D.indexer_eps));
    }
    if (small(T)) {
        // ONE grouped GEMV: q, k, v, indexer k over xn (+ indexer weights over xn and indexer q over qi_in when the
        // indexer runs, + the caller's extra segments, e.g. the MoE router gate and latent down-projection over sc).
        std::array<NcGemvSeg, kNcGemvMaxSegs> sg{};
        uint32_t                              n = 0;
        sg[n++] = nc_seg(lq, w.dq, nq * hd);
        if (!kv_done) {
            sg[n++] = nc_seg(lk, w.dk, nkv * hd);
            sg[n++] = nc_seg(lv, w.dv, nkv * hd);
            sg[n++] = nc_seg(lik, w.ki_raw, ihd);
        }
        if (sd.sparse) {
            sg[n++] = nc_seg(liw, w.wi, ih);
            sg[n]   = nc_seg(liq, w.qi, ih * ihd);
            sg[n].x = w.qi_in;
            sg[n].k = dim;
            ++n;
        }
        for (uint32_t i = 0; i < n_extra && n < kNcGemvMaxSegs; ++i) sg[n++] = extra[i];
        NC_TRY(gemv(s, w.xn, T, dim, sg.data(), n));
    } else {
        // Back-to-back projections of xn (qi_in was written by the layernorm above, before any of them): reuse fused
        // FP8 quant if present.
        const NcDsaConcatPlan cp{nq * hd, nkv * hd, nkv * hd, ihd};
        if (!kv_done && dsa_concat_ok(r, v, cp, T, cp.cols())) {
            // [C2R1] One FP8 WMMA [wq|wk|wv|idx_wk] then a bit-exact column split (0-bit: 128-aligned segments).
            NC_TRY(mm(r, w.xn, dsa_concat_lin(v, 0u, cp.cols()), w.dsa_cat, T, cp.cols(), dim, false,
                      /*reuse_x=*/fp8x_matches(r, w.xn, T, dim)));
            NC_TRY(nck::split_cols4_bf16(s, w.dsa_cat, w.dq, w.dk, w.dv, w.ki_raw, T, cp.q, cp.k, cp.v, cp.ik));
        } else {
            NC_TRY(mm(r, w.xn, lq, w.dq, T, nq * hd, dim, false, /*reuse_x=*/fp8x_matches(r, w.xn, T, dim)));
            if (!kv_done) {
                NC_TRY(mm(r, w.xn, lk, w.dk, T, nkv * hd, dim, false, /*reuse_x=*/true));
                NC_TRY(mm(r, w.xn, lv, w.dv, T, nkv * hd, dim, false, /*reuse_x=*/true));
                NC_TRY(mm(r, w.xn, lik, w.ki_raw, T, ihd, dim, false, /*reuse_x=*/true));
            }
        }
        if (sd.sparse) {
            NC_TRY(gemm_row_invariant(r, w.xn, v.idx_weights_proj, w.wi, T, ih, dim, false));
            NC_TRY(mm(r, w.qi_in, liq, w.qi, T, ih * ihd, dim, false));
        }
    }
    // Indexer keys are cached for every position (replicated on every rank: identical inputs -> identical top-k on
    // both ranks).
    if (!kv_done) {
        NC_TRY(nck::layernorm_bf16(s, w.ki_raw, v.idx_k_norm_w, v.idx_k_norm_b, w.ki, T, ihd, D.indexer_eps));
        NC_TRY(nck::dsa_kv_cache_write(s, w.dk, w.dv, w.ki, cache, sd, hd, ihd));
    }
    DeviceView sel;   // empty => exact dense attention (every row has pos + 1 <= topk)
    if (sd.sparse) {
        // scores_stride >= max_ctx keeps every causal position (the kernel clamps L to the stride); rows are chunked
        // so [rows, stride] F32 fits the fixed scratch. Graph-sized steps use a power-of-two bucket.
        const uint32_t stride = sd.idx_stride;
        const uint32_t rows =
            std::max<uint32_t>(1u, uint32_t(std::min<uint64_t>(T, score_bytes / (uint64_t(stride) * kF32))));
        const bool use_idx_wmma = idx_wmma_w10 && !small(T) && !exact && T >= 64u &&
                                  dsa_indexer_scores_wmma_supported(ih, ihd);
        for (uint32_t r0 = 0; r0 < T; r0 += rows) {
            const uint32_t   n   = std::min(rows, T - r0);
            const DeviceView qir = w.qi.slice(uint64_t(r0) * ih * ihd * kBf16, uint64_t(n) * ih * ihd * kBf16);
            const DeviceView wir = w.wi.slice(uint64_t(r0) * ih * kBf16, uint64_t(n) * ih * kBf16);
            const DeviceView tsr = sd.tok_slot.slice(uint64_t(r0) * kI32, uint64_t(n) * kI32);
            const DeviceView tpr = sd.tok_pos.slice(uint64_t(r0) * kI32, uint64_t(n) * kI32);
            const DeviceView tkr = w.topk_pos.slice(uint64_t(r0) * topk * kI32, uint64_t(n) * topk * kI32);
            bool             wm_idx = false;
            if (use_idx_wmma && aligned16(qir)) {
                const Status ist = nck::dsa_indexer_scores_wmma(s, qir, wir, cache, tsr, tpr, w.scores, stride, n, ih,
                                                                ihd, topk, wscale);
                if (!ist.ok() && ist.code != ErrorCode::InvalidArgument && ist.code != ErrorCode::Unsupported) return ist;
                if (ist.ok()) {
                    NC_TRY(launch_dsa_indexer_select(s, w.scores, tsr, tpr, tkr, n, stride, topk, g.opts_.max_slots,
                                                     nc_dsa_cutoff_1pass_enabled()));
                    wm_idx = true;
                }
            }
            if (!wm_idx) {
                NC_TRY(nck::dsa_indexer_topk(s, qir, wir, cache, tsr, tpr, w.scores, stride, tkr, n, ih, ihd, topk,
                                             wscale));
            }
        }
        sel = w.topk_pos.slice(0, uint64_t(T) * topk * kI32);
    }
    // Prefill (never rows-exact): BF16-WMMA MQA (falls back to the SIMT kernel when the launcher rejects the shape /
    // alignment before enqueuing anything). `sel` comes from launch_dsa_indexer_topk -> strictly ascending & unique.
    bool wm = false;
    if (mqa_wmma_w4 && !small(T) && !exact && T > kNcGemvMaxRows && dsa_mqa_prefill_wmma_supported(nq, hd)) {
        const Status mst = nck::dsa_mqa_wmma(s, w.dq, cache, sd, sel, w.attn_o, nq, hd, topk,
                                             /*topk_sorted_unique=*/sel.valid());
        if (!mst.ok() && mst.code != ErrorCode::InvalidArgument && mst.code != ErrorCode::Unsupported) return mst;
        wm = mst.ok();
    }
    if (!wm) {
        const DeviceView sk =
            (mqa_splitk_w5 && T <= kNcMqaSplitkMaxTokens && sd.idx_stride >= 512u) ? w.mqa_splitk_ws : DeviceView{};
        if (sk.valid()) fp8x[r] = Fp8XKey{};   // mqa_splitk_ws may alias x_fp8 via moe_ws
        NC_TRY(nck::dsa_sparse_mqa(s, w.dq, cache, sd, sel, w.attn_o, nq, hd, topk, sk));
    }
    return mm(r, w.attn_o, NcLinW{v.dsa_wo, v.q[kNcLinDsaWo]}, w.mix_out, T, dim, nq * hd, false);
}

// Routed shortcut MoE over sc -> `my` (pre-AllReduce latent partial). `gemv_done`: the router logits and z were
// produced by a preceding grouped GEMV.
Status NemoChonkGraph::Impl::moe_routed(uint32_t r, const NcBlockViews& v, uint32_t T, bool gemv_done,
                                        const DeviceView& my) {
    const NemoChonkDims& D   = d();
    const uint32_t       E   = D.num_experts, kk = D.moe_topk, lat = D.expert_latent_dim;
    const uint32_t       il  = D.expert_hidden_local(tp()), dim = D.dim;
    Workspace&           w   = ws[r];
    HipStream&           s   = stream(r);
    if (!gemv_done) {
        if (small(T)) {
            std::array<NcGemvSeg, 2> sg{};
            moe_gemv_segs(r, v, sg.data());
            NC_TRY(gemv(s, w.sc, T, dim, sg.data(), 2u));
        } else {
            NC_TRY(gemm_row_invariant(r, w.sc, v.moe_gate, w.router_logits, T, E, dim, true));
            NC_TRY(mm(r, w.sc, NcLinW{v.moe_down_proj, v.q[kNcLinMoeDown]}, w.z, T, lat, dim, false));
        }
    }
    NC_TRY(nck::moe_router_topk(s, w.router_logits, v.moe_router_bias, w.topk_ids, w.topk_w, T, E, kk, D.routed_scale,
                                D.router_bias_on_logits));
    // Row chunks bound the MoE scratch. Large chunks run the grouped-expert WMMA path (expert weights read once per
    // 32-pair tile instead of once per pair); small ones (`2 <= n <= 32`) run [NC-W5] 0-bit-diff dedup SIMT, else SIMT.
    fp8x[r] = Fp8XKey{};   // moe_ws is overwritten below (may alias x_fp8)
    const bool     use_e4m3_grouped = moe_grouped && !exact && moe_min_t > 0u && moe_fp8_w4 && moe_e4m3_inter_w10 &&
                                      T >= moe_min_t;
    const uint32_t step_rows        = use_e4m3_grouped ? moe_rows : moe_rows_f32;
    for (uint32_t r0 = 0; r0 < T; r0 += step_rows) {
        const uint32_t   n   = std::min(step_rows, T - r0);
        const DeviceView zr  = w.z.slice(uint64_t(r0) * lat * kBf16, uint64_t(n) * lat * kBf16);
        const DeviceView idr = w.topk_ids.slice(uint64_t(r0) * kk * kI32, uint64_t(n) * kk * kI32);
        const DeviceView wtr = w.topk_w.slice(uint64_t(r0) * kk * kF32, uint64_t(n) * kk * kF32);
        const DeviceView yr  = my.slice(uint64_t(r0) * lat * kBf16, uint64_t(n) * lat * kBf16);
        if (moe_grouped && !exact && moe_min_t > 0u && n >= moe_min_t) {
            if (moe_fp8_w4 && moe_e4m3_inter_w10) {
                NC_TRY(nck::mxfp4_moe_forward_grouped_fp8_e4m3(s, zr, idr, wtr, v, w.moe_ws, yr, n, E, kk, lat, il,
                                                               D.tanh_clamp));
            } else if (moe_fp8_w4) {
                NC_TRY(nck::mxfp4_moe_forward_grouped_fp8(s, zr, idr, wtr, v, w.moe_ws, yr, n, E, kk, lat, il,
                                                          D.tanh_clamp));
            } else {
                NC_TRY(nck::mxfp4_moe_forward_grouped(s, zr, idr, wtr, v, w.moe_ws, yr, n, E, kk, lat, il,
                                                      D.tanh_clamp));
            }
            if (r == 0u) ++moe_grouped_launches;
        } else {
            const bool allow_dedup = moe_dedup_w5 && n >= 8u && n <= kNcMoeSmallDedupMaxTokens &&
                                     w.moe_dedup_ws.valid();
            // Ensure SIMT/dedup workspace does not exceed moe_ws even on a small tail of a 4K chunk,
            // and check mxfp4_moe_small_dedup_supported per sub-chunk `sn` so `sn == 1` falls back cleanly.
            for (uint32_t s0 = 0; s0 < n; s0 += moe_rows_f32) {
                const uint32_t   sn = std::min(moe_rows_f32, n - s0);
                const DeviceView sz = zr.slice(uint64_t(s0) * lat * kBf16, uint64_t(sn) * lat * kBf16);
                const DeviceView si = idr.slice(uint64_t(s0) * kk * kI32, uint64_t(sn) * kk * kI32);
                const DeviceView sw = wtr.slice(uint64_t(s0) * kk * kF32, uint64_t(sn) * kk * kF32);
                const DeviceView sy = yr.slice(uint64_t(s0) * lat * kBf16, uint64_t(sn) * lat * kBf16);
                if (nc_moe_subchunk_use_small_dedup(allow_dedup, sn, E, kk)) {
                    NC_TRY(nck::mxfp4_moe_small_dedup(s, sz, si, sw, v, w.moe_ws, w.moe_dedup_ws, sy, sn, E, kk, lat,
                                                      il, D.tanh_clamp));
                } else {
                    NC_TRY(nck::mxfp4_moe_forward(s, sz, si, sw, v, w.moe_ws, sy, sn, E, kk, lat, il, D.tanh_clamp));
                }
            }
        }
    }
    return Status::Ok();
}

// Routed up-projection (my -> rmsnorm -> routed) + shared expert over xf -> shared_out (pre-AllReduce partial).
// `my_ready` [R2] (prefill only): `my` is still being reduced on the auxiliary stream; the shared expert runs first, then the
// main stream waits for the event. The two branches share no buffer but x_fp8, which every mm() refills for itself.
Status NemoChonkGraph::Impl::moe_up_shared(uint32_t r, const NcBlockViews& v, uint32_t T, const DeviceView& my,
                                           bool moe_yn_done, const HipEvent* my_ready) {
    const NemoChonkDims& D   = d();
    const uint32_t       dim = D.dim, lat = D.expert_latent_dim, sl = D.shared_hidden_local(tp());
    Workspace&           w   = ws[r];
    HipStream&           s   = stream(r);
    const NcLinW         lu{v.moe_up_proj, v.q[kNcLinMoeUp]}, l1{v.shared_w1, v.q[kNcLinSharedW1]};
    if (my_ready != nullptr) {
        NC_TRY(mm(r, w.xf, l1, w.shared_h, T, sl, dim, false, /*reuse_x=*/fp8x_matches(r, w.xf, T, dim)));
        NC_TRY(nck::clamped_relu2(s, w.shared_h, w.shared_a, uint64_t(T) * sl, D.tanh_clamp));
        NC_TRY(mm(r, w.shared_a, NcLinW{v.shared_w2, v.q[kNcLinSharedW2]}, w.shared_out, T, dim, sl, false));
        NC_TRY(s.wait_event(*my_ready));
        NC_TRY(nck::rmsnorm_bf16(s, my, v.moe_expert_norm, w.moe_yn, T, lat, D.rms_eps));
        return mm(r, w.moe_yn, lu, w.routed, T, dim, lat, false);
    }
    if (!moe_yn_done) NC_TRY(nck::rmsnorm_bf16(s, my, v.moe_expert_norm, w.moe_yn, T, lat, D.rms_eps));
    if (small(T)) {
        // ONE GEMV launch: up-projection (x = moe_yn, K = latent) + shared w1 (x = xf, K = dim).
        std::array<NcGemvSeg, 2> sg{nc_seg(lu, w.routed, dim), nc_seg(l1, w.shared_h, sl)};
        sg[0].x = w.moe_yn, sg[0].k = lat;
        sg[1].x = w.xf, sg[1].k = dim;
        NC_TRY(gemv(s, DeviceView{}, T, dim, sg.data(), 2u));
    } else {
        // [NC-W10] Run shared_w1 on w.xf FIRST so it consumes the fused FP8 quant of w.xf emitted in step 4 without
        // a standalone k_nc_fp8_quant_rows launch (routed and shared_h are independent).
        NC_TRY(mm(r, w.xf, l1, w.shared_h, T, sl, dim, false, /*reuse_x=*/fp8x_matches(r, w.xf, T, dim)));
        NC_TRY(mm(r, w.moe_yn, lu, w.routed, T, dim, lat, false));
    }
    const NcLinW     l2{v.shared_w2, v.q[kNcLinSharedW2]};
    const DeviceView w2v = l2.q.valid() ? l2.q.q : l2.w;
    if (small(T) && sparse_ffn_w9 && (sl % 16u == 0u) && D.tanh_clamp > 0.0f && aligned16(w.shared_h) && aligned16(w2v)) {
        return gemv_relu2_sparse(s, w.shared_h, l2, w.shared_out, T, dim, sl, D.tanh_clamp);
    }
    NC_TRY(nck::clamped_relu2(s, w.shared_h, w.shared_a, uint64_t(T) * sl, D.tanh_clamp));
    return mm(r, w.shared_a, l2, w.shared_out, T, dim, sl, false);
}

// =====================================================================================================================
// Body (embedding -> blocks -> lm_head rows): device work only, identical eager and under capture.
// =====================================================================================================================
Status NemoChonkGraph::Impl::run_body(std::span<const NcStepDesc> dsc, uint32_t T) {
    const NemoChonkDims& D    = d();
    const uint32_t       dim  = D.dim;
    const uint32_t       nres = D.num_residuals;

    // ---- embedding (vocab-sharded gather + AllReduce; skipped when host-gathered into x_embed) -> wide residual ----
    if (!embed_host) {
        NC_TRY(each([&](uint32_t r) {
            const NemoChonkRankViews& rv = g.views_[r];
            return nck::embed_gather_tp(stream(r), dsc[r].token_ids, rv.embed, ws[r].x_embed, T, dim, rv.vocab_begin,
                                        rv.vocab_end);
        }));
        NC_TRY(allreduce_shaped(&Workspace::x_embed, T, dim));
    }
    NC_TRY(each([&](uint32_t r) {
        NC_TRY(nck::wide_init(stream(r), ws[r].x_embed, ws[r].streams, T, nres, dim));
        // Block 0's inputs (xn [+ sc]) in one pass over the fresh streams (+ fused FP8 quant of xn on prefill).
        std::array<NcWideRead, kNcWideMaxReads> rd{};
        const uint32_t nr = next_reads(r, &D.blocks[0], false, rd.data(), T);
        fp8x[r]           = Fp8XKey{};
        NC_TRY(launch_wide_residual_fused(stream(r), ws[r].streams, nullptr, rd.data(), nr, T, nres, dim, D.rms_eps));
        if (nr > 0u && rd[0].fp8_q.valid()) fp8x[r] = Fp8XKey{rd[0].out.dev_ptr, T, dim};
        return Status::Ok();
    }));

    // ---- blocks: each block's last streams write is fused with the next block's reads (the last one with the head
    //      readout -> xr when logits rows are requested) ----
    const size_t nb = D.blocks.size();
    for (size_t i = 0; i < nb; ++i) {
        NC_TRY(run_block(D.blocks[i], dsc, T, i + 1u < nb ? &D.blocks[i + 1u] : nullptr, num_rows > 0u));
    }

    (void)prof_phase(NcPfPhase::Other);
    // ---- head: (readout -> final norm already in xr) -> requested rows -> lm_head (F32, vocab shard) or [NC-W5] HS ----
    if (num_rows == 0u) return Status::Ok();
    bool identity = num_rows <= T;
    for (uint32_t i = 0; i < num_rows && identity; ++i) identity = row_tok[i] == i;
    if (er_active_step && identity) {
        const uint32_t Vl = D.vocab_local(tp());
        const uint64_t ab = uint64_t(rows_capp) * kI32;
        NC_TRY(each([&](uint32_t r) {
            Workspace&                w        = ws[r];
            const NemoChonkRankViews& rv       = g.views_[r];
            const bool                fp8_head = rv.output_q.valid();
            const DeviceView          w_lm     = fp8_head ? rv.output_q.q : rv.output;
            const DeviceView          w_sc     = fp8_head ? rv.output_q.scale : DeviceView{};
            const DeviceView          d_ids    = dsc[r].token_ids.slice(kI32, uint64_t(num_rows - 1u) * kI32);
            const DeviceView          s_ids    = w.blob.slice(uint64_t(off_seeds) * kI32,
                                                              uint64_t(kNcEarlyRejectMaxSeeds) * kI32);
            const DeviceView          summ     = tp() == 2u ? w.er_ws.slice(0u, kNcEarlyRejectSummaryBytes)
                                                            : DeviceView{};
            const DeviceView          act_out  = tp() == 1u ? w.er_ws.slice(kNcEarlyRejectSummaryBytes, kI32)
                                                            : DeviceView{};
            return launch_nc_lmhead_early_reject_seed(stream(r), w.xr, num_rows, dim, w_lm, w_sc, rv.vocab_begin, Vl,
                                                      d_ids, s_ids, kNcEarlyRejectMaxSeeds, summ, act_out);
        }));
        if (tp() == 2u) {
            ++ar_calls;
            NC_TRY(each([&](uint32_t r) {
                Workspace& w = ws[r];
                return launch_nc_p2p_early_reject_2rank(stream(r), w.ar,
                                                        w.er_ws.slice(0u, kNcEarlyRejectSummaryBytes),
                                                        w.er_ws.slice(kNcEarlyRejectSummaryBytes, kI32), num_rows);
            }));
        }
        return each([&](uint32_t r) {
            Workspace&                w   = ws[r];
            HipStream&                s   = stream(r);
            const NemoChonkRankViews& rv  = g.views_[r];
            const DeviceView          act = w.er_ws.slice(kNcEarlyRejectSummaryBytes, kI32);
            const NcLinW              l{rv.output, rv.output_q};
            const NcGemvSeg           seg = nc_seg(l, w.logits, Vl, 0u, true);
            NC_TRY(launch_nc_gemv(s, w.xr, num_rows, dim, &seg, 1u, act));
            return launch_nc_argmax_f32(s, w.logits, num_rows, Vl, Vl, w.am.slice(0, ab), w.am.slice(ab, ab), act);
        });
    }
    return each([&](uint32_t r) {
        Workspace&                w  = ws[r];
        HipStream&                s  = stream(r);
        const NemoChonkRankViews& rv = g.views_[r];
        // The GEMV / HeadScreen head reads the normed rows in place when they are already rows 0..n-1 (every pure decode).
        const bool gemv_head = hs_active_step || rv.output_q.valid() || small(num_rows);
        if (gemv_head && identity) {
            return hs_active_step ? head_and_argmax(r, w.xr, num_rows) : head(r, w.xr, num_rows);
        }
        const uint64_t rb = uint64_t(dim) * kBf16;
        for (uint32_t i = 0; i < num_rows;) {   // contiguous runs of token rows -> one d2d copy each
            uint32_t j = i + 1u;
            while (j < num_rows && row_tok[j] == row_tok[j - 1u] + 1u) ++j;
            const uint64_t n = uint64_t(j - i) * rb;
            NC_TRY(s.copy_d2d_async(w.xr.slice(uint64_t(row_tok[i]) * rb, n), w.lg_in.slice(uint64_t(i) * rb, n), n));
            i = j;
        }
        return hs_active_step ? head_and_argmax(r, w.lg_in, num_rows) : head(r, w.lg_in, num_rows);
    });
}

// =====================================================================================================================
// MTP layer body over T rows (mtp_hin = normed h rows already gathered; tokens / positions in the step blob).
// Ends with xr = rmsnorm(h2, mtp_norm) (draft head input) and mtp_hnext = the next depth's normed h for every row.
// =====================================================================================================================
Status NemoChonkGraph::Impl::mtp_body(std::span<const NcStepDesc> dsc, uint32_t T, uint32_t n_logit_rows,
                                      bool dev_host_embed, bool kv_only, std::span<const NcStepDesc> kv_tail) {
    const NemoChonkDims& D   = d();
    const uint32_t       t   = tp();
    const uint32_t       dim = D.dim;
    const uint32_t       lat = D.expert_latent_dim;
    const float          eps = D.rms_eps;
    auto M = [&](uint32_t r) -> const NcMtpViews& { return g.views_[r].mtp; };

    // 1. en = rmsnorm(embed(next token), mtp_norm_e) (vocab-sharded gather + AllReduce, zero-copy host_embed gather
    //    for mtp_forward_chain, or already host-gathered into x_embed by mtp_forward).
    if (!embed_host) {
        NC_TRY(each([&](uint32_t r) {
            const NemoChonkRankViews& rv = g.views_[r];
            return nck::embed_gather_tp(stream(r), dsc[r].token_ids, rv.embed, ws[r].x_embed, T, dim, rv.vocab_begin,
                                        rv.vocab_end);
        }));
        NC_TRY(allreduce_shaped(&Workspace::x_embed, T, dim));
    } else if (dev_host_embed) {
        // Direct zero-copy PCIe read of full [0, vocab_size) host table on each rank (0 VRAM, 0 AllReduce, HipGraph-safe).
        NC_TRY(each([&](uint32_t r) {
            return nck::embed_gather_tp(stream(r), dsc[r].token_ids, ws[r].host_embed_dev, ws[r].x_embed, T, dim, 0u,
                                        D.vocab_size);
        }));
    }
    // 2. x0 = mtp_linear @ [first | second] (first / second = en / hn, swapped by MAGNETO_NC_MTP_SWAP_EH): TP = 2
    //    rank r multiplies its column half with its half of the concatenation, the partials meet in ONE AllReduce;
    //    TP = 1 sums the two half products (each rounded to BF16, like the TP = 2 wire).
    NC_TRY(each([&](uint32_t r) {
        Workspace& w = ws[r];
        HipStream& s = stream(r);
        NC_TRY(nck::rmsnorm_bf16(s, w.x_embed, M(r).norm_e, w.mtp_en, T, dim, eps));
        const DeviceView& first  = mtp_swap_eh ? w.mtp_hin : w.mtp_en;
        const DeviceView& second = mtp_swap_eh ? w.mtp_en : w.mtp_hin;
        if (t == 2u) {
            return mm(r, r == 0u ? first : second, NcLinW{M(r).lin[0], M(r).lin_q[0]}, w.mtp_x0, T, dim, dim, false);
        }
        NC_TRY(mm(r, first, NcLinW{M(r).lin[0], M(r).lin_q[0]}, w.mtp_x0, T, dim, dim, false));
        NC_TRY(mm(r, second, NcLinW{M(r).lin[1], M(r).lin_q[1]}, w.mtp_p, T, dim, dim, false));
        return launch_nc_add_bf16(s, w.mtp_x0, w.mtp_p, DeviceView{}, w.mtp_x0, uint64_t(T) * dim);
    }));
    NC_TRY(allreduce_shaped(&Workspace::mtp_x0, T, dim));
    // [R1] KV-only: all T rows fill the MTP cache; steps 3-4 then run on the draft rows alone, compacted to rows
    // 0 .. nd-1 of mtp_x0 (through lg_in, which the draft head only writes later).
    if (kv_only) {
        NC_TRY(each([&](uint32_t r) {
            Workspace&          w = ws[r];
            const NcBlockViews& v = M(r).blk;
            NC_TRY(nck::rmsnorm_bf16(stream(r), w.mtp_x0, v.attention_norm, w.xn, T, dim, eps));
            return dsa_kv_rows(r, v, mtp_layer, dsc[r], T);
        }));
        const uint32_t nd = n_logit_rows;
        if (nd == 0u) return Status::Ok();
        if (kv_tail.size() < t) return bad("mtp_body: KV-only draft rows need their descriptors");
        const uint64_t nb = uint64_t(nd) * dim * kBf16;
        NC_TRY(each([&](uint32_t r) {
            Workspace& w = ws[r];
            NC_TRY(launch_nc_mtp_gather_h(stream(r), w.mtp_x0, mp, DeviceView{}, 0u,
                                          w.blob.slice(uint64_t(off_lcodes) * kI32, uint64_t(nd) * kI32), w.lg_in, nd,
                                          dim));
            fp8x[r] = Fp8XKey{};   // xn is rewritten below
            return stream(r).copy_d2d_async(w.lg_in.slice(0, nb), w.mtp_x0.slice(0, nb), nb);
        }));
        dsc = kv_tail;
        T   = nd;
    }
    // 3. h1 = x0 + DSA(rmsnorm(x0, attention_norm)); shortcut MoE input from x0 (default) or h1.
    //    [W9] When !mtp_moe_post_attn && mtp_p2p3_w9: sc depends ONLY on x0 (not mix_out), so piggyback
    //    moe_gemv_segs onto dsa_mixer, run moe_routed BEFORE the mixer AllReduce, and collapse [moe_y | mix_out]
    //    into ONE P2P AllReduce (using k_nc_p2p_mixmoe_mtp_norm_fused on TP=2 T <= 16 when eligible!).
    bool moe_yn_done = false;
    if (!mtp_moe_post_attn && mtp_p2p3_w9 && D.num_moe_layers() > 0u) {
        const bool sm = small(T);
        NC_TRY(each([&](uint32_t r) {
            Workspace&               w = ws[r];
            const NcBlockViews&      v = M(r).blk;
            std::array<NcGemvSeg, 2> extra{};
            NC_TRY(nck::rmsnorm_bf16(stream(r), w.mtp_x0, v.attention_norm, w.xn, T, dim, eps));
            NC_TRY(nck::rmsnorm_bf16(stream(r), w.mtp_x0, v.moe_pre_norm, w.sc, T, dim, eps));
            const uint32_t ne = sm ? moe_gemv_segs(r, v, extra.data()) : 0u;
            NC_TRY(dsa_mixer(r, v, mtp_layer, dsc[r], T, extra.data(), ne, /*kv_done=*/kv_only));
            return moe_routed(r, v, T, /*gemv_done=*/sm, moe_y_at(r, T));
        }));
        bool mtp_fused_done = false;
        if (fuse_mix_moe && p2p_mixmoe_w9 && p2p_wide_w4 && t == 2u) {
            bool ok = true;
            for (uint32_t r = 0; r < t; ++r) {
                const Workspace& w  = ws[r];
                const DeviceView my = moe_y_at(r, T);
                ok = ok && nc_p2p_mixmoe_mtp_norm_supported(w.ar, T, dim, lat) && aligned16(w.mtp_x0) &&
                     aligned16(w.mix_out) && aligned16(w.mtp_h1) && aligned16(my);
            }
            if (ok) {
                ++ar_calls;
                NC_TRY(each([&](uint32_t r) {
                    Workspace&          w = ws[r];
                    const NcBlockViews& v = M(r).blk;
                    return launch_nc_p2p_mixmoe_mtp_norm_fused(stream(r), w.ar, w.mtp_x0, w.mix_out, w.mtp_h1,
                                                               v.ffn_norm, w.xf, moe_y_at(r, T), v.moe_expert_norm,
                                                               w.moe_yn, T, dim, lat, eps);
                }));
                mtp_fused_done = true;
                moe_yn_done    = true;
            }
        }
        if (!mtp_fused_done) {
            if (fuse_mix_moe) {
                std::array<DeviceView, kNcMaxTpRanks> v{};
                for (uint32_t r = 0; r < t; ++r) v[r] = mixmoe_at(r, T);
                NC_TRY(allreduce_shaped(v, T, lat + dim));
            } else {
                NC_TRY(allreduce_shaped(&Workspace::mix_out, T, dim));
                std::array<DeviceView, kNcMaxTpRanks> yv{};
                for (uint32_t r = 0; r < t; ++r) yv[r] = moe_y_at(r, T);
                NC_TRY(allreduce_shaped(yv, T, lat));
            }
            NC_TRY(each([&](uint32_t r) {
                Workspace&          w = ws[r];
                const NcBlockViews& v = M(r).blk;
                HipStream&          s = stream(r);
                NC_TRY(launch_nc_add_bf16(s, w.mtp_x0, w.mix_out, DeviceView{}, w.mtp_h1, uint64_t(T) * dim));
                return nck::rmsnorm_bf16(s, w.mtp_h1, v.ffn_norm, w.xf, T, dim, eps);
            }));
        }
    } else {
        NC_TRY(each([&](uint32_t r) {
            Workspace&          w = ws[r];
            const NcBlockViews& v = M(r).blk;
            NC_TRY(nck::rmsnorm_bf16(stream(r), w.mtp_x0, v.attention_norm, w.xn, T, dim, eps));
            if (!mtp_moe_post_attn) NC_TRY(nck::rmsnorm_bf16(stream(r), w.mtp_x0, v.moe_pre_norm, w.sc, T, dim, eps));
            return dsa_mixer(r, v, mtp_layer, dsc[r], T, nullptr, 0u, /*kv_done=*/kv_only);
        }));
        NC_TRY(allreduce_shaped(&Workspace::mix_out, T, dim));
        NC_TRY(each([&](uint32_t r) {
            Workspace&          w = ws[r];
            const NcBlockViews& v = M(r).blk;
            HipStream&          s = stream(r);
            NC_TRY(launch_nc_add_bf16(s, w.mtp_x0, w.mix_out, DeviceView{}, w.mtp_h1, uint64_t(T) * dim));
            if (mtp_moe_post_attn) NC_TRY(nck::rmsnorm_bf16(s, w.mtp_h1, v.moe_pre_norm, w.sc, T, dim, eps));
            NC_TRY(nck::rmsnorm_bf16(s, w.mtp_h1, v.ffn_norm, w.xf, T, dim, eps));
            return moe_routed(r, v, T, /*gemv_done=*/false, moe_y_at(r, T));
        }));
        {
            std::array<DeviceView, kNcMaxTpRanks> yv{};
            for (uint32_t r = 0; r < t; ++r) yv[r] = moe_y_at(r, T);
            NC_TRY(allreduce_shaped(yv, T, lat));
        }
    }
    // 4. h2 = h1 + (routed + shared); draft head input and next-depth h.
    NC_TRY(each([&](uint32_t r) { return moe_up_shared(r, M(r).blk, T, moe_y_at(r, T), moe_yn_done); }));
    NC_TRY(allreduce_shaped(&Workspace::shared_out, T, dim));
    return each([&](uint32_t r) {
        Workspace& w = ws[r];
        HipStream& s = stream(r);
        NC_TRY(launch_nc_add_bf16(s, w.mtp_h1, w.routed, w.shared_out, w.mtp_h2, uint64_t(T) * dim));
        NC_TRY(nck::rmsnorm_bf16(s, w.mtp_h2, M(r).norm, w.xr, T, dim, eps));
        return nck::rmsnorm_bf16(s, mtp_post_norm_h ? w.xr : w.mtp_h2, M(r).norm_h, w.mtp_hnext, T, dim, eps);
    });
}

Status NemoChonkGraph::Impl::mtp_forward(const NcMtpRequest& req, std::span<int32_t> out_drafts) {
    if (!mtp_on) return bad("mtp_forward: MTP is not enabled (mtp_depth == 0 or no MTP weights)");
    if (poisoned) return Status::Err(ErrorCode::BackendError, "nemochonk_graph: poisoned by an earlier failed TP=2 step");
    NemoChonkStatePool&  pool = *g.pool_;
    const NemoChonkDims& D    = d();
    const uint32_t       S    = uint32_t(req.seqs.size());
    if (S == 0u || S > max_seqs) return bad("mtp_forward: seqs must be in [1, max_slots]");
    uint32_t T = 0, max_ctx = 0, nd = 0;
    for (uint32_t i = 0; i < S; ++i) {
        const NcMtpSeq& q = req.seqs[i];
        if (!pool.slot_active(q.slot) || q.tokens.empty()) return bad("mtp_forward: inactive slot / empty tokens");
        if (q.h_row < 0 && (q.tokens.size() != 1u || q.stash_rows != 0u || q.stash_off != 0u ||
                            q.prev_seq >= mtp_prev_last.size() || mtp_prev_last[q.prev_seq] == UINT32_MAX)) {
            return bad("mtp_forward: a chained draft row needs exactly 1 token and a valid prev_seq");
        }
        if (q.h_row >= 0 && !mtp_h_ok(q)) {
            return bad("mtp_forward: h rows outside the last trunk forward");
        }
        const uint64_t end = uint64_t(q.pos0) + q.tokens.size();
        if (end > g.opts_.max_model_len) return Status::Err(ErrorCode::ContextOverflow, "nemochonk_graph: MTP max_model_len");
        T += uint32_t(q.tokens.size());
        if (T > g.opts_.max_tokens) return bad("mtp_forward: step exceeds max_tokens");
        max_ctx = std::max<uint32_t>(max_ctx, uint32_t(end));
        nd += q.want_draft ? 1u : 0u;
    }
    if (out_drafts.size() < nd) return bad("mtp_forward: out_drafts too small");
    if (nd > rows_cap) return bad("mtp_forward: drafts exceed logits_rows capacity");
    for (uint32_t i = 0; i < S; ++i) {
        NC_TRY(pool.ensure_capacity(req.seqs[i].slot, req.seqs[i].pos0 + uint32_t(req.seqs[i].tokens.size())));
    }

    // Step descriptor (no recurrent state: seq_state_in = tok_state_out = -1).
    std::vector<uint32_t>             last(S), drow;
    std::array<uint32_t, kNcMaxBatchSeqs> seq_lens{};
    drow.reserve(nd);
    uint32_t tok = 0, min_seq_tokens = ~0u, max_seq_tokens = 0u;
    blob_host[off_cu] = 0;
    for (uint32_t i = 0; i < S; ++i) {
        const NcMtpSeq& q = req.seqs[i];
        const uint32_t  n = uint32_t(q.tokens.size());
        seq_lens[i]       = n;
        min_seq_tokens    = std::min(min_seq_tokens, n);
        max_seq_tokens    = std::max(max_seq_tokens, n);
        for (uint32_t j = 0; j < n; ++j, ++tok) {
            const int32_t id = q.tokens[j];
            if (id < 0 || uint32_t(id) >= D.vocab_size) return bad("mtp_forward: token id out of range");
            blob_host[off_tok + tok]  = id;
            blob_host[off_pos + tok]  = int32_t(q.pos0 + j);
            blob_host[off_slot + tok] = int32_t(q.slot);
            blob_host[off_seq + tok]  = int32_t(i);
            blob_host[off_tso + tok]  = -1;
        }
        last[i] = tok - 1u;
        if (q.want_draft) {
            blob_host[off_lcodes + drow.size()] = nc_mtp_src_hn(tok - 1u);
            drow.push_back(tok - 1u);
        }
        blob_host[off_cu + i + 1u] = int32_t(tok);
        blob_host[off_sslot + i]   = int32_t(q.slot);
        blob_host[off_sin + i]     = -1;
    }
    if (req.kv_only) {
        std::vector<NcKvOnlySeq> ks(S);
        for (uint32_t i = 0; i < S; ++i) ks[i] = {req.seqs[i].pos0, seq_lens[i], req.seqs[i].want_draft};
        NcKvOnlyRows kr = nc_kv_only_rows(ks);
        for (uint32_t k = 0; k < nd; ++k) {
            put_tail_row(k, req.seqs[kr.seq[k]].slot, kr.pos[k]);
            blob_host[off_lcodes + k] = nc_mtp_src_hn(kr.src_row[k]);
        }
        last = std::move(kr.draft_of_seq);   // mtp_hnext will hold the draft rows only
    }

#define NC_TRY_P(expr)                          \
    do {                                        \
        ::magneto::Status _ncp_st = (expr);     \
        if (!_ncp_st.ok()) {                    \
            poisoned = poisoned || tp() > 1u;   \
            return _ncp_st;                     \
        }                                       \
    } while (0)
    exact                 = false;   // drafts only steer speed: any kernel path is fine
    cur_seq_lens.assign(seq_lens.begin(), seq_lens.begin() + S);
    const bool     sparse = max_ctx > D.index_topk;
    const uint32_t stride = idx_stride(max_ctx, T);
    std::array<NcStepDesc, kNcMaxTpRanks> dsc{}, tail_dsc{};
    const uint64_t blob_bytes = uint64_t(nd > 0u ? blob_ints_all : blob_ints) * kI32;
    const uint64_t rb         = uint64_t(D.dim) * kBf16;
    const uint64_t ebytes     = uint64_t(T) * rb;
    if (embed_host) {
        NC_TRY(nc_gather_host_embed_rows(std::span<const int32_t>(blob_host.data() + off_tok, T),
                                         g.views_[0].host_embed->data(), D.vocab_size, D.dim,
                                         static_cast<uint16_t*>(ws[0].embed_stage.host_ptr())));
        for (uint32_t r = 1; r < tp(); ++r) {
            std::memcpy(ws[r].embed_stage.host_ptr(), ws[0].embed_stage.host_ptr(), ebytes);
        }
    }
    NC_TRY_P(each([&](uint32_t r) {
        Workspace& w = ws[r];
        HipStream& s = stream(r);
        std::memcpy(w.stage.host_ptr(), blob_host.data(), blob_bytes);
        dsc[r] = desc(r, T, S, max_ctx, sparse, stride);
        if (req.kv_only && nd > 0u) tail_dsc[r] = kv_tail_desc(r, nd, max_ctx, sparse);
        NC_TRY(s.upload_async(w.stage.view(), w.blob, blob_bytes));
        if (embed_host) {
            NC_TRY(s.upload_async(w.embed_stage.view(0, ebytes), w.x_embed, ebytes));
        }
        // Gather the h inputs: trunk rows (contiguous per sequence) or the previous MTP step's last rows.
        uint32_t t0 = 0;
        for (uint32_t i = 0; i < S; ++i) {
            const NcMtpSeq& q = req.seqs[i];
            const uint64_t  p = uint64_t(q.stash_rows) * rb;
            const uint64_t  n = uint64_t(q.tokens.size()) * rb - p;
            if (q.h_row >= 0) {
                const uint64_t o = uint64_t(t0) * rb;
                if (p > 0u) {
                    const uint64_t st_off = (uint64_t(q.slot) * kNcR1MtpStashRows + q.stash_off) * rb;
                    NC_TRY(s.copy_d2d_async(w.mtp_stash.slice(st_off, p), w.mtp_hin.slice(o, p), p));
                }
                if (n > 0u) {
                    NC_TRY(s.copy_d2d_async(w.mtp_hn.slice(uint64_t(q.h_row) * rb, n), w.mtp_hin.slice(o + p, n), n));
                }
            } else {
                NC_TRY(s.copy_d2d_async(w.mtp_hnext.slice(uint64_t(mtp_prev_last[q.prev_seq]) * rb, rb),
                                        w.mtp_hin.slice(uint64_t(t0) * rb, rb), rb));
            }
            t0 += uint32_t(q.tokens.size());
        }
        return Status::Ok();
    }));
    const std::span<const NcStepDesc> dspan(dsc.data(), tp());

    // Body (device-only, capturable): MTP layer + draft head (rows of each want_draft sequence's last token -> lm_head
    // GEMV -> device argmax). Both uniform and (Wave 12, opt-out MAGNETO_NO_NC_W12_RAGGED_GRAPH=1) ragged steps with
    // max_seq_tokens <= 4 and T <= 256 -- and [R2] KV-only catch-ups of T <= 16 rows -- run as paired HipGraphs; draft-row gathers read `off_lcodes` from device blob.
    const bool uniform     = (min_seq_tokens == max_seq_tokens);
    const bool head_direct = req.kv_only || (uniform && min_seq_tokens == 1u && nd == S);
    const bool mtp_graph_ok =
        graphs_on && ((uniform && nd == S) || ragged_graph_on) &&
        nc_r2_mtp_graph_shape_ok(req.kv_only, mtp_kv_graph_r2 && gemv_on, T, max_seq_tokens, kNcExactMaxRows, kNcGemvMaxRows,
                                 kNcGraphMaxRows);
    NcPairedGraph* pg = nullptr;
    if (mtp_graph_ok) {
        const NcMtpGraphKey gk =
            nc_make_mtp_graph_key(std::span<const uint32_t>(seq_lens.data(), S), nd, stride, sparse, req.want_logits,
                                  req.kv_only);
        pg = mtp_graphs.get_or_create(gk);
        if (pg->g[0] && launcher) launcher->prewake();
    }
    const uint64_t ab   = uint64_t(rows_capp) * kI32;
    const uint32_t Vl   = D.vocab_local(tp());
    auto           body = [&]() -> Status {
        NC_TRY(mtp_body(dspan, T, nd, false, req.kv_only, std::span<const NcStepDesc>(tail_dsc.data(), tp())));
        if (nd == 0u) return Status::Ok();
        return each([&](uint32_t r) {
            Workspace& w = ws[r];
            HipStream& s = stream(r);
            auto run_head = [&](const DeviceView& hx) -> Status {
                if (!req.want_logits) return head_and_argmax(r, hx, nd);
                NC_TRY(head(r, hx, nd));
                return launch_nc_argmax_f32(s, w.logits, nd, Vl, Vl, w.am.slice(0, ab), w.am.slice(ab, ab));
            };
            if (head_direct) {
                return run_head(w.xr);   // one row per sequence: the rows already are 0 .. nd - 1
            }
            NC_TRY(launch_nc_mtp_gather_h(s, w.xr, mp, DeviceView{}, 0u,
                                          w.blob.slice(uint64_t(off_lcodes) * kI32, uint64_t(nd) * kI32), w.lg_in, nd,
                                          D.dim));
            return run_head(w.lg_in);
        });
    };
    const auto prof_t0 = std::chrono::steady_clock::now();
    NC_TRY(run_graphed(pg, body, "mtp_forward"));
    if (nd > 0u) {
        const uint64_t lb = uint64_t(nd) * Vl * kF32;
        NC_TRY_P(each([&](uint32_t r) {
            HipStream& s = stream(r);
            NC_TRY(s.download_async(ws[r].am.slice(0, 2u * ab), ws[r].am_host.view(0, 2u * ab), 2u * ab));
            if (req.want_logits) {
                NC_TRY(s.download_async(ws[r].logits.slice(0, lb), ws[r].logits_host.view(0, lb), lb));
            }
            return Status::Ok();
        }));
    }
    NC_TRY_P(each([&](uint32_t r) { return stream(r).synchronize(); }));
#undef NC_TRY_P
    profile_mtp("mtp", T, prof_t0);
    // The trunk's logits rows are gone (the draft head reused the logits / argmax buffers). When `req.want_logits` is
    // true, expose the `nd` downloaded draft logits rows via `logits_row(k, ...)`.
    num_rows       = req.want_logits ? nd : 0u;
    logits_on_host = req.want_logits && nd > 0u;
    am_on_host     = false;
    hs_used_last   = false;
    rows.clear();
    row_tok.clear();
    mtp_prev_last = std::move(last);
    ++mtp_steps;
    mtp_rows += T;
    if (pg != nullptr) ++mtp_graph_steps;
    else ++mtp_eager_ineligible;
    for (uint32_t k = 0; k < nd; ++k) {
        std::array<NcRankArgmax, kNcMaxTpRanks> cands{};
        for (uint32_t r = 0; r < tp(); ++r) {
            const auto* base = static_cast<const uint8_t*>(ws[r].am_host.host_ptr());
            int32_t     id   = 0;
            float       v    = 0.0f;
            std::memcpy(&id, base + uint64_t(k) * 4u, 4u);
            std::memcpy(&v, base + ab + uint64_t(k) * 4u, 4u);
            cands[r] = NcRankArgmax{int32_t(g.views_[r].vocab_begin) + id, v};
        }
        out_drafts[k] = nc_merge_tp_argmax(std::span<const NcRankArgmax>(cands.data(), tp()));
    }
    return Status::Ok();
}

// [R1 lazy MTP] Saves trunk hidden rows for a later catch-up (device copies only, stream-ordered after the forward).
Status NemoChonkGraph::Impl::mtp_stash(std::span<const NcMtpStash> copies) {
    if (!mtp_on) return bad("mtp_stash: MTP is not enabled");
    if (poisoned) return Status::Err(ErrorCode::BackendError, "nemochonk_graph: poisoned by an earlier failed TP=2 step");
    for (const NcMtpStash& c : copies) {
        if (c.slot >= max_seqs || c.n == 0u || uint64_t(c.h_row) + c.n > last_tokens ||
            uint64_t(c.dst_row) + c.n > kNcR1MtpStashRows) {
            return bad("mtp_stash: row range out of bounds");
        }
    }
    const uint64_t rb = uint64_t(d().dim) * kBf16;
    const Status   st = each([&](uint32_t r) {
        Workspace& w = ws[r];
        for (const NcMtpStash& c : copies) {
            const uint64_t n = uint64_t(c.n) * rb;
            const uint64_t o = (uint64_t(c.slot) * kNcR1MtpStashRows + c.dst_row) * rb;
            NC_TRY(stream(r).copy_d2d_async(w.mtp_hn.slice(uint64_t(c.h_row) * rb, n), w.mtp_stash.slice(o, n), n));
        }
        return Status::Ok();
    });
    if (!st.ok()) poisoned = poisoned || tp() > 1u;
    return st;
}

// [nc-w4-mtp-chain] catch-up + (K - 1) chained one-row draft steps entirely on device (nemochonk_mtp_ops.hpp wiring):
// one H2D blob upload, one D2H of the K * S drafts, one sync. Every per-depth body / head / argmax is the exact kernel
// sequence of the equivalent mtp_forward call (same descriptors, sparse / stride, head path and row count), so the
// drafts are bit-identical to mtp_forward(req) + (K - 1) chained mtp_forward(h_row = -1, prev_seq = i) calls.
Status NemoChonkGraph::Impl::mtp_forward_chain(const NcMtpRequest& req, uint32_t K, std::span<int32_t> out) {
    if (!mtp_on) return bad("mtp_forward_chain: MTP is not enabled (mtp_depth == 0 or no MTP weights)");
    if (poisoned) return Status::Err(ErrorCode::BackendError, "nemochonk_graph: poisoned by an earlier failed TP=2 step");
    NemoChonkStatePool&  pool = *g.pool_;
    const NemoChonkDims& D    = d();
    const uint32_t       S    = uint32_t(req.seqs.size());
    auto unsup = [](const char* m) {
        return Status::Err(ErrorCode::Unsupported, std::string("nemochonk_graph: mtp_forward_chain: ") + m);
    };
    // ---- validation: NOTHING below touches state before every check passed ----
    bool dev_host_embed = embed_host && embed_host_chain_on;
    for (uint32_t r = 0; dev_host_embed && r < tp(); ++r) dev_host_embed = ws[r].host_embed_dev.valid();
    if (embed_host && !dev_host_embed) return unsup("embed_host requires per-depth host embedding gather");
    if (S == 0u || S > max_seqs) return bad("mtp_forward_chain: seqs must be in [1, max_slots]");
    if (K == 0u) return bad("mtp_forward_chain: chain_depth must be >= 1");
    if (uint64_t(out.size()) < uint64_t(K) * S) return bad("mtp_forward_chain: out_drafts_col_major < chain_depth * S");
    if (K > kNcMtpMaxDepth) return unsup("chain_depth > kNcMtpMaxDepth");
    if (S > kNcMtpChainMaxSeqs || S > rows_cap || S > kNcP2PArgmaxMaxRows) return unsup("too many sequences");
    if (!ws[0].chain_out.valid() || !ws[0].chain_host.valid()) return unsup("no chain scratch");
    uint32_t T = 0, max_ctx0 = 0;
    for (uint32_t i = 0; i < S; ++i) {
        const NcMtpSeq& q = req.seqs[i];
        if (!pool.slot_active(q.slot) || q.tokens.empty()) return bad("mtp_forward_chain: inactive slot / empty tokens");
        if (q.h_row < 0 || !q.want_draft) return bad("mtp_forward_chain: every sequence needs h_row >= 0 and want_draft");
        if (!mtp_h_ok(q)) {
            return bad("mtp_forward_chain: h rows outside the last trunk forward");
        }
        const uint64_t last_pos = uint64_t(q.pos0) + q.tokens.size() - 1u;
        if (last_pos + K > g.opts_.max_model_len) {
            return Status::Err(ErrorCode::ContextOverflow, "nemochonk_graph: MTP chain max_model_len");
        }
        if (uint64_t(T) + q.tokens.size() > g.opts_.max_tokens) return bad("mtp_forward_chain: step exceeds max_tokens");
        for (const int32_t id : q.tokens) {
            if (id < 0 || uint32_t(id) >= D.vocab_size) return bad("mtp_forward_chain: token id out of range");
        }
        T += uint32_t(q.tokens.size());
        max_ctx0 = std::max<uint32_t>(max_ctx0, uint32_t(last_pos + 1u));
    }
    for (uint32_t i = 0; i < S; ++i) {
        const NcMtpSeq& q = req.seqs[i];
        NC_TRY(pool.ensure_capacity(q.slot, q.pos0 + uint32_t(q.tokens.size()) - 1u + K));
    }

    // ---- host blob: catch-up descriptor (T rows, exactly mtp_forward's) + chained-step descriptor (S rows; token_ids /
    //      tok_pos written on device by chain_advance) + catch-up h-row codes + catch-up last-row codes ----
    const NcBlobOffs&                     c = chain_off;
    std::array<uint32_t, kNcMaxBatchSeqs> seq_lens{};
    std::vector<uint32_t>                 last(S);
    uint32_t                              tok = 0, min_seq_tokens = ~0u, max_seq_tokens = 0u;
    blob_host[off_cu] = 0;
    for (uint32_t i = 0; i < S; ++i) {
        const NcMtpSeq& q = req.seqs[i];
        const uint32_t  n = uint32_t(q.tokens.size());
        seq_lens[i]       = n;
        min_seq_tokens    = std::min(min_seq_tokens, n);
        max_seq_tokens    = std::max(max_seq_tokens, n);
        for (uint32_t j = 0; j < n; ++j, ++tok) {
            blob_host[off_tok + tok]    = q.tokens[j];
            blob_host[off_pos + tok]    = int32_t(q.pos0 + j);
            blob_host[off_slot + tok]   = int32_t(q.slot);
            blob_host[off_seq + tok]    = int32_t(i);
            blob_host[off_tso + tok]    = -1;
            blob_host[off_hcodes + tok] =
                j < q.stash_rows
                    ? nc_mtp_src_hnext(q.slot * kNcR1MtpStashRows + q.stash_off + j)   // 2nd gather source = the stash
                    : nc_mtp_src_hn(uint32_t(q.h_row) + j - q.stash_rows);
        }
        last[i]                    = tok - 1u;
        blob_host[off_lcodes + i]  = nc_mtp_src_hn(tok - 1u);
        blob_host[off_cu + i + 1u] = int32_t(tok);
        blob_host[off_sslot + i]   = int32_t(q.slot);
        blob_host[off_sin + i]     = -1;
        put_tail_row(i, q.slot, q.pos0 + n - 1u);
    }

#define NC_TRY_P(expr)                          \
    do {                                        \
        ::magneto::Status _ncp_st = (expr);     \
        if (!_ncp_st.ok()) {                    \
            poisoned = poisoned || tp() > 1u;   \
            return _ncp_st;                     \
        }                                       \
    } while (0)
    exact = false;   // drafts only steer speed (same as mtp_forward)
    cur_seq_lens.assign(seq_lens.begin(), seq_lens.begin() + S);
    // Per-depth shape, exactly as the equivalent mtp_forward call computes it: depth d's max_ctx = max_ctx0 + d.
    std::array<bool, kNcMtpMaxDepth>     sparse{};
    std::array<uint32_t, kNcMtpMaxDepth> stride{};
    for (uint32_t dd = 0; dd < K; ++dd) {
        const uint32_t mc = max_ctx0 + dd;
        sparse[dd]        = mc > D.index_topk;
        stride[dd]        = idx_stride(mc, dd == 0u ? T : S);
    }
    std::array<NcStepDesc, kNcMaxTpRanks>                                   dsc0{}, tail0{};
    std::array<std::array<NcStepDesc, kNcMaxTpRanks>, kNcMtpMaxDepth>       dscc{};
    const uint64_t blob_bytes = uint64_t(blob_ints_all) * kI32;
    NC_TRY_P(each([&](uint32_t r) {
        Workspace& w = ws[r];
        std::memcpy(w.stage.host_ptr(), blob_host.data(), blob_bytes);
        dsc0[r] = desc(r, T, S, max_ctx0, sparse[0], stride[0]);
        if (req.kv_only) tail0[r] = kv_tail_desc(r, S, max_ctx0, sparse[0]);
        for (uint32_t dd = 1; dd < K; ++dd) dscc[dd][r] = desc_at(r, c, S, S, max_ctx0 + dd, sparse[dd], stride[dd]);
        return stream(r).upload_async(w.stage.view(), w.blob, blob_bytes);
    }));

    const uint32_t Vl  = D.vocab_local(tp());
    const uint32_t dim = D.dim;
    const uint64_t rb  = uint64_t(dim) * kBf16;
    const uint64_t ab  = uint64_t(rows_capp) * kI32;
    const uint64_t sb  = uint64_t(S) * kI32;
    // mtp_forward's head: one row per sequence (T == S) reads xr in place, else the last rows are gathered via lcodes.
    const bool uniform     = (min_seq_tokens == max_seq_tokens);
    const bool head_direct = (T == S) || req.kv_only;
    // Draft depth `depth` from the step just run (`prev` rows): head (S rows) -> argmax -> [TP = 2 2-rank exchange on
    // the main P2P channel, global ids in place] -> chain_advance (draft store + next step's ids / positions / h rows).
    auto draft = [&](uint32_t depth, uint32_t prev) -> Status {
        NC_TRY(each([&](uint32_t r) {
            Workspace& w = ws[r];
            HipStream& s = stream(r);
            if (depth > 0u || head_direct) {
                return head_and_argmax(r, w.xr, S);
            }
            NC_TRY(launch_nc_mtp_gather_h(s, w.xr, mp, DeviceView{}, 0u, w.blob.slice(uint64_t(off_lcodes) * kI32, sb),
                                          w.lg_in, S, dim));
            return head_and_argmax(r, w.lg_in, S);
        }));
        if (tp() == 2u) {
            ++ar_calls;
            NC_TRY(each([&](uint32_t r) {
                const DeviceView ids = ws[r].am.slice(0, sb);
                return launch_nc_p2p_argmax_2rank(stream(r), ws[r].ar, ids, ws[r].am.slice(ab, sb), ids, S, Vl);
            }));
        }
        return each([&](uint32_t r) {
            Workspace&     w = ws[r];
            NcMtpChainArgs a;
            a.am_ids       = w.am.slice(0, sb);
            a.vocab_begin  = tp() == 2u ? 0u : g.views_[r].vocab_begin;   // TP = 2: ids are already global
            a.n_ranks      = 1u;
            a.out_drafts   = w.chain_out.slice(0, uint64_t(K) * sb);
            a.tok_ids_next = w.blob.slice(uint64_t(c.tok) * kI32, sb);
            a.tok_pos_next = w.blob.slice(uint64_t(c.pos) * kI32, sb);
            a.tok_pos      = depth == 0u ? (req.kv_only ? tail0[r].tok_pos : dsc0[r].tok_pos) : DeviceView{};
            a.cu_seqlens   = depth == 0u && !req.kv_only ? dsc0[r].cu_seqlens : DeviceView{};   // KV-only: row i = seq i
            a.hnext        = w.mtp_hnext.slice(0, uint64_t(prev) * rb);
            a.hin          = w.mtp_hin.slice(0, uint64_t(S) * rb);
            a.S            = S;
            a.dim          = dim;
            a.prev_rows    = prev;
            a.depth        = depth;
            a.chain_depth  = K;
            return launch_nc_mtp_chain_advance(stream(r), a);
        });
    };
    auto body = [&]() -> Status {
        // depth 0: h rows of the trunk forward (one gather launch) -> catch-up MTP layer -> draft 0
        NC_TRY(each([&](uint32_t r) {
            Workspace& w = ws[r];
            return launch_nc_mtp_gather_h(stream(r), w.mtp_hn, mp, w.mtp_stash, stash_rows_total(),
                                          w.blob.slice(uint64_t(off_hcodes) * kI32, uint64_t(T) * kI32), w.mtp_hin, T,
                                          dim);
        }));
        NC_TRY(mtp_body(std::span<const NcStepDesc>(dsc0.data(), tp()), T, S, dev_host_embed, req.kv_only,
                        std::span<const NcStepDesc>(tail0.data(), tp())));
        NC_TRY(draft(0u, req.kv_only ? S : T));
        // depth d >= 1: one row per sequence (token / position / h row written by the previous advance)
        for (uint32_t dd = 1; dd < K; ++dd) {
            NC_TRY(mtp_body(std::span<const NcStepDesc>(dscc[dd].data(), tp()), S, S, dev_host_embed));
            NC_TRY(draft(dd, S));
        }
        return Status::Ok();
    };

    // Uniform and (Wave 12, default ON) ragged catch-ups with every seq <= 4 rows run the whole chain as ONE paired
    // HipGraph keyed by (T, S, K, ragged, sparse[], stride[]); bounded LRU cache (<= 64 entries).
    NcPairedGraph* pg = nullptr;
    if (graphs_on && (uniform || ragged_graph_on) &&
        nc_r2_mtp_graph_shape_ok(req.kv_only, mtp_kv_graph_r2 && gemv_on, T, max_seq_tokens, kNcExactMaxRows, kNcGemvMaxRows,
                                 kNcGraphMaxRows)) {
        const NcMtpChainGraphKey gk = nc_make_mtp_chain_graph_key(
            std::span<const uint32_t>(seq_lens.data(), S), K,
            std::span<const bool>(sparse.data(), K), std::span<const uint32_t>(stride.data(), K),
            req.kv_only);
        pg = chain_graphs.get_or_create(gk);
        if (pg->g[0] && launcher) launcher->prewake();
    }
    const auto prof_t0 = std::chrono::steady_clock::now();
    NC_TRY(run_graphed(pg, body, "mtp_forward_chain"));
    const uint64_t db = uint64_t(K) * sb;
    NC_TRY_P(each([&](uint32_t r) {
        if (r != 0u) return Status::Ok();   // both ranks hold the same drafts
        return stream(0).download_async(ws[0].chain_out.slice(0, db), ws[0].chain_host.view(0, db), db);
    }));
    NC_TRY_P(each([&](uint32_t r) { return stream(r).synchronize(); }));
#undef NC_TRY_P
    profile_mtp("mtp_chain", T, prof_t0);
    std::memcpy(out.data(), ws[0].chain_host.host_ptr(), db);
    // The trunk's logits rows are gone (the draft head reused the logits / argmax buffers); afterwards the graph behaves
    // like after the last chained mtp_forward (one row per sequence), or after the catch-up itself when K == 1.
    num_rows       = 0;
    logits_on_host = false;
    am_on_host     = false;
    rows.clear();
    row_tok.clear();
    if (K == 1u && !req.kv_only) {
        mtp_prev_last = std::move(last);
    } else {
        mtp_prev_last.resize(S);
        std::iota(mtp_prev_last.begin(), mtp_prev_last.end(), 0u);
    }
    mtp_steps += K;
    mtp_rows += T + uint64_t(K - 1u) * S;
    if (pg != nullptr) mtp_graph_steps += K;
    else mtp_eager_ineligible += K;
    return Status::Ok();
}

// Replays a paired graph: TP = 2 submits g1 on the launcher worker concurrently with g0 (serial fallback without a
// worker). Rank 1's device is current afterwards (the legacy `each` contract). A failure poisons the graph (TP = 2).
Status NemoChonkGraph::Impl::replay(const NcPairedGraph& pg) {
    Status s = Status::Ok();
    if (tp() == 2u && launcher) {
        NcLaunchJob j0{g.devices_[0], &stream(0), pg.g[0].get()};
        NcLaunchJob j1{g.devices_[1], &stream(1), pg.g[1].get()};
        Status      s0 = Status::Ok(), s1 = Status::Ok();
        launcher->run_pair(nc_launch_job, &j0, nc_launch_job, &j1, &s0, &s1);
        const Status sd = g.devices_[1]->set_current();
        s               = !s0.ok() ? s0 : (!s1.ok() ? s1 : sd);
    } else {
        s = each([&](uint32_t r) { return stream(r).launch_graph(*pg.g[r]); });
    }
    if (!s.ok()) poisoned = poisoned || tp() > 1u;
    return s;
}

// Runs `body` (device work only, identical eager and under capture) eagerly (pg == nullptr: ineligible shape), or
// through the paired graph `pg`: warm-up executions first, then one paired capture (interleaved submission, nothing
// executes, so P2P spin-waits cannot hang), then replays. Eager failures poison the graph (TP = 2); a failed capture
// disables the key (it stays eager).
Status NemoChonkGraph::Impl::run_graphed(NcPairedGraph* pg, const std::function<Status()>& body, const char* what) {
    auto eager = [&]() -> Status {
        Status s = body();
        if (!s.ok()) poisoned = poisoned || tp() > 1u;
        return s;
    };
    if (pg == nullptr) return eager();
    if (pg->g[0]) {
        NC_TRY(replay(*pg));   // replay() poisons on failure
        ++graph_hits;
        return Status::Ok();
    }
    if (pg->disabled || pg->seen < warmup) {
        NC_TRY(eager());
        if (!pg->disabled) ++pg->seen;
        ++graph_misses;
        return Status::Ok();
    }
    const bool was_poisoned = poisoned;
    uint32_t   begun        = 0;
    Status     cs           = Status::Ok();
    for (uint32_t r = 0; r < tp() && cs.ok(); ++r) {
        cs = g.devices_[r]->set_current();
        if (cs.ok()) cs = stream(r).begin_capture();
        if (cs.ok()) ++begun;
    }
    if (cs.ok()) cs = body();
    for (uint32_t r = 0; r < begun; ++r) {
        (void)g.devices_[r]->set_current();
        const Status es = stream(r).end_capture(&pg->g[r]);
        if (cs.ok() && !es.ok()) cs = es;
        if (cs.ok() && (!pg->g[r] || !pg->g[r]->valid())) {
            cs = Status::Err(ErrorCode::BackendError, "nemochonk_graph: invalid graph exec");
        }
    }
    poisoned = was_poisoned;
    if (cs.ok()) {
        ++graph_captures;
        NC_TRY(replay(*pg));
        ++graph_hits;
        return Status::Ok();
    }
    std::fprintf(stderr, "nemochonk_graph: HipGraph capture failed (%s: %s); this shape stays eager\n", what,
                 cs.message.c_str());
    for (auto& e : pg->g) e.reset();
    pg->disabled = true;
    ++graph_capture_failures;
    NC_TRY(eager());
    ++graph_misses;
    return Status::Ok();
}

// Downloads the device logits rows of the last forward when it only staged the argmax (greedy_only).
Status NemoChonkGraph::Impl::ensure_host_logits() {
    if (logits_on_host || num_rows == 0u) return Status::Ok();
    if (hs_used_last) {
        // HeadScreen skipped full w.logits; recompute full head rows on demand from intact w.xr / w.lg_in.
        const uint32_t dim = d().dim;
        const uint64_t rb  = uint64_t(dim) * kBf16;
        bool identity = num_rows <= last_tokens;
        for (uint32_t i = 0; i < num_rows && identity; ++i) identity = row_tok[i] == i;
        NC_TRY(each([&](uint32_t r) {
            Workspace& w = ws[r];
            HipStream& s = stream(r);
            if (identity) return head(r, w.xr, num_rows);
            for (uint32_t i = 0; i < num_rows;) {
                uint32_t j = i + 1u;
                while (j < num_rows && row_tok[j] == row_tok[j - 1u] + 1u) ++j;
                const uint64_t n = uint64_t(j - i) * rb;
                NC_TRY(s.copy_d2d_async(w.xr.slice(uint64_t(row_tok[i]) * rb, n), w.lg_in.slice(uint64_t(i) * rb, n), n));
                i = j;
            }
            return head(r, w.lg_in, num_rows);
        }));
        hs_used_last = false;
    }
    const uint64_t lb = uint64_t(num_rows) * d().vocab_local(tp()) * kF32;
    NC_TRY(each([&](uint32_t r) { return stream(r).download_sync(ws[r].logits.slice(0, lb), ws[r].logits_host.host_ptr(), lb); }));
    logits_on_host = true;
    return Status::Ok();
}

// =====================================================================================================================
// forward
// =====================================================================================================================
Status NemoChonkGraph::Impl::forward(const NcForwardRequest& req, NcForwardResult* out) {
    if (out == nullptr) return bad("forward: null out");
    if (poisoned) return Status::Err(ErrorCode::BackendError, "nemochonk_graph: poisoned by an earlier failed TP=2 step");
    NemoChonkStatePool&  pool = *g.pool_;
    const NemoChonkDims& D    = d();
    const uint32_t       S    = uint32_t(req.seqs.size());
    if (S == 0u || S > max_seqs) return bad("forward: seqs must be in [1, max_slots]");
    std::array<uint32_t, kNcMaxBatchSeqs> new_leases{};
    std::array<uint32_t, kNcMaxBatchSeqs> seq_lens{};

    rows.clear();
    row_tok.clear();
    num_rows       = 0;
    logits_on_host = false;
    am_on_host     = false;
    uint32_t T = 0, max_ctx = 0, max_seq_tokens = 0, min_seq_tokens = ~0u;
    for (uint32_t i = 0; i < S; ++i) {
        const NcSeqInput& q = req.seqs[i];
        if (!pool.slot_active(q.slot)) return bad("forward: slot " + std::to_string(q.slot) + " not allocated");
        if (q.tokens.empty()) return bad("forward: empty token span");
        if (q.verify && (!mtp_on || q.tokens.size() > uint64_t(pool.config().spec_records_limit()) + 1u ||
                         !pool.state_valid(q.slot))) {
            return bad("forward: verify needs MTP, <= 1 + spec_records_limit tokens and a committed recurrent state");
        }
        seq_lens[i]    = uint32_t(q.tokens.size());
        max_seq_tokens = std::max<uint32_t>(max_seq_tokens, seq_lens[i]);
        min_seq_tokens = std::min<uint32_t>(min_seq_tokens, seq_lens[i]);
        for (uint32_t j = 0; j < i; ++j) {
            if (req.seqs[j].slot == q.slot) return bad("forward: duplicate slot in one step");
        }
        const uint32_t base = pool.seq_len(q.slot);
        const uint64_t end  = uint64_t(base) + q.tokens.size();
        if (end > g.opts_.max_model_len) return Status::Err(ErrorCode::ContextOverflow, "nemochonk_graph: max_model_len");
        if (uint64_t(T) + q.tokens.size() > g.opts_.max_tokens) return bad("forward: step exceeds max_tokens");
        T       = T + uint32_t(q.tokens.size());
        max_ctx = std::max<uint32_t>(max_ctx, uint32_t(end));
        const uint32_t nrow = q.all_logits ? uint32_t(q.tokens.size()) : (q.want_logits ? 1u : 0u);
        if (num_rows + nrow > rows_cap) return bad("forward: logits rows exceed logits_rows capacity");
        num_rows += nrow;
    }
    // Every verify sequence needs its records before anything is queued. The engine leases them when it drafts; direct
    // callers get them here. All or nothing: leases taken by a refused step go back.
    for (uint32_t i = 0, first_new = 0; i < S; ++i) {
        if (!req.seqs[i].verify) continue;
        const uint32_t slot = req.seqs[i].slot;
        const bool     held = pool.holds_spec(slot);
        if (!held && pool.acquire_spec(slot)) new_leases[first_new++] = slot;
        if (pool.extend_spec(slot, seq_lens[i] - 1u) >= seq_lens[i] - 1u) continue;
        while (first_new > 0u) pool.release_spec(new_leases[--first_new]);
        return Status::Err(ErrorCode::Busy, "nemochonk_graph: no free speculative records (MAGNETO_NC_MAX_SPEC_SEQS)");
    }
    for (uint32_t i = 0; i < S; ++i) {
        const NcSeqInput& q = req.seqs[i];
        NC_TRY(pool.ensure_capacity(q.slot, pool.seq_len(q.slot) + uint32_t(q.tokens.size())));
    }

    // ---- host step descriptor ----
    // Every forward commits its tokens: the recurrent state after the LAST token of each sequence is written to the
    // slot's current record (in place when the slot's state is already valid), no other token writes a record.
    uint32_t tok = 0;
    blob_host[off_cu] = 0;
    for (uint32_t i = 0; i < S; ++i) {
        const NcSeqInput& q    = req.seqs[i];
        const uint32_t    base = pool.seq_len(q.slot);
        if (base == 0u && q.slot < slot_recent.size()) {
            slot_recent[q.slot].clear();
            slot_verify_len[q.slot] = 0u;
        }
        const uint32_t    n    = uint32_t(q.tokens.size());
        const int32_t     rec  = pool.current_record(q.slot);
        for (uint32_t j = 0; j < n; ++j, ++tok) {
            const int32_t id = q.tokens[j];
            if (id < 0 || uint32_t(id) >= D.vocab_size) return bad("forward: token id out of range");
            blob_host[off_tok + tok]  = id;
            blob_host[off_pos + tok]  = int32_t(base + j);
            blob_host[off_slot + tok] = int32_t(q.slot);
            blob_host[off_seq + tok]  = int32_t(i);
            // verify: row 0 -> current record (the anchor is always accepted), row j >= 1 -> spec record j - 1.
            blob_host[off_tso + tok]  = q.verify ? (j == 0u ? rec : pool.spec_record(q.slot, j - 1u))
                                                 : (j + 1u == n ? rec : -1);
            if (q.all_logits || (q.want_logits && j + 1u == n)) {
                NcLogitRow lr;
                lr.seq   = i;
                lr.token = j;
                rows.push_back(lr);
                row_tok.push_back(tok);
            }
        }
        blob_host[off_cu + i + 1u] = int32_t(tok);
        blob_host[off_sslot + i]   = int32_t(q.slot);
        blob_host[off_sin + i]     = pool.state_in_record(q.slot);
    }

    // From here on a failure may leave one rank spinning inside an AllReduce whose peer was never enqueued: the
    // graph is POISONED (TP = 2) and refuses further work; the destructor then skips the stream drain.
#define NC_TRY_P(expr)                          \
    do {                                        \
        ::magneto::Status _ncp_st = (expr);     \
        if (!_ncp_st.ok()) {                    \
            poisoned = poisoned || tp() > 1u;   \
            return _ncp_st;                     \
        }                                       \
    } while (0)

    // ---- step shape: indexer mode + stride, HipGraph eligibility ----
    // Rows-exact step (decode / MTP verify): row-invariant kernels only (see kNcExactMaxRows).
    exact = std::all_of(req.seqs.begin(), req.seqs.end(), [](const NcSeqInput& q) {
        return nc_r2_seq_exact(uint32_t(q.tokens.size()), q.verify, kNcExactMaxRows, kNcVerifyMaxRows);
    });
    cur_seq_lens.assign(seq_lens.begin(), seq_lens.begin() + S);
    if (exact) ++exact_steps;
    const bool     sparse = (D.num_dsa_layers() > 0u || mtp_on) && max_ctx > D.index_topk;
    const uint32_t stride = idx_stride(max_ctx, T);
    // Decode / verify HipGraph eligibility: uniform steps (min == max == R) and (Wave 12, default ON, opt-out
    // MAGNETO_NO_NC_W12_RAGGED_GRAPH=1) ragged steps where every sequence has <= 4 rows and every token wants logits
    // (num_rows == T, rows = tokens 0..T-1 in order). Everything baked into a captured graph is a function of
    // (T, S, sparse, stride, use_hs, use_er, ragged) alone (cu_seqlens / records / positions live in device blob).
    const uint32_t R           = max_seq_tokens;
    const bool     uniform     = (min_seq_tokens == R);
    const bool     pure_decode = exact && num_rows == T && T <= kNcGraphMaxRows && (uniform || ragged_graph_on);
    const bool     eligible    = graphs_on && pure_decode;
    const bool     greedy_dev  = req.greedy_only && dev_argmax && num_rows > 0u;
    const bool     use_hs      = greedy_dev && head_screen_ok(0u, num_rows);
    const bool     use_er      = !use_hs && greedy_dev && nc_early_reject_lm_enabled() && S == 1u &&
                                 req.seqs[0].verify && req.seqs[0].all_logits && R >= 2u && R <= kNcExactMaxRows &&
                                 num_rows == R && T == R && (g.views_[0].output_q.valid() || small(num_rows)) &&
                                 (D.dim % 16u == 0u) && D.dim <= kNcEarlyRejectMaxK &&
                                 (tp() == 1u ||
                                  (ws[0].ar.connected() && ws[0].ar.slot_bytes >= kNcEarlyRejectSummaryBytes));
    if (use_er) {
        const uint32_t s0 = req.seqs[0].slot;
        const std::span<const int32_t> rec = s0 < slot_recent.size()
                                                 ? std::span<const int32_t>(slot_recent[s0])
                                                 : std::span<const int32_t>{};
        (void)nc_populate_early_reject_seeds(req.seqs[0].tokens, rec, D.vocab_size,
                                             std::span<int32_t>(blob_host.data() + off_seeds, kNcEarlyRejectMaxSeeds));
    } else {
        std::fill_n(blob_host.data() + off_seeds, kNcEarlyRejectMaxSeeds, -1);
    }
    hs_active_step             = use_hs;
    er_active_step             = use_er;
    NcPairedGraph* pg          = nullptr;
    if (eligible) {
        const NcTrunkGraphKey gk =
            nc_make_trunk_graph_key(std::span<const uint32_t>(seq_lens.data(), S), stride, sparse, use_hs, use_er);
        pg = trunk_graphs.get_or_create(gk);
        if (pg->g[0] && launcher) launcher->prewake();  // overlaps the worker's wake-up with the H2D staging
    }

    std::array<NcStepDesc, kNcMaxTpRanks> dsc{};
    const uint64_t blob_bytes = uint64_t(blob_ints) * kI32;
    const uint64_t ebytes     = uint64_t(T) * D.dim * kBf16;
    if (embed_host) {
        NC_TRY(nc_gather_host_embed_rows(std::span<const int32_t>(blob_host.data() + off_tok, T),
                                         g.views_[0].host_embed->data(), D.vocab_size, D.dim,
                                         static_cast<uint16_t*>(ws[0].embed_stage.host_ptr())));
        for (uint32_t r = 1; r < tp(); ++r) {
            std::memcpy(ws[r].embed_stage.host_ptr(), ws[0].embed_stage.host_ptr(), ebytes);
        }
    }
    NC_TRY_P(each([&](uint32_t r) {
        std::memcpy(ws[r].stage.host_ptr(), blob_host.data(), blob_bytes);
        dsc[r] = desc(r, T, S, max_ctx, sparse, stride);
        NC_TRY(stream(r).upload_async(ws[r].stage.view(), ws[r].blob, blob_bytes));
        if (embed_host) {
            NC_TRY(stream(r).upload_async(ws[r].embed_stage.view(0, ebytes), ws[r].x_embed, ebytes));
        }
        return Status::Ok();
    }));
    const std::span<const NcStepDesc> dspan(dsc.data(), tp());

    // ---- body: eager, captured (paired single-device graphs) or replayed ----
    if (!eligible) {
        if (profile_env && !small(T)) {
            NC_TRY_P(each([&](uint32_t r) { return stream(r).synchronize(); }));
            prof     = NcPrefillProfile{};
            prof_cur = NcPfPhase::Other;
            prof_t   = std::chrono::steady_clock::now();
            prof_on  = true;
        }
        const Status bs = run_body(dspan, T);
        if (prof_on) {
            (void)prof_phase(NcPfPhase::Other);
            prof_on = false;
            std::fprintf(stderr, "%s\n", prof.format("prefill", T).c_str());
        }
        NC_TRY_P(bs);
        ++eager_ineligible;
    } else if (pg->g[0]) {
        NC_TRY(replay(*pg));   // replay() poisons on failure
        ++graph_hits;
    } else if (pg->disabled || pg->seen < warmup) {
        // At least one eager execution of the shape first (hipBLASLt / allocator warm-up never meets a capture).
        NC_TRY_P(run_body(dspan, T));
        if (!pg->disabled) ++pg->seen;
        ++graph_misses;
    } else {
        // Paired capture with interleaved submission: nothing executes, so the P2P spin-waits cannot hang and a
        // capture-time failure can never unbalance the ranks.
        const bool was_poisoned = poisoned;
        uint32_t   begun        = 0;
        Status     cs           = Status::Ok();
        for (uint32_t r = 0; r < tp() && cs.ok(); ++r) {
            cs = g.devices_[r]->set_current();
            if (cs.ok()) cs = stream(r).begin_capture();
            if (cs.ok()) ++begun;
        }
        if (cs.ok()) cs = run_body(dspan, T);
        for (uint32_t r = 0; r < begun; ++r) {
            (void)g.devices_[r]->set_current();
            const Status es = stream(r).end_capture(&pg->g[r]);
            if (cs.ok() && !es.ok()) cs = es;
            if (cs.ok() && (!pg->g[r] || !pg->g[r]->valid())) {
                cs = Status::Err(ErrorCode::BackendError, "nemochonk_graph: invalid graph exec");
            }
        }
        poisoned = was_poisoned;
        if (cs.ok()) {
            ++graph_captures;
            NC_TRY(replay(*pg));
            ++graph_hits;
        } else {
            std::fprintf(stderr, "nemochonk_graph: HipGraph capture failed for T=%u sparse=%d stride=%u (%s); this "
                                 "shape stays eager\n",
                         T, int(sparse), stride, cs.message.c_str());
            for (auto& e : pg->g) e.reset();
            pg->disabled = true;
            ++graph_capture_failures;
            NC_TRY_P(run_body(dspan, T));
            ++graph_misses;
        }
    }

    // ---- tail (eager): greedy rows reduced on device (8 B / row / rank D2H) or the F32 logits shard rows ----
    const uint32_t Vl = D.vocab_local(tp());
    if (num_rows > 0u) {
        NC_TRY_P(each([&](uint32_t r) {
            Workspace& w = ws[r];
            HipStream& s = stream(r);
            if (greedy_dev) {
                const uint64_t ab = uint64_t(rows_capp) * kI32;
                if (!use_hs && !use_er) {
                    NC_TRY(launch_nc_argmax_f32(s, w.logits, num_rows, Vl, Vl, w.am.slice(0, ab), w.am.slice(ab, ab)));
                }
                return s.download_async(w.am.slice(0, 2u * ab), w.am_host.view(0, 2u * ab), 2u * ab);
            }
            const uint64_t lb = uint64_t(num_rows) * Vl * kF32;
            return s.download_async(w.logits.slice(0, lb), w.logits_host.view(0, lb), lb);
        }));
    }
    NC_TRY_P(each([&](uint32_t r) { return stream(r).synchronize(); }));
#undef NC_TRY_P
    if (use_hs && head_screen_4b_w6 && hs4_stats && num_rows > 0u) {
        uint32_t hbuf[8]{};
        if (tp() > 1u) (void)g.devices_[0]->set_current();
        if (stream(0).download_sync(ws[0].hs_scratch.slice(0u, sizeof(hbuf)), hbuf, sizeof(hbuf)).ok()) {
            ++hs4_stat_steps;
            hs4_stat_rows += num_rows;
            for (uint32_t m = 0; m < num_rows && m < 4u; ++m) {
                if (hbuf[m] != 0u) {
                    ++hs4_stat_ovf;
                } else {
                    hs4_stat_cands += hbuf[4u + m];
                }
            }
        }
    }
    logits_on_host = num_rows > 0u && !greedy_dev;
    am_on_host     = greedy_dev;
    hs_used_last   = use_hs || use_er;
    hs_active_step = false;
    er_active_step = false;
    if (greedy_dev) ++greedy_dev_steps;
    if (use_er) ++er_steps;

    for (uint32_t i = 0; i < S; ++i) {
        const NcSeqInput& q = req.seqs[i];
        if (!q.verify) {
            pool.commit_tokens(q.slot, pool.seq_len(q.slot) + uint32_t(q.tokens.size()));
            append_slot_recent(q.slot, q.tokens);
        } else if (q.slot < slot_verify_toks.size()) {
            const uint32_t vn = std::min<uint32_t>(uint32_t(q.tokens.size()), kNcVerifyMaxRows);
            for (uint32_t j = 0; j < vn; ++j) slot_verify_toks[q.slot][j] = q.tokens[j];
            slot_verify_len[q.slot] = static_cast<uint8_t>(vn);
        }
    }
    ++steps;
    tokens += T;
    last_tokens         = T;
    out->num_logit_rows = num_rows;
    out->rows           = std::span<const NcLogitRow>(rows.data(), rows.size());
    out->num_tokens     = T;
    return Status::Ok();
}

// =====================================================================================================================
// NemoChonkGraph
// =====================================================================================================================
NemoChonkGraph::~NemoChonkGraph() {
    if (impl_ && impl_->hs4_stats && impl_->hs4_stat_rows > 0u) {
        const uint64_t ok_rows = impl_->hs4_stat_rows - impl_->hs4_stat_ovf;
        std::fprintf(stderr,
                     "[hs4-stats] steps=%llu rows=%llu overflow=%llu (%.1f%%) avg_cands_ok=%.2f\n",
                     (unsigned long long)impl_->hs4_stat_steps, (unsigned long long)impl_->hs4_stat_rows,
                     (unsigned long long)impl_->hs4_stat_ovf,
                     100.0 * double(impl_->hs4_stat_ovf) / double(impl_->hs4_stat_rows),
                     ok_rows > 0u ? double(impl_->hs4_stat_cands) / double(ok_rows) : 0.0);
    }
    if (impl_ && !impl_->poisoned) {
        for (uint32_t r = 0; r < uint32_t(devices_.size()); ++r) {
            (void)devices_[r]->compute_stream().synchronize();
            if (impl_->pf_overlap_blocks > 0u) (void)impl_->aux_stream(r).synchronize();
        }
    }
}

Status NemoChonkGraph::init() {
    if (opts_.tp != 1u && opts_.tp != 2u) return bad("tp must be 1 or 2");
    if (devices_.size() != opts_.tp || views_.size() != opts_.tp) return bad("devices / views must have tp entries");
    for (HipDevice* dv : devices_) {
        if (dv == nullptr) return bad("null device");
    }
    if (opts_.max_tokens == 0u || opts_.max_slots == 0u || opts_.max_slots > kNcMaxBatchSeqs) {
        return bad("max_tokens must be > 0 and max_slots in [1, 64]");
    }
    if (opts_.max_model_len == 0u) return bad("max_model_len must be > 0");
    NC_TRY(dims_.validate(opts_.tp));
    const uint32_t Vl = dims_.vocab_local(opts_.tp);
    for (uint32_t r = 0; r < opts_.tp; ++r) {
        NemoChonkRankViews& v = views_[r];
        if (v.blocks.size() != dims_.blocks.size()) return bad("views: block count mismatch");
        if (v.vocab_end == 0u) {
            v.vocab_begin = r * Vl;
            v.vocab_end   = (r + 1u) * Vl;
        }
        if (v.vocab_end - v.vocab_begin != Vl || v.vocab_end > dims_.vocab_size) {
            return bad("views: rank " + std::to_string(r) + " vocab shard is not [r * V/tp, (r + 1) * V/tp)");
        }
    }

    // Env overrides (A/B + bisection without a rebuild; a set variable wins over the option).
    if (env_set("MAGNETO_NC_HIP_GRAPHS")) opts_.use_hip_graphs = env_flag("MAGNETO_NC_HIP_GRAPHS", true);
    if (env_set("MAGNETO_NC_GEMV")) opts_.use_gemv = env_flag("MAGNETO_NC_GEMV", true);
    if (env_set("MAGNETO_NC_MOE_WMMA_MIN_T")) opts_.moe_grouped_min_tokens = env_u32("MAGNETO_NC_MOE_WMMA_MIN_T", 64u);
    if (env_flag("MAGNETO_NC_MOE_NO_WMMA", false)) opts_.moe_grouped_min_tokens = 0u;
    if (env_set("MAGNETO_NC_DEVICE_ARGMAX")) opts_.device_argmax = env_flag("MAGNETO_NC_DEVICE_ARGMAX", true);
    if (env_set("MAGNETO_NC_FUSE_AR")) opts_.fuse_mix_moe_ar = env_flag("MAGNETO_NC_FUSE_AR", true);
    if (env_set("MAGNETO_NC_KV_FP8")) opts_.kv_fp8 = env_flag("MAGNETO_NC_KV_FP8", false);
    if (!nc_adaptive_mtp_enabled()) opts_.max_spec_seqs = 0u;
    opts_.max_spec_seqs = env_u32("MAGNETO_NC_MAX_SPEC_SEQS", opts_.max_spec_seqs);
    opts_.dev_snapshots = env_u32("MAGNETO_NC_DEV_SNAP_LRU", opts_.dev_snapshots);
    if (env_set("MAGNETO_NC_VRAM_RESERVE_MB")) {
        opts_.vram_reserve_bytes = uint64_t(env_u32("MAGNETO_NC_VRAM_RESERVE_MB", 384u)) << 20;
    }
    if (env_set("MAGNETO_NC_EMBED_HOST")) opts_.embed_host = env_flag("MAGNETO_NC_EMBED_HOST", false);

    const bool has_host_embed = !views_.empty() && static_cast<bool>(views_[0].host_embed);
    if (opts_.embed_host && !has_host_embed) {
        return bad("embed_host requested but rank views have no host_embed table");
    }
    if (has_host_embed) {
        const uint64_t expect = uint64_t(dims_.vocab_size) * dims_.dim;
        for (uint32_t r = 0; r < opts_.tp; ++r) {
            if (!views_[r].host_embed || views_[r].host_embed->size() != expect) {
                return bad("views: rank " + std::to_string(r) + " host_embed missing or wrong size");
            }
        }
    }

    // MTP: requested depth AND bound MTP weights on every rank.
    bool mtp_views = !views_.empty();
    for (const NemoChonkRankViews& v : views_) mtp_views = mtp_views && v.mtp.valid() && (opts_.tp == 2u || v.mtp.has_lin(1));
    dims_.has_mtp   = mtp_views;
    dims_.mtp_depth = (opts_.mtp_depth > 0u && mtp_views && dims_.index_topk > 0u)
                          ? std::min<uint32_t>(opts_.mtp_depth, kNcMtpMaxDepth)
                          : 0u;
    if (opts_.mtp_depth > 0u && dims_.mtp_depth == 0u) {
        std::fprintf(stderr, "nemochonk_graph: mtp_depth=%u requested but no MTP weights are bound: MTP off\n",
                     opts_.mtp_depth);
    }
    // MTP verify rows: up to (1 + depth) logits rows per sequence.
    if (dims_.mtp_depth > 0u) {
        opts_.logits_rows = std::max<uint32_t>(opts_.logits_rows, opts_.max_slots * (1u + dims_.mtp_depth));
        if (nc_r2_deep_morph_enabled()) opts_.logits_rows = std::max<uint32_t>(opts_.logits_rows, kNcVerifyMaxRows);
    }

    impl_             = std::make_unique<Impl>(*this);
    impl_->mtp_on     = dims_.mtp_depth > 0u;
    impl_->mtp_layer  = dims_.num_dsa_layers();
    // Calibration toggles, read ONCE (captured graphs never see them change).
    impl_->mtp_swap_eh       = env_flag("MAGNETO_NC_MTP_SWAP_EH", false);
    impl_->mtp_post_norm_h   = env_flag("MAGNETO_NC_MTP_POST_NORM_H", true);   // live 95B calibration: 3.2-3.4 tok/step
    impl_->mtp_moe_post_attn = env_flag("MAGNETO_NC_MTP_MOE_POST_ATTN", false);
    // Phase 2 Wave 4 fast paths (read ONCE; default on, "0" = the Wave 3 path).
    impl_->p2p_wide_w4  = env_flag("MAGNETO_NC_P2P_WIDE_W4", true);
    impl_->p2p_bulk_w4  = env_flag("MAGNETO_NC_P2P_BULK_W4", true);
    impl_->gdp_wmma_w4  = env_flag("MAGNETO_NC_GDP_WMMA_W4", false);
    impl_->mqa_wmma_w4  = env_flag("MAGNETO_NC_MQA_WMMA_W4", true);
    impl_->moe_fp8_w4   = env_flag("MAGNETO_NC_MOE_FP8_W4", true);
    impl_->trunk_fp8_w4 = env_flag("MAGNETO_NC_TRUNK_FP8_W4", false);
    // Phase 2 Wave 5 fast paths (read ONCE; default on, "0" = Wave 4 path).
    impl_->gdp_wmma_w5       = nc_gdp_wmma_w5_enabled();
    impl_->trunk_fp8_w5      = nc_trunk_fp8_w5_enabled();
    impl_->mqa_splitk_w5     = nc_mqa_splitk_w5_enabled();
    impl_->moe_dedup_w5      = nc_moe_dedup_w5_enabled();
    impl_->head_screen_w5    = nc_head_screen_w5_enabled();
    // Phase 2 Wave 6 fast paths (read ONCE).
    impl_->trunk_fp8_w6      = nc_trunk_fp8_w6_enabled();
    impl_->head_screen_4b_w6 = nc_head_screen_4b_w6_enabled();
    impl_->hs4_stats         = env_flag("MAGNETO_NC_HEAD_SCREEN_4B_STATS", false);
    // Phase 2 Wave 9 fast paths (latched ONCE at create(); MAGNETO_NO_NC_W9_*=1 rolls back individually).
    impl_->p2p_mixmoe_w9     = nc_w9_p2p_mixmoe_enabled();
    impl_->mtp_p2p3_w9       = nc_w9_mtp_p2p3_enabled();
    impl_->sparse_ffn_w9     = nc_w9_sparse_ffn_enabled();
    // Phase 2 Wave 10 prefill roofline fast paths (latched ONCE at create(); MAGNETO_NO_NC_W10_*=1 rolls back).
    impl_->moe_e4m3_inter_w10 = nc_w10_moe_e4m3_inter_enabled();
    impl_->idx_wmma_w10       = nc_w10_idx_wmma_enabled();
    impl_->wide_fp8_w10       = nc_w10_wide_fp8_enabled();
    // Round 2 (latched ONCE at create()).
    impl_->mtp_kv_graph_r2  = nc_r2_cal_gate_enabled();
    impl_->pf_overlap_r2    = nc_r2_pf_overlap_enabled();
    // Round 3 (latched ONCE at create()).
    impl_->gdp_concat_r3    = nc_r3_gdp_concat_enabled();
    impl_->dsa_concat_c2r1  = nc_c2r1_dsa_concat_enabled();
    impl_->shared_ar_ovl_r3 = nc_r3_shared_ar_ovl_enabled();
    impl_->profile_env      = nc_profile_enabled();
    impl_->gemv_on             = opts_.use_gemv;
    impl_->embed_host          = has_host_embed;
    impl_->embed_host_chain_on = nc_w8_embed_host_chain_enabled();
    impl_->graphs_on       = opts_.use_hip_graphs;
    impl_->ragged_graph_on = nc_w12_ragged_graph_enabled();
    impl_->dev_argmax      = opts_.device_argmax;
    impl_->warmup     = std::max<uint32_t>(1u, opts_.graph_warmup_steps);
    impl_->moe_min_t  = opts_.moe_grouped_min_tokens;
    // [moe_y | mix_out] fusion needs a 16 B aligned latent head for every T: latent % 8 == 0.
    impl_->fuse_mix_moe = opts_.fuse_mix_moe_ar && opts_.tp == 2u && dims_.num_moe_layers() > 0u &&
                          dims_.expert_latent_dim % 8u == 0u;
    impl_->moe_grouped =
        dims_.num_moe_layers() > 0u && opts_.moe_grouped_min_tokens > 0u &&
        mxfp4_moe_grouped_supported(dims_.num_experts, dims_.expert_latent_dim, dims_.expert_hidden_local(opts_.tp));
    if (opts_.tp == 2u && impl_->graphs_on) {
        impl_->launcher = std::make_unique<NcTp2Launcher>();
        if (!impl_->launcher->start()) impl_->launcher.reset();   // serial paired launches
    }
    NC_TRY(impl_->init_workspace());
    NC_TRY(impl_->init_allreduce());
    impl_->init_overlap();
    NC_TRY(impl_->prepin());

    NemoChonkStateConfig sc;
    sc.tp                = opts_.tp;
    sc.num_slots         = opts_.max_slots;
    sc.max_model_len     = opts_.max_model_len;
    sc.page_tokens       = opts_.page_tokens;
    sc.num_pages         = opts_.num_kv_pages;
    sc.kv_budget_bytes   = opts_.kv_budget_bytes;
    sc.scratch_records   = opts_.scratch_records;
    sc.enable_snapshots  = opts_.enable_snapshots;
    sc.dev_snapshots     = opts_.dev_snapshots;
    sc.max_spec_seqs     = opts_.max_spec_seqs;
    sc.vram_reserve_bytes = opts_.vram_reserve_bytes;
    sc.num_gdp_layers    = dims_.num_gdp_layers();
    sc.gdp_heads_local   = dims_.num_gdp_layers() ? dims_.gdp_heads_local(opts_.tp) : 0u;
    sc.gdp_conv_channels = dims_.num_gdp_layers() ? dims_.gdp_conv_channels_local(opts_.tp) : 0u;
    sc.gdp_conv_kernel   = dims_.gdp_conv_kernel;
    sc.num_dsa_layers    = dims_.num_dsa_layers() + (impl_->mtp_on ? 1u : 0u);   // + the MTP layer's KV
    sc.spec_records_per_slot = impl_->mtp_on ? dims_.mtp_depth : 0u;
    sc.spec_records_deep     = nc_r2_deep_morph_enabled() ? kNcTrainFreeMaxDepth : 0u;
    sc.dsa_kv_heads      = dims_.dsa_kv_heads;
    sc.dsa_head_dim      = dims_.dsa_head_dim;
    sc.index_head_dim    = dims_.index_head_dim;
    sc.kv_fp8            = opts_.kv_fp8 && dims_.dsa_head_dim % 8u == 0u && dims_.index_head_dim % 8u == 0u;
    return NemoChonkStatePool::create(sc, std::span<HipDevice* const>(devices_.data(), devices_.size()), &pool_);
}

Status NemoChonkGraph::create(const NemoChonkGraphOptions& opts, const NemoChonkDims& dims,
                              std::span<HipDevice* const> devices, std::vector<NemoChonkRankViews> views,
                              std::vector<std::shared_ptr<void>> keep_alive, std::unique_ptr<NemoChonkGraph>* out) {
    if (out == nullptr) return bad("create: null out");
    out->reset();
    std::unique_ptr<NemoChonkGraph> g(new NemoChonkGraph());
    g->opts_ = opts;
    g->dims_ = dims;
    g->devices_.assign(devices.begin(), devices.end());
    g->views_      = std::move(views);
    g->keep_alive_ = std::move(keep_alive);
    NC_TRY(g->init());
    *out = std::move(g);
    return Status::Ok();
}

Status NemoChonkGraph::create_from_checkpoint(const std::string& root, const NemoChonkGraphOptions& opts,
                                              std::unique_ptr<NemoChonkGraph>* out) {
    if (out == nullptr) return bad("create_from_checkpoint: null out");
    out->reset();
    if (opts.tp != 1u && opts.tp != 2u) return bad("tp must be 1 or 2");

    NemoChonkConfig cfg;
    NC_TRY(NemoChonkConfig::load_file(root, &cfg));
    NC_TRY(cfg.validate_tp(opts.tp));

    std::unique_ptr<NemoChonkGraph> g(new NemoChonkGraph());
    g->opts_ = opts;
    if (env_set("MAGNETO_NC_EMBED_HOST")) g->opts_.embed_host = env_flag("MAGNETO_NC_EMBED_HOST", false);
    NC_TRY(dims_from_config(cfg, &g->dims_));
    for (uint32_t r = 0; r < opts.tp; ++r) {
        std::unique_ptr<HipDevice> dev;
        NC_TRY(HipDevice::create(opts.device_ids[r], kDefaultPinnedCapBytes / opts.tp, &dev));
        g->devices_.push_back(dev.get());
        g->owned_devices_.push_back(std::move(dev));
    }
    const std::span<HipDevice* const> devs(g->devices_.data(), g->devices_.size());

    // pread-streamed, TP-sharded weights straight into per-rank slots (no fused copies: GDP runs wq / wk / wv GEMMs
    // + pack_qkv, so no weight is duplicated in VRAM).
    NemoChonkLoadOptions lo;
    lo.tp          = opts.tp;
    lo.load_mtp    = opts.mtp_depth > 0u;   // built-in MTP: sharded like a trunk DSA + MoE block
    lo.mtp_sharded = true;
    lo.embed_host  = g->opts_.embed_host;
    lo.strict      = true;
    auto weights = std::make_shared<std::vector<NemoChonkDeviceWeights>>();
    NemoChonkLoadStats stats;
    NC_TRY(load_nemochonk_checkpoint(root, cfg, lo, devs, weights.get(), &stats));
    if (weights->size() != opts.tp) return fmt_err("weight loader returned the wrong rank count");
    if (g->opts_.embed_host && (*weights)[0].host_tok_embeddings) {
        const uint64_t hb = uint64_t((*weights)[0].host_tok_embeddings->size()) * sizeof(uint16_t);
        std::fprintf(stderr, "nemochonk_graph: host-RAM tok_embeddings enabled (%.2f GiB host RAM, 0 VRAM)\n",
                     double(hb) / double(1ULL << 30));
    }

    // shared_experts hidden width is not in params.json: take it from the loaded (TP-local) w1 rows.
    for (const NemoChonkBlockWeights& bw : (*weights)[0].blocks) {
        if (bw.spec.is_moe && bw.shared_w1.valid() && !bw.shared_w1.shape.empty()) {
            g->dims_.shared_hidden_dim = uint32_t(bw.shared_w1.shape[0]) * opts.tp;
            break;
        }
    }
    g->views_.resize(opts.tp);
    for (uint32_t r = 0; r < opts.tp; ++r) {
        NC_TRY(bind_rank_views_from_weights(g->dims_, (*weights)[r], &g->views_[r]));
    }
    // MTP views (sharded layout). TP = 1: split mtp_linear [dim, 2 dim] into its two contiguous [dim, dim] column
    // halves (row copies at load time; the original buffer is released); TP = 2: the loader's column split already
    // gave rank r its half.
    auto mtp_store = std::make_shared<std::vector<DeviceBuffer>>();
    mtp_store->reserve(2u * opts.tp);
    if (opts.mtp_depth > 0u && (*weights)[0].mtp_loaded) {
        const uint64_t dm = g->dims_.dim, rb = dm * kBf16;
        for (uint32_t r = 0; r < opts.tp; ++r) {
            NemoChonkDeviceWeights& w = (*weights)[r];
            HipDevice&              dev = *g->devices_[r];
            NC_TRY(dev.set_current());
            auto mtp_t = [&](std::string_view n) -> NemoChonkTensor* {
                auto it = w.mtp.find(n);
                return it == w.mtp.end() ? nullptr : &it->second;
            };
            std::array<DeviceView, 2> halves{};
            NemoChonkTensor*          lin = mtp_t("mtp_linear.weight");
            if (lin != nullptr && lin->valid()) {
                if (opts.tp == 2u) {
                    halves[0] = exact_view(lin);
                } else if (lin->buf.size() >= dm * 2u * rb) {
                    HipStream& st = dev.compute_stream();
                    for (uint32_t h = 0; h < 2u; ++h) {
                        DeviceBuffer hb;
                        NC_TRY(dev.alloc_device(dm * rb, &hb));
                        for (uint64_t row = 0; row < dm; ++row) {
                            NC_TRY(st.copy_d2d_async(lin->buf.view((row * 2u + h) * rb, rb), hb.view(row * rb, rb), rb));
                        }
                        halves[h] = hb.view(0, dm * rb);
                        mtp_store->push_back(std::move(hb));
                    }
                    NC_TRY(st.synchronize());
                    lin->buf.reset();
                }
            }
            auto get_blk = [&](NemoChonkSlot s, std::string_view rel) -> DeviceView {
                if (s == NemoChonkSlot::BlockExtra) return exact_view(w.mtp_block.find_extra(rel));
                return exact_view(w.mtp_block.slot(s));
            };
            auto get_glob = [&](std::string_view n) -> DeviceView {
                if (n == "mtp_linear.half0") return halves[0];
                if (n == "mtp_linear.half1") return halves[1];
                return exact_view(mtp_t(n));
            };
            NC_TRY(bind_mtp_core(g->dims_, opts.tp, get_blk, get_glob, &g->views_[r].mtp));
        }
        std::fprintf(stderr, "nemochonk_graph: MTP module loaded (depth %u requested, checkpoint depth %u)\n",
                     opts.mtp_depth, cfg.mtp_depth);
    }
    g->keep_alive_.push_back(mtp_store);
    g->mtp_store_ = mtp_store;
    for (uint32_t r = 0; r < opts.tp; ++r) {
        const uint64_t vram = r < stats.rank_vram_bytes.size() ? stats.rank_vram_bytes[r] : 0u;
        std::fprintf(stderr, "nemochonk_graph: rank %u weights %.2f GiB (%llu tensors)\n", r,
                     double(vram) / double(1ULL << 30),
                     static_cast<unsigned long long>(r < stats.rank_tensors_loaded.size() ? stats.rank_tensors_loaded[r]
                                                                                          : 0u));
    }
    g->keep_alive_.push_back(weights);
    if (opts.trunk_fp8) NC_TRY(g->quantize_trunk(weights.get()));
    NC_TRY(g->init());
    *out = std::move(g);
    return Status::Ok();
}

Status NemoChonkGraph::quantize_trunk(std::vector<NemoChonkDeviceWeights>* wv) {
    if (wv == nullptr || wv->size() != opts_.tp || views_.size() != opts_.tp) return bad("quantize_trunk: rank count");
    using S                 = NemoChonkSlot;
    const NemoChonkDims& D  = dims_;
    const uint32_t       t  = opts_.tp;
    const uint32_t       dm = D.dim;
    auto store              = std::make_shared<std::vector<DeviceBuffer>>();
    uint64_t             n_quant = 0;
    for (uint32_t r = 0; r < t; ++r) {
        HipDevice& dev = *devices_[r];
        HipStream& st  = dev.compute_stream();
        NC_TRY(dev.set_current());
        NemoChonkDeviceWeights& w = (*wv)[r];
        // Quantizes one BF16 [n, k] projection; releases its BF16 buffer once the FP8 copy is complete.
        // `owner` = the buffer backing `bf` (released after quantization; it must back nothing else).
        auto quant_buf = [&](DeviceView& bf, DeviceBuffer* owner, uint32_t n, uint32_t k, NcQuantView* q) -> Status {
            if (!bf.valid() || owner == nullptr || !owner->valid() || k % 16u != 0u) return Status::Ok();
            if (bf.size != uint64_t(n) * k * kBf16) return Status::Ok();   // unexpected shape: stay BF16
            const uint64_t qb = align256(uint64_t(n) * k), sb = align256(uint64_t(n) * kF32);
            DeviceBuffer   buf;
            NC_TRY(dev.alloc_device(qb + sb, &buf));
            NcQuantView v{buf.view(0, uint64_t(n) * k), buf.view(qb, uint64_t(n) * kF32)};
            NC_TRY(launch_nc_fp8_quantize_rows(st, bf, v.q, v.scale, n, k));
            NC_TRY(st.synchronize());
            if (r == 0u) {
                fp8_bytes_ += buf.size();
                bf16_freed_ += owner->size();
            }
            owner->reset();
            bf = DeviceView{};
            *q = v;
            store->push_back(std::move(buf));
            ++n_quant;
            return Status::Ok();
        };
        auto quant = [&](DeviceView& bf, NemoChonkTensor* tensor, uint32_t n, uint32_t k, NcQuantView* q) -> Status {
            return quant_buf(bf, tensor != nullptr ? &tensor->buf : nullptr, n, k, q);
        };
        auto extra = [&](NemoChonkBlockWeights& bw, std::string_view rel) -> NemoChonkTensor* {
            auto it = bw.extras.find(rel);
            return it == bw.extras.end() ? nullptr : &it->second;
        };
        // [C2R1] Quantize [wq|wk|wv|idx_wk] into one FP8 weight + row-scale buffer (0 B net VRAM) and slice the four
        // individual views onto it, so decode GEMV and the MAGNETO_NO_NC_C2R1_DSA_CONCAT=1 rollback stay exact.
        // Leaves every view untouched when the shapes are not eligible (the caller's quant() calls then run).
        auto cat_dsa = [&](NcBlockViews& v, NemoChonkBlockWeights& bw) -> Status {
            const NcDsaConcatPlan cp{D.dsa_heads_local(t) * D.dsa_head_dim, D.dsa_kv_heads * D.dsa_head_dim,
                                     D.dsa_kv_heads * D.dsa_head_dim, D.index_head_dim};
            struct Part {
                DeviceView*      bf;
                NemoChonkTensor* tensor;
                uint32_t         off, n;
                uint32_t         lin;
            };
            const std::array<Part, 4> parts{{
                {&v.dsa_wq, bw.slot(S::DsaWq), cp.off_q(), cp.q, kNcLinDsaWq},
                {&v.dsa_wk, bw.slot(S::DsaWk), cp.off_k(), cp.k, kNcLinDsaWk},
                {&v.dsa_wv, bw.slot(S::DsaWv), cp.off_v(), cp.v, kNcLinDsaWv},
                {&v.idx_wk, extra(bw, "attention.indexer.wk.weight"), cp.off_ik(), cp.ik, kNcLinIdxWk},
            }};
            if (!cp.ok() || dm % 16u != 0u) return Status::Ok();
            for (const Part& p : parts) {
                if (!p.bf->valid() || p.tensor == nullptr || !p.tensor->buf.valid() ||
                    p.bf->size != uint64_t(p.n) * dm * kBf16) {
                    return Status::Ok();
                }
            }
            const uint64_t N  = cp.cols();
            const uint64_t qb = align256(N * dm), sb = align256(N * kF32);
            DeviceBuffer   buf;
            NC_TRY(dev.alloc_device(qb + sb, &buf));
            const DeviceView q_all = buf.view(0, N * dm);
            const DeviceView s_all = buf.view(qb, N * kF32);
            for (const Part& p : parts) {
                const NcQuantView q{q_all.slice(uint64_t(p.off) * dm, uint64_t(p.n) * dm),
                                    s_all.slice(uint64_t(p.off) * kF32, uint64_t(p.n) * kF32)};
                NC_TRY(launch_nc_fp8_quantize_rows(st, *p.bf, q.q, q.scale, p.n, dm));
                v.q[p.lin] = q;
            }
            NC_TRY(st.synchronize());
            if (r == 0u) fp8_bytes_ += buf.size();
            for (const Part& p : parts) {
                if (r == 0u) bf16_freed_ += p.tensor->buf.size();
                p.tensor->buf.reset();
                *p.bf = DeviceView{};
                ++n_quant;
            }
            v.dsa_wqkvik_q = NcQuantView{q_all, s_all};
            store->push_back(std::move(buf));
            return Status::Ok();
        };
        for (const NcBlock& b : D.blocks) {
            NcBlockViews&          v  = views_[r].blocks[b.block_idx];
            NemoChonkBlockWeights& bw = w.blocks[b.block_idx];
            if (b.mixer == NcMixerKind::Gdp) {
                const uint32_t qd = D.gdp_q_dim_local(t), kd = D.gdp_k_dim_local(t), vd = D.gdp_v_dim_local(t);
                const uint32_t od = D.gdp_o_dim_local(t);
                const uint32_t C  = qd + kd + vd;
                const uint32_t nh = D.gdp_heads_local(t), hr = D.gdp_householder;
                // [R3] Concatenate [wq|wk|wv|wo_gate] into one FP8 weight + row-scale buffer (0 B net VRAM) and slice
                // the 4 individual views onto it so decode GEMV and MAGNETO_NO_NC_R3_GDP_CONCAT=1 rollback stay exact.
                NemoChonkTensor* tq = bw.slot(S::GdpWq);
                NemoChonkTensor* tk = bw.slot(S::GdpWk);
                NemoChonkTensor* tv = bw.slot(S::GdpWv);
                NemoChonkTensor* tg = bw.slot(S::GdpWoGate);
                const bool can_cat_qkvg =
                    !v.gdp_wqkv.valid() && dm % 16u == 0u && v.gdp_wq.valid() && tq != nullptr && tq->buf.valid() &&
                    v.gdp_wq.size == uint64_t(qd) * dm * kBf16 && v.gdp_wk.valid() && tk != nullptr &&
                    tk->buf.valid() && v.gdp_wk.size == uint64_t(kd) * dm * kBf16 && v.gdp_wv.valid() &&
                    tv != nullptr && tv->buf.valid() && v.gdp_wv.size == uint64_t(vd) * dm * kBf16 &&
                    v.gdp_wo_gate.valid() && tg != nullptr && tg->buf.valid() &&
                    v.gdp_wo_gate.size == uint64_t(od) * dm * kBf16;
                if (can_cat_qkvg) {
                    const uint64_t Ntot = uint64_t(C) + od;
                    const uint64_t qb   = align256(Ntot * dm), sb = align256(Ntot * kF32);
                    DeviceBuffer   buf;
                    NC_TRY(dev.alloc_device(qb + sb, &buf));
                    const DeviceView q_all = buf.view(0, Ntot * dm);
                    const DeviceView s_all = buf.view(qb, Ntot * kF32);
                    const uint64_t   o_q = 0u, o_k = qd, o_v = uint64_t(qd) + kd, o_g = C;
                    NC_TRY(launch_nc_fp8_quantize_rows(st, v.gdp_wq, q_all.slice(o_q * dm, uint64_t(qd) * dm),
                                                       s_all.slice(o_q * kF32, uint64_t(qd) * kF32), qd, dm));
                    NC_TRY(launch_nc_fp8_quantize_rows(st, v.gdp_wk, q_all.slice(o_k * dm, uint64_t(kd) * dm),
                                                       s_all.slice(o_k * kF32, uint64_t(kd) * kF32), kd, dm));
                    NC_TRY(launch_nc_fp8_quantize_rows(st, v.gdp_wv, q_all.slice(o_v * dm, uint64_t(vd) * dm),
                                                       s_all.slice(o_v * kF32, uint64_t(vd) * kF32), vd, dm));
                    NC_TRY(launch_nc_fp8_quantize_rows(st, v.gdp_wo_gate, q_all.slice(o_g * dm, uint64_t(od) * dm),
                                                       s_all.slice(o_g * kF32, uint64_t(od) * kF32), od, dm));
                    NC_TRY(st.synchronize());
                    if (r == 0u) {
                        fp8_bytes_ += buf.size();
                        bf16_freed_ += tq->buf.size() + tk->buf.size() + tv->buf.size() + tg->buf.size();
                    }
                    tq->buf.reset();
                    tk->buf.reset();
                    tv->buf.reset();
                    tg->buf.reset();
                    v.gdp_wq = v.gdp_wk = v.gdp_wv = v.gdp_wo_gate = DeviceView{};
                    v.gdp_wqkvg_q       = NcQuantView{q_all, s_all};
                    v.q[kNcLinGdpWq]    = NcQuantView{q_all.slice(o_q * dm, uint64_t(qd) * dm),
                                                      s_all.slice(o_q * kF32, uint64_t(qd) * kF32)};
                    v.q[kNcLinGdpWk]    = NcQuantView{q_all.slice(o_k * dm, uint64_t(kd) * dm),
                                                      s_all.slice(o_k * kF32, uint64_t(kd) * kF32)};
                    v.q[kNcLinGdpWv]    = NcQuantView{q_all.slice(o_v * dm, uint64_t(vd) * dm),
                                                      s_all.slice(o_v * kF32, uint64_t(vd) * kF32)};
                    v.q[kNcLinGdpWoGate] = NcQuantView{q_all.slice(o_g * dm, uint64_t(od) * dm),
                                                       s_all.slice(o_g * kF32, uint64_t(od) * kF32)};
                    store->push_back(std::move(buf));
                    n_quant += 4u;
                } else {
                    NC_TRY(quant(v.gdp_wq, tq, qd, dm, &v.q[kNcLinGdpWq]));
                    NC_TRY(quant(v.gdp_wk, tk, kd, dm, &v.q[kNcLinGdpWk]));
                    NC_TRY(quant(v.gdp_wv, tv, vd, dm, &v.q[kNcLinGdpWv]));
                    NC_TRY(quant(v.gdp_wo_gate, tg, od, dm, &v.q[kNcLinGdpWoGate]));
                }
                // [R3] Concatenate [w_decay | w_beta] BF16 -> [nh + nh * hr, dim] (0 B net VRAM).
                NemoChonkTensor* td   = bw.slot(S::GdpWDecay);
                NemoChonkTensor* tb   = bw.slot(S::GdpWBeta);
                const uint64_t   db_d = uint64_t(nh) * dm * kBf16;
                const uint64_t   db_b = uint64_t(nh) * hr * dm * kBf16;
                if (v.gdp_w_decay.valid() && v.gdp_w_beta.valid() && td != nullptr && tb != nullptr &&
                    td->buf.valid() && tb->buf.valid() && v.gdp_w_decay.size == db_d && v.gdp_w_beta.size == db_b) {
                    DeviceBuffer db_buf;
                    NC_TRY(dev.alloc_device(align256(db_d + db_b), &db_buf));
                    NC_TRY(st.copy_d2d_async(v.gdp_w_decay, db_buf.view(0, db_d), db_d));
                    NC_TRY(st.copy_d2d_async(v.gdp_w_beta, db_buf.view(db_d, db_b), db_b));
                    NC_TRY(st.synchronize());
                    td->buf.reset();
                    tb->buf.reset();
                    v.gdp_w_db    = db_buf.view(0, db_d + db_b);
                    v.gdp_w_decay = v.gdp_w_db.slice(0, db_d);
                    v.gdp_w_beta  = v.gdp_w_db.slice(db_d, db_b);
                    store->push_back(std::move(db_buf));
                }
                NC_TRY(quant(v.gdp_wo, bw.slot(S::GdpWo), dm, od, &v.q[kNcLinGdpWo]));
            } else {
                const uint32_t qd = D.dsa_heads_local(t) * D.dsa_head_dim, hd = D.dsa_kv_heads * D.dsa_head_dim;
                const uint32_t ih = D.index_heads, ihd = D.index_head_dim;
                NC_TRY(cat_dsa(v, bw));   // [C2R1] (the quant() calls below skip already-released views)
                NC_TRY(quant(v.dsa_wq, bw.slot(S::DsaWq), qd, dm, &v.q[kNcLinDsaWq]));
                NC_TRY(quant(v.dsa_wk, bw.slot(S::DsaWk), hd, dm, &v.q[kNcLinDsaWk]));
                NC_TRY(quant(v.dsa_wv, bw.slot(S::DsaWv), hd, dm, &v.q[kNcLinDsaWv]));
                NC_TRY(quant(v.dsa_wo, bw.slot(S::DsaWo), dm, qd, &v.q[kNcLinDsaWo]));
                NC_TRY(quant(v.idx_wq_b, extra(bw, "attention.indexer.wq_b.weight"), ih * ihd, dm, &v.q[kNcLinIdxWqB]));
                NC_TRY(quant(v.idx_wk, extra(bw, "attention.indexer.wk.weight"), ihd, dm, &v.q[kNcLinIdxWk]));
            }
            if (b.ffn == NcFfnKind::Dense) {
                const uint32_t hl = D.hidden_local(t);
                NC_TRY(quant(v.ffn_w1, bw.slot(S::DenseW1), hl, dm, &v.q[kNcLinFfnW1]));
                NC_TRY(quant(v.ffn_w2, bw.slot(S::DenseW2), dm, hl, &v.q[kNcLinFfnW2]));
            } else if (b.ffn == NcFfnKind::Moe) {
                const uint32_t lat = D.expert_latent_dim, sl = D.shared_hidden_local(t);
                NC_TRY(quant(v.moe_down_proj, bw.slot(S::RoutedExpertDownProj), lat, dm, &v.q[kNcLinMoeDown]));
                NC_TRY(quant(v.moe_up_proj, bw.slot(S::RoutedExpertUpProj), dm, lat, &v.q[kNcLinMoeUp]));
                NC_TRY(quant(v.shared_w1, bw.slot(S::SharedW1), sl, dm, &v.q[kNcLinSharedW1]));
                NC_TRY(quant(v.shared_w2, bw.slot(S::SharedW2), dm, sl, &v.q[kNcLinSharedW2]));
            }
        }
        if (opts_.lm_head_fp8) {
            NC_TRY(quant(views_[r].output, w.global_slot(S::OutputWeight), D.vocab_local(t), dm, &views_[r].output_q));
        }
        // MTP module: the same projections as a trunk DSA + MoE block, plus the mtp_linear column half(s).
        if (NcMtpViews& m = views_[r].mtp; m.valid()) {
            NcBlockViews&          v  = m.blk;
            NemoChonkBlockWeights& mb = w.mtp_block;
            const uint32_t qd = D.dsa_heads_local(t) * D.dsa_head_dim, hd = D.dsa_kv_heads * D.dsa_head_dim;
            const uint32_t ih = D.index_heads, ihd = D.index_head_dim;
            const uint32_t lat = D.expert_latent_dim, sl = D.shared_hidden_local(t);
            NC_TRY(cat_dsa(v, mb));   // [C2R1]
            NC_TRY(quant(v.dsa_wq, mb.slot(S::DsaWq), qd, dm, &v.q[kNcLinDsaWq]));
            NC_TRY(quant(v.dsa_wk, mb.slot(S::DsaWk), hd, dm, &v.q[kNcLinDsaWk]));
            NC_TRY(quant(v.dsa_wv, mb.slot(S::DsaWv), hd, dm, &v.q[kNcLinDsaWv]));
            NC_TRY(quant(v.dsa_wo, mb.slot(S::DsaWo), dm, qd, &v.q[kNcLinDsaWo]));
            NC_TRY(quant(v.idx_wq_b, extra(mb, "attention.indexer.wq_b.weight"), ih * ihd, dm, &v.q[kNcLinIdxWqB]));
            NC_TRY(quant(v.idx_wk, extra(mb, "attention.indexer.wk.weight"), ihd, dm, &v.q[kNcLinIdxWk]));
            NC_TRY(quant(v.moe_down_proj, mb.slot(S::RoutedExpertDownProj), lat, dm, &v.q[kNcLinMoeDown]));
            NC_TRY(quant(v.moe_up_proj, mb.slot(S::RoutedExpertUpProj), dm, lat, &v.q[kNcLinMoeUp]));
            NC_TRY(quant(v.shared_w1, mb.slot(S::SharedW1), sl, dm, &v.q[kNcLinSharedW1]));
            NC_TRY(quant(v.shared_w2, mb.slot(S::SharedW2), dm, sl, &v.q[kNcLinSharedW2]));
            if (t == 2u) {
                auto it = w.mtp.find(std::string_view("mtp_linear.weight"));
                NC_TRY(quant(m.lin[0], it == w.mtp.end() ? nullptr : &it->second, dm, dm, &m.lin_q[0]));
            } else if (mtp_store_ && mtp_store_->size() >= 2u) {
                for (uint32_t h = 0; h < 2u; ++h) NC_TRY(quant_buf(m.lin[h], &(*mtp_store_)[h], dm, dm, &m.lin_q[h]));
            }
        }
    }
    keep_alive_.push_back(store);
    trunk_fp8_ = n_quant > 0u;
    head_fp8_  = views_[0].output_q.valid();
    std::fprintf(stderr,
                 "nemochonk_graph: FP8 E4M3FN per-row trunk%s: %llu tensors, rank 0 BF16 %.3f GiB -> FP8 %.3f GiB "
                 "(saved %.3f GiB / rank)\n",
                 head_fp8_ ? " + lm_head" : "", static_cast<unsigned long long>(n_quant),
                 double(bf16_freed_) / double(1ULL << 30), double(fp8_bytes_) / double(1ULL << 30),
                 double(int64_t(bf16_freed_) - int64_t(fp8_bytes_)) / double(1ULL << 30));
    return Status::Ok();
}

Status NemoChonkGraph::forward(const NcForwardRequest& req, NcForwardResult* out) {
    if (!impl_) return bad("forward: graph not initialised");
    return impl_->forward(req, out);
}

bool NemoChonkGraph::mtp_enabled() const noexcept { return impl_ && impl_->mtp_on; }

Status NemoChonkGraph::accept(uint32_t slot, uint32_t new_len, uint32_t rows) {
    if (!impl_ || !impl_->mtp_on) return bad("accept: MTP speculative decoding is not enabled");
    if (!pool_->slot_active(slot)) return bad("accept: slot not allocated");
    if (rows == 0u || rows > pool_->config().spec_records_limit() + 1u) return bad("accept: rows out of range");
    if (new_len < rows || new_len > opts_.max_model_len) return bad("accept: bad new_len");
    if (rows >= 2u && pool_->spec_record(slot, rows - 2u) < 0) return bad("accept: no verify step in flight for this slot");
    pool_->accept_spec(slot, new_len, rows);
    if (slot < impl_->slot_verify_len.size() && impl_->slot_verify_len[slot] > 0u) {
        const uint32_t n = std::min<uint32_t>(rows, impl_->slot_verify_len[slot]);
        impl_->append_slot_recent(slot, std::span<const int32_t>(impl_->slot_verify_toks[slot].data(), n));
        impl_->slot_verify_len[slot] = 0u;
    }
    return Status::Ok();
}

Status NemoChonkGraph::mtp_forward(const NcMtpRequest& req, std::span<int32_t> out_drafts) {
    if (!impl_) return bad("mtp_forward: graph not initialised");
    return impl_->mtp_forward(req, out_drafts);
}

Status NemoChonkGraph::mtp_forward_chain(const NcMtpRequest& req, uint32_t chain_depth,
                                         std::span<int32_t> out_drafts_col_major) {
    if (!impl_) return bad("mtp_forward_chain: graph not initialised");
    return impl_->mtp_forward_chain(req, chain_depth, out_drafts_col_major);
}

Status NemoChonkGraph::mtp_stash(std::span<const NcMtpStash> copies) {
    if (!impl_) return bad("mtp_stash: graph not initialised");
    return impl_->mtp_stash(copies);
}

// =====================================================================================================================
// Logits (host merge of the vocab shards)
// =====================================================================================================================
Status NemoChonkGraph::logits_row(uint32_t row, std::span<float> out) const {
    if (!impl_ || row >= impl_->num_rows) return bad("logits_row: row out of range");
    if (out.size() < dims_.vocab_size) return bad("logits_row: output span too small");
    NC_TRY(impl_->ensure_host_logits());   // greedy_only forward: fetch the device rows on demand
    const uint32_t Vl = dims_.vocab_local(opts_.tp);
    for (uint32_t r = 0; r < opts_.tp; ++r) {
        const float* src = static_cast<const float*>(impl_->ws[r].logits_host.host_ptr()) + uint64_t(row) * Vl;
        std::memcpy(out.data() + uint64_t(views_[r].vocab_begin), src, uint64_t(Vl) * sizeof(float));
    }
    return Status::Ok();
}

namespace {
inline float sane_logit(float v) noexcept { return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v; }
} // namespace

Status NemoChonkGraph::greedy(std::span<int32_t> out_ids) const {
    if (!impl_ || out_ids.size() < impl_->num_rows) return bad("greedy: output span too small");
    if (impl_->am_on_host) {
        // Per-rank device argmax rows (NaN -> -inf, lowest local id on ties); ranks ascend in vocab order, so a
        // strictly greater value is the only way a later rank wins (lowest global id on cross-rank ties).
        // `nc_merge_tp_argmax` ensures a NaN on rank 0 never latches and beats a finite logit on rank 1.
        const uint64_t ab = uint64_t(impl_->rows_capp) * 4u;
        for (uint32_t row = 0; row < impl_->num_rows; ++row) {
            std::array<NcRankArgmax, kNcMaxTpRanks> cands{};
            for (uint32_t r = 0; r < opts_.tp; ++r) {
                const auto*   base = static_cast<const uint8_t*>(impl_->ws[r].am_host.host_ptr());
                int32_t       id   = 0;
                float         v    = 0.0f;
                std::memcpy(&id, base + uint64_t(row) * 4u, 4u);
                std::memcpy(&v, base + ab + uint64_t(row) * 4u, 4u);
                cands[r] = NcRankArgmax{int32_t(views_[r].vocab_begin) + id, v};
            }
            out_ids[row] = nc_merge_tp_argmax(std::span<const NcRankArgmax>(cands.data(), opts_.tp));
        }
        return Status::Ok();
    }
    NC_TRY(impl_->ensure_host_logits());
    const uint32_t Vl = dims_.vocab_local(opts_.tp);
    for (uint32_t row = 0; row < impl_->num_rows; ++row) {
        float   best = -std::numeric_limits<float>::infinity();
        int32_t arg  = 0;
        bool    any  = false;
        for (uint32_t r = 0; r < opts_.tp; ++r) {
            const float* src = static_cast<const float*>(impl_->ws[r].logits_host.host_ptr()) + uint64_t(row) * Vl;
            for (uint32_t i = 0; i < Vl; ++i) {
                const float v = sane_logit(src[i]);
                if (!any || v > best) {   // strict >: lowest id wins ties (ranks / ids ascend)
                    best = v;
                    arg  = int32_t(views_[r].vocab_begin + i);
                    any  = true;
                }
            }
        }
        out_ids[row] = arg;
    }
    return Status::Ok();
}

Status NemoChonkGraph::topk_row(uint32_t row, uint32_t k, std::span<int32_t> ids, std::span<float> vals) const {
    if (ids.size() < k || vals.size() < k) return bad("topk_row: output spans too small");
    std::vector<float> lg(dims_.vocab_size);
    NC_TRY(logits_row(row, lg));
    k = std::min<uint32_t>(k, dims_.vocab_size);
    std::vector<int32_t> idx(dims_.vocab_size);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
        const float va = sane_logit(lg[size_t(a)]), vb = sane_logit(lg[size_t(b)]);
        return va > vb || (va == vb && a < b);
    });
    for (uint32_t i = 0; i < k; ++i) {
        ids[i]  = idx[i];
        vals[i] = lg[size_t(idx[i])];
    }
    return Status::Ok();
}

Status NemoChonkGraph::sample_row(uint32_t row, const SamplingParams& p, uint64_t* rng_state, int32_t* out_id) const {
    if (out_id == nullptr || rng_state == nullptr) return bad("sample_row: null args");
    const uint32_t     V = dims_.vocab_size;
    std::vector<float> lg(V);
    NC_TRY(logits_row(row, lg));
    return nc_sample_logits_host(lg, p, rng_state, out_id);
}

NemoChonkGraphMetrics NemoChonkGraph::metrics() const noexcept {
    NemoChonkGraphMetrics m;
    if (impl_) {
        m.steps                    = impl_->steps;
        m.tokens                   = impl_->tokens;
        m.allreduce_calls          = impl_->ar_calls;
        m.blaslt_prepinned_shapes  = impl_->prepinned;
        m.workspace_bytes_per_rank = impl_->ws_bytes;
        m.hip_graphs_enabled       = impl_->graphs_on;
        m.hip_graph_hits           = impl_->graph_hits;
        m.hip_graph_misses         = impl_->graph_misses;
        m.hip_graph_captures       = impl_->graph_captures;
        m.prefill_overlap_blocks   = impl_->pf_overlap_blocks;
        m.hip_graph_capture_failures = impl_->graph_capture_failures;
        m.steps_eager_ineligible   = impl_->eager_ineligible;
        m.hip_graph_evictions      = impl_->trunk_graphs.evictions() + impl_->mtp_graphs.evictions() +
                                     impl_->chain_graphs.evictions();
        m.greedy_device_steps      = impl_->greedy_dev_steps;
        m.moe_grouped_launches     = impl_->moe_grouped_launches;
        m.mtp_enabled              = impl_->mtp_on;
        m.mtp_steps                = impl_->mtp_steps;
        m.mtp_rows                 = impl_->mtp_rows;
        m.mtp_graph_steps          = impl_->mtp_graph_steps;
        m.mtp_eager_ineligible     = impl_->mtp_eager_ineligible;
        m.rows_exact_steps         = impl_->exact_steps;
        m.early_reject_lm_enabled  = nc_early_reject_lm_enabled();
        m.early_reject_steps       = impl_->er_steps;
    }
    m.trunk_fp8                        = trunk_fp8_;
    m.lm_head_fp8                      = head_fp8_;
    m.fp8_weight_bytes_per_rank        = fp8_bytes_;
    m.bf16_weight_bytes_freed_per_rank = bf16_freed_;
    if (pool_) m.state = pool_->metrics();
    return m;
}

Status NemoChonkGraph::download_streams(std::vector<float>* out) const {
    if (out == nullptr || !impl_) return bad("download_streams: invalid");
    const uint64_t n = uint64_t(impl_->last_tokens) * dims_.num_residuals * dims_.dim;
    out->resize(n);
    if (n == 0u) return Status::Ok();
    std::vector<uint16_t> bits(n);
    NC_TRY(devices_[0]->compute_stream().download_sync(impl_->ws[0].streams.slice(0, n * kBf16), bits.data(),
                                                       n * kBf16));
    for (uint64_t i = 0; i < n; ++i) (*out)[i] = nc_bf16_to_f32(bits[i]);
    return Status::Ok();
}

} // namespace magneto::nemochonk

#undef NC_TRY
