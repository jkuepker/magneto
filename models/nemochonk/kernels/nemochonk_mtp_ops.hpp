#pragma once

// models/nemochonk/kernels/nemochonk_mtp_ops.hpp -- [nc-w4-mtp-chain] device-side MTP draft chaining: ONE host round trip
// for the whole `catch-up + (chain_depth - 1) chained drafts` sequence of `NemoChonkGraph::mtp_forward_chain`.
//
// PURE C++20 (AGENTS.md rule 3): no HIP / ROCm header. Kernels live in nemochonk_mtp_ops.hip (NOT `*_wmma*`, so it compiles
// IEEE-strict: `-fno-fast-math -ffp-contract=off`; nothing here does float arithmetic beyond exact compares / int<->float).
//
// Conventions (same as nemochonk_linear.hpp): BF16 = raw uint16 bits; every launcher validates shapes / sizes / alignment on
// the host and returns Status::Err(InvalidArgument) instead of aborting; zero-size work is a no-op returning Ok. HipGraph
// capturable: fixed grids from host-known shapes, no host reads of device data, no allocations, zero host syncs. Device
// indices read by the kernels are bounds-checked IN the kernel (an out-of-range index yields a zero row / position 0, never an
// out-of-bounds access). No barriers at all (no LDS, no `global_inv`): every block owns disjoint outputs.
//
// ---------------------------------------------------------------------------------------------------------------------
// Coordinator wiring of `mtp_forward_chain(req, K, out)` (nemochonk_graph.cpp; S = req.seqs.size(), every seq want_draft):
//
//   host, once:   validate like mtp_forward (+ every h_row >= 0, last_pos_i + K <= max_model_len), ensure_capacity(slot_i,
//                 last_pos_i + K) with last_pos_i = pos0_i + n_i - 1, build the catch-up blob (T rows) AND a second S-row
//                 "chain" descriptor region (tok_slot[i] = seq_slot[i] = slot_i, tok_seq[i] = i, tok_state_out[i] = -1,
//                 cu[i] = i, seq_state_in[i] = -1; token_ids / tok_pos are written on device) in the SAME pinned blob, one
//                 H2D upload. Per depth d the host already knows max_ctx_d = max_i(last_pos_i + d + 1) -> sparse_d, stride_d.
//                 The chain region must NOT overlap the catch-up region (validated here for tok_pos / token_ids).
//   depth 0:      launch_nc_mtp_gather_h(hn, hnext, src = catch-up row codes, hin, T)  -> mtp_body(catch-up desc, T)
//                 -> head + launch_nc_argmax_f32 (S rows: row i = seq i's last row)
//                 -> [TP = 2] launch_nc_mtp_argmax_pack + P2P AllReduce (F32, n_ranks * S * 2 elems) of the xchg buffer
//                 -> launch_nc_mtp_chain_advance(depth 0: tok_pos = catch-up tok_pos, cu_seqlens = catch-up cu,
//                                                tok_ids_next / tok_pos_next = chain region token_ids / tok_pos)
//   depth d >= 1: mtp_body(chain desc, S) -> head(S rows) -> argmax [-> pack + AllReduce]
//                 -> launch_nc_mtp_chain_advance(depth d; in-place tok_pos_next += 1; depth K - 1 only stores the drafts)
//   end:          ONE download of out_drafts_dev [K * S] I32 (rank 0) + ONE synchronize; out[d * S + i] = draft d of seq i.
//                 Afterwards mtp_prev_last = iota(S) (the last chained step had one row per sequence), num_rows = 0,
//                 logits_on_host = am_on_host = false, mtp_steps += K, mtp_rows += T + (K - 1) * S.
//   Each depth's body + head + argmax + advance can be captured as its own paired HipGraph (keys: catch-up (T, n0, ...) and
//   chained (S, 1, sparse_d, stride_d), both with the MTP tag bit; the advance's `depth` is a kernel argument, so add the
//   depth (or `final`) to the key, or keep the advance launch outside the captured segment).
// ---------------------------------------------------------------------------------------------------------------------

#include "magneto/hip_ctx.hpp"

#include <cstdint>

namespace magneto::nemochonk {

inline constexpr uint32_t kNcMtpChainMaxSeqs  = 64u;   // == kNcMaxBatchSeqs
inline constexpr uint32_t kNcMtpChainMaxRanks = 2u;    // == kNcMaxTpRanks

// ---- (a) h-row gather ------------------------------------------------------------------------------------------------
// Row-source code of one destination row (I32): code >= 0 -> row `code` of `hn` (the trunk forward's normed hidden rows);
// code < 0 -> row `-code - 1` of `hnext` (the previous MTP step's next-depth h). Encode with nc_mtp_src_hn / _hnext.
constexpr int32_t nc_mtp_src_hn(uint32_t row) noexcept { return static_cast<int32_t>(row); }
constexpr int32_t nc_mtp_src_hnext(uint32_t row) noexcept { return -static_cast<int32_t>(row) - 1; }

// dst[t, :] = source row of src_code[t] for t < rows (BF16 [*, dim] rows, bit-exact copy). A code whose row is >= the
// source's row count (hn_rows / hnext_rows; an invalid source view counts as 0 rows) writes a ZERO row. Replaces the
// per-sequence `copy_d2d_async` loop of mtp_forward with one launch (rows blocks x 256 threads; uint4 path when
// dim % 8 == 0 and every view is 16 B aligned). dst must not overlap hn / hnext. Also usable as a generic BF16 row gather
// (e.g. xr -> lg_in draft rows: pass hnext invalid). Requires dim > 0, rows <= 65536.
Status launch_nc_mtp_gather_h(HipStream& stream, DeviceView hn_bf16, uint32_t hn_rows, DeviceView hnext_bf16,
                              uint32_t hnext_rows, DeviceView src_code_i32, DeviceView dst_bf16, uint32_t rows,
                              uint32_t dim);

// ---- (b) TP = 2 argmax exchange --------------------------------------------------------------------------------------
// Writes this rank's per-row argmax candidates into the cross-rank exchange buffer xchg F32 [n_ranks][S][2]:
//   xchg[rank][i] = (am_vals[i], float(vocab_begin + am_ids[i])), every other rank's slab = +0.0f.
// One P2P AllReduce (F32 in / out, n_ranks * S * 2 elements, 16 B aligned) then gives every rank every candidate
// EXACTLY (x + 0 == x; ids < 2^24 are exact in F32). Not needed at TP = 1 (chain_advance reads am_ids directly).
// Requires 1 <= S <= 64, rank < n_ranks <= 2, vocab_begin + V_local <= 2^24 (caller's contract).
Status launch_nc_mtp_argmax_pack(HipStream& stream, DeviceView am_ids_i32, DeviceView am_vals_f32, uint32_t S,
                                 uint32_t rank, uint32_t n_ranks, uint32_t vocab_begin, DeviceView xchg_f32);

// ---- (c) chain advance (between draft depth `depth` and `depth + 1`) ---------------------------------------------------
// gid[i] (the greedy draft of sequence i at this depth, i < S; argmax row i == sequence i):
//   xchg valid:  merge of the n_ranks candidates with the host rule of mtp_forward: best = rank 0, then rank r replaces it
//                iff val_r > best (strict: lower rank wins ties) -> gid = int(id of best).
//   else:        gid = vocab_begin + am_ids[i] (TP = 1).
// Block i (grid = S blocks x 256 threads, fixed):
//   out_drafts[depth * S + i] = gid[i]                                                       (always)
//   if depth + 1 < chain_depth (advance):
//     tok_ids_next[i] = gid[i]
//     last(i)         = depth == 0 ? cu_seqlens[i + 1] - 1 : i         (cu_seqlens invalid at depth 0 => i)
//     tok_pos_next[i] = depth == 0 ? tok_pos[last(i)] + 1 : tok_pos_next[i] + 1   (depth >= 1: in place; tok_pos unused)
//     hin[i, :]       = hnext[last(i), :]                                (bit-exact BF16 row copy)
// At the FINAL depth (depth == chain_depth - 1) only out_drafts is written: tok_* / cu / hnext / hin may be invalid.
// Depth 0 requires tok_pos_next / tok_ids_next NOT to overlap tok_pos / cu_seqlens (write the chain descriptor region,
// see the wiring above); hin must not overlap hnext. Indices >= prev_rows (cu-derived last rows, tok_pos reads, hnext
// rows) are clamped to a zero row / position 0 instead of reading out of bounds.
struct NcMtpChainArgs {
    // Draft-id source.
    DeviceView am_ids;                // I32 [S] rank-local argmax ids (single-rank mode)
    uint32_t   vocab_begin  = 0;      // single-rank mode: global id = vocab_begin + am_ids[i]
    DeviceView xchg;                  // F32 [n_ranks][S][2] all-reduced candidates (valid => merge mode)
    uint32_t   n_ranks      = 1;      // merge mode: 1..2
    // Outputs / state.
    DeviceView out_drafts;            // I32 [chain_depth * S] (device; downloaded once after the last depth)
    DeviceView tok_ids_next;          // I32 [S]   next chained step's token_ids
    DeviceView tok_pos;               // I32 [prev_rows] positions of the step just run (depth 0 only)
    DeviceView tok_pos_next;          // I32 [S]   next chained step's tok_pos
    DeviceView cu_seqlens;            // I32 [S + 1] of the step just run (depth 0 only; invalid => one row per seq)
    DeviceView hnext;                 // BF16 [prev_rows, dim]  mtp_hnext of the step just run
    DeviceView hin;                   // BF16 [S, dim]          mtp_hin of the next chained step
    uint32_t   S            = 0;      // sequences (1..64)
    uint32_t   dim          = 0;
    uint32_t   prev_rows    = 0;      // rows (T) of the step just run (depth >= 1: S)
    uint32_t   depth        = 0;      // draft depth just produced (0 .. chain_depth - 1)
    uint32_t   chain_depth  = 1;      // total drafts per sequence (>= 1; out_drafts holds chain_depth * S)
};
Status launch_nc_mtp_chain_advance(HipStream& stream, const NcMtpChainArgs& a);

} // namespace magneto::nemochonk
