#pragma once

// models/qwen4/include/qwen4/weights_fitq2.hpp — TP=1/2 streaming FITQ 2.0 loader for Qwen4.
//
// Pure C++20 (ZERO `<hip/hip_runtime.h>`). Mirrors `weights_fitq.hpp` (plan -> per-rank streaming load) for
// FITQ 2.0 sharded safetensors checkpoints (`fitq_manifest.json`, `version = 2`, `tile_order = "input_major"`,
// unconditional FP32 `s_row` on `packed`/`plain8`, FP16 `scales` on `int8row`/`packedrow`, 15-code ladder
// `fq0p5..fq6`).
//
// `input_major` TP slicing math (`fitq2_slice`, pure CPU, unit-tested):
//   * `packed` `[N, K]` stores `U32` tiles in `[K/16, N/16, W]` (`input_major`) order:
//       tile `(k_tile, n_tile)` sits at byte offset `k_tile * tile_col_bytes + n_tile * W * 4`,
//       where `tile_col_bytes = (N / 16) * W * 4`.
//   * `Replicate`: 1 contiguous copy of `(K / 16) * tile_col_bytes`.
//   * `Cols` (`K_local = K / tp`, `col0 = rank * K_local`): 1 contiguous copy starting at
//       `(col0 / 16) * tile_col_bytes` of `(K_local / 16) * tile_col_bytes` bytes (`s_row` FP32 `4 * N` B kept whole).
//   * `Rows` (row windows `[w.first, w.first + w.rows)`, local `n = w.rows / tp`, `r0 = w.first + rank * n`):
//       outer loop over `k_tile = 0 .. K/16 - 1`, inner loop over merged rank windows `[r0, r0 + n)` copying
//       `(n / 16) * W * 4` bytes from `k_tile * tile_col_bytes + (r0 / 16) * W * 4` — preserving exact
//       `input_major [K/16, N_local/16, W]` order in VRAM! Single-window `Rows` collapses to one strided copy
//       (`runs = K/16`, `stride = tile_col_bytes`), and full-matrix `tp == 1` collapses to one contiguous copy.
//   * `s_row` is FP32 (`4 * rows` B) for `packed` / `plain8`, and `scale` is FP16 (`2 * rows` B) for `int8row`.

#include "magneto/fitq2.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include "qwen4/config.hpp"
#include "qwen4/weights_fitq.hpp"  // FitqSplit, FitqRowWindow, FitqStridedCopy, FitqSliceGeom, FitqSlice, FitqExactTensor, FitqInt8RowTable, Qwen4FitqRole
#include "qwen4/weights_qwen4.hpp" // Qwen4RankTarget, Qwen4LoadStats, Qwen4DeviceWeights

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace magneto::qwen4 {

// ----------------------------------------------------------------------------------------------------------
// Pure `input_major` slicing math
// ----------------------------------------------------------------------------------------------------------

// Computes the copy plan of rank `rank` of `tp` (1 or 2) for FITQ 2.0 (`input_major` packed tiles, FP32 `s_row`
// on Packed/Plain8, FP16 `scale` on Int8Row). `windows` is used only for `Rows`; empty => `{0, geom.rows}`.
// Returns an error (never a silent misslice) on any alignment violation.
Status fitq2_slice(const FitqSliceGeom& geom, FitqSplit split, std::span<const FitqRowWindow> windows,
                   uint32_t tp, uint32_t rank, FitqSlice* out);

// Geometry of a loaded FITQ 2.0 record (`Packed` / `Plain8` / `Int8Row` / `Exact`).
Status fitq2_geom_from_record(const Fitq2TensorRecord& rec, FitqSliceGeom* out);

// ----------------------------------------------------------------------------------------------------------
// Per-rank device containers (views into `Qwen4Fitq2DeviceWeights::slabs`; keep the owner alive)
// ----------------------------------------------------------------------------------------------------------

// Any FITQ 2.0 matrix `[rows, cols]` (LOCAL shape): `plain8` (`payload` = u8, biased) or `packed` (`payload` =
// `input_major` u32 streams). `s_row` is always FP32 `[rows]`.
struct Fitq2LinearWeight {
    FitqStorageKind kind    = FitqStorageKind::Plain8;
    Fitq2CodeType   code    = Fitq2CodeType::Unknown; // Packed only (0..14)
    float           unit    = 1.0f;                   // Packed only (Plain8: 1.0)
    uint32_t        rows    = 0;                      // local N
    uint32_t        cols    = 0;                      // local K
    uint32_t        rot_in  = 1;                      // local R_in block (divides `cols`)
    uint32_t        rot_out = 1;
    DeviceView      payload;                          // u8 [rows, cols] or input_major u32 streams
    DeviceView      s_row;                            // FP32 [rows]
    DeviceView      sign_in;                          // u32 [ceil(cols/32)] (empty if rot_in == 1)
    DeviceView      out_signs;                        // u32 [ceil(rows/32)] (empty if rot_out == 1)
    bool            valid() const noexcept { return payload.valid() && s_row.valid(); }
};

// One routed-expert projection group (all experts of one layer, heterogeneous `fq0p5..fq6`) in the
// `kernels::Fitq2ExpertDesc` slab layout of `core/kernels/fitq2_launchers.hpp`.
struct Fitq2MoeGroup {
    DeviceView streams;   // u32 slab (`input_major`); expert e starts at `desc[e].payload_offset_u32` (16-word aligned)
    DeviceView desc;      // [num_experts] Fitq2ExpertDesc (16 B: u64 payload_offset_u32, f32 unit, u32 code_type 0..14)
    DeviceView s_row;     // FP32 [num_experts, rows_per_expert]
    DeviceView out_signs; // u32  [num_experts, ceil(rows_per_expert/32)] (empty if rot_out == 1)
    DeviceView sign_in;   // u32  [1 or num_experts, ceil(cols_per_expert/32)] (empty if rot_in == 1)
    uint32_t   num_experts     = 0;
    uint32_t   rows_per_expert = 0; // LOCAL: gate_up = 2 * (I / tp) laid out [gate_r ; up_r]; down = H
    uint32_t   cols_per_expert = 0; // LOCAL: gate_up = H; down = I / tp
    uint32_t   rot_in          = 1;
    uint32_t   rot_out         = 1;
    uint32_t   code_mask       = 0;     // 15-bit mask: bit ct set iff some expert uses Fitq2CodeType(ct)
    bool       shared_sign_in  = false; // true: `sign_in` has ONE row shared by all experts
    bool       valid() const noexcept { return streams.valid() && desc.valid() && s_row.valid(); }
};

struct Qwen4Fitq2MoeLayer {
    Fitq2MoeGroup gate_up; // [num_experts] x [2*(I/tp), H]
    Fitq2MoeGroup down;    // [num_experts] x [H, I/tp]
};

struct Qwen4Fitq2DeviceWeights {
    uint32_t rank = 0;
    uint32_t tp   = 1;
    std::vector<DeviceBuffer>                            slabs;   // owns every DeviceView below
    std::unordered_map<std::string, Fitq2LinearWeight>   linears; // keyed by checkpoint tensor name
    std::unordered_map<std::string, FitqExactTensor>     exacts;
    std::unordered_map<std::string, Qwen4Fitq2MoeLayer>  moe;     // keyed by layer base ("model.language_model.layers.{l}.")
    FitqInt8RowTable                                     embed_tokens; // Int8Row if stored int8row; else exact BF16 in `exacts`

    const Fitq2LinearWeight* linear(const std::string& name) const {
        auto it = linears.find(name);
        return it == linears.end() ? nullptr : &it->second;
    }
    const FitqExactTensor* exact(const std::string& name) const {
        auto it = exacts.find(name);
        return it == exacts.end() ? nullptr : &it->second;
    }
    const Fitq2LinearWeight* lm_head_linear() const { return linear("lm_head.weight"); }
    const Qwen4Fitq2MoeLayer* moe_layer(uint32_t layer) const {
        auto it = moe.find(Qwen4DeviceWeights::layer_key(layer, ""));
        return it == moe.end() ? nullptr : &it->second;
    }
};

// ----------------------------------------------------------------------------------------------------------
// Plan
// ----------------------------------------------------------------------------------------------------------
struct Qwen4Fitq2MoePlan {
    std::string layer_base;          // "model.language_model.layers.{l}."
    std::string gate_up_suffix;      // e.g. ".gate_up" or ".gate_up_proj.weight"
    std::string down_suffix;         // e.g. ".down" or ".down_proj.weight"
    bool        separate_gate_up = false;
    std::string gate_suffix;         // when separate_gate_up: ".gate_proj.weight" or ".gate_proj"
    std::string up_suffix;           // when separate_gate_up: ".up_proj.weight" or ".up_proj"
};

struct Qwen4Fitq2LoadPlan {
    uint32_t                        tp = 1;
    std::vector<Qwen4FitqPlanEntry> entries;
    std::vector<Qwen4Fitq2MoePlan>  moe_layers;
    std::vector<std::string>        host_ple_tensors;   // consumed by `PleHostTables::load_fitq2`, never uploaded
    uint64_t                        visual_skipped     = 0;
    uint64_t                        mtp_skipped        = 0;
    uint64_t                        signs_claimed      = 0;
    uint64_t                        signs_unreferenced = 0;
    uint64_t                        checkpoint_tensors = 0;

    const Qwen4FitqPlanEntry* find(const std::string& name) const {
        for (const auto& e : entries) {
            if (e.name == name) return &e;
        }
        return nullptr;
    }
};

// Pure CPU (reads only the `Fitq2Checkpoint` manifest records). `tp` in {1, 2}.
// Cleanly skips `model.visual.*` / `vision_tower.*` and `mtp.*` / `MTP.*` / `language_model.mtp.*` records.
Status build_qwen4_fitq2_plan(const Qwen4Config& cfg, const Fitq2Checkpoint& ckpt, uint32_t tp,
                              Qwen4Fitq2LoadPlan* out);

// Streams every rank in parallel (one thread each) via `pread -> PinnedPool -> upload_async` (zero `mmap`),
// then calls `POSIX_FADV_DONTNEED` on streamed shards so page cache never starves host-RAM PLE tables.
Status load_qwen4_fitq2_weights(const Qwen4Config& cfg, const Fitq2Checkpoint& ckpt, const Qwen4Fitq2LoadPlan& plan,
                                std::span<Qwen4RankTarget> ranks, std::vector<Qwen4Fitq2DeviceWeights>* out,
                                Qwen4LoadStats* stats = nullptr);

} // namespace magneto::qwen4
