#pragma once

// models/qwen4/include/qwen4/weights_fitq.hpp — TP=1/2 streaming FITQ v1.0 (`.fitq`) loader for Qwen4.
//
// Pure C++20 (no HIP headers). Mirrors `weights_qwen4.hpp` (plan -> per-rank streaming load) but the source is a
// `FitqFile` whose tensors are `exact` / `plain8` / `packed` (t2..t6) / `int8row` records.
//
// Stages:
//   1. `build_qwen4_fitq_plan` (pure CPU, header-only validation): classifies EVERY non-`model.visual.*`
//      record, derives the TP slicing of each, and fails with a self-diagnosing message on any missing /
//      unexpected tensor. Signs records are claimed through the `sign_in` of the tensors that reference them.
//      PLE tables (`...ple.ple_embedding.*`) are host-only (`PleHostTables::load_fitq`) and never uploaded.
//   2. `load_qwen4_fitq_weights`: one thread / HipStream / pinned staging slice per rank,
//      `pread -> pinned -> upload_async` into ~2 GiB VRAM slabs (no mmap), same `Qwen4RankTarget` as the
//      safetensors loader (512 MiB pinned cap enforced there).
//
// SLICING MATH (all pure, unit-tested on CPU; see `fitq_slice`):
//   * FITQ `plain8`/`int8row` bytes are BIASED unsigned (`q = u8 - 128`); `packed` is a stream of 16x16 tiles
//     of `W` u32 words laid out row-major over `[N/16, K/16]` tiles (tile (ti,tj) at `(ti*K/16 + tj) * W`).
//   * Row (N / output) split: row windows must be 16-aligned (packed) and, if `rot_out > 1`, multiples of
//     `rot_out` AND of 32 (out_signs are sliced at u32 granularity). The 128-row Hadamard blocks therefore
//     never straddle a window. Several windows concatenate (Q|K|V of `in_proj_qkv`, gate|up of `gate_up`).
//     `s_row` / `out_signs` are sliced with the rows, `sign_in` is replicated.
//   * Column (K / input) split: `K_local = K / tp`; requires `col0 % 16 == 0` (packed) and, when `rot_in > 1`,
//     `rot_in | K_local`, `rot_in | col0`, `col0 % 32 == 0`. `sign_in` is sliced to bits `[col0, col0+K_local)`,
//     `s_row` and `out_signs` are kept WHOLE on every rank: each rank's output is a PARTIAL sum
//     `s_row * unit * sum_{k in shard}` and `R_out^{-1}` is linear, so `AllReduce(y0 + y1)` is exact.

#include "magneto/fitq.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include "qwen4/config.hpp"
#include "qwen4/weights_qwen4.hpp" // Qwen4RankTarget, Qwen4LoadStats

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace magneto::qwen4 {

// ----------------------------------------------------------------------------------------------------------
// Pure slicing math
// ----------------------------------------------------------------------------------------------------------
enum class FitqSplit : uint8_t {
    Replicate = 0, // whole tensor on every rank
    Rows      = 1, // output (dim0) split by row windows, each window / tp
    Cols      = 2, // input (K / trailing) split: [col0, col0 + K/tp)
};

// Full-model row window `[first, first + rows)`; every window is divided by `tp` for the rank window
// `[first + rank*rows/tp, first + (rank+1)*rows/tp)`.
struct FitqRowWindow {
    uint64_t first = 0;
    uint64_t rows  = 0;
    bool operator==(const FitqRowWindow&) const noexcept = default;
};

// `runs` copies of `run_bytes`, the r-th read from `src_off + r * src_stride` of the PART's bytes; the
// destination is the concatenation of all runs of all copies in order.
struct FitqStridedCopy {
    uint64_t src_off    = 0;
    uint64_t run_bytes  = 0;
    uint64_t runs       = 1;
    uint64_t src_stride = 0;
    uint64_t total_bytes() const noexcept { return run_bytes * runs; }
    bool     operator==(const FitqStridedCopy&) const noexcept = default;
};

struct FitqSliceGeom {
    FitqStorageKind kind           = FitqStorageKind::Plain8; // Packed, Plain8, Int8Row or Exact
    uint32_t        words_per_tile = 0;                       // Packed: code spec `W`
    uint64_t        rows           = 0;                       // N (dim0)
    uint64_t        cols           = 0;                       // K (product of trailing dims; 1 for 1-D)
    uint32_t        elem_bytes     = 1;                       // Exact element size
    uint32_t        rot_in         = 1;
    uint32_t        rot_out        = 1;
};

struct FitqSlice {
    uint64_t rows = 0; // LOCAL rows
    uint64_t cols = 0; // LOCAL cols
    std::vector<FitqStridedCopy> payload;   // `streams` / `u8` / exact `data`
    std::vector<FitqStridedCopy> s_row;     // `s_row` or `scale` (empty for Exact)
    std::vector<FitqStridedCopy> out_signs; // empty if `rot_out == 1`
    std::vector<FitqStridedCopy> sign_in;   // bytes of the `signs` record `bits` part; empty if `rot_in == 1`

    static uint64_t sum(const std::vector<FitqStridedCopy>& v) noexcept {
        uint64_t n = 0;
        for (const auto& c : v) n += c.total_bytes();
        return n;
    }
    uint64_t payload_bytes() const noexcept { return sum(payload); }
    uint64_t s_row_bytes() const noexcept { return sum(s_row); }
    uint64_t out_signs_bytes() const noexcept { return sum(out_signs); }
    uint64_t sign_in_bytes() const noexcept { return sum(sign_in); }
};

// Computes the copy plan of rank `rank` of `tp` (1 or 2). `windows` is used only for `Rows`; an empty list
// means the single window `{0, geom.rows}`. Error (never a silent misslice) on any alignment violation.
Status fitq_slice(const FitqSliceGeom& geom, FitqSplit split, std::span<const FitqRowWindow> windows,
                  uint32_t tp, uint32_t rank, FitqSlice* out);

// Geometry of a loaded record (Packed / Plain8 / Int8Row / Exact). Error for Signs / Unknown / bad shapes.
Status fitq_geom_from_record(const FitqTensorRecord& rec, FitqSliceGeom* out);

// ----------------------------------------------------------------------------------------------------------
// Per-rank device containers (views into `Qwen4FitqDeviceWeights::slabs`; keep the owner alive)
// ----------------------------------------------------------------------------------------------------------

// Any FITQ matrix `[rows, cols]` (LOCAL shape): `plain8` (`payload` = u8, biased) or `packed` (`payload` = u32 streams).
struct FitqLinearWeight {
    FitqStorageKind kind    = FitqStorageKind::Plain8;
    FitqCodeType    code    = FitqCodeType::Unknown; // Packed only
    float           unit    = 1.0f;                  // Packed only (Plain8: 1.0)
    uint32_t        rows    = 0;                     // local N
    uint32_t        cols    = 0;                     // local K
    uint32_t        rot_in  = 1;                     // local R_in block (divides `cols`)
    uint32_t        rot_out = 1;
    DeviceView      payload;                         // u8 [rows, cols] or u32 streams
    DeviceView      s_row;                           // fp16 [rows]
    DeviceView      sign_in;                         // u32 [cols/32] (empty if rot_in == 1)
    DeviceView      out_signs;                       // u32 [ceil(rows/32)] (empty if rot_out == 1)
    bool            valid() const noexcept { return payload.valid() && s_row.valid(); }
};

// `exact` tensor, raw bytes, LOCAL shape.
struct FitqExactTensor {
    DeviceView            data;
    FitqExactDType        dtype = FitqExactDType::Unknown;
    std::vector<uint64_t> shape;
    bool                  valid() const noexcept { return data.valid(); }
};

// `int8row` lookup table (embed_tokens): biased u8 `[rows, cols]` + fp16 `scale [rows]`; value = (u8-128)*scale.
struct FitqInt8RowTable {
    DeviceView u8;
    DeviceView scale;
    uint32_t   rows = 0;
    uint32_t   cols = 0;
    bool       valid() const noexcept { return u8.valid() && scale.valid(); }
};

// One routed-expert projection group (all experts of one layer, heterogeneous t3..t6) in the
// `kernels::FitqExpertDesc` slab layout of `core/kernels/fitq_launchers.hpp`.
struct FitqMoeGroup {
    DeviceView streams;   // u32 slab; expert e starts at `desc[e].payload_offset_u32` (16-word aligned)
    DeviceView desc;      // [num_experts] FitqExpertDesc (16 B: u64 payload_offset_u32, f32 unit, u32 code_type)
    DeviceView s_row;     // fp16 [num_experts, rows_per_expert]
    DeviceView out_signs; // u32  [num_experts, ceil(rows_per_expert/32)] (empty if rot_out == 1)
    DeviceView sign_in;   // u32  [1 or num_experts, ceil(cols_per_expert/32)] (empty if rot_in == 1)
    uint32_t   num_experts     = 0;
    uint32_t   rows_per_expert = 0; // LOCAL: gate_up = 2 * (I / tp) laid out [gate_r ; up_r]; down = H
    uint32_t   cols_per_expert = 0; // LOCAL: gate_up = H; down = I / tp
    uint32_t   rot_in          = 1;
    uint32_t   rot_out         = 1;
    uint32_t   code_mask       = 0;     // bit ct set iff some expert uses FitqCodeType ct
    bool       shared_sign_in  = false; // true: `sign_in` has ONE row shared by all experts
    uint32_t   bucket_counts[kFitqNumCodeTypes] = {};
    DeviceView bucket_eids[kFitqNumCodeTypes];   // int32 expert ids per code type
    bool       valid() const noexcept { return streams.valid() && desc.valid() && s_row.valid(); }
};

struct Qwen4FitqMoeLayer {
    FitqMoeGroup gate_up; // [num_experts] x [2*(I/tp), H]
    FitqMoeGroup down;    // [num_experts] x [H, I/tp]  (sign_in rows are the `I/tp` window of each expert's [I] bits)
};

struct Qwen4FitqDeviceWeights {
    uint32_t rank = 0;
    uint32_t tp   = 1;
    std::vector<DeviceBuffer> slabs; // owns every DeviceView below
    std::unordered_map<std::string, FitqLinearWeight> linears; // keyed by checkpoint tensor name
    std::unordered_map<std::string, FitqExactTensor>  exacts;
    std::unordered_map<std::string, Qwen4FitqMoeLayer> moe;    // keyed by layer base ("model.language_model.layers.{l}.")
    FitqInt8RowTable embed_tokens;

    const FitqLinearWeight* linear(const std::string& name) const {
        auto it = linears.find(name);
        return it == linears.end() ? nullptr : &it->second;
    }
    const FitqExactTensor* exact(const std::string& name) const {
        auto it = exacts.find(name);
        return it == exacts.end() ? nullptr : &it->second;
    }
    const FitqLinearWeight* lm_head() const { return linear("lm_head.weight"); }
    const Qwen4FitqMoeLayer* moe_layer(uint32_t layer) const {
        auto it = moe.find(Qwen4DeviceWeights::layer_key(layer, ""));
        return it == moe.end() ? nullptr : &it->second;
    }
};

// ----------------------------------------------------------------------------------------------------------
// Plan
// ----------------------------------------------------------------------------------------------------------
enum class Qwen4FitqRole : uint8_t {
    Exact    = 0, // `exact` record -> FitqExactTensor
    Linear   = 1, // `plain8` / `packed` record -> FitqLinearWeight
    Int8Row  = 2, // `int8row` record -> FitqInt8RowTable (embed_tokens, replicated)
};

struct Qwen4FitqPlanEntry {
    std::string                name;
    Qwen4FitqRole              role  = Qwen4FitqRole::Exact;
    FitqSplit                  split = FitqSplit::Replicate;
    std::vector<FitqRowWindow> windows; // Rows only; empty = {0, rows}
};

struct Qwen4FitqMoePlan {
    std::string layer_base; // "model.language_model.layers.{l}." or "mtp.layers.{j}."
};

struct Qwen4FitqLoadPlan {
    uint32_t                        tp = 1;
    std::vector<Qwen4FitqPlanEntry> entries;
    std::vector<Qwen4FitqMoePlan>   moe_layers;
    std::vector<std::string>        host_ple_tensors;  // consumed by `PleHostTables::load_fitq`, never uploaded
    uint64_t                        visual_skipped      = 0;
    uint64_t                        signs_claimed       = 0;
    uint64_t                        signs_unreferenced  = 0;
    uint64_t                        checkpoint_tensors  = 0;

    // Plan entry of tensor `name` (nullptr if absent / host-only). The role tells how a tensor was stored: the
    // shared-expert projections and every hyper-connection mixer tensor (`attn_/mlp_hyper_connection.*`,
    // `hyper_connection_mixer.*`) are `Exact` (BF16, FITQ 5.00bpw) OR `Linear` (plain8 / packed, Launch80 v1.0.3);
    // consumers must look in `Qwen4FitqDeviceWeights::exacts` or `::linears` accordingly.
    const Qwen4FitqPlanEntry* find(const std::string& name) const {
        for (const auto& e : entries)
            if (e.name == name) return &e;
        return nullptr;
    }
};

// Pure CPU (reads only the FitqFile header records). `tp` in {1,2}.
Status build_qwen4_fitq_plan(const Qwen4Config& cfg, const FitqFile& file, uint32_t tp, Qwen4FitqLoadPlan* out);

// Streams every rank in parallel (one thread each). `ranks.size() == plan.tp`.
Status load_qwen4_fitq_weights(const Qwen4Config& cfg, const FitqFile& file, const Qwen4FitqLoadPlan& plan,
                               std::span<Qwen4RankTarget> ranks, std::vector<Qwen4FitqDeviceWeights>* out,
                               Qwen4LoadStats* stats = nullptr);

} // namespace magneto::qwen4
