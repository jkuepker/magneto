#pragma once

// models/qwen4/include/qwen4/weights_exl3.hpp — TP=1/2 streaming loader for EXL3 (trellis, codebook "mul1") Qwen4.
//
// Pure C++20 (no <hip/...>). Two stages, like `weights_qwen4.hpp`:
//   1. `build_qwen4_exl3_plan` (pure CPU): derives every expected tensor from `Qwen4Config`, validates it against
//      the shard headers and computes the exact TP=1/2 sharding.
//   2. `load_qwen4_exl3_weights`: one thread + stream + pinned staging slice per rank, `pread -> pinned ->
//      upload_async` (no mmap).
//
// An EXL3 linear `<prefix>` (HF weight `[N=out, K=in]`) is stored as four tensors:
//   `<prefix>.trellis` I16 `[K/16, N/16, 16*k_bits]`, `<prefix>.suh` F16 `[K]`, `<prefix>.svh` F16 `[N]`,
//   `<prefix>.mul1` I32 scalar `[]` holding the codebook multiplier, or EMPTY `[0]` (bare marker).
//   K % 128 == 0, N % 128 == 0, `k_bits` in {4, 5, 6, 8} (always read from the trellis shape: EXL3-INT8 mixes K=4
//   trunk / MoE / QSA q_proj with K=6 QSA k/v/o_proj and lm_head).
//
// Trellis codebook (`codebook`, matches `magneto::kernels::Exl3LinearView::codebook`): 2u = `mul1` (0x83DCD12D,
// default; legacy `4.36bpw-v3` checkpoints) or 3u = EXL3-INT8 `mul24` (0x00DCD12D). Detection (first match wins):
//   1. per-tensor marker: `<prefix>.mul24` / `<prefix>.exl3_int8` (I32 scalar or EMPTY) -> 3u (replaces `.mul1`);
//   2. scalar `<prefix>.mul1` VALUE: 0x00DCD12D (14471469) -> 3u, 0x83DCD12D -> 2u. The tensor outranks every
//      config string, so `kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8` decodes as `mul24` even when its config spells the
//      codebook "mul1", and a 0x83DCD12D checkpoint stays `mul1` whatever the config says;
//   3. EMPTY `.mul1` (or a scalar that is neither multiplier) -> the checkpoint default: `config.json`
//      `quantization_config` / sibling `quantization_config.json` `"codebook"` equal to `"mul24"` / `"exl3_int8"`
//      (case-insensitive) or the integer `3`, or `"quant_method": "exl3_int8"` -> 3u; anything else / missing /
//      malformed -> 2u (legacy `4.36bpw-v3` checkpoints are unchanged).
// The codebook must be identical across every expert of a routed group.
//
// EXL3-INT8 group-32 int8 tensors: an unquantized `<module>.weight` `[rows, cols]` may instead be stored as
//   `<module>.int8_w32`        I8  `[rows, cols]`      (two's complement, cols % 32 == 0)
//   `<module>.int8_w32_scales` F16 `[rows, cols / 32]` (one scale per 32 consecutive columns of a row)
// (`embed_tokens`, layers 20..39 `{attn,mlp}_hyper_connection.input_mix_weight_{down,up}` and
// `hyper_connection_mixer.input_mix_weight_{down,up}`; layers 0..19 keep F16 `.weight`). The lookup is per tensor:
// `<module>.weight` wins when present, else `<module>.int8_w32` (also tried: `<module>.weight.int8_w32` and the
// `model.` alias of a `model.language_model.` name). They are dequantized WHILE STREAMING,
// `bf16_rne(f16_to_f32(scale) * float(q))` (exact in FP32, same formula as the PLE `Int8SymGroup32` rows), in the
// pinned staging buffer (`pread` I8 + scales -> staging -> BF16 in staging -> `upload_async`), so the device layout
// is the usual BF16 `[rows, cols]` under the usual `<module>.weight` key: no mmap, nothing host-resident.
//
// [12-8] Native mHC mix weights: the int8_w32 `{attn,mlp}_hyper_connection.input_mix_weight_{down,up}` /
// `hyper_connection_mixer.input_mix_weight_{down,up}` entries are flagged `hc_mix` by the plan. With
// `Qwen4Exl3LoadPlan::keep_hc_int8` set (the graph sets it from MAGNETO_Q4_HC_INT8_DIRECT, default on) the loader
// ALSO uploads their raw I8 values and F16 scales, from the same staging pass that feeds the BF16 dequantization (one
// `pread`, no mmap), into `Qwen4Exl3DeviceWeights::int8_w32[<module>.weight]`. The decode / verify mHC kernels then
// run on the checkpoint's own bytes (no BF16 rounding, no per-row re-quantization); the BF16 copy stays for prefill.
// These tensors are `Replicate`: at TP=2 both ranks hold identical, complete copies (never sliced), so TP=1 and TP=2
// see the same weights bit for bit. Layers 0..19 / MTP (F16 `.weight`) have no native entry and are unchanged.
//
// A non-expert linear with no `<prefix>.trellis` but an unquantized `<prefix>.weight` (or `.int8_w32`) is loaded as
// an exact BF16 tensor instead (`exacts[<prefix>.weight]`; the graph already runs trellis-or-exact).
//
// MTP head (`mtp.pre_fc_norm_*`, `mtp.fc_*`, `mtp.hyper_connection_mixer.*`, `mtp.layers.{j}.*`): optional. No
// `mtp.` tensor at all -> skipped (`plan.has_mtp == false`); any `mtp.` tensor -> the whole set is required and
// loaded with the same per-tensor codebook / int8_w32 / K detection as the trunk. The MTP root is the TOP-LEVEL
// `mtp.` (like `lm_head`, it does not carry `model.language_model.`); MTP tensors nested under another prefix
// (`<x>.mtp.*`) are a FormatError, never a silently dropped drafter.
//
// Verified `kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8` layout (what `build_qwen4_exl3_plan` has to accept as-is):
//   - `config.json` `quantization_config`: `quant_method` "exl3" (NOT "exl3_int8"), `codebook` "mul1",
//     `head_bits` 6, `mtp_bits` 4. Nothing in the config says INT8 / `mul24`: the codebook comes ONLY from the
//     I32 scalar `[]` `<prefix>.mul1` value (rule 2 above), and K only from the trellis shapes.
//   - trunk names carry `model.language_model.`: `model.language_model.embed_tokens.int8_w32` (+ `_scales`),
//     `model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down.int8_w32` I8 `[256, 8192]` with
//     scales F16 `[256, 256]`, `..._up.int8_w32` I8 `[8192, 256]` with scales F16 `[8192, 8]`.
//   - MTP (3131 tensors = `plan.mtp_tensors`): `mtp.fc_embedding` / `mtp.fc_hidden` are trellis linears
//     (`.trellis` / `.suh` / `.svh` / `.mul1`); every MTP mHC tensor is a plain F16 / BF16 `.weight`
//     (`mtp.hyper_connection_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up}.weight`,
//     `mtp.layers.0.{attn,mlp}_hyper_connection.{...,block_inject_weight}.weight`), not int8_w32.
//
// Sharding (rank r of tp):
//   RowSplit (N split): trellis columns-of-tiles window `[0..K/16) x [r*N/tp/16 ..)` (2D col window), svh slice, suh replicated.
//   ColSplit (K split): trellis contiguous dim-0 slice `[r*K/16/tp ..)`, suh slice, svh replicated.
//   QkvPack  (GDN in_proj_qkv): three N-windows `[Q_r | K_r | V_r]` packed contiguously, svh packed likewise.
//   Replicate: whole.
// Routed experts are packed per (layer, projection) into ONE contiguous group `[E, ...]`.
// Small F16 tensors (mHC, router, shared_expert_gate, GDN in_proj_a/b, PLE conv1d/key_proj/value_proj,
// mtp.pre_fc_norm_hidden) are converted F16 -> BF16 (RNE) in the pinned staging buffer BEFORE upload.

#include "magneto/hip_ctx.hpp"
#include "magneto/safetensors.hpp"
#include "magneto/types.hpp"

#include "qwen4/config.hpp"
#include "qwen4/weights_qwen4.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace magneto::qwen4 {

// Device-resident EXL3 linear (LOCAL per-rank K/N). `exact` / `exact_bf16` are reserved for layers kept
// as exact BF16 (never populated by this loader).
struct Qwen4Exl3Linear {
    uint32_t   K = 0, N = 0, k_bits = 0;
    uint8_t    codebook = 2u; // 2u = mul1 (0x83DCD12D), 3u = EXL3-INT8 mul24 (0x00DCD12D); k_bits in {4, 5, 6, 8}
    DeviceView trellis, suh, svh;
    bool       exact = false;
    DeviceView exact_bf16;
    bool       valid() const noexcept { return exact ? exact_bf16.valid() : (trellis.valid() && suh.valid() && svh.valid()); }
};

// Routed-expert group: trellis `[E, K/16, N/16, 16*k_bits]`, suh `[E, K]`, svh `[E, N]` (LOCAL K/N).
struct Qwen4Exl3MoeGroup {
    uint32_t   E = 0, K = 0, N = 0, k_bits = 0;
    uint8_t    codebook = 2u; // 2u = mul1, 3u = EXL3-INT8 mul24 (identical for every expert of the group)
    DeviceView trellis, suh, svh; // per-expert contiguous [E, ...]
    bool       valid() const noexcept { return trellis.valid() && suh.valid() && svh.valid(); }
};

struct Qwen4Exl3MoeLayer {
    Qwen4Exl3MoeGroup gate, up, down;
};

// ---- pure CPU helpers (unit-testable) -------------------------------------------------------------------

// F16 bits -> BF16 bits, round-to-nearest-even (exact f16 -> f32, then RNE; NaN stays quiet NaN).
uint16_t exl3_f16_to_bf16_rne(uint16_t h) noexcept;
inline uint16_t f16_to_bf16_rne(uint16_t h) noexcept { return exl3_f16_to_bf16_rne(h); } // alias

// Trellis codebook multipliers as stored in a scalar I32 `<prefix>.mul1` tensor (bit pattern).
inline constexpr uint32_t kExl3Mul1Multiplier  = 0x83DCD12Du; // `mul1`  -> codebook 2u
inline constexpr uint32_t kExl3Mul24Multiplier = 0x00DCD12Du; // `mul24` -> codebook 3u (14471469, EXL3-INT8)
// Codebook id of a `.mul1` scalar: 3u for 0x00DCD12D, 2u for 0x83DCD12D, 0 for anything else (= "says nothing",
// the caller falls back to the checkpoint default).
constexpr uint8_t exl3_codebook_from_multiplier(uint32_t mul) noexcept {
    return mul == kExl3Mul24Multiplier ? uint8_t(3u) : mul == kExl3Mul1Multiplier ? uint8_t(2u) : uint8_t(0u);
}

// `*.int8_w32`: columns per F16 scale.
inline constexpr uint32_t kExl3Int8GroupSize = 32;
// Dequantizes `groups` int8_w32 groups: `out[g*32 + i] = bf16_rne(f16_to_f32(scale_f16[g]) * float(q[g*32 + i]))`
// (BF16 bits; the FP32 product of an 11-bit and a 7-bit significand is exact, so there is ONE rounding).
// `q` holds `groups * 32` bytes, `out` `groups * 32` u16; the ranges must not overlap.
void exl3_int8_w32_dequant_bf16(const int8_t* q, const uint16_t* scale_f16, uint64_t groups, uint16_t* out) noexcept;
// Groups dequantized per staging pass: one group needs 64 B BF16 out + 32 B I8 + 2 B scale = 98 B of staging.
constexpr uint64_t exl3_int8_w32_chunk_groups(uint64_t staging_bytes) noexcept {
    return staging_bytes / (uint64_t(kExl3Int8GroupSize) * 3u + 2u);
}
// Streams groups `[group_begin, +groups)` of an int8_w32 tensor pair into `dst` as BF16 (`groups * 64` bytes):
// `pread` I8 + scales -> `staging` laid out `[BF16 out | I8 | F16 scales]` -> dequantize in staging ->
// `upload_async` + `synchronize` per pass. Zero mmap; any staging size >= 98 B works (it only sets the pass size).
// [12-8] `q_dst` / `scale_dst` (both or neither): the same pass also uploads the raw I8 values (`groups * 32` bytes)
// and the raw F16 scales (`groups * 2` bytes) from the staging buffer, i.e. the native tensors with no second `pread`.
Status stream_qwen4_exl3_int8_w32(const SafetensorsIndex& q_index, const SafetensorsTensorInfo& q,
                                  const SafetensorsIndex& scale_index, const SafetensorsTensorInfo& scales,
                                  HipStream& stream, const PinnedView& staging, const DeviceView& dst,
                                  uint64_t group_begin, uint64_t groups, const DeviceView* q_dst = nullptr,
                                  const DeviceView* scale_dst = nullptr);

// A `[row_begin, +row_count) x [col_begin, +col_count)` window (in elements) of a 2D view.
struct Exl3Window {
    uint64_t row_begin = 0, row_count = 0, col_begin = 0, col_count = 0;
};
// A contiguous range (in elements).
struct Exl3Range {
    uint64_t begin = 0, count = 0;
};

// Trellis viewed as 2D I16 `[K/16, (N/16) * 16*k_bits]`. RowSplit window of rank `rank` (N split).
Exl3Window exl3_rowsplit_trellis_window(uint64_t K, uint64_t N, uint32_t k_bits, uint32_t tp, uint32_t rank) noexcept;
// ColSplit trellis slice (K split): contiguous range in I16 elements of the flattened trellis.
Exl3Range exl3_colsplit_trellis_range(uint64_t K, uint64_t N, uint32_t k_bits, uint32_t tp, uint32_t rank) noexcept;
// svh slice for RowSplit (`total` = N) / suh slice for ColSplit (`total` = K): `[rank*total/tp, +total/tp)`.
Exl3Range exl3_slice_vec(uint64_t total, uint32_t tp, uint32_t rank) noexcept;
// QkvPack: per-segment N windows (`segments` = (first_n, n) FULL-model) -> rank-local `(n_begin, n_count)` each.
std::vector<Exl3Range> exl3_qkv_windows(std::span<const std::pair<uint64_t, uint64_t>> segments, uint32_t tp,
                                        uint32_t rank);
// CPU reference of the QkvPack trellis pack: src I16 `[Kt, Nt, W]` (`W = 16*k_bits`), `windows` in N ELEMENTS
// (multiples of 16) -> dst `[Kt, sum(window/16), W]`.
void exl3_pack_trellis_cols_cpu(const int16_t* src, uint64_t Kt, uint64_t Nt, uint32_t W,
                                std::span<const Exl3Range> windows, int16_t* dst) noexcept;

// ---- shards ---------------------------------------------------------------------------------------------

// Opened EXL3 checkpoint shards (`model.safetensors` / `model-*.safetensors`; `model-vision.safetensors` and
// `ngram_embedding*.safetensors` are skipped and their absence is never an error).
struct Qwen4Exl3ShardIndex;
Status open_qwen4_exl3_shards(const std::string& model_dir, Qwen4Exl3ShardIndex* out);

struct Qwen4Exl3ShardIndex {
    struct Ref {
        uint32_t                     shard = 0;
        const SafetensorsTensorInfo* info  = nullptr;
    };
    static Status open(const std::string& dir, Qwen4Exl3ShardIndex* out) { return open_qwen4_exl3_shards(dir, out); }
    // True when any tensor name starts with `prefix`.
    bool has_prefix(const std::string& prefix) const {
        for (const auto& kv : by_name_)
            if (kv.first.compare(0, prefix.size(), prefix) == 0) return true;
        return false;
    }
    // A tensor name containing `infix` (nullptr when there is none; which one is unspecified). Diagnostics only.
    const std::string* find_containing(const std::string& infix) const {
        for (const auto& kv : by_name_)
            if (kv.first.find(infix) != std::string::npos) return &kv.first;
        return nullptr;
    }
    // Test/diagnostic: open an explicit list of shard files.
    static Status open_files(const std::vector<std::string>& files, Qwen4Exl3ShardIndex* out);

    bool      find(const std::string& name, Ref* out) const;
    bool      has(const std::string& name) const { return by_name_.find(name) != by_name_.end(); }
    size_t    num_shards() const noexcept { return shards_.size(); }
    size_t    num_tensors() const noexcept { return by_name_.size(); }
    const SafetensorsIndex& shard(uint32_t i) const { return shards_[i]; }
    // Checkpoint-wide default codebook (2u = mul1, 3u = mul24) parsed from `<shard dir>/config.json`
    // `quantization_config` and `<shard dir>/quantization_config.json` (`"codebook"`: "mul24" / "exl3_int8" or 3;
    // `"quant_method": "exl3_int8"`); 2u otherwise. Only consulted for an EMPTY / unrecognized `.mul1` marker: a
    // scalar `.mul1` multiplier always decides for its own tensor.
    uint8_t default_codebook() const noexcept { return default_codebook_; }

private:
    uint8_t                                 default_codebook_ = 2u;
    std::vector<SafetensorsIndex>           shards_;
    std::unordered_map<std::string, Ref>    by_name_;
};

// `model.safetensors` / `model-*.safetensors` in `model_dir` (vision / ngram files skipped, never required).
Status open_qwen4_exl3_shards(const std::string& model_dir, Qwen4Exl3ShardIndex* out);

// ---- plan -----------------------------------------------------------------------------------------------

struct Qwen4Exl3TensorRef {
    uint32_t    shard = 0;
    std::string name;
};

struct Qwen4Exl3LinearEntry {
    std::string          key;                 // `<prefix>` (device map key for non-expert linears)
    Qwen4Shard           mode = Qwen4Shard::Replicate;
    Qwen4Exl3TensorRef   trellis, suh, svh;
    uint32_t             K = 0, N = 0, k_bits = 0; // FULL checkpoint dims
    uint8_t              codebook = 2u;            // 2u = mul1, 3u = EXL3-INT8 mul24 (see header comment)
    std::vector<std::pair<uint64_t, uint64_t>> segments; // QkvPack: (first_n, n) FULL
    std::string          group;               // routed experts: `...mlp.experts.{gate,up,down}_proj`
    uint32_t             expert = 0, num_experts = 1;

    uint32_t local_k(uint32_t tp) const noexcept { return mode == Qwen4Shard::ColSplit ? K / tp : K; }
    uint32_t local_n(uint32_t tp) const noexcept {
        return (mode == Qwen4Shard::RowSplit || mode == Qwen4Shard::QkvPack) ? N / tp : N;
    }
    uint64_t trellis_bytes(uint32_t tp) const noexcept {
        return uint64_t(local_k(tp) / 16) * (local_n(tp) / 16) * (16ULL * k_bits) * 2;
    }
    uint64_t suh_bytes(uint32_t tp) const noexcept { return uint64_t(local_k(tp)) * 2; }
    uint64_t svh_bytes(uint32_t tp) const noexcept { return uint64_t(local_n(tp)) * 2; }
};

struct Qwen4Exl3PlainEntry {
    std::string           key;
    Qwen4Exl3TensorRef    ref;
    Qwen4Shard            mode      = Qwen4Shard::Replicate; // Replicate / RowSplit / QkvPack (rows)
    SafetensorsDType      src_dtype = SafetensorsDType::Unknown;
    SafetensorsDType      dtype     = SafetensorsDType::Unknown; // device dtype (BF16 when converted)
    bool                  f16_to_bf16 = false; // true iff src_dtype == F16
    bool                  f32_to_bf16 = false; // true iff src_dtype == F32 (device dtype is always BF16)
    // EXL3-INT8 group-32 int8 storage: `ref` is `<module>.int8_w32` (src_dtype I8, `[rows, cols]`), `scales` is
    // `<module>.int8_w32_scales` (F16, `rows * cols / 32` values); `key` stays the canonical `<module>.weight`
    // and the device tensor is BF16 `[rows, cols]` like every other plain entry.
    bool                  int8_w32 = false;
    Qwen4Exl3TensorRef    scales;
    std::vector<uint64_t> shape;                                  // FULL checkpoint shape
    std::vector<std::pair<uint64_t, uint64_t>> segments;          // QkvPack: (first_row, rows) FULL
    // [12-8] An int8_w32 mHC mix weight (`input_mix_weight_{down,up}`, always `Replicate`): the loader keeps the
    // native I8 + F16 scales on device as well when `Qwen4Exl3LoadPlan::keep_hc_int8` is set.
    bool                  hc_mix = false;

    uint64_t              row_bytes() const noexcept;
    std::vector<uint64_t> local_shape(uint32_t tp) const;
    uint64_t              local_bytes(uint32_t tp) const;
};

struct Qwen4Exl3LoadPlan {
    uint32_t                          tp = 1;
    std::vector<Qwen4Exl3LinearEntry> linears;
    std::vector<Qwen4Exl3PlainEntry>  plains;
    uint64_t                          checkpoint_tensors = 0;
    uint64_t                          unclaimed_tensors  = 0; // present in shards, not consumed (reported only)
    uint64_t                          int8_w32_tensors   = 0; // plain entries stored as `*.int8_w32` (+ scales)
    uint64_t                          mul24_linears      = 0; // trellis linears with codebook 3u (EXL3-INT8 `mul24`)
    bool                              has_mtp            = false; // `mtp.*` present in the shards and planned
    // Checkpoint tensors consumed by the MTP head (0 without MTP). One full-attention MTP layer with an indexer is
    // `59 + 12 * num_experts` tensors: 3131 for the real 256-expert EXL3-INT8 checkpoint.
    uint64_t                          mtp_tensors        = 0;
    // [12-8] int8_w32 mHC mix weights (`hc_mix` plain entries): 82 for the real EXL3-INT8 checkpoint (layers 20..39
    // x {attn, mlp} x {down, up} + the final mixer's 2).
    uint64_t                          hc_int8_w32_tensors = 0;
    // [12-8] Loader switch, set by the caller between `build_qwen4_exl3_plan` and `load_qwen4_exl3_weights`: keep the
    // native I8 + F16 scales of every `hc_mix` entry on device (`Qwen4Exl3DeviceWeights::int8_w32`). Default off, so
    // a plan loads exactly as before unless the caller opts in (+2.125 MiB VRAM per kept tensor and rank).
    bool                              keep_hc_int8       = false;
};

// Pure CPU: validates `shards` against `cfg` for tp in {1,2}.
Status build_qwen4_exl3_plan(const Qwen4Config& cfg, const Qwen4Exl3ShardIndex& shards, uint32_t tp, Qwen4Exl3LoadPlan* out);

// ---- device weights -------------------------------------------------------------------------------------

// [12-8] A native int8_w32 tensor kept on device (the checkpoint bytes): `w[r, c] = f16(scales[r, c / 32]) * q[r, c]`.
struct Qwen4Exl3Int8W32 {
    DeviceView q;      // I8  [rows, cols]
    DeviceView scales; // F16 [rows, cols / 32]
    uint64_t   rows = 0, cols = 0;
    bool       valid() const noexcept { return q.valid() && scales.valid() && rows != 0 && cols != 0; }
};

struct Qwen4Exl3DeviceWeights {
    uint32_t rank = 0;
    uint32_t tp   = 1;
    std::vector<DeviceBuffer> slabs; // owns every DeviceView below
    // keyed by module base, e.g. "lm_head" or "model.language_model.layers.0.linear_attn.out_proj"
    std::unordered_map<std::string, Qwen4Exl3Linear> linears;
    // keyed by full HF tensor name (F16 converted to BF16 in staging)
    std::unordered_map<std::string, DeviceView> exacts;
    // keyed by layer base "model.language_model.layers.{l}." or "mtp.layers.0."
    std::unordered_map<std::string, Qwen4Exl3MoeLayer> moe;
    // [12-8] Native int8_w32 mHC mix weights, keyed like `exacts` by the canonical `<module>.weight` name (the same
    // tensor is ALSO in `exacts` as its BF16 dequantization). Empty unless the plan had `keep_hc_int8`.
    std::unordered_map<std::string, Qwen4Exl3Int8W32> int8_w32;

    // The native int8_w32 tensor of `name` (`<module>.weight`), nullptr when it was not kept / is not int8_w32.
    const Qwen4Exl3Int8W32* native_int8(const std::string& name) const {
        auto it = int8_w32.find(name);
        return it == int8_w32.end() ? nullptr : &it->second;
    }

    const Qwen4Exl3Linear* linear(const std::string& base) const {
        auto it = linears.find(base);
        if (it == linears.end() && base.size() > 7 && base.compare(base.size() - 7, 7, ".weight") == 0)
            it = linears.find(base.substr(0, base.size() - 7));
        return it == linears.end() ? nullptr : &it->second;
    }
    DeviceView exact(const std::string& name) const {
        auto it = exacts.find(name);
        return it == exacts.end() ? DeviceView{} : it->second;
    }
    const Qwen4Exl3MoeLayer* moe_layer(uint32_t layer, bool mtp = false) const {
        const std::string k = (mtp ? "mtp.layers." : "model.language_model.layers.") + std::to_string(layer) + ".";
        auto              it = moe.find(k);
        return it == moe.end() ? nullptr : &it->second;
    }
    // MTP head (`mtp.*`): loaded only when the checkpoint carries it (see `Qwen4Exl3LoadPlan::has_mtp`).
    bool has_mtp() const { return exacts.find("mtp.pre_fc_norm_embedding.weight") != exacts.end(); }
    // `mtp_linear(0, "self_attn.k_proj")` -> trellis linear "mtp.layers.0.self_attn.k_proj" (nullptr when absent /
    // stored exact); routed MTP experts are `moe_layer(j, /*mtp=*/true)`.
    const Qwen4Exl3Linear* mtp_linear(uint32_t layer, const std::string& suffix) const {
        return linear(Qwen4DeviceWeights::mtp_layer_key(layer, suffix));
    }
};

// Streams all ranks in parallel (one thread each). `ranks.size() == plan.tp`; summed staging <= 512 MiB cap.
Status load_qwen4_exl3_weights(const Qwen4Config& cfg, const Qwen4Exl3ShardIndex& shards, const Qwen4Exl3LoadPlan& plan,
                               std::span<Qwen4RankTarget> ranks, std::vector<Qwen4Exl3DeviceWeights>* out,
                               Qwen4LoadStats* stats = nullptr);

} // namespace magneto::qwen4
