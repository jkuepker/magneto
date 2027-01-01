#pragma once

// include/magneto/format.hpp — Frozen Step-0 `.dynamo` v1 Binary Weight Bundle Specification
//
// 100% BYTE-IDENTICAL to `inkling-2-mini-dynamo/include/dynamo/format.hpp` so existing packed
// `.dynamo` bundles (`inkling2-p12.dynamo`, `inkling2-turbo-v5.dynamo`, `inkling2-exl3-2.5bpw.dynamo`)
// stream directly into discrete R9700 VRAM via `pread -> PinnedBuffer -> hipMemcpyAsync` without repacking.
//
// File layout (all little-endian):
//   [0 .. 4095]                        DynamoHeader (4096 B)
//   [table_offset .. +table_bytes]     DynamoTensorDesc[num_tensors] (256 B each)
//   [json_meta_offset .. +json_bytes]  Optional UTF-8 JSON metadata (config, calibration, perms)
//   [data_offset .. total_file_bytes]  16 KiB-aligned payload; every tensor 128 B-aligned

#include "magneto/types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace magneto {

inline constexpr char     kDynamoMagic[8]      = {'D', 'Y', 'N', 'A', 'M', 'O', '0', '1'};
inline constexpr uint32_t kDynamoFormatVersion = 1;
inline constexpr uint64_t kDynamoHeaderBytes   = 4096;
inline constexpr uint64_t kDynamoPageAlign     = 16384; // 16 KiB bundle page alignment
inline constexpr uint64_t kDynamoTensorAlign   = 128;   // 128 B tensor alignment
inline constexpr size_t   kDynamoNameMax       = 128;

// Feature flags in DynamoHeader::flags
enum DynamoBundleFlags : uint32_t {
    kFlagNone               = 0,
    kFlagDeinterleavedW13   = 1u << 0, // w13 stored [E, 2304, ...] with [0..1152)=gate, [1152..2304)=up
    kFlagTransposedRelProj  = 1u << 1, // rel_proj_t stored [1024, 16] BF16 (coalesced 32 B/dist load)
    kFlagHasHeadScreen      = 1u << 2, // unembed.screen_fp8 + screen_scale + screen_err_l2 present
    kFlagHasDSpark          = 1u << 3, // mtp.* tensors packed in bundle (skipped by default when DFlash2 active)
    kFlagHasFoldedMarkov    = 1u << 4, // mtp.markov.fold_w [200058,256] + fold_b [200058] pre-computed
    kFlagHotExpertSorted    = 1u << 5, // expert indices 0..127 permuted by frequency (router+w13+w2 together)
    kFlagAwqFoldedIntoNorm  = 1u << 6, // Tier 2b: AWQ smooth scales folded offline into attn_norm
    kFlagNaxHalfReady       = 1u << 7, // Legacy Metal 4 NAX operand compatibility flag
    kFlagPreScaledQueries   = 1u << 8, // AttnRes & cross-pass queries pre-multiplied by D^(-0.5)
    kFlagSplitSensitiveAttn = 1u << 9, // Tier 2a/2b: in_proj split into in_proj_main [8192] + wr_du/sink/kv_taps
    kFlagCodaNvfp4          = 1u << 10,// Tier 2b+: L20-23 coda experts quantized to calibrated NVFP4
    kFlagLagMajorSConv      = 1u << 11,// All sconv weights stored lag-major [4, C] (lag 0 = current)
};

// Per-tensor quantization descriptor in DynamoTensorDesc::quant_kind
enum class QuantKind : uint16_t {
    None             = 0,  // Dense F32 / BF16 / F16
    NVFP4_G16        = 1,  // 2x E2M1 per U8 + F8_E4M3 1x16 scales + F32 amax (eff scale: (amax*2688/den)/2688)
    MXFP8_G32        = 2,  // F8_E4M3 + UE8M0 1x32 scales (bias 127)
    P12_Lossless     = 3,  // Lossless 12.016 bpw BF16: codes [N,3K/2] U8 (plane A/B) + aux [N+1+E] U32
    FP8_PerRow       = 4,  // F8_E4M3 + F32 per-row scale [N] (no shared multi-tensor scale collapse)
    FP8_HeadScreen   = 5,  // F8_E4M3 [V,D] + F32 scale [V] + F32 rigorous L2 error bound [V]
    NVFP4_AWQ_GPTQ   = 6,  // Calibrated NVFP4 (same decode math as NVFP4_G16, per-row or per-tensor amax)
    Affine4_G64      = 7,  // Compat: 4-bit affine g64
    Affine8_G64      = 8,  // Compat: 8-bit affine g64
    EXL3_MCG_K2      = 9,  // EXL3 2-bpw single-codebook mcg trellis (16x16 tiles, 64 B/tile, H128 suh/svh)
    EXL3_MCG_K3      = 10, // EXL3 3-bpw single-codebook mcg trellis (16x16 tiles, 96 B/tile, H128 suh/svh)
};

// Layout flags in DynamoTensorDesc::layout_flags
enum TensorLayoutFlags : uint8_t {
    kLayoutRowMajor         = 0,
    kLayoutTransposed       = 1u << 0,
    kLayoutDeinterleavedGU  = 1u << 1, // [0..I)=gate, [I..2I)=up
    kLayoutP12PlaneAB       = 1u << 2, // 8-elem chunks: W0,W1 plane A [8c..8c+8), W2 plane B [K+4c..K+4c+4)
    kLayoutNaxTileSwizzled  = 1u << 3, // Legacy Metal 4 swizzle flag
};

#pragma pack(push, 1)

struct DynamoModelDims {
    uint32_t vocab_size_padded;    // 201024
    uint32_t vocab_size_real;      // 200058
    uint32_t hidden_size;          // 2304
    uint32_t num_layers;           // 24
    uint32_t core_start;           // 6
    uint32_t core_end;             // 18
    uint32_t num_passes;           // 3
    uint32_t num_q_heads;          // 24
    uint32_t num_kv_heads;         // 8
    uint32_t head_dim;             // 128
    uint32_t d_rel;                // 16
    uint32_t rel_extent;           // 1024
    uint32_t sliding_window;       // 1024
    uint32_t sconv_kernel;         // 4
    uint32_t attn_res_block_size;  // 6
    uint32_t num_experts;          // 128
    uint32_t top_k_experts;        // 8
    uint32_t intermediate_size;    // 1152
    uint32_t gate_rank;            // 64
    uint32_t local_layer_mask;     // kLocalLayerMask
    uint32_t nvfp4_layer_mask;     // kNvfp4LayerMask (or all 24 if kFlagCodaNvfp4)
    uint32_t mxfp8_layer_mask;     // kMxfp8LayerMask (or 0 if kFlagCodaNvfp4)
    uint32_t dspark_num_layers;    // 3
    uint32_t dspark_intermediate;  // 9216
    uint32_t dspark_markov_rank;   // 256
    uint32_t dspark_local_mask;    // (1<<0)|(1<<2)
    uint32_t dspark_tap_visits[4]; // {5, 23, 41, 48}
    float    rms_norm_eps;         // 1e-6
    float    qk_l2_clip;           // 22.627417
    float    rel_l2_clip;          // 8.0
    float    log_scaling_n_floor;  // 8192.0
    float    log_scaling_alpha;    // 0.1
    float    mlp_gate_softcap;     // 4.0
    float    mlp_up_softcap;       // 25.0
    float    route_scale;          // 8.0
    float    final_logit_softcap;  // 30.0
    float    dspark_rope_theta;    // 1e6
    uint32_t reserved[8];
};
static_assert(sizeof(DynamoModelDims) == 192, "DynamoModelDims size frozen at 192 B");
static_assert(offsetof(DynamoModelDims, dspark_tap_visits) == 104, "DynamoModelDims::dspark_tap_visits offset");
static_assert(offsetof(DynamoModelDims, rms_norm_eps) == 120, "DynamoModelDims::rms_norm_eps offset");
static_assert(offsetof(DynamoModelDims, reserved) == 160, "DynamoModelDims::reserved offset");

struct DynamoHeader {
    char            magic[8];              // "DYNAMO01"
    uint32_t        format_version;        // kDynamoFormatVersion (1)
    uint32_t        header_size;           // 4096
    uint8_t         weight_tier;           // WeightTier
    uint8_t         draft_tier;            // DraftWeightTier
    uint16_t        reserved_u16;
    uint32_t        flags;                 // DynamoBundleFlags bitmask
    uint32_t        num_tensors;           // Count of DynamoTensorDesc entries
    uint32_t        tensor_desc_size;      // 256
    uint64_t        table_offset;          // 4096
    uint64_t        table_bytes;           // num_tensors * 256
    uint64_t        json_meta_offset;      // Offset of optional UTF-8 JSON metadata
    uint64_t        json_meta_bytes;       // Length of JSON metadata (0 if none)
    uint64_t        data_offset;           // Aligned to kDynamoPageAlign (16384)
    uint64_t        data_bytes;            // Aligned to kDynamoPageAlign (16384)
    uint64_t        total_file_bytes;      // data_offset + data_bytes
    uint8_t         model_fp_blake3[32];   // Fingerprint salting SSD KV cache keys
    uint8_t         source_sha256[32];     // Source safetensors / snapshot hash
    DynamoModelDims dims;                  // 192 B
    uint8_t         padding[4096 - (8 + 4 + 4 + 1 + 1 + 2 + 4 + 4 + 4 + 8*7 + 32 + 32 + 192)];
};
static_assert(sizeof(DynamoHeader) == 4096, "DynamoHeader size frozen at 4096 B");
static_assert(offsetof(DynamoHeader, flags) == 20, "DynamoHeader::flags offset");
static_assert(offsetof(DynamoHeader, table_offset) == 32, "DynamoHeader::table_offset offset");
static_assert(offsetof(DynamoHeader, data_offset) == 64, "DynamoHeader::data_offset offset");
static_assert(offsetof(DynamoHeader, model_fp_blake3) == 88, "DynamoHeader::model_fp_blake3 offset");
static_assert(offsetof(DynamoHeader, dims) == 152, "DynamoHeader::dims offset");
static_assert(offsetof(DynamoHeader, padding) == 344, "DynamoHeader::padding offset");

struct DynamoTensorDesc {
    char     name[kDynamoNameMax]; // NUL-terminated canonical tensor name
    uint16_t dtype;                // DType
    uint16_t quant_kind;           // QuantKind
    uint8_t  ndim;                 // 1..4
    uint8_t  layout_flags;         // TensorLayoutFlags
    uint16_t group_size;           // 0, 16, 32, or 64
    uint64_t shape[4];             // Logical/storage dimensions; unused dims = 0
    uint64_t data_offset;          // Byte offset relative to DynamoHeader::data_offset (% 128 == 0)
    uint64_t byte_length;          // Exact payload byte length
    uint64_t aux_offset;           // Optional companion offset relative to data_offset (0 if unused)
    uint64_t aux_bytes;            // Companion length (0 if unused; e.g. P12 aux or scales)
    float    scalar_scale;         // e.g. outer_scale_denom = 2688.0f (or 1.0f)
    uint32_t reserved_u32;
    uint64_t checksum_xxh64;       // Optional XXH64 over payload (0 if unchecked)
    uint8_t  reserved[40];
};
static_assert(sizeof(DynamoTensorDesc) == 256, "DynamoTensorDesc size frozen at 256 B");
static_assert(offsetof(DynamoTensorDesc, dtype) == 128, "DynamoTensorDesc::dtype offset");
static_assert(offsetof(DynamoTensorDesc, shape) == 136, "DynamoTensorDesc::shape offset");
static_assert(offsetof(DynamoTensorDesc, data_offset) == 168, "DynamoTensorDesc::data_offset offset");
static_assert(offsetof(DynamoTensorDesc, aux_offset) == 184, "DynamoTensorDesc::aux_offset offset");
static_assert(offsetof(DynamoTensorDesc, scalar_scale) == 200, "DynamoTensorDesc::scalar_scale offset");
static_assert(offsetof(DynamoTensorDesc, checksum_xxh64) == 208, "DynamoTensorDesc::checksum_xxh64 offset");
static_assert(offsetof(DynamoTensorDesc, reserved) == 216, "DynamoTensorDesc::reserved offset");

#pragma pack(pop)

// ============================================================================
// Canonical Tensor Names inside `.dynamo` v1 Bundles
// ============================================================================
// Global / Embeddings / Output:
//   "embed.weight"                         [200058, 2304] BF16 (padding trimmed)
//   "embed_norm.weight"                    [2304] BF16
//   "norm.weight"                          [2304] BF16
//   "unembed.weight"                       [200058, 2304] BF16 | P12_CODES (aux=P12_AUX) | FP8_E4M3 (aux=F32[V] scales)
//   "unembed.screen_fp8"                   [200058, 2304] FP8_E4M3 (when kFlagHasHeadScreen)
//   "unembed.screen_scale"                 [200058] F32
//   "unembed.screen_err_l2"                [200058] F32
//
// AttnRes & Cross-Pass Queries (pre-scaled by D^(-0.5) when kFlagPreScaledQueries):
//   "attn_res.attn_queries.{0..22}"        [1, 2304] (local) or [3, 2304] (full idx 4,10,16,22) F32
//   "attn_res.mlp_queries.{0..23}"         [2304] F32
//   "attn_res.output_query"                [2304] F32
//   "layers.{6..17}.loop_msg_queries"      [4, 2304] F32 (order: attn/q, k, v, mlp)
//
// Per-Layer Attention (L in 0..23):
//   Native / P12: "layers.{L}.attn.in_proj.weight" [8600|8664, 2304] BF16 | P12_CODES (aux=P12_AUX)
//   FP8Attn / Turbo / EXL3 (kFlagSplitSensitiveAttn):
//     "layers.{L}.attn.in_proj_main.weight" [8192, 2304], ".scale", ".amax"
//     "layers.{L}.attn.wr_du.weight"        [384, 2304]
//     "layers.{L}.attn.sink_proj.weight"    [24, 2304]
//     "layers.{F}.attn.kv_taps.weight"      [64, 2304]
//   Shared: wo_ud.{weight,scale,amax}, q_l2_clip, rel_l2_clip, rel_proj_t, norm / {q,k,v}_norm,
//           {k,v}_sconv / {k,v}_sconv_static, attn_sconv, mlp_sconv, mlp_norm.
//
// Loop Controllers (L in 6..17, s in {attn, k, v, mlp}):
//   "layers.{L}.ctrl.{s}.{down,gain,forget}"
//
// MoE Router & Experts (L in 0..23):
//   "layers.{L}.mlp.router.{weight,bias}", optional "layers.{L}.mlp.expert_perm"
//   NVFP4:  w13.{weight,scale,amax}, w2.{weight,scale,amax}
//   MXFP8:  w13.{weight,scale}, w2.{weight,scale}
//   EXL3:   w13.{weight,suh,svh}, w2.{weight,suh,svh} (QuantKind::EXL3_MCG_K2 / K3)
//
// Optional Legacy DSpark MTP7 tensors ("mtp.*"): skipped on upload when EngineConfig::skip_unused_mtp == true.

// ============================================================================
// Untrusted-input validation (no sum or product below can wrap)
// ============================================================================
inline constexpr uint32_t kDynamoMaxTensors       = 65536;         // 16 MiB of descriptors
inline constexpr uint64_t kDynamoMaxJsonMetaBytes = 64ULL << 20;

// True iff `[offset, offset + bytes)` lies inside `[lo, hi)`.
constexpr bool dynamo_range_within(uint64_t offset, uint64_t bytes, uint64_t lo, uint64_t hi) noexcept {
    return offset >= lo && offset <= hi && bytes <= hi - offset;
}

// `*sum += v`; returns false and leaves `*sum` unchanged on overflow.
constexpr bool dynamo_checked_add(uint64_t* sum, uint64_t v) noexcept {
    if (v > UINT64_MAX - *sum) return false;
    *sum += v;
    return true;
}

// Checks the header against itself. The caller must still compare `total_file_bytes` with the real file size before it
// allocates or reads anything sized by the header. Offsets of empty table / JSON sections are ignored.
inline bool validate_dynamo_header(const DynamoHeader& h) noexcept {
    if (std::memcmp(h.magic, kDynamoMagic, sizeof(kDynamoMagic)) != 0) return false;
    if (h.format_version != kDynamoFormatVersion) return false;
    if (h.header_size != kDynamoHeaderBytes) return false;
    if (h.tensor_desc_size != sizeof(DynamoTensorDesc)) return false;
    if (h.data_offset < kDynamoHeaderBytes || (h.data_offset % kDynamoPageAlign) != 0) return false;
    if (!dynamo_range_within(h.data_offset, h.data_bytes, 0, h.total_file_bytes)) return false;

    if (h.num_tensors > kDynamoMaxTensors) return false;
    if (h.table_bytes != uint64_t{h.num_tensors} * sizeof(DynamoTensorDesc)) return false;
    if (h.json_meta_bytes > kDynamoMaxJsonMetaBytes) return false;
    const bool has_table = h.table_bytes != 0;
    const bool has_json  = h.json_meta_bytes != 0;
    if (has_table && !dynamo_range_within(h.table_offset, h.table_bytes, kDynamoHeaderBytes, h.data_offset)) return false;
    if (has_json && !dynamo_range_within(h.json_meta_offset, h.json_meta_bytes, kDynamoHeaderBytes, h.data_offset)) {
        return false;
    }
    // Both ranges end at or before data_offset, so these sums cannot wrap.
    if (has_table && has_json && h.table_offset < h.json_meta_offset + h.json_meta_bytes &&
        h.json_meta_offset < h.table_offset + h.table_bytes) {
        return false;
    }
    return true;
}

// Checks one descriptor against the payload slab (`DynamoHeader::data_bytes`): NUL-terminated non-empty name, 128 B-aligned
// offsets, payload and companion ranges inside the slab.
inline bool validate_dynamo_tensor_desc(const DynamoTensorDesc& d, uint64_t data_bytes) noexcept {
    if (d.name[0] == '\0' || std::memchr(d.name, '\0', kDynamoNameMax) == nullptr) return false;
    if ((d.data_offset % kDynamoTensorAlign) != 0) return false;
    if (!dynamo_range_within(d.data_offset, d.byte_length, 0, data_bytes)) return false;
    if (d.aux_bytes == 0) return true;
    return (d.aux_offset % kDynamoTensorAlign) == 0 && dynamo_range_within(d.aux_offset, d.aux_bytes, 0, data_bytes);
}

} // namespace magneto
