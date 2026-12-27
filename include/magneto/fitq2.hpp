#pragma once

// include/magneto/fitq2.hpp — Pure C++20 FITQ 2.0 (Fewest-Instruction Trellis Quantization v2)
// Specification, Conforming Sharded-Safetensors Reader, Reference Decoders, and Block-128 A8 Reference.
//
// ZERO `<hip/hip_runtime.h>` leakage: safe to include from any pure C++20 host TU.
// Keeps `.dynamo` v1 (`format.hpp`) and FITQ v1.0 (`fitq.hpp`) 100% untouched.
//
// Conforms to FITQ 2.0 Specification (`FORMAT.md`, container version 2):
//   - Standard HF sharded `safetensors` (`model*.safetensors` + `model.safetensors.index.json`)
//     paired with compact canonical `fitq_manifest.json` (`version = 2`, `tile_order = "input_major"`).
//   - Unified 15-code trellis ladder (`fq0p5`..`fq6`, 0.50..6.00 bpw) + 6 storage kinds
//     (`packed`, `plain8`, `int8row`, `packedrow`, `exact`, `signs`). Legacy v1 codes (`t2..t6`) refused.
//   - Unconditional FP32 `s_row` on `packed` & `plain8`; FP16 `scales` on `int8row` & `packedrow`.
//   - Block-128 dynamic INT8 activations (`meta.a8_block_size`, default 128; `0` => whole-token `null`).
//   - Normative float-free `weights_sha256`, `signature`, `source_files`, and lazy/full `tensor_sha256`.

#include "magneto/fitq.hpp" // FitqStorageKind, FitqExactDType, fitq_f16_to_f32, fitq_hadamard_*, fitq_sha256_hex
#include "magneto/safetensors.hpp"
#include "magneto/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace magneto {

// ============================================================================
// 1. FITQ 2.0 15-Code Trellis Ladder (`fq0p5` .. `fq6`)
// ============================================================================

enum class Fitq2CodeType : uint8_t {
    FQ0P5  = 0,  // 0.50 bpw (V16_LIN,  V=16, L=32, kS_c=8,  f=0, W=4)
    FQ0P75 = 1,  // 0.75 bpw (V16_TERN, V=16, L=32, kS_c=12, f=0, W=6)
    FQ1    = 2,  // 1.00 bpw (U4_V8,    V=8,  L=32, kS_c=8,  f=0, W=8)
    FQ1P25 = 3,  // 1.25 bpw (Q2,       V=8,  L=32, kS_c=10, f=0, W=10)
    FQ1P5  = 4,  // 1.50 bpw (Q2,       V=8,  L=32, kS_c=12, f=0, W=12)
    FQ1P75 = 5,  // 1.75 bpw (Q2,       V=4,  L=32, kS_c=7,  f=0, W=14)
    FQ2    = 6,  // 2.00 bpw (Q3,       V=4,  L=32, kS_c=8,  f=0, W=16)
    FQ2P5  = 7,  // 2.50 bpw (Q3,       V=4,  L=32, kS_c=10, f=0, W=20)
    FQ3    = 8,  // 3.00 bpw (Q2+1f,    V=4,  L=32, kS_c=8,  f=1, W=24)
    FQ3P5  = 9,  // 3.50 bpw (Q2+2f,    V=4,  L=24, kS_c=6,  f=2, W=28)
    FQ4    = 10, // 4.00 bpw (Q3+2f,    V=4,  L=32, kS_c=8,  f=2, W=32)
    FQ4P5  = 11, // 4.50 bpw (Q3+2f,    V=4,  L=32, kS_c=10, f=2, W=36)
    FQ5    = 12, // 5.00 bpw (Q3+3f,    V=4,  L=32, kS_c=8,  f=3, W=40)
    FQ5P5  = 13, // 5.50 bpw (Q3+4f,    V=4,  L=24, kS_c=6,  f=4, W=44)
    FQ6    = 14, // 6.00 bpw (Q4+4f,    V=4,  L=32, kS_c=8,  f=4, W=48)
    Unknown = 255,
};

inline constexpr uint32_t kFitq2NumCodeTypes = 15u;

enum class Fitq2Family : uint8_t {
    V16Lin  = 0, // fq0p5
    V16Tern = 1, // fq0p75
    U4V8    = 2, // fq1
    Q2      = 3, // fq1p25, fq1p5, fq1p75, fq3, fq3p5
    Q3      = 4, // fq2, fq2p5, fq4, fq4p5, fq5, fq5p5
    Q4      = 5, // fq6
};

struct Fitq2CodeSpec {
    Fitq2CodeType type;
    const char*   name;
    double        bits;
    Fitq2Family   family;
    uint32_t      V;       // values per step (16, 8, or 4)
    uint32_t      L;       // coarse circular window bits (32 or 24)
    uint32_t      kS_c;    // coarse bits per step
    uint32_t      f_bits;  // fine bits per weight (0..4)
    uint32_t      sc;      // coarse multiplier
    uint32_t      delta;   // fine multiplier
    uint32_t      W_c;     // coarse u32 words per 256-value (16x16) tile
    uint32_t      W_f;     // fine u32 words per 256-value (16x16) tile
    uint32_t      W;       // total u32 words per 16x16 tile (W_c + W_f)
    uint32_t      q_max;   // max unsigned code value
    float         centre;  // exact mathematical centre (always half-integer, exact in fp32)
    float         default_unit; // informative default fp32 unit (always decode with manifest unit!)

    constexpr uint32_t kS() const noexcept { return kS_c + V * f_bits; }
    constexpr uint32_t tile_steps() const noexcept { return 256u / V; }
};

inline constexpr std::array<Fitq2CodeSpec, kFitq2NumCodeTypes> kFitq2CodeSpecs = {{
    {Fitq2CodeType::FQ0P5,  "fq0p5",  0.50, Fitq2Family::V16Lin,  16, 32,  8, 0, 1, 0,  4,  0,  4,   3,   1.5f, 0.75292885f},
    {Fitq2CodeType::FQ0P75, "fq0p75", 0.75, Fitq2Family::V16Tern, 16, 32, 12, 0, 1, 0,  6,  0,  6,   2,   1.0f, 1.28297448f},
    {Fitq2CodeType::FQ1,    "fq1",    1.00, Fitq2Family::U4V8,     8, 32,  8, 0, 1, 0,  8,  0,  8,  15,   7.5f, 0.20955482f},
    {Fitq2CodeType::FQ1P25, "fq1p25", 1.25, Fitq2Family::Q2,       8, 32, 10, 0, 1, 0, 10,  0, 10,  30,  15.0f, 0.14909799f},
    {Fitq2CodeType::FQ1P5,  "fq1p5",  1.50, Fitq2Family::Q2,       8, 32, 12, 0, 1, 0, 12,  0, 12,  30,  15.0f, 0.15032513f},
    {Fitq2CodeType::FQ1P75, "fq1p75", 1.75, Fitq2Family::Q2,       4, 32,  7, 0, 1, 0, 14,  0, 14,  30,  15.0f, 0.16106264f},
    {Fitq2CodeType::FQ2,    "fq2",    2.00, Fitq2Family::Q3,       4, 32,  8, 0, 1, 0, 16,  0, 16,  45,  22.5f, 0.12524486f},
    {Fitq2CodeType::FQ2P5,  "fq2p5",  2.50, Fitq2Family::Q3,       4, 32, 10, 0, 1, 0, 20,  0, 20,  45,  22.5f, 0.13025466f},
    {Fitq2CodeType::FQ3,    "fq3",    3.00, Fitq2Family::Q2,       4, 32,  8, 1, 1, 8, 16,  8, 24,  38,  19.0f, 0.14904827f},
    {Fitq2CodeType::FQ3P5,  "fq3p5",  3.50, Fitq2Family::Q2,       4, 24,  6, 2, 1, 4, 12, 16, 28,  42,  21.0f, 0.14546478f},
    {Fitq2CodeType::FQ4,    "fq4",    4.00, Fitq2Family::Q3,       4, 32,  8, 2, 1, 4, 16, 16, 32,  57,  28.5f, 0.12019884f},
    {Fitq2CodeType::FQ4P5,  "fq4p5",  4.50, Fitq2Family::Q3,       4, 32, 10, 2, 1, 4, 20, 16, 36,  57,  28.5f, 0.12347699f},
    {Fitq2CodeType::FQ5,    "fq5",    5.00, Fitq2Family::Q3,       4, 32,  8, 3, 4, 7, 16, 24, 40, 229, 114.5f, 0.03301749f},
    {Fitq2CodeType::FQ5P5,  "fq5p5",  5.50, Fitq2Family::Q3,       4, 24,  6, 4, 3, 4, 12, 32, 44, 195,  97.5f, 0.03854005f},
    {Fitq2CodeType::FQ6,    "fq6",    6.00, Fitq2Family::Q4,       4, 32,  8, 4, 3, 4, 16, 32, 48, 240, 120.0f, 0.03549775f},
}};

inline constexpr const Fitq2CodeSpec* fitq2_code_spec(Fitq2CodeType t) noexcept {
    const uint8_t idx = static_cast<uint8_t>(t);
    return (idx < kFitq2NumCodeTypes) ? &kFitq2CodeSpecs[idx] : nullptr;
}

Fitq2CodeType fitq2_parse_code_type(std::string_view name) noexcept;
bool          fitq2_is_legacy_v1_code(std::string_view name) noexcept;

// Words in one ring of `nvals` values (`nvals > 0`, valid for `code` per FORMAT.md §3).
// Returns 0 if `nvals` is invalid for `code`.
uint32_t fitq2_ring_coarse_words(Fitq2CodeType code, uint32_t nvals) noexcept;
uint32_t fitq2_ring_fine_words(Fitq2CodeType code, uint32_t nvals) noexcept;
uint32_t fitq2_ring_words(Fitq2CodeType code, uint32_t nvals) noexcept;

// Words in one `packedrow` row of width `d` (`d % 32 == 0`; `d % 64 == 0` for V=16). Returns 0 if invalid.
uint32_t fitq2_packedrow_stride_words(Fitq2CodeType code, uint32_t d) noexcept;

// ============================================================================
// 2. Normative Reference CPU Decoders & Block-128 A8 Reference (FORMAT.md §2-§4)
// ============================================================================

// Returns true iff `nvals` is valid for `code` and every unused coarse/fine pad bit is zero.
bool fitq2_check_pad_bits(Fitq2CodeType code, const uint32_t* words, uint32_t nvals) noexcept;

// Decodes one ring of `nvals` values (`nvals = 256` for a 16x16 tile) into unsigned `q_out[nvals]`.
void fitq2_decode_ring(Fitq2CodeType code, const uint32_t* words, uint32_t nvals, uint8_t* q_out) noexcept;

inline void fitq2_decode_tile(Fitq2CodeType code, const uint32_t* words, uint8_t q_out[256]) noexcept {
    fitq2_decode_ring(code, words, 256u, q_out);
}

// Exact rotated-basis weight (FORMAT.md §2): `((fp32(q) - centre) * unit) * s_row_f32`.
inline float fitq2_packed_weight_f32(Fitq2CodeType code, uint8_t q, float unit, float s_row_f32) noexcept {
    const Fitq2CodeSpec* sp = fitq2_code_spec(code);
    if (sp == nullptr) return 0.0f;
    return ((static_cast<float>(q) - sp->centre) * unit) * s_row_f32;
}

// Effective block-128 A8 block size for width `K`: `min(a8_block_size, largest_pow2_divisor(K))`.
// If `a8_block_size == 0` (manifest `null` => whole-token A8), returns `K`.
uint32_t fitq2_effective_a8_block(uint32_t K, uint32_t a8_block_size) noexcept;

// Normative Block-128 Dynamic A8 quantization (FORMAT.md §4):
//   `x_f32 [K]` -> `R_in` -> partition into `K / b_a8` blocks of width `b_a8`:
//     amax[j]  = max(max_i |x_rot[j,i]|, 1e-8f)
//     s_inv[j] = 127.0f / amax[j]
//     a_i8     = clamp(rint_ties_to_even(x_rot * s_inv), -127, 127)
//     scale[j] = amax[j] / 127.0f
//     weighted_suma = sum_j scale[j] * float(sum_i a_i8[j,i])
void fitq2_quantize_a8_b128_ref(const float* x_f32,
                                uint32_t K,
                                uint32_t rot_in,
                                const uint32_t* sign_in_bits,
                                uint32_t a8_block_size,
                                int8_t* a_i8_out,
                                float* scale_blk_out,      // [K / b_a8]
                                float* weighted_suma_out) noexcept;

// Normative integer-form GEMM (FORMAT.md §2.2 & §4) for one `input_major` `packed` or `plain8` `[N, K]`
// matrix with FP32 `s_row [N]` over `M` token rows.
void fitq2_matmul_a8_b128_ref(const float* x_f32, // [M, K]
                              uint32_t M,
                              uint32_t N,
                              uint32_t K,
                              FitqStorageKind kind,
                              Fitq2CodeType code,   // ignored for Plain8
                              float unit,           // ignored for Plain8
                              const void* payload,  // input_major [K/16, N/16, W] u32 (Packed) or [N, K] u8 (Plain8)
                              const float* s_row_f32,
                              uint32_t rot_in,
                              const uint32_t* sign_in_bits,
                              uint32_t rot_out,
                              const uint32_t* out_signs_bits,
                              uint32_t a8_block_size,
                              float* y_f32_out); // [M, N]

// ============================================================================
// 3. FITQ 2.0 Sharded Safetensors Container Reader (`fitq_manifest.json` + `*.safetensors`)
// ============================================================================

struct Fitq2PartRef {
    std::string st_name;       // tensor name inside safetensors shard
    uint32_t    shard_idx = 0; // index into `Fitq2Checkpoint::shards()`
    uint64_t    file_offset = 0; // absolute byte offset inside shard file
    uint64_t    nbytes    = 0;
    SafetensorsDType st_dtype = SafetensorsDType::Unknown;
};

struct Fitq2ShardInfo {
    std::string file;        // relative filename (e.g. "model-00001-of-00018.safetensors")
    std::string path;        // full filesystem path
    uint64_t    bytes       = 0;
    uint64_t    data_offset = 0;
    std::string sha256;
    std::string group;       // optional storage group
};

struct Fitq2TensorRecord {
    std::string                        name;
    FitqStorageKind                    kind = FitqStorageKind::Unknown;
    std::string                        kind_raw;
    int32_t                            layer = -1;
    uint32_t                           shard = 0;
    std::string                        role;
    std::vector<uint64_t>              shape;
    std::map<std::string, Fitq2PartRef> parts; // logical part name -> safetensors part span

    // Packed / PackedRow:
    Fitq2CodeType                      code = Fitq2CodeType::Unknown;
    std::string                        code_raw;
    std::string                        effort;
    float                              unit = 0.0f;

    // Packed / Plain8:
    uint32_t                           rot_in  = 1;
    uint32_t                           rot_out = 1;
    std::string                        sign_in;
    bool                               has_sign_in = false;

    // Exact:
    FitqExactDType                     exact_dtype = FitqExactDType::Unknown;
    std::string                        exact_dtype_raw;

    // Signs:
    uint64_t                           signs_n     = 0;
    uint32_t                           signs_block = 1;

    // Expected SHA-256 from `meta.tensor_sha256[name]`:
    std::string                        tensor_sha256;
};

struct Fitq2OpenOptions {
    bool verify_signature      = true;  // verify `meta.signature` over canonical `fitq_manifest.json`
    bool verify_weights_sha256 = true;  // verify normative float-free `meta.weights_sha256`
    bool verify_tensor_sha256  = false; // full payload hash of every tensor across all shards (slow on 50GB)
    bool verify_source_files   = true;  // verify `meta.source_files` sidecars present next to manifest
    bool allow_partial         = false; // refuse `meta.partial != null` unless true
    bool allow_trim            = false; // refuse `meta.trim != null` unless true
};

class Fitq2Checkpoint {
public:
    Fitq2Checkpoint() = default;
    ~Fitq2Checkpoint();

    Fitq2Checkpoint(const Fitq2Checkpoint&) = delete;
    Fitq2Checkpoint& operator=(const Fitq2Checkpoint&) = delete;
    Fitq2Checkpoint(Fitq2Checkpoint&& other) noexcept;
    Fitq2Checkpoint& operator=(Fitq2Checkpoint&& other) noexcept;

    // Opens a FITQ 2.0 directory (containing `fitq_manifest.json`) or a direct path to `fitq_manifest.json`.
    static Status open(const std::string& path, Fitq2Checkpoint* out, const Fitq2OpenOptions& opts = {});

    const std::string& dir() const noexcept { return dir_; }
    const std::string& manifest_path() const noexcept { return manifest_path_; }
    const std::string& snapshot() const noexcept { return snapshot_; }
    const std::string& activation_route() const noexcept { return activation_route_; }
    uint32_t           a8_block_size() const noexcept { return a8_block_size_; } // 0 => whole-token (null)
    const std::string& signature_sha256() const noexcept { return signature_sha256_; }
    const std::string& weights_sha256() const noexcept { return weights_sha256_; }
    const std::string& model_type() const noexcept { return model_type_; }
    const std::string& model_config_sha256() const noexcept { return model_config_sha256_; }
    const std::string& model_config_json() const noexcept { return model_config_json_; }
    bool               is_partial() const noexcept { return is_partial_; }
    bool               is_trimmed() const noexcept { return is_trimmed_; }

    const FitqModelNames&                   names() const noexcept { return names_; }
    const FitqDrafterInfo&                  drafter() const noexcept { return drafter_; }
    const std::vector<Fitq2ShardInfo>&      shards() const noexcept { return shards_; }
    const std::map<std::string, Fitq2TensorRecord>& tensors() const noexcept { return tensors_; }

    const Fitq2TensorRecord* find_tensor(const std::string& name) const noexcept;
    const Fitq2TensorRecord& require_tensor(const std::string& name) const;

    // Raw shard fd (read-only) for zero-mmap `pread` streaming and `POSIX_FADV_DONTNEED`.
    int shard_fd(uint32_t shard_idx) const noexcept;

    // Zero-mmap `pread` of a whole part or byte sub-range into `dst`.
    Status read_part_range(const Fitq2PartRef& part, uint64_t rel_offset, uint64_t nbytes, void* dst) const;
    Status read_part(const Fitq2TensorRecord& rec, const std::string& part_name, void* dst) const;
    Status read_part_bytes(const Fitq2TensorRecord& rec, const std::string& part_name,
                           std::vector<uint8_t>* out) const;

    // Verifies `meta.tensor_sha256` for one tensor (lazy verification) or all tensors.
    Status verify_tensor_digest(const Fitq2TensorRecord& rec) const;
    Status verify_all_tensor_digests() const;

    // High-level conforming CPU decoders (for verification against `vectors_v2/EXPECTED.json`):
    Status read_signs_bits(const std::string& name, std::vector<uint32_t>* out) const;
    Status decode_packed_rotated_f32(const std::string& name, std::vector<float>* out) const;
    Status decode_packed_original_f32(const std::string& name, std::vector<float>* out) const;
    Status decode_plain8_rotated_f32(const std::string& name, std::vector<float>* out) const;
    Status decode_plain8_original_f32(const std::string& name, std::vector<float>* out) const;
    Status decode_int8row_f32(const std::string& name, std::vector<float>* out) const;
    Status decode_packedrow_f32(const std::string& name, std::vector<float>* out) const;

private:
    void close_fds() noexcept;

    std::string                             dir_;
    std::string                             manifest_path_;
    std::string                             snapshot_;
    std::string                             activation_route_;
    uint32_t                                a8_block_size_ = 128u;
    std::string                             signature_sha256_;
    std::string                             weights_sha256_;
    std::string                             model_type_;
    std::string                             model_config_sha256_;
    std::string                             model_config_json_;
    bool                                    is_partial_ = false;
    bool                                    is_trimmed_ = false;
    FitqModelNames                          names_;
    FitqDrafterInfo                         drafter_;
    std::vector<Fitq2ShardInfo>             shards_;
    std::vector<int>                        shard_fds_;
    std::map<std::string, Fitq2TensorRecord> tensors_;
};

// Computes normative float-free v2 `weights_sha256` from a canonical `fitq_manifest.json` string.
Status fitq2_compute_weights_sha256_from_manifest(std::string_view manifest_json, std::string* out_hex);

} // namespace magneto
