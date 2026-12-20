#pragma once

// include/magneto/fitq.hpp — Pure C++20 FITQ (Fewest-Instruction Trellis Quantization) v1 Specification,
// Conforming Container Reader, Reference Decoders, and Discrete-VRAM Streaming Uploader.
//
// ZERO `<hip/hip_runtime.h>` leakage: safe to include from any pure C++20 host TU.
// Keeps `.dynamo` v1 (`include/magneto/format.hpp`) 100% byte-identical and untouched.
//
// Conforms to FITQ Specification v1.0 (`FORMAT.md`):
//   - Container: 16 B prefix ("FITQ", ver=1, u64 H) + 64 B-aligned canonical JSON header + 64 B-aligned parts.
//   - Integrity: SHA-256 `tensor_sha256`, `weights_sha256`, `signature`, and `source_files` verification.
//   - Code types (7): `t2`, `t2p5`, `t3` (SyAv) and `t3p5`, `t4`, `t5`, `t6` (split-trellis Q2/Q3).
//   - Storage kinds (6): `packed`, `plain8`, `int8row`, `packedrow`, `exact`, `signs`.
//   - Rotations: Sylvester Hadamard blocks `rot_in` in [1..4096], `rot_out` in [1..128] (powers of two).

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include "armature/format.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace magneto {

// ============================================================================
// 1. FITQ v1 Code Types & Storage Kinds
// ============================================================================

enum class FitqCodeType : uint8_t {
    T2      = 0, // 2.0 bpw (SyAv, L=32, kS=8,  W=16)
    T2P5    = 1, // 2.5 bpw (SyAv, L=32, kS=10, W=20)
    T3      = 2, // 3.0 bpw (SyAv, L=32, kS=12, W=24)
    T3P5    = 3, // 3.5 bpw (split Q2, L=24, kS=6+8,  W=12+16=28)
    T4      = 4, // 4.0 bpw (split Q3, L=32, kS=8+8,  W=16+16=32)
    T5      = 5, // 5.0 bpw (split Q3, L=32, kS=8+12, W=16+24=40)
    T6      = 6, // 6.0 bpw (split Q3, L=32, kS=8+16, W=16+32=48)
    Unknown = 255,
};

inline constexpr uint32_t kFitqNumCodeTypes = 7u;

enum class FitqStorageKind : uint8_t {
    Packed    = 0,
    Plain8    = 1,
    Int8Row   = 2,
    PackedRow = 3,
    Exact     = 4,
    Signs     = 5,
    Unknown   = 255,
};

enum class FitqExactDType : uint8_t {
    BOOL    = 0,
    U8      = 1,
    I8      = 2,
    U16     = 3,
    I16     = 4,
    U32     = 5,
    I32     = 6,
    U64     = 7,
    I64     = 8,
    F16     = 9,
    BF16    = 10,
    F32     = 11,
    F64     = 12,
    F8_E4M3 = 13,
    F8_E5M2 = 14,
    Unknown = 255,
};

struct FitqCodeSpec {
    FitqCodeType type;
    const char*  name;
    double       bits;
    uint32_t     V;         // always 4
    uint32_t     L;         // 32 (or 24 for t3p5)
    uint32_t     kS;        // bits per 4-value step
    uint32_t     W;         // u32 words per 256-value (16x16) tile
    int32_t      centre256; // centre = centre256 / 256.0
    uint32_t     kS_c;      // coarse bits/step (0 for monolithic)
    uint32_t     f_bits;    // fine bits/weight (0 for monolithic; 2/3/4 for split)
    bool         is_q2;     // true for t3p5, false otherwise
    uint32_t     sc;        // coarse multiplier (0 for monolithic)
    uint32_t     delta;     // fine multiplier (0 for monolithic)
    uint32_t     W_c;       // coarse u32 words per 16x16 tile (W for monolithic)
    uint32_t     W_f;       // fine u32 words per 16x16 tile (0 for monolithic)

    constexpr double centre() const noexcept { return static_cast<double>(centre256) / 256.0; }
    constexpr bool   is_split() const noexcept { return f_bits > 0u; }
};

// The trellis code table (container constants + split-trellis geometry) is owned by `armature::format`
// (`armature::format::kFitqCodeSpecs`, FORMAT.md §6.6); magneto only adds the nominal bits-per-weight and
// its own (0-based) `FitqCodeType` ordering on top of it.
namespace detail {
constexpr FitqCodeSpec fitq_spec_from_armature(FitqCodeType type,
                                               double bits,
                                               const armature::format::FitqCodeSpec& s) noexcept {
    return FitqCodeSpec{type, s.name, bits, s.V, s.L, s.kS, s.W, s.centre256,
                        s.kS_c, s.f_bits, s.is_q2, s.sc, s.delta, s.W_c, s.W_f};
}
} // namespace detail

inline constexpr std::array<FitqCodeSpec, kFitqNumCodeTypes> kFitqCodeSpecs = {{
    detail::fitq_spec_from_armature(FitqCodeType::T2,   2.0, armature::format::kFitqCodeSpecs[0]),
    detail::fitq_spec_from_armature(FitqCodeType::T2P5, 2.5, armature::format::kFitqCodeSpecs[1]),
    detail::fitq_spec_from_armature(FitqCodeType::T3,   3.0, armature::format::kFitqCodeSpecs[2]),
    detail::fitq_spec_from_armature(FitqCodeType::T3P5, 3.5, armature::format::kFitqCodeSpecs[3]),
    detail::fitq_spec_from_armature(FitqCodeType::T4,   4.0, armature::format::kFitqCodeSpecs[4]),
    detail::fitq_spec_from_armature(FitqCodeType::T5,   5.0, armature::format::kFitqCodeSpecs[5]),
    detail::fitq_spec_from_armature(FitqCodeType::T6,   6.0, armature::format::kFitqCodeSpecs[6]),
}};

static_assert(static_cast<uint32_t>(armature::format::FitqCode::T6) - 1u == static_cast<uint32_t>(FitqCodeType::T6),
              "magneto FitqCodeType ordering must mirror armature::format::FitqCode (T2..T6 = 0..6)");

inline constexpr const FitqCodeSpec* fitq_code_spec(FitqCodeType t) noexcept {
    const uint8_t idx = static_cast<uint8_t>(t);
    return (idx < kFitqNumCodeTypes) ? &kFitqCodeSpecs[idx] : nullptr;
}

FitqCodeType    fitq_parse_code_type(std::string_view name) noexcept;
FitqStorageKind fitq_parse_storage_kind(std::string_view kind) noexcept;
FitqExactDType  fitq_parse_exact_dtype(std::string_view dtype) noexcept;
size_t          fitq_exact_dtype_size(FitqExactDType dt) noexcept;

// Words in one ring of `nvals = 32 * m` values (full 256-value tile or packedrow tail).
uint32_t fitq_ring_words(FitqCodeType code, uint32_t nvals) noexcept;
// Words in one `packedrow` row of width `d` (`d % 32 == 0`).
uint32_t fitq_packedrow_stride_words(FitqCodeType code, uint32_t d) noexcept;

// ============================================================================
// 2. Normative Reference CPU Decoders, Hadamard Rotations & SHA-256
// ============================================================================

// Returns true iff `nvals > 0 && (nvals % 32 == 0)` and all unused pad bits are zero (§5.6, §6.3).
bool fitq_check_pad_bits(FitqCodeType code, const uint32_t* words, uint32_t nvals) noexcept;

// Decodes one ring of `nvals = 32 * m` values (`nvals = 256` for a 16x16 tile) into `q_out[nvals]`.
void fitq_decode_ring(FitqCodeType code, const uint32_t* words, uint32_t nvals, uint8_t* q_out) noexcept;

inline void fitq_decode_tile(FitqCodeType code, const uint32_t* words, uint8_t q_out[256]) noexcept {
    fitq_decode_ring(code, words, 256u, q_out);
}

// Exact IEEE-754 fp16 bits -> fp32 (matches FORMAT.md §6.6, including subnormals, inf, NaN).
float fitq_f16_to_f32(uint16_t h) noexcept;

// Exact rotated-basis weight (§6.7): `((float)q - (float)(c256/256.0)) * unit * f16_to_f32(s_row)`.
float fitq_packed_weight(FitqCodeType code, uint8_t q, float unit, uint16_t s_row) noexcept;

// In-place orthonormal Sylvester Hadamard transform of block size `b` (power of 2) on `n` elements (`n % b == 0`).
void fitq_hadamard_f64(double* data, size_t n, uint32_t block) noexcept;
void fitq_hadamard_f32(float* data, size_t n, uint32_t block) noexcept;

// Apply FITQ input rotation `R_in(x) = had_b(sigma * x)` or inverse `R_out^{-1}(y) = sigma * had_b(y)`.
// `sign_bits` uses §5.5 packing: bit `(i & 31)` of `sign_bits[i >> 5]` == 1 means multiply by -1.
void fitq_apply_rot_in_f32(const float* in, float* out, size_t n, uint32_t block, const uint32_t* sign_bits) noexcept;
void fitq_apply_rot_out_inv_f32(const float* in, float* out, size_t n, uint32_t block, const uint32_t* sign_bits) noexcept;

// Reference A8 quantization (§9.2): `x [K]` -> `R_in` -> per-token `amax`, `a_i8 [K]`, `sum_a`.
void fitq_quantize_a8_ref(const float* x_f32,
                          size_t K,
                          uint32_t rot_in,
                          const uint32_t* sign_in_bits,
                          int8_t* a_i8_out,
                          float* amax_out,
                          int32_t* sum_a_out) noexcept;

// Reference integer-form GEMM (§9.3) for one `packed` or `plain8` matrix `[N, K]` over `M` rows.
void fitq_matmul_a8_ref(const float* x_f32, // [M, K]
                        uint32_t M,
                        uint32_t N,
                        uint32_t K,
                        FitqStorageKind kind,
                        FitqCodeType code,  // ignored for Plain8
                        float unit,         // ignored for Plain8
                        const void* payload,// streams u32 (Packed) or u8 (Plain8)
                        const uint16_t* s_row_f16,
                        uint32_t rot_in,
                        const uint32_t* sign_in_bits,
                        uint32_t rot_out,
                        const uint32_t* out_signs_bits,
                        float* y_f32_out);  // [M, N]

// Pure C++20 SHA-256 helper (lowercase 64-char hex).
std::string fitq_sha256_hex(const void* data, size_t nbytes);

// ============================================================================
// 3. FITQ v1 Container Metadata & File Reader
// ============================================================================

struct FitqPartSpan {
    uint64_t offset = 0; // relative to payload start (16 + H)
    uint64_t nbytes = 0;
};

struct FitqTensorRecord {
    std::string                    name;
    FitqStorageKind                kind           = FitqStorageKind::Unknown;
    std::string                    kind_raw;
    int32_t                        layer          = -1;
    std::string                    role;
    std::vector<uint64_t>          shape;
    std::map<std::string, FitqPartSpan> parts; // sorted in code-point order

    // Kind-specific metadata:
    FitqCodeType                   code           = FitqCodeType::Unknown;
    std::string                    code_raw;
    std::string                    effort;
    float                          unit           = 0.0f;
    double                         centre         = 0.0;
    uint32_t                       L              = 0;
    uint32_t                       kS             = 0;
    uint32_t                       V              = 0;
    uint32_t                       rot_in         = 1;
    uint32_t                       rot_out        = 1;
    std::string                    sign_in;       // empty iff null
    bool                           has_sign_in    = false;

    // `exact` metadata:
    FitqExactDType                 exact_dtype    = FitqExactDType::Unknown;
    std::string                    exact_dtype_raw;

    // `signs` metadata:
    uint64_t                       signs_n        = 0;
    uint32_t                       signs_block    = 1;

    // Unknown record tracking (§11.1):
    bool                           is_unknown     = false;
    std::string                    unknown_reason;
};

struct FitqModelNames {
    std::string layers;
    std::string experts;
    std::string embedding;
    std::string head;
};

struct FitqDrafterInfo {
    bool        present = false;
    std::string target_model_type;
    std::string target_config_sha256;
    std::string target_weights_sha256; // optional (empty = generic base-model drafter)
    std::string linear_kind;
};

struct FitqOpenOptions {
    bool verify_payload_sha256 = true;  // check every tensor_sha256 + zero gaps
    bool verify_source_files   = true;  // verify meta.source_files when present
    bool allow_partial         = false; // must be true to open meta.partial != null test files
    bool enforce_engine_blocks = false; // if true, refuse rot_in > 4096 or rot_out > 128
};

struct FitqSkippedRecord {
    std::string name;
    std::string reason;
};

class FitqFile {
public:
    FitqFile() = default;
    ~FitqFile();

    FitqFile(const FitqFile&) = delete;
    FitqFile& operator=(const FitqFile&) = delete;
    FitqFile(FitqFile&& other) noexcept;
    FitqFile& operator=(FitqFile&& other) noexcept;

    // Opens a `.fitq` file or a model folder containing exactly one `*.fitq` file.
    // Throws `std::runtime_error` on any §11.1 violation.
    static FitqFile open(const std::string& path, const FitqOpenOptions& opts = {});

    const std::string& file_path() const noexcept { return file_path_; }
    uint64_t           file_bytes() const noexcept { return file_bytes_; }
    uint64_t           header_bytes() const noexcept { return header_bytes_; }
    uint64_t           payload_offset() const noexcept { return 16ULL + header_bytes_; }

    const std::string& snapshot() const noexcept { return snapshot_; }
    const std::string& activation_route() const noexcept { return activation_route_; }
    const std::string& signature_sha256() const noexcept { return signature_sha256_; }
    const std::string& weights_sha256() const noexcept { return weights_sha256_; }
    const std::string& model_type() const noexcept { return model_type_; }
    const std::string& model_config_sha256() const noexcept { return model_config_sha256_; }
    bool               is_partial() const noexcept { return is_partial_; }

    const FitqModelNames&  names() const noexcept { return names_; }
    const FitqDrafterInfo& drafter() const noexcept { return drafter_; }

    const std::map<std::string, FitqTensorRecord>& tensors() const noexcept { return tensors_; }
    const std::vector<FitqSkippedRecord>&          skipped_records() const noexcept { return skipped_; }

    // Lookup tensor record; throws if missing or if `require_known && rec.is_unknown`.
    const FitqTensorRecord& require_tensor(const std::string& name, bool require_known = true) const;
    const FitqTensorRecord* find_tensor(const std::string& name) const noexcept;

    // §4.2.4 drafter pair verification against a target `.fitq` file. Throws on mismatch.
    void verify_drafter_for_target(const FitqFile& target) const;

    // Zero-mmap `pread` of one part into `dst` (must be at least `span.nbytes` bytes).
    void read_part(const FitqTensorRecord& rec, const std::string& part_name, void* dst) const;
    std::vector<uint8_t> read_part_bytes(const FitqTensorRecord& rec, const std::string& part_name) const;

    // High-level conforming CPU decoders (used for verification against EXPECTED.json & G0 tests):
    std::vector<uint32_t> read_signs_bits(const std::string& name) const;
    std::vector<float>    decode_packed_rotated_f32(const std::string& name) const;
    std::vector<float>    decode_packed_original_f32(const std::string& name) const;
    std::vector<float>    decode_plain8_rotated_f32(const std::string& name) const;
    std::vector<float>    decode_plain8_original_f32(const std::string& name) const;
    std::vector<float>    decode_int8row_f32(const std::string& name) const;
    std::vector<float>    decode_packedrow_f32(const std::string& name) const;

private:
    int                                     fd_            = -1;
    std::string                             file_path_;
    uint64_t                                file_bytes_    = 0;
    uint64_t                                header_bytes_  = 0;
    std::string                             snapshot_;
    std::string                             activation_route_;
    std::string                             signature_sha256_;
    std::string                             weights_sha256_;
    std::string                             model_type_;
    std::string                             model_config_sha256_;
    bool                                    is_partial_    = false;
    FitqModelNames                          names_;
    FitqDrafterInfo                         drafter_;
    std::map<std::string, FitqTensorRecord> tensors_;
    std::vector<FitqSkippedRecord>          skipped_;
};

// ============================================================================
// 4. Discrete-VRAM Tensor Holder & Streaming Uploader (`pread -> PinnedPool`)
// ============================================================================

struct FitqTensorVram {
    std::string     name;
    FitqStorageKind kind     = FitqStorageKind::Unknown;
    FitqCodeType    code     = FitqCodeType::Unknown;
    uint32_t        rows     = 0; // N (or R for lookup tables)
    uint32_t        cols     = 0; // K (or d for lookup tables)
    float           unit     = 1.0f;
    uint32_t        rot_in   = 1;
    uint32_t        rot_out  = 1;

    DeviceBuffer    data;      // `streams` u32 (Packed/PackedRow), `u8` (Plain8/Int8Row), or `data` (Exact)
    DeviceBuffer    s_row;     // `s_row` or `scale` fp16 [rows]
    DeviceBuffer    sign_in;   // optional `sign_in` u32 bits [ceil(cols/32)]
    DeviceBuffer    out_signs; // optional `out_signs` u32 bits [ceil(rows/32)]

    size_t vram_bytes() const noexcept {
        return data.size() + s_row.size() + sign_in.size() + out_signs.size();
    }
};

// Streams one tensor (and its referenced `sign_in` record if `rot_in > 1`) from `FitqFile` into
// discrete R9700 VRAM using `pread -> PinnedPool -> hipMemcpyAsync` (zero `mmap` residency).
FitqTensorVram upload_fitq_tensor_to_vram(const FitqFile& file,
                                          const std::string& tensor_name,
                                          HipDevice& dev,
                                          PinnedPool& pinned_pool);

// Runs the standalone R9700 (`gfx1201`) FITQ GPU microbenchmark suite across all 7 code types + `plain8`
// (Dense SIMT `sudot4`, Dense INT8 WMMA `v_wmma_i32_16x16x16_iu8`, and Inkling-2-Mini 48-visit MoE
// decode & prefill projections). Returns 0 on success.
int run_fitq_gpu_benchmark(int32_t device_id = 0);

} // namespace magneto
