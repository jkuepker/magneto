#pragma once

// include/magneto/safetensors.hpp — Frozen pure-C++20 HF safetensors header index + pread streaming
// contract (spec §3.11). Implemented in `core/runtime/formats/`.
//
// File layout (little-endian): `u64 N` | `N` bytes UTF-8 JSON header | data section.
//   header = { "<tensor name>": {"dtype": "BF16", "shape": [..], "data_offsets": [begin, end]}, ...,
//              "__metadata__": {"k": "v", ...} }   (data_offsets are relative to the data section)
//
// Dtype mapping (spec §3.11 item 5): the `.dynamo` v1 `DType` enum (0..13, frozen, consumed by
// `format.hpp`) has no I64, but qwen4 needs I64 for the PLE index tensors. Safetensors therefore uses
// its OWN enum below; header strings map 1:1 and any unknown string is a hard load error
// (`ErrorCode::FormatError`). `DType` is never renumbered or extended for safetensors.
//
// GPU tensors stream `pread -> PinnedPool staging (64 MiB) -> hipMemcpyAsync`; files are never left
// `mmap`-resident. Host-RAM-only data (qwen4 PLE tables) is `pread` into an anonymous host arena.

#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace magneto {

enum class SafetensorsDType : uint8_t {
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
    F8_E4M3 = 13,  // "F8_E4M3" (float8_e4m3fn)
    F8_E5M2 = 14,  // "F8_E5M2"
    Unknown = 255,
};

// Exact header spelling for each dtype ("" for Unknown).
constexpr std::string_view safetensors_dtype_name(SafetensorsDType dt) noexcept {
    switch (dt) {
        case SafetensorsDType::BOOL:    return "BOOL";
        case SafetensorsDType::U8:      return "U8";
        case SafetensorsDType::I8:      return "I8";
        case SafetensorsDType::U16:     return "U16";
        case SafetensorsDType::I16:     return "I16";
        case SafetensorsDType::U32:     return "U32";
        case SafetensorsDType::I32:     return "I32";
        case SafetensorsDType::U64:     return "U64";
        case SafetensorsDType::I64:     return "I64";
        case SafetensorsDType::F16:     return "F16";
        case SafetensorsDType::BF16:    return "BF16";
        case SafetensorsDType::F32:     return "F32";
        case SafetensorsDType::F64:     return "F64";
        case SafetensorsDType::F8_E4M3: return "F8_E4M3";
        case SafetensorsDType::F8_E5M2: return "F8_E5M2";
        case SafetensorsDType::Unknown: return "";
    }
    return "";
}

// Parses a header dtype string. Returns Unknown for anything not listed (caller MUST fail the load).
constexpr SafetensorsDType parse_safetensors_dtype(std::string_view s) noexcept {
    for (uint8_t i = 0; i <= static_cast<uint8_t>(SafetensorsDType::F8_E5M2); ++i) {
        const auto dt = static_cast<SafetensorsDType>(i);
        if (safetensors_dtype_name(dt) == s) return dt;
    }
    return SafetensorsDType::Unknown;
}

// Element size in bytes (0 for Unknown).
constexpr size_t safetensors_dtype_size(SafetensorsDType dt) noexcept {
    switch (dt) {
        case SafetensorsDType::BOOL:
        case SafetensorsDType::U8:
        case SafetensorsDType::I8:
        case SafetensorsDType::F8_E4M3:
        case SafetensorsDType::F8_E5M2: return 1;
        case SafetensorsDType::U16:
        case SafetensorsDType::I16:
        case SafetensorsDType::F16:
        case SafetensorsDType::BF16:    return 2;
        case SafetensorsDType::U32:
        case SafetensorsDType::I32:
        case SafetensorsDType::F32:     return 4;
        case SafetensorsDType::U64:
        case SafetensorsDType::I64:
        case SafetensorsDType::F64:     return 8;
        case SafetensorsDType::Unknown: return 0;
    }
    return 0;
}

// Maps to the `.dynamo` `DType` where an exact equivalent exists. Returns false for
// BOOL / U16 / I16 / I64 / F64 / Unknown (no `.dynamo` equivalent; never extend `DType` for these).
constexpr bool safetensors_to_dtype(SafetensorsDType st, DType* out) noexcept {
    switch (st) {
        case SafetensorsDType::F32:     *out = DType::F32;      return true;
        case SafetensorsDType::BF16:    *out = DType::BF16;     return true;
        case SafetensorsDType::F16:     *out = DType::F16;      return true;
        case SafetensorsDType::U8:      *out = DType::U8;       return true;
        case SafetensorsDType::I8:      *out = DType::I8;       return true;
        case SafetensorsDType::I32:     *out = DType::I32;      return true;
        case SafetensorsDType::U32:     *out = DType::U32;      return true;
        case SafetensorsDType::U64:     *out = DType::U64;      return true;
        case SafetensorsDType::F8_E4M3: *out = DType::FP8_E4M3; return true;
        case SafetensorsDType::F8_E5M2: *out = DType::FP8_E5M2; return true;
        default:                        return false;
    }
}

inline constexpr uint64_t kSafetensorsMaxHeaderBytes = 100ULL << 20; // reject absurd header lengths (100 MiB)

struct SafetensorsTensorInfo {
    std::string           name;
    SafetensorsDType      dtype       = SafetensorsDType::Unknown;
    std::vector<uint64_t> shape;
    uint32_t              file_index  = 0; // Index into `SafetensorsIndex::files()`
    uint64_t              data_begin  = 0; // Relative to the file's data section
    uint64_t              data_end    = 0; // Exclusive, relative to the file's data section
    uint64_t              file_offset = 0; // Absolute byte offset in the shard (8 + N + data_begin)

    uint64_t nbytes() const noexcept { return data_end - data_begin; }
    uint64_t numel() const noexcept {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        return n;
    }
};

struct SafetensorsFileInfo {
    std::string                        path;
    uint64_t                           file_bytes   = 0;
    uint64_t                           header_bytes = 0; // N
    uint64_t                           data_offset  = 0; // 8 + N
    uint32_t                           num_tensors  = 0;
    std::map<std::string, std::string> metadata;         // "__metadata__" (string -> string)
};

// Name -> (shard, offset, dtype, shape) index over one file or a whole checkpoint directory.
// Validation on load (hard errors): header length bounds, JSON well-formed, known dtype strings,
// `data_offsets` in-bounds / non-overlapping / `end - begin == numel * dtype_size`, duplicate names
// across shards, and (directory mode) agreement with `model.safetensors.index.json` `weight_map`.
class SafetensorsIndex {
public:
    SafetensorsIndex() = default;
    ~SafetensorsIndex();

    SafetensorsIndex(const SafetensorsIndex&) = delete;
    SafetensorsIndex& operator=(const SafetensorsIndex&) = delete;
    SafetensorsIndex(SafetensorsIndex&& other) noexcept;
    SafetensorsIndex& operator=(SafetensorsIndex&& other) noexcept;

    // Indexes one `*.safetensors` file (keeps one read-only fd open for `pread`).
    static Status load_file_header(const std::string& path, SafetensorsIndex* out);

    // Indexes a checkpoint directory: uses `model.safetensors.index.json` when present, else every
    // `*.safetensors` file in lexicographic order.
    static Status load_directory_index(const std::string& dir, SafetensorsIndex* out);

    const SafetensorsTensorInfo* find(std::string_view name) const noexcept;

    // Zero-mmap `pread` of `bytes` bytes starting `offset_in_tensor` into the tensor, into host `dst`
    // (pinned staging or host arena). Retries short reads; fails on EOF / range overflow.
    Status pread_tensor(const SafetensorsTensorInfo& info,
                        void* dst,
                        uint64_t bytes,
                        uint64_t offset_in_tensor = 0) const;

    // Streams one tensor (or byte sub-range) into VRAM: `pread` -> `staging` (double-buffered halves)
    // -> `upload_async` on `stream`. `staging` must come from `PinnedPool`. Synchronizes before return.
    // Staging-reuse events are created via `stream.create_event()`, i.e. on `stream.device_id()`, so
    // streaming to GPU 1 never records GPU 0 events on a GPU 1 stream (independent of the caller's
    // current HIP device).
    Status stream_tensor_to_device(const SafetensorsTensorInfo& info,
                                   HipStream& stream,
                                   const PinnedView& staging,
                                   const DeviceView& dst,
                                   uint64_t offset_in_tensor = 0,
                                   uint64_t bytes = UINT64_MAX) const;

    // 2D column-window streaming for TP column sharding of a row-major `shape == [Rows, Cols]` tensor
    // (e.g. qwen4 TP=2 `o_proj [2048, 4096] -> [2048, 2048]`, `out_proj`, `down_proj`, FP8
    // `weight_scale_inv`). Uploads the packed `[row_count, col_count]` window
    //   dst[r * col_count + c] = tensor[row_begin + r, col_begin + c]
    // (dst is `row_count * col_count * elem_bytes` dense bytes). `elem_bytes` must equal the tensor's
    // dtype size (explicit so callers state the layout they expect). Zero mmap: rows are `pread` into
    // pinned `staging` (either whole contiguous row blocks compacted in place, or per-row window reads
    // for wide rows), double-buffered in two halves bounded by `staging.size`, then `upload_async`.
    // A full-width window degenerates to one contiguous `stream_tensor_to_device`. Range checks are
    // overflow-safe; `row_count == 0 || col_count == 0` is a no-op. Synchronizes `stream` before return.
    Status stream_tensor_2d_cols_to_device(const SafetensorsTensorInfo& info,
                                           HipStream& stream,
                                           const PinnedView& staging,
                                           const DeviceView& dst,
                                           uint64_t row_begin,
                                           uint64_t row_count,
                                           uint64_t col_begin,
                                           uint64_t col_count,
                                           uint64_t elem_bytes) const;

    const std::vector<SafetensorsTensorInfo>& tensors() const noexcept { return tensors_; }
    const std::vector<SafetensorsFileInfo>&   files() const noexcept { return files_; }
    size_t                                    size() const noexcept { return tensors_.size(); }
    uint64_t                                  total_tensor_bytes() const noexcept {
        uint64_t n = 0;
        for (const auto& t : tensors_) n += t.nbytes();
        return n;
    }

private:
    std::vector<SafetensorsFileInfo>             files_;
    std::vector<int>                             fds_;      // One read-only fd per file (-1 if closed)
    std::vector<SafetensorsTensorInfo>           tensors_;  // Sorted by (file_index, data_begin)
    std::map<std::string, uint32_t, std::less<>> by_name_;  // name -> index into tensors_
};

} // namespace magneto
