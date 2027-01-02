// models/inkling2/src/weights_fitq.cpp — Streaming Discrete-VRAM Native FITQ v1.0 Weight Loader
//
// Streams Morrowmake / FITQ v1.0 `Inkling-2-Mini` checkpoints (`.fitq` file or folder)
// directly into 256 B-aligned ~2 GiB VRAM slabs via POSIX `pread` -> reusable 64 MiB
// `PinnedBuffer` -> `transfer_stream().upload_async` (ZERO `mmap` residency in host RAM!).
//
// Handles all exact architectural transforms on load:
//   - `embed.weight` (`int8row [201024, 2304]`): streamed row-chunk decode -> BF16 `[200058, 2304]`
//   - `unembed.weight` (`plain8 [201024, 2304]`, `rot_out=1`): exact trim -> `[200058, 2304]`
//   - `attn_queries`, `mlp_queries`, `output_query`, `middle_cycle_cross_pass_*`: F32 * `D^(-0.5)`
//   - `rel_logits_proj.proj` (`[16, 1024]`): transposed -> `[1024, 16]` BF16 `rel_proj_t`
//   - SWA `{k,v}_sconv.weight` & all `{attn,mlp}_sconv.weight` (`[C, 1, 4]`): lag-major `[4, C]`
//   - Full `{k,v}_sconv.static_w` (`[4, 1024]`): verbatim lag-major; `{k,v}_sconv.weight_proj` -> `[64, 2304]`
//   - Core `controllers.*`: exact BF16 aliased directly to `ctrl_bf16` (`has_ctrl_bf16_ = true`)
//   - Attention `plain8` projections: stacked `[8576, 2304]` (`q|gate|k|v|r`) on prelude/coda SWA
//     layers sharing one `sign_in`, and `[3456, 2304]` (`gate|r`) + separate `q/k/v` on core/full layers
//   - Routed MoE experts (128/layer): heterogeneous per-expert `FitqCodeType` (`t2..t6`) packed into
//     one contiguous VRAM slab per `(layer, w13/w2)` with `FitqExpertDesc[128]` + WMMA code buckets.

#include "weights_vram.hpp"

#include "fitq_launchers.hpp"
#include "inkling2/constants.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace magneto {
using namespace magneto::inkling2;

namespace {

inline constexpr uint64_t kFitqTargetSlabBytes = 2ULL << 30; // ~2 GiB per VRAM slab
inline constexpr uint64_t kFitqMinStagingBytes = 64ULL << 10;

inline uint64_t align_up_u64(uint64_t v, uint64_t align) noexcept {
    return (v + align - 1ULL) & ~(align - 1ULL);
}

inline uint16_t f2bf_rne_host(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

bool read_exact_pread_fitq(int fd, void* dst, size_t len, uint64_t offset) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

bool hex_to_bytes32(const std::string& hex, uint8_t out[32]) noexcept {
    std::memset(out, 0, 32);
    if (hex.size() < 64) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (int i = 0; i < 32; ++i) {
        const int hi = nib(hex[static_cast<size_t>(i * 2)]);
        const int lo = nib(hex[static_cast<size_t>(i * 2 + 1)]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

struct ScopedFdLocal {
    int fd = -1;
    explicit ScopedFdLocal(int f) noexcept : fd(f) {}
    ~ScopedFdLocal() noexcept {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
    ScopedFdLocal(const ScopedFdLocal&) = delete;
    ScopedFdLocal& operator=(const ScopedFdLocal&) = delete;
};

// Lightweight 256 B-aligned ~2 GiB VRAM slab allocator for FITQ upload planning & binding.
class FitqVramAllocator {
public:
    struct Handle {
        size_t   slab_idx = 0;
        uint64_t offset   = 0;
        uint64_t size     = 0;
    };

    Handle reserve(uint64_t nbytes) {
        if (nbytes == 0ULL) return Handle{};
        const uint64_t aligned = align_up_u64(nbytes, kDeviceArenaAlign);
        if (cur_cursor_ > 0ULL && (cur_cursor_ + aligned) > kFitqTargetSlabBytes) {
            slab_sizes_.push_back(cur_cursor_);
            cur_cursor_ = 0ULL;
        }
        Handle h{slab_sizes_.size(), cur_cursor_, nbytes};
        cur_cursor_ += aligned;
        return h;
    }

    Status allocate(HipDevice& device, std::vector<DeviceBuffer>* slabs, uint64_t* total_bytes) {
        if (cur_cursor_ > 0ULL) {
            slab_sizes_.push_back(cur_cursor_);
            cur_cursor_ = 0ULL;
        }
        slabs->clear();
        slabs->resize(slab_sizes_.size());
        uint64_t sum = 0ULL;
        for (size_t i = 0; i < slab_sizes_.size(); ++i) {
            Status st = device.alloc_device(slab_sizes_[i], &(*slabs)[i]);
            if (!st.ok()) return st;
            sum += slab_sizes_[i];
        }
        *total_bytes = sum;
        return Status::Ok();
    }

    static DeviceView resolve(const std::vector<DeviceBuffer>& slabs, const Handle& h) noexcept {
        if (h.size == 0ULL || h.slab_idx >= slabs.size()) return DeviceView{};
        return slabs[h.slab_idx].view(h.offset, h.size);
    }

private:
    std::vector<uint64_t> slab_sizes_;
    uint64_t              cur_cursor_ = 0ULL;
};

// Upload helper streaming host memory or file spans through ONE reusable PinnedBuffer.
class FitqUploader {
public:
    FitqUploader(int fd, uint64_t payload_base, HipStream& xfer, PinnedBuffer& staging)
        : fd_(fd), payload_base_(payload_base), xfer_(xfer), staging_(staging) {}

    Status upload_host(const void* src, uint64_t nbytes, const DeviceView& dst) {
        if (nbytes == 0ULL) return Status::Ok();
        if (!dst.valid() || dst.size < nbytes) {
            return Status::Err(ErrorCode::InvalidArgument, "FitqUploader::upload_host: dst out of bounds");
        }
        const auto* bytes = static_cast<const uint8_t*>(src);
        const uint64_t cap = staging_.size();
        uint64_t done = 0ULL;
        while (done < nbytes) {
            const uint64_t chunk = std::min<uint64_t>(cap, nbytes - done);
            std::memcpy(staging_.host_ptr(), bytes + done, static_cast<size_t>(chunk));
            Status st = xfer_.upload_async(staging_.view(0, chunk), dst.slice(done, chunk), chunk);
            if (!st.ok()) return st;
            st = xfer_.synchronize();
            if (!st.ok()) return st;
            done += chunk;
        }
        return Status::Ok();
    }

    Status upload_file_span(uint64_t part_rel_offset, uint64_t nbytes, const DeviceView& dst) {
        if (nbytes == 0ULL) return Status::Ok();
        if (!dst.valid() || dst.size < nbytes) {
            return Status::Err(ErrorCode::InvalidArgument, "FitqUploader::upload_file_span: dst out of bounds");
        }
        const uint64_t cap = staging_.size();
        uint64_t done = 0ULL;
        while (done < nbytes) {
            const uint64_t chunk = std::min<uint64_t>(cap, nbytes - done);
            if (!read_exact_pread_fitq(fd_, staging_.host_ptr(), static_cast<size_t>(chunk),
                                       payload_base_ + part_rel_offset + done)) {
                return Status::Err(ErrorCode::IoError, "FitqUploader::upload_file_span: pread failed");
            }
            Status st = xfer_.upload_async(staging_.view(0, chunk), dst.slice(done, chunk), chunk);
            if (!st.ok()) return st;
            st = xfer_.synchronize();
            if (!st.ok()) return st;
            done += chunk;
        }
        return Status::Ok();
    }

    int           fd() const noexcept { return fd_; }
    uint64_t      payload_base() const noexcept { return payload_base_; }
    HipStream&    stream() noexcept { return xfer_; }
    PinnedBuffer& staging() noexcept { return staging_; }

private:
    int           fd_;
    uint64_t      payload_base_;
    HipStream&    xfer_;
    PinnedBuffer& staging_;
};

// Reverses last axis and transposes `[C, 1, 4]` (or `[C, 4]`) BF16 -> lag-major `[4, C]` BF16.
std::vector<uint16_t> pack_sconv_lag_major_host(const std::vector<uint8_t>& raw, uint32_t C) {
    std::vector<uint16_t> out(static_cast<size_t>(4u) * C, 0u);
    const auto* in = reinterpret_cast<const uint16_t*>(raw.data());
    for (uint32_t c = 0u; c < C; ++c) {
        for (uint32_t lag = 0u; lag < 4u; ++lag) {
            out[static_cast<size_t>(lag) * C + c] = in[static_cast<size_t>(c) * 4u + (3u - lag)];
        }
    }
    return out;
}

// Transposes `[16, 1024]` BF16 -> `[1024, 16]` BF16.
std::vector<uint16_t> transpose_rel_proj_host(const std::vector<uint8_t>& raw) {
    std::vector<uint16_t> out(static_cast<size_t>(1024u) * 16u, 0u);
    const auto* in = reinterpret_cast<const uint16_t*>(raw.data());
    for (uint32_t r = 0u; r < 16u; ++r) {
        for (uint32_t c = 0u; c < 1024u; ++c) {
            out[static_cast<size_t>(c) * 16u + r] = in[static_cast<size_t>(r) * 1024u + c];
        }
    }
    return out;
}

std::vector<float> scale_f32_host(const std::vector<uint8_t>& raw, float factor) {
    const size_t n = raw.size() / sizeof(float);
    std::vector<float> out(n);
    std::memcpy(out.data(), raw.data(), n * sizeof(float));
    for (float& v : out) v *= factor;
    return out;
}

uint64_t dense_payload_bytes(const FitqTensorRecord& rec) {
    if (rec.kind == FitqStorageKind::Plain8) {
        auto it = rec.parts.find("u8");
        if (it == rec.parts.end()) throw std::runtime_error("FITQ plain8 missing u8 part: " + rec.name);
        return it->second.nbytes;
    }
    if (rec.kind == FitqStorageKind::Packed) {
        auto it = rec.parts.find("streams");
        if (it == rec.parts.end()) throw std::runtime_error("FITQ packed missing streams part: " + rec.name);
        return it->second.nbytes;
    }
    throw std::runtime_error("FITQ dense weight expected plain8 or packed: " + rec.name);
}

const FitqPartSpan& require_part(const FitqTensorRecord& rec, const char* pname) {
    auto it = rec.parts.find(pname);
    if (it == rec.parts.end()) {
        throw std::runtime_error("FITQ tensor '" + rec.name + "' missing part '" + pname + "'");
    }
    return it->second;
}

const FitqPartSpan& require_signs_part(const FitqFile& ff, const std::string& sign_name, uint32_t cols) {
    const FitqTensorRecord& sr = ff.require_tensor(sign_name, true);
    if (sr.kind != FitqStorageKind::Signs || sr.parts.empty()) {
        throw std::runtime_error("FITQ sign_in record invalid: " + sign_name);
    }
    const uint64_t si_words = (static_cast<uint64_t>(cols) + 31ULL) / 32ULL;
    const auto&    sip      = sr.parts.begin()->second;
    if (sr.signs_n != cols || sip.nbytes != si_words * sizeof(uint32_t)) {
        throw std::runtime_error("FITQ sign_in '" + sign_name + "': unexpected size (n=" +
                                 std::to_string(sr.signs_n) + ", nbytes=" + std::to_string(sip.nbytes) +
                                 ", expected cols=" + std::to_string(cols) + ")");
    }
    return sip;
}

bool can_stack_dense(const std::vector<const FitqTensorRecord*>& recs) noexcept {
    if (recs.empty()) return false;
    const FitqTensorRecord* r0 = recs[0];
    if (r0->kind != FitqStorageKind::Plain8) return false;
    if (r0->shape.size() != 2) return false;
    for (const FitqTensorRecord* r : recs) {
        if (!r || r->kind != FitqStorageKind::Plain8 || r->shape.size() != 2) return false;
        if (r->shape[1] != r0->shape[1]) return false;
        if (r->rot_in != r0->rot_in || r->rot_out != r0->rot_out) return false;
        if (r->has_sign_in != r0->has_sign_in || r->sign_in != r0->sign_in) return false;
        if (r->rot_out > 1u && (r->shape[0] % r->rot_out) != 0u) return false;
        if (r->rot_out > 1u && (r->shape[0] % 32u) != 0u) return false;
    }
    return true;
}

struct DensePlan {
    FitqVramAllocator::Handle payload;
    FitqVramAllocator::Handle s_row;
    FitqVramAllocator::Handle sign_in;
    FitqVramAllocator::Handle out_signs;
    std::vector<const FitqTensorRecord*> sources; // 1 for single matrix, >1 for row-stacked Plain8
    uint32_t row_start = 0;
    uint32_t rows      = 0;
    uint32_t cols      = 0;
    uint32_t rot_in    = 1;
    uint32_t rot_out   = 1;
    float    unit      = 1.0f;
    FitqStorageKind kind = FitqStorageKind::Plain8;
    FitqCodeType    code = FitqCodeType::T3;
};

struct MoePlan {
    FitqVramAllocator::Handle slab;
    FitqVramAllocator::Handle descs;
    FitqVramAllocator::Handle s_row;
    FitqVramAllocator::Handle out_signs;
    FitqVramAllocator::Handle sign_in;
    FitqVramAllocator::Handle bucket_eids[kFitqNumCodeTypes];

    std::vector<const FitqTensorRecord*> experts; // 128 records
    std::vector<kernels::FitqExpertDesc> host_descs;
    std::vector<int32_t>                 host_buckets[kFitqNumCodeTypes];
    uint32_t rows_per_expert = 0;
    uint32_t cols_per_expert = 0;
    uint32_t rot_in          = 1;
    uint32_t rot_out         = 1;
    uint32_t code_mask       = 0;
    bool     shared_sign_in  = false;
};

DensePlan plan_dense_single(FitqVramAllocator& alloc,
                            const FitqFile& ff,
                            const FitqTensorRecord& rec,
                            uint32_t trim_rows = 0u,
                            uint32_t row_start = 0u) {
    DensePlan dp{};
    dp.sources   = {&rec};
    dp.kind      = rec.kind;
    dp.code      = (rec.kind == FitqStorageKind::Packed) ? rec.code : FitqCodeType::T3;
    dp.row_start = row_start;
    dp.rows      = (trim_rows > 0u) ? trim_rows : (static_cast<uint32_t>(rec.shape[0]) - row_start);
    dp.cols      = static_cast<uint32_t>(rec.shape[1]);
    dp.rot_in    = rec.rot_in;
    dp.rot_out   = rec.rot_out;
    dp.unit      = (rec.kind == FitqStorageKind::Packed) ? rec.unit : 1.0f;

    const bool sliced_p8 = ((trim_rows > 0u || row_start > 0u) && rec.kind == FitqStorageKind::Plain8);
    const uint64_t p_bytes = sliced_p8
                                 ? (static_cast<uint64_t>(dp.rows) * dp.cols)
                                 : dense_payload_bytes(rec);
    const uint64_t sr_bytes = static_cast<uint64_t>(dp.rows) * sizeof(uint16_t);
    dp.payload = alloc.reserve(p_bytes);
    dp.s_row   = alloc.reserve(sr_bytes);
    if (dp.rot_in > 1u && rec.has_sign_in) {
        const auto& sp = require_signs_part(ff, rec.sign_in, dp.cols);
        dp.sign_in = alloc.reserve(sp.nbytes);
    }
    if (dp.rot_out > 1u) {
        const auto& osp = require_part(rec, "out_signs");
        const uint64_t os_bytes = (trim_rows > 0u) ? (((dp.rows + 31u) / 32u) * 4ULL) : osp.nbytes;
        dp.out_signs = alloc.reserve(os_bytes);
    }
    return dp;
}

DensePlan plan_dense_stacked(FitqVramAllocator& alloc,
                             const FitqFile& ff,
                             const std::vector<const FitqTensorRecord*>& recs) {
    DensePlan dp{};
    dp.sources = recs;
    dp.kind    = FitqStorageKind::Plain8;
    dp.code    = FitqCodeType::T3;
    dp.cols    = static_cast<uint32_t>(recs[0]->shape[1]);
    dp.rot_in  = recs[0]->rot_in;
    dp.rot_out = recs[0]->rot_out;
    dp.unit    = 1.0f;

    uint64_t total_rows = 0;
    uint64_t total_os   = 0;
    for (const auto* r : recs) {
        total_rows += r->shape[0];
        if (dp.rot_out > 1u) {
            total_os += require_part(*r, "out_signs").nbytes;
        }
    }
    dp.rows    = static_cast<uint32_t>(total_rows);
    dp.payload = alloc.reserve(total_rows * dp.cols);
    dp.s_row   = alloc.reserve(total_rows * sizeof(uint16_t));
    if (dp.rot_in > 1u && recs[0]->has_sign_in) {
        dp.sign_in = alloc.reserve(require_signs_part(ff, recs[0]->sign_in, dp.cols).nbytes);
    }
    if (dp.rot_out > 1u) {
        dp.out_signs = alloc.reserve(total_os);
    }
    return dp;
}

Status upload_dense_plan(const FitqFile& ff,
                         FitqUploader& up,
                         const std::vector<DeviceBuffer>& slabs,
                         const DensePlan& dp,
                         FitqDenseMatrixView* out) {
    out->payload   = FitqVramAllocator::resolve(slabs, dp.payload);
    out->s_row     = FitqVramAllocator::resolve(slabs, dp.s_row);
    out->sign_in   = FitqVramAllocator::resolve(slabs, dp.sign_in);
    out->out_signs = FitqVramAllocator::resolve(slabs, dp.out_signs);
    out->kind      = dp.kind;
    out->code      = dp.code;
    out->rows      = dp.rows;
    out->cols      = dp.cols;
    out->rot_in    = dp.rot_in;
    out->rot_out   = dp.rot_out;
    out->unit      = dp.unit;

    if (dp.sources.size() == 1u) {
        const FitqTensorRecord& rec = *dp.sources[0];
        const char* pkey = (rec.kind == FitqStorageKind::Plain8) ? "u8" : "streams";
        const auto& pspan = require_part(rec, pkey);
        const uint64_t p_rel_off = (rec.kind == FitqStorageKind::Plain8)
                                       ? (static_cast<uint64_t>(dp.row_start) * dp.cols)
                                       : 0ULL;
        Status st = up.upload_file_span(pspan.offset + p_rel_off, dp.payload.size, out->payload);
        if (!st.ok()) return st;

        const auto& srspan = require_part(rec, "s_row");
        const uint64_t sr_rel_off = static_cast<uint64_t>(dp.row_start) * sizeof(uint16_t);
        st = up.upload_file_span(srspan.offset + sr_rel_off, dp.s_row.size, out->s_row);
        if (!st.ok()) return st;

        if (dp.sign_in.size > 0ULL) {
            const auto& sispan = require_signs_part(ff, rec.sign_in, dp.cols);
            st = up.upload_file_span(sispan.offset, dp.sign_in.size, out->sign_in);
            if (!st.ok()) return st;
        }
        if (dp.out_signs.size > 0ULL) {
            const auto& osspan = require_part(rec, "out_signs");
            st = up.upload_file_span(osspan.offset, dp.out_signs.size, out->out_signs);
            if (!st.ok()) return st;
        }
        return Status::Ok();
    }

    // Row-stacked Plain8 matrix
    uint64_t p_off  = 0ULL;
    uint64_t sr_off = 0ULL;
    uint64_t os_off = 0ULL;
    for (const FitqTensorRecord* rec : dp.sources) {
        const auto& pspan  = require_part(*rec, "u8");
        const auto& srspan = require_part(*rec, "s_row");
        Status st = up.upload_file_span(pspan.offset, pspan.nbytes, out->payload.slice(p_off, pspan.nbytes));
        if (!st.ok()) return st;
        p_off += pspan.nbytes;

        st = up.upload_file_span(srspan.offset, srspan.nbytes, out->s_row.slice(sr_off, srspan.nbytes));
        if (!st.ok()) return st;
        sr_off += srspan.nbytes;

        if (dp.out_signs.size > 0ULL) {
            const auto& osspan = require_part(*rec, "out_signs");
            st = up.upload_file_span(osspan.offset, osspan.nbytes, out->out_signs.slice(os_off, osspan.nbytes));
            if (!st.ok()) return st;
            os_off += osspan.nbytes;
        }
    }
    if (dp.sign_in.size > 0ULL) {
        const auto& sispan = require_signs_part(ff, dp.sources[0]->sign_in, dp.cols);
        Status st = up.upload_file_span(sispan.offset, dp.sign_in.size, out->sign_in);
        if (!st.ok()) return st;
    }
    return Status::Ok();
}

MoePlan plan_moe_group(FitqVramAllocator& alloc,
                       const FitqFile& ff,
                       uint32_t layer,
                       const char* suffix,
                       uint32_t num_experts,
                       uint32_t expected_rows,
                       uint32_t expected_cols,
                       bool shared_sign_in,
                       uint32_t ep_lo = 0u,
                       uint32_t ep_hi = 0u) {
    MoePlan mp{};
    mp.experts.resize(num_experts, nullptr);
    mp.host_descs.resize(num_experts);
    mp.rows_per_expert = expected_rows;
    mp.cols_per_expert = expected_cols;
    mp.shared_sign_in  = shared_sign_in;
    const uint32_t hi  = (ep_hi == 0u || ep_hi > num_experts) ? num_experts : ep_hi;

    uint64_t slab_u32 = 0ULL;
    bool first_local  = true;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        if (e < ep_lo || e >= hi) {
            mp.experts[e]                       = nullptr;
            mp.host_descs[e].payload_offset_u32 = 0u;
            mp.host_descs[e].unit               = 0.0f;
            mp.host_descs[e].code_type          = 255u; // Non-local EP shard: skipped in 1 inst by all kernels!
            continue;
        }
        const std::string name = "model.llm.layers." + std::to_string(layer) +
                                 ".mlp.experts." + std::to_string(e) + "." + suffix;
        const FitqTensorRecord& rec = ff.require_tensor(name, true);
        if (rec.kind != FitqStorageKind::Packed) {
            throw std::runtime_error("FITQ MoE expert must be packed: " + name);
        }
        if (rec.shape.size() != 2 || rec.shape[0] != expected_rows || rec.shape[1] != expected_cols) {
            throw std::runtime_error("FITQ MoE expert shape mismatch: " + name);
        }
        const uint32_t ct = static_cast<uint32_t>(rec.code);
        if (ct >= kFitqNumCodeTypes) {
            throw std::runtime_error("FITQ MoE expert unsupported code type: " + name);
        }
        if (first_local) {
            mp.rot_in  = rec.rot_in;
            mp.rot_out = rec.rot_out;
            first_local = false;
        } else if (rec.rot_in != mp.rot_in || rec.rot_out != mp.rot_out) {
            throw std::runtime_error("FITQ MoE expert rotation mismatch across experts: " + name);
        }

        if (rec.rot_in > 1u && rec.has_sign_in) {
            (void)require_signs_part(ff, rec.sign_in, expected_cols);
        }

        const auto& sp = require_part(rec, "streams");
        // Align each expert's stream start to 64 B (16 u32 words) for optimal coalescing
        slab_u32 = align_up_u64(slab_u32, 16ULL);
        mp.experts[e] = &rec;
        mp.host_descs[e].payload_offset_u32 = slab_u32;
        mp.host_descs[e].unit               = rec.unit;
        mp.host_descs[e].code_type          = ct;
        mp.code_mask |= (1u << ct);
        mp.host_buckets[ct].push_back(static_cast<int32_t>(e));
        slab_u32 += sp.nbytes / sizeof(uint32_t);
    }

    mp.slab  = alloc.reserve(slab_u32 * sizeof(uint32_t));
    mp.descs = alloc.reserve(static_cast<uint64_t>(num_experts) * sizeof(kernels::FitqExpertDesc));
    mp.s_row = alloc.reserve(static_cast<uint64_t>(num_experts) * expected_rows * sizeof(uint16_t));
    if (mp.rot_out > 1u) {
        const uint64_t os_words = (expected_rows + 31u) / 32u;
        mp.out_signs = alloc.reserve(static_cast<uint64_t>(num_experts) * os_words * sizeof(uint32_t));
    }
    if (mp.rot_in > 1u) {
        const uint64_t si_words = (expected_cols + 31u) / 32u;
        const uint64_t si_rows  = shared_sign_in ? 1ULL : static_cast<uint64_t>(num_experts);
        mp.sign_in = alloc.reserve(si_rows * si_words * sizeof(uint32_t));
    }
    for (uint32_t ct = 0u; ct < kFitqNumCodeTypes; ++ct) {
        if (!mp.host_buckets[ct].empty()) {
            mp.bucket_eids[ct] = alloc.reserve(mp.host_buckets[ct].size() * sizeof(int32_t));
        }
    }
    return mp;
}

Status upload_moe_plan(const FitqFile& ff,
                       FitqUploader& up,
                       const std::vector<DeviceBuffer>& slabs,
                       const MoePlan& mp,
                       FitqMoeGroupView* out) {
    out->slab            = FitqVramAllocator::resolve(slabs, mp.slab);
    out->descs           = FitqVramAllocator::resolve(slabs, mp.descs);
    out->s_row           = FitqVramAllocator::resolve(slabs, mp.s_row);
    out->out_signs       = FitqVramAllocator::resolve(slabs, mp.out_signs);
    out->sign_in         = FitqVramAllocator::resolve(slabs, mp.sign_in);
    out->rows_per_expert = mp.rows_per_expert;
    out->cols_per_expert = mp.cols_per_expert;
    out->rot_in          = mp.rot_in;
    out->rot_out         = mp.rot_out;
    out->code_mask       = mp.code_mask;

    Status st = up.upload_host(mp.host_descs.data(),
                               mp.host_descs.size() * sizeof(kernels::FitqExpertDesc),
                               out->descs);
    if (!st.ok()) return st;

    for (uint32_t ct = 0u; ct < kFitqNumCodeTypes; ++ct) {
        out->bucket_counts[ct] = static_cast<uint32_t>(mp.host_buckets[ct].size());
        if (out->bucket_counts[ct] > 0u) {
            out->bucket_eids[ct] = FitqVramAllocator::resolve(slabs, mp.bucket_eids[ct]);
            st = up.upload_host(mp.host_buckets[ct].data(),
                                mp.host_buckets[ct].size() * sizeof(int32_t),
                                out->bucket_eids[ct]);
            if (!st.ok()) return st;
        }
    }

    const uint32_t E        = static_cast<uint32_t>(mp.experts.size());
    const uint32_t os_words = (mp.rows_per_expert + 31u) / 32u;
    const uint32_t si_words = (mp.cols_per_expert + 31u) / 32u;
    std::vector<uint16_t> host_srow(static_cast<size_t>(E) * mp.rows_per_expert, 0u);
    std::vector<uint32_t> host_osigns(mp.rot_out > 1u ? (static_cast<size_t>(E) * os_words) : 0u, 0u);
    std::vector<uint32_t> host_sign_in(
        mp.rot_in > 1u ? (static_cast<size_t>(mp.shared_sign_in ? 1u : E) * si_words) : 0u, 0u);

    bool loaded_shared_si = false;
    for (uint32_t e = 0u; e < E; ++e) {
        if (mp.experts[e] == nullptr) continue;
        const FitqTensorRecord& rec = *mp.experts[e];
        const auto& sp = require_part(rec, "streams");
        const uint64_t dst_off = mp.host_descs[e].payload_offset_u32 * sizeof(uint32_t);
        st = up.upload_file_span(sp.offset, sp.nbytes, out->slab.slice(dst_off, sp.nbytes));
        if (!st.ok()) return st;

        const auto& srp = require_part(rec, "s_row");
        if (!read_exact_pread_fitq(up.fd(),
                                   host_srow.data() + static_cast<size_t>(e) * mp.rows_per_expert,
                                   static_cast<size_t>(srp.nbytes),
                                   up.payload_base() + srp.offset)) {
            return Status::Err(ErrorCode::IoError, "FITQ MoE s_row pread failed: " + rec.name);
        }
        if (mp.rot_out > 1u) {
            const auto& osp = require_part(rec, "out_signs");
            if (!read_exact_pread_fitq(up.fd(),
                                       host_osigns.data() + static_cast<size_t>(e) * os_words,
                                       static_cast<size_t>(osp.nbytes),
                                       up.payload_base() + osp.offset)) {
                return Status::Err(ErrorCode::IoError, "FITQ MoE out_signs pread failed: " + rec.name);
            }
        }
        if (mp.rot_in > 1u && rec.has_sign_in && (!mp.shared_sign_in || !loaded_shared_si)) {
            const auto& sip = require_signs_part(ff, rec.sign_in, mp.cols_per_expert);
            const size_t dst_idx = mp.shared_sign_in ? 0u : (static_cast<size_t>(e) * si_words);
            if (!read_exact_pread_fitq(up.fd(),
                                       host_sign_in.data() + dst_idx,
                                       static_cast<size_t>(sip.nbytes),
                                       up.payload_base() + sip.offset)) {
                return Status::Err(ErrorCode::IoError, "FITQ MoE sign_in pread failed: " + rec.sign_in);
            }
            if (mp.shared_sign_in) loaded_shared_si = true;
        }
    }

    st = up.upload_host(host_srow.data(), host_srow.size() * sizeof(uint16_t), out->s_row);
    if (!st.ok()) return st;
    if (mp.rot_out > 1u) {
        st = up.upload_host(host_osigns.data(), host_osigns.size() * sizeof(uint32_t), out->out_signs);
        if (!st.ok()) return st;
    }
    if (mp.rot_in > 1u) {
        st = up.upload_host(host_sign_in.data(), host_sign_in.size() * sizeof(uint32_t), out->sign_in);
        if (!st.ok()) return st;
    }
    return Status::Ok();
}

// Exact kind / dtype / shape contract for every non-expert tensor the loader consumes. The container parser already
// ties each part's byte length to its record's shape and dtype, so a record that passes here can neither be over-read
// on the host (transposes, `D^-0.5` scaling) nor under-sized in VRAM (kernels index the architectural extents).
// MoE experts are shape-checked by `plan_moe_group`.
void validate_fitq_tensor_shapes(const FitqFile& ff, const DynamoModelDims& d, bool peer_only) {
    const uint64_t D    = d.hidden_size;
    const uint64_t KV   = static_cast<uint64_t>(d.num_kv_heads) * d.head_dim;
    const uint64_t Q    = static_cast<uint64_t>(d.num_q_heads) * d.head_dim;
    const uint64_t R    = static_cast<uint64_t>(d.num_q_heads) * d.d_rel;
    const uint64_t taps = static_cast<uint64_t>(d.num_kv_heads) * d.sconv_kernel;

    const auto fail = [](const std::string& name, const char* what) {
        throw std::runtime_error("FITQ tensor '" + name + "': unexpected " + what);
    };
    const auto exact = [&](const std::string& name, FitqExactDType dtype) -> const FitqTensorRecord& {
        const FitqTensorRecord& rec = ff.require_tensor(name, true);
        if (rec.kind != FitqStorageKind::Exact) fail(name, "kind");
        if (rec.exact_dtype != dtype) fail(name, "dtype");
        return rec;
    };
    const auto numel = [](const FitqTensorRecord& rec) {
        uint64_t n = 1ULL;
        for (const uint64_t x : rec.shape) n *= x; // overflow already rejected by the parser
        return n;
    };
    const auto vec = [&](const std::string& name, FitqExactDType dtype, uint64_t elems) {
        if (numel(exact(name, dtype)) != elems) fail(name, "element count");
    };
    const auto mat = [&](const std::string& name, uint64_t rows, uint64_t cols) {
        const auto& rec = exact(name, FitqExactDType::BF16);
        if (rec.shape != std::vector<uint64_t>{rows, cols}) fail(name, "shape");
    };
    // Depthwise conv taps: `[C, 1, 4]` or `[C, 4]`.
    const auto sconv = [&](const std::string& name, uint64_t channels) {
        const auto& rec = exact(name, FitqExactDType::BF16);
        if (rec.shape.size() < 2u || rec.shape.front() != channels || rec.shape.back() != d.sconv_kernel ||
            numel(rec) != channels * d.sconv_kernel) {
            fail(name, "shape");
        }
    };
    const auto dense = [&](const std::string& name, uint64_t rows, uint64_t cols) {
        const FitqTensorRecord& rec = ff.require_tensor(name, true);
        if (rec.kind != FitqStorageKind::Plain8 && rec.kind != FitqStorageKind::Packed) fail(name, "kind");
        if (rec.shape != std::vector<uint64_t>{rows, cols}) fail(name, "shape");
    };

    constexpr auto F32  = FitqExactDType::F32;
    constexpr auto BF16 = FitqExactDType::BF16;
    if (peer_only) return; // the peer shard loads only `unembed` (checked by the caller) and MoE experts

    vec("model.llm.embed_norm.weight", BF16, D);
    vec("model.llm.norm.weight", BF16, D);
    vec("model.llm.attn_res.output_query", F32, D);
    const uint64_t cross = 2ULL * (d.core_end - d.core_start) * D;
    for (const char* name : {"model.llm.middle_cycle_cross_pass_queries",
                             "model.llm.middle_cycle_cross_pass_kv_queries"}) {
        vec(name, F32, cross);
        if (ff.require_tensor(name, true).shape.back() != D) fail(name, "shape");
    }
    for (uint32_t i = 0u; i + 1u < d.num_layers; ++i) {
        vec("model.llm.attn_res.attn_queries." + std::to_string(i), F32, D);
    }
    for (uint32_t l = 0u; l < d.num_layers; ++l) {
        vec("model.llm.attn_res.mlp_queries." + std::to_string(l), F32, D);

        const std::string p = "model.llm.layers." + std::to_string(l) + ".";
        dense(p + "attn.wq_du.weight", Q, D);
        dense(p + "attn.gate_attn.weight", Q, D);
        dense(p + "attn.wk_dv.weight", KV, D);
        dense(p + "attn.wv_dv.weight", KV, D);
        dense(p + "attn.wr_du.weight", R, D);
        dense(p + "attn.wo_ud.weight", D, Q);

        mat(p + "attn.attn_sink_proj.weight", d.num_q_heads, D);
        mat(p + "attn.q_l2_clip.scale", d.num_q_heads, d.head_dim);
        mat(p + "attn.rel_l2_clip.scale", d.num_q_heads, d.d_rel);
        mat(p + "attn.rel_logits_proj.proj", d.d_rel, d.rel_extent);
        sconv(p + "attn_sconv.weight", D);
        sconv(p + "mlp_sconv.weight", D);
        vec(p + "mlp_norm.weight", BF16, D);
        mat(p + "mlp.gate.weight", d.num_experts, D);
        vec(p + "mlp.gate.bias", F32, d.num_experts);

        if (((d.local_layer_mask >> l) & 1u) == 0u) {
            vec(p + "q_input_norm.weight", BF16, D);
            vec(p + "k_input_norm.weight", BF16, D);
            vec(p + "v_input_norm.weight", BF16, D);
            mat(p + "attn.k_sconv.static_w", d.sconv_kernel, KV);
            mat(p + "attn.v_sconv.static_w", d.sconv_kernel, KV);
            mat(p + "attn.k_sconv.weight_proj", taps, D);
            mat(p + "attn.v_sconv.weight_proj", taps, D);
        } else {
            vec(p + "attn_norm.weight", BF16, D);
            sconv(p + "attn.k_sconv.weight", KV);
            sconv(p + "attn.v_sconv.weight", KV);
        }
        if (l >= d.core_start && l < d.core_end) {
            for (const char* c : {"attn", "k", "v", "mlp"}) {
                const std::string cp = p + "controllers." + c + ".";
                mat(cp + "down_weight", d.gate_rank, 2ULL * D);
                mat(cp + "gain_weight", D, d.gate_rank);
                mat(cp + "forget_weight", D, d.gate_rank);
            }
        }
    }
}

} // namespace

// ============================================================================
// DynamoWeightsVram::load_fitq — Native FITQ v1.0 Streaming Loader
// ============================================================================
Status DynamoWeightsVram::load_fitq(const std::string& path,
                                    HipDevice* device,
                                    const WeightLoadOptions& opts,
                                    std::unique_ptr<DynamoWeightsVram>* out) {
    try {
        FitqOpenOptions fopts{};
        fopts.verify_payload_sha256 = opts.verify_xxh64_checksums;
        fopts.verify_source_files   = false;
        fopts.allow_partial         = false;
        fopts.enforce_engine_blocks = true;

        FitqFile ff = FitqFile::open(path, fopts);

        auto w = std::make_unique<DynamoWeightsVram>();
        w->is_fitq_  = true;
        w->ep_world_ = (opts.ep_world >= 2u) ? 2u : 1u;
        w->ep_rank_  = (opts.ep_rank < w->ep_world_) ? opts.ep_rank : 0u;
        const bool peer_only = (w->ep_world_ == 2u && opts.ep_peer_only);

        // Populate synthetic valid DynamoHeader so ModelConfig / build fingerprint / ServerInfo work natively.
        std::memcpy(w->header_.magic, kDynamoMagic, sizeof(kDynamoMagic));
        w->header_.format_version   = kDynamoFormatVersion;
        w->header_.header_size      = kDynamoHeaderBytes;
        w->header_.tensor_desc_size = sizeof(DynamoTensorDesc);
        w->header_.data_offset      = kDynamoPageAlign;
        w->header_.data_bytes       = 0ULL;
        w->header_.total_file_bytes = std::max<uint64_t>(ff.file_bytes(), kDynamoPageAlign);
        w->header_.weight_tier      = static_cast<uint8_t>(WeightTier::FITQ);
        w->header_.draft_tier       = static_cast<uint8_t>(DraftWeightTier::NVFP4_Sidecar);
        w->header_.flags            = kFlagDeinterleavedW13 | kFlagTransposedRelProj |
                                      kFlagPreScaledQueries | kFlagSplitSensitiveAttn |
                                      kFlagLagMajorSConv;
        w->header_.dims             = ModelConfig::default_inkling2_dims();
        (void)hex_to_bytes32(ff.weights_sha256(), w->header_.model_fp_blake3);
        (void)hex_to_bytes32(ff.signature_sha256(), w->header_.source_sha256);

        Status st = ModelConfig::from_header(w->header_, opts.require_exact_inkling2_dims, &w->config_);
        if (!st.ok()) return st;

        const DynamoModelDims& d = w->config_.dims;
        const uint32_t D         = d.hidden_size;      // 2304
        const uint32_t V_real    = d.vocab_size_real;  // 200058
        const uint32_t E         = d.num_experts;      // 128
        const uint32_t I         = d.intermediate_size;// 1152
        const uint32_t core_len  = d.core_end - d.core_start;
        const float    inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
        const uint32_t ep_lo = (w->ep_world_ == 2u) ? (w->ep_rank_ * (E / 2u)) : 0u;
        const uint32_t ep_hi = (w->ep_world_ == 2u) ? ((w->ep_rank_ + 1u) * (E / 2u)) : E;
        const uint32_t v0_split = ((V_real / 2u) + 127u) & ~127u; // 100096 = 782 * 128 (exact BN=128 multiple)
        const uint32_t u_row_start = (w->ep_world_ == 2u && w->ep_rank_ == 1u) ? v0_split : 0u;
        const uint32_t u_row_count = (w->ep_world_ == 2u)
                                         ? ((w->ep_rank_ == 0u) ? v0_split : (V_real - v0_split))
                                         : V_real;
        w->fitq_globals_.unembed_row_start = u_row_start;
        w->fitq_globals_.unembed_full_rows = V_real;

        // 1. Validate mandatory tensors & build complete VRAM allocation plan.
        FitqVramAllocator alloc;
        validate_fitq_tensor_shapes(ff, d, peer_only);

        const FitqTensorRecord& r_embed      = ff.require_tensor("model.llm.embed.weight", true);
        const FitqTensorRecord& r_embed_norm = ff.require_tensor("model.llm.embed_norm.weight", true);
        const FitqTensorRecord& r_norm       = ff.require_tensor("model.llm.norm.weight", true);
        const FitqTensorRecord& r_unembed    = ff.require_tensor("model.llm.unembed.weight", true);
        const FitqTensorRecord& r_out_q      = ff.require_tensor("model.llm.attn_res.output_query", true);
        const FitqTensorRecord& r_mcq        = ff.require_tensor("model.llm.middle_cycle_cross_pass_queries", true);
        const FitqTensorRecord& r_mckv       = ff.require_tensor("model.llm.middle_cycle_cross_pass_kv_queries", true);

        if (r_embed.kind != FitqStorageKind::Int8Row || r_embed.shape.size() != 2 ||
            r_embed.shape[0] < V_real || r_embed.shape[1] != D) {
            return Status::Err(ErrorCode::FormatError, "FITQ: unexpected model.llm.embed.weight shape/kind");
        }
        if (r_unembed.kind != FitqStorageKind::Plain8 || r_unembed.rot_out != 1u ||
            r_unembed.shape.size() != 2 || r_unembed.shape[0] < V_real || r_unembed.shape[1] != D) {
            return Status::Err(ErrorCode::FormatError, "FITQ: unexpected model.llm.unembed.weight shape/kind");
        }

        FitqVramAllocator::Handle h_embed{}, h_embed_norm{}, h_norm{}, h_out_q{}, h_loop_msgs{};
        if (!peer_only) {
            h_embed      = alloc.reserve(static_cast<uint64_t>(V_real) * D * sizeof(uint16_t));
            h_embed_norm = alloc.reserve(require_part(r_embed_norm, "data").nbytes);
            h_norm       = alloc.reserve(require_part(r_norm, "data").nbytes);
            h_out_q      = alloc.reserve(require_part(r_out_q, "data").nbytes);
            h_loop_msgs  = alloc.reserve(static_cast<uint64_t>(core_len) * 4ULL * D * sizeof(float));
        }

        const DensePlan dp_unembed = plan_dense_single(alloc, ff, r_unembed, u_row_count, u_row_start);

        std::vector<const FitqTensorRecord*> r_attn_q(d.num_layers - 1u, nullptr);
        std::vector<FitqVramAllocator::Handle> h_attn_q(d.num_layers - 1u);
        std::vector<const FitqTensorRecord*> r_mlp_q(d.num_layers, nullptr);
        std::vector<FitqVramAllocator::Handle> h_mlp_q(d.num_layers);
        if (!peer_only) {
            for (uint32_t i = 0u; i + 1u < d.num_layers; ++i) {
                r_attn_q[i] = &ff.require_tensor("model.llm.attn_res.attn_queries." + std::to_string(i), true);
                h_attn_q[i] = alloc.reserve(require_part(*r_attn_q[i], "data").nbytes);
            }
            for (uint32_t i = 0u; i < d.num_layers; ++i) {
                r_mlp_q[i] = &ff.require_tensor("model.llm.attn_res.mlp_queries." + std::to_string(i), true);
                h_mlp_q[i] = alloc.reserve(require_part(*r_mlp_q[i], "data").nbytes);
            }
        }

        struct LayerPlan {
            bool      is_full      = false;
            bool      is_core      = false;
            bool      has_stacked5 = false;
            DensePlan in_proj5;
            DensePlan wq_du, wk_dv, wv_dv, gate_r, wo_ud;
            MoePlan   w13, w2;

            FitqVramAllocator::Handle sink_proj, kv_taps;
            FitqVramAllocator::Handle q_l2_clip, rel_l2_clip, rel_proj_t;
            FitqVramAllocator::Handle attn_norm, q_norm, k_norm, v_norm;
            FitqVramAllocator::Handle k_sconv, v_sconv, attn_sconv, mlp_sconv, mlp_norm;
            FitqVramAllocator::Handle ctrl_down[4], ctrl_gain[4], ctrl_forget[4];
            FitqVramAllocator::Handle router_w, router_bias;
        };
        std::vector<LayerPlan> lplans(d.num_layers);
        static constexpr const char* kCtrlNames[4] = {"attn", "k", "v", "mlp"};

        for (uint32_t l = 0u; l < d.num_layers; ++l) {
            LayerPlan& lp = lplans[l];
            lp.is_full = (((d.local_layer_mask >> l) & 1u) == 0u);
            lp.is_core = (l >= d.core_start && l < d.core_end);

            if (!peer_only) {
                const std::string p = "model.llm.layers." + std::to_string(l) + ".";
                const FitqTensorRecord& r_wq   = ff.require_tensor(p + "attn.wq_du.weight", true);
                const FitqTensorRecord& r_gate = ff.require_tensor(p + "attn.gate_attn.weight", true);
                const FitqTensorRecord& r_wk   = ff.require_tensor(p + "attn.wk_dv.weight", true);
                const FitqTensorRecord& r_wv   = ff.require_tensor(p + "attn.wv_dv.weight", true);
                const FitqTensorRecord& r_wr   = ff.require_tensor(p + "attn.wr_du.weight", true);
                const FitqTensorRecord& r_wo   = ff.require_tensor(p + "attn.wo_ud.weight", true);

                const std::vector<const FitqTensorRecord*> stack5 = {&r_wq, &r_gate, &r_wk, &r_wv, &r_wr};
                if (!lp.is_full && !lp.is_core && can_stack_dense(stack5)) {
                    lp.has_stacked5 = true;
                    lp.in_proj5     = plan_dense_stacked(alloc, ff, stack5);
                } else {
                    lp.has_stacked5 = false;
                    lp.wq_du        = plan_dense_single(alloc, ff, r_wq);
                    lp.wk_dv        = plan_dense_single(alloc, ff, r_wk);
                    lp.wv_dv        = plan_dense_single(alloc, ff, r_wv);
                    const std::vector<const FitqTensorRecord*> stack2 = {&r_gate, &r_wr};
                    if (!can_stack_dense(stack2)) {
                        return Status::Err(ErrorCode::FormatError,
                                           "FITQ: gate_attn and wr_du must share plain8 sign_in on layer " + std::to_string(l));
                    }
                    lp.gate_r = plan_dense_stacked(alloc, ff, stack2);
                }
                lp.wo_ud = plan_dense_single(alloc, ff, r_wo);

                lp.sink_proj   = alloc.reserve(require_part(ff.require_tensor(p + "attn.attn_sink_proj.weight", true), "data").nbytes);
                lp.q_l2_clip   = alloc.reserve(require_part(ff.require_tensor(p + "attn.q_l2_clip.scale", true), "data").nbytes);
                lp.rel_l2_clip = alloc.reserve(require_part(ff.require_tensor(p + "attn.rel_l2_clip.scale", true), "data").nbytes);
                lp.rel_proj_t  = alloc.reserve(static_cast<uint64_t>(1024u) * 16u * sizeof(uint16_t));

                if (lp.is_full) {
                    lp.q_norm  = alloc.reserve(require_part(ff.require_tensor(p + "q_input_norm.weight", true), "data").nbytes);
                    lp.k_norm  = alloc.reserve(require_part(ff.require_tensor(p + "k_input_norm.weight", true), "data").nbytes);
                    lp.v_norm  = alloc.reserve(require_part(ff.require_tensor(p + "v_input_norm.weight", true), "data").nbytes);
                    lp.k_sconv = alloc.reserve(require_part(ff.require_tensor(p + "attn.k_sconv.static_w", true), "data").nbytes);
                    lp.v_sconv = alloc.reserve(require_part(ff.require_tensor(p + "attn.v_sconv.static_w", true), "data").nbytes);
                    const uint64_t kt_b = require_part(ff.require_tensor(p + "attn.k_sconv.weight_proj", true), "data").nbytes;
                    const uint64_t vt_b = require_part(ff.require_tensor(p + "attn.v_sconv.weight_proj", true), "data").nbytes;
                    lp.kv_taps = alloc.reserve(kt_b + vt_b);
                } else {
                    lp.attn_norm = alloc.reserve(require_part(ff.require_tensor(p + "attn_norm.weight", true), "data").nbytes);
                    lp.k_sconv   = alloc.reserve(static_cast<uint64_t>(4u) * 1024u * sizeof(uint16_t));
                    lp.v_sconv   = alloc.reserve(static_cast<uint64_t>(4u) * 1024u * sizeof(uint16_t));
                }
                lp.attn_sconv = alloc.reserve(static_cast<uint64_t>(4u) * D * sizeof(uint16_t));
                lp.mlp_sconv  = alloc.reserve(static_cast<uint64_t>(4u) * D * sizeof(uint16_t));
                lp.mlp_norm   = alloc.reserve(require_part(ff.require_tensor(p + "mlp_norm.weight", true), "data").nbytes);

                if (lp.is_core) {
                    for (int c = 0; c < 4; ++c) {
                        const std::string cp = p + "controllers." + kCtrlNames[c] + ".";
                        lp.ctrl_down[c]   = alloc.reserve(require_part(ff.require_tensor(cp + "down_weight", true), "data").nbytes);
                        lp.ctrl_gain[c]   = alloc.reserve(require_part(ff.require_tensor(cp + "gain_weight", true), "data").nbytes);
                        lp.ctrl_forget[c] = alloc.reserve(require_part(ff.require_tensor(cp + "forget_weight", true), "data").nbytes);
                    }
                }

                lp.router_w    = alloc.reserve(require_part(ff.require_tensor(p + "mlp.gate.weight", true), "data").nbytes);
                lp.router_bias = alloc.reserve(require_part(ff.require_tensor(p + "mlp.gate.bias", true), "data").nbytes);
            }

            lp.w13 = plan_moe_group(alloc, ff, l, "gate_up", E, 2u * I, D, /*shared_sign_in=*/true, ep_lo, ep_hi);
            lp.w2  = plan_moe_group(alloc, ff, l, "down",    E, D,      I, /*shared_sign_in=*/false, ep_lo, ep_hi);
        }

        w->layers_.resize(d.num_layers);
        w->fitq_layers_.resize(d.num_layers);
        for (uint32_t l = 0u; l < d.num_layers; ++l) {
            w->layers_[l].layer_idx       = l;
            w->layers_[l].is_full_layer   = lplans[l].is_full;
            w->layers_[l].is_core_layer   = lplans[l].is_core;
            w->layers_[l].split_sensitive = true;
            w->fitq_layers_[l].has_stacked5 = lplans[l].has_stacked5;
        }

        // CPU-only validation mode: all records validated, return cleanly without touching HIP!
        if (device == nullptr) {
            *out = std::move(w);
            return Status::Ok();
        }

        // 2. Allocate contiguous ~2 GiB VRAM slabs + ONE reusable 64 MiB pinned staging buffer.
        st = alloc.allocate(*device, &w->slab_buffers_, &w->vram_bytes_allocated_);
        if (!st.ok()) return st;

        uint64_t req_staging = (opts.staging_bytes >= kFitqMinStagingBytes) ? opts.staging_bytes : (64ULL << 20);
        const uint64_t pool_cap = device->pinned_pool().capacity_bytes();
        if (pool_cap > 0ULL && req_staging > pool_cap) {
            req_staging = std::max<uint64_t>(kFitqMinStagingBytes, pool_cap / 2ULL);
        }
        req_staging = align_up_u64(req_staging, 4096ULL);
        PinnedBuffer staging;
        st = device->alloc_pinned(req_staging, &staging);
        if (!st.ok() && req_staging > (4ULL << 20)) {
            st = device->alloc_pinned(4ULL << 20, &staging);
        }
        if (!st.ok()) return st;

        ScopedFdLocal sfd(::open(ff.file_path().c_str(), O_RDONLY | O_CLOEXEC));
        if (sfd.fd < 0) {
            return Status::Err(ErrorCode::IoError, "FITQ: failed to reopen file for streaming: " + ff.file_path());
        }
#if defined(POSIX_FADV_SEQUENTIAL)
        (void)::posix_fadvise(sfd.fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif

        FitqUploader up(sfd.fd, ff.payload_offset(), device->transfer_stream(), staging);

        auto upload_exact_raw = [&](const FitqTensorRecord& rec, const FitqVramAllocator::Handle& h, DeviceView* dst) -> Status {
            *dst = FitqVramAllocator::resolve(w->slab_buffers_, h);
            const auto& sp = require_part(rec, "data");
            return up.upload_file_span(sp.offset, sp.nbytes, *dst);
        };

        // 3. Stream & decode `embed.weight` (`int8row` -> BF16 [200058, 2304]) in bounded row chunks.
        if (!peer_only) {
            w->globals_.embed = FitqVramAllocator::resolve(w->slab_buffers_, h_embed);
            const auto& u8_span = require_part(r_embed, "u8");
            const auto& sc_span = require_part(r_embed, "scale");
            std::vector<uint16_t> emb_scales(static_cast<size_t>(sc_span.nbytes / sizeof(uint16_t)));
            if (!read_exact_pread_fitq(sfd.fd, emb_scales.data(), static_cast<size_t>(sc_span.nbytes),
                                       ff.payload_offset() + sc_span.offset)) {
                return Status::Err(ErrorCode::IoError, "FITQ: pread failed for embed.weight scale");
            }
            const uint32_t max_rows_per_chunk = std::max<uint32_t>(
                1u, static_cast<uint32_t>(std::min<uint64_t>(
                        4096ULL, staging.size() / (static_cast<uint64_t>(D) * sizeof(uint16_t)))));
            std::vector<uint8_t> raw_chunk(static_cast<size_t>(max_rows_per_chunk) * D);
            uint32_t r0 = 0u;
            while (r0 < V_real) {
                const uint32_t rc = std::min<uint32_t>(max_rows_per_chunk, V_real - r0);
                const uint64_t raw_bytes = static_cast<uint64_t>(rc) * D;
                if (!read_exact_pread_fitq(sfd.fd, raw_chunk.data(), static_cast<size_t>(raw_bytes),
                                           ff.payload_offset() + u8_span.offset + static_cast<uint64_t>(r0) * D)) {
                    return Status::Err(ErrorCode::IoError, "FITQ: pread failed for embed.weight u8");
                }
                auto* dst_bf16 = staging.view(0, raw_bytes * 2ULL).as<uint16_t>();
                for (uint32_t dr = 0u; dr < rc; ++dr) {
                    const float sc = fitq_f16_to_f32(emb_scales[r0 + dr]);
                    const uint8_t* srow = raw_chunk.data() + static_cast<size_t>(dr) * D;
                    uint16_t*      drow = dst_bf16 + static_cast<size_t>(dr) * D;
                    for (uint32_t c = 0u; c < D; ++c) {
                        const float val = sc * static_cast<float>(static_cast<int32_t>(srow[c]) - 128);
                        drow[c] = f2bf_rne_host(val);
                    }
                }
                const uint64_t dst_off   = static_cast<uint64_t>(r0) * D * sizeof(uint16_t);
                const uint64_t dst_bytes = static_cast<uint64_t>(rc) * D * sizeof(uint16_t);
                st = up.stream().upload_async(staging.view(0, dst_bytes),
                                              w->globals_.embed.slice(dst_off, dst_bytes),
                                              dst_bytes);
                if (!st.ok()) return st;
                st = up.stream().synchronize();
                if (!st.ok()) return st;
                r0 += rc;
            }
        }

        // 4. Global exact tensors + pre-scaled AttnRes & cross-pass queries + `unembed`
        if (!peer_only) {
            st = upload_exact_raw(r_embed_norm, h_embed_norm, &w->globals_.embed_norm);
            if (!st.ok()) return st;
            st = upload_exact_raw(r_norm, h_norm, &w->globals_.norm);
            if (!st.ok()) return st;

            {
                const auto scaled = scale_f32_host(ff.read_part_bytes(r_out_q, "data"), inv_sqrt_d);
                w->globals_.output_query = FitqVramAllocator::resolve(w->slab_buffers_, h_out_q);
                st = up.upload_host(scaled.data(), scaled.size() * sizeof(float), w->globals_.output_query);
                if (!st.ok()) return st;
            }
            w->globals_.attn_queries.resize(d.num_layers - 1u);
            for (uint32_t i = 0u; i + 1u < d.num_layers; ++i) {
                const auto scaled = scale_f32_host(ff.read_part_bytes(*r_attn_q[i], "data"), inv_sqrt_d);
                w->globals_.attn_queries[i] = FitqVramAllocator::resolve(w->slab_buffers_, h_attn_q[i]);
                st = up.upload_host(scaled.data(), scaled.size() * sizeof(float), w->globals_.attn_queries[i]);
                if (!st.ok()) return st;
            }
            w->globals_.mlp_queries.resize(d.num_layers);
            for (uint32_t i = 0u; i < d.num_layers; ++i) {
                const auto scaled = scale_f32_host(ff.read_part_bytes(*r_mlp_q[i], "data"), inv_sqrt_d);
                w->globals_.mlp_queries[i] = FitqVramAllocator::resolve(w->slab_buffers_, h_mlp_q[i]);
                st = up.upload_host(scaled.data(), scaled.size() * sizeof(float), w->globals_.mlp_queries[i]);
                if (!st.ok()) return st;
            }

            // Pack contiguous `[core_len, 4, D]` F32 cross-pass queries `[mcq[2j], mckv[2j], mckv[2j+1], mcq[2j+1]] * D^(-0.5)`
            {
                const auto mcq  = scale_f32_host(ff.read_part_bytes(r_mcq, "data"), inv_sqrt_d);
                const auto mckv = scale_f32_host(ff.read_part_bytes(r_mckv, "data"), inv_sqrt_d);
                if (mcq.size() < static_cast<size_t>(2u * core_len) * D ||
                    mckv.size() < static_cast<size_t>(2u * core_len) * D) {
                    return Status::Err(ErrorCode::FormatError, "FITQ: middle_cycle_cross_pass queries too small");
                }
                std::vector<float> packed(static_cast<size_t>(core_len) * 4u * D);
                for (uint32_t j = 0u; j < core_len; ++j) {
                    float* dst = packed.data() + static_cast<size_t>(j) * 4u * D;
                    std::memcpy(dst + 0u * D, mcq.data()  + static_cast<size_t>(2u * j + 0u) * D, D * sizeof(float));
                    std::memcpy(dst + 1u * D, mckv.data() + static_cast<size_t>(2u * j + 0u) * D, D * sizeof(float));
                    std::memcpy(dst + 2u * D, mckv.data() + static_cast<size_t>(2u * j + 1u) * D, D * sizeof(float));
                    std::memcpy(dst + 3u * D, mcq.data()  + static_cast<size_t>(2u * j + 1u) * D, D * sizeof(float));
                }
                w->globals_.all_loop_msg_queries = FitqVramAllocator::resolve(w->slab_buffers_, h_loop_msgs);
                st = up.upload_host(packed.data(), packed.size() * sizeof(float), w->globals_.all_loop_msg_queries);
                if (!st.ok()) return st;
                const uint64_t one_layer_bytes = 4ULL * D * sizeof(float);
                for (uint32_t j = 0u; j < core_len; ++j) {
                    w->layers_[d.core_start + j].loop_msg_queries =
                        w->globals_.all_loop_msg_queries.slice(static_cast<uint64_t>(j) * one_layer_bytes, one_layer_bytes);
                }
            }
        }

        // Global `unembed` (Plain8 `[u_row_count, 2304]`)
        st = upload_dense_plan(ff, up, w->slab_buffers_, dp_unembed, &w->fitq_globals_.unembed);
        if (!st.ok()) return st;

        // 5. Stream all 24 layers (exact tensors + Plain8 attention + heterogeneous packed MoE experts)
        for (uint32_t l = 0u; l < d.num_layers; ++l) {
            const LayerPlan& lp  = lplans[l];
            LayerWeights& lw     = w->layers_[l];
            FitqLayerWeights& fl = w->fitq_layers_[l];
            const std::string p  = "model.llm.layers." + std::to_string(l) + ".";

            if (!peer_only) {
                if (lp.has_stacked5) {
                    st = upload_dense_plan(ff, up, w->slab_buffers_, lp.in_proj5, &fl.in_proj5);
                    if (!st.ok()) return st;
                } else {
                    st = upload_dense_plan(ff, up, w->slab_buffers_, lp.wq_du, &fl.wq_du);
                    if (!st.ok()) return st;
                    st = upload_dense_plan(ff, up, w->slab_buffers_, lp.wk_dv, &fl.wk_dv);
                    if (!st.ok()) return st;
                    st = upload_dense_plan(ff, up, w->slab_buffers_, lp.wv_dv, &fl.wv_dv);
                    if (!st.ok()) return st;
                    st = upload_dense_plan(ff, up, w->slab_buffers_, lp.gate_r, &fl.gate_r);
                    if (!st.ok()) return st;
                }
                st = upload_dense_plan(ff, up, w->slab_buffers_, lp.wo_ud, &fl.wo_ud);
                if (!st.ok()) return st;

                // Exact `sink_proj` [24, 2304] BF16
                {
                    DeviceView sv;
                    st = upload_exact_raw(ff.require_tensor(p + "attn.attn_sink_proj.weight", true), lp.sink_proj, &sv);
                    if (!st.ok()) return st;
                    lw.sink_proj            = QuantWeightView{};
                    lw.sink_proj.data       = sv;
                    lw.sink_proj.quant_kind = QuantKind::None;
                    lw.sink_proj.rows       = d.num_q_heads;
                    lw.sink_proj.cols       = D;
                }
                st = upload_exact_raw(ff.require_tensor(p + "attn.q_l2_clip.scale", true), lp.q_l2_clip, &lw.q_l2_clip);
                if (!st.ok()) return st;
                st = upload_exact_raw(ff.require_tensor(p + "attn.rel_l2_clip.scale", true), lp.rel_l2_clip, &lw.rel_l2_clip);
                if (!st.ok()) return st;

                {
                    const auto rp = transpose_rel_proj_host(
                        ff.read_part_bytes(ff.require_tensor(p + "attn.rel_logits_proj.proj", true), "data"));
                    lw.rel_proj_t = FitqVramAllocator::resolve(w->slab_buffers_, lp.rel_proj_t);
                    st = up.upload_host(rp.data(), rp.size() * sizeof(uint16_t), lw.rel_proj_t);
                    if (!st.ok()) return st;
                }

                if (lp.is_full) {
                    st = upload_exact_raw(ff.require_tensor(p + "q_input_norm.weight", true), lp.q_norm, &lw.q_norm);
                    if (!st.ok()) return st;
                    st = upload_exact_raw(ff.require_tensor(p + "k_input_norm.weight", true), lp.k_norm, &lw.k_norm);
                    if (!st.ok()) return st;
                    st = upload_exact_raw(ff.require_tensor(p + "v_input_norm.weight", true), lp.v_norm, &lw.v_norm);
                    if (!st.ok()) return st;
                    st = upload_exact_raw(ff.require_tensor(p + "attn.k_sconv.static_w", true), lp.k_sconv, &lw.k_sconv);
                    if (!st.ok()) return st;
                    st = upload_exact_raw(ff.require_tensor(p + "attn.v_sconv.static_w", true), lp.v_sconv, &lw.v_sconv);
                    if (!st.ok()) return st;

                    // Concatenate `[k_sconv.weight_proj (32, 2304) | v_sconv.weight_proj (32, 2304)]` -> `[64, 2304]` BF16
                    DeviceView kvv = FitqVramAllocator::resolve(w->slab_buffers_, lp.kv_taps);
                    const auto& ktp = require_part(ff.require_tensor(p + "attn.k_sconv.weight_proj", true), "data");
                    const auto& vtp = require_part(ff.require_tensor(p + "attn.v_sconv.weight_proj", true), "data");
                    st = up.upload_file_span(ktp.offset, ktp.nbytes, kvv.slice(0, ktp.nbytes));
                    if (!st.ok()) return st;
                    st = up.upload_file_span(vtp.offset, vtp.nbytes, kvv.slice(ktp.nbytes, vtp.nbytes));
                    if (!st.ok()) return st;
                    lw.kv_taps            = QuantWeightView{};
                    lw.kv_taps.data       = kvv;
                    lw.kv_taps.quant_kind = QuantKind::None;
                    lw.kv_taps.rows       = 2u * kDynTapDim;
                    lw.kv_taps.cols       = D;
                } else {
                    st = upload_exact_raw(ff.require_tensor(p + "attn_norm.weight", true), lp.attn_norm, &lw.attn_norm);
                    if (!st.ok()) return st;
                    const auto ks = pack_sconv_lag_major_host(
                        ff.read_part_bytes(ff.require_tensor(p + "attn.k_sconv.weight", true), "data"), kKVDim);
                    lw.k_sconv = FitqVramAllocator::resolve(w->slab_buffers_, lp.k_sconv);
                    st = up.upload_host(ks.data(), ks.size() * sizeof(uint16_t), lw.k_sconv);
                    if (!st.ok()) return st;
                    const auto vs = pack_sconv_lag_major_host(
                        ff.read_part_bytes(ff.require_tensor(p + "attn.v_sconv.weight", true), "data"), kKVDim);
                    lw.v_sconv = FitqVramAllocator::resolve(w->slab_buffers_, lp.v_sconv);
                    st = up.upload_host(vs.data(), vs.size() * sizeof(uint16_t), lw.v_sconv);
                    if (!st.ok()) return st;
                }

                {
                    const auto as = pack_sconv_lag_major_host(
                        ff.read_part_bytes(ff.require_tensor(p + "attn_sconv.weight", true), "data"), D);
                    lw.attn_sconv = FitqVramAllocator::resolve(w->slab_buffers_, lp.attn_sconv);
                    st = up.upload_host(as.data(), as.size() * sizeof(uint16_t), lw.attn_sconv);
                    if (!st.ok()) return st;
                    const auto ms = pack_sconv_lag_major_host(
                        ff.read_part_bytes(ff.require_tensor(p + "mlp_sconv.weight", true), "data"), D);
                    lw.mlp_sconv = FitqVramAllocator::resolve(w->slab_buffers_, lp.mlp_sconv);
                    st = up.upload_host(ms.data(), ms.size() * sizeof(uint16_t), lw.mlp_sconv);
                    if (!st.ok()) return st;
                }
                st = upload_exact_raw(ff.require_tensor(p + "mlp_norm.weight", true), lp.mlp_norm, &lw.mlp_norm);
                if (!st.ok()) return st;

                if (lp.is_core) {
                    for (int c = 0; c < 4; ++c) {
                        const std::string cp = p + "controllers." + kCtrlNames[c] + ".";
                        auto load_ctrl = [&](const char* suffix, const FitqVramAllocator::Handle& h,
                                             uint32_t rows, uint32_t cols, QuantWeightView* dst_a, QuantWeightView* dst_b) -> Status {
                            DeviceView dv;
                            Status cst = upload_exact_raw(ff.require_tensor(cp + suffix, true), h, &dv);
                            if (!cst.ok()) return cst;
                            QuantWeightView qv{};
                            qv.data       = dv;
                            qv.quant_kind = QuantKind::None;
                            qv.rows       = rows;
                            qv.cols       = cols;
                            *dst_a = qv;
                            *dst_b = qv;
                            return Status::Ok();
                        };
                        st = load_ctrl("down_weight", lp.ctrl_down[c], kGateRank, 2u * D,
                                       &lw.ctrl[c].down, &lw.ctrl_bf16[c].down);
                        if (!st.ok()) return st;
                        st = load_ctrl("gain_weight", lp.ctrl_gain[c], D, kGateRank,
                                       &lw.ctrl[c].gain, &lw.ctrl_bf16[c].gain);
                        if (!st.ok()) return st;
                        st = load_ctrl("forget_weight", lp.ctrl_forget[c], D, kGateRank,
                                       &lw.ctrl[c].forget, &lw.ctrl_bf16[c].forget);
                        if (!st.ok()) return st;
                    }
                }

                st = upload_exact_raw(ff.require_tensor(p + "mlp.gate.weight", true), lp.router_w, &lw.router_w);
                if (!st.ok()) return st;
                st = upload_exact_raw(ff.require_tensor(p + "mlp.gate.bias", true), lp.router_bias, &lw.router_bias);
                if (!st.ok()) return st;
            }

            st = upload_moe_plan(ff, up, w->slab_buffers_, lp.w13, &fl.w13);
            if (!st.ok()) return st;
            st = upload_moe_plan(ff, up, w->slab_buffers_, lp.w2, &fl.w2);
            if (!st.ok()) return st;
        }

        w->has_ctrl_bf16_ = true;

#if defined(POSIX_FADV_DONTNEED)
        (void)::posix_fadvise(sfd.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif

        *out = std::move(w);
        return Status::Ok();
    } catch (const std::exception& ex) {
        return Status::Err(ErrorCode::FormatError, std::string("FITQ load failed: ") + ex.what());
    }
}

Status DynamoWeightsVram::build_fitq_dflash_fp8_head(HipDevice& device,
                                                     HipStream& stream,
                                                     QuantWeightView* out,
                                                     const DynamoWeightsVram* ep_peer_weights,
                                                     HipDevice* ep_peer_device) const {
    if (!is_fitq_ || !fitq_globals_.unembed.valid() || out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "build_fitq_dflash_fp8_head: not a loaded FITQ bundle");
    }
    const auto& u = fitq_globals_.unembed;
    if (u.kind != FitqStorageKind::Plain8 || u.rot_out != 1u) {
        return Status::Err(ErrorCode::Unsupported, "build_fitq_dflash_fp8_head: requires plain8 rot_out=1 unembed");
    }

    const bool has_peer = (ep_world_ == 2u && ep_peer_weights != nullptr && ep_peer_device != nullptr &&
                           ep_peer_weights->is_fitq() && ep_peer_weights->fitq_globals().unembed.valid());
    const uint32_t total_rows = has_peer ? (u.rows + ep_peer_weights->fitq_globals().unembed.rows) : u.rows;

    if (!dflash_fp8_head_buf_.valid() || !dflash_fp8_scale_buf_.valid()) {
        const uint64_t fp8_bytes = static_cast<uint64_t>(total_rows) * u.cols;
        const uint64_t sc_bytes  = static_cast<uint64_t>(total_rows) * sizeof(float);
        Status st = device.alloc_device(fp8_bytes, &dflash_fp8_head_buf_);
        if (!st.ok()) return st;
        st = device.alloc_device(sc_bytes, &dflash_fp8_scale_buf_);
        if (!st.ok()) return st;

        st = device.set_current();
        if (!st.ok()) return st;
        kernels::launch_fitq_plain8_unrotate_to_fp8(
            stream.native_handle(),
            u.payload.dev_ptr,
            u.s_row.dev_ptr,
            u.sign_in.dev_ptr,
            dflash_fp8_head_buf_.dev_ptr(),
            dflash_fp8_scale_buf_.dev_ptr(),
            u.rows,
            u.cols,
            u.rot_in);
        st = stream.synchronize();
        if (!st.ok()) return st;

        if (has_peer) {
            const auto& u1 = ep_peer_weights->fitq_globals().unembed;
            st = ep_peer_device->set_current();
            if (!st.ok()) return st;
            auto* dst_fp8 = static_cast<uint8_t*>(dflash_fp8_head_buf_.dev_ptr()) +
                            static_cast<uint64_t>(u.rows) * u.cols;
            auto* dst_sc  = static_cast<float*>(dflash_fp8_scale_buf_.dev_ptr()) + u.rows;
            kernels::launch_fitq_plain8_unrotate_to_fp8(
                ep_peer_device->compute_stream().native_handle(),
                u1.payload.dev_ptr,
                u1.s_row.dev_ptr,
                u1.sign_in.dev_ptr,
                dst_fp8,
                dst_sc,
                u1.rows,
                u1.cols,
                u1.rot_in);
            st = ep_peer_device->compute_stream().synchronize();
            if (!st.ok()) return st;
            st = device.set_current();
            if (!st.ok()) return st;
        }
    }

    QuantWeightView q{};
    q.data       = dflash_fp8_head_buf_.view();
    q.scales     = dflash_fp8_scale_buf_.view();
    q.quant_kind = QuantKind::FP8_PerRow;
    q.rows       = total_rows;
    q.cols       = u.cols;
    *out = q;
    return Status::Ok();
}

} // namespace magneto
