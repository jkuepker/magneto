// models/inkling2/src/weights_vram.cpp — Streaming Discrete-VRAM `.dynamo` v1 Weight Bundle Loader
//
// Streams payloads from disk via POSIX `pread` into a single reusable 64 MiB `PinnedBuffer`
// (double-buffered into 2 x 32 MiB halves pipelined with `HipEvent`s) -> `transfer_stream().upload_async`
// into contiguous 256 B-aligned VRAM `DeviceBuffer` slabs. NEVER leaves `.dynamo` mmap-resident!

#include "weights_vram.hpp"
#include "inkling2/constants.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <sys/stat.h>
#include <unistd.h>

namespace magneto {
using namespace magneto::inkling2;

namespace {

inline constexpr uint64_t kTargetVramSlabBytes = 2ULL << 30; // ~2 GiB per contiguous VRAM slab
inline constexpr uint64_t kMinStagingBytes     = 64ULL << 10;

inline uint64_t align_up_u64(uint64_t v, uint64_t align) noexcept {
    return (v + align - 1ULL) & ~(align - 1ULL);
}

inline uint32_t load_le32_unaligned(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_le32_unaligned(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

bool read_exact_pread(int fd, void* dst, size_t len, off_t offset) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::pread(fd, p + done, len - done, offset + static_cast<off_t>(done));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

bool is_all_zero_32(const uint8_t b[32]) noexcept {
    uint8_t acc = 0;
    for (int i = 0; i < 32; ++i) acc |= b[i];
    return acc == 0;
}

bool is_mtp_tensor_name(std::string_view name) noexcept {
    return name.size() >= 4 && name.compare(0, 4, "mtp.") == 0;
}

std::string layer_prefix(uint32_t l) {
    return "layers." + std::to_string(l) + ".";
}

struct ScopedFd {
    int fd = -1;
    ~ScopedFd() noexcept {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    explicit ScopedFd(int f) noexcept : fd(f) {}
};

} // namespace

// ============================================================================
// Bit-Exact CPU P12_Lossless -> BF16 Unpacker
// ============================================================================
Status unpack_p12_to_bf16(const uint8_t* codes,
                          uint64_t codes_bytes,
                          const uint32_t* aux,
                          uint64_t aux_bytes,
                          uint32_t rows,
                          uint32_t cols,
                          uint16_t* out_bf16) noexcept {
    if (codes == nullptr || aux == nullptr || out_bf16 == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "unpack_p12_to_bf16: null pointer");
    }
    if (rows == 0 || cols == 0 || (cols % 8u) != 0 || cols > 65536u) {
        return Status::Err(ErrorCode::FormatError, "unpack_p12_to_bf16: invalid rows/cols");
    }

    const uint64_t row_code_bytes = (3ULL * static_cast<uint64_t>(cols)) / 2ULL;
    const uint64_t expected_codes = static_cast<uint64_t>(rows) * row_code_bytes;
    if (codes_bytes < expected_codes) {
        return Status::Err(ErrorCode::FormatError, "unpack_p12_to_bf16: codes buffer truncated");
    }
    if ((aux_bytes % sizeof(uint32_t)) != 0 ||
        aux_bytes < (static_cast<uint64_t>(rows) + 1ULL) * sizeof(uint32_t)) {
        return Status::Err(ErrorCode::FormatError, "unpack_p12_to_bf16: aux buffer truncated");
    }

    const uint64_t aux_words = aux_bytes / sizeof(uint32_t);
    const uint32_t sentinel  = aux[rows];
    if ((sentinel & 0xFFu) != 0u) {
        return Status::Err(ErrorCode::FormatError, "unpack_p12_to_bf16: malformed aux sentinel");
    }
    const uint32_t total_e = sentinel >> 8u;
    if (aux_words != static_cast<uint64_t>(rows) + 1ULL + static_cast<uint64_t>(total_e)) {
        return Status::Err(ErrorCode::FormatError, "unpack_p12_to_bf16: aux word count mismatch");
    }

    const uint32_t chunks = cols / 8u;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t desc  = aux[r];
        const uint32_t base  = desc & 0xFFu;
        const uint32_t start = desc >> 8u;
        const uint32_t end   = aux[r + 1u] >> 8u;
        if (base > 240u || start > end || end > total_e) {
            return Status::Err(ErrorCode::FormatError, "unpack_p12_to_bf16: invalid row base or escape range");
        }

        const uint32_t exp_add = base * 0x00800080u;
        const uint8_t* plane_a = codes + static_cast<uint64_t>(r) * row_code_bytes;
        const uint8_t* plane_b = plane_a + cols;
        uint16_t*      dst_row = out_bf16 + static_cast<uint64_t>(r) * cols;

        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t w0 = load_le32_unaligned(plane_a + static_cast<uint64_t>(c) * 8ULL);
            const uint32_t w1 = load_le32_unaligned(plane_a + static_cast<uint64_t>(c) * 8ULL + 4ULL);
            const uint32_t w2 = load_le32_unaligned(plane_b + static_cast<uint64_t>(c) * 4ULL);

            const uint32_t q0 = w0 & 0x87FF87FFu;
            const uint32_t q1 = w1 & 0x87FF87FFu;
            const uint32_t q2 = w2 & 0x87FF87FFu;
            const uint32_t q3 = ((w0 >> 11u) & 0x000F000Fu)
                              | ((w1 >>  7u) & 0x00F000F0u)
                              | ((w2 >>  3u) & 0x07000700u)
                              | ((w2 <<  1u) & 0x80008000u);

            auto* dst_bytes = reinterpret_cast<uint8_t*>(dst_row + static_cast<uint64_t>(c) * 8ULL);
            store_le32_unaligned(dst_bytes +  0, q0 + exp_add);
            store_le32_unaligned(dst_bytes +  4, q1 + exp_add);
            store_le32_unaligned(dst_bytes +  8, q2 + exp_add);
            store_le32_unaligned(dst_bytes + 12, q3 + exp_add);
        }

        for (uint32_t j = start; j < end; ++j) {
            const uint32_t esc = aux[static_cast<size_t>(rows) + 1u + j];
            const uint32_t col = esc >> 16u;
            if (col >= cols) {
                return Status::Err(ErrorCode::FormatError, "unpack_p12_to_bf16: escape col out of bounds");
            }
            dst_row[col] = static_cast<uint16_t>(esc & 0xFFFFu);
        }
    }

    return Status::Ok();
}

// ============================================================================
// DynamoWeightsVram
// ============================================================================
DynamoWeightsVram::~DynamoWeightsVram() = default;

const TensorEntry* DynamoWeightsVram::find_tensor(std::string_view name) const noexcept {
    auto it = tensor_index_.find(std::string(name));
    if (it == tensor_index_.end()) return nullptr;
    return &tensors_[it->second];
}

bool DynamoWeightsVram::resolve_quant_weight(const std::string& stem, QuantWeightView* out) const {
    const TensorEntry* w = find_tensor(stem + ".weight");
    if (!w) {
        w = find_tensor(stem);
    }
    if (!w || w->skipped_upload) return false;

    QuantWeightView q{};
    q.data        = w->data;
    q.scales      = w->aux; // P12_AUX or inline aux FP8 scales
    q.quant_kind  = static_cast<QuantKind>(w->desc.quant_kind);
    q.group_size  = w->desc.group_size;
    q.outer_denom = (w->desc.scalar_scale > 0.0f) ? w->desc.scalar_scale : kNvfp4OuterDenom;

    if (w->desc.ndim >= 2) {
        const uint32_t r_dim = (w->desc.ndim == 3) ? 1u : 0u;
        const uint32_t c_dim = r_dim + 1u;
        q.rows = static_cast<uint32_t>(w->desc.shape[r_dim]);
        q.cols = static_cast<uint32_t>(w->desc.shape[c_dim]);
        const DType dt = static_cast<DType>(w->desc.dtype);
        if (dt == DType::FP4_E2M1_PACKED) {
            q.cols *= 2u; // Storage packs 2 E2M1 nibbles per U8
        } else if (dt == DType::P12_CODES) {
            q.cols = (q.cols * 2u) / 3u; // Storage packs 3*K/2 bytes per row
        }
    }

    // Companion `.scale` / `.amax` tensors take precedence (also matches EXL3 `.dynamo` v1
    // packing where `.scale` holds svh and `.amax` holds suh); fall back to `.svh`/`.suh` if present.
    if (const TensorEntry* s = find_tensor(stem + ".scale"); s != nullptr && !s->skipped_upload) {
        q.scales = s->data;
    } else if (const TensorEntry* svh = find_tensor(stem + ".svh"); svh != nullptr && !svh->skipped_upload) {
        q.scales = svh->data;
    }

    if (const TensorEntry* a = find_tensor(stem + ".amax"); a != nullptr && !a->skipped_upload) {
        q.amax = a->data;
        if (a->desc.scalar_scale > 0.0f) {
            q.outer_denom = a->desc.scalar_scale;
        }
    } else if (const TensorEntry* suh = find_tensor(stem + ".suh"); suh != nullptr && !suh->skipped_upload) {
        q.amax = suh->data;
    }

    *out = q;
    return true;
}

Status DynamoWeightsVram::stream_upload_tensors(int fd,
                                                HipDevice& device,
                                                const WeightLoadOptions& opts,
                                                PinnedBuffer* staging_out) {
    struct UploadExtent {
        size_t   tensor_idx      = 0;
        bool     is_aux          = false;
        uint64_t file_rel_offset = 0;
        uint64_t byte_len        = 0;
        uint64_t expected_xxh64  = 0;
        size_t   slab_idx        = 0;
        uint64_t slab_offset     = 0;
    };

    std::vector<UploadExtent> extents;
    extents.reserve(tensors_.size() * 2);
    uint64_t total_payload_bytes = 0;

    for (size_t i = 0; i < tensors_.size(); ++i) {
        const auto& t = tensors_[i];
        if (t.skipped_upload) continue;
        if (t.desc.byte_length > 0) {
            extents.push_back(UploadExtent{
                i, false, t.desc.data_offset, t.desc.byte_length, t.desc.checksum_xxh64, 0, 0
            });
            total_payload_bytes += align_up_u64(t.desc.byte_length, kDeviceArenaAlign);
        }
        if (t.desc.aux_bytes > 0) {
            extents.push_back(UploadExtent{
                i, true, t.desc.aux_offset, t.desc.aux_bytes, 0ULL, 0, 0
            });
            total_payload_bytes += align_up_u64(t.desc.aux_bytes, kDeviceArenaAlign);
        }
    }

    // Sort by file offset ascending so NVMe `pread` streams strictly sequentially.
    std::sort(extents.begin(), extents.end(), [](const UploadExtent& a, const UploadExtent& b) {
        return a.file_rel_offset < b.file_rel_offset ||
               (a.file_rel_offset == b.file_rel_offset && a.byte_len < b.byte_len);
    });

    // Pack extents into contiguous 256 B-aligned VRAM slabs (~2 GiB each).
    std::vector<uint64_t> slab_sizes;
    uint64_t cur_cursor = 0;
    for (auto& ext : extents) {
        const uint64_t aligned_len = align_up_u64(ext.byte_len, kDeviceArenaAlign);
        if (cur_cursor > 0 && (cur_cursor + aligned_len) > kTargetVramSlabBytes) {
            slab_sizes.push_back(cur_cursor);
            cur_cursor = 0;
        }
        ext.slab_idx    = slab_sizes.size();
        ext.slab_offset = cur_cursor;
        cur_cursor     += aligned_len;
    }
    if (cur_cursor > 0) {
        slab_sizes.push_back(cur_cursor);
    }

    slab_buffers_.clear();
    slab_buffers_.resize(slab_sizes.size());
    for (size_t s = 0; s < slab_sizes.size(); ++s) {
        Status st = device.alloc_device(slab_sizes[s], &slab_buffers_[s]);
        if (!st.ok()) return st;
        vram_bytes_allocated_ += slab_sizes[s];
    }

    // Bind every uploaded tensor's data & aux DeviceViews into its VRAM slab.
    for (const auto& ext : extents) {
        DeviceView v = slab_buffers_[ext.slab_idx].view(ext.slab_offset, ext.byte_len);
        if (ext.is_aux) {
            tensors_[ext.tensor_idx].aux = v;
        } else {
            tensors_[ext.tensor_idx].data = v;
        }
    }

    // Allocate ONE reusable PinnedBuffer staging slab (default 64 MiB, safely within PinnedPool cap).
    uint64_t req_staging = (opts.staging_bytes >= kMinStagingBytes) ? opts.staging_bytes : (64ULL << 20);
    if (total_payload_bytes > 0) {
        req_staging = std::min(req_staging, align_up_u64(std::max(total_payload_bytes, kMinStagingBytes), 4096ULL));
    }
    const uint64_t pool_cap = device.pinned_pool().capacity_bytes();
    if (pool_cap > 0 && req_staging > pool_cap) {
        req_staging = std::max<uint64_t>(kMinStagingBytes, pool_cap / 2ULL);
    }
    req_staging = align_up_u64(req_staging, 4096ULL);

    Status st = device.alloc_pinned(req_staging, staging_out);
    if (!st.ok() && req_staging > (4ULL << 20)) {
        st = device.alloc_pinned(4ULL << 20, staging_out);
    }
    if (!st.ok()) return st;

    if (extents.empty()) {
        return Status::Ok();
    }

    HipStream& xfer = device.transfer_stream();

    // Double-buffer inside the single reusable PinnedBuffer (2 halves + 2 HipEvents) when large enough
    // so NVMe `pread` + optional XXH64 checksum overlaps PCIe `upload_async`!
    const uint64_t half_bytes = (staging_out->size() >= 2ULL * kMinStagingBytes)
        ? ((staging_out->size() / 2ULL) & ~4095ULL)
        : 0ULL;

    std::unique_ptr<HipEvent> ev[2];
    bool use_double_buf = false;
    if (half_bytes >= kMinStagingBytes) {
        if (HipEvent::create(false, &ev[0]).ok() && HipEvent::create(false, &ev[1]).ok()) {
            use_double_buf = true;
        }
    }

    const uint64_t chunk_cap = use_double_buf ? half_bytes : staging_out->size();
    bool slot_in_flight[2]   = {false, false};
    int  slot                = 0;

    // Ensure any in-flight async DMA completes before staging/slabs unwind on error paths.
    struct StreamSyncGuard {
        HipStream& s;
        bool       active = false;
        ~StreamSyncGuard() noexcept {
            if (active) (void)s.synchronize();
        }
    } sync_guard{xfer, false};

    for (const auto& ext : extents) {
        const DeviceView dst_view = ext.is_aux
            ? tensors_[ext.tensor_idx].aux
            : tensors_[ext.tensor_idx].data;
        const bool do_xxh = opts.verify_xxh64_checksums && !ext.is_aux && ext.expected_xxh64 != 0;
        model_detail::Xxh64Hasher hasher(0);

        uint64_t done = 0;
        while (done < ext.byte_len) {
            const uint64_t chunk = std::min(chunk_cap, ext.byte_len - done);
            if (use_double_buf && slot_in_flight[slot]) {
                st = ev[slot]->synchronize();
                if (!st.ok()) return st;
                slot_in_flight[slot] = false;
            }

            const uint64_t stage_off = use_double_buf ? (static_cast<uint64_t>(slot) * half_bytes) : 0ULL;
            PinnedView pv = staging_out->view(stage_off, chunk);

            const off_t file_off = static_cast<off_t>(header_.data_offset + ext.file_rel_offset + done);
            if (!read_exact_pread(fd, pv.host_ptr, static_cast<size_t>(chunk), file_off)) {
                return Status::Err(ErrorCode::IoError,
                                   std::string("pread failed while streaming tensor: ") +
                                       tensors_[ext.tensor_idx].desc.name);
            }

            if (do_xxh) {
                hasher.update(pv.host_ptr, static_cast<size_t>(chunk));
            }

            st = xfer.upload_async(pv, dst_view.slice(done, chunk), chunk);
            if (!st.ok()) return st;
            sync_guard.active = true;

            if (use_double_buf) {
                st = xfer.record_event(*ev[slot]);
                if (!st.ok()) return st;
                slot_in_flight[slot] = true;
                slot ^= 1;
            } else {
                st = xfer.synchronize();
                if (!st.ok()) return st;
                sync_guard.active = false;
            }

            done += chunk;
        }

        if (do_xxh) {
            const uint64_t got = hasher.finalize();
            if (got != ext.expected_xxh64) {
                return Status::Err(ErrorCode::FormatError,
                                   std::string("XXH64 checksum mismatch on tensor: ") +
                                       tensors_[ext.tensor_idx].desc.name);
            }
        }
    }

    sync_guard.active = false;
    return xfer.synchronize();
}

Status DynamoWeightsVram::resolve_all_tensors(HipDevice* device, const WeightLoadOptions& opts) {
    const DynamoModelDims& d = config_.dims;

    auto req_buf = [&](const std::string& name, DeviceView* dst) -> Status {
        const TensorEntry* e = find_tensor(name);
        if (!e || e->skipped_upload) {
            if (!opts.require_complete_graph) return Status::Ok();
            return Status::Err(ErrorCode::FormatError, "Missing mandatory tensor: " + name);
        }
        *dst = e->data;
        return Status::Ok();
    };

    auto req_qw = [&](const std::string& stem, QuantWeightView* dst) -> Status {
        if (!resolve_quant_weight(stem, dst)) {
            if (!opts.require_complete_graph) return Status::Ok();
            return Status::Err(ErrorCode::FormatError, "Missing mandatory quantized weight: " + stem);
        }
        return Status::Ok();
    };

    // 1. Global tensors
    Status st;
    if (!(st = req_buf("embed.weight", &globals_.embed)).ok()) return st;
    if (!(st = req_buf("embed_norm.weight", &globals_.embed_norm)).ok()) return st;
    if (!(st = req_buf("norm.weight", &globals_.norm)).ok()) return st;
    if (!(st = req_qw("unembed", &globals_.unembed)).ok()) return st;

    // Optional exact FP8 HeadScreen
    if (config_.has_head_screen()) {
        const TensorEntry* sf = find_tensor("unembed.screen_fp8");
        const TensorEntry* ss = find_tensor("unembed.screen_scale");
        const TensorEntry* se = find_tensor("unembed.screen_err_l2");
        if (sf && ss && se && !sf->skipped_upload) {
            globals_.has_head_screen = true;
            globals_.screen_fp8      = sf->data;
            globals_.screen_scale    = ss->data;
            globals_.screen_err_l2   = se->data;
        } else if (opts.require_complete_graph) {
            return Status::Err(ErrorCode::FormatError,
                               "kFlagHasHeadScreen set but unembed.screen_{fp8,scale,err_l2} missing");
        }
    }

    // AttnRes queries
    globals_.attn_queries.resize(d.num_layers > 0 ? d.num_layers - 1 : 0);
    for (uint32_t i = 0; i + 1 < d.num_layers; ++i) {
        if (!(st = req_buf("attn_res.attn_queries." + std::to_string(i),
                           &globals_.attn_queries[i])).ok()) {
            return st;
        }
    }
    globals_.mlp_queries.resize(d.num_layers);
    for (uint32_t i = 0; i < d.num_layers; ++i) {
        if (!(st = req_buf("attn_res.mlp_queries." + std::to_string(i),
                           &globals_.mlp_queries[i])).ok()) {
            return st;
        }
    }
    if (!(st = req_buf("attn_res.output_query", &globals_.output_query)).ok()) return st;

    // 2. Per-layer tensors (0..num_layers-1)
    layers_.clear();
    layers_.resize(d.num_layers);
    const bool split_attn = config_.split_sensitive_attn();

    for (uint32_t l = 0; l < d.num_layers; ++l) {
        LayerWeights& lw = layers_[l];
        lw.layer_idx       = l;
        lw.is_full_layer   = (((d.local_layer_mask >> l) & 1u) == 0u);
        lw.is_core_layer   = (l >= d.core_start && l < d.core_end);
        lw.split_sensitive = split_attn;

        const std::string p = layer_prefix(l);

        if (split_attn) {
            if (!(st = req_qw(p + "attn.in_proj_main", &lw.in_proj_main)).ok()) return st;
            if (!(st = req_qw(p + "attn.wr_du", &lw.wr_du)).ok()) return st;
            if (!(st = req_qw(p + "attn.sink_proj", &lw.sink_proj)).ok()) return st;
            if (lw.is_full_layer) {
                if (!(st = req_qw(p + "attn.kv_taps", &lw.kv_taps)).ok()) return st;
            }
        } else {
            if (!(st = req_qw(p + "attn.in_proj", &lw.in_proj)).ok()) return st;
        }

        if (!(st = req_qw(p + "attn.wo_ud", &lw.wo_ud)).ok()) return st;
        if (!(st = req_buf(p + "attn.q_l2_clip", &lw.q_l2_clip)).ok()) return st;
        if (!(st = req_buf(p + "attn.rel_l2_clip", &lw.rel_l2_clip)).ok()) return st;
        if (!(st = req_buf(p + "attn.rel_proj_t", &lw.rel_proj_t)).ok()) return st;

        if (lw.is_full_layer) {
            if (!(st = req_buf(p + "attn.q_norm", &lw.q_norm)).ok()) return st;
            if (!(st = req_buf(p + "attn.k_norm", &lw.k_norm)).ok()) return st;
            if (!(st = req_buf(p + "attn.v_norm", &lw.v_norm)).ok()) return st;
            if (!(st = req_buf(p + "attn.k_sconv_static", &lw.k_sconv)).ok()) return st;
            if (!(st = req_buf(p + "attn.v_sconv_static", &lw.v_sconv)).ok()) return st;
        } else {
            if (!(st = req_buf(p + "attn.norm", &lw.attn_norm)).ok()) return st;
            if (!(st = req_buf(p + "attn.k_sconv", &lw.k_sconv)).ok()) return st;
            if (!(st = req_buf(p + "attn.v_sconv", &lw.v_sconv)).ok()) return st;
        }

        if (!(st = req_buf(p + "attn_sconv", &lw.attn_sconv)).ok()) return st;
        if (!(st = req_buf(p + "mlp_sconv", &lw.mlp_sconv)).ok()) return st;
        if (!(st = req_buf(p + "mlp_norm", &lw.mlp_norm)).ok()) return st;

        if (lw.is_core_layer) {
            if (!(st = req_buf(p + "loop_msg_queries", &lw.loop_msg_queries)).ok()) return st;
            static constexpr const char* kCtrlNames[4] = {"attn", "k", "v", "mlp"};
            for (int c = 0; c < 4; ++c) {
                const std::string cp = p + "ctrl." + kCtrlNames[c] + ".";
                if (!(st = req_qw(cp + "down", &lw.ctrl[c].down)).ok()) return st;
                if (!(st = req_qw(cp + "gain", &lw.ctrl[c].gain)).ok()) return st;
                if (!(st = req_qw(cp + "forget", &lw.ctrl[c].forget)).ok()) return st;
            }
        }

        if (!(st = req_buf(p + "mlp.router.weight", &lw.router_w)).ok()) return st;
        if (!(st = req_buf(p + "mlp.router.bias", &lw.router_bias)).ok()) return st;
        if (const TensorEntry* perm = find_tensor(p + "mlp.expert_perm"); perm != nullptr && !perm->skipped_upload) {
            lw.expert_perm = perm->data;
        }
        if (!(st = req_qw(p + "mlp.w13", &lw.w13)).ok()) return st;
        if (!(st = req_qw(p + "mlp.w2", &lw.w2)).ok()) return st;
    }

    // Pack contiguous [core_len, 4, hidden_size] F32 view in VRAM for single-launch LoopMsgPreDispatch.
    const uint32_t core_len         = d.core_end - d.core_start;
    const uint64_t single_msg_bytes = 4ULL * static_cast<uint64_t>(d.hidden_size) * sizeof(float);
    bool all_core_msgs_present      = (device != nullptr && core_len > 0);
    for (uint32_t i = 0; all_core_msgs_present && i < core_len; ++i) {
        const auto& v = layers_[d.core_start + i].loop_msg_queries;
        if (!v.valid() || v.size < single_msg_bytes) {
            all_core_msgs_present = false;
        }
    }
    if (all_core_msgs_present) {
        bool already_contiguous = true;
        const auto& first_v = layers_[d.core_start].loop_msg_queries;
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(first_v.dev_ptr);
        for (uint32_t i = 1; i < core_len; ++i) {
            const auto& v = layers_[d.core_start + i].loop_msg_queries;
            if (reinterpret_cast<uintptr_t>(v.dev_ptr) != base_addr + static_cast<uintptr_t>(i) * single_msg_bytes) {
                already_contiguous = false;
                break;
            }
        }
        const uint64_t total_msg_bytes = static_cast<uint64_t>(core_len) * single_msg_bytes;
        if (already_contiguous) {
            globals_.all_loop_msg_queries = DeviceView{first_v.dev_ptr, total_msg_bytes};
        } else {
            st = device->alloc_device(total_msg_bytes, &loop_msg_packed_buf_);
            if (!st.ok()) return st;
            vram_bytes_allocated_ += total_msg_bytes;
            HipStream& xfer = device->transfer_stream();
            for (uint32_t i = 0; i < core_len; ++i) {
                st = xfer.copy_d2d_async(
                    layers_[d.core_start + i].loop_msg_queries.slice(0, single_msg_bytes),
                    loop_msg_packed_buf_.view(static_cast<uint64_t>(i) * single_msg_bytes, single_msg_bytes),
                    single_msg_bytes);
                if (!st.ok()) return st;
            }
            st = xfer.synchronize();
            if (!st.ok()) return st;
            globals_.all_loop_msg_queries = loop_msg_packed_buf_.view();
        }
    }

    // 3. Optional legacy DSpark MTP7 Drafter weights (skipped cleanly when skip_unused_mtp == true)
    dspark_ = DSparkWeights{};
    if (config_.has_dspark() && !opts.skip_unused_mtp) {
        dspark_.tier = config_.draft_tier;
        if (!(st = req_buf("mtp.fuse_alpha", &dspark_.fuse_alpha)).ok()) return st;
        if (!(st = req_buf("mtp.mask_embed", &dspark_.mask_embed)).ok()) return st;
        if (!(st = req_buf("mtp.norm", &dspark_.norm)).ok()) return st;

        for (uint32_t i = 0; i < kDsparkNumLayers; ++i) {
            const std::string mp = "mtp.layers." + std::to_string(i) + ".";
            auto& dl = dspark_.layers[i];
            if (!(st = req_buf(mp + "input_norm", &dl.input_norm)).ok()) return st;
            if (!(st = req_buf(mp + "post_attn_norm", &dl.post_attn_norm)).ok()) return st;
            if (!(st = req_buf(mp + "dflare_norm", &dl.dflare_norm)).ok()) return st;
            if (!(st = req_buf(mp + "attn.q_norm", &dl.q_norm)).ok()) return st;
            if (!(st = req_buf(mp + "attn.k_norm", &dl.k_norm)).ok()) return st;
            if (!(st = req_buf(mp + "attn.k_norm_ctx", &dl.k_norm_ctx)).ok()) return st;
            if (!(st = req_qw(mp + "attn.qkv", &dl.qkv)).ok()) return st;
            if (!(st = req_qw(mp + "attn.ctx_kv", &dl.ctx_kv)).ok()) return st;
            if (!(st = req_qw(mp + "attn.o_proj", &dl.o_proj)).ok()) return st;
            if (!(st = req_qw(mp + "mlp.gate_up", &dl.gate_up)).ok()) return st;
            if (!(st = req_qw(mp + "mlp.down", &dl.down)).ok()) return st;
        }

        if (!(st = req_buf("mtp.markov.dflare_norm", &dspark_.markov_dflare_norm)).ok()) return st;
        if (!(st = req_buf("mtp.markov.w1", &dspark_.markov_w1)).ok()) return st;
        if (!(st = req_buf("mtp.markov.rnn_proj.weight", &dspark_.markov_rnn_proj_w)).ok()) return st;
        if (!(st = req_buf("mtp.markov.rnn_proj.bias", &dspark_.markov_rnn_proj_b)).ok()) return st;
        if (config_.has_folded_markov()) {
            if (!(st = req_buf("mtp.markov.fold_w", &dspark_.markov_fold_w)).ok()) return st;
            if (!(st = req_buf("mtp.markov.fold_b", &dspark_.markov_fold_b)).ok()) return st;
        }

        if (dspark_.tier == DraftWeightTier::NVFP4_Sidecar) {
            if (!resolve_quant_weight("mtp.draft_unembed", &dspark_.draft_unembed)) {
                if (opts.require_complete_graph) {
                    return Status::Err(ErrorCode::FormatError,
                                       "DraftWeightTier::NVFP4_Sidecar requires mtp.draft_unembed.*");
                }
                dspark_.draft_unembed = globals_.unembed;
            }
        } else {
            if (!resolve_quant_weight("mtp.draft_unembed", &dspark_.draft_unembed)) {
                dspark_.draft_unembed = globals_.unembed;
            }
        }
        dspark_.loaded = true;
    }

    return Status::Ok();
}

Status DynamoWeightsVram::unpack_loop_controllers_bf16(int fd, HipDevice& device, PinnedBuffer& staging) {
    const DynamoModelDims& d = config_.dims;
    static constexpr const char* kCtrlNames[4] = {"attn", "k", "v", "mlp"};
    static constexpr const char* kMatNames[3]  = {"down", "gain", "forget"};

    struct UnpackJob {
        uint32_t           layer_idx   = 0;
        uint32_t           stream_idx  = 0;
        uint32_t           mat_idx     = 0;
        const TensorEntry* entry       = nullptr;
        uint32_t           rows        = 0;
        uint32_t           cols        = 0;
        uint64_t           bf16_bytes  = 0;
        uint64_t           vram_offset = 0;
    };

    std::vector<UnpackJob> jobs;
    uint64_t total_vram_bytes = 0;
    bool all_core_bf16 = (d.core_end > d.core_start);

    auto get_ctrl_mat = [](LoopControllerWeights& cw, uint32_t mat_idx) -> QuantWeightView& {
        if (mat_idx == 0) return cw.down;
        if (mat_idx == 1) return cw.gain;
        return cw.forget;
    };

    for (uint32_t l = d.core_start; l < d.core_end; ++l) {
        LayerWeights& lw = layers_[l];
        const std::string p = layer_prefix(l);
        for (uint32_t c = 0; c < 4u; ++c) {
            const std::string cp = p + "ctrl." + kCtrlNames[c] + ".";
            for (uint32_t m = 0; m < 3u; ++m) {
                const QuantWeightView& orig = get_ctrl_mat(lw.ctrl[c], m);
                QuantWeightView& dst_bf16   = get_ctrl_mat(lw.ctrl_bf16[c], m);
                if (!orig.data.valid()) {
                    all_core_bf16 = false;
                    continue;
                }
                if (orig.quant_kind == QuantKind::None) {
                    // Already BF16: alias directly with zero extra VRAM!
                    dst_bf16 = orig;
                } else if (orig.quant_kind == QuantKind::P12_Lossless) {
                    const TensorEntry* te = find_tensor(cp + kMatNames[m] + ".weight");
                    if (!te) te = find_tensor(cp + kMatNames[m]);
                    if (!te || te->desc.byte_length == 0 || te->desc.aux_bytes == 0 ||
                        orig.rows == 0 || orig.cols == 0) {
                        all_core_bf16 = false;
                        continue;
                    }
                    const uint64_t raw_bytes = static_cast<uint64_t>(orig.rows) * orig.cols * sizeof(uint16_t);
                    jobs.push_back(UnpackJob{l, c, m, te, orig.rows, orig.cols, raw_bytes, total_vram_bytes});
                    total_vram_bytes += align_up_u64(raw_bytes, kDeviceArenaAlign);
                } else {
                    // Other quantization (e.g. FP8_PerRow): keep ctrl_bf16 unset, original ctrl intact.
                    all_core_bf16 = false;
                }
            }
        }
    }

    if (jobs.empty()) {
        has_ctrl_bf16_ = all_core_bf16;
        return Status::Ok();
    }

    Status st = device.alloc_device(total_vram_bytes, &ctrl_bf16_buf_);
    if (!st.ok()) return st;
    vram_bytes_allocated_ += total_vram_bytes;

    HipStream& xfer = device.transfer_stream();
    std::vector<uint8_t>  codes_host;
    std::vector<uint32_t> aux_host;

    uint64_t stage_cur = 0;
    auto flush_staging = [&]() -> Status {
        if (stage_cur == 0) return Status::Ok();
        Status fst = xfer.synchronize();
        stage_cur = 0;
        return fst;
    };

    for (const auto& j : jobs) {
        codes_host.resize(static_cast<size_t>(j.entry->desc.byte_length));
        if (!read_exact_pread(fd, codes_host.data(), codes_host.size(),
                              static_cast<off_t>(header_.data_offset + j.entry->desc.data_offset))) {
            return Status::Err(ErrorCode::IoError,
                               std::string("Failed to pread P12 ctrl codes: ") + j.entry->desc.name);
        }

        if ((j.entry->desc.aux_bytes % sizeof(uint32_t)) != 0) {
            return Status::Err(ErrorCode::FormatError,
                               std::string("Unaligned P12 ctrl aux bytes: ") + j.entry->desc.name);
        }
        aux_host.resize(static_cast<size_t>(j.entry->desc.aux_bytes / sizeof(uint32_t)));
        if (!read_exact_pread(fd, aux_host.data(), static_cast<size_t>(j.entry->desc.aux_bytes),
                              static_cast<off_t>(header_.data_offset + j.entry->desc.aux_offset))) {
            return Status::Err(ErrorCode::IoError,
                               std::string("Failed to pread P12 ctrl aux: ") + j.entry->desc.name);
        }

        const uint64_t aligned_bytes = align_up_u64(j.bf16_bytes, kDeviceArenaAlign);
        if (aligned_bytes <= staging.size()) {
            if (stage_cur + aligned_bytes > staging.size()) {
                st = flush_staging();
                if (!st.ok()) return st;
            }
            PinnedView pv = staging.view(stage_cur, j.bf16_bytes);
            st = unpack_p12_to_bf16(codes_host.data(), codes_host.size(),
                                    aux_host.data(), j.entry->desc.aux_bytes,
                                    j.rows, j.cols, pv.as<uint16_t>());
            if (!st.ok()) return st;

            DeviceView dst_v = ctrl_bf16_buf_.view(j.vram_offset, j.bf16_bytes);
            st = xfer.upload_async(pv, dst_v, j.bf16_bytes);
            if (!st.ok()) return st;
            stage_cur += aligned_bytes;

            QuantWeightView& out_qw = get_ctrl_mat(layers_[j.layer_idx].ctrl_bf16[j.stream_idx], j.mat_idx);
            out_qw             = QuantWeightView{};
            out_qw.data        = dst_v;
            out_qw.quant_kind  = QuantKind::None;
            out_qw.rows        = j.rows;
            out_qw.cols        = j.cols;
            out_qw.group_size  = 0;
            out_qw.outer_denom = 1.0f;
        } else {
            // Fallback when test staging buffer is smaller than a single unpacked controller matrix
            st = flush_staging();
            if (!st.ok()) return st;
            std::vector<uint16_t> tmp_bf16(static_cast<size_t>(j.rows) * j.cols);
            st = unpack_p12_to_bf16(codes_host.data(), codes_host.size(),
                                    aux_host.data(), j.entry->desc.aux_bytes,
                                    j.rows, j.cols, tmp_bf16.data());
            if (!st.ok()) return st;

            DeviceView dst_v = ctrl_bf16_buf_.view(j.vram_offset, j.bf16_bytes);
            const auto* src_bytes = reinterpret_cast<const uint8_t*>(tmp_bf16.data());
            uint64_t done = 0;
            while (done < j.bf16_bytes) {
                const uint64_t chunk = std::min(staging.size(), j.bf16_bytes - done);
                std::memcpy(staging.host_ptr(), src_bytes + done, static_cast<size_t>(chunk));
                st = xfer.upload_async(staging.view(0, chunk), dst_v.slice(done, chunk), chunk);
                if (!st.ok()) return st;
                st = xfer.synchronize();
                if (!st.ok()) return st;
                done += chunk;
            }

            QuantWeightView& out_qw = get_ctrl_mat(layers_[j.layer_idx].ctrl_bf16[j.stream_idx], j.mat_idx);
            out_qw             = QuantWeightView{};
            out_qw.data        = dst_v;
            out_qw.quant_kind  = QuantKind::None;
            out_qw.rows        = j.rows;
            out_qw.cols        = j.cols;
            out_qw.group_size  = 0;
            out_qw.outer_denom = 1.0f;
        }
    }

    st = flush_staging();
    if (!st.ok()) return st;

    has_ctrl_bf16_ = all_core_bf16;
    return Status::Ok();
}

Status DynamoWeightsVram::load(const std::string& path,
                               HipDevice* device,
                               const WeightLoadOptions& opts,
                               std::unique_ptr<DynamoWeightsVram>* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "DynamoWeightsVram::load: null out pointer");
    }

    // Auto-detect native FITQ v1.0 container (either a `.fitq` file, a directory containing a `.fitq`
    // checkpoint, or any file starting with magic bytes "FITQ").
    {
        std::error_code ec;
        bool looks_fitq = std::filesystem::is_directory(path, ec);
        if (!looks_fitq && path.size() >= 5 && path.compare(path.size() - 5, 5, ".fitq") == 0) {
            looks_fitq = true;
        }
        if (!looks_fitq) {
            int probe_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (probe_fd >= 0) {
                char magic[4]{};
                if (::pread(probe_fd, magic, 4, 0) == 4 &&
                    magic[0] == 'F' && magic[1] == 'I' && magic[2] == 'T' && magic[3] == 'Q') {
                    looks_fitq = true;
                }
                ::close(probe_fd);
            }
        }
        if (looks_fitq) {
            return DynamoWeightsVram::load_fitq(path, device, opts, out);
        }
    }

    ScopedFd sfd(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (sfd.fd < 0) {
        return Status::Err(ErrorCode::IoError,
                           "Failed to open .dynamo bundle: " + path + " (" + std::strerror(errno) + ")");
    }
#if defined(POSIX_FADV_SEQUENTIAL)
    (void)::posix_fadvise(sfd.fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif

    struct stat sb{};
    if (::fstat(sfd.fd, &sb) != 0) {
        return Status::Err(ErrorCode::IoError, "fstat failed on .dynamo bundle: " + path);
    }
    const uint64_t file_size = static_cast<uint64_t>(sb.st_size);
    if (file_size < kDynamoHeaderBytes) {
        return Status::Err(ErrorCode::FormatError, "File smaller than 4096 B DynamoHeader: " + path);
    }

    auto w = std::make_unique<DynamoWeightsVram>();
    if (!read_exact_pread(sfd.fd, &w->header_, sizeof(DynamoHeader), 0)) {
        return Status::Err(ErrorCode::IoError, "Failed to read DynamoHeader from: " + path);
    }

    Status st = ModelConfig::from_header(w->header_, opts.require_exact_inkling2_dims, &w->config_);
    if (!st.ok()) return st;

    if (w->header_.total_file_bytes > file_size) {
        return Status::Err(ErrorCode::FormatError, "Truncated .dynamo bundle (total_file_bytes > file_size)");
    }
    if ((w->header_.data_bytes % kDynamoPageAlign) != 0) {
        return Status::Err(ErrorCode::FormatError, "DynamoHeader::data_bytes must be 16 KiB-aligned");
    }
    if (w->header_.table_bytes != static_cast<uint64_t>(w->header_.num_tensors) * sizeof(DynamoTensorDesc)) {
        return Status::Err(ErrorCode::FormatError, "DynamoHeader::table_bytes mismatch");
    }
    if (w->header_.table_offset < kDynamoHeaderBytes ||
        w->header_.table_offset + w->header_.table_bytes > w->header_.data_offset) {
        return Status::Err(ErrorCode::FormatError, "Tensor table overlaps header or data slab");
    }
    if (opts.require_nonzero_blake3 && is_all_zero_32(w->header_.model_fp_blake3)) {
        return Status::Err(ErrorCode::FormatError, "DynamoHeader::model_fp_blake3 is all zeros");
    }

    std::vector<DynamoTensorDesc> descs(w->header_.num_tensors);
    if (w->header_.table_bytes > 0) {
        if (!read_exact_pread(sfd.fd, descs.data(), static_cast<size_t>(w->header_.table_bytes),
                              static_cast<off_t>(w->header_.table_offset))) {
            return Status::Err(ErrorCode::IoError, "Failed to read DynamoTensorDesc table");
        }
    }

    if (w->header_.json_meta_bytes > 0) {
        if (w->header_.json_meta_offset < kDynamoHeaderBytes ||
            w->header_.json_meta_offset + w->header_.json_meta_bytes > w->header_.data_offset) {
            return Status::Err(ErrorCode::FormatError, "JSON metadata out of bounds");
        }
        w->json_meta_.resize(static_cast<size_t>(w->header_.json_meta_bytes));
        if (!read_exact_pread(sfd.fd, w->json_meta_.data(), w->json_meta_.size(),
                              static_cast<off_t>(w->header_.json_meta_offset))) {
            return Status::Err(ErrorCode::IoError, "Failed to read JSON metadata");
        }
    }

    w->tensors_.reserve(descs.size());
    w->tensor_index_.reserve(descs.size() * 2 + 1);
    for (size_t i = 0; i < descs.size(); ++i) {
        const auto& td = descs[i];
        if (::strnlen(td.name, kDynamoNameMax) == kDynamoNameMax || td.name[0] == '\0') {
            return Status::Err(ErrorCode::FormatError, "Malformed or empty tensor name in table");
        }
        if (td.byte_length > 0) {
            if ((td.data_offset % kDynamoTensorAlign) != 0) {
                return Status::Err(ErrorCode::FormatError,
                                   std::string("Tensor data_offset not 128 B aligned: ") + td.name);
            }
            if (td.data_offset > w->header_.data_bytes ||
                td.byte_length > w->header_.data_bytes - td.data_offset) {
                return Status::Err(ErrorCode::FormatError,
                                   std::string("Tensor payload exceeds data_bytes: ") + td.name);
            }
        }
        if (td.aux_bytes > 0) {
            if (td.aux_offset > w->header_.data_bytes ||
                td.aux_bytes > w->header_.data_bytes - td.aux_offset) {
                return Status::Err(ErrorCode::FormatError,
                                   std::string("Tensor aux exceeds data_bytes: ") + td.name);
            }
        }

        TensorEntry entry{};
        entry.desc           = td;
        entry.skipped_upload = opts.skip_unused_mtp && is_mtp_tensor_name(td.name);
        if (entry.skipped_upload) {
            w->skipped_mtp_bytes_ += td.byte_length + td.aux_bytes;
        }

        auto [it, inserted] = w->tensor_index_.emplace(std::string(td.name), w->tensors_.size());
        if (!inserted) {
            return Status::Err(ErrorCode::FormatError,
                               std::string("Duplicate tensor name in .dynamo bundle: ") + td.name);
        }
        w->tensors_.push_back(std::move(entry));
    }

    if (device != nullptr) {
        PinnedBuffer staging;
        st = w->stream_upload_tensors(sfd.fd, *device, opts, &staging);
        if (!st.ok()) return st;

        st = w->resolve_all_tensors(device, opts);
        if (!st.ok()) return st;

        if (opts.unpack_ctrl_bf16) {
            st = w->unpack_loop_controllers_bf16(sfd.fd, *device, staging);
            if (!st.ok()) return st;
        }
        // `staging` releases 64 MiB back to PinnedPool immediately on scope exit.
    } else {
        // CPU-only inspection mode: optional streaming XXH64 checksum verification (ZERO mmap!)
        if (opts.verify_xxh64_checksums) {
            constexpr size_t kCpuBufBytes = 4ULL << 20;
            std::vector<uint8_t> buf(kCpuBufBytes);
            for (const auto& t : w->tensors_) {
                if (t.skipped_upload || t.desc.checksum_xxh64 == 0 || t.desc.byte_length == 0) continue;
                model_detail::Xxh64Hasher hasher(0);
                uint64_t done = 0;
                while (done < t.desc.byte_length) {
                    const size_t chunk = static_cast<size_t>(
                        std::min<uint64_t>(kCpuBufBytes, t.desc.byte_length - done));
                    if (!read_exact_pread(sfd.fd, buf.data(), chunk,
                                          static_cast<off_t>(w->header_.data_offset + t.desc.data_offset + done))) {
                        return Status::Err(ErrorCode::IoError,
                                           std::string("pread failed during XXH64 check: ") + t.desc.name);
                    }
                    hasher.update(buf.data(), chunk);
                    done += chunk;
                }
                if (hasher.finalize() != t.desc.checksum_xxh64) {
                    return Status::Err(ErrorCode::FormatError,
                                       std::string("XXH64 checksum mismatch on tensor: ") + t.desc.name);
                }
            }
        }
        st = w->resolve_all_tensors(nullptr, opts);
        if (!st.ok()) return st;
    }

#if defined(POSIX_FADV_DONTNEED)
    // Advise Linux kernel to drop .dynamo pages from host page cache once uploaded to VRAM.
    (void)::posix_fadvise(sfd.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif

    *out = std::move(w);
    return Status::Ok();
}

} // namespace magneto
