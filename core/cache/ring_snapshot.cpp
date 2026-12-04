// src/cache/ring_snapshot.cpp — Discrete-VRAM Canonicalized Prompt-Boundary Leaf Ring Snapshots
// (40 SWA-1024 rings + 48x4 Short-Conv rings + DFlash2 / DSpark draft rings + full_hot_bf16).
//
// ZERO host_ptr derefs on GPU slabs, ZERO GCD!
// Supports:
//   1. Optional GPU kernel hooks (`RingTransferHooks::unroll_gpu` / `reroll_gpu`, wired in Wave 2
//      from `KernelRegistry::launch_kv_ring_unroll` / `reroll`).
//   2. Default discrete-VRAM 2-segment `download_async` / `upload_async` batched through bounded
//      `PinnedView` staging.

#include "cache_internal.hpp"
#include "kv_pool_views.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace magneto::cache {

namespace {

// Batches multiple VRAM -> host D2H transfers through a single bounded PinnedView staging slab.
// When `staging.size >= 8 MiB` and `HipEvent` is supported, splits `staging` into two equal halves
// (e.g., 2 x 32 MiB) so PCIe DMA into half `b^1` overlaps 100% with CPU `memcpy` out of half `b`!
class PinnedBatchDownloader {
public:
    PinnedBatchDownloader(HipStream& stream,
                          const PinnedView& staging,
                          HipEvent* ext_ev0 = nullptr,
                          HipEvent* ext_ev1 = nullptr) noexcept
        : stream_(stream), staging_(staging) {
        if (staging_.valid() && staging_.size >= (8ULL << 20)) {
            const uint64_t half = (staging_.size / 2ULL) & ~(kSsdFileAlign - 1ULL);
            if (half > 0 && half * 2ULL <= staging_.size) {
                if (ext_ev0 != nullptr && ext_ev1 != nullptr) {
                    ev_ptr_[0]       = ext_ev0;
                    ev_ptr_[1]       = ext_ev1;
                    half_size_       = half;
                    double_buffered_ = true;
                } else {
                    std::unique_ptr<HipEvent> e0, e1;
                    if (HipEvent::create(false, &e0).ok() && HipEvent::create(false, &e1).ok()) {
                        owned_ev_[0]     = std::move(e0);
                        owned_ev_[1]     = std::move(e1);
                        ev_ptr_[0]       = owned_ev_[0].get();
                        ev_ptr_[1]       = owned_ev_[1].get();
                        half_size_       = half;
                        double_buffered_ = true;
                    }
                }
            }
        }
        if (!double_buffered_) {
            half_size_ = staging_.size;
        }
    }

    Status enqueue_d2h(const DeviceView& src_dev,
                       uint64_t src_off,
                       uint8_t* host_dst,
                       uint64_t bytes) {
        if (bytes == 0) return Status::Ok();
        if (!src_dev.valid() || host_dst == nullptr || !staging_.valid()) {
            return Status::Err(ErrorCode::InvalidArgument, "PinnedBatchDownloader: invalid buffer");
        }
        if (src_off > src_dev.size || bytes > src_dev.size - src_off) {
            return Status::Err(ErrorCode::InvalidArgument, "PinnedBatchDownloader: source slice out of bounds");
        }

        uint64_t rem = bytes;
        uint64_t off = src_off;
        uint8_t* dst = host_dst;
        while (rem > 0) {
            if (cursor_[cur_] == half_size_) {
                Status st = rotate_buffer();
                if (!st.ok()) return st;
            }
            const uint64_t avail = half_size_ - cursor_[cur_];
            const uint64_t chunk = std::min(rem, avail);
            const uint64_t stage_off = static_cast<uint64_t>(cur_) * half_size_ + cursor_[cur_];

            Status st = stream_.download_async(src_dev.slice(off, chunk),
                                               staging_.slice(stage_off, chunk),
                                               chunk);
            if (!st.ok()) return st;

            pending_[cur_].push_back(PendingCopy{stage_off, dst, chunk});
            cursor_[cur_] += chunk;
            off           += chunk;
            dst           += chunk;
            rem           -= chunk;
        }
        return Status::Ok();
    }

    // Explicit 2-segment ring unroll: copies chronological rows `[prompt_len - active_rows .. prompt_len)`
    // from VRAM `[ring_cap, row_bytes]` ring into contiguous host `dst_canonical`.
    Status enqueue_ring_2d_unroll(const DeviceView& src_ring,
                                  uint32_t ring_cap,
                                  uint32_t prompt_len,
                                  uint32_t active_rows,
                                  uint64_t row_bytes,
                                  uint8_t* dst_canonical) {
        if (active_rows == 0 || row_bytes == 0 || ring_cap == 0) return Status::Ok();
        const uint32_t start_pos  = prompt_len - active_rows;
        const uint32_t src_idx    = start_pos % ring_cap;
        const uint32_t first_rows = std::min(active_rows, ring_cap - src_idx);
        const uint64_t first_bytes = static_cast<uint64_t>(first_rows) * row_bytes;

        Status st = enqueue_d2h(src_ring,
                                static_cast<uint64_t>(src_idx) * row_bytes,
                                dst_canonical,
                                first_bytes);
        if (!st.ok()) return st;

        const uint32_t rem_rows = active_rows - first_rows;
        if (rem_rows > 0) {
            const uint64_t rem_bytes = static_cast<uint64_t>(rem_rows) * row_bytes;
            st = enqueue_d2h(src_ring, 0ULL, dst_canonical + first_bytes, rem_bytes);
            if (!st.ok()) return st;
        }
        return Status::Ok();
    }

    Status flush() {
        if (!double_buffered_) {
            return drain_slot(0, /*use_event=*/false);
        }
        if (!pending_[cur_].empty()) {
            Status rst = stream_.record_event(*ev_ptr_[cur_]);
            if (!rst.ok()) {
                // Fall back to stream sync if record_event is unsupported
                Status st0 = (inflight_ >= 0) ? drain_slot(inflight_, /*use_event=*/false) : Status::Ok();
                inflight_ = -1;
                Status st1 = drain_slot(cur_, /*use_event=*/false);
                return st0.ok() ? st1 : st0;
            }
            if (inflight_ >= 0) {
                Status st = drain_slot(inflight_, /*use_event=*/true);
                inflight_ = -1;
                if (!st.ok()) {
                    pending_[cur_].clear();
                    cursor_[cur_] = 0;
                    return st;
                }
            }
            Status st = drain_slot(cur_, /*use_event=*/true);
            cur_ = 0;
            return st;
        }
        if (inflight_ >= 0) {
            Status st = drain_slot(inflight_, /*use_event=*/true);
            inflight_ = -1;
            return st;
        }
        return Status::Ok();
    }

private:
    struct PendingCopy {
        uint64_t stage_off = 0;
        uint8_t* host_dst  = nullptr;
        uint64_t bytes     = 0;
    };

    Status drain_slot(int slot, bool use_event) {
        if (pending_[slot].empty()) {
            cursor_[slot] = 0;
            return Status::Ok();
        }
        Status st = use_event ? ev_ptr_[slot]->synchronize() : stream_.synchronize();
        if (!st.ok()) {
            pending_[slot].clear();
            cursor_[slot] = 0;
            return st;
        }
        const auto* stage_base = static_cast<const uint8_t*>(staging_.host_ptr);
        for (const auto& p : pending_[slot]) {
            std::memcpy(p.host_dst, stage_base + p.stage_off, static_cast<size_t>(p.bytes));
        }
        pending_[slot].clear();
        cursor_[slot] = 0;
        return Status::Ok();
    }

    Status rotate_buffer() {
        if (!double_buffered_) {
            return drain_slot(0, /*use_event=*/false);
        }
        Status rst = stream_.record_event(*ev_ptr_[cur_]);
        if (!rst.ok()) {
            if (inflight_ >= 0) {
                Status st0 = drain_slot(inflight_, /*use_event=*/false);
                inflight_ = -1;
                if (!st0.ok()) return st0;
            }
            return drain_slot(cur_, /*use_event=*/false);
        }
        const int next = cur_ ^ 1;
        if (inflight_ == next) {
            Status st = drain_slot(next, /*use_event=*/true);
            inflight_ = -1;
            if (!st.ok()) return st;
        }
        inflight_ = cur_;
        cur_      = next;
        return Status::Ok();
    }

    HipStream&                 stream_;
    PinnedView                 staging_;
    uint64_t                   half_size_       = 0;
    bool                       double_buffered_ = false;
    int                        cur_             = 0;
    int                        inflight_        = -1;
    uint64_t                   cursor_[2]       = {0, 0};
    std::vector<PendingCopy>   pending_[2];
    std::unique_ptr<HipEvent>  owned_ev_[2];
    HipEvent*                  ev_ptr_[2]       = {nullptr, nullptr};
};

// Batches multiple host -> VRAM H2D transfers through a single bounded PinnedView staging slab,
// using 2x half double-buffering via `HipEvent` when available to overlap CPU `memcpy` + PCIe H2D.
class PinnedBatchUploader {
public:
    PinnedBatchUploader(HipStream& stream, const PinnedView& staging) noexcept
        : stream_(stream), staging_(staging) {
        if (staging_.valid() && staging_.size >= (8ULL << 20)) {
            const uint64_t half = (staging_.size / 2ULL) & ~(kSsdFileAlign - 1ULL);
            if (half > 0 && half * 2ULL <= staging_.size) {
                std::unique_ptr<HipEvent> e0, e1;
                if (HipEvent::create(false, &e0).ok() && HipEvent::create(false, &e1).ok()) {
                    ev_[0]          = std::move(e0);
                    ev_[1]          = std::move(e1);
                    half_size_      = half;
                    double_buffered_ = true;
                }
            }
        }
        if (!double_buffered_) {
            half_size_ = staging_.size;
        }
    }

    Status enqueue_h2d(const uint8_t* host_src,
                       const DeviceView& dst_dev,
                       uint64_t dst_off,
                       uint64_t bytes) {
        if (bytes == 0) return Status::Ok();
        if (host_src == nullptr || !dst_dev.valid() || !staging_.valid()) {
            return Status::Err(ErrorCode::InvalidArgument, "PinnedBatchUploader: invalid buffer");
        }
        if (dst_off > dst_dev.size || bytes > dst_dev.size - dst_off) {
            return Status::Err(ErrorCode::InvalidArgument, "PinnedBatchUploader: destination slice out of bounds");
        }

        uint64_t       rem = bytes;
        uint64_t       off = dst_off;
        const uint8_t* src = host_src;
        auto*          stage_base = static_cast<uint8_t*>(staging_.host_ptr);

        while (rem > 0) {
            if (cursor_[cur_] == half_size_) {
                Status st = rotate_buffer();
                if (!st.ok()) return st;
            }
            const uint64_t avail     = half_size_ - cursor_[cur_];
            const uint64_t chunk     = std::min(rem, avail);
            const uint64_t stage_off = static_cast<uint64_t>(cur_) * half_size_ + cursor_[cur_];

            std::memcpy(stage_base + stage_off, src, static_cast<size_t>(chunk));
            Status st = stream_.upload_async(staging_.slice(stage_off, chunk),
                                             dst_dev.slice(off, chunk),
                                             chunk);
            if (!st.ok()) return st;

            cursor_[cur_] += chunk;
            off           += chunk;
            src           += chunk;
            rem           -= chunk;
        }
        return Status::Ok();
    }

    // Explicit 2-segment ring reroll: uploads chronological rows `[0 .. rows_to_restore)`
    // back into VRAM `[ring_cap, row_bytes]` at `(start_pos + r) % ring_cap`.
    Status enqueue_ring_2d_reroll(const uint8_t* src_canonical,
                                  uint32_t ring_cap,
                                  uint32_t prompt_len,
                                  uint32_t active_rows,
                                  uint32_t rows_to_restore,
                                  uint64_t row_bytes,
                                  const DeviceView& dst_ring) {
        if (active_rows == 0 || rows_to_restore == 0 || row_bytes == 0 || ring_cap == 0) {
            return Status::Ok();
        }
        const uint32_t start_pos  = prompt_len - active_rows;
        const uint32_t limit      = std::min(active_rows, rows_to_restore);
        const uint32_t dst_idx    = start_pos % ring_cap;
        const uint32_t first_rows = std::min(limit, ring_cap - dst_idx);
        const uint64_t first_bytes = static_cast<uint64_t>(first_rows) * row_bytes;

        Status st = enqueue_h2d(src_canonical,
                                dst_ring,
                                static_cast<uint64_t>(dst_idx) * row_bytes,
                                first_bytes);
        if (!st.ok()) return st;

        const uint32_t rem_rows = limit - first_rows;
        if (rem_rows > 0) {
            const uint64_t rem_bytes = static_cast<uint64_t>(rem_rows) * row_bytes;
            st = enqueue_h2d(src_canonical + first_bytes, dst_ring, 0ULL, rem_bytes);
            if (!st.ok()) return st;
        }
        return Status::Ok();
    }

    Status flush() {
        if (cursor_[0] == 0 && cursor_[1] == 0 && inflight_ < 0) return Status::Ok();
        Status st = stream_.synchronize();
        cursor_[0] = 0;
        cursor_[1] = 0;
        inflight_  = -1;
        cur_       = 0;
        return st;
    }

private:
    Status rotate_buffer() {
        if (!double_buffered_) {
            Status st = stream_.synchronize();
            cursor_[0] = 0;
            return st;
        }
        Status rst = stream_.record_event(*ev_[cur_]);
        if (!rst.ok()) {
            Status st = stream_.synchronize();
            cursor_[0] = 0;
            cursor_[1] = 0;
            inflight_  = -1;
            cur_       = 0;
            return st;
        }
        const int next = cur_ ^ 1;
        if (inflight_ == next) {
            Status st = ev_[next]->synchronize();
            if (!st.ok()) return st;
            cursor_[next] = 0;
            inflight_     = -1;
        }
        inflight_ = cur_;
        cur_      = next;
        cursor_[cur_] = 0;
        return Status::Ok();
    }

    HipStream&                stream_;
    PinnedView                staging_;
    uint64_t                  half_size_       = 0;
    bool                      double_buffered_ = false;
    int                       cur_             = 0;
    int                       inflight_        = -1;
    uint64_t                  cursor_[2]       = {0, 0};
    std::unique_ptr<HipEvent> ev_[2];
};

} // namespace

uint64_t compute_leaf_ring_snapshot_bytes(const SequenceKVState& slot,
                                          const KVPoolGeometry& geom,
                                          uint32_t prompt_len) noexcept {
    if (prompt_len == 0) return 0ULL;
    const uint32_t swa_rows = std::min<uint32_t>(prompt_len, geom.swa_ring_cap);
    const uint64_t swa_bytes = slot.swa_kv_rings.valid()
        ? (static_cast<uint64_t>(kNumLocalVisits) * swa_rows * geom.visit_token_bytes)
        : 0ULL;
    const uint64_t conv_bytes = slot.conv_rings.valid() ? geom.conv_rings_bytes : 0ULL;

    uint64_t draft_bytes = 0ULL;
    if (slot.dflash_kv_rings.valid()) {
        const DFlashKVViews dfv = get_dflash_kv_views(slot);
        const uint32_t df_rows = std::min<uint32_t>(prompt_len, dfv.ring_cap);
        draft_bytes = static_cast<uint64_t>(kDFlashNumLayers) * 2ULL * df_rows *
                      (static_cast<uint64_t>(kDFlashNumKVHeads) * kDFlashHeadDim * sizeof(uint16_t));
    } else if (slot.dspark_kv_rings.valid() && slot.dspark_f_rnn_ring.valid()) {
        const DSparkKVViews dv = get_dspark_kv_views(slot);
        if (dv.dspark_l1_cap > 0) {
            const uint32_t dspark_local_rows = std::min<uint32_t>(prompt_len, dv.dspark_ring_cap);
            const uint32_t dspark_l1_rows    = std::min<uint32_t>(prompt_len, dv.dspark_l1_cap);
            draft_bytes = (2ULL * dspark_local_rows + dspark_l1_rows) * (2ULL * kKVDim * sizeof(uint16_t)) +
                          geom.dspark_f_rnn_bytes;
        }
    }

    const uint64_t hot_bytes = slot.full_hot_bf16.valid() ? geom.full_hot_bf16_bytes : 0ULL;
    return swa_bytes + conv_bytes + draft_bytes + hot_bytes;
}

Status prepare_leaf_ring_snapshot_unroll(const SequenceKVState& slot,
                                         const KVPoolGeometry& geom,
                                         const int32_t* token_ids,
                                         uint32_t prompt_len,
                                         const Hash256& build_fp,
                                         LeafRingSnapshotData* out_snap,
                                         KvRingSnapshotDispatch* out_disp,
                                         bool* out_can_gpu_unroll) {
    if (out_snap == nullptr || out_disp == nullptr || out_can_gpu_unroll == nullptr ||
        token_ids == nullptr || prompt_len == 0) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "prepare_leaf_ring_snapshot_unroll: invalid arguments");
    }

    const uint32_t swa_rows  = std::min<uint32_t>(prompt_len, geom.swa_ring_cap);
    const uint64_t swa_bytes = slot.swa_kv_rings.valid()
        ? (static_cast<uint64_t>(kNumLocalVisits) * swa_rows * geom.visit_token_bytes)
        : 0ULL;
    const uint64_t conv_bytes = slot.conv_rings.valid() ? geom.conv_rings_bytes : 0ULL;

    const DFlashKVViews dfv = get_dflash_kv_views(slot);
    const DSparkKVViews dv  = get_dspark_kv_views(slot);
    const bool has_dflash = slot.dflash_kv_rings.valid() && dfv.kv_k[0].valid();
    const bool has_dspark = !has_dflash && slot.dspark_kv_rings.valid() &&
                            slot.dspark_f_rnn_ring.valid() && dv.dspark_l1_cap > 0;

    uint8_t  draft_flags    = kDraftStateNone;
    uint32_t draft_ctx_rows = 0;
    uint64_t draft_bytes    = 0;

    if (has_dflash) {
        draft_flags    = kDraftStateDFlash2;
        draft_ctx_rows = std::min<uint32_t>(prompt_len, dfv.ring_cap);
        draft_bytes    = static_cast<uint64_t>(kDFlashNumLayers) * 2ULL * draft_ctx_rows *
                         (static_cast<uint64_t>(kDFlashNumKVHeads) * kDFlashHeadDim * sizeof(uint16_t));
    } else if (has_dspark) {
        draft_flags       = kDraftStateDSpark;
        const uint32_t dspark_local_rows = std::min<uint32_t>(prompt_len, dv.dspark_ring_cap);
        const uint32_t dspark_l1_rows    = std::min<uint32_t>(prompt_len, dv.dspark_l1_cap);
        draft_ctx_rows    = dspark_l1_rows;
        draft_bytes       = (2ULL * dspark_local_rows + dspark_l1_rows) * (2ULL * kKVDim * sizeof(uint16_t)) +
                            geom.dspark_f_rnn_bytes;
    }

    const uint64_t hot_bytes   = slot.full_hot_bf16.valid() ? geom.full_hot_bf16_bytes : 0ULL;
    const uint64_t total_bytes = swa_bytes + conv_bytes + draft_bytes + hot_bytes;

    out_snap->entry_hash      = compute_leaf_tail_hash(token_ids, prompt_len, build_fp);
    out_snap->build_fp        = build_fp;
    out_snap->prompt_len      = prompt_len;
    out_snap->swa_rows        = swa_rows;
    out_snap->draft_ctx_rows  = draft_ctx_rows;
    out_snap->kv_dtype        = geom.kv_dtype;
    out_snap->has_draft_state = draft_flags;
    out_snap->swa_bytes       = swa_bytes;
    out_snap->conv_bytes      = conv_bytes;
    out_snap->draft_bytes     = draft_bytes;
    out_snap->hot_bf16_bytes  = hot_bytes;

    *out_disp = KvRingSnapshotDispatch{};
    out_disp->swa_kv_rings    = slot.swa_kv_rings;
    out_disp->conv_rings      = slot.conv_rings;
    out_disp->full_hot_bf16   = slot.full_hot_bf16;
    out_disp->dflash_kv_rings = has_dflash ? slot.dflash_kv_rings : DeviceView{};
    out_disp->prompt_len      = prompt_len;
    out_disp->ring_capacity   = geom.swa_ring_cap;
    out_disp->kv_dtype        = geom.kv_dtype;
    out_disp->include_dflash  = has_dflash;

    *out_can_gpu_unroll = (!has_dspark && total_bytes > 0ULL);
    return Status::Ok();
}

Status download_flat_snapshot_to_host(HipStream& stream,
                                      const PinnedView& staging,
                                      const DeviceView& flat_dev,
                                      uint8_t* host_dst,
                                      uint64_t total_bytes,
                                      HipEvent* ev0,
                                      HipEvent* ev1) {
    if (total_bytes == 0ULL) return Status::Ok();
    if (!staging.valid() || !flat_dev.valid() || flat_dev.size < total_bytes || host_dst == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "download_flat_snapshot_to_host: invalid buffer");
    }
    PinnedBatchDownloader dl(stream, staging, ev0, ev1);
    Status st = dl.enqueue_d2h(flat_dev.slice(0ULL, total_bytes), 0ULL, host_dst, total_bytes);
    if (!st.ok()) return st;
    return dl.flush();
}

Status capture_leaf_ring_snapshot(const SequenceKVState& slot,
                                  const KVPoolGeometry& geom,
                                  HipStream& stream,
                                  const PinnedView& staging,
                                  const int32_t* token_ids,
                                  uint32_t prompt_len,
                                  const Hash256& build_fp,
                                  LeafRingSnapshotData* out_snap,
                                  const RingTransferHooks* hooks) {
    if (out_snap == nullptr || token_ids == nullptr || prompt_len == 0 || !staging.valid()) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "capture_leaf_ring_snapshot: invalid arguments");
    }

    const uint32_t swa_rows  = std::min<uint32_t>(prompt_len, geom.swa_ring_cap);
    const uint64_t swa_bytes = slot.swa_kv_rings.valid()
        ? (static_cast<uint64_t>(kNumLocalVisits) * swa_rows * geom.visit_token_bytes)
        : 0ULL;
    const uint64_t conv_bytes = slot.conv_rings.valid() ? geom.conv_rings_bytes : 0ULL;

    const DFlashKVViews dfv = get_dflash_kv_views(slot);
    const DSparkKVViews dv  = get_dspark_kv_views(slot);
    const bool has_dflash = slot.dflash_kv_rings.valid() && dfv.kv_k[0].valid();
    const bool has_dspark = !has_dflash && slot.dspark_kv_rings.valid() &&
                            slot.dspark_f_rnn_ring.valid() && dv.dspark_l1_cap > 0;

    uint8_t  draft_flags    = kDraftStateNone;
    uint32_t draft_ctx_rows = 0;
    uint64_t draft_bytes    = 0;
    uint32_t dspark_local_rows = 0;
    uint32_t dspark_l1_rows    = 0;

    if (has_dflash) {
        draft_flags    = kDraftStateDFlash2;
        draft_ctx_rows = std::min<uint32_t>(prompt_len, dfv.ring_cap);
        draft_bytes    = static_cast<uint64_t>(kDFlashNumLayers) * 2ULL * draft_ctx_rows *
                         (static_cast<uint64_t>(kDFlashNumKVHeads) * kDFlashHeadDim * sizeof(uint16_t));
    } else if (has_dspark) {
        draft_flags       = kDraftStateDSpark;
        dspark_local_rows = std::min<uint32_t>(prompt_len, dv.dspark_ring_cap);
        dspark_l1_rows    = std::min<uint32_t>(prompt_len, dv.dspark_l1_cap);
        draft_ctx_rows    = dspark_l1_rows;
        draft_bytes       = (2ULL * dspark_local_rows + dspark_l1_rows) * (2ULL * kKVDim * sizeof(uint16_t)) +
                            geom.dspark_f_rnn_bytes;
    }

    const uint64_t hot_bytes   = slot.full_hot_bf16.valid() ? geom.full_hot_bf16_bytes : 0ULL;
    const uint64_t total_bytes = swa_bytes + conv_bytes + draft_bytes + hot_bytes;

    out_snap->entry_hash      = compute_leaf_tail_hash(token_ids, prompt_len, build_fp);
    out_snap->build_fp        = build_fp;
    out_snap->prompt_len      = prompt_len;
    out_snap->swa_rows        = swa_rows;
    out_snap->draft_ctx_rows  = draft_ctx_rows;
    out_snap->kv_dtype        = geom.kv_dtype;
    out_snap->has_draft_state = draft_flags;
    out_snap->swa_bytes       = swa_bytes;
    out_snap->conv_bytes      = conv_bytes;
    out_snap->draft_bytes     = draft_bytes;
    out_snap->hot_bf16_bytes  = hot_bytes;

    Status st = AlignedBuffer::allocate(total_bytes, &out_snap->payload);
    if (!st.ok()) return st;

    uint8_t* dst_base = out_snap->payload.ptr;
    PinnedBatchDownloader dl(stream, staging);

    // Optional Wave 2 GPU-kernel fast path (`KernelRegistry::launch_kv_ring_unroll`)
    if (hooks != nullptr && hooks->has_unroll() && !has_dspark &&
        slot.swa_ring_snapshot.valid() && slot.swa_ring_snapshot.size >= total_bytes) {
        KvRingSnapshotDispatch disp{};
        disp.swa_kv_rings   = slot.swa_kv_rings;
        disp.conv_rings     = slot.conv_rings;
        disp.full_hot_bf16  = slot.full_hot_bf16;
        disp.dflash_kv_rings = has_dflash ? slot.dflash_kv_rings : DeviceView{};
        disp.flat_snapshot  = slot.swa_ring_snapshot.slice(0, total_bytes);
        disp.prompt_len     = prompt_len;
        disp.ring_capacity  = geom.swa_ring_cap;
        disp.kv_dtype       = geom.kv_dtype;
        disp.include_dflash = has_dflash;

        hooks->unroll_gpu(stream, disp);
        st = dl.enqueue_d2h(disp.flat_snapshot, 0ULL, dst_base, total_bytes);
        if (!st.ok()) return st;
        return dl.flush();
    }

    // Default discrete-VRAM 2-segment `download_async` implementation (ZERO host_ptr derefs!)
    // 1. 40 SWA-1024 visits
    if (swa_bytes > 0 && slot.swa_kv_rings.valid()) {
        const uint64_t plane_tok_bytes[4] = {
            geom.k_data_tok_bytes,
            geom.v_data_tok_bytes,
            geom.k_scale_tok_bytes,
            geom.v_scale_tok_bytes,
        };
        const uint64_t src_visit_bytes  = static_cast<uint64_t>(geom.swa_ring_cap) * geom.visit_token_bytes;
        const uint64_t dst_visit_bytes  = static_cast<uint64_t>(swa_rows) * geom.visit_token_bytes;
        const uint32_t swa_start_idx    = (prompt_len - swa_rows) % geom.swa_ring_cap;
        const bool     contiguous_plane = (swa_start_idx == 0 && swa_rows == geom.swa_ring_cap);

        if (contiguous_plane) {
            st = dl.enqueue_d2h(slot.swa_kv_rings, 0ULL, dst_base, swa_bytes);
            if (!st.ok()) return st;
        } else {
            for (uint32_t lv = 0; lv < kNumLocalVisits; ++lv) {
                uint64_t src_off = static_cast<uint64_t>(lv) * src_visit_bytes;
                uint8_t* dst_v   = dst_base + static_cast<uint64_t>(lv) * dst_visit_bytes;
                for (int p = 0; p < 4; ++p) {
                    if (plane_tok_bytes[p] == 0) continue;
                    const uint64_t head_row_bytes   = plane_tok_bytes[p] / kNumKVHeads;
                    const uint64_t src_head_stride  = static_cast<uint64_t>(geom.swa_ring_cap) * head_row_bytes;
                    const uint64_t dst_head_stride  = static_cast<uint64_t>(swa_rows) * head_row_bytes;
                    for (uint32_t kvh = 0; kvh < kNumKVHeads; ++kvh) {
                        DeviceView head_ring = slot.swa_kv_rings.slice(
                            src_off + static_cast<uint64_t>(kvh) * src_head_stride,
                            src_head_stride);
                        st = dl.enqueue_ring_2d_unroll(
                            head_ring,
                            geom.swa_ring_cap,
                            prompt_len,
                            swa_rows,
                            head_row_bytes,
                            dst_v + static_cast<uint64_t>(kvh) * dst_head_stride);
                        if (!st.ok()) return st;
                    }
                    src_off += static_cast<uint64_t>(geom.swa_ring_cap) * plane_tok_bytes[p];
                    dst_v   += static_cast<uint64_t>(swa_rows) * plane_tok_bytes[p];
                }
            }
        }
    }

    // 2. 48x4 Short-Conv causal rings
    if (conv_bytes > 0 && slot.conv_rings.valid()) {
        const uint32_t rr          = geom.conv_ring_rows; // 19
        const uint32_t active_conv = std::min<uint32_t>(prompt_len, rr);
        const uint32_t pad_rows    = rr - active_conv;
        const uint64_t stream_row_bytes[4] = {
            kKVDim * sizeof(uint16_t),
            kKVDim * sizeof(uint16_t),
            kHiddenSize * sizeof(uint16_t),
            kHiddenSize * sizeof(uint16_t),
        };
        uint8_t* dst_conv = dst_base + swa_bytes;
        uint64_t off      = 0;

        for (uint32_t v = 0; v < kNumVisits; ++v) {
            for (int s = 0; s < 4; ++s) {
                const uint64_t rbytes = stream_row_bytes[s];
                const uint64_t sbytes = static_cast<uint64_t>(rr) * rbytes;
                if (pad_rows > 0) {
                    std::memset(dst_conv + off, 0, static_cast<size_t>(pad_rows * rbytes));
                }
                DeviceView s_ring = slot.conv_rings.slice(off, sbytes);
                st = dl.enqueue_ring_2d_unroll(
                    s_ring,
                    rr,
                    prompt_len,
                    active_conv,
                    rbytes,
                    dst_conv + off + static_cast<uint64_t>(pad_rows) * rbytes);
                if (!st.ok()) return st;
                off += sbytes;
            }
        }
    }

    // 3. Drafter persistent KV state (DFlash2 OR legacy DSpark)
    if (draft_bytes > 0) {
        uint8_t* dst_draft = dst_base + swa_bytes + conv_bytes;
        if (has_dflash) {
            constexpr uint64_t kDfRowBytes = static_cast<uint64_t>(kDFlashNumKVHeads) * kDFlashHeadDim * sizeof(uint16_t);
            const uint64_t plane_out_bytes = static_cast<uint64_t>(draft_ctx_rows) * kDfRowBytes;
            uint64_t out_off = 0;
            for (uint32_t l = 0; l < kDFlashNumLayers; ++l) {
                st = dl.enqueue_ring_2d_unroll(
                    dfv.kv_k[l], dfv.ring_cap, prompt_len, draft_ctx_rows, kDfRowBytes, dst_draft + out_off);
                if (!st.ok()) return st;
                out_off += plane_out_bytes;

                st = dl.enqueue_ring_2d_unroll(
                    dfv.kv_v[l], dfv.ring_cap, prompt_len, draft_ctx_rows, kDfRowBytes, dst_draft + out_off);
                if (!st.ok()) return st;
                out_off += plane_out_bytes;
            }
        } else if (has_dspark) {
            constexpr uint64_t kDsparkRowBytes = kKVDim * sizeof(uint16_t);
            const DeviceView local_planes[4] = {dv.kv_k[0], dv.kv_v[0], dv.kv_k[2], dv.kv_v[2]};
            for (uint32_t p = 0; p < 4u; ++p) {
                uint8_t* d_p = dst_draft + static_cast<uint64_t>(p) * dspark_local_rows * kDsparkRowBytes;
                st = dl.enqueue_ring_2d_unroll(
                    local_planes[p], dv.dspark_ring_cap, prompt_len, dspark_local_rows, kDsparkRowBytes, d_p);
                if (!st.ok()) return st;
            }
            if (dspark_l1_rows > 0) {
                const uint64_t l1_bytes = static_cast<uint64_t>(dspark_l1_rows) * kDsparkRowBytes;
                uint8_t* dst_l1_k = dst_draft + 4ULL * dspark_local_rows * kDsparkRowBytes;
                uint8_t* dst_l1_v = dst_l1_k + l1_bytes;
                st = dl.enqueue_d2h(dv.kv_k[1], 0ULL, dst_l1_k, l1_bytes);
                if (!st.ok()) return st;
                st = dl.enqueue_d2h(dv.kv_v[1], 0ULL, dst_l1_v, l1_bytes);
                if (!st.ok()) return st;
            }
            uint8_t* dst_frnn = dst_draft + (4ULL * dspark_local_rows + 2ULL * dspark_l1_rows) * kDsparkRowBytes;
            const uint32_t frnn_cap    = kDsparkFRnnRingLen; // 64
            const uint32_t active_frnn = std::min<uint32_t>(prompt_len, frnn_cap);
            const uint64_t frnn_rbytes = kHiddenSize * sizeof(uint16_t);
            const uint32_t pad_frnn    = frnn_cap - active_frnn;
            if (pad_frnn > 0) {
                std::memset(dst_frnn, 0, static_cast<size_t>(pad_frnn * frnn_rbytes));
            }
            st = dl.enqueue_ring_2d_unroll(
                slot.dspark_f_rnn_ring,
                frnn_cap,
                prompt_len,
                active_frnn,
                frnn_rbytes,
                dst_frnn + static_cast<uint64_t>(pad_frnn) * frnn_rbytes);
            if (!st.ok()) return st;
        }
    }

    // 4. full_hot_bf16
    if (hot_bytes > 0 && slot.full_hot_bf16.valid()) {
        st = dl.enqueue_d2h(slot.full_hot_bf16,
                            0ULL,
                            dst_base + swa_bytes + conv_bytes + draft_bytes,
                            hot_bytes);
        if (!st.ok()) return st;
    }

    return dl.flush();
}

Status restore_leaf_ring_snapshot(SequenceKVState& slot,
                                  const KVPoolGeometry& geom,
                                  HipStream& stream,
                                  const PinnedView& staging,
                                  const LeafRingSnapshotData& snap,
                                  uint32_t resume_len,
                                  const RingTransferHooks* hooks) {
    if (!snap.payload.valid() || snap.prompt_len == 0 || !staging.valid()) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "restore_leaf_ring_snapshot: invalid snapshot or staging");
    }
    if (resume_len == 0 || resume_len > snap.prompt_len ||
        (snap.prompt_len - resume_len) > kRingMargin) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "restore_leaf_ring_snapshot: resume_len outside [prompt_len - kRingMargin, prompt_len]");
    }

    const uint8_t* src_base    = snap.payload.ptr;
    const uint64_t total_bytes = snap.total_payload_bytes();
    const uint32_t backoff     = snap.prompt_len - resume_len;
    const bool has_dspark      = (snap.has_draft_state & kDraftStateDSpark) != 0u;
    const bool has_dflash      = (snap.has_draft_state & kDraftStateDFlash2) != 0u;

    PinnedBatchUploader ul(stream, staging);
    Status st = Status::Ok();

    // Optional Wave 2 GPU-kernel fast path (`KernelRegistry::launch_kv_ring_reroll`)
    if (hooks != nullptr && hooks->has_reroll() && !has_dspark &&
        slot.swa_ring_snapshot.valid() && slot.swa_ring_snapshot.size >= total_bytes) {
        KvRingSnapshotDispatch disp{};
        disp.swa_kv_rings    = slot.swa_kv_rings;
        disp.conv_rings      = slot.conv_rings;
        disp.full_hot_bf16   = slot.full_hot_bf16;
        disp.dflash_kv_rings = (has_dflash && slot.dflash_kv_rings.valid()) ? slot.dflash_kv_rings : DeviceView{};
        disp.flat_snapshot   = slot.swa_ring_snapshot.slice(0, total_bytes);
        disp.prompt_len      = snap.prompt_len;
        disp.ring_capacity   = geom.swa_ring_cap;
        disp.kv_dtype        = geom.kv_dtype;
        disp.include_dflash  = has_dflash && slot.dflash_kv_rings.valid();

        st = ul.enqueue_h2d(src_base, disp.flat_snapshot, 0ULL, total_bytes);
        if (!st.ok()) return st;
        st = ul.flush();
        if (!st.ok()) return st;

        hooks->reroll_gpu(stream, disp);
        return Status::Ok();
    }

    // Default discrete-VRAM 2-segment `upload_async` implementation (ZERO host_ptr derefs!)
    // 1. Restore 40 SWA-1024 visits into slot.swa_kv_rings at exact (pos % 1040) ring slots
    if (snap.swa_bytes > 0 && slot.swa_kv_rings.valid()) {
        const uint32_t swa_rows         = snap.swa_rows;
        const uint32_t swa_restore_rows = (swa_rows > backoff) ? (swa_rows - backoff) : 0u;
        const uint64_t plane_tok_bytes[4] = {
            geom.k_data_tok_bytes,
            geom.v_data_tok_bytes,
            geom.k_scale_tok_bytes,
            geom.v_scale_tok_bytes,
        };
        const uint64_t src_visit_bytes = static_cast<uint64_t>(swa_rows) * geom.visit_token_bytes;
        const uint64_t dst_visit_bytes = static_cast<uint64_t>(geom.swa_ring_cap) * geom.visit_token_bytes;

        for (uint32_t lv = 0; lv < kNumLocalVisits; ++lv) {
            const uint8_t* src_v   = src_base + static_cast<uint64_t>(lv) * src_visit_bytes;
            uint64_t       dst_off = static_cast<uint64_t>(lv) * dst_visit_bytes;
            for (int p = 0; p < 4; ++p) {
                if (plane_tok_bytes[p] == 0) continue;
                const uint64_t head_row_bytes  = plane_tok_bytes[p] / kNumKVHeads;
                const uint64_t src_head_stride = static_cast<uint64_t>(swa_rows) * head_row_bytes;
                const uint64_t dst_head_stride = static_cast<uint64_t>(geom.swa_ring_cap) * head_row_bytes;
                for (uint32_t kvh = 0; kvh < kNumKVHeads; ++kvh) {
                    DeviceView head_ring = slot.swa_kv_rings.slice(
                        dst_off + static_cast<uint64_t>(kvh) * dst_head_stride,
                        dst_head_stride);
                    st = ul.enqueue_ring_2d_reroll(
                        src_v + static_cast<uint64_t>(kvh) * src_head_stride,
                        geom.swa_ring_cap,
                        snap.prompt_len,
                        swa_rows,
                        swa_restore_rows,
                        head_row_bytes,
                        head_ring);
                    if (!st.ok()) return st;
                }
                src_v   += static_cast<uint64_t>(swa_rows) * plane_tok_bytes[p];
                dst_off += static_cast<uint64_t>(geom.swa_ring_cap) * plane_tok_bytes[p];
            }
        }
    }

    // 2. Restore 48x4 Short-Conv causal rings into slot.conv_rings at exact (pos % 19) ring slots
    if (snap.conv_bytes > 0 && slot.conv_rings.valid()) {
        const uint8_t* src_conv     = src_base + snap.swa_bytes;
        const uint32_t rr           = geom.conv_ring_rows; // 19
        const uint32_t active_conv  = std::min<uint32_t>(snap.prompt_len, rr);
        const uint32_t restore_conv = (active_conv > backoff) ? (active_conv - backoff) : 0u;
        const uint32_t pad_rows     = rr - active_conv;
        const uint64_t stream_row_bytes[4] = {
            kKVDim * sizeof(uint16_t),
            kKVDim * sizeof(uint16_t),
            kHiddenSize * sizeof(uint16_t),
            kHiddenSize * sizeof(uint16_t),
        };

        uint64_t off = 0;
        for (uint32_t v = 0; v < kNumVisits; ++v) {
            for (int s = 0; s < 4; ++s) {
                const uint64_t rbytes = stream_row_bytes[s];
                const uint64_t sbytes = static_cast<uint64_t>(rr) * rbytes;
                DeviceView dst_ring   = slot.conv_rings.slice(off, sbytes);
                st = ul.enqueue_ring_2d_reroll(
                    src_conv + off + static_cast<uint64_t>(pad_rows) * rbytes,
                    rr,
                    snap.prompt_len,
                    active_conv,
                    restore_conv,
                    rbytes,
                    dst_ring);
                if (!st.ok()) return st;
                off += sbytes;
            }
        }
    }

    // 3. Restore drafter persistent state (DFlash2 OR legacy DSpark)
    if (snap.draft_bytes > 0) {
        const uint8_t* src_draft = src_base + snap.swa_bytes + snap.conv_bytes;
        if (has_dflash && slot.dflash_kv_rings.valid()) {
            const DFlashKVViews dfv = get_dflash_kv_views(slot);
            constexpr uint64_t kDfRowBytes = static_cast<uint64_t>(kDFlashNumKVHeads) * kDFlashHeadDim * sizeof(uint16_t);
            const uint32_t df_rows         = snap.draft_ctx_rows;
            const uint32_t df_restore_rows = (df_rows > backoff) ? (df_rows - backoff) : 0u;
            const uint64_t plane_in_bytes  = static_cast<uint64_t>(df_rows) * kDfRowBytes;
            uint64_t in_off = 0;
            for (uint32_t l = 0; l < kDFlashNumLayers; ++l) {
                st = ul.enqueue_ring_2d_reroll(
                    src_draft + in_off, dfv.ring_cap, snap.prompt_len, df_rows, df_restore_rows, kDfRowBytes, dfv.kv_k[l]);
                if (!st.ok()) return st;
                in_off += plane_in_bytes;

                st = ul.enqueue_ring_2d_reroll(
                    src_draft + in_off, dfv.ring_cap, snap.prompt_len, df_rows, df_restore_rows, kDfRowBytes, dfv.kv_v[l]);
                if (!st.ok()) return st;
                in_off += plane_in_bytes;
            }
        } else if (has_dspark && slot.dspark_kv_rings.valid() && slot.dspark_f_rnn_ring.valid()) {
            const DSparkKVViews dv = get_dspark_kv_views(slot);
            const uint32_t dspark_local_rows    = std::min<uint32_t>(snap.prompt_len, dv.dspark_ring_cap);
            const uint32_t dspark_local_restore = (dspark_local_rows > backoff) ? (dspark_local_rows - backoff) : 0u;
            const uint32_t dspark_l1_rows       = snap.draft_ctx_rows;
            const uint32_t dspark_l1_restore    = std::min({dspark_l1_rows, resume_len, dv.dspark_l1_cap});
            constexpr uint64_t kDsparkRowBytes  = kKVDim * sizeof(uint16_t);

            const DeviceView local_planes[4] = {dv.kv_k[0], dv.kv_v[0], dv.kv_k[2], dv.kv_v[2]};
            for (uint32_t p = 0; p < 4u; ++p) {
                const uint8_t* s_p = src_draft + static_cast<uint64_t>(p) * dspark_local_rows * kDsparkRowBytes;
                st = ul.enqueue_ring_2d_reroll(
                    s_p, dv.dspark_ring_cap, snap.prompt_len,
                    dspark_local_rows, dspark_local_restore, kDsparkRowBytes, local_planes[p]);
                if (!st.ok()) return st;
            }

            const uint8_t* src_l1_k = src_draft + 4ULL * dspark_local_rows * kDsparkRowBytes;
            const uint8_t* src_l1_v = src_l1_k + static_cast<uint64_t>(dspark_l1_rows) * kDsparkRowBytes;
            if (dspark_l1_restore > 0 && dv.kv_k[1].valid() && dv.kv_v[1].valid()) {
                const uint64_t l1_bytes = static_cast<uint64_t>(dspark_l1_restore) * kDsparkRowBytes;
                st = ul.enqueue_h2d(src_l1_k, dv.kv_k[1], 0ULL, l1_bytes);
                if (!st.ok()) return st;
                st = ul.enqueue_h2d(src_l1_v, dv.kv_v[1], 0ULL, l1_bytes);
                if (!st.ok()) return st;
            }

            const uint8_t* src_frnn     = src_l1_v + static_cast<uint64_t>(dspark_l1_rows) * kDsparkRowBytes;
            const uint32_t frnn_cap     = kDsparkFRnnRingLen; // 64
            const uint32_t active_frnn  = std::min<uint32_t>(snap.prompt_len, frnn_cap);
            const uint32_t restore_frnn = (active_frnn > backoff) ? (active_frnn - backoff) : 0u;
            const uint32_t pad_frnn     = frnn_cap - active_frnn;
            const uint64_t frnn_rbytes  = kHiddenSize * sizeof(uint16_t);
            st = ul.enqueue_ring_2d_reroll(
                src_frnn + static_cast<uint64_t>(pad_frnn) * frnn_rbytes,
                frnn_cap,
                snap.prompt_len,
                active_frnn,
                restore_frnn,
                frnn_rbytes,
                slot.dspark_f_rnn_ring);
            if (!st.ok()) return st;
        }
    }

    // 4. Restore full_hot_bf16
    if (snap.hot_bf16_bytes > 0 && slot.full_hot_bf16.valid() &&
        slot.full_hot_bf16.size >= snap.hot_bf16_bytes) {
        st = ul.enqueue_h2d(src_base + snap.swa_bytes + snap.conv_bytes + snap.draft_bytes,
                            slot.full_hot_bf16,
                            0ULL,
                            snap.hot_bf16_bytes);
        if (!st.ok()) return st;
    }

    return ul.flush();
}

std::vector<uint32_t> find_inkling_turn_boundaries(const int32_t* token_ids, uint32_t num_tokens) {
    std::vector<uint32_t> boundaries;
    if (token_ids == nullptr || num_tokens == 0) return boundaries;
    for (uint32_t i = 0; i < num_tokens; ++i) {
        if (token_ids[i] == kTokEndMessage || token_ids[i] == kTokEos) {
            boundaries.push_back(i + 1u);
        }
    }
    return boundaries;
}

} // namespace magneto::cache
