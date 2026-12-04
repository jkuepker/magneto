// kernels/kv_ops.hip — IEEE-Strict Discrete-VRAM KV Ring Unroll/Reroll,
// Hazard-Free Tree Compaction, and Wave32 Orthogonal WHT-128 Butterfly Kernels.
//
// 100% discrete VRAM (`DeviceView` only, ZERO host_ptr!).
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`) via `cmake/HipR9700.cmake`.

#include "attn_common.cuh"
#include "attn_launchers.hpp"

namespace magneto::k_attn {

namespace {

struct KvPlaneBytes {
    uint64_t tok[4];   // k_data, v_data, k_scale, v_scale bytes per token per visit
    uint64_t visit_tok;
};

__host__ __device__ __forceinline__ KvPlaneBytes compute_plane_bytes(uint32_t kv_dtype) {
    KvPlaneBytes b{};
    switch (kv_dtype) {
        case 0u: // BF16
            b.tok[0] = kKVDim * 2ULL; // 2048
            b.tok[1] = kKVDim * 2ULL; // 2048
            b.tok[2] = 0ULL;
            b.tok[3] = 0ULL;
            break;
        case 1u: // Q8_B32
            b.tok[0] = kKVDim;                      // 1024
            b.tok[1] = kKVDim;                      // 1024
            b.tok[2] = (kKVDim / 32ULL) * 2ULL;     // 64
            b.tok[3] = (kKVDim / 32ULL) * 2ULL;     // 64
            break;
        case 2u: // WHT_KQ8B16_VQ8B32
            b.tok[0] = kKVDim;                      // 1024
            b.tok[1] = kKVDim;                      // 1024
            b.tok[2] = (kKVDim / 16ULL) * 2ULL;     // 128
            b.tok[3] = (kKVDim / 32ULL) * 2ULL;     // 64
            break;
        case 3u: // WHT_KQ8B16_VQ4B32
        default:
            b.tok[0] = kKVDim;                      // 1024
            b.tok[1] = kKVDim / 2ULL;               // 512
            b.tok[2] = (kKVDim / 16ULL) * 2ULL;     // 128
            b.tok[3] = (kKVDim / 32ULL) * 2ULL;     // 64
            break;
    }
    b.visit_tok = b.tok[0] + b.tok[1] + b.tok[2] + b.tok[3];
    return b;
}

// ============================================================================
// 1. GPU SWA Ring Unroll / Reroll (40 Local Visits x 4 Planes x 8 KV Heads)
// Grid: (swa_rows, kNumLocalVisits=40, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void k_swa_ring_unroll_reroll(uint8_t*       swa_rings,
                                         uint8_t*       flat_swa,
                                         uint32_t       prompt_len,
                                         uint32_t       rows_to_copy,
                                         uint32_t       swa_rows,
                                         uint32_t       ring_cap,
                                         uint32_t       kv_dtype,
                                         bool           is_reroll) {
    const uint32_t r   = blockIdx.x;
    const uint32_t lv  = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (r >= rows_to_copy || lv >= kNumLocalVisits) return;

    const KvPlaneBytes pb = compute_plane_bytes(kv_dtype);
    const uint32_t start_pos = prompt_len - swa_rows;
    const uint32_t ring_row  = (start_pos + r) % ring_cap;

    const uint64_t ring_visit_bytes = static_cast<uint64_t>(ring_cap) * pb.visit_tok;
    const uint64_t flat_visit_bytes = static_cast<uint64_t>(swa_rows) * pb.visit_tok;

    uint8_t* r_v = swa_rings + static_cast<uint64_t>(lv) * ring_visit_bytes;
    uint8_t* f_v = flat_swa  + static_cast<uint64_t>(lv) * flat_visit_bytes;

    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint64_t ptb = pb.tok[p];
        if (ptb == 0ULL) continue;
        const uint64_t h_bytes = ptb / kNumKVHeads; // always multiple of 8 bytes!
        const uint64_t h_u64   = h_bytes >> 3u;
        const uint64_t tot_u64 = h_u64 * kNumKVHeads;
        for (uint64_t idx = tid; idx < tot_u64; idx += 256ULL) {
            const uint32_t kvh = static_cast<uint32_t>(idx / h_u64);
            const uint64_t off = (idx % h_u64) << 3u;
            uint8_t* rp = r_v + (static_cast<uint64_t>(kvh) * ring_cap + ring_row) * h_bytes + off;
            uint8_t* fp = f_v + (static_cast<uint64_t>(kvh) * swa_rows + r) * h_bytes + off;
            if (is_reroll) {
                *reinterpret_cast<uint64_t*>(rp) = *reinterpret_cast<const uint64_t*>(fp);
            } else {
                *reinterpret_cast<uint64_t*>(fp) = *reinterpret_cast<const uint64_t*>(rp);
            }
        }
        r_v += static_cast<uint64_t>(ring_cap) * ptb;
        f_v += static_cast<uint64_t>(swa_rows) * ptb;
    }
}

// ============================================================================
// 2. GPU Conv Ring Unroll / Reroll (48 Visits x 4 Streams x 19 Rows)
// Grid: (19, kNumVisits=48, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void k_conv_ring_unroll_reroll(uint8_t* conv_rings,
                                          uint8_t* flat_conv,
                                          uint32_t prompt_len,
                                          uint32_t resume_len,
                                          bool     is_reroll) {
    const uint32_t snap_r = blockIdx.x; // 0..18
    const uint32_t v      = blockIdx.y; // 0..47
    const uint32_t tid    = threadIdx.x;
    if (snap_r >= kConvRingRows || v >= kNumVisits) return;

    constexpr uint64_t kStreamRowBytes[4] = {
        kKVDim * sizeof(uint16_t),      // 2048 B
        kKVDim * sizeof(uint16_t),      // 2048 B
        kHiddenSize * sizeof(uint16_t), // 4608 B
        kHiddenSize * sizeof(uint16_t), // 4608 B
    };
    constexpr uint64_t kVisitBytes =
        static_cast<uint64_t>(kConvRingRows) *
        (kStreamRowBytes[0] + kStreamRowBytes[1] + kStreamRowBytes[2] + kStreamRowBytes[3]);

    const uint32_t active_conv = (prompt_len < kConvRingRows) ? prompt_len : kConvRingRows;
    const uint32_t pad_rows    = kConvRingRows - active_conv;
    const uint32_t backoff     = (prompt_len > resume_len) ? (prompt_len - resume_len) : 0u;
    const uint32_t restore_cnt = (active_conv > backoff) ? (active_conv - backoff) : 0u;

    uint8_t* r_base = conv_rings + static_cast<uint64_t>(v) * kVisitBytes;
    uint8_t* f_base = flat_conv  + static_cast<uint64_t>(v) * kVisitBytes;

    if (!is_reroll && snap_r < pad_rows) {
        // Zero-pad leading unused rows in canonical snapshot
        uint64_t off = 0ULL;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint64_t rbytes = kStreamRowBytes[s];
            uint64_t* fp = reinterpret_cast<uint64_t*>(f_base + off + static_cast<uint64_t>(snap_r) * rbytes);
            const uint64_t n64 = rbytes >> 3u;
            for (uint64_t i = tid; i < n64; i += 256ULL) fp[i] = 0ULL;
            off += static_cast<uint64_t>(kConvRingRows) * rbytes;
        }
        return;
    }

    if (snap_r < pad_rows) return; // reroll ignores padding rows
    const uint32_t rel_r = snap_r - pad_rows;
    if (is_reroll && rel_r >= restore_cnt) return;

    const uint32_t start_pos = prompt_len - active_conv;
    const uint32_t ring_row  = (start_pos + rel_r) % kConvRingRows;

    uint64_t off = 0ULL;
    #pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint64_t rbytes = kStreamRowBytes[s];
        const uint64_t n64    = rbytes >> 3u;
        uint64_t* rp = reinterpret_cast<uint64_t*>(r_base + off + static_cast<uint64_t>(ring_row) * rbytes);
        uint64_t* fp = reinterpret_cast<uint64_t*>(f_base + off + static_cast<uint64_t>(snap_r) * rbytes);
        for (uint64_t i = tid; i < n64; i += 256ULL) {
            if (is_reroll) rp[i] = fp[i];
            else           fp[i] = rp[i];
        }
        off += static_cast<uint64_t>(kConvRingRows) * rbytes;
    }
}

// ============================================================================
// 3. Optional DFlash2 KV Ring Unroll / Reroll (5 Layers x 2 K/V x 2112 Ring Cap)
// Grid: (df_rows, 10, 1), Block: (256, 1, 1)
// ============================================================================
inline constexpr uint32_t kDFlashKvRingCap = kDFlashSlidingWindow + 64u; // 2112 (matches cache::kDFlashKvRingCap)

__global__ void k_dflash_ring_unroll_reroll(uint8_t* df_rings,
                                            uint8_t* flat_df,
                                            uint32_t prompt_len,
                                            uint32_t rows_to_copy,
                                            uint32_t df_rows,
                                            bool     is_reroll) {
    const uint32_t r     = blockIdx.x;
    const uint32_t plane = blockIdx.y; // 0..9 (5 layers x 2 K/V)
    const uint32_t tid   = threadIdx.x;
    if (r >= rows_to_copy || plane >= kDFlashNumLayers * 2u) return;

    constexpr uint32_t kCap      = kDFlashKvRingCap; // 2112
    constexpr uint64_t kRowBytes = kKVDim * sizeof(uint16_t); // 2048 B
    constexpr uint64_t kRowU64   = kRowBytes >> 3u;           // 256

    const uint32_t start_pos = prompt_len - df_rows;
    const uint32_t ring_row  = (start_pos + r) % kCap;

    uint64_t* rp = reinterpret_cast<uint64_t*>(
        df_rings + (static_cast<uint64_t>(plane) * kCap + ring_row) * kRowBytes);
    uint64_t* fp = reinterpret_cast<uint64_t*>(
        flat_df + (static_cast<uint64_t>(plane) * df_rows + r) * kRowBytes);

    for (uint64_t i = tid; i < kRowU64; i += 256ULL) {
        if (is_reroll) rp[i] = fp[i];
        else           fp[i] = rp[i];
    }
}

// Straight D2D copy for full_hot_bf16 (8 * 68 * 2 * 1024 * 2 B = 2,228,224 B)
__global__ void k_copy_u64(const uint64_t* src, uint64_t* dst, uint64_t count_u64) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count_u64) dst[i] = src[i];
}

// ============================================================================
// 4. Hazard-Free GPU Tree Compaction (`launch_kv_tree_compact`)
//    Loads ALL win_len <= 16 source elements into thread-local registers FIRST,
//    then writes to contiguous committed destinations [pos0 .. pos0 + win_len - 1]!
// ============================================================================
__global__ void k_compact_swa_rings(uint8_t*        swa_rings,
                                    const uint32_t* win_lanes,
                                    uint32_t        pos0,
                                    uint32_t        win_len,
                                    uint32_t        ring_cap,
                                    uint32_t        kv_dtype) {
    const uint32_t lv  = blockIdx.x; // 0..39
    const uint32_t p   = blockIdx.y; // 0..3 (plane)
    const uint32_t tid = threadIdx.x;
    if (lv >= kNumLocalVisits || p >= 4u || win_len == 0u) return;

    const uint32_t n_move = min(win_len, 16u);
    const KvPlaneBytes pb = compute_plane_bytes(kv_dtype);
    const uint64_t ptb    = pb.tok[p];
    if (ptb == 0ULL) return;

    uint64_t plane_off = 0ULL;
    for (uint32_t q = 0u; q < p; ++q) plane_off += static_cast<uint64_t>(ring_cap) * pb.tok[q];
    uint8_t* plane_ptr = swa_rings + static_cast<uint64_t>(lv) * static_cast<uint64_t>(ring_cap) * pb.visit_tok + plane_off;

    const uint64_t h_bytes = ptb / kNumKVHeads;
    const uint64_t h_u64   = h_bytes >> 3u;
    const uint64_t tot_u64 = h_u64 * kNumKVHeads;

    for (uint64_t idx = tid; idx < tot_u64; idx += 256ULL) {
        const uint32_t kvh = static_cast<uint32_t>(idx / h_u64);
        const uint64_t off = (idx % h_u64) << 3u;
        uint64_t tmp[16];
        for (uint32_t i = 0u; i < n_move; ++i) {
            const uint32_t sp = (pos0 + win_lanes[i]) % ring_cap;
            tmp[i] = *reinterpret_cast<const uint64_t*>(
                plane_ptr + (static_cast<uint64_t>(kvh) * ring_cap + sp) * h_bytes + off);
        }
        for (uint32_t i = 0u; i < n_move; ++i) {
            const uint32_t dp = (pos0 + i) % ring_cap;
            *reinterpret_cast<uint64_t*>(
                plane_ptr + (static_cast<uint64_t>(kvh) * ring_cap + dp) * h_bytes + off) = tmp[i];
        }
    }
}

__global__ void k_compact_conv_rings(uint8_t*        conv_rings,
                                     const uint32_t* win_lanes,
                                     uint32_t        pos0,
                                     uint32_t        win_len) {
    const uint32_t v   = blockIdx.x; // 0..47
    const uint32_t s   = blockIdx.y; // 0..3 (k, v, attn, mlp)
    const uint32_t tid = threadIdx.x;
    if (v >= kNumVisits || s >= 4u || win_len == 0u) return;

    const uint32_t n_move = min(win_len, 16u);
    constexpr uint64_t kStreamRowBytes[4] = {
        kKVDim * sizeof(uint16_t),
        kKVDim * sizeof(uint16_t),
        kHiddenSize * sizeof(uint16_t),
        kHiddenSize * sizeof(uint16_t),
    };
    constexpr uint64_t kVisitBytes =
        static_cast<uint64_t>(kConvRingRows) *
        (kStreamRowBytes[0] + kStreamRowBytes[1] + kStreamRowBytes[2] + kStreamRowBytes[3]);

    uint64_t s_off = 0ULL;
    for (uint32_t q = 0u; q < s; ++q) s_off += static_cast<uint64_t>(kConvRingRows) * kStreamRowBytes[q];
    uint8_t* ring_ptr = conv_rings + static_cast<uint64_t>(v) * kVisitBytes + s_off;

    const uint64_t rbytes = kStreamRowBytes[s];
    const uint64_t n64    = rbytes >> 3u;
    for (uint64_t idx = tid; idx < n64; idx += 256ULL) {
        uint64_t tmp[16];
        for (uint32_t i = 0u; i < n_move; ++i) {
            const uint32_t sp = (pos0 + win_lanes[i]) % kConvRingRows;
            tmp[i] = reinterpret_cast<const uint64_t*>(ring_ptr + static_cast<uint64_t>(sp) * rbytes)[idx];
        }
        for (uint32_t i = 0u; i < n_move; ++i) {
            const uint32_t dp = (pos0 + i) % kConvRingRows;
            reinterpret_cast<uint64_t*>(ring_ptr + static_cast<uint64_t>(dp) * rbytes)[idx] = tmp[i];
        }
    }
}

__global__ void k_compact_full_slab(uint8_t*        slab,
                                    const int32_t*  page_table,
                                    const uint32_t* win_lanes,
                                    uint32_t        pos0,
                                    uint32_t        win_len,
                                    uint32_t        page_tokens,
                                    uint64_t        head_row_bytes,
                                    uint64_t        visit_stride_bytes) {
    const uint32_t fv  = blockIdx.x; // 0..7
    const uint32_t tid = threadIdx.x;
    if (fv >= kNumFullVisits || win_len == 0u || head_row_bytes == 0ULL) return;

    const uint32_t n_move  = min(win_len, 16u);
    uint8_t*       v_slab  = slab + static_cast<uint64_t>(fv) * visit_stride_bytes;
    const uint64_t h_u64   = head_row_bytes >> 3u;
    const uint64_t tot_u64 = h_u64 * kNumKVHeads;

    for (uint64_t idx = tid; idx < tot_u64; idx += 256ULL) {
        const uint32_t kvh = static_cast<uint32_t>(idx / h_u64);
        const uint64_t off = (idx % h_u64) << 3u;
        uint64_t tmp[16];
        for (uint32_t i = 0u; i < n_move; ++i) {
            const uint32_t pos = pos0 + win_lanes[i];
            const uint64_t row = kv_row_index(pos, kvh, true, kNumKVHeads, 0u, page_tokens, page_table);
            tmp[i] = *reinterpret_cast<const uint64_t*>(v_slab + row * head_row_bytes + off);
        }
        for (uint32_t i = 0u; i < n_move; ++i) {
            const uint32_t pos = pos0 + i;
            const uint64_t row = kv_row_index(pos, kvh, true, kNumKVHeads, 0u, page_tokens, page_table);
            *reinterpret_cast<uint64_t*>(v_slab + row * head_row_bytes + off) = tmp[i];
        }
    }
}

// ============================================================================
// 5. Wave32 Orthogonal WHT-128 Butterfly Kernel (`||H(H(x)) - x|| < 1e-6`)
// Grid: (ceil(num_vecs / 8), 1, 1), Block: (256, 1, 1) (8 waves, 1 vec/wave)
// ============================================================================
__global__ void k_wht128_f32(const float* in_f32, float* out_f32, uint32_t num_vecs) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t vid  = blockIdx.x * 8u + wave;
    if (vid >= num_vecs) return;

    const uint64_t off = static_cast<uint64_t>(vid) * kHeadDim + lane * 4u;
    const float4   v   = *reinterpret_cast<const float4*>(in_f32 + off);
    const float4   w   = wht128_wave32(v, lane);
    *reinterpret_cast<float4*>(out_f32 + off) = w;
}

} // namespace

// ============================================================================
// Pure-C++ Launch Wrappers
// ============================================================================
void hip_launch_kv_ring_unroll(void* hip_stream,
                               const void* swa_kv_rings,
                               const void* conv_rings,
                               const void* full_hot_bf16,
                               const void* dflash_kv_rings,
                               void* flat_snapshot,
                               uint32_t prompt_len,
                               uint32_t ring_capacity,
                               uint32_t kv_dtype,
                               bool include_dflash) {
    if (prompt_len == 0u || flat_snapshot == nullptr) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    const KvPlaneBytes pb = compute_plane_bytes(kv_dtype);
    const uint32_t swa_rows = (prompt_len < ring_capacity) ? prompt_len : ring_capacity;
    uint8_t* dst = static_cast<uint8_t*>(flat_snapshot);
    uint64_t off = 0ULL;

    if (swa_kv_rings != nullptr && swa_rows > 0u) {
        hipLaunchKernelGGL(
            k_swa_ring_unroll_reroll,
            dim3(swa_rows, kNumLocalVisits, 1u), dim3(256u, 1u, 1u), 0, st,
            const_cast<uint8_t*>(static_cast<const uint8_t*>(swa_kv_rings)),
            dst + off, prompt_len, swa_rows, swa_rows, ring_capacity, kv_dtype, false);
        off += static_cast<uint64_t>(kNumLocalVisits) * swa_rows * pb.visit_tok;
    }

    if (conv_rings != nullptr) {
        hipLaunchKernelGGL(
            k_conv_ring_unroll_reroll,
            dim3(kConvRingRows, kNumVisits, 1u), dim3(256u, 1u, 1u), 0, st,
            const_cast<uint8_t*>(static_cast<const uint8_t*>(conv_rings)),
            dst + off, prompt_len, prompt_len, false);
        constexpr uint64_t kConvBytes =
            static_cast<uint64_t>(kNumVisits) * kConvRingRows *
            (kKVDim + kKVDim + kHiddenSize + kHiddenSize) * sizeof(uint16_t);
        off += kConvBytes;
    }

    if (include_dflash && dflash_kv_rings != nullptr) {
        const uint32_t df_rows = (prompt_len < kDFlashKvRingCap) ? prompt_len : kDFlashKvRingCap;
        hipLaunchKernelGGL(
            k_dflash_ring_unroll_reroll,
            dim3(df_rows, kDFlashNumLayers * 2u, 1u), dim3(256u, 1u, 1u), 0, st,
            const_cast<uint8_t*>(static_cast<const uint8_t*>(dflash_kv_rings)),
            dst + off, prompt_len, df_rows, df_rows, false);
        off += static_cast<uint64_t>(kDFlashNumLayers) * 2ULL * df_rows * kKVDim * sizeof(uint16_t);
    }

    if (full_hot_bf16 != nullptr) {
        constexpr uint64_t kHotBytes =
            static_cast<uint64_t>(kNumFullVisits) * (kSinkAnchorTokens + kHotTailTokens) *
            (2ULL * kKVDim * sizeof(uint16_t));
        const uint64_t n64 = kHotBytes >> 3u;
        hipLaunchKernelGGL(
            k_copy_u64,
            dim3(static_cast<uint32_t>((n64 + 255ULL) / 256ULL), 1u, 1u), dim3(256u, 1u, 1u), 0, st,
            static_cast<const uint64_t*>(full_hot_bf16),
            reinterpret_cast<uint64_t*>(dst + off), n64);
    }
}

void hip_launch_kv_ring_reroll(void* hip_stream,
                               void* swa_kv_rings,
                               void* conv_rings,
                               void* full_hot_bf16,
                               void* dflash_kv_rings,
                               const void* flat_snapshot,
                               uint32_t prompt_len,
                               uint32_t resume_len,
                               uint32_t ring_capacity,
                               uint32_t kv_dtype,
                               bool include_dflash) {
    if (prompt_len == 0u || flat_snapshot == nullptr) return;
    if (resume_len == 0u || resume_len > prompt_len) resume_len = prompt_len;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    const KvPlaneBytes pb = compute_plane_bytes(kv_dtype);
    const uint32_t swa_rows = (prompt_len < ring_capacity) ? prompt_len : ring_capacity;
    const uint32_t backoff  = prompt_len - resume_len;
    const uint32_t swa_rest = (swa_rows > backoff) ? (swa_rows - backoff) : 0u;

    const uint8_t* src = static_cast<const uint8_t*>(flat_snapshot);
    uint64_t       off = 0ULL;

    if (swa_kv_rings != nullptr && swa_rows > 0u) {
        if (swa_rest > 0u) {
            hipLaunchKernelGGL(
                k_swa_ring_unroll_reroll,
                dim3(swa_rest, kNumLocalVisits, 1u), dim3(256u, 1u, 1u), 0, st,
                static_cast<uint8_t*>(swa_kv_rings),
                const_cast<uint8_t*>(src + off),
                prompt_len, swa_rest, swa_rows, ring_capacity, kv_dtype, true);
        }
        off += static_cast<uint64_t>(kNumLocalVisits) * swa_rows * pb.visit_tok;
    }

    if (conv_rings != nullptr) {
        hipLaunchKernelGGL(
            k_conv_ring_unroll_reroll,
            dim3(kConvRingRows, kNumVisits, 1u), dim3(256u, 1u, 1u), 0, st,
            static_cast<uint8_t*>(conv_rings),
            const_cast<uint8_t*>(src + off),
            prompt_len, resume_len, true);
        constexpr uint64_t kConvBytes =
            static_cast<uint64_t>(kNumVisits) * kConvRingRows *
            (kKVDim + kKVDim + kHiddenSize + kHiddenSize) * sizeof(uint16_t);
        off += kConvBytes;
    }

    if (include_dflash && dflash_kv_rings != nullptr) {
        const uint32_t df_rows = (prompt_len < kDFlashKvRingCap) ? prompt_len : kDFlashKvRingCap;
        const uint32_t df_rest = (df_rows > backoff) ? (df_rows - backoff) : 0u;
        if (df_rest > 0u) {
            hipLaunchKernelGGL(
                k_dflash_ring_unroll_reroll,
                dim3(df_rest, kDFlashNumLayers * 2u, 1u), dim3(256u, 1u, 1u), 0, st,
                static_cast<uint8_t*>(dflash_kv_rings),
                const_cast<uint8_t*>(src + off),
                prompt_len, df_rest, df_rows, true);
        }
        off += static_cast<uint64_t>(kDFlashNumLayers) * 2ULL * df_rows * kKVDim * sizeof(uint16_t);
    }

    if (full_hot_bf16 != nullptr) {
        constexpr uint64_t kHotBytes =
            static_cast<uint64_t>(kNumFullVisits) * (kSinkAnchorTokens + kHotTailTokens) *
            (2ULL * kKVDim * sizeof(uint16_t));
        const uint64_t n64 = kHotBytes >> 3u;
        hipLaunchKernelGGL(
            k_copy_u64,
            dim3(static_cast<uint32_t>((n64 + 255ULL) / 256ULL), 1u, 1u), dim3(256u, 1u, 1u), 0, st,
            reinterpret_cast<const uint64_t*>(src + off),
            static_cast<uint64_t*>(full_hot_bf16), n64);
    }
}

void hip_launch_kv_tree_compact(void* hip_stream,
                                void* swa_kv_rings,
                                void* conv_rings,
                                void* full_kv_slab_k,
                                void* full_kv_slab_v,
                                const void* page_table,
                                const void* win_lanes,
                                uint32_t pos0,
                                uint32_t win_len,
                                uint32_t ring_capacity,
                                uint32_t page_tokens,
                                uint32_t kv_dtype,
                                uint32_t num_full_pages_per_visit) {
    if (win_len == 0u || win_lanes == nullptr) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    const KvPlaneBytes pb = compute_plane_bytes(kv_dtype);

    if (swa_kv_rings != nullptr) {
        hipLaunchKernelGGL(
            k_compact_swa_rings,
            dim3(kNumLocalVisits, 4u, 1u), dim3(256u, 1u, 1u), 0, st,
            static_cast<uint8_t*>(swa_kv_rings),
            static_cast<const uint32_t*>(win_lanes),
            pos0, win_len, ring_capacity, kv_dtype);
    }

    if (conv_rings != nullptr) {
        hipLaunchKernelGGL(
            k_compact_conv_rings,
            dim3(kNumVisits, 4u, 1u), dim3(256u, 1u, 1u), 0, st,
            static_cast<uint8_t*>(conv_rings),
            static_cast<const uint32_t*>(win_lanes),
            pos0, win_len);
    }

    if (page_table != nullptr && num_full_pages_per_visit > 0u) {
        const uint64_t n_tok = static_cast<uint64_t>(num_full_pages_per_visit) * page_tokens;
        if (full_kv_slab_k != nullptr) {
            hipLaunchKernelGGL(
                k_compact_full_slab,
                dim3(kNumFullVisits, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
                static_cast<uint8_t*>(full_kv_slab_k),
                static_cast<const int32_t*>(page_table),
                static_cast<const uint32_t*>(win_lanes),
                pos0, win_len, page_tokens,
                pb.tok[0] / kNumKVHeads, n_tok * pb.tok[0]);
        }
        if (full_kv_slab_v != nullptr) {
            hipLaunchKernelGGL(
                k_compact_full_slab,
                dim3(kNumFullVisits, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
                static_cast<uint8_t*>(full_kv_slab_v),
                static_cast<const int32_t*>(page_table),
                static_cast<const uint32_t*>(win_lanes),
                pos0, win_len, page_tokens,
                pb.tok[1] / kNumKVHeads, n_tok * pb.tok[1]);
        }
    }
}

void hip_launch_wht128(void* hip_stream,
                       const void* in_f32,
                       void* out_f32,
                       uint32_t num_vecs) {
    if (num_vecs == 0u || in_f32 == nullptr || out_f32 == nullptr) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    hipLaunchKernelGGL(
        k_wht128_f32,
        dim3((num_vecs + 7u) / 8u, 1u, 1u), dim3(256u, 1u, 1u), 0, st,
        static_cast<const float*>(in_f32),
        static_cast<float*>(out_f32),
        num_vecs);
}

} // namespace magneto::k_attn
