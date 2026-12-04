#pragma once

// core/cache/kv_pool_views.hpp — Per-visit, DFlash2, and DSpark DeviceView slicers
// matching the discrete-VRAM KV pool & kernel stride layout (ZERO host_ptr!).

#include "cache_internal.hpp"
#include "magneto/kv_cache.hpp"

namespace magneto {

struct VisitKVViews {
    DeviceView kv_cache_k, kv_cache_v;        // SWA: [8,1040,128]; Full: [num_pages,8,page_tokens,128]
    DeviceView kv_scales_k, kv_scales_v;      // FP16 scales when kv_dtype != BF16
    DeviceView kv_hot_bf16;                   // Full only: [68,2,8,128] BF16
    DeviceView page_table;                    // Full only: I32[max_pages]
    DeviceView conv_ring_k, conv_ring_v;      // [19, 1024] BF16
    DeviceView conv_ring_attn, conv_ring_mlp; // [19, 2304] BF16
};

struct DFlashKVViews {
    DeviceView kv_k[cache::geom::kDFlashNumLayers];  // [ring_cap, 8, 128] BF16 per layer (5 layers)
    DeviceView kv_v[cache::geom::kDFlashNumLayers];  // [ring_cap, 8, 128] BF16 per layer (5 layers)
    uint32_t   ring_cap = cache::geom::kDFlashSlidingWindow + 64u; // 2112 >= 2048 + max block rows (64)
};

struct DSparkKVViews {
    DeviceView kv_k[cache::geom::kDsparkNumLayers];  // L0,L2: [1040, 8, 128] BF16 ring; L1: [dspark_l1_cap, 8, 128] BF16 linear
    DeviceView kv_v[cache::geom::kDsparkNumLayers];  // L0,L2: [1040, 8, 128] BF16 ring; L1: [dspark_l1_cap, 8, 128] BF16 linear
    DeviceView f_rnn_ring;                           // [64, 2304] BF16
    uint32_t   dspark_ring_cap = cache::geom::kSlidingWindow + kRingMargin; // 1040 (for L0 & L2)
    uint32_t   dspark_l1_cap   = 0;                  // Unbounded linear capacity (for L1)
};

VisitKVViews  get_visit_kv_views(const KVCacheManager& mgr, const SequenceKVState& slot, uint32_t visit_idx);
DFlashKVViews get_dflash_kv_views(const SequenceKVState& slot);
DSparkKVViews get_dspark_kv_views(const SequenceKVState& slot);

} // namespace magneto
