#pragma once

// core/kernels/fitq2_head_screen_v2.hpp — Pure-C++20 ABI for the FITQ 2.0 HeadScreen v2 multi-row stages
// (`gfx1201`): a ONE-PASS WMMA pruned fallback (M <= 16) and a full-cache-line WMMA 4-bit screen.
//
// Both are drop-in replacements for ONE stage of `launch_fitq2_hs_pipeline` (`fitq2_head_screen.hip`) and operate on
// that pipeline's existing workspace arrays, passed as raw device pointers. ZERO `<hip/hip_runtime.h>` leakage.

#include "fitq2_head_screen.hpp"

#include <cstdint>

namespace magneto::kernels {

inline constexpr uint32_t kFitq2HsV2MaxRows  = 16u;   // == pipeline chunk (`kHsRows`)
inline constexpr uint32_t kFitq2HsV2FbStride = 96u;   // == `kHsFbBlocks` (row stride of fb_bits / fb_uid)
inline constexpr uint32_t kFitq2HsV2SeedCap  = 512u;  // == `kHsSeedCap` (row stride of seed_ids)
inline constexpr uint32_t kFitq2HsV2MaxK     = 2048u;

// ---------------------------------------------------------------------------------------------------------------------
// One-pass pruned fallback (replaces the `ceil(M/4)` launches of `k_fitq2_hs_fallback_dedup_p1`).
// ---------------------------------------------------------------------------------------------------------------------
struct Fitq2HsV2FallbackWs {
    const float*    u_buf;      // [M][Vp]   upper bounds (read only for rows with a finite threshold)
    const uint32_t* need_fb;    // [M]
    const uint32_t* late_fb;    // [M]
    const uint32_t* seed_bits;  // [32]      words 0..15 local exact seed, 16..31 P2P threshold
    uint32_t*       fb_bits;    // [M][96]
    uint32_t*       fb_uid;     // [M][96]
};

// Block count used for `M` rows. The SAME value must be passed to `k_fitq2_hs_fallback_p2` as `fb_blks`.
uint32_t fitq2_hs_v2_fallback_blocks(uint32_t M) noexcept;

// M in [1, 16], K in {multiple of 64, <= 2048}, effective a8 block a multiple of 64, Packed (V_stride % 16 == 0) or Plain8.
bool fitq2_hs_v2_fallback_supported(uint32_t M, uint32_t V_search, uint32_t V_stride, uint32_t K,
                                    uint32_t a8_block_size, FitqStorageKind kind, Fitq2CodeType code) noexcept;

// For every row m with `(need_fb[m] | late_fb[m]) != 0` writes `fb_bits/fb_uid[m * 96 + b]`, `b < fb_blks`
// (exact FP32 logit bits + id of the block-local argmax, NaN / 0xFFFFFFFF when the block saw no candidate).
// Rows that need no fallback are left untouched; the kernel is a no-op when none does. `use_thr != 0` also applies the
// P2P threshold exactly as the v1 kernel does. Returns false (nothing launched) when the shape is unsupported.
bool launch_fitq2_hs_v2_fallback_p1(void* stream,
                                    const void* a_i8,
                                    const void* scale_blk_f32,
                                    const void* wsuma_f32,
                                    const void* w_payload,
                                    const void* s_row_f32,
                                    FitqStorageKind kind,
                                    Fitq2CodeType code,
                                    float unit,
                                    uint32_t a8_block_size,
                                    const Fitq2HsV2FallbackWs& ws,
                                    uint32_t M,
                                    uint32_t V_search,
                                    uint32_t V_stride,
                                    uint32_t K,
                                    uint32_t Vp,
                                    uint32_t use_thr);

// ---------------------------------------------------------------------------------------------------------------------
// 4-bit rigorous screen (replaces `k_fitq2_hs_screen_wmma<true>`; same upper-bound formula and FP32 order).
// ---------------------------------------------------------------------------------------------------------------------
struct Fitq2HsV2ScreenWs {
    const float* a_gsum;    // [M][256]
    const float* a_seg;     // [M][8]
    const float* m_scal;    // [3][16]
    uint32_t*    seed_ids;  // [M][512]
    float*       u_buf;     // [M][Vp]
};

// Same block count as the v1 pipeline's screen (`nb`; the eval stage derives `nbe = (nb + 7) / 8` from it).
uint32_t fitq2_hs_v2_screen_blocks(uint32_t V_search) noexcept;

// M in [1, 16], K a multiple of 256 and <= 2048, effective a8 block a multiple of 32.
bool fitq2_hs_v2_screen_supported(uint32_t M, uint32_t K, uint32_t a8_block_size) noexcept;

bool launch_fitq2_hs_v2_screen_wmma(void* stream,
                                    const void* a_i8,
                                    const void* scale_blk_f32,
                                    const void* q4_data,
                                    const void* gscale_u8,
                                    const void* beta_f16,
                                    const void* s_row_f32,
                                    const Fitq2HsV2ScreenWs& ws,
                                    FitqStorageKind kind,
                                    Fitq2CodeType code,
                                    float unit,
                                    uint32_t a8_block_size,
                                    uint32_t M,
                                    uint32_t V_search,
                                    uint32_t Vp,
                                    uint32_t K,
                                    uint32_t nb);

} // namespace magneto::kernels
