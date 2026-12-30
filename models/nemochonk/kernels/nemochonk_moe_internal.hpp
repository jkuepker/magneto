#pragma once

// models/nemochonk/kernels/nemochonk_moe_internal.hpp -- private glue between the IEEE-strict MoE TU
// (nemochonk_dsa_moe.hip: validation, on-device bucketing, the ordered k-reduce) and the fast-math grouped WMMA TU
// (nemochonk_moe_wmma.hip). Pure C++20 (no HIP headers); included only by those two `.hip` TUs.

#include "nemochonk_dsa_moe.hpp"

#include <cstdint>

namespace magneto::nemochonk::detail {

// Raw device pointers of one grouped MoE launch (workspace already carved; tiles / cnt / offs / sorted / scal written
// on device by the bucketing kernel that precedes this call on the same stream).
struct NcMoeGroupedArgs {
    void*           stream  = nullptr;  // hipStream_t
    const uint16_t* x       = nullptr;  // BF16 [T, k_in]
    const uint8_t*  w1      = nullptr;  // [E, n_inter, k_in / 2]
    const uint8_t*  s1      = nullptr;  // [E, n_inter, k_in / 32]
    const uint8_t*  w2      = nullptr;  // [E, k_in, n_inter / 2]
    const uint8_t*  s2      = nullptr;  // [E, k_in, n_inter / 32]
    const uint32_t* cnt     = nullptr;  // [E] pairs per expert
    const uint32_t* offs    = nullptr;  // [E + 1] exclusive scan of cnt
    const uint32_t* sorted  = nullptr;  // [P] pair ids grouped by expert
    const void*     tiles   = nullptr;  // uint2 {expert, m0} [max_tiles]
    const uint32_t* scal    = nullptr;  // [0] = valid pairs, [1] = num_tiles
    float*          inter   = nullptr;  // F32 [P, n_inter] (clamped_relu2 applied; F32-inter path)
    uint8_t*        inter_q = nullptr;  // [NC-W10] U8 E4M3 [P, n_inter] in fragment K order (E4M3-inter path)
    float*          inter_s = nullptr;  // [NC-W10] F32 [P, n_inter / 32] per-32 block scales (E4M3-inter path)
    float*          part    = nullptr;  // F32 [P, k_in] unweighted stage-2 rows
    uint32_t        topk = 0, k_in = 0, n_inter = 0, max_tiles = 0;
    float           clamp_scale = 16.0f;
};

// Stage 1 then stage 2 grouped WMMA (enqueue only; fixed upper-bound grids with a device early exit on the tile
// count -> HipGraph capturable).
Status nc_moe_grouped_wmma_run(const NcMoeGroupedArgs& a);

// Same contract / args / workspace as nc_moe_grouped_wmma_run, but both stages run native FP8 WMMA
// (`v_wmma_f32_16x16x16_fp8_fp8`): MXFP4 weights -> exact E4M3FN bytes (v_perm, scale NOT folded), activations
// quantized per (row, 32-K block) to E4M3FN (scale = amax / 448) while staging into LDS, per-block FP32 rescale
// acc += blk * (sc_w * sc_x). Writes inter (clamped_relu2 applied, F32) and part (F32) exactly like the BF16 runner.
// Used by launch_mxfp4_moe_forward_grouped_fp8 (nemochonk_moe_wmma.hip).
Status nc_moe_grouped_fp8_wmma_run(const NcMoeGroupedArgs& a);

// [NC-W10] Same FP8 WMMA math, 0-bit identical `part` / `out`, but Stage 1 quantizes `clamped_relu2` directly into
// `a.inter_q` (E4M3FN in `{0,2,4,6,1,3,5,7}` order) + `a.inter_s` (F32 amax/448 per 32-elem block) and Stage 2 loads
// `inter_q` / `inter_s` directly into LDS with zero Stage-2 quantization.
Status nc_moe_grouped_fp8_e4m3_inter_wmma_run(const NcMoeGroupedArgs& a);

} // namespace magneto::nemochonk::detail
