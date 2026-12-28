// core/kernels/fitq2_head_screen.hip — IEEE-Strict `gfx1201` (RDNA 4, wave32) Exact 0-Bit-Diff
// FITQ 2.0 HeadScreen (`Packed fq0p5..fq6` AND `Plain8`, block-128 dynamic A8, FP32 `s_row`, `rot_out == 1`)
// + 4-bit IU8 WMMA Top-16 Screen + TP=2 Cross-Rank P2P Seed Exchange.
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`) by `cmake/HipR9700.cmake`.
// Invariants:
//   - ZERO compiler warnings (`-Wall -Wextra -Werror`).
//   - ZERO spills (`PRIV=0, VSP=0, SSP=0`) across EVERY kernel.
//   - LDS-only barriers (`lds_barrier()` / `s_wait_dscnt 0`) in all compute kernels;
//     ONLY `k_fitq2_hs_p2p_seed_max` (`dim3(1) x dim3(32)`) uses `__HIP_MEMORY_SCOPE_SYSTEM` atomics/fences.
//   - 100% HipGraph capture/replay safe (zero host syncs, fixed grids, device-side pruned fallback).
//   - All grids avoid the gfx1201 2048-wave dispatch stall (`2048*k +- 64`).
//
// Exact reference (`k_fitq2_dense_a8_simt` with `rot_out == 1`, `out_is_f32 == true`, `N > 8192`):
//     acc_f32 = 0.0f
//     for b in 0 .. K/b_a8 - 1:
//         tot_b = sum_{k in blk b} int32(a_i8[m, k]) * int32(q[r, k])   (exact int32)
//         acc_f32 += scale_blk_f32[m * num_blks + b] * float(tot_b)     (sequential FP32)
//     logit = (s_row_f32[r] * eff_unit) * (acc_f32 - centre * wsuma_f32[m])
//
// Rigorous upper bound proof (block-128 scales `sc_b >= 0`, `sc_b <= 1e18`, `wsuma_m` finite):
//   Each 32-element group `g` lies inside block `b = g / gpb` (`gpb = b_a8 / 32 >= 1`).
//   Let `T_real = sum_b sc_b * tot_b - centre * wsuma_m = D_real + E_real`, where
//     `D_real = sum_g sc_{b(g)} * (lo_g * raw_gsum_g + (span_g / Q) * sdot_g) - centre * wsuma_m` (`Q = 15` or `3`),
//     `E_real = sum_k (sc_{b(k)} * a_k) * (q_k - q_hat_k)`.
//   1. Quantization residual: `|E_real| <= sum_s a_seg[m, s] * beta[r, s]` by Cauchy-Schwarz per segment,
//      with `beta[r, s] >= ||e_seg(s)||_2` (rounded UP to FP16 with `1 + 1e-4`) and
//      `a_seg[m, s] >= ||(sc_{b(k)} * a_k)_{k in seg(s)}||_2` (scale-normalized sqrt, rounded UP with `1.0002f`).
//   2. Exact-path + screen-path FP32 rounding (`u = 2^-24`, Higham):
//      `|T_exact_f32 - D_f| <= u * ((G + num_blks + 12) * 255 * L1_scaled + 520 * |wsuma_m|)`.
//      With `slop_a[m] = 4 * 2^-23 * ((G + 16) * 255 * L1_scaled + 600 * |wsuma_m|)` (>= 4x margin):
//      `u_r = c * D_f + |c| * ((pb + slop_a[m]) * 1.0002f + 1e-5f * |D_f|) + 1e-20f >= exact_logit_r`,
//      where `c = s_row_f32[r] * eff_unit`. Any non-finite `u_r` is clamped to `+inf` (never pruned).

#include "fitq2_head_screen.hpp"
#include "fitq2_head_screen_v2.hpp"
#include "fitq2_device.cuh"

#include <cstdlib>

namespace magneto::kernels {

using namespace fitq2_dev;

namespace {

// ============================================================================
// 1. Constants & Shared Workspace Layout (Byte-Identical to `fitq_head_screen.hip`)
// ============================================================================

constexpr uint32_t kHsRows           = kFitqPlain8HsMaxRows;      // 16 token rows per chunk
constexpr uint32_t kHsGMax           = kFitqPlain8HsMaxK / 32u;   // 256 groups (K <= 8192)
constexpr uint32_t kHsSeedCap        = 512u;
constexpr uint32_t kHsEvalCap        = 64u;
constexpr uint32_t kHsCandCap        = 4096u;
constexpr uint32_t kHsFbBlocks       = 96u;   // External `HsLayout` ABI stride (`ws.fb_bits`/`ws.fb_uid`)
static_assert(kHsFbBlocks == kFitq2HsV2FbStride, "HsLayout fb_bits/fb_uid stride must match HeadScreen v2");
constexpr uint32_t kHsFbGridBlocks   = 128u;  // 128 * 8 = 1024 waves (< 1984), exact 2 WGs/CU on 64 CUs

bool hs2_v2_screen_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* v = std::getenv("MAGNETO_FITQ2_HS_V2_SCREEN");
        // [A/B pruned] v2 screen regressed DFlash lru (-24.9 tok/s vs v1 128B screen_wmma) -> opt-in default 0.
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

bool hs2_v2_fb_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* v = std::getenv("MAGNETO_FITQ2_HS_V2_FB");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}
static_assert(kHsFbGridBlocks <= 128u && 2u * kHsFbGridBlocks <= kHsCandCap,
              "Fallback 128-block scratch must fit in ws.cand_ids and fallback_p2 (128 threads)");
constexpr uint32_t kHsFilterBlkMax   = 60u;
constexpr uint32_t kHsNanBits        = 0x7FC00000u;
constexpr uint32_t kHsNoId           = 0xFFFFFFFFu;
constexpr uint32_t kHsTop16Blks      = 15u;  // 15 * 16 * 8 = 1920 waves (< 1984 for all M <= 16)
constexpr uint32_t kHsTop16PerBlk    = 16u;  // 15 * 16 = 240 candidates per row
constexpr uint32_t kHsTop16Rescore   = 64u;
constexpr uint32_t kHsThrWordOff     = kHsRows; // P2P threshold lives at seed_bits[16..31]
constexpr uint64_t kHsP2PSpinDefault = 200000000ull;
constexpr float    kHsInv15          = 1.0f / 15.0f;
constexpr float    kHsInv3           = 1.0f / 3.0f;
constexpr float    kHsScaleMax       = 1.0e18f;
constexpr float    kHsWsumaMax       = 1.0e28f;

struct HsWs {
    float*    a_gsum;     // [16][256] scaled group sums: scale_blk[m, b] * float(sum_{k in g} a_i8[m, k])
    float*    a_seg;      // [16][8]   segment L2 norms of (scale_blk * a_i8), rounded UP
    float*    m_scal;     // [3][16]   row 0: ok_flag (1.0f / 0.0f), row 1: wsuma_f32[m], row 2: slop_a[m]
    uint32_t* seed_ids;   // [16][512]
    uint32_t* eval_bits;  // [16][64]
    uint32_t* eval_ids;   // [16][64]
    uint32_t* seed_bits;  // [16] (+ words 16..31: P2P threshold bits inside the 256-B aligned slot)
    uint32_t* seed_uid;   // [16]
    uint32_t* cand_cnt;   // [16]
    uint32_t* need_fb;    // [16]
    uint32_t* late_fb;    // [16]
    uint32_t* cand_ids;   // [16][4096]
    uint32_t* fb_bits;    // [16][96]
    uint32_t* fb_uid;     // [16][96]
    float*    u_buf;      // [rows][Vp]
};

struct HsLayout {
    uint64_t a_gsum, a_seg, m_scal, seed_ids, eval_bits, eval_ids, seed_bits, seed_uid, cand_cnt, need_fb, late_fb,
        cand_ids, fb_bits, fb_uid, u_buf, total;
};

constexpr uint64_t hs_align256(uint64_t x) noexcept { return (x + 255ULL) & ~255ULL; }
constexpr uint64_t hs_vpad(uint32_t V) noexcept { return (static_cast<uint64_t>(V) + 3ULL) & ~3ULL; }

HsLayout hs_layout(uint32_t V_stride, uint32_t rows) noexcept {
    HsLayout L{};
    uint64_t off = 0;
    auto take = [&off](uint64_t bytes) {
        const uint64_t o = off;
        off += hs_align256(bytes);
        return o;
    };
    L.a_gsum    = take(uint64_t(kHsRows) * kHsGMax * 4ULL);
    L.a_seg     = take(uint64_t(kHsRows) * 8ULL * 4ULL);
    L.m_scal    = take(3ULL * kHsRows * 4ULL);
    L.seed_ids  = take(uint64_t(kHsRows) * kHsSeedCap * 4ULL);
    L.eval_bits = take(uint64_t(kHsRows) * kHsEvalCap * 4ULL);
    L.eval_ids  = take(uint64_t(kHsRows) * kHsEvalCap * 4ULL);
    L.seed_bits = take(kHsRows * 4ULL);
    L.seed_uid  = take(kHsRows * 4ULL);
    L.cand_cnt  = take(kHsRows * 4ULL);
    L.need_fb   = take(kHsRows * 4ULL);
    L.late_fb   = take(kHsRows * 4ULL);
    L.cand_ids  = take(uint64_t(kHsRows) * kHsCandCap * 4ULL);
    L.fb_bits   = take(uint64_t(kHsRows) * kHsFbBlocks * 4ULL);
    L.fb_uid    = take(uint64_t(kHsRows) * kHsFbBlocks * 4ULL);
    L.u_buf     = take(uint64_t(rows) * hs_vpad(V_stride) * 4ULL);
    L.total     = off;
    return L;
}

HsWs hs_bind(void* base, uint32_t V_stride, uint32_t rows) noexcept {
    const HsLayout L = hs_layout(V_stride, rows);
    auto* b = static_cast<uint8_t*>(base);
    HsWs w{};
    w.a_gsum    = reinterpret_cast<float*>(b + L.a_gsum);
    w.a_seg     = reinterpret_cast<float*>(b + L.a_seg);
    w.m_scal    = reinterpret_cast<float*>(b + L.m_scal);
    w.seed_ids  = reinterpret_cast<uint32_t*>(b + L.seed_ids);
    w.eval_bits = reinterpret_cast<uint32_t*>(b + L.eval_bits);
    w.eval_ids  = reinterpret_cast<uint32_t*>(b + L.eval_ids);
    w.seed_bits = reinterpret_cast<uint32_t*>(b + L.seed_bits);
    w.seed_uid  = reinterpret_cast<uint32_t*>(b + L.seed_uid);
    w.cand_cnt  = reinterpret_cast<uint32_t*>(b + L.cand_cnt);
    w.need_fb   = reinterpret_cast<uint32_t*>(b + L.need_fb);
    w.late_fb   = reinterpret_cast<uint32_t*>(b + L.late_fb);
    w.cand_ids  = reinterpret_cast<uint32_t*>(b + L.cand_ids);
    w.fb_bits   = reinterpret_cast<uint32_t*>(b + L.fb_bits);
    w.fb_uid    = reinterpret_cast<uint32_t*>(b + L.fb_uid);
    w.u_buf     = reinterpret_cast<float*>(b + L.u_buf);
    return w;
}

// ============================================================================
// 2. Runtime FITQ 2.0 Code Spec (`CT = 0..13`) + Specialized `fq6` (`CT = 14`) & `Plain8`
// ============================================================================

enum class Fq2Mode : int {
    Plain8    = 0,
    PackedFq6 = 1,
    PackedRt  = 2,
};

struct Fitq2RtSpec {
    uint32_t family;   // Fitq2Family (0..5)
    uint32_t V;        // 16, 8, or 4
    uint32_t L;        // 32 or 24
    uint32_t kScBits;  // 6..12
    uint32_t f_bits;   // 0..4
    uint32_t sc;       // 1, 3, or 4
    uint32_t delta;    // 0, 4, 7, or 8
    uint32_t Wc;       // 4..20
    uint32_t Wf;       // 0..32
    uint32_t W;        // 4..48
    uint32_t steps;    // 16, 32, or 64
};

Fitq2RtSpec make_fitq2_rt_spec(Fitq2CodeType code) noexcept {
    const Fitq2CodeSpec* sp = fitq2_code_spec(code);
    Fitq2RtSpec rt{};
    if (sp == nullptr) return rt;
    rt.family  = static_cast<uint32_t>(sp->family);
    rt.V       = sp->V;
    rt.L       = sp->L;
    rt.kScBits = sp->kS_c;
    rt.f_bits  = sp->f_bits;
    rt.sc      = sp->sc;
    rt.delta   = sp->delta;
    rt.Wc      = sp->W_c;
    rt.Wf      = sp->W_f;
    rt.W       = sp->W;
    rt.steps   = sp->tile_steps();
    return rt;
}

struct Fitq2RtLaneMap {
    uint8_t j0_0, j1_0, off0;
    uint8_t j0_1, j1_1, off1;
    uint8_t n, k_half;
};

__device__ __forceinline__ Fitq2RtLaneMap make_fitq2_rt_lane_map(const Fitq2RtSpec& sp, uint32_t lane) {
    const uint32_t B_c    = sp.Wc << 5; // Exact for all 15 full 256-val FITQ 2.0 tiles
    const uint32_t n      = lane & 15u;
    const uint32_t k_half = lane >> 4;
    Fitq2RtLaneMap m{};
    m.n      = static_cast<uint8_t>(n);
    m.k_half = static_cast<uint8_t>(k_half);

    if (sp.V == 16u) {
        const uint32_t t0   = n;
        const uint32_t raw0 = (t0 + 1u) * sp.kScBits + B_c - sp.L;
        const uint32_t s0_0 = (raw0 >= B_c) ? (raw0 - B_c) : raw0;
        const uint32_t j0_0 = s0_0 >> 5;
        const uint32_t j1_0 = (j0_0 + 1u < sp.Wc) ? (j0_0 + 1u) : 0u;
        m.j0_0 = static_cast<uint8_t>(j0_0);
        m.j1_0 = static_cast<uint8_t>(j1_0);
        m.off0 = static_cast<uint8_t>(s0_0 & 31u);
        m.j0_1 = static_cast<uint8_t>(t0 & 3u); // phase
        m.j1_1 = 0u;
        m.off1 = 0u;
    } else if (sp.V == 8u) {
        const uint32_t t0   = (n << 1) | k_half;
        const uint32_t raw0 = (t0 + 1u) * sp.kScBits + B_c - sp.L;
        const uint32_t s0_0 = (raw0 >= B_c) ? (raw0 - B_c) : raw0;
        const uint32_t j0_0 = s0_0 >> 5;
        const uint32_t j1_0 = (j0_0 + 1u < sp.Wc) ? (j0_0 + 1u) : 0u;
        m.j0_0 = static_cast<uint8_t>(j0_0);
        m.j1_0 = static_cast<uint8_t>(j1_0);
        m.off0 = static_cast<uint8_t>(s0_0 & 31u);
        m.j0_1 = static_cast<uint8_t>(t0 & 3u); // phase
        m.j1_1 = 0u;
        m.off1 = 0u;
    } else { // V == 4
        const uint32_t t0   = (n << 2) | (k_half << 1);
        const uint32_t t1   = t0 + 1u;
        const uint32_t raw0 = (t0 + 1u) * sp.kScBits + B_c - sp.L;
        const uint32_t s0_0 = (raw0 >= B_c) ? (raw0 - B_c) : raw0;
        const uint32_t j0_0 = s0_0 >> 5;
        const uint32_t j1_0 = (j0_0 + 1u < sp.Wc) ? (j0_0 + 1u) : 0u;
        const uint32_t raw1 = (t1 + 1u) * sp.kScBits + B_c - sp.L;
        const uint32_t s0_1 = (raw1 >= B_c) ? (raw1 - B_c) : raw1;
        const uint32_t j0_1 = s0_1 >> 5;
        const uint32_t j1_1 = (j0_1 + 1u < sp.Wc) ? (j0_1 + 1u) : 0u;
        m.j0_0 = static_cast<uint8_t>(j0_0);
        m.j1_0 = static_cast<uint8_t>(j1_0);
        m.off0 = static_cast<uint8_t>(s0_0 & 31u);
        m.j0_1 = static_cast<uint8_t>(j0_1);
        m.j1_1 = static_cast<uint8_t>(j1_1);
        m.off1 = static_cast<uint8_t>(s0_1 & 31u);
    }
    return m;
}

__device__ __forceinline__ const uint32_t* tile2_ptr_rt(const uint32_t* __restrict__ streams,
                                                        uint32_t nt_n,
                                                        uint32_t ti,
                                                        uint32_t tj,
                                                        uint32_t W) {
    return streams + (static_cast<uint64_t>(tj) * nt_n + ti) * W;
}

__device__ __forceinline__ uint2 fetch_tile2_rt_regs(const uint32_t* __restrict__ tile_ptr,
                                                     const Fitq2RtSpec& sp,
                                                     uint32_t lane) {
    const uint32_t wc = (lane < sp.Wc) ? tile_ptr[lane] : 0u;
    const uint32_t wf = (sp.Wf != 0u && lane < sp.Wf) ? tile_ptr[sp.Wc + lane] : 0u;
    return make_uint2(wc, wf);
}

__device__ __forceinline__ uint2 fetch_tile2_rt_regs_nt(const uint32_t* __restrict__ tile_ptr,
                                                        const Fitq2RtSpec& sp,
                                                        uint32_t lane) {
    const uint32_t wc = (lane < sp.Wc) ? __builtin_nontemporal_load(tile_ptr + lane) : 0u;
    const uint32_t wf = (sp.Wf != 0u && lane < sp.Wf) ? __builtin_nontemporal_load(tile_ptr + sp.Wc + lane) : 0u;
    return make_uint2(wc, wf);
}

// Non-temporal streaming load helpers (pure cache-policy hint, identical bytes -> 0-bit-diff).
// Prevents streaming multi-MB screen tables & lm_head weights from evicting activations / u_buf / KV cache in L2.
typedef uint32_t hs_v4u32 __attribute__((ext_vector_type(4)));
typedef uint32_t hs_v2u32 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint4 hs_ld_u4_nt(const uint4* p) {
    const hs_v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const hs_v4u32*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ uint2 hs_ld_u2_nt(const uint2* p) {
    const hs_v2u32 v = __builtin_nontemporal_load(reinterpret_cast<const hs_v2u32*>(p));
    return make_uint2(v.x, v.y);
}

__device__ __forceinline__ uint32_t hs_ld_u32_nt(const uint32_t* p) {
    return __builtin_nontemporal_load(p);
}

__device__ __forceinline__ uint2 unpack_tile2_rt_regs(uint2 regs,
                                                      const Fitq2RtSpec& sp,
                                                      const Fitq2RtLaneMap& m) {
    const uint32_t wc_reg = regs.x;
    if (sp.V == 16u) {
        const uint32_t w0  = __shfl(wc_reg, static_cast<int>(m.j0_0));
        const uint32_t w1  = __shfl(wc_reg, static_cast<int>(m.j1_0));
        const uint32_t st  = fitq_align_msb_window(w0, w1, m.off0);
        const uint32_t A   = st * fq2_k0(static_cast<uint32_t>(m.j0_1));
        const uint32_t S   = (sp.family == static_cast<uint32_t>(Fitq2Family::V16Tern))
                                 ? (A - ((A >> 1) & 0x55555555u))
                                 : A;
        const uint32_t sh0 = static_cast<uint32_t>(m.k_half) << 2;
        return make_uint2((S >> sh0) & 0x03030303u, (S >> (sh0 + 2u)) & 0x03030303u);
    }
    if (sp.V == 8u) {
        const uint32_t w0 = __shfl(wc_reg, static_cast<int>(m.j0_0));
        const uint32_t w1 = __shfl(wc_reg, static_cast<int>(m.j1_0));
        const uint32_t st = fitq_align_msb_window(w0, w1, m.off0);
        const uint32_t ph = static_cast<uint32_t>(m.j0_1);
        const uint32_t A  = st * fq2_k0(ph);
        if (sp.family == static_cast<uint32_t>(Fitq2Family::U4V8)) {
            return make_uint2(A & 0x0F0F0F0Fu, (A >> 4) & 0x0F0F0F0Fu);
        }
        const uint32_t B = st * fq2_k1(ph);
        return make_uint2(fq2_q2_from_word(A), fq2_q2_from_word(B));
    }

    // V == 4
    const uint32_t w0_0 = __shfl(wc_reg, static_cast<int>(m.j0_0));
    const uint32_t w1_0 = __shfl(wc_reg, static_cast<int>(m.j1_0));
    uint32_t       x0   = fitq_align_msb_window(w0_0, w1_0, m.off0);
    if (sp.L == 24u) x0 >>= 8;

    const uint32_t w0_1 = __shfl(wc_reg, static_cast<int>(m.j0_1));
    const uint32_t w1_1 = __shfl(wc_reg, static_cast<int>(m.j1_1));
    uint32_t       x1   = fitq_align_msb_window(w0_1, w1_1, m.off1);
    if (sp.L == 24u) x1 >>= 8;

    const uint32_t ph0 = static_cast<uint32_t>(m.k_half) << 1;
    const uint32_t ph1 = ph0 + 1u;

    uint32_t cv0 = 0u, cv1 = 0u;
    if (sp.family == static_cast<uint32_t>(Fitq2Family::Q2)) {
        cv0 = fq2_q2_from_word(x0 * fq2_k0(ph0));
        cv1 = fq2_q2_from_word(x1 * fq2_k0(ph1));
    } else if (sp.family == static_cast<uint32_t>(Fitq2Family::Q3)) {
        cv0 = fq2_q3_dev(x0, ph0);
        cv1 = fq2_q3_dev(x1, ph1);
    } else {
        cv0 = fq2_q4_dev(x0, ph0);
        cv1 = fq2_q4_dev(x1, ph1);
    }

    if (sp.Wf == 0u) {
        return make_uint2(cv0, cv1);
    }

    const uint32_t wf_reg = regs.y;
    const uint32_t n      = static_cast<uint32_t>(m.n);
    const uint32_t k_half = static_cast<uint32_t>(m.k_half);
    uint32_t       fv0 = 0u, fv1 = 0u;

    if (sp.f_bits == 1u) {
        const uint32_t u  = __shfl(wf_reg, static_cast<int>(n >> 1));
        const uint32_t sh = ((n & 1u) << 2) | (k_half << 1);
        fv0               = (u >> sh) & 0x01010101u;
        fv1               = (u >> (sh + 1u)) & 0x01010101u;
    } else if (sp.f_bits == 2u) {
        const uint32_t u = __shfl(wf_reg, static_cast<int>(n));
        if (k_half == 0u) {
            fv0 = u & 0x03030303u;
            fv1 = (u >> 2) & 0x03030303u;
        } else {
            fv0 = (u >> 4) & 0x03030303u;
            fv1 = (u >> 6) & 0x03030303u;
        }
    } else if (sp.f_bits == 3u) {
        const uint32_t g        = n >> 1;
        const uint32_t u0       = __shfl(wf_reg, static_cast<int>(3u * g + 0u));
        const uint32_t u1       = __shfl(wf_reg, static_cast<int>(3u * g + 1u));
        const uint32_t u2       = __shfl(wf_reg, static_cast<int>(3u * g + 2u));
        const uint32_t pair_sel = ((n & 1u) << 1) | k_half;
        if (pair_sel == 0u) {
            fv0 = u0 & 0x07070707u;
            fv1 = (u0 >> 3) & 0x07070707u;
        } else if (pair_sel == 1u) {
            fv0 = u1 & 0x07070707u;
            fv1 = (u1 >> 3) & 0x07070707u;
        } else if (pair_sel == 2u) {
            fv0 = u2 & 0x07070707u;
            fv1 = (u2 >> 3) & 0x07070707u;
        } else {
            fv0 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            fv1 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
    } else { // f_bits == 4
        const uint32_t u = __shfl(wf_reg, static_cast<int>((n << 1) + k_half));
        fv0              = u & 0x0F0F0F0Fu;
        fv1              = (u >> 4) & 0x0F0F0F0Fu;
    }
    return make_uint2(sp.sc * cv0 + sp.delta * fv0, sp.sc * cv1 + sp.delta * fv1);
}

// ============================================================================
// 3. Shared Device Primitives (Argmax, Rounding, Group Dots, Exact Row Logit)
// ============================================================================

__device__ __forceinline__ void hs_wave_lds_fence() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
}

__device__ __forceinline__ void hs_argmax_merge(uint32_t& bits, uint32_t& uid, uint32_t ob, uint32_t ou) {
    if (ink_argmax_better(__uint_as_float(ob), ou, __uint_as_float(bits), uid)) {
        bits = ob;
        uid  = ou;
    }
}

__device__ __forceinline__ void hs_wave_argmax(uint32_t& bits, uint32_t& uid) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t ob = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bits), off));
        const uint32_t ou = static_cast<uint32_t>(__shfl_xor(static_cast<int>(uid), off));
        hs_argmax_merge(bits, uid, ob, ou);
    }
}

// Exact FP32 -> FP16 conversion rounded toward +inf (`x >= 0`, not NaN); +inf FP16 on overflow.
__device__ __forceinline__ uint16_t hs_f32_to_f16_up(float x) {
    uint16_t h = __half_as_ushort(__float2half_rn(x));
    if (h < 0x7C00u && __half2float(__ushort_as_half(h)) < x) ++h;
    return h;
}

__device__ __forceinline__ int32_t hs_group_sdot4(const uint4& w, const uint32_t (&a)[8]) {
    constexpr uint32_t kM = 0x0F0F0F0Fu;
    int32_t d = 0;
    d = fitq_sudot4(a[0], w.x & kM, d);
    d = fitq_sudot4(a[1], (w.x >> 4) & kM, d);
    d = fitq_sudot4(a[2], w.y & kM, d);
    d = fitq_sudot4(a[3], (w.y >> 4) & kM, d);
    d = fitq_sudot4(a[4], w.z & kM, d);
    d = fitq_sudot4(a[5], (w.z >> 4) & kM, d);
    d = fitq_sudot4(a[6], w.w & kM, d);
    d = fitq_sudot4(a[7], (w.w >> 4) & kM, d);
    return d;
}

__device__ __forceinline__ int32_t hs_group_sdot2(const uint2& w, const uint32_t (&a)[8]) {
    constexpr uint32_t kM = 0x03030303u;
    int32_t d = 0;
    d = fitq_sudot4(a[0], w.x & kM, d);
    d = fitq_sudot4(a[1], (w.x >> 2) & kM, d);
    d = fitq_sudot4(a[2], (w.x >> 4) & kM, d);
    d = fitq_sudot4(a[3], (w.x >> 6) & kM, d);
    d = fitq_sudot4(a[4], w.y & kM, d);
    d = fitq_sudot4(a[5], (w.y >> 2) & kM, d);
    d = fitq_sudot4(a[6], (w.y >> 4) & kM, d);
    d = fitq_sudot4(a[7], (w.y >> 6) & kM, d);
    return d;
}

// Exact wave32 FITQ 2.0 single-row logit (0-bit-diff vs `k_fitq2_dense_a8_simt`, `rot_out == 1`, `out_is_f32 == true`).
// Returns the identical exact FP32 logit on ALL 32 lanes (wave-uniform).
template <Fq2Mode kMode>
__device__ __forceinline__ float fq2_exact_row_logit_wave(const int8_t* __restrict__ a_row,
                                                          const float* __restrict__ scale_blk_m,
                                                          float wsuma_m,
                                                          const void* __restrict__ w_payload,
                                                          const float* __restrict__ s_row_f32,
                                                          uint32_t row_id,
                                                          uint32_t K,
                                                          uint32_t b_a8,
                                                          uint32_t num_blks,
                                                          uint32_t nt_n,
                                                          float eff_unit,
                                                          float centre,
                                                          const Fitq2RtSpec& sp,
                                                          const Fitq2TileLaneMap<14>& lmap14,
                                                          const Fitq2RtLaneMap& lmap_rt,
                                                          uint32_t lane) {
    if constexpr (kMode == Fq2Mode::Plain8) {
        const uint32_t* a_u32   = reinterpret_cast<const uint32_t*>(a_row);
        const uint32_t* w_u32   = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(w_payload) + static_cast<uint64_t>(row_id) * K);
        const uint32_t  blk_u32 = b_a8 >> 2;
        float           acc_f32 = 0.0f;
        for (uint32_t b = 0u; b < num_blks; ++b) {
            int32_t        acc = 0;
            const uint32_t off = b * blk_u32;
            for (uint32_t i = lane; i < blk_u32; i += 32u) {
                acc = fitq_sudot4(a_u32[off + i], w_u32[off + i], acc);
            }
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) acc += __shfl_xor(acc, sh);
            acc_f32 += scale_blk_m[b] * static_cast<float>(acc);
        }
        const float sr_u = s_row_f32[row_id] * eff_unit;
        return sr_u * (acc_f32 - centre * wsuma_m);
    } else {
        const uint32_t* streams       = static_cast<const uint32_t*>(w_payload);
        const uint32_t  ti            = row_id >> 4;
        const uint32_t  n_sub         = row_id & 15u;
        const uint32_t  k_half        = lane >> 4;
        const uint32_t  tiles_per_blk = b_a8 >> 4;
        const uint32_t  total_tiles   = num_blks * tiles_per_blk;
        float           acc_f32       = 0.0f;

        uint2 cur_regs = make_uint2(0u, 0u);
        if (total_tiles > 0u) {
            if constexpr (kMode == Fq2Mode::PackedFq6) {
                cur_regs = fetch_tile2_16x16_regs<14>(
                    tile2_ptr_input_major<14>(streams, nt_n, ti, 0u), lane);
            } else {
                cur_regs = fetch_tile2_rt_regs(tile2_ptr_rt(streams, nt_n, ti, 0u, sp.W), sp, lane);
            }
        }

        for (uint32_t b = 0u; b < num_blks; ++b) {
            int32_t        acc = 0;
            const uint32_t tj0 = b * tiles_per_blk;
            for (uint32_t t = 0u; t < tiles_per_blk; ++t) {
                const uint32_t tj        = tj0 + t;
                uint2          next_regs = make_uint2(0u, 0u);
                if (tj + 1u < total_tiles) {
                    if constexpr (kMode == Fq2Mode::PackedFq6) {
                        next_regs = fetch_tile2_16x16_regs<14>(
                            tile2_ptr_input_major<14>(streams, nt_n, ti, tj + 1u), lane);
                    } else {
                        next_regs = fetch_tile2_rt_regs(
                            tile2_ptr_rt(streams, nt_n, ti, tj + 1u, sp.W), sp, lane);
                    }
                }
                uint2 q8;
                if constexpr (kMode == Fq2Mode::PackedFq6) {
                    q8 = unpack_tile2_16x16_regs<14>(cur_regs, lmap14);
                } else {
                    q8 = unpack_tile2_rt_regs(cur_regs, sp, lmap_rt);
                }
                cur_regs = next_regs;
                const uint2 a8 = *reinterpret_cast<const uint2*>(a_row + (tj << 4) + (k_half << 3));
                acc = fitq_sudot4(a8.x, q8.x, acc);
                acc = fitq_sudot4(a8.y, q8.y, acc);
            }
            const int32_t tot = acc + __shfl_xor(acc, 16);
            acc_f32 += scale_blk_m[b] * static_cast<float>(tot);
        }
        const float sr_u  = s_row_f32[row_id] * eff_unit;
        const float c_val = (kMode == Fq2Mode::PackedFq6) ? Fitq2Traits<14>::kCentre : centre;
        const float logit = sr_u * (acc_f32 - c_val * wsuma_m);
        return __shfl(logit, static_cast<int>(n_sub));
    }
}

// ============================================================================
// 4. Table Build Kernels (`Plain8` + `Packed` `fq6` / Runtime CT, 4-bit + Optional 2-bit)
// ============================================================================

// Quantize one 32-weight group (`wd[0..7]`) into 4-bit interleaved nibbles + `[lo, span]` + optional 2-bit codes.
template <bool kBuildQ2>
__device__ __forceinline__ void hs_quant_group32(const uint32_t (&wd)[8],
                                                 uint4& q4_out,
                                                 uint16_t& gs_out,
                                                 uint32_t& e2_q4_out,
                                                 uint2& q2_out,
                                                 uint32_t& e2_q2_out) {
    uint32_t lo = 255u, hi = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const uint32_t p = (wd[j] >> (8u * b)) & 0xFFu;
            lo = (p < lo) ? p : lo;
            hi = (p > hi) ? p : hi;
        }
    }
    const uint32_t span = hi - lo;
    const float    inv4 = (span != 0u) ? (15.0f / static_cast<float>(span)) : 0.0f;
    uint32_t       pk4[4] = {0u, 0u, 0u, 0u};
    uint32_t       e2_4   = 0u;

    #pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            uint32_t qv[2];
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t p = (wd[2u * t + h] >> (8u * b)) & 0xFFu;
                const int32_t  d = static_cast<int32_t>(p) - static_cast<int32_t>(lo);
                int32_t        q = static_cast<int32_t>(rintf(static_cast<float>(d) * inv4));
                q = (q > 15) ? 15 : ((q < 0) ? 0 : q);
                const int32_t e = 15 * d - q * static_cast<int32_t>(span);
                e2_4 += static_cast<uint32_t>(e * e);
                qv[h] = static_cast<uint32_t>(q);
            }
            pk4[t] |= (qv[0] | (qv[1] << 4)) << (8u * b);
        }
    }
    q4_out    = make_uint4(pk4[0], pk4[1], pk4[2], pk4[3]);
    gs_out    = static_cast<uint16_t>(lo | (span << 8));
    e2_q4_out = e2_4;

    if constexpr (kBuildQ2) {
        const float inv2   = (span != 0u) ? (3.0f / static_cast<float>(span)) : 0.0f;
        uint32_t    pk2[2] = {0u, 0u};
        uint32_t    e2_2   = 0u;
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                uint32_t packed_b = 0u;
                #pragma unroll
                for (uint32_t qi = 0u; qi < 4u; ++qi) {
                    const uint32_t p = (wd[4u * h + qi] >> (8u * b)) & 0xFFu;
                    const int32_t  d = static_cast<int32_t>(p) - static_cast<int32_t>(lo);
                    int32_t        q = static_cast<int32_t>(rintf(static_cast<float>(d) * inv2));
                    q = (q > 3) ? 3 : ((q < 0) ? 0 : q);
                    const int32_t e = 3 * d - q * static_cast<int32_t>(span);
                    e2_2 += static_cast<uint32_t>(e * e);
                    packed_b |= static_cast<uint32_t>(q) << (2u * qi);
                }
                pk2[h] |= packed_b << (8u * b);
            }
        }
        q2_out    = make_uint2(pk2[0], pk2[1]);
        e2_q2_out = e2_2;
    } else {
        q2_out    = make_uint2(0u, 0u);
        e2_q2_out = 0u;
    }
}

template <bool kBuildQ2>
__global__ __launch_bounds__(256, 2)
void k_fitq2_hs_build_plain8(const uint8_t* __restrict__ p8_u8,
                             uint8_t* __restrict__ q4_out,
                             uint16_t* __restrict__ gscale_out,
                             uint16_t* __restrict__ beta_out,
                             uint8_t* __restrict__ q2_out,
                             uint16_t* __restrict__ beta2_out,
                             uint32_t V,
                             uint32_t K) {
    __shared__ uint32_t s_e2_4[8][kHsGMax];
    [[maybe_unused]] __shared__ uint32_t s_e2_2[kBuildQ2 ? 8 : 1][kBuildQ2 ? kHsGMax : 1];

    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 8u + wave;
    if (r >= V) return; // wave-private LDS only

    const uint32_t G    = K >> 5;
    const uint32_t segs = ((K & 255u) == 0u) ? 8u : 1u;
    const uint32_t SG   = G / segs;

    const uint4* w_row  = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r) * K);
    uint4*       q4_row = reinterpret_cast<uint4*>(q4_out + static_cast<uint64_t>(r) * (K >> 1));
    uint16_t*    gs_row = gscale_out + static_cast<uint64_t>(r) * G;
    [[maybe_unused]] uint2* q2_row = kBuildQ2
                                         ? reinterpret_cast<uint2*>(q2_out + static_cast<uint64_t>(r) * (K >> 2))
                                         : nullptr;

    for (uint32_t g = lane; g < G; g += 32u) {
        const uint4    v0    = w_row[2u * g];
        const uint4    v1    = w_row[2u * g + 1u];
        const uint32_t wd[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        uint4          q4v;
        uint16_t       gsv;
        uint32_t       e2_4;
        [[maybe_unused]] uint2    q2v;
        [[maybe_unused]] uint32_t e2_2;
        hs_quant_group32<kBuildQ2>(wd, q4v, gsv, e2_4, q2v, e2_2);
        q4_row[g]       = q4v;
        gs_row[g]       = gsv;
        s_e2_4[wave][g] = e2_4;
        if constexpr (kBuildQ2) {
            q2_row[g]       = q2v;
            s_e2_2[wave][g] = e2_2;
        }
    }
    hs_wave_lds_fence();
    if (lane < 8u) {
        uint16_t                  h4 = 0u;
        [[maybe_unused]] uint16_t h2 = 0u;
        if (lane < segs) {
            unsigned long long                  tot4 = 0ULL;
            [[maybe_unused]] unsigned long long tot2 = 0ULL;
            for (uint32_t k = 0u; k < SG; ++k) {
                tot4 += s_e2_4[wave][lane * SG + k];
                if constexpr (kBuildQ2) tot2 += s_e2_2[wave][lane * SG + k];
            }
            const float bf4 = (sqrtf(static_cast<float>(tot4)) / 15.0f) * (1.0f + 1.0e-4f);
            h4 = hs_f32_to_f16_up(bf4);
            if constexpr (kBuildQ2) {
                const float bf2 = (sqrtf(static_cast<float>(tot2)) / 3.0f) * (1.0f + 1.0e-4f);
                h2 = hs_f32_to_f16_up(bf2);
            }
        }
        beta_out[static_cast<uint64_t>(r) * 8u + lane] = h4;
        if constexpr (kBuildQ2) {
            beta2_out[static_cast<uint64_t>(r) * 8u + lane] = h2;
        }
    }
}

// Packed FITQ 2.0 table build: 1 wave32 per 16 rows (`ti = blockIdx.x * 8 + wave`), decodes 2 consecutive
// 16x16 tiles (= 1 group of 32 cols) into a 4.5 KiB conflict-free wave-private LDS slice (`s_grp[8][16][9]`).
// Loops segment-by-segment so each lane accumulates a single scalar `uint32_t` error norm (zero dynamic arrays, PRIV=0).
template <bool kBuildQ2, bool kIsFq6>
__global__ __launch_bounds__(256, 2)
void k_fitq2_hs_build_packed(const uint32_t* __restrict__ streams,
                             uint8_t* __restrict__ q4_out,
                             uint16_t* __restrict__ gscale_out,
                             uint16_t* __restrict__ beta_out,
                             uint8_t* __restrict__ q2_out,
                             uint16_t* __restrict__ beta2_out,
                             uint32_t V,
                             uint32_t K,
                             Fitq2RtSpec sp) {
    __shared__ uint32_t s_grp[8][16][9]; // 4,608 B total; stride 9 words => zero LDS bank conflicts

    const uint32_t wave   = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t n_sub  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t ti     = blockIdx.x * 8u + wave;
    const uint32_t row_w  = ti << 4;
    if (row_w >= V) return; // wave-private LDS only

    const uint32_t nt_n = V >> 4;
    const uint32_t G    = K >> 5;
    const uint32_t segs = ((K & 255u) == 0u) ? 8u : 1u;
    const uint32_t SG   = G / segs;

    [[maybe_unused]] Fitq2TileLaneMap<14> lmap14{};
    [[maybe_unused]] Fitq2RtLaneMap       lmap_rt{};
    if constexpr (kIsFq6) {
        lmap14 = make_fitq2_tile_lane_map<14>(lane);
    } else {
        lmap_rt = make_fitq2_rt_lane_map(sp, lane);
    }

    const uint32_t rr     = row_w + lane;
    const bool     row_ok = (lane < 16u) && (rr < V);
    uint4*         q4_row = row_ok ? reinterpret_cast<uint4*>(q4_out + static_cast<uint64_t>(rr) * (K >> 1)) : nullptr;
    uint16_t*      gs_row = row_ok ? (gscale_out + static_cast<uint64_t>(rr) * G) : nullptr;
    [[maybe_unused]] uint2* q2_row = (kBuildQ2 && row_ok)
                                         ? reinterpret_cast<uint2*>(q2_out + static_cast<uint64_t>(rr) * (K >> 2))
                                         : nullptr;

    for (uint32_t s = 0u; s < segs; ++s) {
        uint32_t                  e2_seg4 = 0u;
        [[maybe_unused]] uint32_t e2_seg2 = 0u;

        for (uint32_t lg = 0u; lg < SG; ++lg) {
            const uint32_t g   = s * SG + lg;
            const uint32_t tj0 = g << 1;
            const uint32_t tj1 = tj0 + 1u;

            uint2 q0, q1;
            if constexpr (kIsFq6) {
                const uint2 r0 = fetch_tile2_16x16_regs<14>(tile2_ptr_input_major<14>(streams, nt_n, ti, tj0), lane);
                const uint2 r1 = fetch_tile2_16x16_regs<14>(tile2_ptr_input_major<14>(streams, nt_n, ti, tj1), lane);
                q0 = unpack_tile2_16x16_regs<14>(r0, lmap14);
                q1 = unpack_tile2_16x16_regs<14>(r1, lmap14);
            } else {
                const uint2 r0 = fetch_tile2_rt_regs(tile2_ptr_rt(streams, nt_n, ti, tj0, sp.W), sp, lane);
                const uint2 r1 = fetch_tile2_rt_regs(tile2_ptr_rt(streams, nt_n, ti, tj1, sp.W), sp, lane);
                q0 = unpack_tile2_rt_regs(r0, sp, lmap_rt);
                q1 = unpack_tile2_rt_regs(r1, sp, lmap_rt);
            }

            const uint32_t wbase0 = k_half << 1;
            s_grp[wave][n_sub][wbase0 + 0u] = q0.x;
            s_grp[wave][n_sub][wbase0 + 1u] = q0.y;
            s_grp[wave][n_sub][wbase0 + 4u] = q1.x;
            s_grp[wave][n_sub][wbase0 + 5u] = q1.y;
            hs_wave_lds_fence();

            if (row_ok) {
                uint32_t wd[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) wd[j] = s_grp[wave][lane][j];
                uint4                     q4v;
                uint16_t                  gsv;
                uint32_t                  e2_4;
                [[maybe_unused]] uint2    q2v;
                [[maybe_unused]] uint32_t e2_2;
                hs_quant_group32<kBuildQ2>(wd, q4v, gsv, e2_4, q2v, e2_2);
                q4_row[g] = q4v;
                gs_row[g] = gsv;
                e2_seg4 += e2_4;
                if constexpr (kBuildQ2) {
                    q2_row[g] = q2v;
                    e2_seg2 += e2_2;
                }
            }
            hs_wave_lds_fence();
        }

        if (row_ok) {
            const float bf4 = (sqrtf(static_cast<float>(e2_seg4)) / 15.0f) * (1.0f + 1.0e-4f);
            beta_out[static_cast<uint64_t>(rr) * 8u + s] = hs_f32_to_f16_up(bf4);
            if constexpr (kBuildQ2) {
                const float bf2 = (sqrtf(static_cast<float>(e2_seg2)) / 3.0f) * (1.0f + 1.0e-4f);
                beta2_out[static_cast<uint64_t>(rr) * 8u + s] = hs_f32_to_f16_up(bf2);
            }
        }
    }

    if (segs == 1u && row_ok) {
        #pragma unroll
        for (uint32_t s = 1u; s < 8u; ++s) {
            beta_out[static_cast<uint64_t>(rr) * 8u + s] = 0u;
            if constexpr (kBuildQ2) {
                beta2_out[static_cast<uint64_t>(rr) * 8u + s] = 0u;
            }
        }
    }
}

// ============================================================================
// 5. Stage 0: Per-Token Activation Prep (`k_fitq2_hs_prep_a`)
// ============================================================================

__global__ __launch_bounds__(256, 2)
void k_fitq2_hs_prep_a(const int8_t* __restrict__ a_i8,
                       const float* __restrict__ scale_blk_f32,
                       const float* __restrict__ wsuma_f32,
                       HsWs ws,
                       uint32_t K,
                       uint32_t num_blks,
                       uint32_t gpb) {
    __shared__ int32_t  s_sq[kHsGMax];
    __shared__ float    s_sc[kHsGMax];
    __shared__ float    s_wl1[8];
    __shared__ uint32_t s_wok[8];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t G    = K >> 5;

    const float* sc_row = scale_blk_f32 + static_cast<uint64_t>(m) * num_blks;

    uint32_t blk_ok = 1u;
    if (tid < num_blks) {
        const float sc = sc_row[tid];
        blk_ok = (ink_isfinite(sc) && (sc >= 0.0f) && (sc <= kHsScaleMax)) ? 1u : 0u;
    }

    int32_t sq    = 0;
    float   sc_g  = 0.0f;
    float   l1_sc = 0.0f;
    if (tid < G) {
        const uint32_t b = tid / gpb;
        sc_g = sc_row[b];
        const uint4* a16 = reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(m) * K);
        const uint4  v0  = a16[2u * tid];
        const uint4  v1  = a16[2u * tid + 1u];
        const uint32_t sw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        int32_t gs = 0;
        int32_t l1 = 0;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            #pragma unroll
            for (uint32_t bb = 0u; bb < 4u; ++bb) {
                const int32_t x = static_cast<int8_t>((sw[j] >> (8u * bb)) & 0xFFu);
                gs += x;
                sq += x * x;
                l1 += (x < 0) ? -x : x;
            }
        }
        ws.a_gsum[m * kHsGMax + tid] = sc_g * static_cast<float>(gs);
        l1_sc = sc_g * static_cast<float>(l1);
    }
    s_sq[tid] = sq;
    s_sc[tid] = sc_g;

    float wl1 = l1_sc;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wl1 += __shfl_xor(wl1, off);
    const uint32_t wok = (__ballot(blk_ok == 0u ? 1 : 0) == 0ULL) ? 1u : 0u;
    if (lane == 0u) {
        s_wl1[wave] = wl1;
        s_wok[wave] = wok;
    }
    lds_barrier();

    if (tid < 8u) {
        const uint32_t segs = ((K & 255u) == 0u) ? 8u : 1u;
        float          norm = 0.0f;
        if (tid < segs) {
            const uint32_t SG   = G / segs;
            const uint32_t base = tid * SG;
            float          smax = 0.0f;
            for (uint32_t k = 0u; k < SG; ++k) {
                const float sc = s_sc[base + k];
                if (sc > smax) smax = sc;
            }
            if (smax > 0.0f) {
                float tot = 0.0f;
                for (uint32_t k = 0u; k < SG; ++k) {
                    const float r = s_sc[base + k] / smax;
                    tot += (r * r) * static_cast<float>(s_sq[base + k]);
                }
                norm = smax * sqrtf(tot) * 1.0002f; // rigorously rounded UP, immune to overflow/underflow
            }
        }
        ws.a_seg[m * 8u + tid] = norm;
    }
    if (tid == 8u) {
        float    l1_tot = 0.0f;
        uint32_t ok_all = 1u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            l1_tot += s_wl1[w];
            ok_all &= s_wok[w];
        }
        const float wsuma_m = wsuma_f32[m];
        const float slop    = 4.0f * 0x1.0p-23f *
                              (static_cast<float>(G + 16u) * 255.0f * l1_tot + 600.0f * fabsf(wsuma_m));
        const bool  valid   = (ok_all != 0u) && ink_isfinite(wsuma_m) && (fabsf(wsuma_m) <= kHsWsumaMax) &&
                              ink_isfinite(l1_tot) && ink_isfinite(slop);
        ws.m_scal[m]       = valid ? 1.0f : 0.0f;
        ws.m_scal[16u + m] = wsuma_m;
        ws.m_scal[32u + m] = slop;
    }
}

// ============================================================================
// 6. Stage 1: Pass 1 Screening Kernels (SIMT 4-bit, SIMT 2-bit M=1, WMMA 4-bit)
// ============================================================================

struct Hs2ScreenArgs {
    const int8_t*   a_i8;       // [Mact][K]
    const float*    scale_blk;  // [Mact][num_blks]
    const uint8_t*  q4;         // [V][G] uint4 (or uint2 for 2-bit)
    const uint16_t* gs16;       // [V][G] (lo | span << 8)
    const uint16_t* beta16;     // [V][8] FP16 (nullptr for top16_wmma)
    const float*    s_row;      // [V] FP32
    const float*    a_gsum;     // [Mact][256] (pre-multiplied by scale_blk)
    const float*    a_seg;      // [Mact][8]
    const float*    m_scal;     // [3][16] (pre-offset by ms, stride 16)
    uint32_t*       seed_ids;   // [Mact][kHsSeedCap] (nullptr for top16_wmma)
    float*          u_buf;      // [Mact][Vp]
    float           eff_unit;
    float           centre;
    uint32_t        V, Vp, K, G, Mact, num_blks, gpb;
};

template <int NI>
struct Hs2RowRegs4 {
    uint4    q[NI];
    uint32_t gs[NI];
    float    beta;
    float    sr;
};

template <int NI>
__device__ __forceinline__ void hs2_load_row4(Hs2RowRegs4<NI>& d, const Hs2ScreenArgs& a, uint32_t r, uint32_t lane) {
    const bool      valid = r < a.V;
    const uint64_t  rr    = valid ? static_cast<uint64_t>(r) : 0ULL;
    const uint4*    qrow  = reinterpret_cast<const uint4*>(a.q4) + rr * a.G;
    const uint16_t* grow  = a.gs16 + rr * a.G;
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        const uint32_t g  = lane + 32u * static_cast<uint32_t>(i);
        const bool     ok = valid && (g < a.G);
        d.q[i]  = ok ? hs_ld_u4_nt(qrow + g) : make_uint4(0u, 0u, 0u, 0u);
        d.gs[i] = ok ? static_cast<uint32_t>(grow[g]) : 0u;
    }
    d.beta = (valid && lane < 8u)
                 ? __half2float(__ushort_as_half(a.beta16[rr * 8u + lane]))
                 : 0.0f;
    d.sr   = valid ? a.s_row[r] : 0.0f;
}

template <int MT, int NI>
__global__ __launch_bounds__(256, (MT == 1 && NI <= 2) ? 3 : 2)
void k_fitq2_hs_screen(const Hs2ScreenArgs args) {
    constexpr bool     kLds  = (MT > 1);
    constexpr uint32_t kCapK = 4096u;
    [[maybe_unused]] __shared__ uint4 s_a[kLds ? (MT * kCapK / 16u) : 1u];
    __shared__ float    s_bv[8][MT];
    __shared__ uint32_t s_bi[8][MT];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t                  V    = args.V;
    const uint32_t                  G    = args.G;
    [[maybe_unused]] const uint32_t K    = args.K;
    const uint32_t                  Mact = args.Mact;

    if constexpr (kLds) {
        const uint4*   a16 = reinterpret_cast<const uint4*>(args.a_i8);
        const uint32_t n16 = Mact * (K >> 4);
        for (uint32_t i = tid; i < n16; i += 256u) s_a[i] = a16[i];
        lds_barrier();
    }

    float gsr[MT][NI];
    float gsc[MT][NI];
    float anl[MT];
    float wsum_m[MT], slp[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const bool act = static_cast<uint32_t>(m) < Mact;
        wsum_m[m] = act ? args.m_scal[16 + m] : 0.0f;
        slp[m]    = act ? args.m_scal[32 + m] : 0.0f;
        #pragma unroll
        for (int i = 0; i < NI; ++i) {
            const uint32_t g = lane + 32u * static_cast<uint32_t>(i);
            const bool     ok = act && (g < G);
            gsr[m][i] = ok ? args.a_gsum[static_cast<uint32_t>(m) * kHsGMax + g] : 0.0f;
            gsc[m][i] = ok ? (args.scale_blk[static_cast<uint32_t>(m) * args.num_blks + (g / args.gpb)] * kHsInv15)
                           : 0.0f;
        }
        anl[m] = (act && lane < 8u) ? args.a_seg[static_cast<uint32_t>(m) * 8u + lane] : 0.0f;
    }

    [[maybe_unused]] uint32_t areg[(MT == 1) ? NI : 1][8];
    if constexpr (MT == 1) {
        const uint4* a16 = reinterpret_cast<const uint4*>(args.a_i8);
        #pragma unroll
        for (int i = 0; i < NI; ++i) {
            const uint32_t g = lane + 32u * static_cast<uint32_t>(i);
            uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < G) {
                v0 = a16[2u * g];
                v1 = a16[2u * g + 1u];
            }
            areg[i][0] = v0.x; areg[i][1] = v0.y; areg[i][2] = v0.z; areg[i][3] = v0.w;
            areg[i][4] = v1.x; areg[i][5] = v1.y; areg[i][6] = v1.z; areg[i][7] = v1.w;
        }
    }

    float    bv[MT];
    uint32_t bi[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        bv[m] = __uint_as_float(kHsNanBits);
        bi[m] = kHsNoId;
    }

    auto process = [&](const Hs2RowRegs4<NI>& cur, uint32_t r) {
        const float c = cur.sr * args.eff_unit;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (static_cast<uint32_t>(m) < Mact) {
                float acc = 0.0f;
                #pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const uint32_t g = lane + 32u * static_cast<uint32_t>(i);
                    if (g < G) {
                        uint32_t aw[8];
                        if constexpr (MT == 1) {
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) aw[j] = areg[i][j];
                        } else {
                            const uint4 a0 = s_a[static_cast<uint32_t>(m) * (K >> 4) + 2u * g];
                            const uint4 a1 = s_a[static_cast<uint32_t>(m) * (K >> 4) + 2u * g + 1u];
                            aw[0] = a0.x; aw[1] = a0.y; aw[2] = a0.z; aw[3] = a0.w;
                            aw[4] = a1.x; aw[5] = a1.y; aw[6] = a1.z; aw[7] = a1.w;
                        }
                        const int32_t sd   = hs_group_sdot4(cur.q[i], aw);
                        const float   lo_f = static_cast<float>(cur.gs[i] & 0xFFu);
                        const float   sp_f = static_cast<float>(cur.gs[i] >> 8);
                        acc += lo_f * gsr[m][i];
                        acc += (sp_f * gsc[m][i]) * static_cast<float>(sd);
                    }
                }
                float pb = (lane < 8u) ? (anl[m] * cur.beta) : 0.0f;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc += __shfl_xor(acc, off);
                    pb  += __shfl_xor(pb, off);
                }
                const float D   = acc - args.centre * wsum_m[m];
                const float val = c * D;
                float       u   = val + fabsf(c) * ((pb + slp[m]) * 1.0002f + 1.0e-5f * fabsf(D)) + 1.0e-20f;
                if (!ink_isfinite(u)) u = __builtin_inff();
                if (lane == 0u) args.u_buf[static_cast<uint64_t>(m) * args.Vp + r] = u;
                if (ink_argmax_better(val, r, bv[m], bi[m])) {
                    bv[m] = val;
                    bi[m] = r;
                }
            }
        }
    };

    const uint32_t tw = gridDim.x * 8u;
    uint32_t       r  = blockIdx.x * 8u + wave;
    constexpr bool kPrefetch = (MT == 1 && NI < 8) || (MT > 1 && NI < 4);
    if constexpr (kPrefetch) {
        Hs2RowRegs4<NI> cur;
        hs2_load_row4<NI>(cur, args, r, lane);
        while (r < V) {
            Hs2RowRegs4<NI> nxt;
            hs2_load_row4<NI>(nxt, args, r + tw, lane);
            process(cur, r);
            cur = nxt;
            r += tw;
        }
    } else {
        while (r < V) {
            Hs2RowRegs4<NI> cur;
            hs2_load_row4<NI>(cur, args, r, lane);
            process(cur, r);
            r += tw;
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            s_bv[wave][m] = bv[m];
            s_bi[wave][m] = bi[m];
        }
    }
    lds_barrier();
    if (tid < static_cast<uint32_t>(MT) && tid < Mact) {
        uint32_t best_bits = __float_as_uint(s_bv[0][tid]);
        uint32_t best_id   = s_bi[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            hs_argmax_merge(best_bits, best_id, __float_as_uint(s_bv[w][tid]), s_bi[w][tid]);
        }
        args.seed_ids[tid * kHsSeedCap + blockIdx.x] = best_id;
    }
}

template <int NI>
struct Hs2RowRegs2 {
    uint2    q[NI];
    uint32_t gs[NI];
    float    beta;
    float    sr;
};

template <int NI>
__device__ __forceinline__ void hs2_load_row2(Hs2RowRegs2<NI>& d, const Hs2ScreenArgs& a, uint32_t r, uint32_t lane) {
    const bool      valid = r < a.V;
    const uint64_t  rr    = valid ? static_cast<uint64_t>(r) : 0ULL;
    const uint2*    qrow  = reinterpret_cast<const uint2*>(a.q4) + rr * a.G;
    const uint16_t* grow  = a.gs16 + rr * a.G;
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        const uint32_t g  = lane + 32u * static_cast<uint32_t>(i);
        const bool     ok = valid && (g < a.G);
        d.q[i]  = ok ? hs_ld_u2_nt(qrow + g) : make_uint2(0u, 0u);
        d.gs[i] = ok ? static_cast<uint32_t>(grow[g]) : 0u;
    }
    d.beta = (valid && lane < 8u)
                 ? __half2float(__ushort_as_half(a.beta16[rr * 8u + lane]))
                 : 0.0f;
    d.sr   = valid ? a.s_row[r] : 0.0f;
}

template <int NI>
__global__ __launch_bounds__(256, (NI <= 2) ? 3 : 2)
void k_fitq2_hs2_screen_m1(const Hs2ScreenArgs args) {
    __shared__ float    s_bv[8];
    __shared__ uint32_t s_bi[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t V    = args.V;
    const uint32_t G    = args.G;

    float gsr[NI];
    float gsc[NI];
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        const uint32_t g = lane + 32u * static_cast<uint32_t>(i);
        gsr[i] = (g < G) ? args.a_gsum[g] : 0.0f;
        gsc[i] = (g < G) ? (args.scale_blk[g / args.gpb] * kHsInv3) : 0.0f;
    }
    const float anl    = (lane < 8u) ? args.a_seg[lane] : 0.0f;
    const float wsum_m = args.m_scal[16];
    const float slop_a = args.m_scal[32];

    uint32_t     areg[NI][8];
    const uint4* a16 = reinterpret_cast<const uint4*>(args.a_i8);
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        const uint32_t g = lane + 32u * static_cast<uint32_t>(i);
        uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
        if (g < G) {
            v0 = a16[2u * g];
            v1 = a16[2u * g + 1u];
        }
        areg[i][0] = v0.x; areg[i][1] = v0.y; areg[i][2] = v0.z; areg[i][3] = v0.w;
        areg[i][4] = v1.x; areg[i][5] = v1.y; areg[i][6] = v1.z; areg[i][7] = v1.w;
    }

    float    bv = __uint_as_float(kHsNanBits);
    uint32_t bi = kHsNoId;

    auto process = [&](const Hs2RowRegs2<NI>& cur, uint32_t r) {
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < NI; ++i) {
            const uint32_t g = lane + 32u * static_cast<uint32_t>(i);
            if (g < G) {
                const int32_t sd   = hs_group_sdot2(cur.q[i], areg[i]);
                const float   lo_f = static_cast<float>(cur.gs[i] & 0xFFu);
                const float   sp_f = static_cast<float>(cur.gs[i] >> 8);
                acc += lo_f * gsr[i];
                acc += (sp_f * gsc[i]) * static_cast<float>(sd);
            }
        }
        float pb = (lane < 8u) ? (anl * cur.beta) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor(acc, off);
            pb  += __shfl_xor(pb, off);
        }
        const float c   = cur.sr * args.eff_unit;
        const float D   = acc - args.centre * wsum_m;
        const float val = c * D;
        float       u   = val + fabsf(c) * ((pb + slop_a) * 1.0002f + 1.0e-5f * fabsf(D)) + 1.0e-20f;
        if (!ink_isfinite(u)) u = __builtin_inff();
        if (lane == 0u) args.u_buf[r] = u;
        if (ink_argmax_better(val, r, bv, bi)) {
            bv = val;
            bi = r;
        }
    };

    const uint32_t tw = gridDim.x * 8u;
    uint32_t       r  = blockIdx.x * 8u + wave;
    if constexpr (NI <= 4) {
        Hs2RowRegs2<NI> cur;
        hs2_load_row2<NI>(cur, args, r, lane);
        while (r < V) {
            Hs2RowRegs2<NI> nxt;
            hs2_load_row2<NI>(nxt, args, r + tw, lane);
            process(cur, r);
            cur = nxt;
            r += tw;
        }
    } else {
        while (r < V) {
            Hs2RowRegs2<NI> cur;
            hs2_load_row2<NI>(cur, args, r, lane);
            process(cur, r);
            r += tw;
        }
    }

    if (lane == 0u) {
        s_bv[wave] = bv;
        s_bi[wave] = bi;
    }
    lds_barrier();
    if (tid == 0u) {
        uint32_t best_bits = __float_as_uint(s_bv[0]);
        uint32_t best_id   = s_bi[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_id, __float_as_uint(s_bv[w]), s_bi[w]);
        args.seed_ids[blockIdx.x] = best_id;
    }
}

// 4-bit IU8 WMMA Pass 1 screen (`K <= 2048`, `K % 128 == 0`, `Mact <= 16`).
// `kRigorous == true`: computes rigorous upper bound `u_r` + per-block seed (argmax pipeline).
// `kRigorous == false`: computes approximate logit into `u_buf` (top-16 approximate screen).
// `kG8 == true` (`(G & 7) == 0`, i.e. `K % 256 == 0`): fetches 8 contiguous `uint4`s (`128 B` = full cache line)
//   per row into `pf_q[4]`, stages two 4-group halves through `s_q[8][16][4]` (`8 KiB`), overlaps next-chunk
//   prefetch with Half 1 WMMA, and loads 8 `uint16_t` gscales via one L2-cached `uint4` (`16 B`, NO NT!).
// LDS: 18,112 B (`kRigorous=true`) / 16,768 B (`kRigorous=false`) -> 3 WGs/CU = 54.3 / 50.3 KiB <= 64 KiB.
template <bool kRigorous, bool kG8>
__global__ __launch_bounds__(256, 3)
void k_fitq2_hs_screen_wmma(const Hs2ScreenArgs args) {
    __shared__ uint4 s_q[8][16][4];
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16];
    __shared__ __attribute__((aligned(16))) float s_gscaleT[kHsGMax / 4u][16];
    [[maybe_unused]] __shared__ __attribute__((aligned(16))) float s_segT[kRigorous ? 8 : 1][16];
    __shared__ __attribute__((aligned(16))) float s_scal[3][16];
    [[maybe_unused]] __shared__ uint32_t s_bb[kRigorous ? 8 : 1][16];
    [[maybe_unused]] __shared__ uint32_t s_bi[kRigorous ? 8 : 1][16];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t V      = args.V;
    const uint32_t G      = args.G;
    const uint32_t K      = args.K;
    const uint32_t Mact   = args.Mact;

    for (uint32_t i = tid; i < (kHsGMax / 4u) * 16u; i += 256u) {
        const uint32_t g  = i >> 4;
        const uint32_t m  = i & 15u;
        const bool     ok = (m < Mact) && (g < G);
        s_gsumT[g][m]   = ok ? args.a_gsum[m * kHsGMax + g] : 0.0f;
        s_gscaleT[g][m] = ok ? (args.scale_blk[m * args.num_blks + (g / args.gpb)] * kHsInv15) : 0.0f;
    }
    if constexpr (kRigorous) {
        if (tid < 128u) {
            const uint32_t s = tid >> 4;
            const uint32_t m = tid & 15u;
            s_segT[s][m] = (m < Mact) ? args.a_seg[m * 8u + s] : 0.0f;
        }
    }
    if (tid < 48u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();

    [[maybe_unused]] float    bv[8];
    [[maybe_unused]] uint32_t bi[8];
    if constexpr (kRigorous) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            bv[j] = __uint_as_float(kHsNanBits);
            bi[j] = kHsNoId;
        }
    }

    const uint4* __restrict__    qv    = reinterpret_cast<const uint4*>(args.q4);
    const uint16_t* __restrict__ g16   = args.gs16;
    const bool                   a_ok  = l_idx < Mact;
    const uint4* __restrict__    a_row = reinterpret_cast<const uint4*>(
        args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * K);
    const uint32_t               tstr  = gridDim.x * 128u;
    const uint32_t               qsw   = (l_idx >> 1) & 3u;

    constexpr uint32_t kM = 0x0F0F0F0Fu;
    auto run_half4 = [&](float (&acc)[8], uint32_t g_base, uint32_t gs_w0, uint32_t gs_w1) {
        #pragma unroll 1
        for (uint32_t gp = 0u; gp < 2u; ++gp) {
            const uint32_t gpw    = (gp == 0u) ? gs_w0 : gs_w1;
            const uint32_t g0_idx = g_base + gp * 2u;
            const uint32_t g1_idx = g0_idx + 1u;
            const uint4    wA     = s_q[wave][l_idx][(gp * 2u) ^ qsw];
            const uint4    wB     = s_q[wave][l_idx][(gp * 2u + 1u) ^ qsw];
            const uint4    a0     = a_ok ? a_row[g0_idx * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
            const uint4    a1     = a_ok ? a_row[g1_idx * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t wA0    = k_half ? wA.z : wA.x;
            const uint32_t wA1    = k_half ? wA.w : wA.y;
            const uint32_t wB0    = k_half ? wB.z : wB.x;
            const uint32_t wB1    = k_half ? wB.w : wB.y;
            v8i32          sd0    = {0, 0, 0, 0, 0, 0, 0, 0};
            v8i32          sd1    = {0, 0, 0, 0, 0, 0, 0, 0};
            sd0 = fitq_wmma_i32_iu8(make_uint2(a0.x, a0.y), make_uint2(wA0 & kM, (wA0 >> 4) & kM), sd0);
            sd1 = fitq_wmma_i32_iu8(make_uint2(a1.x, a1.y), make_uint2(wB0 & kM, (wB0 >> 4) & kM), sd1);
            sd0 = fitq_wmma_i32_iu8(make_uint2(a0.z, a0.w), make_uint2(wA1 & kM, (wA1 >> 4) & kM), sd0);
            sd1 = fitq_wmma_i32_iu8(make_uint2(a1.z, a1.w), make_uint2(wB1 & kM, (wB1 >> 4) & kM), sd1);

            {
                const uint32_t gs0 = gpw & 0xFFFFu;
                const float    lo0 = static_cast<float>(gs0 & 0xFFu);
                const float    sp0 = static_cast<float>(gs0 >> 8);
                {
                    const float4 gA0 = *reinterpret_cast<const float4*>(&s_gsumT[g0_idx][k_half * 8u]);
                    const float4 sA0 = *reinterpret_cast<const float4*>(&s_gscaleT[g0_idx][k_half * 8u]);
                    acc[0] += (lo0 * gA0.x + (sp0 * sA0.x) * static_cast<float>(sd0[0]));
                    acc[1] += (lo0 * gA0.y + (sp0 * sA0.y) * static_cast<float>(sd0[1]));
                    acc[2] += (lo0 * gA0.z + (sp0 * sA0.z) * static_cast<float>(sd0[2]));
                    acc[3] += (lo0 * gA0.w + (sp0 * sA0.w) * static_cast<float>(sd0[3]));
                }
                {
                    const float4 gB0 = *reinterpret_cast<const float4*>(&s_gsumT[g0_idx][k_half * 8u + 4u]);
                    const float4 sB0 = *reinterpret_cast<const float4*>(&s_gscaleT[g0_idx][k_half * 8u + 4u]);
                    acc[4] += (lo0 * gB0.x + (sp0 * sB0.x) * static_cast<float>(sd0[4]));
                    acc[5] += (lo0 * gB0.y + (sp0 * sB0.y) * static_cast<float>(sd0[5]));
                    acc[6] += (lo0 * gB0.z + (sp0 * sB0.z) * static_cast<float>(sd0[6]));
                    acc[7] += (lo0 * gB0.w + (sp0 * sB0.w) * static_cast<float>(sd0[7]));
                }
            }
            {
                const uint32_t gs1 = gpw >> 16;
                const float    lo1 = static_cast<float>(gs1 & 0xFFu);
                const float    sp1 = static_cast<float>(gs1 >> 8);
                {
                    const float4 gA1 = *reinterpret_cast<const float4*>(&s_gsumT[g1_idx][k_half * 8u]);
                    const float4 sA1 = *reinterpret_cast<const float4*>(&s_gscaleT[g1_idx][k_half * 8u]);
                    acc[0] += (lo1 * gA1.x + (sp1 * sA1.x) * static_cast<float>(sd1[0]));
                    acc[1] += (lo1 * gA1.y + (sp1 * sA1.y) * static_cast<float>(sd1[1]));
                    acc[2] += (lo1 * gA1.z + (sp1 * sA1.z) * static_cast<float>(sd1[2]));
                    acc[3] += (lo1 * gA1.w + (sp1 * sA1.w) * static_cast<float>(sd1[3]));
                }
                {
                    const float4 gB1 = *reinterpret_cast<const float4*>(&s_gsumT[g1_idx][k_half * 8u + 4u]);
                    const float4 sB1 = *reinterpret_cast<const float4*>(&s_gscaleT[g1_idx][k_half * 8u + 4u]);
                    acc[4] += (lo1 * gB1.x + (sp1 * sB1.x) * static_cast<float>(sd1[4]));
                    acc[5] += (lo1 * gB1.y + (sp1 * sB1.y) * static_cast<float>(sd1[5]));
                    acc[6] += (lo1 * gB1.z + (sp1 * sB1.z) * static_cast<float>(sd1[6]));
                    acc[7] += (lo1 * gB1.w + (sp1 * sB1.w) * static_cast<float>(sd1[7]));
                }
            }
        }
    };

    auto finish_tile = [&](const float (&acc)[8], uint32_t r, bool r_ok, [[maybe_unused]] uint64_t rr) {
        const float sr = r_ok ? args.s_row[r] : 0.0f;
        const float cc = sr * args.eff_unit;

        const float4 d0 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u]);
        const float4 d1 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u + 4u]);
        const float  wsum_m[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};

        if constexpr (kRigorous) {
            const uint4    b4    = r_ok ? *reinterpret_cast<const uint4*>(args.beta16 + rr * 8u)
                                        : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t bw[4] = {b4.x, b4.y, b4.z, b4.w};
            float          pb[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) pb[j] = 0.0f;
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint32_t hb    = (s & 1u) ? (bw[s >> 1] >> 16) : (bw[s >> 1] & 0xFFFFu);
                const float    beta  = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
                const float4   sA    = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u]);
                const float4   sB    = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u + 4u]);
                const float    sg[8] = {sA.x, sA.y, sA.z, sA.w, sB.x, sB.y, sB.z, sB.w};
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) pb[j] += sg[j] * beta;
            }
            const float4 e0     = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u]);
            const float4 e1     = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u + 4u]);
            const float  slp[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t m   = k_half * 8u + j;
                const float    D   = acc[j] - args.centre * wsum_m[j];
                const float    val = cc * D;
                float          u   = val + fabsf(cc) * ((pb[j] + slp[j]) * 1.0002f + 1.0e-5f * fabsf(D)) + 1.0e-20f;
                if (!ink_isfinite(u)) u = __builtin_inff();
                if (m < Mact && r_ok) {
                    args.u_buf[static_cast<uint64_t>(m) * args.Vp + r] = u;
                    if (ink_argmax_better(val, r, bv[j], bi[j])) {
                        bv[j] = val;
                        bi[j] = r;
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t m = k_half * 8u + j;
                if (m < Mact && r_ok) {
                    const float D   = acc[j] - args.centre * wsum_m[j];
                    const float val = cc * D;
                    args.u_buf[static_cast<uint64_t>(m) * args.Vp + r] = ink_isfinite(val) ? val : -__builtin_inff();
                }
            }
        }
    };

    if constexpr (kG8) {
        const bool     gs_a16 = ((reinterpret_cast<uintptr_t>(g16) & 15u) == 0u);
        const uint32_t nch8   = G >> 3;
        const uint32_t ld_r4  = lane >> 3;
        const uint32_t ld_g8  = lane & 7u;

        auto load_q_chunk8 = [&](uint4 (&pq)[4], uint32_t rt, uint32_t c8) {
            #pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t rr  = rt + it * 4u + ld_r4;
                const bool     ok  = rr < V;
                const uint64_t idx = static_cast<uint64_t>(ok ? rr : 0u) * G + c8 * 8u + ld_g8;
                pq[it] = ok ? hs_ld_u4_nt(qv + idx) : make_uint4(0u, 0u, 0u, 0u);
            }
        };

        uint32_t r0      = (blockIdx.x * 8u + wave) * 16u;
        uint4    pf_q[4] = {
            make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u),
            make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u),
        };
        if (r0 < V) load_q_chunk8(pf_q, r0, 0u);

        for (; r0 < V; r0 += tstr) {
            const uint32_t r    = r0 + l_idx;
            const bool     r_ok = r < V;
            const uint64_t rr   = r_ok ? static_cast<uint64_t>(r) : 0ULL;

            float acc[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

            for (uint32_t c8 = 0u; c8 < nch8; ++c8) {
                if (ld_g8 < 4u) {
                    #pragma unroll
                    for (uint32_t it = 0u; it < 4u; ++it) {
                        const uint32_t rw = it * 4u + ld_r4;
                        s_q[wave][rw][ld_g8 ^ ((rw >> 1) & 3u)] = pf_q[it];
                    }
                }
                hs_wave_lds_fence();

                uint4 gs8 = make_uint4(0u, 0u, 0u, 0u);
                if (r_ok) {
                    const uint64_t gs_base = rr * G + c8 * 8u;
                    if (gs_a16) {
                        gs8 = *reinterpret_cast<const uint4*>(g16 + gs_base);
                    } else {
                        const uint32_t w0 = static_cast<uint32_t>(g16[gs_base + 0u]) |
                                            (static_cast<uint32_t>(g16[gs_base + 1u]) << 16);
                        const uint32_t w1 = static_cast<uint32_t>(g16[gs_base + 2u]) |
                                            (static_cast<uint32_t>(g16[gs_base + 3u]) << 16);
                        const uint32_t w2 = static_cast<uint32_t>(g16[gs_base + 4u]) |
                                            (static_cast<uint32_t>(g16[gs_base + 5u]) << 16);
                        const uint32_t w3 = static_cast<uint32_t>(g16[gs_base + 6u]) |
                                            (static_cast<uint32_t>(g16[gs_base + 7u]) << 16);
                        gs8 = make_uint4(w0, w1, w2, w3);
                    }
                }

                run_half4(acc, c8 * 8u, gs8.x, gs8.y);

                hs_wave_lds_fence();
                if (ld_g8 >= 4u) {
                    const uint32_t lg = ld_g8 - 4u;
                    #pragma unroll
                    for (uint32_t it = 0u; it < 4u; ++it) {
                        const uint32_t rw = it * 4u + ld_r4;
                        s_q[wave][rw][lg ^ ((rw >> 1) & 3u)] = pf_q[it];
                    }
                }
                hs_wave_lds_fence();

                {
                    const bool     more = (c8 + 1u) < nch8;
                    const uint32_t nr0  = more ? r0 : (r0 + tstr);
                    const uint32_t nc8  = more ? (c8 + 1u) : 0u;
                    if (nr0 < V) load_q_chunk8(pf_q, nr0, nc8);
                }

                run_half4(acc, c8 * 8u + 4u, gs8.z, gs8.w);
            }

            finish_tile(acc, r, r_ok, rr);
        }
    } else {
        const bool     gs_a8 = ((reinterpret_cast<uintptr_t>(g16) & 7u) == 0u);
        const uint32_t nch   = G >> 2;
        const uint32_t ld_r  = lane >> 2;
        const uint32_t ld_g  = lane & 3u;

        auto load_q_chunk = [&](uint4 (&pq)[2], uint32_t rt, uint32_t c) {
            #pragma unroll
            for (uint32_t it = 0u; it < 2u; ++it) {
                const uint32_t rr  = rt + it * 8u + ld_r;
                const bool     ok  = rr < V;
                const uint64_t idx = static_cast<uint64_t>(ok ? rr : 0u) * G + c * 4u + ld_g;
                pq[it] = ok ? hs_ld_u4_nt(qv + idx) : make_uint4(0u, 0u, 0u, 0u);
            }
        };

        uint32_t r0      = (blockIdx.x * 8u + wave) * 16u;
        uint4    pf_q[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        if (r0 < V) load_q_chunk(pf_q, r0, 0u);

        for (; r0 < V; r0 += tstr) {
            const uint32_t r    = r0 + l_idx;
            const bool     r_ok = r < V;
            const uint64_t rr   = r_ok ? static_cast<uint64_t>(r) : 0ULL;

            float acc[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

            for (uint32_t c = 0u; c < nch; ++c) {
                #pragma unroll
                for (uint32_t it = 0u; it < 2u; ++it) {
                    const uint32_t rw = it * 8u + ld_r;
                    s_q[wave][rw][ld_g ^ ((rw >> 1) & 3u)] = pf_q[it];
                }
                hs_wave_lds_fence();

                {
                    const bool     more = (c + 1u) < nch;
                    const uint32_t nr0  = more ? r0 : (r0 + tstr);
                    const uint32_t nc   = more ? (c + 1u) : 0u;
                    if (nr0 < V) load_q_chunk(pf_q, nr0, nc);
                }

                uint2 gs4 = make_uint2(0u, 0u);
                if (r_ok) {
                    const uint64_t gs_base = rr * G + c * 4u;
                    if (gs_a8) {
                        gs4 = *reinterpret_cast<const uint2*>(g16 + gs_base);
                    } else {
                        const uint32_t w0 = static_cast<uint32_t>(g16[gs_base + 0u]) |
                                            (static_cast<uint32_t>(g16[gs_base + 1u]) << 16);
                        const uint32_t w1 = static_cast<uint32_t>(g16[gs_base + 2u]) |
                                            (static_cast<uint32_t>(g16[gs_base + 3u]) << 16);
                        gs4 = make_uint2(w0, w1);
                    }
                }

                run_half4(acc, c * 4u, gs4.x, gs4.y);
            }

            finish_tile(acc, r, r_ok, rr);
        }
    }

    if constexpr (kRigorous) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t bits = __float_as_uint(bv[j]);
            uint32_t uid  = bi[j];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const uint32_t ob = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bits), off));
                const uint32_t ou = static_cast<uint32_t>(__shfl_xor(static_cast<int>(uid), off));
                hs_argmax_merge(bits, uid, ob, ou);
            }
            if (l_idx == 0u) {
                s_bb[wave][k_half * 8u + j] = bits;
                s_bi[wave][k_half * 8u + j] = uid;
            }
        }
        lds_barrier();
        if (tid < 16u && tid < Mact) {
            uint32_t best_bits = s_bb[0][tid];
            uint32_t best_id   = s_bi[0][tid];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_id, s_bb[w][tid], s_bi[w][tid]);
            args.seed_ids[tid * kHsSeedCap + blockIdx.x] = best_id;
        }
    }
}

// ============================================================================
// 7. Stage 2: Exact Seed Eval + Optional TP=2 Cross-Rank P2P Seed Exchange
// ============================================================================

template <Fq2Mode kMode>
__global__ __launch_bounds__(256, 2)
void k_fitq2_hs_eval_seeds(const int8_t* __restrict__ a_i8,
                           const float* __restrict__ scale_blk_f32,
                           const float* __restrict__ wsuma_f32,
                           const void* __restrict__ w_payload,
                           const float* __restrict__ s_row_f32,
                           HsWs ws,
                           uint32_t nb,
                           uint32_t nbe,
                           uint32_t V_search,
                           uint32_t K,
                           uint32_t b_a8,
                           uint32_t num_blks,
                           uint32_t nt_n,
                           float eff_unit,
                           float centre,
                           Fitq2RtSpec sp) {
    __shared__ uint32_t s_b[8];
    __shared__ uint32_t s_i[8];
    if (blockIdx.x >= nbe) return; // block-uniform (bumped stall-avoidance blocks)

    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const bool     ok   = (ws.m_scal[m] != 0.0f);

    if (blockIdx.x == 0u && tid == 0u) {
        ws.cand_cnt[m]  = 0u;
        ws.need_fb[m]   = ok ? 0u : 1u;
        ws.late_fb[m]   = 0u;
        ws.seed_bits[m] = kHsNanBits;
        ws.seed_uid[m]  = kHsNoId;
    }

    [[maybe_unused]] Fitq2TileLaneMap<14> lmap14{};
    [[maybe_unused]] Fitq2RtLaneMap       lmap_rt{};
    if constexpr (kMode == Fq2Mode::PackedFq6) {
        lmap14 = make_fitq2_tile_lane_map<14>(lane);
    } else if constexpr (kMode == Fq2Mode::PackedRt) {
        lmap_rt = make_fitq2_rt_lane_map(sp, lane);
    }

    uint32_t       bits = kHsNanBits;
    uint32_t       uid  = kHsNoId;
    const uint32_t s    = blockIdx.x * 8u + wave;
    if (ok && s < nb) {
        const uint32_t id = ws.seed_ids[m * kHsSeedCap + s];
        if (id < V_search) { // wave-uniform
            const float logit = fq2_exact_row_logit_wave<kMode>(
                a_i8 + static_cast<uint64_t>(m) * K,
                scale_blk_f32 + static_cast<uint64_t>(m) * num_blks,
                wsuma_f32[m], w_payload, s_row_f32, id, K, b_a8, num_blks, nt_n,
                eff_unit, centre, sp, lmap14, lmap_rt, lane);
            bits = __float_as_uint(logit);
            uid  = id;
        }
    }
    if (lane == 0u) {
        s_b[wave] = bits;
        s_i[wave] = uid;
    }
    lds_barrier();
    if (tid == 0u) {
        uint32_t bb = s_b[0];
        uint32_t bi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(bb, bi, s_b[w], s_i[w]);
        ws.eval_bits[m * kHsEvalCap + blockIdx.x] = bb;
        ws.eval_ids[m * kHsEvalCap + blockIdx.x]  = bi;
    }
}

struct Hs2P2PSeedArgs {
    const uint32_t* need_fb;
    const uint32_t* eval_bits;
    const uint32_t* eval_ids;
    uint32_t*       thr_bits;       // ws.seed_bits + kHsThrWordOff
    uint32_t*       local_seed_buf;
    uint32_t*       peer_seed_buf;
    uint64_t*       local_flag;
    uint64_t*       peer_flag;
    uint64_t*       seq_dev;
    uint64_t        spin_limit;
    uint32_t        max_rows;
    uint32_t        mc;
    uint32_t        nbe;
};

// ONLY kernel in this TU using `__HIP_MEMORY_SCOPE_SYSTEM` atomics/fences (`dim3(1) x dim3(32)`).
// Exact mirror of `k_fitq_plain8_hs_p2p_seed_max`.
__global__ __launch_bounds__(32)
void k_fitq2_hs_p2p_seed_max(const Hs2P2PSeedArgs a) {
    const uint32_t lane = threadIdx.x;
    const uint32_t mc   = a.mc;

    uint32_t bb  = kHsNanBits;
    uint32_t bi  = kHsNoId;
    uint32_t nfb = 1u;
    if (lane < mc) {
        nfb = a.need_fb[lane];
        if (nfb == 0u) {
            for (uint32_t s = 0u; s < a.nbe; ++s) {
                hs_argmax_merge(bb, bi, a.eval_bits[lane * kHsEvalCap + s], a.eval_ids[lane * kHsEvalCap + s]);
            }
        }
    }
    const float    lval      = __uint_as_float(bb);
    const bool     local_ok  = (lane < mc) && (nfb == 0u) && (bi != kHsNoId) && ink_isfinite(lval);
    const uint32_t send_bits = local_ok ? bb : kHsNanBits;

    uint32_t seq_lo = 0u;
    uint32_t seq_hi = 0u;
    if (lane == 0u) {
        const uint64_t s = *a.seq_dev + 1ull;
        *a.seq_dev       = s;
        seq_lo           = static_cast<uint32_t>(s);
        seq_hi           = static_cast<uint32_t>(s >> 32);
    }
    seq_lo                = static_cast<uint32_t>(__shfl(static_cast<int>(seq_lo), 0));
    seq_hi                = static_cast<uint32_t>(__shfl(static_cast<int>(seq_hi), 0));
    const uint64_t seq    = (static_cast<uint64_t>(seq_hi) << 32) | static_cast<uint64_t>(seq_lo);
    const uint32_t slot   = static_cast<uint32_t>(seq & 1ull);
    const uint64_t s_base = static_cast<uint64_t>(slot) * a.max_rows;

    if (lane < mc) a.peer_seed_buf[s_base + lane] = send_bits;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#else
    __threadfence_system();
#endif
    if (lane == 0u) __hip_atomic_store(a.peer_flag + slot, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

    uint32_t got_peer = 0u;
    if (lane == 0u) {
        const uint64_t limit = (a.spin_limit != 0ull) ? a.spin_limit : kHsP2PSpinDefault;
        uint64_t       spins = 0ull;
        uint64_t       f     = __hip_atomic_load(a.local_flag + slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        got_peer             = 1u;
        while (f < seq) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
            if (spins >= 64ull && (spins & 63ull) == 63ull) __builtin_amdgcn_s_sleep(1);
#endif
            if (++spins >= limit) {
                got_peer = 0u;
                break;
            }
            f = __hip_atomic_load(a.local_flag + slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        if (f != seq) got_peer = 0u;
    }
    got_peer = static_cast<uint32_t>(__shfl(static_cast<int>(got_peer), 0));
    if (got_peer != 0u) {
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#else
        __threadfence_system();
#endif
    }

    if (lane < mc) {
        uint32_t fbits = bb;
        if (got_peer != 0u && local_ok) {
            const uint32_t pbits =
                __hip_atomic_load(a.local_seed_buf + s_base + lane, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const float pval = __uint_as_float(pbits);
            if (ink_isfinite(pval) && (pval > lval)) fbits = pbits;
        }
        a.thr_bits[lane] = fbits;
    }
}

// ============================================================================
// 8. Stage 3 & 4: Pass 2 Filter (`!(u_r < thr)`) + Exact Candidate Rescore
// ============================================================================

__global__ __launch_bounds__(256, 2)
void k_fitq2_hs_filter(HsWs ws, uint32_t V_search, uint32_t Vp, uint32_t nbe, uint32_t use_thr) {
    __shared__ uint32_t s_sb;
    __shared__ uint32_t s_si;
    const uint32_t m = blockIdx.y;
    if (ws.need_fb[m] != 0u) return; // block-uniform
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (wave == 0u) {
        uint32_t bb = kHsNanBits;
        uint32_t bi = kHsNoId;
        if (lane < nbe) {
            bb = ws.eval_bits[m * kHsEvalCap + lane];
            bi = ws.eval_ids[m * kHsEvalCap + lane];
        }
        if (lane + 32u < nbe) {
            hs_argmax_merge(bb, bi, ws.eval_bits[m * kHsEvalCap + lane + 32u],
                            ws.eval_ids[m * kHsEvalCap + lane + 32u]);
        }
        hs_wave_argmax(bb, bi);
        if (lane == 0u) {
            s_sb = bb;
            s_si = bi;
        }
    }
    lds_barrier();

    const uint32_t sbits    = s_sb;
    const uint32_t sid      = s_si;
    const float    seed_val = __uint_as_float(sbits);
    if (sid == kHsNoId || !ink_isfinite(seed_val)) {
        if (tid == 0u) ws.late_fb[m] = 1u;
        return;
    }
    if (blockIdx.x == 0u && tid == 0u) {
        ws.seed_bits[m] = sbits;
        ws.seed_uid[m]  = sid;
    }

    float thr_val = seed_val;
    if (use_thr != 0u) {
        const float f = __uint_as_float(ws.seed_bits[kHsThrWordOff + m]);
        thr_val       = ink_isfinite(f) ? f : seed_val;
    }

    const float4*  ub   = reinterpret_cast<const float4*>(ws.u_buf + static_cast<uint64_t>(m) * Vp);
    uint32_t*      cand = ws.cand_ids + m * kHsCandCap;
    const uint32_t nvec = (V_search + 3u) >> 2;
    const uint32_t tw   = gridDim.x * 8u;
    const uint32_t wg   = blockIdx.x * 8u + wave;

    for (uint32_t base = wg * 32u; base < nvec; base += tw * 32u) {
        const uint32_t idx   = base + lane;
        const bool     valid = idx < nvec;
        const float4   u4    = valid ? ub[idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float    uu[4] = {u4.x, u4.y, u4.z, u4.w};
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t rr   = idx * 4u + e;
            const bool     pred = valid && (rr < V_search) && !(uu[e] < thr_val);
            const uint32_t mask = static_cast<uint32_t>(__ballot(pred ? 1 : 0));
            if (mask != 0u) {
                const uint32_t cnt = static_cast<uint32_t>(__popc(mask));
                uint32_t       slot0 = 0u;
                if (lane == 0u) slot0 = atomicAdd(&ws.cand_cnt[m], cnt);
                slot0 = static_cast<uint32_t>(__shfl(static_cast<int>(slot0), 0));
                const uint32_t slot = slot0 + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                if (pred && slot < kHsCandCap) cand[slot] = rr;
                if (lane == 0u && slot0 + cnt > kHsCandCap) ws.late_fb[m] = 1u;
            }
        }
    }
}

// Multi-block exact candidate rescore across all 64 CUs (`ws.fb_bits/fb_uid`, stride `kHsFbBlocks = 96`).
// Block-interleaved assignment (`c = wave * gridDim.x + blockIdx.x`) spreads even small candidate counts
// (`cnt <= 64`) across all 64 CUs, while idle blocks (`blockIdx.x >= cnt`) exit before lane-map / LDS work.
template <Fq2Mode kMode>
__global__ __launch_bounds__(256, (kMode == Fq2Mode::PackedRt) ? 2 : 4)
void k_fitq2_hs_rescore_p1(const int8_t* __restrict__ a_i8,
                           const float* __restrict__ scale_blk_f32,
                           const float* __restrict__ wsuma_f32,
                           const void* __restrict__ w_payload,
                           const float* __restrict__ s_row_f32,
                           HsWs ws,
                           uint32_t K,
                           uint32_t b_a8,
                           uint32_t num_blks,
                           uint32_t nt_n,
                           float eff_unit,
                           float centre,
                           Fitq2RtSpec sp) {
    __shared__ uint32_t s_b[8];
    __shared__ uint32_t s_i[8];
    const uint32_t m = blockIdx.y;
    if ((ws.need_fb[m] | ws.late_fb[m]) != 0u) return; // block-uniform early exit

    const uint32_t tid = threadIdx.x;
    const uint32_t cnt = (ws.cand_cnt[m] < kHsCandCap) ? ws.cand_cnt[m] : kHsCandCap;
    if (blockIdx.x >= cnt) { // block-uniform fast exit for idle blocks
        if (tid == 0u) {
            ws.fb_bits[m * kHsFbBlocks + blockIdx.x] = kHsNanBits;
            ws.fb_uid[m * kHsFbBlocks + blockIdx.x]  = kHsNoId;
        }
        return;
    }

    const uint32_t wave     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const int8_t*  a_row    = a_i8 + static_cast<uint64_t>(m) * K;
    const float*   sc_row   = scale_blk_f32 + static_cast<uint64_t>(m) * num_blks;
    const float    ws_m     = wsuma_f32[m];
    const uint32_t c_stride = gridDim.x * 8u;

    [[maybe_unused]] Fitq2TileLaneMap<14> lmap14{};
    [[maybe_unused]] Fitq2RtLaneMap       lmap_rt{};
    if constexpr (kMode == Fq2Mode::PackedFq6) {
        lmap14 = make_fitq2_tile_lane_map<14>(lane);
    } else if constexpr (kMode == Fq2Mode::PackedRt) {
        lmap_rt = make_fitq2_rt_lane_map(sp, lane);
    }

    uint32_t bits = kHsNanBits;
    uint32_t uid  = kHsNoId;
    for (uint32_t c = wave * gridDim.x + blockIdx.x; c < cnt; c += c_stride) {
        const uint32_t id    = ws.cand_ids[m * kHsCandCap + c];
        const float    logit = fq2_exact_row_logit_wave<kMode>(
            a_row, sc_row, ws_m, w_payload, s_row_f32, id, K, b_a8, num_blks, nt_n,
            eff_unit, centre, sp, lmap14, lmap_rt, lane);
        hs_argmax_merge(bits, uid, __float_as_uint(logit), id);
    }
    if (lane == 0u) {
        s_b[wave] = bits;
        s_i[wave] = uid;
    }
    lds_barrier();
    if (tid == 0u) {
        uint32_t best_b = s_b[0];
        uint32_t best_i = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_b, best_i, s_b[w], s_i[w]);
        ws.fb_bits[m * kHsFbBlocks + blockIdx.x] = best_b;
        ws.fb_uid[m * kHsFbBlocks + blockIdx.x]  = best_i;
    }
}

__global__ __launch_bounds__(128, 2)
void k_fitq2_hs_rescore_p2(HsWs ws,
                           int32_t* __restrict__ out_ids,
                           uint32_t* __restrict__ out_vals_u32,
                           uint32_t rc_blks) {
    const uint32_t m = blockIdx.x;
    if ((ws.need_fb[m] | ws.late_fb[m]) != 0u) return; // block-uniform early exit
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint32_t s_b[4];
    __shared__ uint32_t s_i[4];

    uint32_t bb = kHsNanBits;
    uint32_t bi = kHsNoId;
    if (tid < rc_blks) {
        bb = ws.fb_bits[m * kHsFbBlocks + tid];
        bi = ws.fb_uid[m * kHsFbBlocks + tid];
    }
    hs_wave_argmax(bb, bi);
    if (lane == 0u) {
        s_b[wave] = bb;
        s_i[wave] = bi;
    }
    lds_barrier();
    if (tid == 0u) {
        uint32_t fb = s_b[0];
        uint32_t fi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) hs_argmax_merge(fb, fi, s_b[w], s_i[w]);
        hs_argmax_merge(fb, fi, ws.seed_bits[m], ws.seed_uid[m]); // local exact seed always participates
        out_ids[m]      = (fi == kHsNoId) ? 0 : static_cast<int32_t>(fi);
        out_vals_u32[m] = (fi == kHsNoId) ? kHsNanBits : fb;
    }
}

// ============================================================================
// 9. Stage 5: Exact Pruned Device Fallback (16-Row Parallel Tile Scan + Cross-Token Dedup)
// ============================================================================

__global__ __launch_bounds__(32, 1)
void k_fitq2_hs_force_fallback(HsWs ws, uint32_t M) {
    const uint32_t t = threadIdx.x;
    if (t < M) {
        ws.need_fb[t]   = 1u;
        ws.late_fb[t]   = 0u;
        ws.seed_bits[t] = kHsNanBits;
        ws.seed_uid[t]  = kHsNoId;
    }
}

template <Fq2Mode kMode>
__global__ __launch_bounds__(256, 2)
void k_fitq2_hs_fallback_p1(const int8_t* __restrict__ a_i8,
                            const float* __restrict__ scale_blk_f32,
                            const float* __restrict__ wsuma_f32,
                            const void* __restrict__ w_payload,
                            const float* __restrict__ s_row_f32,
                            HsWs ws,
                            uint32_t V_search,
                            uint32_t Vp,
                            uint32_t K,
                            uint32_t b_a8,
                            uint32_t num_blks,
                            uint32_t nt_n,
                            float eff_unit,
                            float centre,
                            Fitq2RtSpec sp,
                            uint32_t use_thr) {
    __shared__ uint32_t s_b[8];
    __shared__ uint32_t s_i[8];

    const uint32_t m = blockIdx.y;
    if ((ws.need_fb[m] | ws.late_fb[m]) == 0u) return; // block-uniform early exit

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const int8_t*  a_row  = a_i8 + static_cast<uint64_t>(m) * K;
    const float*   sc_row = scale_blk_f32 + static_cast<uint64_t>(m) * num_blks;
    const float    ws_m   = wsuma_f32[m];
    const float*   u_row  = ws.u_buf + static_cast<uint64_t>(m) * Vp;
    const bool     nfb    = (ws.need_fb[m] != 0u);
    float          thr    = __uint_as_float(ws.seed_bits[m]);
    if (use_thr != 0u && !nfb && ink_isfinite(thr)) {
        const float p2p_thr = __uint_as_float(ws.seed_bits[kHsThrWordOff + m]);
        if (ink_isfinite(p2p_thr) && p2p_thr > thr) thr = p2p_thr;
    }
    const bool no_prune = nfb || !ink_isfinite(thr);

    [[maybe_unused]] Fitq2TileLaneMap<14> lmap14{};
    [[maybe_unused]] Fitq2RtLaneMap       lmap_rt{};
    if constexpr (kMode == Fq2Mode::PackedFq6) {
        lmap14 = make_fitq2_tile_lane_map<14>(lane);
    } else if constexpr (kMode == Fq2Mode::PackedRt) {
        lmap_rt = make_fitq2_rt_lane_map(sp, lane);
    }

    uint32_t bb = kHsNanBits;
    uint32_t bi = kHsNoId;

    if constexpr (kMode == Fq2Mode::Plain8) {
        const uint32_t chunk_stride = gridDim.x * 8u * 32u;
        for (uint32_t base = (blockIdx.x * 8u + wave) * 32u; base < V_search; base += chunk_stride) {
            const uint32_t r0   = base + lane;
            const bool     keep = (r0 < V_search) && (no_prune || !(u_row[r0] < thr));
            uint32_t       mask = static_cast<uint32_t>(__ballot(keep ? 1 : 0));
            while (mask != 0u) {
                const uint32_t r = base + static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= mask - 1u;
                const float logit = fq2_exact_row_logit_wave<Fq2Mode::Plain8>(
                    a_row, sc_row, ws_m, w_payload, s_row_f32, r, K, b_a8, num_blks, nt_n,
                    eff_unit, centre, sp, lmap14, lmap_rt, lane);
                hs_argmax_merge(bb, bi, __float_as_uint(logit), r);
            }
        }
    } else {
        // Packed: 1 wave32 evaluates an entire 16-row tile in parallel whenever any row in the tile survives pruning.
        const uint32_t* streams       = static_cast<const uint32_t*>(w_payload);
        const uint32_t  k_half        = lane >> 4;
        const uint32_t  tiles_per_blk = b_a8 >> 4;
        const uint32_t  total_tiles   = num_blks * tiles_per_blk;
        const uint32_t  nt_search     = (V_search + 15u) >> 4;
        const uint32_t  ti_stride     = gridDim.x * 8u;
        const float     c_val         = (kMode == Fq2Mode::PackedFq6) ? Fitq2Traits<14>::kCentre : centre;

        for (uint32_t ti = blockIdx.x * 8u + wave; ti < nt_search; ti += ti_stride) {
            const uint32_t r0     = ti << 4;
            const uint32_t r      = r0 + lane;
            const bool     keep   = (lane < 16u) && (r < V_search) && (no_prune || !(u_row[r] < thr));
            const uint32_t mask16 = static_cast<uint32_t>(__ballot(keep ? 1 : 0));
            if (mask16 == 0u) continue; // wave-uniform skip of entire 16-row tile

            float acc_f32 = 0.0f;
            uint2 cur_regs = make_uint2(0u, 0u);
            if (total_tiles > 0u) {
                if constexpr (kMode == Fq2Mode::PackedFq6) {
                    cur_regs = fetch_tile2_16x16_regs_nt<14>(
                        tile2_ptr_input_major<14>(streams, nt_n, ti, 0u), lane);
                } else {
                    cur_regs = fetch_tile2_rt_regs_nt(tile2_ptr_rt(streams, nt_n, ti, 0u, sp.W), sp, lane);
                }
            }
            for (uint32_t b = 0u; b < num_blks; ++b) {
                int32_t        acc = 0;
                const uint32_t tj0 = b * tiles_per_blk;
                for (uint32_t t = 0u; t < tiles_per_blk; ++t) {
                    const uint32_t tj        = tj0 + t;
                    uint2          next_regs = make_uint2(0u, 0u);
                    if (tj + 1u < total_tiles) {
                        if constexpr (kMode == Fq2Mode::PackedFq6) {
                            next_regs = fetch_tile2_16x16_regs_nt<14>(
                                tile2_ptr_input_major<14>(streams, nt_n, ti, tj + 1u), lane);
                        } else {
                            next_regs = fetch_tile2_rt_regs_nt(
                                tile2_ptr_rt(streams, nt_n, ti, tj + 1u, sp.W), sp, lane);
                        }
                    }
                    uint2 q8;
                    if constexpr (kMode == Fq2Mode::PackedFq6) {
                        q8 = unpack_tile2_16x16_regs<14>(cur_regs, lmap14);
                    } else {
                        q8 = unpack_tile2_rt_regs(cur_regs, sp, lmap_rt);
                    }
                    cur_regs = next_regs;
                    const uint2 a8 = *reinterpret_cast<const uint2*>(a_row + (tj << 4) + (k_half << 3));
                    acc = fitq_sudot4(a8.x, q8.x, acc);
                    acc = fitq_sudot4(a8.y, q8.y, acc);
                }
                const int32_t tot = acc + __shfl_xor(acc, 16);
                acc_f32 += sc_row[b] * static_cast<float>(tot);
            }
            if (keep) {
                const float sr_u  = s_row_f32[r] * eff_unit;
                const float logit = sr_u * (acc_f32 - c_val * ws_m);
                hs_argmax_merge(bb, bi, __float_as_uint(logit), r);
            }
        }
        // Reduce across lanes 0..15 of the wave into lane 0.
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const uint32_t ob = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bb), off));
            const uint32_t ou = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bi), off));
            hs_argmax_merge(bb, bi, ob, ou);
        }
    }

    if (lane == 0u) {
        s_b[wave] = bb;
        s_i[wave] = bi;
    }
    lds_barrier();
    if (tid == 0u) {
        uint32_t best_b = s_b[0];
        uint32_t best_i = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_b, best_i, s_b[w], s_i[w]);
        uint32_t* fb_b                     = ws.cand_ids + static_cast<uint64_t>(m) * kHsCandCap;
        fb_b[blockIdx.x]                   = best_b;
        fb_b[kHsFbGridBlocks + blockIdx.x] = best_i;
    }
}

// Cross-token deduplicated fallback (`mc >= 2`, `kMaxNR = 8` for `PackedFq6`/`Plain8`, `4` for `PackedRt`):
// Each surviving 16-row Packed tile (or Plain8 row) fetches & unpacks weights ONCE for all active fallback
// tokens in the group (up to 8x HBM bandwidth savings on DFlash2 while keeping VGPRs lean, PRIV=0).
template <Fq2Mode kMode, uint32_t kMaxNR>
__global__ __launch_bounds__(256, 2)
void k_fitq2_hs_fallback_dedup_p1(const int8_t* __restrict__ a_i8,
                                  const float* __restrict__ scale_blk_f32,
                                  const float* __restrict__ wsuma_f32,
                                  const void* __restrict__ w_payload,
                                  const float* __restrict__ s_row_f32,
                                  HsWs ws,
                                  uint32_t V_search,
                                  uint32_t Vp,
                                  uint32_t K,
                                  uint32_t b_a8,
                                  uint32_t num_blks,
                                  [[maybe_unused]] uint32_t nt_n,
                                  float eff_unit,
                                  float centre,
                                  [[maybe_unused]] Fitq2RtSpec sp,
                                  uint32_t mc_sub,
                                  uint32_t row_off,
                                  uint32_t use_thr) {
    __shared__ uint32_t s_active_mask;
    __shared__ float    s_thr[kMaxNR];
    __shared__ uint32_t s_no_prune[kMaxNR];
    __shared__ float    s_ws[kMaxNR];
    __shared__ uint32_t s_bb[8][kMaxNR];
    __shared__ uint32_t s_bi[8][kMaxNR];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid == 0u) {
        uint32_t am = 0u;
        #pragma unroll
        for (uint32_t m = 0u; m < kMaxNR; ++m) {
            const uint32_t ridx = row_off + m;
            if (m < mc_sub && (ws.need_fb[ridx] | ws.late_fb[ridx]) != 0u) {
                const bool nfb = (ws.need_fb[ridx] != 0u);
                float      thr = __uint_as_float(ws.seed_bits[ridx]);
                if (use_thr != 0u && !nfb && ink_isfinite(thr)) {
                    const float p2p_thr = __uint_as_float(ws.seed_bits[kHsThrWordOff + ridx]);
                    if (ink_isfinite(p2p_thr) && p2p_thr > thr) thr = p2p_thr;
                }
                s_thr[m]      = thr;
                s_no_prune[m] = (nfb || !ink_isfinite(thr)) ? 1u : 0u;
                s_ws[m]       = wsuma_f32[ridx];
                am |= (1u << m);
            } else {
                s_thr[m]      = 0.0f;
                s_no_prune[m] = 0u;
                s_ws[m]       = 0.0f;
            }
        }
        s_active_mask = am;
    }
    lds_barrier();

    const uint32_t active_mask = s_active_mask;
    if (active_mask == 0u) return; // block-uniform no-op when all rows in this group certified

    [[maybe_unused]] Fitq2TileLaneMap<14> lmap14{};
    [[maybe_unused]] Fitq2RtLaneMap       lmap_rt{};
    if constexpr (kMode == Fq2Mode::PackedFq6) {
        lmap14 = make_fitq2_tile_lane_map<14>(lane);
    } else if constexpr (kMode == Fq2Mode::PackedRt) {
        lmap_rt = make_fitq2_rt_lane_map(sp, lane);
    }

    uint32_t bb[kMaxNR];
    uint32_t bi[kMaxNR];
    #pragma unroll
    for (uint32_t m = 0u; m < kMaxNR; ++m) {
        bb[m] = kHsNanBits;
        bi[m] = kHsNoId;
    }

    if constexpr (kMode == Fq2Mode::Plain8) {
        const uint32_t blk_u32      = b_a8 >> 2;
        const uint32_t chunk_stride = gridDim.x * 8u * 32u;
        for (uint32_t base = (blockIdx.x * 8u + wave) * 32u; base < V_search; base += chunk_stride) {
            const uint32_t r0          = base + lane;
            uint32_t       m_need_lane = 0u;
            if (r0 < V_search) {
                #pragma unroll
                for (uint32_t m = 0u; m < kMaxNR; ++m) {
                    if ((active_mask & (1u << m)) != 0u) {
                        if ((s_no_prune[m] != 0u) ||
                            !(ws.u_buf[static_cast<uint64_t>(row_off + m) * Vp + r0] < s_thr[m])) {
                            m_need_lane |= (1u << m);
                        }
                    }
                }
            }
            uint32_t union_mask = static_cast<uint32_t>(__ballot(m_need_lane != 0u ? 1 : 0));
            while (union_mask != 0u) {
                const uint32_t c      = static_cast<uint32_t>(__builtin_ctz(union_mask));
                union_mask &= union_mask - 1u;
                const uint32_t r      = base + c;
                const uint32_t r_mask = static_cast<uint32_t>(__shfl(static_cast<int>(m_need_lane), static_cast<int>(c)));
                const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(
                    static_cast<const uint8_t*>(w_payload) + static_cast<uint64_t>(r) * K);

                float acc_f32[kMaxNR];
                #pragma unroll
                for (uint32_t m = 0u; m < kMaxNR; ++m) acc_f32[m] = 0.0f;

                for (uint32_t b = 0u; b < num_blks; ++b) {
                    int32_t acc[kMaxNR];
                    #pragma unroll
                    for (uint32_t m = 0u; m < kMaxNR; ++m) acc[m] = 0;
                    const uint32_t off = b * blk_u32;
                    for (uint32_t i = lane; i < blk_u32; i += 32u) {
                        const uint32_t wv = hs_ld_u32_nt(w_u32 + off + i);
                        #pragma unroll
                        for (uint32_t m = 0u; m < kMaxNR; ++m) {
                            if ((r_mask & (1u << m)) != 0u) {
                                const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(
                                    a_i8 + static_cast<uint64_t>(row_off + m) * K);
                                acc[m] = fitq_sudot4(a_u32[off + i], wv, acc[m]);
                            }
                        }
                    }
                    #pragma unroll
                    for (uint32_t m = 0u; m < kMaxNR; ++m) {
                        if ((r_mask & (1u << m)) != 0u) {
                            int32_t tot = acc[m];
                            #pragma unroll
                            for (int sh = 16; sh > 0; sh >>= 1) tot += __shfl_xor(tot, sh);
                            const float scb = scale_blk_f32[static_cast<uint64_t>(row_off + m) * num_blks + b];
                            acc_f32[m] += scb * static_cast<float>(tot);
                        }
                    }
                }
                const float sr_u = s_row_f32[r] * eff_unit;
                #pragma unroll
                for (uint32_t m = 0u; m < kMaxNR; ++m) {
                    if ((r_mask & (1u << m)) != 0u) {
                        const float logit = sr_u * (acc_f32[m] - centre * s_ws[m]);
                        hs_argmax_merge(bb[m], bi[m], __float_as_uint(logit), r);
                    }
                }
            }
        }
    } else {
        const uint32_t* streams       = static_cast<const uint32_t*>(w_payload);
        const uint32_t  k_half        = lane >> 4;
        const uint32_t  tiles_per_blk = b_a8 >> 4;
        const uint32_t  total_tiles   = num_blks * tiles_per_blk;
        const uint32_t  nt_search     = (V_search + 15u) >> 4;
        const uint32_t  ti_stride     = gridDim.x * 8u;
        const float     c_val         = (kMode == Fq2Mode::PackedFq6) ? Fitq2Traits<14>::kCentre : centre;

        for (uint32_t ti = blockIdx.x * 8u + wave; ti < nt_search; ti += ti_stride) {
            const uint32_t r0        = ti << 4;
            const uint32_t r         = r0 + lane;
            const bool     r_in_tile = (lane < 16u) && (r < V_search);

            uint32_t keep_lane_mask = 0u;
            uint32_t tile_m_mask    = 0u;
            #pragma unroll
            for (uint32_t m = 0u; m < kMaxNR; ++m) {
                bool km = false;
                if ((active_mask & (1u << m)) != 0u && r_in_tile) {
                    km = (s_no_prune[m] != 0u) ||
                         !(ws.u_buf[static_cast<uint64_t>(row_off + m) * Vp + r] < s_thr[m]);
                }
                if (km) keep_lane_mask |= (1u << m);
                if (__ballot(km ? 1 : 0) != 0ULL) tile_m_mask |= (1u << m);
            }
            if (tile_m_mask == 0u) continue; // wave-uniform skip of entire 16-row tile

            float acc_f32[kMaxNR];
            #pragma unroll
            for (uint32_t m = 0u; m < kMaxNR; ++m) acc_f32[m] = 0.0f;

            uint2 cur_regs = make_uint2(0u, 0u);
            if (total_tiles > 0u) {
                if constexpr (kMode == Fq2Mode::PackedFq6) {
                    cur_regs = fetch_tile2_16x16_regs_nt<14>(
                        tile2_ptr_input_major<14>(streams, nt_n, ti, 0u), lane);
                } else {
                    cur_regs = fetch_tile2_rt_regs_nt(tile2_ptr_rt(streams, nt_n, ti, 0u, sp.W), sp, lane);
                }
            }

            for (uint32_t b = 0u; b < num_blks; ++b) {
                int32_t acc[kMaxNR];
                #pragma unroll
                for (uint32_t m = 0u; m < kMaxNR; ++m) acc[m] = 0;

                const uint32_t tj0 = b * tiles_per_blk;
                for (uint32_t t = 0u; t < tiles_per_blk; ++t) {
                    const uint32_t tj        = tj0 + t;
                    uint2          next_regs = make_uint2(0u, 0u);
                    if (tj + 1u < total_tiles) {
                        if constexpr (kMode == Fq2Mode::PackedFq6) {
                            next_regs = fetch_tile2_16x16_regs_nt<14>(
                                tile2_ptr_input_major<14>(streams, nt_n, ti, tj + 1u), lane);
                        } else {
                            next_regs = fetch_tile2_rt_regs_nt(
                                tile2_ptr_rt(streams, nt_n, ti, tj + 1u, sp.W), sp, lane);
                        }
                    }
                    uint2 q8;
                    if constexpr (kMode == Fq2Mode::PackedFq6) {
                        q8 = unpack_tile2_16x16_regs<14>(cur_regs, lmap14);
                    } else {
                        q8 = unpack_tile2_rt_regs(cur_regs, sp, lmap_rt);
                    }
                    cur_regs = next_regs;
                    const uint32_t a_off = (tj << 4) + (k_half << 3);
                    #pragma unroll
                    for (uint32_t m = 0u; m < kMaxNR; ++m) {
                        if ((tile_m_mask & (1u << m)) != 0u) {
                            const uint2 a8 = *reinterpret_cast<const uint2*>(
                                a_i8 + static_cast<uint64_t>(row_off + m) * K + a_off);
                            acc[m] = fitq_sudot4(a8.x, q8.x, acc[m]);
                            acc[m] = fitq_sudot4(a8.y, q8.y, acc[m]);
                        }
                    }
                }
                #pragma unroll
                for (uint32_t m = 0u; m < kMaxNR; ++m) {
                    if ((tile_m_mask & (1u << m)) != 0u) {
                        const int32_t tot = acc[m] + __shfl_xor(acc[m], 16);
                        const float   scb = scale_blk_f32[static_cast<uint64_t>(row_off + m) * num_blks + b];
                        acc_f32[m] += scb * static_cast<float>(tot);
                    }
                }
            }

            if (keep_lane_mask != 0u) {
                const float sr_u = s_row_f32[r] * eff_unit;
                #pragma unroll
                for (uint32_t m = 0u; m < kMaxNR; ++m) {
                    if ((keep_lane_mask & (1u << m)) != 0u) {
                        const float logit = sr_u * (acc_f32[m] - c_val * s_ws[m]);
                        hs_argmax_merge(bb[m], bi[m], __float_as_uint(logit), r);
                    }
                }
            }
        }
        // Reduce across lanes 0..15 of the wave into lane 0 for each active row.
        #pragma unroll
        for (uint32_t m = 0u; m < kMaxNR; ++m) {
            if ((active_mask & (1u << m)) != 0u) {
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    const uint32_t ob = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bb[m]), off));
                    const uint32_t ou = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bi[m]), off));
                    hs_argmax_merge(bb[m], bi[m], ob, ou);
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < kMaxNR; ++m) {
            s_bb[wave][m] = bb[m];
            s_bi[wave][m] = bi[m];
        }
    }
    lds_barrier();

    if (wave == 0u && lane < mc_sub && (active_mask & (1u << lane)) != 0u) {
        uint32_t best_b = s_bb[0][lane];
        uint32_t best_i = s_bi[0][lane];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_b, best_i, s_bb[w][lane], s_bi[w][lane]);
        uint32_t* fb_b                     = ws.cand_ids + static_cast<uint64_t>(row_off + lane) * kHsCandCap;
        fb_b[blockIdx.x]                   = best_b;
        fb_b[kHsFbGridBlocks + blockIdx.x] = best_i;
    }
}

template <bool kFromFbBuf>
__global__ __launch_bounds__(128, 2)
void k_fitq2_hs_fallback_p2(HsWs ws,
                            int32_t* __restrict__ out_ids,
                            uint32_t* __restrict__ out_vals_u32,
                            uint32_t fb_blks) {
    const uint32_t m = blockIdx.x;
    if ((ws.need_fb[m] | ws.late_fb[m]) == 0u) return; // block-uniform
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint32_t s_b[4];
    __shared__ uint32_t s_i[4];

    uint32_t bb = kHsNanBits;
    uint32_t bi = kHsNoId;
    if (tid < fb_blks) {
        if constexpr (kFromFbBuf) {
            const uint64_t off = static_cast<uint64_t>(m) * kHsFbBlocks + tid;
            bb                 = ws.fb_bits[off];
            bi                 = ws.fb_uid[off];
        } else {
            const uint32_t* fb_b = ws.cand_ids + static_cast<uint64_t>(m) * kHsCandCap;
            bb                   = fb_b[tid];
            bi                   = fb_b[kHsFbGridBlocks + tid];
        }
    }
    hs_wave_argmax(bb, bi);
    if (lane == 0u) {
        s_b[wave] = bb;
        s_i[wave] = bi;
    }
    lds_barrier();
    if (tid == 0u) {
        uint32_t fb = s_b[0];
        uint32_t fi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) hs_argmax_merge(fb, fi, s_b[w], s_i[w]);
        if (ws.need_fb[m] == 0u && ws.seed_uid[m] != kHsNoId) {
            hs_argmax_merge(fb, fi, ws.seed_bits[m], ws.seed_uid[m]); // local exact seed always participates
        }
        out_ids[m]      = (fi == kHsNoId) ? 0 : static_cast<int32_t>(fi);
        out_vals_u32[m] = (fi == kHsNoId) ? kHsNanBits : fb;
    }
}

// ============================================================================
// 10. Top-16 Pick & Exact FITQ 2.0 Top-64 -> Top-16 Rescore Kernels
// ============================================================================

__global__ __launch_bounds__(256, 2)
void k_fitq2_hs_top16_pick(HsWs ws, uint32_t V_search, uint32_t Vp) {
    __shared__ uint32_t s_vb[512];
    __shared__ uint32_t s_id[512];
    __shared__ uint32_t s_wb[8];
    __shared__ uint32_t s_wi[8];
    __shared__ uint32_t s_ws[8];

    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float4*  ub   = reinterpret_cast<const float4*>(ws.u_buf + static_cast<uint64_t>(m) * Vp);
    const uint32_t nvec = (V_search + 3u) >> 2;
    const uint32_t step = gridDim.x * 256u;

    uint32_t b0 = kHsNanBits, i0 = kHsNoId;
    uint32_t b1 = kHsNanBits, i1 = kHsNoId;
    auto push2 = [&](uint32_t vb, uint32_t id) {
        if (ink_argmax_better(__uint_as_float(vb), id, __uint_as_float(b0), i0)) {
            b1 = b0; i1 = i0;
            b0 = vb; i0 = id;
        } else if (ink_argmax_better(__uint_as_float(vb), id, __uint_as_float(b1), i1)) {
            b1 = vb; i1 = id;
        }
    };

    for (uint32_t vi = blockIdx.x * 256u + tid; vi < nvec; vi += step) {
        const float4   u4    = ub[vi];
        const uint32_t r0    = vi * 4u;
        const float    uu[4] = {u4.x, u4.y, u4.z, u4.w};
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t rr = r0 + e;
            if (rr < V_search) push2(__float_as_uint(uu[e]), rr);
        }
    }

    s_vb[tid]        = b0;
    s_id[tid]        = i0;
    s_vb[256u + tid] = b1;
    s_id[256u + tid] = i1;
    lds_barrier();

    uint32_t* dst_ids  = ws.cand_ids + static_cast<uint64_t>(m) * kHsCandCap + blockIdx.x * kHsTop16PerBlk;
    uint32_t* dst_bits = ws.cand_ids + static_cast<uint64_t>(m) * kHsCandCap + 256u + blockIdx.x * kHsTop16PerBlk;

    for (uint32_t it = 0u; it < kHsTop16PerBlk; ++it) {
        const uint32_t va = s_vb[tid], ia = s_id[tid];
        const uint32_t vb = s_vb[256u + tid], ib = s_id[256u + tid];
        const bool     take_b = ink_argmax_better(__uint_as_float(vb), ib, __uint_as_float(va), ia);
        uint32_t       mv = take_b ? vb : va;
        uint32_t       mi = take_b ? ib : ia;
        uint32_t       ms = take_b ? (256u + tid) : tid;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t ov = static_cast<uint32_t>(__shfl_xor(static_cast<int>(mv), off));
            const uint32_t oi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(mi), off));
            const uint32_t os = static_cast<uint32_t>(__shfl_xor(static_cast<int>(ms), off));
            if (ink_argmax_better(__uint_as_float(ov), oi, __uint_as_float(mv), mi)) {
                mv = ov; mi = oi; ms = os;
            }
        }
        if (lane == 0u) {
            s_wb[wave] = mv;
            s_wi[wave] = mi;
            s_ws[wave] = ms;
        }
        lds_barrier();

        if (tid == 0u) {
            uint32_t fv = s_wb[0], fi = s_wi[0], fs = s_ws[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (ink_argmax_better(__uint_as_float(s_wb[w]), s_wi[w], __uint_as_float(fv), fi)) {
                    fv = s_wb[w]; fi = s_wi[w]; fs = s_ws[w];
                }
            }
            dst_ids[it]  = fi;
            dst_bits[it] = fv;
            if (fs < 512u) {
                s_vb[fs] = kHsNanBits;
                s_id[fs] = kHsNoId;
            }
        }
        lds_barrier();
    }
}

template <Fq2Mode kMode>
__global__ __launch_bounds__(1024, 1)
void k_fitq2_hs_top16_rescore(const int8_t* __restrict__ a_i8,
                              const float* __restrict__ scale_blk_f32,
                              const float* __restrict__ wsuma_f32,
                              const void* __restrict__ w_payload,
                              const float* __restrict__ s_row_f32,
                              HsWs ws,
                              int32_t* __restrict__ out_ids,
                              float* __restrict__ out_vals,
                              uint32_t V_search,
                              uint32_t K,
                              uint32_t b_a8,
                              uint32_t num_blks,
                              uint32_t nt_n,
                              float eff_unit,
                              float centre,
                              Fitq2RtSpec sp,
                              uint32_t num_cands) {
    __shared__ uint32_t s_vb[256];
    __shared__ uint32_t s_id[256];
    __shared__ uint32_t s_eb[kHsTop16Rescore];
    __shared__ uint32_t s_ei[kHsTop16Rescore];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t* src_ids  = ws.cand_ids + static_cast<uint64_t>(m) * kHsCandCap;
    const uint32_t* src_bits = src_ids + 256u;
    if (tid < 256u) {
        s_vb[tid] = (tid < num_cands) ? src_bits[tid] : kHsNanBits;
        s_id[tid] = (tid < num_cands) ? src_ids[tid] : kHsNoId;
    }
    lds_barrier();

    // 256-element parallel bitonic sort (descending score, ascending id on ties).
    for (uint32_t k = 2u; k <= 256u; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            if (tid < 256u) {
                const uint32_t ixj = tid ^ j;
                if (ixj > tid) {
                    const uint32_t bt = s_vb[tid], it = s_id[tid];
                    const uint32_t bo = s_vb[ixj], io = s_id[ixj];
                    const bool o_better = ink_argmax_better(__uint_as_float(bo), io, __uint_as_float(bt), it);
                    const bool desc     = ((tid & k) == 0u);
                    if ((desc && o_better) || (!desc && !o_better)) {
                        s_vb[tid] = bo; s_id[tid] = io;
                        s_vb[ixj] = bt; s_id[ixj] = it;
                    }
                }
            }
            lds_barrier();
        }
    }

    // Exact FITQ 2.0 rescore of top-64 candidates across 32 waves (2 candidates/wave).
    const int8_t* a_row  = a_i8 + static_cast<uint64_t>(m) * K;
    const float*  sc_row = scale_blk_f32 + static_cast<uint64_t>(m) * num_blks;
    const float   ws_m   = wsuma_f32[m];
    [[maybe_unused]] Fitq2TileLaneMap<14> lmap14{};
    [[maybe_unused]] Fitq2RtLaneMap       lmap_rt{};
    if constexpr (kMode == Fq2Mode::PackedFq6) {
        lmap14 = make_fitq2_tile_lane_map<14>(lane);
    } else if constexpr (kMode == Fq2Mode::PackedRt) {
        lmap_rt = make_fitq2_rt_lane_map(sp, lane);
    }

    for (uint32_t c = wave; c < kHsTop16Rescore; c += 32u) {
        const uint32_t id = s_id[c];
        uint32_t       eb = kHsNanBits;
        if (id < V_search) {
            const float logit = fq2_exact_row_logit_wave<kMode>(
                a_row, sc_row, ws_m, w_payload, s_row_f32, id, K, b_a8, num_blks, nt_n,
                eff_unit, centre, sp, lmap14, lmap_rt, lane);
            eb = __float_as_uint(logit);
        }
        if (lane == 0u) {
            s_eb[c] = eb;
            s_ei[c] = id;
        }
    }
    lds_barrier();

    // Extract top-16 exact candidates (Wave 0, 2 elements/lane, 16 barrier-free wave argmax passes).
    if (wave == 0u) {
        uint32_t vbA = s_eb[lane],       idA = s_ei[lane];
        uint32_t vbB = s_eb[lane + 32u], idB = s_ei[lane + 32u];
        int32_t* oi  = out_ids + static_cast<uint64_t>(m) * 16u;
        float*   ov  = out_vals + static_cast<uint64_t>(m) * 16u;
        #pragma unroll
        for (uint32_t it = 0u; it < 16u; ++it) {
            const bool pickB = ink_argmax_better(__uint_as_float(vbB), idB, __uint_as_float(vbA), idA);
            uint32_t   bb    = pickB ? vbB : vbA;
            uint32_t   bi    = pickB ? idB : idA;
            hs_wave_argmax(bb, bi);
            bb = static_cast<uint32_t>(__shfl(static_cast<int>(bb), 0));
            bi = static_cast<uint32_t>(__shfl(static_cast<int>(bi), 0));
            if (lane == 0u) {
                oi[it] = (bi == kHsNoId) ? 0 : static_cast<int32_t>(bi);
                ov[it] = (bi == kHsNoId) ? -3.0e38f : __uint_as_float(bb);
            }
            if (bi != kHsNoId) {
                if (idA == bi) { vbA = kHsNanBits; idA = kHsNoId; }
                if (idB == bi) { vbB = kHsNanBits; idB = kHsNoId; }
            }
        }
    }
}

// ============================================================================
// 11. Host-Side Launch Dispatch Helpers
// ============================================================================

uint32_t hs2_screen_blocks(uint32_t V_search) noexcept {
    const uint32_t     ntiles = (V_search + 127u) / 128u;
    constexpr uint32_t kMax   = (kHsSeedCap < 496u) ? kHsSeedCap : 496u;
    if (ntiles <= kMax) {
        const uint32_t nb = avoid_2048_wave_stall((ntiles == 0u) ? 1u : ntiles, 1u, 256u);
        return (nb > kMax) ? kMax : nb;
    }
    const uint32_t passes = (ntiles + kMax - 1u) / kMax;
    uint32_t       nb     = (ntiles + passes - 1u) / passes;
    nb                    = avoid_2048_wave_stall(nb, 1u, 256u);
    return (nb > kMax) ? kMax : nb;
}

uint32_t hs2_group_bucket(uint32_t G) noexcept { return (G <= 32u) ? 1u : (G <= 64u) ? 2u : (G <= 128u) ? 4u : 8u; }

uint32_t hs2_pick_mt(uint32_t mc, uint32_t K) noexcept {
    if (mc == 1u) return 1u;
    return (K <= 4096u) ? 4u : 1u;
}

template <int MT, int NI>
void hs2_launch_screen_t(hipStream_t s, uint32_t nb, const Hs2ScreenArgs& a) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_screen<MT, NI>), dim3(nb), dim3(256), 0, s, a);
}

void hs2_launch_screen2_m1(hipStream_t s, uint32_t ni, uint32_t nb, const Hs2ScreenArgs& a) {
    if (ni <= 1u)      hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs2_screen_m1<1>), dim3(nb), dim3(256), 0, s, a);
    else if (ni == 2u) hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs2_screen_m1<2>), dim3(nb), dim3(256), 0, s, a);
    else if (ni == 4u) hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs2_screen_m1<4>), dim3(nb), dim3(256), 0, s, a);
    else               hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs2_screen_m1<8>), dim3(nb), dim3(256), 0, s, a);
}

void hs2_launch_screen(hipStream_t s, uint32_t mt, uint32_t ni, uint32_t nb, const Hs2ScreenArgs& a) {
    if (mt == 4u) {
        if (ni <= 1u)      hs2_launch_screen_t<4, 1>(s, nb, a);
        else if (ni == 2u) hs2_launch_screen_t<4, 2>(s, nb, a);
        else               hs2_launch_screen_t<4, 4>(s, nb, a);
    } else {
        if (ni <= 1u)      hs2_launch_screen_t<1, 1>(s, nb, a);
        else if (ni == 2u) hs2_launch_screen_t<1, 2>(s, nb, a);
        else if (ni == 4u) hs2_launch_screen_t<1, 4>(s, nb, a);
        else               hs2_launch_screen_t<1, 8>(s, nb, a);
    }
}

Fq2Mode resolve_fq2_mode(FitqStorageKind kind, Fitq2CodeType code) noexcept {
    if (kind == FitqStorageKind::Plain8) return Fq2Mode::Plain8;
    if (code == Fitq2CodeType::FQ6) return Fq2Mode::PackedFq6;
    return Fq2Mode::PackedRt;
}

template <Fq2Mode kMode>
void hs2_launch_eval_seeds_m(hipStream_t s, uint32_t gxe, uint32_t mc,
                             const int8_t* a_c, const float* sc_c, const float* ws_c,
                             const void* w_payload, const float* srow, HsWs ws,
                             uint32_t nb, uint32_t nbe, uint32_t V_search, uint32_t K,
                             uint32_t b_a8, uint32_t num_blks, uint32_t nt_n,
                             float eff_unit, float centre, Fitq2RtSpec sp) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_eval_seeds<kMode>), dim3(gxe, mc), dim3(256), 0, s,
                       a_c, sc_c, ws_c, w_payload, srow, ws, nb, nbe, V_search, K, b_a8, num_blks, nt_n,
                       eff_unit, centre, sp);
}

// Multi-block rescore grid: >= 64 blocks per row so even a single heavy row saturates all 64 CUs
// (`<= 72 <= kHsFbBlocks = 96`), stepping to 72 when `mc % 4 == 0` so `rc_blks * mc * 8` is always
// >= 256 waves clear of every `2048*k +- 64` dispatch stall window for all `mc` in `[1, 16]`.
constexpr uint32_t hs2_rescore_blocks(uint32_t mc) noexcept {
    return ((mc & 3u) == 0u) ? 72u : 64u;
}

template <Fq2Mode kMode>
void hs2_launch_rescore_m(hipStream_t s, uint32_t mc,
                          const int8_t* a_c, const float* sc_c, const float* ws_c,
                          const void* w_payload, const float* srow, HsWs ws,
                          int32_t* ids_c, uint32_t* vals_c, uint32_t K,
                          uint32_t b_a8, uint32_t num_blks, uint32_t nt_n,
                          float eff_unit, float centre, Fitq2RtSpec sp) {
    const uint32_t rc_blks = hs2_rescore_blocks(mc);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_rescore_p1<kMode>), dim3(rc_blks, mc), dim3(256), 0, s,
                       a_c, sc_c, ws_c, w_payload, srow, ws, K, b_a8, num_blks, nt_n,
                       eff_unit, centre, sp);
    hipLaunchKernelGGL(k_fitq2_hs_rescore_p2, dim3(mc), dim3(128), 0, s, ws, ids_c, vals_c, rc_blks);
}

template <Fq2Mode kMode>
void hs2_launch_fallback_p1_m(hipStream_t s, uint32_t fb_blks, uint32_t mc,
                              const int8_t* a_c, const float* sc_c, const float* ws_c,
                              const void* w_payload, const float* srow, HsWs ws,
                              uint32_t V_search, uint32_t Vp, uint32_t K,
                              uint32_t b_a8, uint32_t num_blks, uint32_t nt_n,
                              float eff_unit, float centre, Fitq2RtSpec sp, uint32_t use_thr) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_fallback_p1<kMode>), dim3(fb_blks, mc), dim3(256), 0, s,
                       a_c, sc_c, ws_c, w_payload, srow, ws, V_search, Vp, K, b_a8, num_blks, nt_n,
                       eff_unit, centre, sp, use_thr);
}

template <Fq2Mode kMode>
void hs2_launch_fallback_dedup_p1_m(hipStream_t s, uint32_t fb_blks, uint32_t mc,
                                    const int8_t* a_c, const float* sc_c, const float* ws_c,
                                    const void* w_payload, const float* srow, HsWs ws,
                                    uint32_t V_search, uint32_t Vp, uint32_t K,
                                    uint32_t b_a8, uint32_t num_blks, uint32_t nt_n,
                                    float eff_unit, float centre, Fitq2RtSpec sp, uint32_t use_thr) {
    constexpr uint32_t kNR = 4u;
    for (uint32_t r0 = 0u; r0 < mc; r0 += kNR) {
        const uint32_t r_sub = ((mc - r0) < kNR) ? (mc - r0) : kNR;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_fallback_dedup_p1<kMode, kNR>), dim3(fb_blks, 1u), dim3(256), 0, s,
                           a_c, sc_c, ws_c, w_payload, srow, ws, V_search, Vp, K, b_a8, num_blks, nt_n,
                           eff_unit, centre, sp, r_sub, r0, use_thr);
    }
}

template <Fq2Mode kMode>
void hs2_launch_top16_rescore_m(hipStream_t s, uint32_t M,
                                const int8_t* a_i8, const float* sc_f32, const float* ws_f32,
                                const void* w_payload, const float* srow, HsWs ws,
                                int32_t* out_ids, float* out_vals,
                                uint32_t V_search, uint32_t K,
                                uint32_t b_a8, uint32_t num_blks, uint32_t nt_n,
                                float eff_unit, float centre, Fitq2RtSpec sp, uint32_t num_cands) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_top16_rescore<kMode>), dim3(M), dim3(1024), 0, s,
                       a_i8, sc_f32, ws_f32, w_payload, srow, ws, out_ids, out_vals,
                       V_search, K, b_a8, num_blks, nt_n, eff_unit, centre, sp, num_cands);
}

} // namespace

// ============================================================================
// Public Host-Callable Launchers (`fitq2_head_screen.hpp`)
// ============================================================================

void launch_fitq2_hs_build(void* stream,
                           const void* w_payload,
                           const void* /*s_row_f32*/,
                           FitqStorageKind kind,
                           Fitq2CodeType code,
                           void* q4_out,
                           void* gscale_u8_out,
                           void* beta_f16_out,
                           void* q2_out,
                           void* beta2_f16_out,
                           uint32_t V,
                           uint32_t K) {
    if (V == 0u || K == 0u || (K & 31u) != 0u || K > kFitqPlain8HsMaxK ||
        w_payload == nullptr || q4_out == nullptr || gscale_u8_out == nullptr || beta_f16_out == nullptr) {
        return;
    }
    hipStream_t s        = static_cast<hipStream_t>(stream);
    const bool  build_q2 = (q2_out != nullptr && beta2_f16_out != nullptr);
    auto*       q4       = static_cast<uint8_t*>(q4_out);
    auto*       gs       = static_cast<uint16_t*>(gscale_u8_out);
    auto*       beta     = static_cast<uint16_t*>(beta_f16_out);
    auto*       q2       = static_cast<uint8_t*>(q2_out);
    auto*       beta2    = static_cast<uint16_t*>(beta2_f16_out);

    if (kind == FitqStorageKind::Plain8) {
        const uint32_t gx = avoid_2048_wave_stall((V + 7u) / 8u, 1u, 256u);
        if (build_q2) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_build_plain8<true>), dim3(gx), dim3(256), 0, s,
                               static_cast<const uint8_t*>(w_payload), q4, gs, beta, q2, beta2, V, K);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_build_plain8<false>), dim3(gx), dim3(256), 0, s,
                               static_cast<const uint8_t*>(w_payload), q4, gs, beta, q2, beta2, V, K);
        }
        return;
    }

    if (kind != FitqStorageKind::Packed) return;
    if (fitq2_code_spec(code) == nullptr || (V & 15u) != 0u) return;

    const Fitq2RtSpec sp     = make_fitq2_rt_spec(code);
    const uint32_t    nt_n   = V >> 4;
    const uint32_t    gx     = avoid_2048_wave_stall((nt_n + 7u) / 8u, 1u, 256u);
    const bool        is_fq6 = (code == Fitq2CodeType::FQ6);
    const auto*       st     = static_cast<const uint32_t*>(w_payload);

    if (is_fq6) {
        if (build_q2) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_build_packed<true, true>), dim3(gx), dim3(256), 0, s,
                               st, q4, gs, beta, q2, beta2, V, K, sp);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_build_packed<false, true>), dim3(gx), dim3(256), 0, s,
                               st, q4, gs, beta, q2, beta2, V, K, sp);
        }
    } else {
        if (build_q2) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_build_packed<true, false>), dim3(gx), dim3(256), 0, s,
                               st, q4, gs, beta, q2, beta2, V, K, sp);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_build_packed<false, false>), dim3(gx), dim3(256), 0, s,
                               st, q4, gs, beta, q2, beta2, V, K, sp);
        }
    }
}

void launch_fitq2_hs_pipeline(void* stream,
                              const void* a_i8,
                              const void* scale_blk_f32,
                              const void* wsuma_f32,
                              const void* w_payload,
                              const void* s_row_f32,
                              FitqStorageKind kind,
                              Fitq2CodeType code,
                              float unit,
                              uint32_t a8_block_size,
                              const void* q4_data,
                              const void* gscale_u8,
                              const void* beta_f16,
                              void* ws_dev,
                              void* out_ids_i32,
                              void* out_vals_f32,
                              uint32_t M,
                              uint32_t V_search,
                              uint32_t V_stride,
                              uint32_t K,
                              const void* q2_data,
                              const void* beta2_f16,
                              const FitqHsP2PSeed* p2p_seed) {
    if (V_search > V_stride) V_search = V_stride;
    if (M == 0u || V_search == 0u || V_stride == 0u || K == 0u || ws_dev == nullptr) return;

    const bool is_plain8 = (kind == FitqStorageKind::Plain8);
    if (!is_plain8 && (kind != FitqStorageKind::Packed || fitq2_code_spec(code) == nullptr || (V_stride & 15u) != 0u)) {
        return;
    }

    hipStream_t          s        = static_cast<hipStream_t>(stream);
    const uint32_t       b_a8     = fitq2_eff_a8_block(K, a8_block_size);
    if (b_a8 == 0u) return;
    const uint32_t       num_blks = K / b_a8;
    const uint32_t       nt_n     = V_stride >> 4;
    const float          eff_unit = is_plain8 ? 1.0f : unit;
    const float          centre   = is_plain8 ? 128.0f : fitq2_code_spec(code)->centre;
    const Fitq2RtSpec    sp       = is_plain8 ? Fitq2RtSpec{} : make_fitq2_rt_spec(code);
    const Fq2Mode        mode     = resolve_fq2_mode(kind, code);

    const bool shape_screen_ok = ((K & 31u) == 0u) && (K <= kFitqPlain8HsMaxK) &&
                                 (b_a8 >= 32u) && ((b_a8 & 31u) == 0u);
    const bool use_2bit        = (M == 1u) && shape_screen_ok &&
                                 q2_data != nullptr && gscale_u8 != nullptr && beta2_f16 != nullptr;
    const bool screen_ok       = shape_screen_ok && gscale_u8 != nullptr &&
                                 ((q4_data != nullptr && beta_f16 != nullptr) || use_2bit);

    const bool p2p_on = (p2p_seed != nullptr) && p2p_seed->valid() &&
                        (fitq_hs_p2p_seed_p30_active() || fitq_df_argmax_p31_scope_active());

    const uint32_t Vp   = static_cast<uint32_t>(hs_vpad(V_stride));
    const uint32_t G    = K >> 5;
    const uint32_t gpb  = (b_a8 >= 32u) ? (b_a8 >> 5) : 1u;
    const uint32_t nb   = hs2_screen_blocks(V_search);
    const uint32_t nbe  = (nb + 7u) / 8u;
    const uint32_t nvec = (V_search + 3u) >> 2;
    uint32_t       fx0  = (nvec + 255u) / 256u;
    fx0                 = (fx0 > kHsFilterBlkMax) ? kHsFilterBlkMax : fx0;
    fx0                 = (fx0 == 0u) ? 1u : fx0;

    const float* srow = static_cast<const float*>(s_row_f32);

    for (uint32_t m0 = 0u; m0 < M; m0 += kHsRows) {
        const uint32_t mc     = ((M - m0) < kHsRows) ? (M - m0) : kHsRows;
        const HsWs     ws     = hs_bind(ws_dev, V_stride, mc);
        const int8_t*  a_c    = static_cast<const int8_t*>(a_i8) + static_cast<uint64_t>(m0) * K;
        const float*   sc_c   = static_cast<const float*>(scale_blk_f32) + static_cast<uint64_t>(m0) * num_blks;
        const float*   ws_c   = static_cast<const float*>(wsuma_f32) + m0;
        int32_t*       ids_c  = static_cast<int32_t*>(out_ids_i32) + m0;
        uint32_t*      vals_c = static_cast<uint32_t*>(out_vals_f32) + m0;

        bool xchg = false;
        if (screen_ok) {
            hipLaunchKernelGGL(k_fitq2_hs_prep_a, dim3(mc), dim3(256), 0, s, a_c, sc_c, ws_c, ws, K, num_blks, gpb);

            const uint32_t ni = hs2_group_bucket(G);
            if (use_2bit && mc == 1u) {
                Hs2ScreenArgs a{};
                a.a_i8      = a_c;
                a.scale_blk = sc_c;
                a.q4        = static_cast<const uint8_t*>(q2_data);
                a.gs16      = static_cast<const uint16_t*>(gscale_u8);
                a.beta16    = static_cast<const uint16_t*>(beta2_f16);
                a.s_row     = srow;
                a.a_gsum    = ws.a_gsum;
                a.a_seg     = ws.a_seg;
                a.m_scal    = ws.m_scal;
                a.seed_ids  = ws.seed_ids;
                a.u_buf     = ws.u_buf;
                a.eff_unit  = eff_unit;
                a.centre    = centre;
                a.V = V_search; a.Vp = Vp; a.K = K; a.G = G; a.Mact = 1u; a.num_blks = num_blks; a.gpb = gpb;
                hs2_launch_screen2_m1(s, ni, nb, a);
            } else if (mc >= 4u && (K & 127u) == 0u && K <= 2048u) {
                bool v2_scr_ran = false;
                if (hs2_v2_screen_enabled()) {
                    const Fitq2HsV2ScreenWs sws{ws.a_gsum, ws.a_seg, ws.m_scal, ws.seed_ids, ws.u_buf};
                    v2_scr_ran = launch_fitq2_hs_v2_screen_wmma(
                        s, a_c, sc_c, q4_data, gscale_u8, beta_f16, srow, sws,
                        kind, code, unit, a8_block_size, mc, V_search, Vp, K, nb);
                }
                if (!v2_scr_ran) {
                    Hs2ScreenArgs a{};
                    a.a_i8      = a_c;
                    a.scale_blk = sc_c;
                    a.q4        = static_cast<const uint8_t*>(q4_data);
                    a.gs16      = static_cast<const uint16_t*>(gscale_u8);
                    a.beta16    = static_cast<const uint16_t*>(beta_f16);
                    a.s_row     = srow;
                    a.a_gsum    = ws.a_gsum;
                    a.a_seg     = ws.a_seg;
                    a.m_scal    = ws.m_scal;
                    a.seed_ids  = ws.seed_ids;
                    a.u_buf     = ws.u_buf;
                    a.eff_unit  = eff_unit;
                    a.centre    = centre;
                    a.V = V_search; a.Vp = Vp; a.K = K; a.G = G; a.Mact = mc; a.num_blks = num_blks; a.gpb = gpb;
                    if ((G & 7u) == 0u) {
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_screen_wmma<true, true>), dim3(nb), dim3(256), 0, s, a);
                    } else {
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_screen_wmma<true, false>), dim3(nb), dim3(256), 0, s, a);
                    }
                }
            } else {
                const uint32_t mt = hs2_pick_mt(mc, K);
                for (uint32_t ms = 0u; ms < mc; ms += mt) {
                    Hs2ScreenArgs a{};
                    a.a_i8      = a_c + static_cast<uint64_t>(ms) * K;
                    a.scale_blk = sc_c + static_cast<uint64_t>(ms) * num_blks;
                    a.q4        = static_cast<const uint8_t*>(q4_data);
                    a.gs16      = static_cast<const uint16_t*>(gscale_u8);
                    a.beta16    = static_cast<const uint16_t*>(beta_f16);
                    a.s_row     = srow;
                    a.a_gsum    = ws.a_gsum + static_cast<uint64_t>(ms) * kHsGMax;
                    a.a_seg     = ws.a_seg + static_cast<uint64_t>(ms) * 8u;
                    a.m_scal    = ws.m_scal + ms;
                    a.seed_ids  = ws.seed_ids + static_cast<uint64_t>(ms) * kHsSeedCap;
                    a.u_buf     = ws.u_buf + static_cast<uint64_t>(ms) * Vp;
                    a.eff_unit  = eff_unit;
                    a.centre    = centre;
                    a.V = V_search; a.Vp = Vp; a.K = K; a.G = G;
                    a.Mact     = ((mc - ms) < mt) ? (mc - ms) : mt;
                    a.num_blks = num_blks;
                    a.gpb      = gpb;
                    hs2_launch_screen(s, mt, ni, nb, a);
                }
            }

            const uint32_t gxe = avoid_2048_wave_stall(nbe, mc, 256u);
            if (mode == Fq2Mode::Plain8) {
                hs2_launch_eval_seeds_m<Fq2Mode::Plain8>(s, gxe, mc, a_c, sc_c, ws_c, w_payload, srow, ws,
                                                         nb, nbe, V_search, K, b_a8, num_blks, nt_n, eff_unit, centre, sp);
            } else if (mode == Fq2Mode::PackedFq6) {
                hs2_launch_eval_seeds_m<Fq2Mode::PackedFq6>(s, gxe, mc, a_c, sc_c, ws_c, w_payload, srow, ws,
                                                            nb, nbe, V_search, K, b_a8, num_blks, nt_n, eff_unit, centre, sp);
            } else {
                hs2_launch_eval_seeds_m<Fq2Mode::PackedRt>(s, gxe, mc, a_c, sc_c, ws_c, w_payload, srow, ws,
                                                           nb, nbe, V_search, K, b_a8, num_blks, nt_n, eff_unit, centre, sp);
            }

            xchg = p2p_on && (mc <= p2p_seed->max_rows);
            if (xchg) {
                Hs2P2PSeedArgs pa{};
                pa.need_fb        = ws.need_fb;
                pa.eval_bits      = ws.eval_bits;
                pa.eval_ids       = ws.eval_ids;
                pa.thr_bits       = ws.seed_bits + kHsThrWordOff;
                pa.local_seed_buf = p2p_seed->local_seed_buf;
                pa.peer_seed_buf  = p2p_seed->peer_seed_buf;
                pa.local_flag     = p2p_seed->local_flag;
                pa.peer_flag      = p2p_seed->peer_flag;
                pa.seq_dev        = p2p_seed->seq_dev;
                pa.spin_limit     = p2p_seed->spin_limit;
                pa.max_rows       = p2p_seed->max_rows;
                pa.mc             = mc;
                pa.nbe            = nbe;
                hipLaunchKernelGGL(k_fitq2_hs_p2p_seed_max, dim3(1), dim3(32), 0, s, pa);
            }

            const uint32_t fx = avoid_2048_wave_stall(fx0, mc, 256u);
            hipLaunchKernelGGL(k_fitq2_hs_filter, dim3(fx, mc), dim3(256), 0, s,
                               ws, V_search, Vp, nbe, xchg ? 1u : 0u);

            if (mode == Fq2Mode::Plain8) {
                hs2_launch_rescore_m<Fq2Mode::Plain8>(s, mc, a_c, sc_c, ws_c, w_payload, srow, ws,
                                                      ids_c, vals_c, K, b_a8, num_blks, nt_n, eff_unit, centre, sp);
            } else if (mode == Fq2Mode::PackedFq6) {
                hs2_launch_rescore_m<Fq2Mode::PackedFq6>(s, mc, a_c, sc_c, ws_c, w_payload, srow, ws,
                                                         ids_c, vals_c, K, b_a8, num_blks, nt_n, eff_unit, centre, sp);
            } else {
                hs2_launch_rescore_m<Fq2Mode::PackedRt>(s, mc, a_c, sc_c, ws_c, w_payload, srow, ws,
                                                        ids_c, vals_c, K, b_a8, num_blks, nt_n, eff_unit, centre, sp);
            }
        } else {
            hipLaunchKernelGGL(k_fitq2_hs_force_fallback, dim3(1), dim3(32), 0, s, ws, mc);
        }

        const uint32_t fb_use_thr = xchg ? 1u : 0u;
        bool           v2_fb_ran  = false;
        if (mc >= 2u && hs2_v2_fb_enabled()) {
            const Fitq2HsV2FallbackWs fws{ws.u_buf, ws.need_fb, ws.late_fb, ws.seed_bits, ws.fb_bits, ws.fb_uid};
            v2_fb_ran = launch_fitq2_hs_v2_fallback_p1(
                s, a_c, sc_c, ws_c, w_payload, srow, kind, code, unit, a8_block_size,
                fws, mc, V_search, V_stride, K, Vp, fb_use_thr);
        }
        if (v2_fb_ran) {
            const uint32_t fb_blks = fitq2_hs_v2_fallback_blocks(mc);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_fallback_p2<true>), dim3(mc), dim3(128), 0, s,
                               ws, ids_c, vals_c, fb_blks);
        } else {
            const uint32_t fb_blks = kHsFbGridBlocks; // 128 * 1 * 8 = 1024 waves (< 1984), exact 2 WGs/CU on 64 CUs
            if (mc >= 2u) {
                if (mode == Fq2Mode::Plain8) {
                    hs2_launch_fallback_dedup_p1_m<Fq2Mode::Plain8>(
                        s, fb_blks, mc, a_c, sc_c, ws_c, w_payload, srow, ws,
                        V_search, Vp, K, b_a8, num_blks, nt_n, eff_unit, centre, sp, fb_use_thr);
                } else if (mode == Fq2Mode::PackedFq6) {
                    hs2_launch_fallback_dedup_p1_m<Fq2Mode::PackedFq6>(
                        s, fb_blks, mc, a_c, sc_c, ws_c, w_payload, srow, ws,
                        V_search, Vp, K, b_a8, num_blks, nt_n, eff_unit, centre, sp, fb_use_thr);
                } else {
                    hs2_launch_fallback_dedup_p1_m<Fq2Mode::PackedRt>(
                        s, fb_blks, mc, a_c, sc_c, ws_c, w_payload, srow, ws,
                        V_search, Vp, K, b_a8, num_blks, nt_n, eff_unit, centre, sp, fb_use_thr);
                }
            } else {
                if (mode == Fq2Mode::Plain8) {
                    hs2_launch_fallback_p1_m<Fq2Mode::Plain8>(
                        s, fb_blks, mc, a_c, sc_c, ws_c, w_payload, srow, ws,
                        V_search, Vp, K, b_a8, num_blks, nt_n, eff_unit, centre, sp, fb_use_thr);
                } else if (mode == Fq2Mode::PackedFq6) {
                    hs2_launch_fallback_p1_m<Fq2Mode::PackedFq6>(
                        s, fb_blks, mc, a_c, sc_c, ws_c, w_payload, srow, ws,
                        V_search, Vp, K, b_a8, num_blks, nt_n, eff_unit, centre, sp, fb_use_thr);
                } else {
                    hs2_launch_fallback_p1_m<Fq2Mode::PackedRt>(
                        s, fb_blks, mc, a_c, sc_c, ws_c, w_payload, srow, ws,
                        V_search, Vp, K, b_a8, num_blks, nt_n, eff_unit, centre, sp, fb_use_thr);
                }
            }
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_fallback_p2<false>), dim3(mc), dim3(128), 0, s,
                               ws, ids_c, vals_c, fb_blks);
        }
    }
}

void launch_fitq2_hs_top16_wmma(void* stream,
                                const void* a_i8,
                                const void* scale_blk_f32,
                                const void* wsuma_f32,
                                const void* w_payload,
                                const void* s_row_f32,
                                FitqStorageKind kind,
                                Fitq2CodeType code,
                                float unit,
                                uint32_t a8_block_size,
                                const void* q4_data,
                                const void* gscale_u8,
                                void* ws_dev,
                                void* out_ids_i32,
                                void* out_vals_f32,
                                uint32_t M,
                                uint32_t V_search,
                                uint32_t V_stride,
                                uint32_t K) {
    if (V_search > V_stride) V_search = V_stride;
    if (!fitq_plain8_hs_top16_supported(M, V_search, K) || q4_data == nullptr || gscale_u8 == nullptr ||
        ws_dev == nullptr || w_payload == nullptr || s_row_f32 == nullptr) {
        return;
    }

    const bool is_plain8 = (kind == FitqStorageKind::Plain8);
    if (!is_plain8 && (kind != FitqStorageKind::Packed || fitq2_code_spec(code) == nullptr || (V_stride & 15u) != 0u)) {
        return;
    }

    const uint32_t b_a8 = fitq2_eff_a8_block(K, a8_block_size);
    if (b_a8 < 32u || (b_a8 & 31u) != 0u) return;

    hipStream_t       s        = static_cast<hipStream_t>(stream);
    const HsWs        ws       = hs_bind(ws_dev, V_stride, M);
    const uint32_t    Vp       = static_cast<uint32_t>(hs_vpad(V_stride));
    const uint32_t    G        = K >> 5;
    const uint32_t    num_blks = K / b_a8;
    const uint32_t    gpb      = b_a8 >> 5;
    const uint32_t    nt_n     = V_stride >> 4;
    const uint32_t    nb       = hs2_screen_blocks(V_search);
    const float       eff_unit = is_plain8 ? 1.0f : unit;
    const float       centre   = is_plain8 ? 128.0f : fitq2_code_spec(code)->centre;
    const Fitq2RtSpec sp       = is_plain8 ? Fitq2RtSpec{} : make_fitq2_rt_spec(code);
    const Fq2Mode     mode     = resolve_fq2_mode(kind, code);

    const auto* ai  = static_cast<const int8_t*>(a_i8);
    const auto* sc  = static_cast<const float*>(scale_blk_f32);
    const auto* wsm = static_cast<const float*>(wsuma_f32);
    const auto* srw = static_cast<const float*>(s_row_f32);

    hipLaunchKernelGGL(k_fitq2_hs_prep_a, dim3(M), dim3(256), 0, s, ai, sc, wsm, ws, K, num_blks, gpb);

    Hs2ScreenArgs a{};
    a.a_i8      = ai;
    a.scale_blk = sc;
    a.q4        = static_cast<const uint8_t*>(q4_data);
    a.gs16      = static_cast<const uint16_t*>(gscale_u8);
    a.beta16    = nullptr;
    a.s_row     = srw;
    a.a_gsum    = ws.a_gsum;
    a.a_seg     = ws.a_seg;
    a.m_scal    = ws.m_scal;
    a.seed_ids  = nullptr;
    a.u_buf     = ws.u_buf;
    a.eff_unit  = eff_unit;
    a.centre    = centre;
    a.V = V_search; a.Vp = Vp; a.K = K; a.G = G; a.Mact = M; a.num_blks = num_blks; a.gpb = gpb;

    if ((G & 7u) == 0u) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_screen_wmma<false, true>), dim3(nb), dim3(256), 0, s, a);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq2_hs_screen_wmma<false, false>), dim3(nb), dim3(256), 0, s, a);
    }
    hipLaunchKernelGGL(k_fitq2_hs_top16_pick, dim3(kHsTop16Blks, M), dim3(256), 0, s, ws, V_search, Vp);

    const uint32_t num_cands = kHsTop16Blks * kHsTop16PerBlk;
    auto*          oid       = static_cast<int32_t*>(out_ids_i32);
    auto*          ovl       = static_cast<float*>(out_vals_f32);
    if (mode == Fq2Mode::Plain8) {
        hs2_launch_top16_rescore_m<Fq2Mode::Plain8>(s, M, ai, sc, wsm, w_payload, srw, ws, oid, ovl,
                                                    V_search, K, b_a8, num_blks, nt_n, eff_unit, centre, sp, num_cands);
    } else if (mode == Fq2Mode::PackedFq6) {
        hs2_launch_top16_rescore_m<Fq2Mode::PackedFq6>(s, M, ai, sc, wsm, w_payload, srw, ws, oid, ovl,
                                                       V_search, K, b_a8, num_blks, nt_n, eff_unit, centre, sp, num_cands);
    } else {
        hs2_launch_top16_rescore_m<Fq2Mode::PackedRt>(s, M, ai, sc, wsm, w_payload, srw, ws, oid, ovl,
                                                      V_search, K, b_a8, num_blks, nt_n, eff_unit, centre, sp, num_cands);
    }
}

} // namespace magneto::kernels
