// kernels/fitq_head_screen.hip — IEEE-strict `gfx1201` (RDNA 4, wave32) FITQ Plain8 HeadScreen v2
// (2-pass top-1-seeded streaming exact screen) + fused exact Plain8 coalesced argmax.
//
// Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`) by `cmake/HipR9700.cmake` (the file name matches
// neither `attn_prefill` nor `*_wmma*`); the bound below does NOT rely on contraction being off (every constant
// carries >= 2x slack), so it also holds if a future flag change enables FMA.
//
// ---------------------------------------------------------------------------------------------------------------
// Exact reference (`k_fitq_plain8_coalesced<true>`, M == 1/M > 1 identical):
//     tot      = sum_k int32(a_k) * int32(p_k)               (a signed int8, p unsigned uint8, exact int32)
//     tok_s    = (amax / 127.0f) * (1.0f / 256.0f)
//     centered = 256.0f * float(tot) - float(128 * 256) * float(suma)
//     logit    = centered * tok_s * sr                        (left to right, `sr` = FP16 row scale)
// ---------------------------------------------------------------------------------------------------------------
// Upper bound proof (all quantities are for one token row `a` and one vocabulary row `p`, `scale_a = amax/127`):
//   T       := tot - 128*suma = sum_k a_k (p_k - 128)  (exact integer)
//   p_hat_k := lo_g + q_k * span_g / 15                (4-bit asymmetric quantization of the group, real arithmetic)
//   e_k     := p_k - p_hat_k,  beta_s >= ||e_seg(s)||_2, an_s >= ||a_seg(s)||_2 (both rounded UP)
//   |sum_k a_k e_k| <= sum_s an_s * beta_s                                     (Cauchy-Schwarz per segment)
//   D_real  := sum_g (lo_g * gsum_g + span_g/15 * sdot_g) - 128*suma = sum_k a_k (p_hat_k - 128)   =>  T = D_real + E
//   FP32 evaluation of D (sdot4 per group is an exact int32; <= G+8 float roundings in ANY summation order, Higham):
//       |D_f - D_real| <= (G+8) * 2^-23 * sum_g(|lo_g||gsum_g| + span_g/15 |sdot_g|) <= (G+8) * 2^-23 * 255 * L1
//       (|gsum_g| <= L1_g, |sdot_g| <= 15 L1_g, lo_g + span_g = hi_g <= 255; L1 = sum |a_k| exact)
//   Exact-path FP32 error (centered = 256 T + e_c):  |e_c| <= 256 u (|tot| + |T|)(1+u) + 256 u |T|,  u = 2^-24,
//       |tot| <= 255 L1, |T| <= |tot| + 128|suma|, plus 2 final roundings  =>
//       |logit - scale_a * sr * T| <= scale_a |sr| * 2^-23 * (510 L1 + 193 |suma|)
//   Hence with slop = 2^-23 ((G+8) 255 L1 + 1100 L1 + 400 |suma|) + 2^-21 |D_f|   (>= 2x of every term above):
//       u_r = c*D_f + |c| * ((sum_s an_s*beta_s + slop) * (1 + 4e-5)) + 1e-20  >=  logit_r,    c = fl(scale_a * sr)
//   (the |D_f| 2^-21 term covers the subtraction, `c*D`, the sum and the margin multiply; 4e-5 covers the rounding
//   of `an*beta` products/sums, `fl(c)` vs `scale_a*sr`, and the final add; 1e-20 covers subnormal underflow.)
//   Rows with non-finite `u_r` get `u_r = +inf` (never pruned). `amax` must be in (0, 1e20] (so no exact
//   intermediate overflows and `scale_a >= 0`), otherwise the row takes the exact fallback.
//   Pruning rule: row r is dropped iff `u_r < seed_best_val` (seed_best_val = EXACT value of a real row), so every
//   dropped row has `logit_r <= u_r < seed_best_val <= max` and can neither win nor tie. NaN/inf/ties are all KEPT.

#include "fitq_device.cuh"
#include "fitq_head_screen.hpp"
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <unordered_set>

namespace magneto::kernels {

using namespace fitq_dev;

namespace {

constexpr uint32_t kHsRows        = kFitqPlain8HsMaxRows; // 16 token rows per chunk
constexpr uint32_t kHsGMax        = kFitqPlain8HsMaxK / 32u; // 256 groups
constexpr uint32_t kHsSeedCap     = 512u;  // per-row block seeds (screen grid <= ~497 blocks)
constexpr uint32_t kHsEvalCap     = 64u;   // eval blocks per row (8 seeds each)
constexpr uint32_t kHsCandCap     = 4096u; // pass-2 candidate capacity per row
constexpr uint32_t kHsFbBlocks    = 96u;
constexpr uint32_t kHsScreenBlkMax = 480u; // 480 * 8 = 3840 waves (never in 2048*k +- 64)
constexpr uint32_t kHsFilterBlkMax = 60u;  // 60 * 8 * mc = 480*mc waves, mc in [1, 16]: never in 2048*k +- 64
constexpr uint32_t kArgmaxBlocks  = 192u;  // 192 * 8 = 1536 waves
constexpr uint32_t kHsNanBits     = 0x7FC00000u;
constexpr uint32_t kHsNoId        = 0xFFFFFFFFu;
constexpr uint32_t kHsTop16Blks   = 15u;  // 15 * 16 * 8 = 1920 waves (< 2048 - 64 stall window for all M <= 16)
constexpr uint32_t kHsTop16PerBlk = 16u;  // 15 * 16 = 240 candidates per row
constexpr uint32_t kHsTop16Rescore = 64u; // exact Plain8 rescore depth before selecting top-16
constexpr float    kHsInv15       = 1.0f / 15.0f;
constexpr float    kHsInv3        = 1.0f / 3.0f;
constexpr float    kHsAmaxMax     = 1.0e20f;

// ---------------------------------------------------------------------------------------------------------------
// Workspace
// ---------------------------------------------------------------------------------------------------------------
struct HsWs {
    float*    a_gsum;     // [16][256] exact group sums of a
    float*    a_seg;      // [16][8]   segment L2 norms of a (rounded up)
    float*    m_scal;     // [3][16]   scale_a, float(suma), slop_a
    uint32_t* seed_ids;   // [16][512] per screen block best approximate row
    uint32_t* eval_bits;  // [16][64]  exact value bits of the best seed per eval block
    uint32_t* eval_ids;   // [16][64]
    uint32_t* seed_bits;  // [16]      merged exact seed best value bits
    uint32_t* seed_uid;   // [16]
    uint32_t* cand_cnt;   // [16]
    uint32_t* need_fb;    // [16]      pre-filter fallback flag (written by eval / force_fallback ONLY)
    uint32_t* late_fb;    // [16]      filter-time fallback flag (written by filter ONLY)
    uint32_t* cand_ids;   // [16][4096]
    uint32_t* fb_bits;    // [16][96]
    uint32_t* fb_uid;     // [16][96]
    float*    u_buf;      // [rows][Vp] per-vocab-row upper bounds
};

struct HsLayout {
    uint64_t a_gsum, a_seg, m_scal, seed_ids, eval_bits, eval_ids, seed_bits, seed_uid, cand_cnt, need_fb, late_fb,
        cand_ids, fb_bits, fb_uid, u_buf, total;
};

constexpr uint64_t hs_align256(uint64_t x) noexcept { return (x + 255ULL) & ~255ULL; }
constexpr uint64_t hs_vpad(uint32_t V) noexcept { return (static_cast<uint64_t>(V) + 3ULL) & ~3ULL; }

HsLayout hs_layout(uint32_t V, uint32_t rows) noexcept {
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
    L.u_buf     = take(uint64_t(rows) * hs_vpad(V) * 4ULL);
    L.total     = off;
    return L;
}

HsWs hs_bind(void* base, uint32_t V, uint32_t rows) noexcept {
    const HsLayout L = hs_layout(V, rows);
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

struct alignas(256) HsArgmaxWorkspace {
    uint32_t blk_bits[kArgmaxBlocks];
    uint32_t blk_uid[kArgmaxBlocks];
};

// ---------------------------------------------------------------------------------------------------------------
// Shared device helpers
// ---------------------------------------------------------------------------------------------------------------

// Wave-local LDS fence (every LDS region touched by exactly one wave): orders LDS writes before other-lane reads.
__device__ __forceinline__ void hs_wave_lds_fence() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
}

__device__ __forceinline__ bool hs_amax_ok(float amax) {
    return (amax > 0.0f) && (amax <= kHsAmaxMax);
}

// BIT-IDENTICAL to `k_fitq_plain8_coalesced<true>`: `tok_s` and the left-to-right `centered * tok_s * sr`.
__device__ __forceinline__ float hs_exact_tok_s(float amax) {
    return (amax / 127.0f) * (1.0f / 256.0f);
}

__device__ __forceinline__ float hs_exact_logit(int32_t tot, int32_t suma, float tok_s, float sr) {
    const float centered = 256.0f * static_cast<float>(tot) - static_cast<float>(128 * 256) * static_cast<float>(suma);
    return centered * tok_s * sr;
}

__device__ __forceinline__ int32_t hs_dot16(int32_t acc, const uint4& a, const uint4& w) {
    acc = fitq_sudot4(a.x, w.x, acc);
    acc = fitq_sudot4(a.y, w.y, acc);
    acc = fitq_sudot4(a.z, w.z, acc);
    acc = fitq_sudot4(a.w, w.w, acc);
    return acc;
}

// Exact wave32 Plain8 int32 dot of one weight row (`k16` uint4 chunks) with the token row; 4x/2x/1x unrolled.
// Wrapping int32 sums are associative => bit-identical to `k_fitq_plain8_coalesced<true>` (`M == 1`). Wave-uniform.
__device__ __forceinline__ int32_t hs_p8_dot_wave(const uint4* __restrict__ w_row,
                                                  const uint4* __restrict__ a_row,
                                                  uint32_t k16,
                                                  uint32_t lane) {
    int32_t acc0 = 0, acc1 = 0;
    uint32_t i = lane;
    for (; i + 96u < k16; i += 128u) {
        const uint4 w0 = w_row[i];
        const uint4 w1 = w_row[i + 32u];
        const uint4 w2 = w_row[i + 64u];
        const uint4 w3 = w_row[i + 96u];
        const uint4 a0 = a_row[i];
        const uint4 a1 = a_row[i + 32u];
        const uint4 a2 = a_row[i + 64u];
        const uint4 a3 = a_row[i + 96u];
        acc0 = hs_dot16(acc0, a0, w0);
        acc1 = hs_dot16(acc1, a1, w1);
        acc0 = hs_dot16(acc0, a2, w2);
        acc1 = hs_dot16(acc1, a3, w3);
    }
    for (; i + 32u < k16; i += 64u) {
        const uint4 w0 = w_row[i];
        const uint4 w1 = w_row[i + 32u];
        const uint4 a0 = a_row[i];
        const uint4 a1 = a_row[i + 32u];
        acc0 = hs_dot16(acc0, a0, w0);
        acc1 = hs_dot16(acc1, a1, w1);
    }
    if (i < k16) {
        const uint4 w0 = w_row[i];
        const uint4 a0 = a_row[i];
        acc0 = hs_dot16(acc0, a0, w0);
    }
    int32_t tot = acc0 + acc1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor(tot, off);
    return tot;
}

__device__ __forceinline__ void hs_argmax_merge(uint32_t& bits, uint32_t& uid, uint32_t ob, uint32_t ou) {
    if (ink_argmax_better(__uint_as_float(ob), ou, __uint_as_float(bits), uid)) {
        bits = ob;
        uid  = ou;
    }
}

// Wave32 `ink_argmax_better` reduction; the result is only guaranteed on lane 0.
__device__ __forceinline__ void hs_wave_argmax(uint32_t& bits, uint32_t& uid) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t ob = __shfl_xor(bits, off);
        const uint32_t ou = __shfl_xor(uid, off);
        hs_argmax_merge(bits, uid, ob, ou);
    }
}

// Block-wide (8 waves) exact Plain8 logit argmax over rows `r = blockIdx.x*8 + wave + k*nblk*8` (`r < V`).
// Result is valid in every thread. Exact `k_fitq_plain8_coalesced<true>` float formula, lowest-id tie-break.
__device__ __forceinline__ void hs_exact_block_argmax(const int8_t* __restrict__ a_row_i8,
                                                      float amax_m,
                                                      int32_t suma_m,
                                                      const uint8_t* __restrict__ p8_u8,
                                                      const uint16_t* __restrict__ s_row_f16,
                                                      uint32_t V,
                                                      uint32_t K,
                                                      uint32_t nblk,
                                                      uint32_t& best_bits,
                                                      uint32_t& best_uid) {
    __shared__ uint32_t s_b[8];
    __shared__ uint32_t s_i[8];
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k16  = K >> 4;
    const uint4* a_row  = reinterpret_cast<const uint4*>(a_row_i8);
    const float tok_s   = hs_exact_tok_s(amax_m);

    uint32_t bb = kHsNanBits;
    uint32_t bi = kHsNoId;
    for (uint32_t base = blockIdx.x * 8u; base < V; base += nblk * 8u) {
        const uint32_t r = base + wave;
        if (r < V) {
            const uint4* w_row = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r) * K);
            const int32_t tot = hs_p8_dot_wave(w_row, a_row, k16, lane);
            const float sr = __half2float(__ushort_as_half(s_row_f16[r]));
            hs_argmax_merge(bb, bi, __float_as_uint(hs_exact_logit(tot, suma_m, tok_s, sr)), r);
        }
    }
    if (lane == 0u) {
        s_b[wave] = bb;
        s_i[wave] = bi;
    }
    lds_barrier();
    best_bits = s_b[0];
    best_uid  = s_i[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_uid, s_b[w], s_i[w]);
    lds_barrier();
}

// [P17-W1] Pruned twin of `hs_exact_block_argmax` for the device-side fallback of the screen pipeline. `u_row` is the
// row's per-vocab upper-bound buffer `u_r >= exact_logit_r` written by the screen, `seed_val` the EXACT logit of a real
// vocabulary row (the merged seed). A row with `u_r < seed_val` has `logit_r <= u_r < seed_val <= max`, so it can neither
// win nor tie: it is skipped without reading its Plain8 row (the very predicate of `k_fitq_plain8_hs_filter`, so the
// proof in the file header carries over). `seed_val == NaN` (invalid amax / invalid seed / no screen) makes
// `!(u < seed_val)` true for EVERY row => identical to the unpruned full-vocabulary scan. The result is bit-identical to
// `hs_exact_block_argmax` (same exact formula, lowest-id tie-break, NaN never wins).
// Row mapping: wave `w = blockIdx.x * 8 + wave` owns 32-row chunks `base = (w + k * nblk * 8) * 32`; lane `l` tests row
// `base + l` (one coalesced 128 B `u` load per chunk), the survivors are then dotted one wave-uniform row at a time.
// Result is valid in every thread.
__device__ __forceinline__ void hs_pruned_block_argmax(const int8_t* __restrict__ a_row_i8,
                                                       float amax_m,
                                                       int32_t suma_m,
                                                       const uint8_t* __restrict__ p8_u8,
                                                       const uint16_t* __restrict__ s_row_f16,
                                                       const float* __restrict__ u_row,
                                                       float seed_val,
                                                       uint32_t V,
                                                       uint32_t K,
                                                       uint32_t nblk,
                                                       uint32_t& best_bits,
                                                       uint32_t& best_uid) {
    __shared__ uint32_t s_b[8];
    __shared__ uint32_t s_i[8];
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k16  = K >> 4;
    const uint4* a_row  = reinterpret_cast<const uint4*>(a_row_i8);
    const float tok_s   = hs_exact_tok_s(amax_m);

    uint32_t bb = kHsNanBits;
    uint32_t bi = kHsNoId;
    const uint32_t chunk_stride = nblk * 8u * 32u;
    for (uint32_t base = (blockIdx.x * 8u + wave) * 32u; base < V; base += chunk_stride) { // wave-uniform
        const uint32_t r0   = base + lane;
        const bool     keep = (r0 < V) && !(u_row[r0] < seed_val);
        uint32_t       mask = static_cast<uint32_t>(__ballot(keep ? 1 : 0));
        while (mask != 0u) { // wave-uniform
            const uint32_t r = base + static_cast<uint32_t>(__builtin_ctz(mask));
            mask &= mask - 1u;
            const uint4* w_row = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r) * K);
            const int32_t tot = hs_p8_dot_wave(w_row, a_row, k16, lane);
            const float sr = __half2float(__ushort_as_half(s_row_f16[r]));
            hs_argmax_merge(bb, bi, __float_as_uint(hs_exact_logit(tot, suma_m, tok_s, sr)), r);
        }
    }
    if (lane == 0u) {
        s_b[wave] = bb;
        s_i[wave] = bi;
    }
    lds_barrier();
    best_bits = s_b[0];
    best_uid  = s_i[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_uid, s_b[w], s_i[w]);
    lds_barrier();
}

// Exact FP32 -> FP16 conversion rounded toward +inf (`x >= 0`, not NaN); +inf FP16 on overflow.
__device__ __forceinline__ uint16_t hs_f32_to_f16_up(float x) {
    uint16_t h = __half_as_ushort(__float2half_rn(x));
    if (h < 0x7C00u && __half2float(__ushort_as_half(h)) < x) ++h;
    return h;
}

// Dot of one 32-weight group of 4-bit codes (interleaved nibbles) with its 32 int8 activations.
// Word t of `w` holds elements 8t..8t+7 as bytes b = [q(8t+b) | q(8t+4+b) << 4]; so `w & 0x0F0F0F0F` = elements
// 8t..8t+3 (pairs with a word 2t) and `(w >> 4) & 0x0F0F0F0F` = elements 8t+4..8t+7 (pairs with a word 2t+1).
// `fitq_sudot4`: activations signed, codes unsigned (0..15) -> exact int32.
__device__ __forceinline__ int32_t hs_group_sdot(const uint4& w, const uint32_t (&a)[8]) {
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

// ---------------------------------------------------------------------------------------------------------------
// Table build: 1 wave32 per vocab row; lane l owns groups g = l + 32 i. Per group: `lo = min`, `hi = max` (u8),
// 4-bit codes q = round((p - lo) * 15 / span), nibbles interleaved per 8 weights, integer-exact error
// e_k = 15 (p_k - lo) - q_k span (so p_k - p_hat_k = e_k / 15) accumulated per segment; beta = sqrt(sum e^2)/15
// inflated by (1 + 1e-4) and rounded UP to FP16.
// Segments: 8 when `K % 256 == 0` (K/256 groups each), else 1 (the whole row in slot 0, slots 1..7 are 0).
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_build(const uint8_t* __restrict__ p8_u8,
                            uint8_t* __restrict__ q4_out,
                            uint16_t* __restrict__ gscale_out,
                            uint16_t* __restrict__ beta_out,
                            uint32_t V,
                            uint32_t K) {
    __shared__ uint32_t s_e2[8][kHsGMax];
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 8u + wave;
    if (r >= V) return; // wave-private LDS only (no block barriers)

    const uint32_t G    = K >> 5;
    const uint32_t segs = ((K & 255u) == 0u) ? 8u : 1u;
    const uint32_t SG   = G / segs;
    const uint4* w_row  = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r) * K);
    uint4* q4_row       = reinterpret_cast<uint4*>(q4_out + static_cast<uint64_t>(r) * (K >> 1));
    uint16_t* gs_row    = gscale_out + static_cast<uint64_t>(r) * G;

    for (uint32_t g = lane; g < G; g += 32u) {
        const uint4 v0 = w_row[2u * g];
        const uint4 v1 = w_row[2u * g + 1u];
        const uint32_t wd[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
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
        const float    inv  = (span != 0u) ? (15.0f / static_cast<float>(span)) : 0.0f;
        uint32_t pk[4] = {0u, 0u, 0u, 0u};
        uint32_t e2    = 0u;
        #pragma unroll
        for (uint32_t t = 0u; t < 4u; ++t) {
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                uint32_t qv[2];
                #pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t p = (wd[2u * t + h] >> (8u * b)) & 0xFFu; // element 8t + 4h + b
                    const int32_t  d = static_cast<int32_t>(p) - static_cast<int32_t>(lo);
                    int32_t q = static_cast<int32_t>(rintf(static_cast<float>(d) * inv));
                    q = (q > 15) ? 15 : q;
                    q = (q < 0) ? 0 : q;
                    const int32_t e = 15 * d - q * static_cast<int32_t>(span);
                    e2 += static_cast<uint32_t>(e * e);
                    qv[h] = static_cast<uint32_t>(q);
                }
                pk[t] |= (qv[0] | (qv[1] << 4)) << (8u * b);
            }
        }
        q4_row[g] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        gs_row[g] = static_cast<uint16_t>(lo | (span << 8));
        s_e2[wave][g] = e2;
    }
    hs_wave_lds_fence();
    if (lane < 8u) {
        uint16_t h = 0u;
        if (lane < segs) {
            unsigned long long tot = 0ULL;
            for (uint32_t k = 0u; k < SG; ++k) tot += s_e2[wave][lane * SG + k];
            // sqrt/15 relative error <= 3e-7 << the 1e-4 inflation => beta >= ||p - p_hat||_2 rigorously.
            const float bf = (sqrtf(static_cast<float>(tot)) / 15.0f) * (1.0f + 1.0e-4f);
            h = hs_f32_to_f16_up(bf);
        }
        beta_out[static_cast<uint64_t>(r) * 8u + lane] = h;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Stage 0: per token row: group sums, segment L2 norms (rounded up), L1, scale and FP32 rounding slop.
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_prep_a(const int8_t* __restrict__ a_i8,
                             const float* __restrict__ amax_f32,
                             const int32_t* __restrict__ sum_a_i32,
                             HsWs ws,
                             uint32_t K) {
    __shared__ int32_t s_sq[kHsGMax];
    __shared__ int32_t s_wsq[8];
    __shared__ int32_t s_wl1[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t G    = K >> 5;

    int32_t sq = 0, l1 = 0;
    if (tid < G) {
        const uint4* a16 = reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(m) * K);
        const uint4 v0 = a16[2u * tid];
        const uint4 v1 = a16[2u * tid + 1u];
        const uint32_t sw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        int32_t gs = 0;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                const int32_t x = static_cast<int8_t>((sw[j] >> (8u * b)) & 0xFFu);
                gs += x;
                sq += x * x;
                l1 += (x < 0) ? -x : x;
            }
        }
        ws.a_gsum[m * kHsGMax + tid] = static_cast<float>(gs); // |gs| <= 4096: exact
    }
    s_sq[tid] = sq; // 0 for tid >= G
    int32_t wsq = sq, wl1 = l1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wsq += __shfl_xor(wsq, off);
        wl1 += __shfl_xor(wl1, off);
    }
    if (lane == 0u) {
        s_wsq[wave] = wsq;
        s_wl1[wave] = wl1;
    }
    lds_barrier();

    if (tid < 8u) {
        const uint32_t segs = ((K & 255u) == 0u) ? 8u : 1u;
        float norm = 0.0f;
        if (tid < segs) {
            const uint32_t SG = G / segs;
            int32_t tot = 0;
            for (uint32_t k = 0u; k < SG; ++k) tot += s_sq[tid * SG + k];
            norm = sqrtf(static_cast<float>(tot)) * 1.00001f; // exact int sum, sqrt <= 1 ulp, +1e-5 relative: rounded UP
        }
        ws.a_seg[m * 8u + tid] = norm;
    }
    if (tid == 8u) {
        int32_t l1_tot = 0;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) l1_tot += s_wl1[w];
        const float amax_m = amax_f32[m];
        const float sumaf  = static_cast<float>(sum_a_i32[m]); // |suma| <= 8192 * 128: exact
        // slop = 2^-23 * ((G + 8) * 255 * L1 + 1100 * L1 + 400 * |suma|)   (see header proof)
        const float slop = (static_cast<float>(G + 8u) * 255.0f + 1100.0f) * 0x1.0p-23f * static_cast<float>(l1_tot) +
                           400.0f * 0x1.0p-23f * fabsf(sumaf);
        ws.m_scal[m]       = hs_amax_ok(amax_m) ? (amax_m / 127.0f) : 0.0f;
        ws.m_scal[16u + m] = sumaf;
        ws.m_scal[32u + m] = slop;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Pass 1: stream the 4-bit table ONCE (1 wave32 per vocab row, lane l owns groups l + 32 i), loop over the `MT`
// token rows of the chunk. Writes `u_r` (rigorous upper bound) and tracks the best approximate row per block.
// `MT == 1`: activations live in registers (zero LDS reads in the row loop); `MT > 1`: activations are staged once
// in LDS (`[m][K]` bytes) and read per group (2 x ds_read_b128, 32 B lane stride = conflict-free per 8-lane phase).
// ---------------------------------------------------------------------------------------------------------------
struct HsScreenArgs {
    const int8_t*   a_i8;    // [Mact][K] (pre-offset to the sub-chunk)
    const uint8_t*  q4;      // [V][G] uint4 (or uint2 for 2-bit table)
    const uint16_t* gs16;    // [V][G] (lo | span << 8)
    const uint16_t* beta16;  // [V][8] FP16 (unused by top16_wmma)
    const uint16_t* s_row;   // [V] FP16
    const float*    a_gsum;  // [Mact][256]
    const float*    a_seg;   // [Mact][8] (unused by top16_wmma)
    const float*    m_scal;  // [3][16] (pre-offset by the sub-chunk base, stride 16)
    uint32_t*       seed_ids; // [Mact][kHsSeedCap] (unused by top16_wmma)
    float*          u_buf;   // [Mact][Vp]
    uint32_t V, Vp, K, G, Mact;
};

template <int NI>
struct HsRowRegs {
    uint4    q[NI];
    uint32_t gs[NI];
    float    beta; // lanes 0..7: FP16 segment error norm `lane`; others 0
    float    sr;
};

template <int NI>
__device__ __forceinline__ void hs_load_row(HsRowRegs<NI>& d, const HsScreenArgs& a, uint32_t r, uint32_t lane) {
    const bool     valid = r < a.V;
    const uint64_t rr    = valid ? static_cast<uint64_t>(r) : 0ULL;
    const uint4*   qrow  = reinterpret_cast<const uint4*>(a.q4) + rr * a.G;
    const uint16_t* grow = a.gs16 + rr * a.G;
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        const uint32_t g  = lane + 32u * static_cast<uint32_t>(i);
        const bool     ok = valid && (g < a.G);
        d.q[i]  = ok ? qrow[g] : make_uint4(0u, 0u, 0u, 0u);
        d.gs[i] = ok ? static_cast<uint32_t>(grow[g]) : 0u;
    }
    d.beta = (valid && lane < 8u) ? __half2float(__ushort_as_half(a.beta16[rr * 8u + lane])) : 0.0f;
    d.sr   = valid ? __half2float(__ushort_as_half(a.s_row[r])) : 0.0f;
}

template <int MT, int NI>
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_screen(const HsScreenArgs args) {
    constexpr bool     kLds  = (MT > 1);
    constexpr uint32_t kCapK = (MT == 16) ? 2048u : 4096u;
    [[maybe_unused]] __shared__ uint4 s_a[kLds ? (MT * kCapK / 16u) : 1u];
    __shared__ float    s_bv[8][MT];
    __shared__ uint32_t s_bi[8][MT];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t V    = args.V;
    const uint32_t G    = args.G;
    const uint32_t K    = args.K;
    const uint32_t Mact = args.Mact;

    if constexpr (kLds) {
        const uint4* a16 = reinterpret_cast<const uint4*>(args.a_i8);
        const uint32_t n16 = Mact * (K >> 4);
        for (uint32_t i = tid; i < n16; i += 256u) s_a[i] = a16[i];
        lds_barrier();
    }

    // Per-token-row register state (compile-time indexed only).
    float gsr[MT][NI];
    float anl[MT];
    float scm[MT], sum_m[MT], slp[MT]; // hoisted per-row scalars (the `u_buf` float store could otherwise alias them)
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const bool act = static_cast<uint32_t>(m) < Mact;
        scm[m]   = act ? args.m_scal[m] : 0.0f;
        sum_m[m] = act ? args.m_scal[16 + m] : 0.0f;
        slp[m]   = act ? args.m_scal[32 + m] : 0.0f;
        #pragma unroll
        for (int i = 0; i < NI; ++i) {
            const uint32_t g = lane + 32u * static_cast<uint32_t>(i);
            gsr[m][i] = (act && g < G) ? args.a_gsum[static_cast<uint32_t>(m) * kHsGMax + g] : 0.0f;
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

    auto process = [&](const HsRowRegs<NI>& cur, uint32_t r) {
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
                        const int32_t sd   = hs_group_sdot(cur.q[i], aw);
                        const float   lo_f = static_cast<float>(cur.gs[i] & 0xFFu);
                        const float   sp_f = static_cast<float>(cur.gs[i] >> 8);
                        acc += lo_f * gsr[m][i];
                        acc += (sp_f * kHsInv15) * static_cast<float>(sd);
                    }
                }
                float pb = (lane < 8u) ? anl[m] * cur.beta : 0.0f; // sum_s an_s * beta_s (lanes 0..7)
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc += __shfl_xor(acc, off);
                    pb  += __shfl_xor(pb, off);
                }
                const float scale_a = scm[m];
                const float suma_f  = sum_m[m];
                const float slop_a  = slp[m];
                const float D       = acc - 128.0f * suma_f;
                const float c       = scale_a * cur.sr;
                const float val     = c * D;
                const float slop    = slop_a + 0x1.0p-21f * fabsf(D);
                float u = val + fabsf(c) * ((pb + slop) * 1.00004f) + 1.0e-20f;
                if (!ink_isfinite(u)) u = __builtin_inff(); // NaN / -inf / +inf: never pruned
                if (lane == 0u) args.u_buf[static_cast<uint64_t>(m) * args.Vp + r] = u;
                if (ink_argmax_better(val, r, bv[m], bi[m])) {
                    bv[m] = val;
                    bi[m] = r;
                }
            }
        }
    };

    const uint32_t tw = gridDim.x * 8u;
    uint32_t r = blockIdx.x * 8u + wave;
    if constexpr (NI < 8) {
        HsRowRegs<NI> cur;
        hs_load_row<NI>(cur, args, r, lane);
        while (r < V) {
            HsRowRegs<NI> nxt; // software prefetch of the next row of this wave
            hs_load_row<NI>(nxt, args, r + tw, lane);
            process(cur, r);
            cur = nxt;
            r += tw;
        }
    } else {
        while (r < V) {
            HsRowRegs<NI> cur;
            hs_load_row<NI>(cur, args, r, lane);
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
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_bits, best_id, __float_as_uint(s_bv[w][tid]), s_bi[w][tid]);
        args.seed_ids[tid * kHsSeedCap + blockIdx.x] = best_id;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Pass 1 (WMMA): `v_wmma_i32_16x16x16_iu8`. 8 waves/block, each wave owns a tile of 16 consecutive vocabulary rows
// `r0 = (blockIdx.x * 8 + wave) * 16` (grid stride `gridDim.x * 128`), all `Mact <= 16` token rows at once.
//   WMMA:  C[m][n] = sum_k A[m][k] * B[n][k],  A = int8 activations (signed, token m), B = 4-bit codes (unsigned, vocab row n).
//   Lane (l_idx = lane & 15, k_half = lane >> 4): A row / B column `l_idx` and K bytes `[8 k_half, 8 k_half + 8)` of the
//   16-wide K step; C `acc[j]` = (token m = 8 k_half + j, vocab row n = l_idx)  (same mapping as `fitq_wmma.hip`).
//   Both operands of one WMMA use the same per-lane byte slot => byte i of the A `uint2` and of the B `uint2` are the
//   same group element (the K order inside a WMMA is irrelevant for a full int32 sum).
//   One 32-element group = 2 WMMA steps; with `w` = the group's uint4 of codes (word t = elements 8t..8t+7,
//   `w_t & 0x0F0F0F0F` = 8t..8t+3 (a word 2t), `(w_t >> 4) & 0x0F0F0F0F` = 8t+4..8t+7 (a word 2t+1)):
//       k_half | step | A uint2 (token l_idx, group elements)                | B uint2 (vocab row l_idx)
//       -------+------+-----------------------------------------------------+---------------------------------
//          0   |  0   | a words {0,1}  = elements  0..7                     | {w.x & M, (w.x >> 4) & M}
//          0   |  1   | a words {2,3}  = elements  8..15                    | {w.y & M, (w.y >> 4) & M}
//          1   |  0   | a words {4,5}  = elements 16..23                    | {w.z & M, (w.z >> 4) & M}
//          1   |  1   | a words {6,7}  = elements 24..31                    | {w.w & M, (w.w >> 4) & M}
//   => `sd[j]` (fresh zero accumulator per group) = the exact int32 group dot of `hs_group_sdot` for (token, row).
// Weights are staged per wave through wave-private LDS (`s_q`/`s_gs`: 4 groups x 16 rows per chunk, 64 B/row coalesced
// loads, software-prefetched one chunk ahead); NO block barrier inside the vocabulary loop. The per-group term is added
// as ONE parenthesized expression in ascending g (rounding depth G + 3 <= G + 8, see the header proof).
// ---------------------------------------------------------------------------------------------------------------
struct HsWmmaPrefetch {
    uint4    q[2];  // rows (lane >> 2) and 8 + (lane >> 2) of the chunk, group (lane & 3)
    uint32_t gs[2]; // matching `lo | span << 8`
    uint4    a[4];  // activation bytes [16 k_half, 16 k_half + 16) of groups 4c .. 4c+3 of token row l_idx
};

// P23 `MAGNETO_FITQ_HS_OPT_P23` (`kNT`): the 4-bit table (`q4`, `gs16`, `beta16`) is streamed ONCE per screen pass and is
// far larger than L2 / MALL (V x K / 2 B), so it is loaded non-temporally (`global_load ... nt`) to stop it evicting the
// small working sets that ARE re-read (activations, `a_gsum`, `u_buf`, the pick / rescore candidate rows, next layer's
// weights). Pure cache-policy change: identical bytes in identical registers => 0-bit-diff (`kNT == false` = pre-P23).
typedef uint32_t hs_v4u32 __attribute__((ext_vector_type(4)));

template <bool kNT>
__device__ __forceinline__ uint4 hs_ld_u4(const uint4* p) {
    if constexpr (kNT) {
        const hs_v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const hs_v4u32*>(p));
        return make_uint4(v.x, v.y, v.z, v.w);
    } else {
        return *p;
    }
}

template <bool kNT>
__device__ __forceinline__ uint32_t hs_ld_u16(const uint16_t* p) {
    if constexpr (kNT) {
        return static_cast<uint32_t>(__builtin_nontemporal_load(p));
    } else {
        return static_cast<uint32_t>(*p);
    }
}

template <bool kNT = false>
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_screen_wmma(const HsScreenArgs args) {
    __shared__ uint4    s_q[8][16][4];
    __shared__ uint16_t s_gs[8][16][4];
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16]; // [group][token] (G <= 64)
    __shared__ __attribute__((aligned(16))) float s_segT[8][16];             // [segment][token]
    __shared__ __attribute__((aligned(16))) float s_scal[3][16];             // scale_a, suma, slop
    __shared__ uint32_t s_bb[8][16];
    __shared__ uint32_t s_bi[8][16];

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t V      = args.V;
    const uint32_t G      = args.G;
    const uint32_t K      = args.K;
    const uint32_t Mact   = args.Mact;

    // Entry staging (block-wide, the ONLY barrier before the merge): zero-fill tokens >= Mact and groups >= G.
    for (uint32_t i = tid; i < (kHsGMax / 4u) * 16u; i += 256u) {
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsumT[g][m] = (m < Mact && g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    if (tid < 128u) {
        const uint32_t s = tid >> 4;
        const uint32_t m = tid & 15u;
        s_segT[s][m] = (m < Mact) ? args.a_seg[m * 8u + s] : 0.0f;
    }
    if (tid < 48u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();

    float    bv[8];
    uint32_t bi[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        bv[j] = __uint_as_float(kHsNanBits);
        bi[j] = kHsNoId;
    }

    const uint4*    qv    = reinterpret_cast<const uint4*>(args.q4);
    const uint16_t* g16   = args.gs16;
    const bool      a_ok  = l_idx < Mact;
    const uint4*    a_row = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * K);
    const uint32_t  nch   = G >> 2;                // chunks of 4 groups (K % 128 == 0)
    const uint32_t  tstr  = gridDim.x * 128u;      // tile stride (rows)
    const uint32_t  ld_r  = lane >> 2;             // staging row within an 8-row half-tile
    const uint32_t  ld_g  = lane & 3u;             // staging group within the chunk
    const uint32_t  qsw   = (l_idx >> 1) & 3u;     // LDS swizzle of this lane's compute row

    auto load_chunk = [&](HsWmmaPrefetch& p, uint32_t rt, uint32_t c) {
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t rr  = rt + it * 8u + ld_r;
            const bool     ok  = rr < V;
            const uint64_t idx = static_cast<uint64_t>(ok ? rr : 0u) * G + c * 4u + ld_g;
            p.q[it]  = ok ? hs_ld_u4<kNT>(qv + idx) : make_uint4(0u, 0u, 0u, 0u);
            p.gs[it] = ok ? hs_ld_u16<kNT>(g16 + idx) : 0u;
        }
        #pragma unroll
        for (uint32_t gq = 0u; gq < 4u; ++gq) {
            p.a[gq] = a_ok ? a_row[(c * 4u + gq) * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    uint32_t r0 = (blockIdx.x * 8u + wave) * 16u;
    HsWmmaPrefetch pf{};
    if (r0 < V) load_chunk(pf, r0, 0u); // wave-uniform

    constexpr uint32_t kM = 0x0F0F0F0Fu;
    for (; r0 < V; r0 += tstr) { // wave-uniform: EXEC is full at every WMMA
        const uint32_t r     = r0 + l_idx;
        const bool     r_ok  = r < V;
        const uint64_t rr    = r_ok ? static_cast<uint64_t>(r) : 0ULL;
        // beta16 rows are 16-B aligned (256-B aligned table slice, 8 x FP16 per row).
        const uint4    b4    = r_ok ? hs_ld_u4<kNT>(reinterpret_cast<const uint4*>(args.beta16 + rr * 8u))
                                    : make_uint4(0u, 0u, 0u, 0u);
        const float    sr    = r_ok ? __half2float(__ushort_as_half(args.s_row[r])) : 0.0f;

        float acc[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

        for (uint32_t c = 0u; c < nch; ++c) {
            // Commit the prefetched chunk to the wave-private LDS tile (row stride swizzled by (row >> 1) & 3).
            #pragma unroll
            for (uint32_t it = 0u; it < 2u; ++it) {
                const uint32_t rw = it * 8u + ld_r;
                s_q[wave][rw][ld_g ^ ((rw >> 1) & 3u)] = pf.q[it];
                s_gs[wave][rw][ld_g]                   = static_cast<uint16_t>(pf.gs[it]);
            }
            hs_wave_lds_fence();
            const uint4 av0 = pf.a[0], av1 = pf.a[1], av2 = pf.a[2], av3 = pf.a[3];
            const uint4 av[4] = {av0, av1, av2, av3};

            // Prefetch the next chunk (next tile's chunk 0 after the last chunk).
            {
                const bool     more = (c + 1u) < nch;
                const uint32_t nr0  = more ? r0 : (r0 + tstr);
                const uint32_t nc   = more ? (c + 1u) : 0u;
                if (nr0 < V) load_chunk(pf, nr0, nc); // wave-uniform
            }

            #pragma unroll
            for (uint32_t gl = 0u; gl < 4u; ++gl) {
                const uint32_t g  = c * 4u + gl;
                const uint4    w  = s_q[wave][l_idx][gl ^ qsw];
                const uint32_t gs = static_cast<uint32_t>(s_gs[wave][l_idx][gl]);
                const uint32_t w0 = k_half ? w.z : w.x; // step 0 codes (elements 16 k_half + 0..7)
                const uint32_t w1 = k_half ? w.w : w.y; // step 1 codes (elements 16 k_half + 8..15)
                v8i32 sd = {0, 0, 0, 0, 0, 0, 0, 0};
                sd = fitq_wmma_i32_iu8(make_uint2(av[gl].x, av[gl].y), make_uint2(w0 & kM, (w0 >> 4) & kM), sd);
                sd = fitq_wmma_i32_iu8(make_uint2(av[gl].z, av[gl].w), make_uint2(w1 & kM, (w1 >> 4) & kM), sd);

                const float4 gA = *reinterpret_cast<const float4*>(&s_gsumT[g][k_half * 8u]);
                const float4 gB = *reinterpret_cast<const float4*>(&s_gsumT[g][k_half * 8u + 4u]);
                const float  gsum[8] = {gA.x, gA.y, gA.z, gA.w, gB.x, gB.y, gB.z, gB.w};
                const float  lo_f = static_cast<float>(gs & 0xFFu);
                const float  sp_f = static_cast<float>(gs >> 8);
                const float  spk  = sp_f * kHsInv15;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[j] += (lo_f * gsum[j] + spk * static_cast<float>(sd[j]));
                }
            }
        }

        // Per-tile epilogue: sum_s an_s * beta_s, the rigorous bound, `u_buf` store, running best approximate row.
        const uint32_t bw[4] = {b4.x, b4.y, b4.z, b4.w};
        float pb[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) pb[j] = 0.0f;
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t hb   = (s & 1u) ? (bw[s >> 1] >> 16) : (bw[s >> 1] & 0xFFFFu);
            const float    beta = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
            const float4   sA   = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u]);
            const float4   sB   = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u + 4u]);
            const float    sg[8] = {sA.x, sA.y, sA.z, sA.w, sB.x, sB.y, sB.z, sB.w};
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) pb[j] += sg[j] * beta;
        }
        float scm[8], sum_m[8], slp[8];
        {
            const float4 c0 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u]);
            const float4 c1 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u + 4u]);
            const float4 d0 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u]);
            const float4 d1 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u + 4u]);
            const float4 e0 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u]);
            const float4 e1 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u + 4u]);
            scm[0] = c0.x; scm[1] = c0.y; scm[2] = c0.z; scm[3] = c0.w; scm[4] = c1.x; scm[5] = c1.y; scm[6] = c1.z; scm[7] = c1.w;
            sum_m[0] = d0.x; sum_m[1] = d0.y; sum_m[2] = d0.z; sum_m[3] = d0.w; sum_m[4] = d1.x; sum_m[5] = d1.y; sum_m[6] = d1.z; sum_m[7] = d1.w;
            slp[0] = e0.x; slp[1] = e0.y; slp[2] = e0.z; slp[3] = e0.w; slp[4] = e1.x; slp[5] = e1.y; slp[6] = e1.z; slp[7] = e1.w;
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t m       = k_half * 8u + j;
            const float    D       = acc[j] - 128.0f * sum_m[j];
            const float    cc      = scm[j] * sr;
            const float    val     = cc * D;
            const float    slop    = slp[j] + 0x1.0p-21f * fabsf(D);
            float          u       = val + fabsf(cc) * ((pb[j] + slop) * 1.00004f) + 1.0e-20f;
            if (!ink_isfinite(u)) u = __builtin_inff(); // NaN / -inf / +inf: never pruned
            if (m < Mact && r_ok) {
                args.u_buf[static_cast<uint64_t>(m) * args.Vp + r] = u;
                if (ink_argmax_better(val, r, bv[j], bi[j])) {
                    bv[j] = val;
                    bi[j] = r;
                }
            }
        }
    }

    // Per-wave reduction across the 16 vocabulary lanes of each half-wave (token halves stay disjoint).
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint32_t bits = __float_as_uint(bv[j]);
        uint32_t uid  = bi[j];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const uint32_t ob = __shfl_xor(bits, off);
            const uint32_t ou = __shfl_xor(uid, off);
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

// P25 (`MAGNETO_FITQ_HS_DEDUP_P25`): Optimized WMMA screen (`__launch_bounds__(256, 3)`, drops `s_gs` LDS & `pf.a[4]`,
// hoists `beta16`/`s_row` loads after K-loop, 2-group `sd0`/`sd1` WMMA ILP). Exact 0-bit-diff vs pre-P25 WMMA screen.
template <bool kNT = false>
__global__ __launch_bounds__(256, 3)
void k_fitq_plain8_hs_screen_wmma_p25(const HsScreenArgs args) {
    __shared__ uint4 s_q[8][16][4];
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16]; // [group][token] (G <= 64)
    __shared__ __attribute__((aligned(16))) float s_segT[8][16];             // [segment][token]
    __shared__ __attribute__((aligned(16))) float s_scal[3][16];             // scale_a, suma, slop
    __shared__ uint32_t s_bb[8][16];
    __shared__ uint32_t s_bi[8][16];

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
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsumT[g][m] = (m < Mact && g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    if (tid < 128u) {
        const uint32_t s = tid >> 4;
        const uint32_t m = tid & 15u;
        s_segT[s][m] = (m < Mact) ? args.a_seg[m * 8u + s] : 0.0f;
    }
    if (tid < 48u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();

    float    bv[8];
    uint32_t bi[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        bv[j] = __uint_as_float(kHsNanBits);
        bi[j] = kHsNoId;
    }

    const uint4*    qv    = reinterpret_cast<const uint4*>(args.q4);
    const uint16_t* g16   = args.gs16;
    const bool      gs_a8 = ((reinterpret_cast<uintptr_t>(g16) & 7u) == 0u);
    const bool      a_ok  = l_idx < Mact;
    const uint4*    a_row = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * K);
    const uint32_t  nch   = G >> 2;
    const uint32_t  tstr  = gridDim.x * 128u;
    const uint32_t  ld_r  = lane >> 2;
    const uint32_t  ld_g  = lane & 3u;
    const uint32_t  qsw   = (l_idx >> 1) & 3u;

    auto load_q_chunk = [&](uint4 (&pq)[2], uint32_t rt, uint32_t c) {
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t rr  = rt + it * 8u + ld_r;
            const bool     ok  = rr < V;
            const uint64_t idx = static_cast<uint64_t>(ok ? rr : 0u) * G + c * 4u + ld_g;
            pq[it] = ok ? hs_ld_u4<kNT>(qv + idx) : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    uint32_t r0 = (blockIdx.x * 8u + wave) * 16u;
    uint4 pf_q[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    if (r0 < V) load_q_chunk(pf_q, r0, 0u);

    constexpr uint32_t kM = 0x0F0F0F0Fu;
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

            uint32_t gs_arr[4] = {0u, 0u, 0u, 0u};
            if (r_ok) {
                const uint64_t gs_base = rr * G + c * 4u;
                if (gs_a8) {
                    const uint2 gs4 = *reinterpret_cast<const uint2*>(g16 + gs_base);
                    gs_arr[0] = gs4.x & 0xFFFFu;
                    gs_arr[1] = gs4.x >> 16;
                    gs_arr[2] = gs4.y & 0xFFFFu;
                    gs_arr[3] = gs4.y >> 16;
                } else {
                    #pragma unroll
                    for (uint32_t gl = 0u; gl < 4u; ++gl) gs_arr[gl] = static_cast<uint32_t>(g16[gs_base + gl]);
                }
            }

            #pragma unroll
            for (uint32_t gp = 0u; gp < 2u; ++gp) {
                const uint32_t g0_idx = c * 4u + gp * 2u;
                const uint32_t g1_idx = g0_idx + 1u;
                const uint4    wA     = s_q[wave][l_idx][(gp * 2u) ^ qsw];
                const uint4    wB     = s_q[wave][l_idx][(gp * 2u + 1u) ^ qsw];
                const uint4    a0     = a_ok ? a_row[g0_idx * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
                const uint4    a1     = a_ok ? a_row[g1_idx * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t wA0    = k_half ? wA.z : wA.x;
                const uint32_t wA1    = k_half ? wA.w : wA.y;
                const uint32_t wB0    = k_half ? wB.z : wB.x;
                const uint32_t wB1    = k_half ? wB.w : wB.y;
                v8i32 sd0 = {0, 0, 0, 0, 0, 0, 0, 0};
                v8i32 sd1 = {0, 0, 0, 0, 0, 0, 0, 0};
                sd0 = fitq_wmma_i32_iu8(make_uint2(a0.x, a0.y), make_uint2(wA0 & kM, (wA0 >> 4) & kM), sd0);
                sd1 = fitq_wmma_i32_iu8(make_uint2(a1.x, a1.y), make_uint2(wB0 & kM, (wB0 >> 4) & kM), sd1);
                sd0 = fitq_wmma_i32_iu8(make_uint2(a0.z, a0.w), make_uint2(wA1 & kM, (wA1 >> 4) & kM), sd0);
                sd1 = fitq_wmma_i32_iu8(make_uint2(a1.z, a1.w), make_uint2(wB1 & kM, (wB1 >> 4) & kM), sd1);

                const uint32_t gs0 = gs_arr[gp * 2u];
                const uint32_t gs1 = gs_arr[gp * 2u + 1u];
                const float4 gA0 = *reinterpret_cast<const float4*>(&s_gsumT[g0_idx][k_half * 8u]);
                const float4 gB0 = *reinterpret_cast<const float4*>(&s_gsumT[g0_idx][k_half * 8u + 4u]);
                const float4 gA1 = *reinterpret_cast<const float4*>(&s_gsumT[g1_idx][k_half * 8u]);
                const float4 gB1 = *reinterpret_cast<const float4*>(&s_gsumT[g1_idx][k_half * 8u + 4u]);
                const float gsum0[8] = {gA0.x, gA0.y, gA0.z, gA0.w, gB0.x, gB0.y, gB0.z, gB0.w};
                const float gsum1[8] = {gA1.x, gA1.y, gA1.z, gA1.w, gB1.x, gB1.y, gB1.z, gB1.w};
                const float lo0 = static_cast<float>(gs0 & 0xFFu);
                const float sp0 = static_cast<float>(gs0 >> 8) * kHsInv15;
                const float lo1 = static_cast<float>(gs1 & 0xFFu);
                const float sp1 = static_cast<float>(gs1 >> 8) * kHsInv15;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[j] += (lo0 * gsum0[j] + sp0 * static_cast<float>(sd0[j]));
                    acc[j] += (lo1 * gsum1[j] + sp1 * static_cast<float>(sd1[j]));
                }
            }
        }

        const uint4 b4 = r_ok ? hs_ld_u4<kNT>(reinterpret_cast<const uint4*>(args.beta16 + rr * 8u))
                              : make_uint4(0u, 0u, 0u, 0u);
        const float sr = r_ok ? __half2float(__ushort_as_half(args.s_row[r])) : 0.0f;

        const uint32_t bw[4] = {b4.x, b4.y, b4.z, b4.w};
        float pb[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) pb[j] = 0.0f;
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t hb   = (s & 1u) ? (bw[s >> 1] >> 16) : (bw[s >> 1] & 0xFFFFu);
            const float    beta = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
            const float4   sA   = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u]);
            const float4   sB   = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u + 4u]);
            const float    sg[8] = {sA.x, sA.y, sA.z, sA.w, sB.x, sB.y, sB.z, sB.w};
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) pb[j] += sg[j] * beta;
        }
        float scm[8], sum_m[8], slp[8];
        {
            const float4 c0 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u]);
            const float4 c1 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u + 4u]);
            const float4 d0 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u]);
            const float4 d1 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u + 4u]);
            const float4 e0 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u]);
            const float4 e1 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u + 4u]);
            scm[0] = c0.x; scm[1] = c0.y; scm[2] = c0.z; scm[3] = c0.w; scm[4] = c1.x; scm[5] = c1.y; scm[6] = c1.z; scm[7] = c1.w;
            sum_m[0] = d0.x; sum_m[1] = d0.y; sum_m[2] = d0.z; sum_m[3] = d0.w; sum_m[4] = d1.x; sum_m[5] = d1.y; sum_m[6] = d1.z; sum_m[7] = d1.w;
            slp[0] = e0.x; slp[1] = e0.y; slp[2] = e0.z; slp[3] = e0.w; slp[4] = e1.x; slp[5] = e1.y; slp[6] = e1.z; slp[7] = e1.w;
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t m    = k_half * 8u + j;
            const float    D    = acc[j] - 128.0f * sum_m[j];
            const float    cc   = scm[j] * sr;
            const float    val  = cc * D;
            const float    slop = slp[j] + 0x1.0p-21f * fabsf(D);
            float          u    = val + fabsf(cc) * ((pb[j] + slop) * 1.00004f) + 1.0e-20f;
            if (!ink_isfinite(u)) u = __builtin_inff();
            if (m < Mact && r_ok) {
                args.u_buf[static_cast<uint64_t>(m) * args.Vp + r] = u;
                if (ink_argmax_better(val, r, bv[j], bi[j])) {
                    bv[j] = val;
                    bi[j] = r;
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint32_t bits = __float_as_uint(bv[j]);
        uint32_t uid  = bi[j];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const uint32_t ob = __shfl_xor(bits, off);
            const uint32_t ou = __shfl_xor(uid, off);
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

// ---------------------------------------------------------------------------------------------------------------
// 2-bit HeadScreen build & M == 1 rigorous screen (163 MB vs 292 MB on V=248320, K=2048; shares gscale_u8).
// Each 32-weight group packs into uint2 (`w.x` = weights 0..15, `w.y` = weights 16..31; word `w` byte `b`
// holds 2-bit codes for weights {b, 4+b, 8+b, 12+b} so `(w >> 2*k) & 0x03030303u` aligns 1:1 with `a[0..3]`).
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ int32_t hs2_group_sdot(const uint2& w, const uint32_t (&a)[8]) {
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

__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs2_build(const uint8_t* __restrict__ p8_u8,
                             const uint16_t* __restrict__ gscale_u8,
                             uint8_t* __restrict__ q2_out,
                             uint16_t* __restrict__ beta2_out,
                             uint32_t V,
                             uint32_t K) {
    __shared__ uint32_t s_e2[8][kHsGMax];
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 8u + wave;
    if (r >= V) return;

    const uint32_t G      = K >> 5;
    const uint32_t segs   = ((K & 255u) == 0u) ? 8u : 1u;
    const uint32_t SG     = G / segs;
    const uint4* w_row    = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r) * K);
    const uint16_t* gs_in = gscale_u8 + static_cast<uint64_t>(r) * G;
    uint2* q2_row         = reinterpret_cast<uint2*>(q2_out + static_cast<uint64_t>(r) * (K >> 2));

    for (uint32_t g = lane; g < G; g += 32u) {
        const uint4 v0 = w_row[2u * g];
        const uint4 v1 = w_row[2u * g + 1u];
        const uint32_t wd[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        const uint32_t gs   = static_cast<uint32_t>(gs_in[g]);
        const uint32_t lo   = gs & 0xFFu;
        const uint32_t span = gs >> 8;
        const float    inv  = (span != 0u) ? (3.0f / static_cast<float>(span)) : 0.0f;

        uint32_t pk[2] = {0u, 0u};
        uint32_t e2    = 0u;
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                uint32_t packed_b = 0u;
                #pragma unroll
                for (uint32_t q_i = 0u; q_i < 4u; ++q_i) {
                    const uint32_t p = (wd[4u * h + q_i] >> (8u * b)) & 0xFFu;
                    const int32_t  d = static_cast<int32_t>(p) - static_cast<int32_t>(lo);
                    int32_t q = static_cast<int32_t>(rintf(static_cast<float>(d) * inv));
                    q = (q > 3) ? 3 : ((q < 0) ? 0 : q);
                    const int32_t e = 3 * d - q * static_cast<int32_t>(span);
                    e2 += static_cast<uint32_t>(e * e);
                    packed_b |= static_cast<uint32_t>(q) << (2u * q_i);
                }
                pk[h] |= packed_b << (8u * b);
            }
        }
        q2_row[g]     = make_uint2(pk[0], pk[1]);
        s_e2[wave][g] = e2;
    }
    hs_wave_lds_fence();
    if (lane < 8u) {
        uint16_t h = 0u;
        if (lane < segs) {
            unsigned long long tot = 0ULL;
            for (uint32_t k = 0u; k < SG; ++k) tot += s_e2[wave][lane * SG + k];
            const float bf = (sqrtf(static_cast<float>(tot)) / 3.0f) * (1.0f + 1.0e-4f);
            h = hs_f32_to_f16_up(bf);
        }
        beta2_out[static_cast<uint64_t>(r) * 8u + lane] = h;
    }
}

template <int NI>
struct Hs2RowRegs {
    uint2    q[NI];
    uint32_t gs[NI];
    float    beta;
    float    sr;
};

template <int NI>
__device__ __forceinline__ void hs2_load_row(Hs2RowRegs<NI>& d, const HsScreenArgs& a, uint32_t r, uint32_t lane) {
    const bool      valid = r < a.V;
    const uint64_t  rr    = valid ? static_cast<uint64_t>(r) : 0ULL;
    const uint2*    qrow  = reinterpret_cast<const uint2*>(a.q4) + rr * a.G;
    const uint16_t* grow  = a.gs16 + rr * a.G;
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        const uint32_t g  = lane + 32u * static_cast<uint32_t>(i);
        const bool     ok = valid && (g < a.G);
        d.q[i]  = ok ? qrow[g] : make_uint2(0u, 0u);
        d.gs[i] = ok ? static_cast<uint32_t>(grow[g]) : 0u;
    }
    d.beta = (valid && lane < 8u) ? __half2float(__ushort_as_half(a.beta16[rr * 8u + lane])) : 0.0f;
    d.sr   = valid ? __half2float(__ushort_as_half(a.s_row[r])) : 0.0f;
}

template <int NI>
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs2_screen_m1(const HsScreenArgs args) {
    __shared__ float    s_bv[8];
    __shared__ uint32_t s_bi[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t V    = args.V;
    const uint32_t G    = args.G;

    float gsr[NI];
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        const uint32_t g = lane + 32u * static_cast<uint32_t>(i);
        gsr[i] = (g < G) ? args.a_gsum[g] : 0.0f;
    }
    const float anl     = (lane < 8u) ? args.a_seg[lane] : 0.0f;
    const float scale_a = args.m_scal[0];
    const float suma_f  = args.m_scal[16];
    const float slop_a  = args.m_scal[32];

    uint32_t areg[NI][8];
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

    auto process = [&](const Hs2RowRegs<NI>& cur, uint32_t r) {
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < NI; ++i) {
            const uint32_t g = lane + 32u * static_cast<uint32_t>(i);
            if (g < G) {
                const int32_t sd   = hs2_group_sdot(cur.q[i], areg[i]);
                const float   lo_f = static_cast<float>(cur.gs[i] & 0xFFu);
                const float   sp_f = static_cast<float>(cur.gs[i] >> 8);
                acc += lo_f * gsr[i];
                acc += (sp_f * kHsInv3) * static_cast<float>(sd);
            }
        }
        float pb = (lane < 8u) ? anl * cur.beta : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor(acc, off);
            pb  += __shfl_xor(pb, off);
        }
        const float D    = acc - 128.0f * suma_f;
        const float c    = scale_a * cur.sr;
        const float val  = c * D;
        const float slop = slop_a + 0x1.0p-21f * fabsf(D);
        float u = val + fabsf(c) * ((pb + slop) * 1.00004f) + 1.0e-20f;
        if (!ink_isfinite(u)) u = __builtin_inff();
        if (lane == 0u) args.u_buf[r] = u;
        if (ink_argmax_better(val, r, bv, bi)) {
            bv = val;
            bi = r;
        }
    };

    const uint32_t tw = gridDim.x * 8u;
    uint32_t r = blockIdx.x * 8u + wave;
    if constexpr (NI <= 4) {
        Hs2RowRegs<NI> cur;
        hs2_load_row<NI>(cur, args, r, lane);
        while (r < V) {
            Hs2RowRegs<NI> nxt;
            hs2_load_row<NI>(nxt, args, r + tw, lane);
            process(cur, r);
            cur = nxt;
            r += tw;
        }
    } else {
        while (r < V) {
            Hs2RowRegs<NI> cur;
            hs2_load_row<NI>(cur, args, r, lane);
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

// ---------------------------------------------------------------------------------------------------------------
// [P33] 2-bit IU8 WMMA screen (`MAGNETO_FITQ_HS_2BIT_WMMA_P33`): clone of `k_fitq_plain8_hs_screen_wmma_p25` over the
// 2-bit table (uint2 per 32-weight group, 163 MB vs 292 MB @ V=248320, K=2048). Per group and lane half `W = k_half ? w.y : w.x`
// (16 weights): step 0 pairs `(W & M, (W >> 2) & M)` with activation bytes `av.x, av.y`; step 1 pairs
// `((W >> 4) & M, (W >> 6) & M)` with `av.z, av.w` (`M = 0x03030303`, exactly `hs2_group_sdot`'s byte order). Dequant is
// `lo + q * span / 3`, the rigorous bound `u` uses the 2-bit segment norms `beta2` (same proof as the header; non-finite -> +inf).
// `kSeed`: also track the per-block approximate argmax seed (argmax path); `!kSeed`: u_buf only (certified top-16 path).
// ---------------------------------------------------------------------------------------------------------------
typedef uint32_t hs_v2u32 __attribute__((ext_vector_type(2)));

template <bool kNT>
__device__ __forceinline__ uint2 hs_ld_u2(const uint2* p) {
    if constexpr (kNT) {
        const hs_v2u32 v = __builtin_nontemporal_load(reinterpret_cast<const hs_v2u32*>(p));
        return make_uint2(v.x, v.y);
    } else {
        return *p;
    }
}

template <bool kNT, bool kSeed>
__device__ __forceinline__ void hs2_screen_wmma_body(const HsScreenArgs& args) {
    __shared__ uint2 s_q[8][16][4];
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16];
    __shared__ __attribute__((aligned(16))) float s_segT[8][16];
    __shared__ __attribute__((aligned(16))) float s_scal[3][16];
    [[maybe_unused]] __shared__ uint32_t s_bb[kSeed ? 8 : 1][16];
    [[maybe_unused]] __shared__ uint32_t s_bi[kSeed ? 8 : 1][16];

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
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsumT[g][m] = (m < Mact && g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    if (tid < 128u) {
        const uint32_t s = tid >> 4;
        const uint32_t m = tid & 15u;
        s_segT[s][m] = (m < Mact) ? args.a_seg[m * 8u + s] : 0.0f;
    }
    if (tid < 48u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();

    [[maybe_unused]] float    bv[8];
    [[maybe_unused]] uint32_t bi[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        bv[j] = __uint_as_float(kHsNanBits);
        bi[j] = kHsNoId;
    }

    const uint2*    qv    = reinterpret_cast<const uint2*>(args.q4);
    const uint16_t* g16   = args.gs16;
    const bool      gs_a8 = ((reinterpret_cast<uintptr_t>(g16) & 7u) == 0u);
    const bool      a_ok  = l_idx < Mact;
    const uint4*    a_row = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * K);
    const uint32_t  nch   = G >> 2;
    const uint32_t  tstr  = gridDim.x * 128u;
    const uint32_t  ld_r  = lane >> 2;
    const uint32_t  ld_g  = lane & 3u;
    const uint32_t  qsw   = (l_idx >> 1) & 3u;

    auto load_q_chunk = [&](uint2 (&pq)[2], uint32_t rt, uint32_t c) {
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t rr  = rt + it * 8u + ld_r;
            const bool     ok  = rr < V;
            const uint64_t idx = static_cast<uint64_t>(ok ? rr : 0u) * G + c * 4u + ld_g;
            pq[it] = ok ? hs_ld_u2<kNT>(qv + idx) : make_uint2(0u, 0u);
        }
    };

    uint32_t r0 = (blockIdx.x * 8u + wave) * 16u;
    uint2 pf_q[2] = {make_uint2(0u, 0u), make_uint2(0u, 0u)};
    if (r0 < V) load_q_chunk(pf_q, r0, 0u);

    constexpr uint32_t kM = 0x03030303u;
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

            uint32_t gs_arr[4] = {0u, 0u, 0u, 0u};
            if (r_ok) {
                const uint64_t gs_base = rr * G + c * 4u;
                if (gs_a8) {
                    const uint2 gs4 = *reinterpret_cast<const uint2*>(g16 + gs_base);
                    gs_arr[0] = gs4.x & 0xFFFFu;
                    gs_arr[1] = gs4.x >> 16;
                    gs_arr[2] = gs4.y & 0xFFFFu;
                    gs_arr[3] = gs4.y >> 16;
                } else {
                    #pragma unroll
                    for (uint32_t gl = 0u; gl < 4u; ++gl) gs_arr[gl] = static_cast<uint32_t>(g16[gs_base + gl]);
                }
            }

            #pragma unroll
            for (uint32_t gp = 0u; gp < 2u; ++gp) {
                const uint32_t g0_idx = c * 4u + gp * 2u;
                const uint32_t g1_idx = g0_idx + 1u;
                const uint2    wA     = s_q[wave][l_idx][(gp * 2u) ^ qsw];
                const uint2    wB     = s_q[wave][l_idx][(gp * 2u + 1u) ^ qsw];
                const uint4    a0     = a_ok ? a_row[g0_idx * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
                const uint4    a1     = a_ok ? a_row[g1_idx * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t WA     = k_half ? wA.y : wA.x;
                const uint32_t WB     = k_half ? wB.y : wB.x;
                v8i32 sd0 = {0, 0, 0, 0, 0, 0, 0, 0};
                v8i32 sd1 = {0, 0, 0, 0, 0, 0, 0, 0};
                sd0 = fitq_wmma_i32_iu8(make_uint2(a0.x, a0.y), make_uint2(WA & kM, (WA >> 2) & kM), sd0);
                sd1 = fitq_wmma_i32_iu8(make_uint2(a1.x, a1.y), make_uint2(WB & kM, (WB >> 2) & kM), sd1);
                sd0 = fitq_wmma_i32_iu8(make_uint2(a0.z, a0.w), make_uint2((WA >> 4) & kM, (WA >> 6) & kM), sd0);
                sd1 = fitq_wmma_i32_iu8(make_uint2(a1.z, a1.w), make_uint2((WB >> 4) & kM, (WB >> 6) & kM), sd1);

                const uint32_t gs0 = gs_arr[gp * 2u];
                const uint32_t gs1 = gs_arr[gp * 2u + 1u];
                const float4 gA0 = *reinterpret_cast<const float4*>(&s_gsumT[g0_idx][k_half * 8u]);
                const float4 gB0 = *reinterpret_cast<const float4*>(&s_gsumT[g0_idx][k_half * 8u + 4u]);
                const float4 gA1 = *reinterpret_cast<const float4*>(&s_gsumT[g1_idx][k_half * 8u]);
                const float4 gB1 = *reinterpret_cast<const float4*>(&s_gsumT[g1_idx][k_half * 8u + 4u]);
                const float gsum0[8] = {gA0.x, gA0.y, gA0.z, gA0.w, gB0.x, gB0.y, gB0.z, gB0.w};
                const float gsum1[8] = {gA1.x, gA1.y, gA1.z, gA1.w, gB1.x, gB1.y, gB1.z, gB1.w};
                const float lo0 = static_cast<float>(gs0 & 0xFFu);
                const float sp0 = static_cast<float>(gs0 >> 8) * kHsInv3;
                const float lo1 = static_cast<float>(gs1 & 0xFFu);
                const float sp1 = static_cast<float>(gs1 >> 8) * kHsInv3;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[j] += (lo0 * gsum0[j] + sp0 * static_cast<float>(sd0[j]));
                    acc[j] += (lo1 * gsum1[j] + sp1 * static_cast<float>(sd1[j]));
                }
            }
        }

        const uint4 b4 = r_ok ? hs_ld_u4<kNT>(reinterpret_cast<const uint4*>(args.beta16 + rr * 8u))
                              : make_uint4(0u, 0u, 0u, 0u);
        const float sr = r_ok ? __half2float(__ushort_as_half(args.s_row[r])) : 0.0f;

        const uint32_t bw[4] = {b4.x, b4.y, b4.z, b4.w};
        float pb[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) pb[j] = 0.0f;
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t hb   = (s & 1u) ? (bw[s >> 1] >> 16) : (bw[s >> 1] & 0xFFFFu);
            const float    beta = __half2float(__ushort_as_half(static_cast<uint16_t>(hb)));
            const float4   sA   = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u]);
            const float4   sB   = *reinterpret_cast<const float4*>(&s_segT[s][k_half * 8u + 4u]);
            const float    sg[8] = {sA.x, sA.y, sA.z, sA.w, sB.x, sB.y, sB.z, sB.w};
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) pb[j] += sg[j] * beta;
        }
        float scm[8], sum_m[8], slp[8];
        {
            const float4 c0 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u]);
            const float4 c1 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u + 4u]);
            const float4 d0 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u]);
            const float4 d1 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u + 4u]);
            const float4 e0 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u]);
            const float4 e1 = *reinterpret_cast<const float4*>(&s_scal[2][k_half * 8u + 4u]);
            scm[0] = c0.x; scm[1] = c0.y; scm[2] = c0.z; scm[3] = c0.w; scm[4] = c1.x; scm[5] = c1.y; scm[6] = c1.z; scm[7] = c1.w;
            sum_m[0] = d0.x; sum_m[1] = d0.y; sum_m[2] = d0.z; sum_m[3] = d0.w; sum_m[4] = d1.x; sum_m[5] = d1.y; sum_m[6] = d1.z; sum_m[7] = d1.w;
            slp[0] = e0.x; slp[1] = e0.y; slp[2] = e0.z; slp[3] = e0.w; slp[4] = e1.x; slp[5] = e1.y; slp[6] = e1.z; slp[7] = e1.w;
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t m    = k_half * 8u + j;
            const float    D    = acc[j] - 128.0f * sum_m[j];
            const float    cc   = scm[j] * sr;
            const float    val  = cc * D;
            const float    slop = slp[j] + 0x1.0p-21f * fabsf(D);
            float          u    = val + fabsf(cc) * ((pb[j] + slop) * 1.00004f) + 1.0e-20f;
            if (!ink_isfinite(u)) u = __builtin_inff();
            if (m < Mact && r_ok) {
                args.u_buf[static_cast<uint64_t>(m) * args.Vp + r] = u;
                if constexpr (kSeed) {
                    if (ink_argmax_better(val, r, bv[j], bi[j])) {
                        bv[j] = val;
                        bi[j] = r;
                    }
                }
            }
        }
    }

    if constexpr (kSeed) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t bits = __float_as_uint(bv[j]);
            uint32_t uid  = bi[j];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const uint32_t ob = __shfl_xor(bits, off);
                const uint32_t ou = __shfl_xor(uid, off);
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

template <bool kNT = false>
__global__ __launch_bounds__(256, 3)
void k_fitq_plain8_hs2_screen_wmma(const HsScreenArgs args) {
    hs2_screen_wmma_body<kNT, true>(args);
}

// Certified-exact top-16 screen stage: same 2-bit WMMA pass, writes only the rigorous `u_buf`.
template <bool kNT = false>
__global__ __launch_bounds__(256, 3)
void k_fitq_plain8_hs2_top16_wmma(const HsScreenArgs args) {
    hs2_screen_wmma_body<kNT, false>(args);
}

// ---------------------------------------------------------------------------------------------------------------
// [P33] Certified exact top-16 (after `k_fitq_plain8_hs2_top16_wmma` + `k_fitq_plain8_hs_top16_pick`, M <= 16):
//   thresh: exact rescore of the <= 240 pool rows (per-block top-16 by `u`) -> T16 = their exact 16th best (>= true 16th
//           best, as a subset). Writes T16 as the filter "seed" (eval slot 0) and resets the per-row flags/counters.
//   filter: reuse `k_fitq_plain8_hs_filter` (nbe = 1): every row with `!(u < T16)` -> cand_ids (cap kHsCandCap, overflow -> late_fb).
//           A dropped row has exact <= u < T16 <= true 16th best, so it cannot be in the top-16 (nor tie into it).
//   final:  exact rescore of all candidates (all pool rows with exact >= T16 are among them), top-16 by (value desc, id asc).
//   fb:     rows flagged `need_fb | late_fb` (invalid amax / < 16 valid pool rows / candidate overflow) run an exact device
//           top-16 over the vocabulary (u-pruned when T16 is valid). Every kernel early-exits on device flags: no host sync.
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(1024, 1)
void k_fitq_plain8_hs2_top16_thresh(const int8_t* __restrict__ a_i8,
                                    const float* __restrict__ amax_f32,
                                    const int32_t* __restrict__ sum_a_i32,
                                    const uint8_t* __restrict__ p8_u8,
                                    const uint16_t* __restrict__ s_row_f16,
                                    HsWs ws,
                                    uint32_t V,
                                    uint32_t K) {
    constexpr uint32_t kPool = kHsTop16Blks * kHsTop16PerBlk;
    __shared__ uint32_t s_eb[256];
    __shared__ uint32_t s_ei[256];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float    amax_m = amax_f32[m];
    const bool     ok     = hs_amax_ok(amax_m);
    const uint4*   a_row  = reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(m) * K);
    const float    tok_s  = hs_exact_tok_s(amax_m);
    const int32_t  suma_m = sum_a_i32[m];
    const uint32_t k16    = K >> 4;
    const uint32_t* src   = ws.cand_ids + static_cast<uint64_t>(m) * kHsCandCap;

    if (tid >= kPool && tid < 256u) {
        s_eb[tid] = kHsNanBits;
        s_ei[tid] = kHsNoId;
    }
    for (uint32_t c = wave; c < kPool; c += 32u) { // wave-uniform
        const uint32_t id = src[c];
        uint32_t       eb = kHsNanBits;
        uint32_t       ei = kHsNoId;
        if (ok && id < V) {
            const uint4*  w_row = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(id) * K);
            const int32_t tot   = hs_p8_dot_wave(w_row, a_row, k16, lane);
            const float   sr    = __half2float(__ushort_as_half(s_row_f16[id]));
            eb = __float_as_uint(hs_exact_logit(tot, suma_m, tok_s, sr));
            ei = id;
        }
        if (lane == 0u) {
            s_eb[c] = eb;
            s_ei[c] = ei;
        }
    }
    lds_barrier();

    if (wave == 0u) {
        uint32_t vb[8], vi[8];
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            vb[k] = s_eb[lane + 32u * k];
            vi[k] = s_ei[lane + 32u * k];
        }
        uint32_t tb = kHsNanBits;
        uint32_t ti = kHsNoId;
        #pragma unroll
        for (uint32_t it = 0u; it < 16u; ++it) {
            uint32_t bb = vb[0], bi = vi[0];
            #pragma unroll
            for (uint32_t k = 1u; k < 8u; ++k) hs_argmax_merge(bb, bi, vb[k], vi[k]);
            hs_wave_argmax(bb, bi);
            tb = static_cast<uint32_t>(__shfl(static_cast<int>(bb), 0));
            ti = static_cast<uint32_t>(__shfl(static_cast<int>(bi), 0));
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                if (vi[k] == ti && ti != kHsNoId) { vb[k] = kHsNanBits; vi[k] = kHsNoId; }
            }
        }
        const bool valid = ok && (ti != kHsNoId) && ink_isfinite(__uint_as_float(tb));
        if (lane == 0u) {
            const uint32_t sb = valid ? tb : kHsNanBits;
            const uint32_t si = valid ? ti : kHsNoId;
            ws.cand_cnt[m]  = 0u;
            ws.late_fb[m]   = 0u;
            ws.need_fb[m]   = ok ? 0u : 1u;
            ws.seed_bits[m] = sb;
            ws.seed_uid[m]  = si;
            ws.eval_bits[m * kHsEvalCap] = sb;
            ws.eval_ids[m * kHsEvalCap]  = si;
        }
    }
}

__global__ __launch_bounds__(1024, 1)
void k_fitq_plain8_hs2_top16_final(const int8_t* __restrict__ a_i8,
                                   const float* __restrict__ amax_f32,
                                   const int32_t* __restrict__ sum_a_i32,
                                   const uint8_t* __restrict__ p8_u8,
                                   const uint16_t* __restrict__ s_row_f16,
                                   HsWs ws,
                                   int32_t* __restrict__ out_ids,
                                   float* __restrict__ out_vals,
                                   uint32_t K) {
    __shared__ uint32_t s_eb[kHsCandCap];
    __shared__ uint32_t s_ei[kHsCandCap];
    __shared__ uint32_t s_wb[32];
    __shared__ uint32_t s_wi[32];
    __shared__ uint32_t s_win;

    const uint32_t m = blockIdx.x;
    if ((ws.need_fb[m] | ws.late_fb[m]) != 0u) return; // block-uniform: flags are stable in this kernel
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k16  = K >> 4;

    const uint4*   a_row  = reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(m) * K);
    const float    tok_s  = hs_exact_tok_s(amax_f32[m]);
    const int32_t  suma_m = sum_a_i32[m];
    const uint32_t cnt    = (ws.cand_cnt[m] < kHsCandCap) ? ws.cand_cnt[m] : kHsCandCap;

    for (uint32_t c = tid; c < kHsCandCap; c += 1024u) {
        s_eb[c] = kHsNanBits;
        s_ei[c] = kHsNoId;
    }
    lds_barrier();
    for (uint32_t c = wave; c < cnt; c += 32u) { // wave-uniform
        const uint32_t id     = ws.cand_ids[m * kHsCandCap + c];
        const uint4*   w_row  = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(id) * K);
        const int32_t  tot    = hs_p8_dot_wave(w_row, a_row, k16, lane);
        const float    sr     = __half2float(__ushort_as_half(s_row_f16[id]));
        if (lane == 0u) {
            s_eb[c] = __float_as_uint(hs_exact_logit(tot, suma_m, tok_s, sr));
            s_ei[c] = id;
        }
    }
    lds_barrier();

    int32_t* oi = out_ids + static_cast<uint64_t>(m) * 16u;
    float*   ov = out_vals + static_cast<uint64_t>(m) * 16u;
    for (uint32_t it = 0u; it < 16u; ++it) {
        uint32_t bb = kHsNanBits, bi = kHsNoId;
        #pragma unroll
        for (uint32_t k = 0u; k < kHsCandCap / 1024u; ++k) {
            hs_argmax_merge(bb, bi, s_eb[tid + 1024u * k], s_ei[tid + 1024u * k]);
        }
        hs_wave_argmax(bb, bi);
        if (lane == 0u) {
            s_wb[wave] = bb;
            s_wi[wave] = bi;
        }
        lds_barrier();
        if (wave == 0u) {
            uint32_t fb = s_wb[lane], fi = s_wi[lane];
            hs_wave_argmax(fb, fi);
            if (lane == 0u) {
                oi[it]  = (fi == kHsNoId) ? 0 : static_cast<int32_t>(fi);
                ov[it]  = (fi == kHsNoId) ? -3.0e38f : __uint_as_float(fb);
                s_win   = fi;
            }
        }
        lds_barrier();
        const uint32_t win = s_win;
        if (win != kHsNoId) {
            #pragma unroll
            for (uint32_t k = 0u; k < kHsCandCap / 1024u; ++k) {
                if (s_ei[tid + 1024u * k] == win) {
                    s_eb[tid + 1024u * k] = kHsNanBits;
                    s_ei[tid + 1024u * k] = kHsNoId;
                }
            }
        }
    }
}

// Fallback phase 1: per block, per wave exact top-16 of its rows (sorted across lanes 0..15), merged to a block top-16
// written to cand_ids[m] (ids at [0, 16 * grid), bits at [2048, 2048 + 16 * grid)). Rows pruned by `u < seed_bits[m]` (NaN = none).
constexpr uint32_t kHsTop16FbBits = 2048u;
static_assert(kHsFbBlocks * 16u <= kHsTop16FbBits, "fb ids must not overlap bits");

__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs2_top16_fb_p1(const int8_t* __restrict__ a_i8,
                                   const float* __restrict__ amax_f32,
                                   const int32_t* __restrict__ sum_a_i32,
                                   const uint8_t* __restrict__ p8_u8,
                                   const uint16_t* __restrict__ s_row_f16,
                                   HsWs ws,
                                   uint32_t V,
                                   uint32_t Vp,
                                   uint32_t K) {
    __shared__ uint32_t s_vb[8][16];
    __shared__ uint32_t s_vi[8][16];
    const uint32_t m = blockIdx.y;
    if ((ws.need_fb[m] | ws.late_fb[m]) == 0u) return; // block-uniform
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k16  = K >> 4;

    const uint4*  a_row   = reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(m) * K);
    const float*  u_row   = ws.u_buf + static_cast<uint64_t>(m) * Vp;
    const float   thr     = __uint_as_float(ws.seed_bits[m]);
    const float   tok_s   = hs_exact_tok_s(amax_f32[m]);
    const int32_t suma_m  = sum_a_i32[m];

    uint32_t ob = kHsNanBits; // lane l < 16 holds the l-th best of this wave (descending), others stay empty
    uint32_t oi = kHsNoId;
    const uint32_t chunk_stride = gridDim.x * 8u * 32u;
    for (uint32_t base = (blockIdx.x * 8u + wave) * 32u; base < V; base += chunk_stride) { // wave-uniform
        const uint32_t r0   = base + lane;
        const bool     keep = (r0 < V) && !(u_row[r0] < thr);
        uint32_t       mask = static_cast<uint32_t>(__ballot(keep ? 1 : 0));
        while (mask != 0u) { // wave-uniform
            const uint32_t r = base + static_cast<uint32_t>(__builtin_ctz(mask));
            mask &= mask - 1u;
            const uint4*  w_row = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r) * K);
            const int32_t tot   = hs_p8_dot_wave(w_row, a_row, k16, lane);
            const float   sr    = __half2float(__ushort_as_half(s_row_f16[r]));
            const uint32_t xb   = __float_as_uint(hs_exact_logit(tot, suma_m, tok_s, sr));
            const float    xv   = __uint_as_float(xb);
            const bool     bl   = (lane < 16u) && ink_argmax_better(xv, r, __uint_as_float(ob), oi);
            if (__ballot(bl ? 1 : 0) != 0) { // wave-uniform insertion into the sorted top-16
                const uint32_t lb = __shfl_up(ob, 1u);
                const uint32_t li = __shfl_up(oi, 1u);
                const bool     sh = (lane > 0u) && ink_argmax_better(xv, r, __uint_as_float(lb), li);
                if (bl) {
                    if (sh) { ob = lb; oi = li; }
                    else    { ob = xb; oi = r; }
                }
            }
        }
    }
    if (lane < 16u) {
        s_vb[wave][lane] = ob;
        s_vi[wave][lane] = oi;
    }
    lds_barrier();
    if (wave == 0u) {
        uint32_t vb[4], vi[4];
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t e = lane + 32u * k;
            vb[k] = s_vb[e >> 4][e & 15u];
            vi[k] = s_vi[e >> 4][e & 15u];
        }
        uint32_t* dst = ws.cand_ids + static_cast<uint64_t>(m) * kHsCandCap;
        #pragma unroll
        for (uint32_t it = 0u; it < 16u; ++it) {
            uint32_t bb = vb[0], bi = vi[0];
            #pragma unroll
            for (uint32_t k = 1u; k < 4u; ++k) hs_argmax_merge(bb, bi, vb[k], vi[k]);
            hs_wave_argmax(bb, bi);
            bb = static_cast<uint32_t>(__shfl(static_cast<int>(bb), 0));
            bi = static_cast<uint32_t>(__shfl(static_cast<int>(bi), 0));
            if (lane == 0u) {
                dst[blockIdx.x * 16u + it]                = bi;
                dst[kHsTop16FbBits + blockIdx.x * 16u + it] = bb;
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                if (vi[k] == bi && bi != kHsNoId) { vb[k] = kHsNanBits; vi[k] = kHsNoId; }
            }
        }
    }
}

// Fallback phase 2: one wave per row merges `fb_blks * 16` block entries into the final exact top-16.
__global__ __launch_bounds__(32, 1)
void k_fitq_plain8_hs2_top16_fb_p2(HsWs ws,
                                   int32_t* __restrict__ out_ids,
                                   float* __restrict__ out_vals,
                                   uint32_t fb_blks) {
    constexpr uint32_t kN = kHsFbBlocks * 16u / 32u; // entries per lane
    __shared__ uint32_t s_eb[kHsFbBlocks * 16u];
    __shared__ uint32_t s_ei[kHsFbBlocks * 16u];
    const uint32_t m = blockIdx.x;
    if ((ws.need_fb[m] | ws.late_fb[m]) == 0u) return; // block-uniform
    const uint32_t lane = threadIdx.x;
    const uint32_t n    = fb_blks * 16u;
    const uint32_t* src = ws.cand_ids + static_cast<uint64_t>(m) * kHsCandCap;
    for (uint32_t k = 0u; k < kN; ++k) { // each lane only ever touches its own slots (no LDS sharing)
        const uint32_t e = lane + 32u * k;
        s_ei[e] = (e < n) ? src[e] : kHsNoId;
        s_eb[e] = (e < n) ? src[kHsTop16FbBits + e] : kHsNanBits;
    }
    int32_t* oi = out_ids + static_cast<uint64_t>(m) * 16u;
    float*   ov = out_vals + static_cast<uint64_t>(m) * 16u;
    for (uint32_t it = 0u; it < 16u; ++it) {
        uint32_t bb = kHsNanBits, bi = kHsNoId;
        for (uint32_t k = 0u; k < kN; ++k) hs_argmax_merge(bb, bi, s_eb[lane + 32u * k], s_ei[lane + 32u * k]);
        hs_wave_argmax(bb, bi);
        bb = static_cast<uint32_t>(__shfl(static_cast<int>(bb), 0));
        bi = static_cast<uint32_t>(__shfl(static_cast<int>(bi), 0));
        if (lane == 0u) {
            oi[it] = (bi == kHsNoId) ? 0 : static_cast<int32_t>(bi);
            ov[it] = (bi == kHsNoId) ? -3.0e38f : __uint_as_float(bb);
        }
        if (bi != kHsNoId) {
            for (uint32_t k = 0u; k < kN; ++k) {
                if (s_ei[lane + 32u * k] == bi) { s_eb[lane + 32u * k] = kHsNanBits; s_ei[lane + 32u * k] = kHsNoId; }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 4-bit WMMA Top-16 approximate screen + top-64 exact Plain8 rescore (for DFlash2 M=1..16).
// Reuses `q4`, `gs16`, `s_row`, and `ws.u_buf` + `ws.cand_ids`; ZERO extra weight VRAM and HipGraph-safe.
// ---------------------------------------------------------------------------------------------------------------
// P23 `kNT` (`MAGNETO_FITQ_HS_OPT_P23`): non-temporal `q4` / `gs16` streaming, see `hs_ld_u4` (0-bit-diff).
template <bool kNT = false>
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_top16_wmma(const HsScreenArgs args) {
    __shared__ uint4    s_q[8][16][4];
    __shared__ uint16_t s_gs[8][16][4];
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16];
    __shared__ __attribute__((aligned(16))) float s_scal[2][16];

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
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsumT[g][m] = (m < Mact && g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    if (tid < 32u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();

    const uint4*    qv    = reinterpret_cast<const uint4*>(args.q4);
    const uint16_t* g16   = args.gs16;
    const bool      a_ok  = l_idx < Mact;
    const uint4*    a_row = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * K);
    const uint32_t  nch   = G >> 2;
    const uint32_t  tstr  = gridDim.x * 128u;
    const uint32_t  ld_r  = lane >> 2;
    const uint32_t  ld_g  = lane & 3u;
    const uint32_t  qsw   = (l_idx >> 1) & 3u;

    auto load_chunk = [&](HsWmmaPrefetch& p, uint32_t rt, uint32_t c) {
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t rr  = rt + it * 8u + ld_r;
            const bool     ok  = rr < V;
            const uint64_t idx = static_cast<uint64_t>(ok ? rr : 0u) * G + c * 4u + ld_g;
            p.q[it]  = ok ? hs_ld_u4<kNT>(qv + idx) : make_uint4(0u, 0u, 0u, 0u);
            p.gs[it] = ok ? hs_ld_u16<kNT>(g16 + idx) : 0u;
        }
        #pragma unroll
        for (uint32_t gq = 0u; gq < 4u; ++gq) {
            p.a[gq] = a_ok ? a_row[(c * 4u + gq) * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    uint32_t r0 = (blockIdx.x * 8u + wave) * 16u;
    HsWmmaPrefetch pf{};
    if (r0 < V) load_chunk(pf, r0, 0u);

    constexpr uint32_t kM = 0x0F0F0F0Fu;
    for (; r0 < V; r0 += tstr) {
        const uint32_t r    = r0 + l_idx;
        const bool     r_ok = r < V;
        const float    sr   = r_ok ? __half2float(__ushort_as_half(args.s_row[r])) : 0.0f;

        float acc[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] = 0.0f;

        for (uint32_t c = 0u; c < nch; ++c) {
            #pragma unroll
            for (uint32_t it = 0u; it < 2u; ++it) {
                const uint32_t rw = it * 8u + ld_r;
                s_q[wave][rw][ld_g ^ ((rw >> 1) & 3u)] = pf.q[it];
                s_gs[wave][rw][ld_g]                   = static_cast<uint16_t>(pf.gs[it]);
            }
            hs_wave_lds_fence();
            const uint4 av[4] = {pf.a[0], pf.a[1], pf.a[2], pf.a[3]};

            {
                const bool     more = (c + 1u) < nch;
                const uint32_t nr0  = more ? r0 : (r0 + tstr);
                const uint32_t nc   = more ? (c + 1u) : 0u;
                if (nr0 < V) load_chunk(pf, nr0, nc);
            }

            #pragma unroll
            for (uint32_t gl = 0u; gl < 4u; ++gl) {
                const uint32_t g  = c * 4u + gl;
                const uint4    w  = s_q[wave][l_idx][gl ^ qsw];
                const uint32_t gs = static_cast<uint32_t>(s_gs[wave][l_idx][gl]);
                const uint32_t w0 = k_half ? w.z : w.x;
                const uint32_t w1 = k_half ? w.w : w.y;
                v8i32 sd = {0, 0, 0, 0, 0, 0, 0, 0};
                sd = fitq_wmma_i32_iu8(make_uint2(av[gl].x, av[gl].y), make_uint2(w0 & kM, (w0 >> 4) & kM), sd);
                sd = fitq_wmma_i32_iu8(make_uint2(av[gl].z, av[gl].w), make_uint2(w1 & kM, (w1 >> 4) & kM), sd);

                const float4 gA = *reinterpret_cast<const float4*>(&s_gsumT[g][k_half * 8u]);
                const float4 gB = *reinterpret_cast<const float4*>(&s_gsumT[g][k_half * 8u + 4u]);
                const float  gsum[8] = {gA.x, gA.y, gA.z, gA.w, gB.x, gB.y, gB.z, gB.w};
                const float  lo_f = static_cast<float>(gs & 0xFFu);
                const float  sp_f = static_cast<float>(gs >> 8);
                const float  spk  = sp_f * kHsInv15;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[j] += (lo_f * gsum[j] + spk * static_cast<float>(sd[j]));
                }
            }
        }

        const float4 c0 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u]);
        const float4 c1 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u + 4u]);
        const float4 d0 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u]);
        const float4 d1 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u + 4u]);
        const float scm[8]   = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const float sum_m[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t m = k_half * 8u + j;
            if (m < Mact && r_ok) {
                const float D   = acc[j] - 128.0f * sum_m[j];
                const float val = (scm[j] * sr) * D;
                args.u_buf[static_cast<uint64_t>(m) * args.Vp + r] = ink_isfinite(val) ? val : -__builtin_inff();
            }
        }
    }
}

template <bool kNT = false>
__global__ __launch_bounds__(256, 3)
void k_fitq_plain8_hs_top16_wmma_p25(const HsScreenArgs args) {
    __shared__ uint4 s_q[8][16][4];
    __shared__ __attribute__((aligned(16))) float s_gsumT[kHsGMax / 4u][16];
    __shared__ __attribute__((aligned(16))) float s_scal[2][16];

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
        const uint32_t g = i >> 4;
        const uint32_t m = i & 15u;
        s_gsumT[g][m] = (m < Mact && g < G) ? args.a_gsum[m * kHsGMax + g] : 0.0f;
    }
    if (tid < 32u) {
        const uint32_t f = tid >> 4;
        const uint32_t m = tid & 15u;
        s_scal[f][m] = (m < Mact) ? args.m_scal[f * 16u + m] : 0.0f;
    }
    lds_barrier();

    const uint4*    qv    = reinterpret_cast<const uint4*>(args.q4);
    const uint16_t* g16   = args.gs16;
    const bool      gs_a8 = ((reinterpret_cast<uintptr_t>(g16) & 7u) == 0u);
    const bool      a_ok  = l_idx < Mact;
    const uint4*    a_row = reinterpret_cast<const uint4*>(args.a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * K);
    const uint32_t  nch   = G >> 2;
    const uint32_t  tstr  = gridDim.x * 128u;
    const uint32_t  ld_r  = lane >> 2;
    const uint32_t  ld_g  = lane & 3u;
    const uint32_t  qsw   = (l_idx >> 1) & 3u;

    auto load_q_chunk = [&](uint4 (&pq)[2], uint32_t rt, uint32_t c) {
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t rr  = rt + it * 8u + ld_r;
            const bool     ok  = rr < V;
            const uint64_t idx = static_cast<uint64_t>(ok ? rr : 0u) * G + c * 4u + ld_g;
            pq[it] = ok ? hs_ld_u4<kNT>(qv + idx) : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    uint32_t r0 = (blockIdx.x * 8u + wave) * 16u;
    uint4 pf_q[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    if (r0 < V) load_q_chunk(pf_q, r0, 0u);

    constexpr uint32_t kM = 0x0F0F0F0Fu;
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

            uint32_t gs_arr[4] = {0u, 0u, 0u, 0u};
            if (r_ok) {
                const uint64_t gs_base = rr * G + c * 4u;
                if (gs_a8) {
                    const uint2 gs4 = *reinterpret_cast<const uint2*>(g16 + gs_base);
                    gs_arr[0] = gs4.x & 0xFFFFu;
                    gs_arr[1] = gs4.x >> 16;
                    gs_arr[2] = gs4.y & 0xFFFFu;
                    gs_arr[3] = gs4.y >> 16;
                } else {
                    #pragma unroll
                    for (uint32_t gl = 0u; gl < 4u; ++gl) gs_arr[gl] = static_cast<uint32_t>(g16[gs_base + gl]);
                }
            }

            #pragma unroll
            for (uint32_t gp = 0u; gp < 2u; ++gp) {
                const uint32_t g0_idx = c * 4u + gp * 2u;
                const uint32_t g1_idx = g0_idx + 1u;
                const uint4    wA     = s_q[wave][l_idx][(gp * 2u) ^ qsw];
                const uint4    wB     = s_q[wave][l_idx][(gp * 2u + 1u) ^ qsw];
                const uint4    a0     = a_ok ? a_row[g0_idx * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
                const uint4    a1     = a_ok ? a_row[g1_idx * 2u + k_half] : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t wA0    = k_half ? wA.z : wA.x;
                const uint32_t wA1    = k_half ? wA.w : wA.y;
                const uint32_t wB0    = k_half ? wB.z : wB.x;
                const uint32_t wB1    = k_half ? wB.w : wB.y;
                v8i32 sd0 = {0, 0, 0, 0, 0, 0, 0, 0};
                v8i32 sd1 = {0, 0, 0, 0, 0, 0, 0, 0};
                sd0 = fitq_wmma_i32_iu8(make_uint2(a0.x, a0.y), make_uint2(wA0 & kM, (wA0 >> 4) & kM), sd0);
                sd1 = fitq_wmma_i32_iu8(make_uint2(a1.x, a1.y), make_uint2(wB0 & kM, (wB0 >> 4) & kM), sd1);
                sd0 = fitq_wmma_i32_iu8(make_uint2(a0.z, a0.w), make_uint2(wA1 & kM, (wA1 >> 4) & kM), sd0);
                sd1 = fitq_wmma_i32_iu8(make_uint2(a1.z, a1.w), make_uint2(wB1 & kM, (wB1 >> 4) & kM), sd1);

                const uint32_t gs0 = gs_arr[gp * 2u];
                const uint32_t gs1 = gs_arr[gp * 2u + 1u];
                const float4 gA0 = *reinterpret_cast<const float4*>(&s_gsumT[g0_idx][k_half * 8u]);
                const float4 gB0 = *reinterpret_cast<const float4*>(&s_gsumT[g0_idx][k_half * 8u + 4u]);
                const float4 gA1 = *reinterpret_cast<const float4*>(&s_gsumT[g1_idx][k_half * 8u]);
                const float4 gB1 = *reinterpret_cast<const float4*>(&s_gsumT[g1_idx][k_half * 8u + 4u]);
                const float gsum0[8] = {gA0.x, gA0.y, gA0.z, gA0.w, gB0.x, gB0.y, gB0.z, gB0.w};
                const float gsum1[8] = {gA1.x, gA1.y, gA1.z, gA1.w, gB1.x, gB1.y, gB1.z, gB1.w};
                const float lo0 = static_cast<float>(gs0 & 0xFFu);
                const float sp0 = static_cast<float>(gs0 >> 8) * kHsInv15;
                const float lo1 = static_cast<float>(gs1 & 0xFFu);
                const float sp1 = static_cast<float>(gs1 >> 8) * kHsInv15;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[j] += (lo0 * gsum0[j] + sp0 * static_cast<float>(sd0[j]));
                    acc[j] += (lo1 * gsum1[j] + sp1 * static_cast<float>(sd1[j]));
                }
            }
        }

        const float sr = r_ok ? __half2float(__ushort_as_half(args.s_row[r])) : 0.0f;
        const float4 c0 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u]);
        const float4 c1 = *reinterpret_cast<const float4*>(&s_scal[0][k_half * 8u + 4u]);
        const float4 d0 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u]);
        const float4 d1 = *reinterpret_cast<const float4*>(&s_scal[1][k_half * 8u + 4u]);
        const float scm[8]   = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const float sum_m[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t m = k_half * 8u + j;
            if (m < Mact && r_ok) {
                const float D   = acc[j] - 128.0f * sum_m[j];
                const float val = (scm[j] * sr) * D;
                args.u_buf[static_cast<uint64_t>(m) * args.Vp + r] = ink_isfinite(val) ? val : -__builtin_inff();
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_top16_pick(HsWs ws, uint32_t V, uint32_t Vp) {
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
    const uint32_t nvec = (V + 3u) >> 2;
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
            if (rr < V) push2(__float_as_uint(uu[e]), rr);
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
        const bool take_b = ink_argmax_better(__uint_as_float(vb), ib, __uint_as_float(va), ia);
        uint32_t mv = take_b ? vb : va;
        uint32_t mi = take_b ? ib : ia;
        uint32_t ms = take_b ? (256u + tid) : tid;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t ov = __shfl_xor(mv, off);
            const uint32_t oi = __shfl_xor(mi, off);
            const uint32_t os = __shfl_xor(ms, off);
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

__global__ __launch_bounds__(1024, 1)
void k_fitq_plain8_hs_top16_rescore(const int8_t* __restrict__ a_i8,
                                    const float* __restrict__ amax_f32,
                                    const int32_t* __restrict__ sum_a_i32,
                                    const uint8_t* __restrict__ p8_u8,
                                    const uint16_t* __restrict__ s_row_f16,
                                    HsWs ws,
                                    int32_t* __restrict__ out_ids,
                                    float* __restrict__ out_vals,
                                    uint32_t V,
                                    uint32_t K,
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
        s_id[tid] = (tid < num_cands) ? src_ids[tid]  : kHsNoId;
    }
    lds_barrier();

    // 256-element parallel bitonic sort (descending by score, ascending by id on ties).
    for (uint32_t k = 2u; k <= 256u; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            if (tid < 256u) {
                const uint32_t ixj = tid ^ j;
                if (ixj > tid) {
                    const uint32_t bt  = s_vb[tid], it  = s_id[tid];
                    const uint32_t bo  = s_vb[ixj], io  = s_id[ixj];
                    const bool o_better = ink_argmax_better(__uint_as_float(bo), io, __uint_as_float(bt), it);
                    const bool desc = ((tid & k) == 0u);
                    if ((desc && o_better) || (!desc && !o_better)) {
                        s_vb[tid] = bo; s_id[tid] = io;
                        s_vb[ixj] = bt; s_id[ixj] = it;
                    }
                }
            }
            lds_barrier();
        }
    }

    // Exact Plain8 rescore of top-64 unique 4-bit candidates across 32 waves (2 candidates/wave).
    const uint32_t k16    = K >> 4;
    const uint4*   a_row  = reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(m) * K);
    const float    tok_s  = hs_exact_tok_s(amax_f32[m]);
    const int32_t  suma_m = sum_a_i32[m];
    for (uint32_t c = wave; c < kHsTop16Rescore; c += 32u) {
        const uint32_t id = s_id[c];
        uint32_t       eb = kHsNanBits;
        if (id < V) {
            const uint4*  w_row = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(id) * K);
            const int32_t tot   = hs_p8_dot_wave(w_row, a_row, k16, lane);
            const float   sr    = __half2float(__ushort_as_half(s_row_f16[id]));
            eb = __float_as_uint(hs_exact_logit(tot, suma_m, tok_s, sr));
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
        int32_t*  oi = out_ids  + static_cast<uint64_t>(m) * 16u;
        float*    ov = out_vals + static_cast<uint64_t>(m) * 16u;
        #pragma unroll
        for (uint32_t it = 0u; it < 16u; ++it) {
            const bool pickB = ink_argmax_better(__uint_as_float(vbB), idB, __uint_as_float(vbA), idA);
            uint32_t bb = pickB ? vbB : vbA;
            uint32_t bi = pickB ? idB : idA;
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

// ---------------------------------------------------------------------------------------------------------------
// Seed eval: rescore the per-block seeds with the EXACT formula (8 seeds per block, 1 per wave); per-eval-block best
// -> `eval_bits/eval_ids`. Block (0, m) also resets the per-row counters / flags.
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_eval_seeds(const int8_t* __restrict__ a_i8,
                                 const float* __restrict__ amax_f32,
                                 const int32_t* __restrict__ sum_a_i32,
                                 const uint8_t* __restrict__ p8_u8,
                                 const uint16_t* __restrict__ s_row_f16,
                                 HsWs ws,
                                 uint32_t nb,
                                 uint32_t nbe,
                                 uint32_t K) {
    __shared__ uint32_t s_b[8];
    __shared__ uint32_t s_i[8];
    if (blockIdx.x >= nbe) return; // block-uniform (bumped grid blocks)
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float amax_m  = amax_f32[m];
    const bool  ok      = hs_amax_ok(amax_m);
    if (blockIdx.x == 0u && tid == 0u) {
        ws.cand_cnt[m] = 0u;
        ws.need_fb[m]  = ok ? 0u : 1u;
        ws.late_fb[m]  = 0u;
        // [P17-W1] NaN seed == "no valid seed": the pruned fallback then scans every row. `k_fitq_plain8_hs_filter` block
        // 0 overwrites it with the real exact seed (a later launch) only when the seed is valid.
        ws.seed_bits[m] = kHsNanBits;
        ws.seed_uid[m]  = kHsNoId;
    }
    uint32_t bits = kHsNanBits;
    uint32_t uid  = kHsNoId;
    const uint32_t s = blockIdx.x * 8u + wave;
    if (ok && s < nb) {
        const uint32_t id = ws.seed_ids[m * kHsSeedCap + s];
        if (id != kHsNoId) { // wave-uniform
            const uint4* a_row = reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(m) * K);
            const uint4* w_row = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(id) * K);
            const int32_t tot  = hs_p8_dot_wave(w_row, a_row, K >> 4, lane);
            const float   sr   = __half2float(__ushort_as_half(s_row_f16[id]));
            bits = __float_as_uint(hs_exact_logit(tot, sum_a_i32[m], hs_exact_tok_s(amax_m), sr));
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

// ---------------------------------------------------------------------------------------------------------------
// [P30] TP = 2 cross-rank seed-threshold exchange (`MAGNETO_FITQ_HS_P2P_SEED_P30`, contract in the header; FITQ twin of
// `k_exl3_hs_p2p_seed_max`). ONE wave32 (`dim3(1) x dim3(32)`, no LDS, no barrier) between `k_fitq_plain8_hs_eval_seeds`
// and `k_fitq_plain8_hs_filter` of the chunk:
//   1. lane m < mc: local exact seed `(bb, bi)` = `hs_argmax_merge` of `eval_bits / eval_ids[m][0 .. nbe)`. The merge is a strict
//      total order on valid (value, id) pairs, so `bb` is bit-identical to the filter's `hs_wave_argmax` seed `s_sb`.
//   2. epoch `seq = ++seq_dev` (device-side), slot = seq & 1 (ping-pong).
//   3. posted P2P write of the per-row local seed bits (NaN for fallback / invalid rows) into the peer's `local_seed_buf[slot]`,
//      SYSTEM release fence, SYSTEM release store `peer_flag[slot] = seq` (lane 0).
//   4. lane 0 polls `local_flag[slot]` (relaxed SYSTEM loads, `s_sleep(1)` every 64th poll after the first 64) while < seq, at
//      most `spin_limit` polls; the peer payload is trusted only if the flag equals seq EXACTLY; then one SYSTEM acquire fence.
//   5. `thr_bits[m]` (= spare words 16..31 of the `seed_bits` slot) = the peer value iff (peer acknowledged && local seed valid &&
//      peer finite && peer > local as IEEE floats), else the local `bb`.
// Only this kernel uses SYSTEM-scope fences / atomics; it is a communication kernel, not a compute kernel.
constexpr uint64_t kHsP2PSpinDefault = 200000000ull;
constexpr uint32_t kHsThrWordOff     = kHsRows;  // threshold bits live at seed_bits[16 + m] (64 B data in a 256 B slot)

struct HsP2PSeedArgs {
    const uint32_t* need_fb;        // [16]
    const uint32_t* eval_bits;      // [16][kHsEvalCap]
    const uint32_t* eval_ids;       // [16][kHsEvalCap]
    uint32_t*       thr_bits;       // [16] output threshold bits (ws.seed_bits + kHsThrWordOff)
    uint32_t*       local_seed_buf; // [2][max_rows] written by the peer
    uint32_t*       peer_seed_buf;  // [2][max_rows] the peer's local_seed_buf
    uint64_t*       local_flag;     // [2] written by the peer
    uint64_t*       peer_flag;      // [2] the peer's local_flag
    uint64_t*       seq_dev;        // [1] own epoch counter
    uint64_t        spin_limit;     // 0 = kHsP2PSpinDefault
    uint32_t        max_rows;       // slot stride of the seed buffers (>= mc)
    uint32_t        mc;             // rows of this chunk (<= kHsRows, <= max_rows)
    uint32_t        nbe;            // eval blocks per row (<= kHsEvalCap)
};

__global__ __launch_bounds__(32)
void k_fitq_plain8_hs_p2p_seed_max(const HsP2PSeedArgs a) {
    const uint32_t lane = threadIdx.x;
    const uint32_t mc   = a.mc;

    // (1) local best exact seed of row `lane` (same entries the filter merges)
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

    // (2) device-side epoch (HipGraph-replay invariant), broadcast from lane 0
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

    // (3) posted P2P payload write + SYSTEM release flag
    if (lane < mc) a.peer_seed_buf[s_base + lane] = send_bits;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");  // "" = system scope
#else
    __threadfence_system();
#endif
    if (lane == 0u) __hip_atomic_store(a.peer_flag + slot, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

    // (4) bounded SYSTEM poll (lane 0) + acquire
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
                got_peer = 0u;  // timeout: graceful fallback to the local seed
                break;
            }
            f = __hip_atomic_load(a.local_flag + slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        if (f != seq) got_peer = 0u;  // older (timeout) or NEWER (desynchronized peer) epoch: never trust that payload
    }
    got_peer = static_cast<uint32_t>(__shfl(static_cast<int>(got_peer), 0));
    if (got_peer != 0u) {
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");  // "" = system scope
#else
        __threadfence_system();
#endif
    }

    // (5) threshold: strict IEEE float `>` (raw uint32 order is inverted for negative floats)
    if (lane < mc) {
        uint32_t fbits = bb;
        if (got_peer != 0u && local_ok) {
            const uint32_t pbits = __hip_atomic_load(a.local_seed_buf + s_base + lane, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const float    pval  = __uint_as_float(pbits);
            if (ink_isfinite(pval) && (pval > lval)) fbits = pbits;
        }
        a.thr_bits[lane] = fbits;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Pass 2 filter: merge eval blocks -> exact seed best; vectorized float4 scan of `u_buf[m]`; every row with
// `!(u_r < seed_best_val)` (ties, +-0, NaN, inf included) is appended to `cand_ids[m]` (wave-ballot coalesced atomic).
// `need_fb` is READ-ONLY here and `late_fb` WRITE-ONLY here, so the early return is block-uniform.
// [P30] `use_thr != 0` (cross-rank exchange active for this chunk): the candidate predicate uses the exchanged threshold
// `ws.seed_bits[kHsThrWordOff + m]` (>= the local seed, written by `k_fitq_plain8_hs_p2p_seed_max`) instead of the local seed;
// the LOCAL seed is still what `seed_bits / seed_uid` record (rescore merge + pruned fallback) and what decides `late_fb` on an
// invalid seed. `use_thr == 0`: unchanged.
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_filter(HsWs ws, uint32_t V, uint32_t Vp, uint32_t nbe, uint32_t use_thr) {
    __shared__ uint32_t s_sb;
    __shared__ uint32_t s_si;
    const uint32_t m = blockIdx.y;
    if (ws.need_fb[m] != 0u) return; // block-uniform: no writer during this kernel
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
            hs_argmax_merge(bb, bi, ws.eval_bits[m * kHsEvalCap + lane + 32u], ws.eval_ids[m * kHsEvalCap + lane + 32u]);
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
    if (sid == kHsNoId || !ink_isfinite(seed_val)) { // block-uniform
        if (tid == 0u) ws.late_fb[m] = 1u;
        return;
    }
    if (blockIdx.x == 0u && tid == 0u) {
        ws.seed_bits[m] = sbits;
        ws.seed_uid[m]  = sid;
    }
    // [P30] candidate threshold (the non-finite guard never fires: `k_fitq_plain8_hs_p2p_seed_max` stores `sbits` or a finite
    // larger value). Block-uniform: one load of a stream-ordered value written by the previous launch.
    float thr_val = seed_val;
    if (use_thr != 0u) {
        const float f = __uint_as_float(ws.seed_bits[kHsThrWordOff + m]);
        thr_val       = ink_isfinite(f) ? f : seed_val;
    }

    const float4*  ub   = reinterpret_cast<const float4*>(ws.u_buf + static_cast<uint64_t>(m) * Vp);
    uint32_t*      cand = ws.cand_ids + m * kHsCandCap;
    const uint32_t nvec = Vp >> 2;
    const uint32_t tw   = gridDim.x * 8u;
    const uint32_t wg   = blockIdx.x * 8u + wave;
    for (uint32_t base = wg * 32u; base < nvec; base += tw * 32u) { // wave-uniform trip count
        const uint32_t idx   = base + lane;
        const bool     valid = idx < nvec;
        const float4   u4    = valid ? ub[idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float    uu[4] = {u4.x, u4.y, u4.z, u4.w};
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t rr   = idx * 4u + e;
            const bool     pred = valid && (rr < V) && !(uu[e] < thr_val);
            const uint32_t mask = static_cast<uint32_t>(__ballot(pred ? 1 : 0));
            if (mask != 0u) { // wave-uniform
                const uint32_t cnt = static_cast<uint32_t>(__popc(mask));
                uint32_t slot0 = 0u;
                if (lane == 0u) slot0 = atomicAdd(&ws.cand_cnt[m], cnt);
                slot0 = static_cast<uint32_t>(__shfl(static_cast<int>(slot0), 0));
                const uint32_t slot = slot0 + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                if (pred && slot < kHsCandCap) cand[slot] = rr;
                if (lane == 0u && slot0 + cnt > kHsCandCap) ws.late_fb[m] = 1u;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Rescore: exact rescore of every candidate (+ the exact seed) with 32 waves per token row; writes the result.
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(1024, 1)
void k_fitq_plain8_hs_rescore(const int8_t* __restrict__ a_i8,
                              const float* __restrict__ amax_f32,
                              const int32_t* __restrict__ sum_a_i32,
                              const uint8_t* __restrict__ p8_u8,
                              const uint16_t* __restrict__ s_row_f16,
                              HsWs ws,
                              int32_t* __restrict__ out_ids,
                              uint32_t* __restrict__ out_vals_u32,
                              uint32_t K) {
    __shared__ uint32_t s_b[32];
    __shared__ uint32_t s_i[32];
    const uint32_t m = blockIdx.x;
    if ((ws.need_fb[m] | ws.late_fb[m]) != 0u) return; // block-uniform: flags are stable in this kernel
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k16  = K >> 4;

    const uint4*  a_row   = reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(m) * K);
    const float   tok_s   = hs_exact_tok_s(amax_f32[m]);
    const int32_t suma_m  = sum_a_i32[m];
    const uint32_t cnt    = (ws.cand_cnt[m] < kHsCandCap) ? ws.cand_cnt[m] : kHsCandCap;

    uint32_t bits = kHsNanBits;
    uint32_t uid  = kHsNoId;
    for (uint32_t c = wave; c < cnt; c += 32u) { // wave-uniform
        const uint32_t id  = ws.cand_ids[m * kHsCandCap + c];
        const uint4* w_row = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(id) * K);
        const int32_t tot  = hs_p8_dot_wave(w_row, a_row, k16, lane);
        const float   sr   = __half2float(__ushort_as_half(s_row_f16[id]));
        hs_argmax_merge(bits, uid, __float_as_uint(hs_exact_logit(tot, suma_m, tok_s, sr)), id);
    }
    if (lane == 0u) {
        s_b[wave] = bits;
        s_i[wave] = uid;
    }
    lds_barrier();
    if (wave == 0u) {
        uint32_t bb = s_b[lane];
        uint32_t bi = s_i[lane];
        hs_argmax_merge(bb, bi, ws.seed_bits[m], ws.seed_uid[m]); // the exact seed is always a candidate
        hs_wave_argmax(bb, bi);
        if (lane == 0u) {
            out_ids[m]      = (bi == kHsNoId) ? 0 : static_cast<int32_t>(bi);
            out_vals_u32[m] = (bi == kHsNoId) ? kHsNanBits : bb;
        }
    }
}

// Unsupported shape (`K % 32 != 0`, `K > kFitqPlain8HsMaxK`, no table): force the exact fallback for all rows.
__global__ __launch_bounds__(32, 1)
void k_fitq_plain8_hs_force_fallback(HsWs ws, uint32_t M) {
    const uint32_t t = threadIdx.x;
    if (t < M) {
        ws.need_fb[t]   = 1u;
        ws.late_fb[t]   = 0u;
        ws.seed_bits[t] = kHsNanBits; // [P17-W1] no screen ran: the fallback must not prune on a stale `u_buf` / seed
        ws.seed_uid[t]  = kHsNoId;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Exact device-side fallback over the whole vocabulary for flagged rows (instant no-op when no row is flagged).
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_fallback_p1(const int8_t* __restrict__ a_i8,
                                  const float* __restrict__ amax_f32,
                                  const int32_t* __restrict__ sum_a_i32,
                                  const uint8_t* __restrict__ p8_u8,
                                  const uint16_t* __restrict__ s_row_f16,
                                  HsWs ws,
                                  uint32_t V,
                                  uint32_t Vp,
                                  uint32_t K) {
    const uint32_t m = blockIdx.y;
    if ((ws.need_fb[m] | ws.late_fb[m]) == 0u) return; // block-uniform
    // [P17-W1] Candidate-list overflow (`late_fb`) is the common trigger (a shard whose maximum sits in the bulk of the
    // logit distribution): the screen's `u_buf` is complete and the exact seed valid, so rows with `u < seed` are
    // skipped (exact, see `hs_pruned_block_argmax`). With a NaN seed (need_fb / invalid seed / no screen) nothing is
    // pruned and this is the original exact full-vocabulary scan.
    uint32_t bb, bi;
    hs_pruned_block_argmax(a_i8 + static_cast<uint64_t>(m) * K, amax_f32[m], sum_a_i32[m], p8_u8, s_row_f16,
                           ws.u_buf + static_cast<uint64_t>(m) * Vp, __uint_as_float(ws.seed_bits[m]), V, K,
                           gridDim.x, bb, bi);
    if (threadIdx.x == 0u) {
        ws.fb_bits[m * kHsFbBlocks + blockIdx.x] = bb;
        ws.fb_uid[m * kHsFbBlocks + blockIdx.x]  = bi;
    }
}

// P25 (`MAGNETO_FITQ_HS_DEDUP_P25`): Cross-token deduplicated fallback scan (`mc = 2..16`).
// Each active candidate vocab row `r` (`u[m, r] >= seed[m]` for any token `m` in `active_fb_mask`) reads
// `p8_u8[r]` ONCE across all active tokens in `r_mask` (up to `mc`x HBM bandwidth savings, PRIV=0, 0-bit-diff).
template <uint32_t kMaxNR>
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_hs_fallback_dedup_p1(const int8_t* __restrict__ a_i8,
                                        const float* __restrict__ amax_f32,
                                        const int32_t* __restrict__ sum_a_i32,
                                        const uint8_t* __restrict__ p8_u8,
                                        const uint16_t* __restrict__ s_row_f16,
                                        HsWs ws,
                                        uint32_t V,
                                        uint32_t Vp,
                                        uint32_t K,
                                        uint32_t mc,
                                        uint32_t row_off = 0u) {
    __shared__ uint32_t s_active_mask;
    __shared__ float    s_seed[kMaxNR];
    __shared__ float    s_tok_s[kMaxNR];
    __shared__ int32_t  s_suma[kMaxNR];
    __shared__ uint32_t s_bb[8][kMaxNR];
    __shared__ uint32_t s_bi[8][kMaxNR];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid == 0u) s_active_mask = 0u;
    lds_barrier();
    if (tid < kMaxNR) {
        const uint32_t ridx = row_off + tid;
        if (tid < mc && (ws.need_fb[ridx] | ws.late_fb[ridx]) != 0u) {
            s_seed[tid]  = __uint_as_float(ws.seed_bits[ridx]);
            s_tok_s[tid] = hs_exact_tok_s(amax_f32[ridx]);
            s_suma[tid]  = sum_a_i32[ridx];
            atomicOr(&s_active_mask, 1u << tid);
        } else {
            s_seed[tid]  = 0.0f;
            s_tok_s[tid] = 0.0f;
            s_suma[tid]  = 0;
        }
    }
    lds_barrier();

    const uint32_t active_mask = s_active_mask;
    if (active_mask == 0u) return; // block-uniform no-op when all rows certified

    uint32_t bb[kMaxNR];
    uint32_t bi[kMaxNR];
    #pragma unroll
    for (uint32_t m = 0u; m < kMaxNR; ++m) {
        bb[m] = kHsNanBits;
        bi[m] = kHsNoId;
    }

    const uint32_t k16          = K >> 4;
    const uint32_t chunk_stride = gridDim.x * 8u * 32u;
    for (uint32_t base = (blockIdx.x * 8u + wave) * 32u; base < V; base += chunk_stride) {
        const uint32_t r0 = base + lane;
        uint32_t m_need_lane = 0u;
        if (r0 < V) {
            #pragma unroll
            for (uint32_t m = 0u; m < kMaxNR; ++m) {
                if ((active_mask & (1u << m)) != 0u) {
                    if (!(ws.u_buf[static_cast<uint64_t>(row_off + m) * Vp + r0] < s_seed[m])) {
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
            const uint32_t r_mask = __shfl(m_need_lane, static_cast<int>(c));
            const float    sr     = __half2float(__ushort_as_half(s_row_f16[r]));
            const uint4*   w_row  = reinterpret_cast<const uint4*>(p8_u8 + static_cast<uint64_t>(r) * K);

            int32_t acc[kMaxNR];
            #pragma unroll
            for (uint32_t m = 0u; m < kMaxNR; ++m) acc[m] = 0;

            for (uint32_t k = lane; k < k16; k += 32u) {
                const uint4 wv = w_row[k];
                #pragma unroll
                for (uint32_t m = 0u; m < kMaxNR; ++m) {
                    if ((r_mask & (1u << m)) != 0u) {
                        const uint4 av =
                            *reinterpret_cast<const uint4*>(a_i8 + static_cast<uint64_t>(row_off + m) * K + (k << 4));
                        acc[m] = hs_dot16(acc[m], av, wv);
                    }
                }
            }

            #pragma unroll
            for (uint32_t m = 0u; m < kMaxNR; ++m) {
                if ((r_mask & (1u << m)) != 0u) {
                    int32_t tot = acc[m];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor(tot, off);
                    const float logit = hs_exact_logit(tot, s_suma[m], s_tok_s[m], sr);
                    hs_argmax_merge(bb[m], bi[m], __float_as_uint(logit), r);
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

    if (wave == 0u && lane < mc && (active_mask & (1u << lane)) != 0u) {
        uint32_t best_b = s_bb[0][lane];
        uint32_t best_i = s_bi[0][lane];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(best_b, best_i, s_bb[w][lane], s_bi[w][lane]);
        ws.fb_bits[(row_off + lane) * kHsFbBlocks + blockIdx.x] = best_b;
        ws.fb_uid[(row_off + lane) * kHsFbBlocks + blockIdx.x]  = best_i;
    }
}

__global__ __launch_bounds__(128, 2)
void k_fitq_plain8_hs_fallback_p2(HsWs ws,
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
        out_ids[m]      = (fi == kHsNoId) ? 0 : static_cast<int32_t>(fi);
        out_vals_u32[m] = (fi == kHsNoId) ? kHsNanBits : fb;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Fused exact `M == 1` Plain8 GEMV + argmax (no screen table).
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_argmax_p1(const int8_t* __restrict__ a_i8,
                             const float* __restrict__ amax_f32,
                             const int32_t* __restrict__ sum_a_i32,
                             const uint8_t* __restrict__ p8_u8,
                             const uint16_t* __restrict__ s_row_f16,
                             HsArgmaxWorkspace* __restrict__ ws,
                             uint32_t N,
                             uint32_t K) {
    uint32_t bb, bi;
    hs_exact_block_argmax(a_i8, amax_f32[0], sum_a_i32[0], p8_u8, s_row_f16, N, K, gridDim.x, bb, bi);
    if (threadIdx.x == 0u) {
        ws->blk_bits[blockIdx.x] = bb;
        ws->blk_uid[blockIdx.x]  = bi;
    }
}

__global__ __launch_bounds__(256, 2)
void k_fitq_plain8_argmax_p2(const HsArgmaxWorkspace* __restrict__ ws,
                             int32_t* __restrict__ out_id,
                             float* __restrict__ out_val,
                             uint32_t num_blks) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint32_t s_b[8];
    __shared__ uint32_t s_i[8];

    uint32_t bb = kHsNanBits;
    uint32_t bi = kHsNoId;
    for (uint32_t b = tid; b < num_blks; b += 256u) hs_argmax_merge(bb, bi, ws->blk_bits[b], ws->blk_uid[b]);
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
        for (uint32_t w = 1u; w < 8u; ++w) hs_argmax_merge(fb, fi, s_b[w], s_i[w]);
        *out_id  = (fi == kHsNoId) ? 0 : static_cast<int32_t>(fi);
        *out_val = __uint_as_float((fi == kHsNoId) ? kHsNanBits : fb);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host-side launch helpers
// ---------------------------------------------------------------------------------------------------------------

// P23 `MAGNETO_FITQ_HS_OPT_P23` (default ON; `0` restores the temporal-load screen kernels): see `hs_ld_u4`. Host-read
// only (selects the kernel instantiation) => HipGraph-capture safe. Test override: -1 = env, 0 = off, 1 = on.
std::atomic<int>      g_fitq_hs_opt_p23_override{-1};
std::atomic<int>      g_fitq_hs_dedup_p25_override{-1};
std::atomic<uint64_t> g_fitq_hs_dedup_p25_screen_launches{0u};
std::atomic<uint64_t> g_fitq_hs_dedup_p25_fb_launches{0u};

} // namespace

bool fitq_hs_dedup_p25_enabled() noexcept {
    const int ov = g_fitq_hs_dedup_p25_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_HS_DEDUP_P25");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return env_on;
}

void fitq_set_hs_dedup_p25_override_for_test(int mode) {
    g_fitq_hs_dedup_p25_override.store(mode, std::memory_order_relaxed);
}

uint64_t fitq_hs_dedup_p25_screen_launches() noexcept {
    return g_fitq_hs_dedup_p25_screen_launches.load(std::memory_order_relaxed);
}

uint64_t fitq_hs_dedup_p25_fb_launches() noexcept {
    return g_fitq_hs_dedup_p25_fb_launches.load(std::memory_order_relaxed);
}

void fitq_reset_hs_p25_counters_for_test() noexcept {
    g_fitq_hs_dedup_p25_screen_launches.store(0u, std::memory_order_relaxed);
    g_fitq_hs_dedup_p25_fb_launches.store(0u, std::memory_order_relaxed);
}

// ---- [P30] MAGNETO_FITQ_HS_P2P_SEED_P30 (default 1; exactly "0" disables) -------------------------------------------------
namespace {
std::atomic<int>      g_fitq_hs_p2p_seed_p30_override{-1};
std::atomic<uint64_t> g_fitq_hs_p2p_seed_p30_launches{0u};

bool fitq_hs_p2p_seed_p30_enabled() noexcept {
    const int o = g_fitq_hs_p2p_seed_p30_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_HS_P2P_SEED_P30");
        return v != nullptr && v[0] != '\0' && v[0] != '0';  // [P30] pruned to opt-in default 0
    }();
    return env_on;
}
} // namespace

void fitq_hs_set_p2p_seed_p30_override_for_test(int v) noexcept {
    g_fitq_hs_p2p_seed_p30_override.store(v < 0 ? -1 : (v != 0 ? 1 : 0), std::memory_order_relaxed);
}
int fitq_hs_get_p2p_seed_p30_override_for_test() noexcept {
    return g_fitq_hs_p2p_seed_p30_override.load(std::memory_order_relaxed);
}
bool fitq_hs_p2p_seed_p30_active() noexcept { return fitq_hs_p2p_seed_p30_enabled(); }
uint64_t fitq_hs_p2p_seed_p30_launches_for_test() noexcept {
    return g_fitq_hs_p2p_seed_p30_launches.load(std::memory_order_relaxed);
}
void fitq_hs_reset_p2p_seed_p30_launches_for_test() noexcept {
    g_fitq_hs_p2p_seed_p30_launches.store(0u, std::memory_order_relaxed);
}

// ---- [P31W1] MAGNETO_Q4_FITQ_DF_ARGMAX_P31 (default 1; exactly "0" disables; see fitq_head_screen.hpp) ---------------------------
namespace {
std::atomic<int>      g_fitq_df_argmax_p31_override{-1};
std::atomic<uint64_t> g_fitq_df_argmax_p31_seed_launches{0u};
// The armed DFlash2-head scope of the enqueueing thread. Host-only state (the amdgcn device pass has no TLS and never executes the
// host functions reading it), exactly like the mHC tail scopes of qwen4_mhc.hip.
#if defined(__HIP_DEVICE_COMPILE__)
bool g_fitq_df_argmax_p31_scope = false;
#else
thread_local bool g_fitq_df_argmax_p31_scope = false;
#endif
} // namespace

bool fitq_df_argmax_p31_enabled() noexcept {
    const int o = g_fitq_df_argmax_p31_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool env_on = fitq_df_argmax_p31_parse(std::getenv("MAGNETO_Q4_FITQ_DF_ARGMAX_P31"));
    return env_on;
}
void fitq_set_df_argmax_p31_override_for_test(int v) noexcept {
    g_fitq_df_argmax_p31_override.store(v < 0 ? -1 : (v != 0 ? 1 : 0), std::memory_order_relaxed);
}
int fitq_get_df_argmax_p31_override_for_test() noexcept {
    return g_fitq_df_argmax_p31_override.load(std::memory_order_relaxed);
}
uint64_t fitq_df_argmax_p31_seed_launches_for_test() noexcept {
    return g_fitq_df_argmax_p31_seed_launches.load(std::memory_order_relaxed);
}
void fitq_reset_df_argmax_p31_seed_launches_for_test() noexcept {
    g_fitq_df_argmax_p31_seed_launches.store(0u, std::memory_order_relaxed);
}
// ---- [P33] MAGNETO_FITQ_HS_2BIT_WMMA_P33 (default 1; exactly "0" disables; see fitq_head_screen.hpp) ---------------------------
std::atomic<int>      g_fitq_hs_2bit_wmma_p33_override{-1};
std::atomic<uint64_t> g_fitq_hs_2bit_wmma_p33_launches{0u};
std::mutex                      g_hs2_p33_mu;
std::unordered_set<const void*> g_hs2_p33_built;

bool fitq_hs_2bit_wmma_p33_enabled() noexcept {
    const int o = g_fitq_hs_2bit_wmma_p33_override.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const bool env_on = fitq_hs_2bit_wmma_p33_parse(std::getenv("MAGNETO_FITQ_HS_2BIT_WMMA_P33"));
    return env_on;
}
void fitq_hs_set_2bit_wmma_p33_override_for_test(int v) noexcept {
    g_fitq_hs_2bit_wmma_p33_override.store(v < 0 ? -1 : (v != 0 ? 1 : 0), std::memory_order_relaxed);
}
int fitq_hs_get_2bit_wmma_p33_override_for_test() noexcept {
    return g_fitq_hs_2bit_wmma_p33_override.load(std::memory_order_relaxed);
}
uint64_t fitq_hs_2bit_wmma_p33_launches_for_test() noexcept {
    return g_fitq_hs_2bit_wmma_p33_launches.load(std::memory_order_relaxed);
}
void fitq_hs_reset_2bit_wmma_p33_launches_for_test() noexcept {
    g_fitq_hs_2bit_wmma_p33_launches.store(0u, std::memory_order_relaxed);
}

// Tail layout inside q4_bytes: [q4: align256(V*K/2)] [q2: align256(V*K/4)] [beta2: align256(V*16)].
// True iff `q4_data` was built with a tail (launch_fitq_plain8_hs_build while P33 was on).
bool hs2_p33_lookup_tail(const void* q4_data, uint32_t V, uint32_t K, const void*& q2_out, const void*& beta2_out) {
    q2_out    = nullptr;
    beta2_out = nullptr;
    if (q4_data == nullptr || V == 0u || K == 0u) return false;
    {
        std::lock_guard<std::mutex> lk(g_hs2_p33_mu);
        if (g_hs2_p33_built.find(q4_data) == g_hs2_p33_built.end()) return false;
    }
    const uint64_t off_q2 = hs_align256(static_cast<uint64_t>(V) * K / 2ULL);
    const uint64_t off_b2 = off_q2 + hs_align256(static_cast<uint64_t>(V) * K / 4ULL);
    q2_out    = static_cast<const uint8_t*>(q4_data) + off_q2;
    beta2_out = static_cast<const uint8_t*>(q4_data) + off_b2;
    return true;
}

bool fitq_df_argmax_p31_scope_active() noexcept { return g_fitq_df_argmax_p31_scope && fitq_df_argmax_p31_enabled(); }
FitqDfArgmaxP31Scope::FitqDfArgmaxP31Scope(bool tp2) noexcept : prev_(g_fitq_df_argmax_p31_scope) {
    g_fitq_df_argmax_p31_scope = tp2;
}
FitqDfArgmaxP31Scope::~FitqDfArgmaxP31Scope() { g_fitq_df_argmax_p31_scope = prev_; }

namespace {

// Screen grid: persistent-style row striding (row = wave + k * total_waves), <= 480 blocks (<= 3840 waves) pre-P25,
// or equalized pass-balanced grid <= kHsSeedCap (e.g. 485 blocks for V=248320 => 4 exact passes, 0 tail) under P25.
uint32_t hs_screen_blocks(uint32_t V) noexcept {
    if (fitq_hs_dedup_p25_enabled()) {
        const uint32_t ntiles = (V + 127u) / 128u;
        constexpr uint32_t kMax = (kHsSeedCap < 496u) ? kHsSeedCap : 496u;
        if (ntiles <= kMax) {
            uint32_t nb = avoid_2048_wave_stall(ntiles == 0u ? 1u : ntiles, 1u, 256u);
            return (nb > kMax) ? kMax : nb;
        }
        const uint32_t passes = (ntiles + kMax - 1u) / kMax;
        uint32_t nb = (ntiles + passes - 1u) / passes;
        nb = avoid_2048_wave_stall(nb, 1u, 256u);
        return (nb > kMax) ? kMax : nb;
    }
    uint32_t nb = (V + 63u) / 64u;
    nb = (nb > kHsScreenBlkMax) ? kHsScreenBlkMax : nb;
    nb = (nb == 0u) ? 1u : nb;
    nb = avoid_2048_wave_stall(nb, 1u, 256u);
    return (nb > kHsSeedCap) ? kHsSeedCap : nb;
}

uint32_t hs_group_bucket(uint32_t G) noexcept { return (G <= 32u) ? 1u : (G <= 64u) ? 2u : (G <= 128u) ? 4u : 8u; }

// Token rows per screen launch (activation staging in LDS: 32 KiB for 16 rows @ K <= 2048, 16 KiB for 4 rows @ K <= 4096).
uint32_t hs_pick_mt(uint32_t mc, uint32_t K) noexcept {
    if (mc == 1u) return 1u;
    if (mc <= 4u) return (K <= 4096u) ? 4u : 1u;
    if (K <= 2048u) return 16u;
    return (K <= 4096u) ? 4u : 1u;
}

template <int MT, int NI>
void hs_launch_screen_t(hipStream_t s, uint32_t nb, const HsScreenArgs& a) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs_screen<MT, NI>), dim3(nb), dim3(256), 0, s, a);
}

// Minimum active token rows for the WMMA screen (`MAGNETO_FITQ_HS_WMMA_MIN_M`, default 4; > 16 disables it).
// Read once (function-local static): HipGraph-safe, no host sync.
uint32_t hs_wmma_min_m() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* e = std::getenv("MAGNETO_FITQ_HS_WMMA_MIN_M");
        if (e == nullptr || *e == '\0') return 4u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(e, &end, 10);
        if (end == e) return 4u;
        return (x > 1000ul) ? 1000u : static_cast<uint32_t>(x);
    }();
    return v;
}

void hs_launch_screen2_m1(hipStream_t s, uint32_t ni, uint32_t nb, const HsScreenArgs& a) {
    if (ni <= 1u)      hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs2_screen_m1<1>), dim3(nb), dim3(256), 0, s, a);
    else if (ni == 2u) hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs2_screen_m1<2>), dim3(nb), dim3(256), 0, s, a);
    else if (ni == 4u) hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs2_screen_m1<4>), dim3(nb), dim3(256), 0, s, a);
    else               hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs2_screen_m1<8>), dim3(nb), dim3(256), 0, s, a);
}

// [P33] 2-bit WMMA screen launch (argmax path: with seeds; top16 path: u_buf only). Counts one launch per host enqueue.
void hs_launch_screen2_wmma(hipStream_t s, uint32_t nb, const HsScreenArgs& a, bool seeds) {
    g_fitq_hs_2bit_wmma_p33_launches.fetch_add(1u, std::memory_order_relaxed);
    const bool nt = fitq_hs_opt_p23_enabled();
    if (seeds) {
        if (nt) hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs2_screen_wmma<true>), dim3(nb), dim3(256), 0, s, a);
        else    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs2_screen_wmma<false>), dim3(nb), dim3(256), 0, s, a);
    } else {
        if (nt) hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs2_top16_wmma<true>), dim3(nb), dim3(256), 0, s, a);
        else    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs2_top16_wmma<false>), dim3(nb), dim3(256), 0, s, a);
    }
}

void hs_launch_screen(hipStream_t s, uint32_t mt, uint32_t ni, uint32_t nb, const HsScreenArgs& a) {
    if (a.Mact >= hs_wmma_min_m() && (a.K & 127u) == 0u && a.K <= 2048u && a.Mact <= 16u) {
        if (fitq_hs_dedup_p25_enabled()) {
            g_fitq_hs_dedup_p25_screen_launches.fetch_add(1u, std::memory_order_relaxed);
            if (fitq_hs_opt_p23_enabled()) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs_screen_wmma_p25<true>), dim3(nb), dim3(256), 0, s, a);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs_screen_wmma_p25<false>), dim3(nb), dim3(256), 0, s, a);
            }
            return;
        }
        if (fitq_hs_opt_p23_enabled()) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs_screen_wmma<true>), dim3(nb), dim3(256), 0, s, a);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs_screen_wmma<false>), dim3(nb), dim3(256), 0, s, a);
        }
        return;
    }
    if (mt == 16u) {
        if (ni <= 1u) hs_launch_screen_t<16, 1>(s, nb, a);
        else          hs_launch_screen_t<16, 2>(s, nb, a);
    } else if (mt == 4u) {
        if (ni <= 1u)      hs_launch_screen_t<4, 1>(s, nb, a);
        else if (ni == 2u) hs_launch_screen_t<4, 2>(s, nb, a);
        else               hs_launch_screen_t<4, 4>(s, nb, a);
    } else {
        if (ni <= 1u)      hs_launch_screen_t<1, 1>(s, nb, a);
        else if (ni == 2u) hs_launch_screen_t<1, 2>(s, nb, a);
        else if (ni == 4u) hs_launch_screen_t<1, 4>(s, nb, a);
        else               hs_launch_screen_t<1, 8>(s, nb, a);
    }
}

} // namespace

// P23 HeadScreen gate (declared in `fitq_launchers.hpp`; opt-in `=1`, pruned default `0` after A/B showed `-46.4 tok/s` on FITQ DF):
bool fitq_hs_opt_p23_enabled() noexcept {
    const int ov = g_fitq_hs_opt_p23_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("MAGNETO_FITQ_HS_OPT_P23");
        return v != nullptr && v[0] == '1';
    }();
    return env_on;
}

void fitq_set_hs_opt_p23_override_for_test(int mode) {
    g_fitq_hs_opt_p23_override.store(mode, std::memory_order_relaxed);
}

// ============================================================================
// Plain8 HeadScreen / fused argmax host API (`fitq_head_screen.hpp`)
// ============================================================================

FitqPlain8HsTableSizes fitq_plain8_hs_table_sizes(uint32_t V, uint32_t K) noexcept {
    FitqPlain8HsTableSizes t;
    if (V == 0u || K == 0u) return t;
    const uint64_t groups = (static_cast<uint64_t>(K) + 31ULL) / 32ULL;
    t.q4_bytes     = hs_align256(static_cast<uint64_t>(V) * ((static_cast<uint64_t>(K) + 1ULL) / 2ULL));
    if (fitq_hs_2bit_wmma_p33_enabled()) { // [P33] tail-pack the 2-bit table (q2 payload + beta2)
        t.q4_bytes += hs_align256(static_cast<uint64_t>(V) * K / 4ULL) + hs_align256(static_cast<uint64_t>(V) * 16ULL);
    }
    t.gscale_bytes = hs_align256(static_cast<uint64_t>(V) * groups * 2ULL);
    t.beta_bytes   = hs_align256(static_cast<uint64_t>(V) * 8ULL * sizeof(uint16_t));
    t.total_bytes  = t.q4_bytes + t.gscale_bytes + t.beta_bytes;
    return t;
}

FitqPlain8Hs2TableSizes fitq_plain8_hs2_table_sizes(uint32_t V, uint32_t K) noexcept {
    FitqPlain8Hs2TableSizes t;
    if (V == 0u || K == 0u) return t;
    t.q2_bytes    = hs_align256(static_cast<uint64_t>(V) * ((static_cast<uint64_t>(K) + 3ULL) / 4ULL));
    t.beta_bytes  = hs_align256(static_cast<uint64_t>(V) * 8ULL * sizeof(uint16_t));
    t.total_bytes = t.q2_bytes + t.beta_bytes;
    return t;
}

uint64_t fitq_plain8_hs_table_bytes(uint32_t V, uint32_t K) noexcept {
    return fitq_plain8_hs_table_sizes(V, K).total_bytes;
}

uint64_t fitq_plain8_hs_workspace_bytes(uint32_t M, uint32_t V) noexcept {
    const uint32_t rows = (M == 0u) ? 1u : ((M > kHsRows) ? kHsRows : M);
    const uint32_t v    = (V == 0u) ? 262144u : V;
    return hs_layout(v, rows).total;
}

uint64_t fitq_plain8_argmax_workspace_bytes(uint32_t /*N*/) noexcept {
    return hs_align256(sizeof(HsArgmaxWorkspace));
}

void launch_fitq_plain8_hs_build(void* stream,
                                 const void* p8_u8,
                                 const void* /*s_row_f16*/,
                                 void* q4_out,
                                 void* gscale_u8_out,
                                 void* beta_f16_out,
                                 uint32_t V,
                                 uint32_t K) {
    if (V == 0u || K == 0u || (K & 31u) != 0u || K > kFitqPlain8HsMaxK) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = avoid_2048_wave_stall((V + 7u) / 8u, 1u, 256u);
    hipLaunchKernelGGL(k_fitq_plain8_hs_build,
                       dim3(gx), dim3(256), 0, s,
                       static_cast<const uint8_t*>(p8_u8),
                       static_cast<uint8_t*>(q4_out),
                       static_cast<uint16_t*>(gscale_u8_out),
                       static_cast<uint16_t*>(beta_f16_out),
                       V, K);
    if (fitq_hs_2bit_wmma_p33_enabled() && q4_out != nullptr) { // [P33] 2-bit tail, same stream (needs gscale from the build above)
        const uint64_t off_q2 = hs_align256(static_cast<uint64_t>(V) * K / 2ULL);
        const uint64_t off_b2 = off_q2 + hs_align256(static_cast<uint64_t>(V) * K / 4ULL);
        uint8_t*       base   = static_cast<uint8_t*>(q4_out);
        hipLaunchKernelGGL(k_fitq_plain8_hs2_build,
                           dim3(gx), dim3(256), 0, s,
                           static_cast<const uint8_t*>(p8_u8),
                           static_cast<const uint16_t*>(gscale_u8_out),
                           base + off_q2,
                           reinterpret_cast<uint16_t*>(base + off_b2),
                           V, K);
        std::lock_guard<std::mutex> lk(g_hs2_p33_mu);
        g_hs2_p33_built.insert(q4_out);
    }
}

void launch_fitq_plain8_hs2_build(void* stream,
                                  const void* p8_u8,
                                  const void* gscale_u8,
                                  void* q2_out,
                                  void* beta2_f16_out,
                                  uint32_t V,
                                  uint32_t K) {
    if (V == 0u || K == 0u || (K & 31u) != 0u || K > kFitqPlain8HsMaxK) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const uint32_t gx = avoid_2048_wave_stall((V + 7u) / 8u, 1u, 256u);
    hipLaunchKernelGGL(k_fitq_plain8_hs2_build,
                       dim3(gx), dim3(256), 0, s,
                       static_cast<const uint8_t*>(p8_u8),
                       static_cast<const uint16_t*>(gscale_u8),
                       static_cast<uint8_t*>(q2_out),
                       static_cast<uint16_t*>(beta2_f16_out),
                       V, K);
}

void launch_fitq_plain8_hs_pipeline(void* stream,
                                    const void* a_i8,
                                    const void* amax_f32,
                                    const void* sum_a_i32,
                                    const void* p8_u8,
                                    const void* s_row_f16,
                                    const void* q4_data,
                                    const void* gscale_u8,
                                    const void* beta_f16,
                                    void* ws_dev,
                                    void* out_ids_i32,
                                    void* out_vals_f32,
                                    uint32_t M,
                                    uint32_t V,
                                    uint32_t K,
                                    const void* q2_data,
                                    const void* beta2_f16,
                                    const FitqHsP2PSeed* p2p_seed) {
    if (M == 0u || V == 0u || K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const bool use_2bit  = (M == 1u) && ((K & 31u) == 0u) && (K <= kFitqPlain8HsMaxK) &&
                           q2_data != nullptr && gscale_u8 != nullptr && beta2_f16 != nullptr;
    // [P33] 2-bit WMMA screen (explicit q2/beta2, else the tail packed behind `q4_data`); host-only decision, capture-invariant.
    const void* q2_w = q2_data;
    const void* b2_w = beta2_f16;
    bool        p33_wmma = false;
    if (fitq_hs_2bit_wmma_p33_enabled() && (K & 127u) == 0u && K <= 2048u && gscale_u8 != nullptr) {
        if (q2_w == nullptr || b2_w == nullptr) {
            q2_w = nullptr;
            b2_w = nullptr;
            if (!hs2_p33_lookup_tail(q4_data, V, K, q2_w, b2_w)) { q2_w = nullptr; b2_w = nullptr; }
        }
        p33_wmma = (q2_w != nullptr && b2_w != nullptr);
    }
    const bool screen_ok = ((K & 31u) == 0u) && (K <= kFitqPlain8HsMaxK) &&
                           gscale_u8 != nullptr && ((q4_data != nullptr && beta_f16 != nullptr) || use_2bit || p33_wmma);
    // [P30] TP = 2 seed exchange (host-read knob + pointer validity only: HipGraph-capture invariant per call)
    // [P31W1] ... also inside an active FitqDfArgmaxP31Scope (the DFlash2 FITQ argmax head; host-only decision at enqueue time).
    const bool p30_seed = fitq_hs_p2p_seed_p30_enabled();
    const bool p31_seed = !p30_seed && fitq_df_argmax_p31_scope_active();
    const bool p2p_on   = (p30_seed || p31_seed) && p2p_seed != nullptr && p2p_seed->valid();
    const uint32_t Vp = static_cast<uint32_t>(hs_vpad(V));
    const uint32_t G  = K >> 5;
    const uint32_t nb = hs_screen_blocks(V);
    const uint32_t nbe = (nb + 7u) / 8u;
    const uint32_t nvec = Vp >> 2;
    uint32_t fx0 = (nvec + 255u) / 256u;
    fx0 = (fx0 > kHsFilterBlkMax) ? kHsFilterBlkMax : fx0;
    fx0 = (fx0 == 0u) ? 1u : fx0;

    // Rows are processed in chunks of at most `kFitqPlain8HsMaxRows` (the workspace is sized for one chunk).
    for (uint32_t m0 = 0u; m0 < M; m0 += kHsRows) {
        const uint32_t mc = ((M - m0) < kHsRows) ? (M - m0) : kHsRows;
        const HsWs ws = hs_bind(ws_dev, V, mc);
        const int8_t*  a_c    = static_cast<const int8_t*>(a_i8) + static_cast<uint64_t>(m0) * K;
        const float*   amax_c = static_cast<const float*>(amax_f32) + m0;
        const int32_t* suma_c = static_cast<const int32_t*>(sum_a_i32) + m0;
        int32_t*  ids_c  = static_cast<int32_t*>(out_ids_i32) + m0;
        uint32_t* vals_c = static_cast<uint32_t*>(out_vals_f32) + m0;
        const uint8_t*  p8   = static_cast<const uint8_t*>(p8_u8);
        const uint16_t* srow = static_cast<const uint16_t*>(s_row_f16);

        if (screen_ok) {
            hipLaunchKernelGGL(k_fitq_plain8_hs_prep_a, dim3(mc), dim3(256), 0, s, a_c, amax_c, suma_c, ws, K);
            const uint32_t mt = hs_pick_mt(mc, K);
            const uint32_t ni = hs_group_bucket(G);
            if (p33_wmma) {
                HsScreenArgs a{};
                a.a_i8     = a_c;
                a.q4       = static_cast<const uint8_t*>(q2_w);
                a.gs16     = static_cast<const uint16_t*>(gscale_u8);
                a.beta16   = static_cast<const uint16_t*>(b2_w);
                a.s_row    = srow;
                a.a_gsum   = ws.a_gsum;
                a.a_seg    = ws.a_seg;
                a.m_scal   = ws.m_scal;
                a.seed_ids = ws.seed_ids;
                a.u_buf    = ws.u_buf;
                a.V = V; a.Vp = Vp; a.K = K; a.G = G; a.Mact = mc;
                hs_launch_screen2_wmma(s, nb, a, true);
            } else if (use_2bit && mc == 1u) {
                HsScreenArgs a{};
                a.a_i8     = a_c;
                a.q4       = static_cast<const uint8_t*>(q2_data);
                a.gs16     = static_cast<const uint16_t*>(gscale_u8);
                a.beta16   = static_cast<const uint16_t*>(beta2_f16);
                a.s_row    = srow;
                a.a_gsum   = ws.a_gsum;
                a.a_seg    = ws.a_seg;
                a.m_scal   = ws.m_scal;
                a.seed_ids = ws.seed_ids;
                a.u_buf    = ws.u_buf;
                a.V = V; a.Vp = Vp; a.K = K; a.G = G; a.Mact = 1u;
                hs_launch_screen2_m1(s, ni, nb, a);
            } else {
                for (uint32_t ms = 0u; ms < mc; ms += mt) {
                    HsScreenArgs a{};
                    a.a_i8     = a_c + static_cast<uint64_t>(ms) * K;
                    a.q4       = static_cast<const uint8_t*>(q4_data);
                    a.gs16     = static_cast<const uint16_t*>(gscale_u8);
                    a.beta16   = static_cast<const uint16_t*>(beta_f16);
                    a.s_row    = srow;
                    a.a_gsum   = ws.a_gsum + static_cast<uint64_t>(ms) * kHsGMax;
                    a.a_seg    = ws.a_seg + static_cast<uint64_t>(ms) * 8u;
                    a.m_scal   = ws.m_scal + ms;
                    a.seed_ids = ws.seed_ids + static_cast<uint64_t>(ms) * kHsSeedCap;
                    a.u_buf    = ws.u_buf + static_cast<uint64_t>(ms) * Vp;
                    a.V = V; a.Vp = Vp; a.K = K; a.G = G;
                    a.Mact = ((mc - ms) < mt) ? (mc - ms) : mt;
                    hs_launch_screen(s, mt, ni, nb, a);
                }
            }
            const uint32_t gxe = avoid_2048_wave_stall(nbe, mc, 256u);
            hipLaunchKernelGGL(k_fitq_plain8_hs_eval_seeds, dim3(gxe, mc), dim3(256), 0, s,
                               a_c, amax_c, suma_c, p8, srow, ws, nb, nbe, K);
            // [P30] cross-rank seed threshold (one 1-wave launch; the filter then reads seed_bits[16 + m])
            const bool xchg = p2p_on && mc <= p2p_seed->max_rows;
            if (xchg) {
                HsP2PSeedArgs pa{};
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
                hipLaunchKernelGGL(k_fitq_plain8_hs_p2p_seed_max, dim3(1), dim3(32), 0, s, pa);
                g_fitq_hs_p2p_seed_p30_launches.fetch_add(1u, std::memory_order_relaxed);
                if (p31_seed) g_fitq_df_argmax_p31_seed_launches.fetch_add(1u, std::memory_order_relaxed);
            }
            const uint32_t fx = avoid_2048_wave_stall(fx0, mc, 256u);
            hipLaunchKernelGGL(k_fitq_plain8_hs_filter, dim3(fx, mc), dim3(256), 0, s, ws, V, Vp, nbe,
                               xchg ? 1u : 0u);
            hipLaunchKernelGGL(k_fitq_plain8_hs_rescore, dim3(mc), dim3(1024), 0, s,
                               a_c, amax_c, suma_c, p8, srow, ws, ids_c, vals_c, K);
        } else {
            hipLaunchKernelGGL(k_fitq_plain8_hs_force_fallback, dim3(1), dim3(32), 0, s, ws, mc);
        }
        // Fallback kernels exit immediately (device-side flags) when every row was certified.
        if (mc >= 2u && fitq_hs_dedup_p25_enabled()) {
            const uint32_t fb_blks = kHsFbBlocks;
            g_fitq_hs_dedup_p25_fb_launches.fetch_add(1u, std::memory_order_relaxed);
            const uint32_t mc0 = (mc < 8u) ? mc : 8u;
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs_fallback_dedup_p1<8u>),
                               dim3(fb_blks, 1u), dim3(256), 0, s,
                               a_c, amax_c, suma_c, p8, srow, ws, V, Vp, K, mc0, 0u);
            if (mc > 8u) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs_fallback_dedup_p1<8u>),
                                   dim3(fb_blks, 1u), dim3(256), 0, s,
                                   a_c, amax_c, suma_c, p8, srow, ws, V, Vp, K, mc - 8u, 8u);
            }
            hipLaunchKernelGGL(k_fitq_plain8_hs_fallback_p2, dim3(mc), dim3(128), 0, s, ws, ids_c, vals_c, fb_blks);
        } else {
            const uint32_t fb_blks = (mc == 8u || mc == 16u) ? 92u : kHsFbBlocks;
            hipLaunchKernelGGL(k_fitq_plain8_hs_fallback_p1, dim3(fb_blks, mc), dim3(256), 0, s,
                               a_c, amax_c, suma_c, p8, srow, ws, V, Vp, K);
            hipLaunchKernelGGL(k_fitq_plain8_hs_fallback_p2, dim3(mc), dim3(128), 0, s, ws, ids_c, vals_c, fb_blks);
        }
    }
}

// [P30] Rank-local exact argmax via `launch_fitq_plain8_hs_pipeline` on the screen path (ONE chunk, see the header).
bool fitq_plain8_hs_argmax_supported(uint32_t M, uint32_t V, uint32_t K) noexcept {
    return M >= 1u && M <= kHsRows && V > 0u && K > 0u && (K & 31u) == 0u && K <= kFitqPlain8HsMaxK;
}

bool fitq_plain8_hs_top16_supported(uint32_t M, uint32_t V, uint32_t K) noexcept {
    return M >= 1u && M <= kHsRows && V > 0u && K > 0u && (K & 127u) == 0u && K <= 2048u;
}

void launch_fitq_plain8_hs_top16_wmma(void* stream,
                                      const void* a_i8,
                                      const void* amax_f32,
                                      const void* sum_a_i32,
                                      const void* p8_u8,
                                      const void* s_row_f16,
                                      const void* q4_data,
                                      const void* gscale_u8,
                                      void* ws_dev,
                                      void* out_ids_i32,
                                      void* out_vals_f32,
                                      uint32_t M,
                                      uint32_t V,
                                      uint32_t K) {
    if (!fitq_plain8_hs_top16_supported(M, V, K) || q4_data == nullptr || gscale_u8 == nullptr || ws_dev == nullptr) {
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const HsWs ws = hs_bind(ws_dev, V, M);
    const uint32_t Vp = static_cast<uint32_t>(hs_vpad(V));
    const uint32_t G  = K >> 5;
    const uint32_t nb = hs_screen_blocks(V);

    hipLaunchKernelGGL(k_fitq_plain8_hs_prep_a, dim3(M), dim3(256), 0, s,
                       static_cast<const int8_t*>(a_i8),
                       static_cast<const float*>(amax_f32),
                       static_cast<const int32_t*>(sum_a_i32),
                       ws, K);

    // [P33] certified-exact 2-bit WMMA top-16 (needs the tail built behind `q4_data` and the Plain8 table for exact rescore).
    const void* q2_t = nullptr;
    const void* b2_t = nullptr;
    if (fitq_hs_2bit_wmma_p33_enabled() && p8_u8 != nullptr && s_row_f16 != nullptr && amax_f32 != nullptr &&
        sum_a_i32 != nullptr && hs2_p33_lookup_tail(q4_data, V, K, q2_t, b2_t)) {
        HsScreenArgs a2{};
        a2.a_i8     = static_cast<const int8_t*>(a_i8);
        a2.q4       = static_cast<const uint8_t*>(q2_t);
        a2.gs16     = static_cast<const uint16_t*>(gscale_u8);
        a2.beta16   = static_cast<const uint16_t*>(b2_t);
        a2.s_row    = static_cast<const uint16_t*>(s_row_f16);
        a2.a_gsum   = ws.a_gsum;
        a2.a_seg    = ws.a_seg;
        a2.m_scal   = ws.m_scal;
        a2.seed_ids = nullptr;
        a2.u_buf    = ws.u_buf;
        a2.V = V; a2.Vp = Vp; a2.K = K; a2.G = G; a2.Mact = M;
        hs_launch_screen2_wmma(s, nb, a2, false);
        const int8_t*   ai  = static_cast<const int8_t*>(a_i8);
        const float*    amx = static_cast<const float*>(amax_f32);
        const int32_t*  sam = static_cast<const int32_t*>(sum_a_i32);
        const uint8_t*  p8  = static_cast<const uint8_t*>(p8_u8);
        const uint16_t* srw = static_cast<const uint16_t*>(s_row_f16);
        int32_t*        oid = static_cast<int32_t*>(out_ids_i32);
        float*          ovl = static_cast<float*>(out_vals_f32);
        hipLaunchKernelGGL(k_fitq_plain8_hs_top16_pick, dim3(kHsTop16Blks, M), dim3(256), 0, s, ws, V, Vp);
        hipLaunchKernelGGL(k_fitq_plain8_hs2_top16_thresh, dim3(M), dim3(1024), 0, s, ai, amx, sam, p8, srw, ws, V, K);
        uint32_t fx = ((Vp >> 2) + 255u) / 256u;
        fx = (fx > kHsFilterBlkMax) ? kHsFilterBlkMax : fx;
        fx = avoid_2048_wave_stall((fx == 0u) ? 1u : fx, M, 256u);
        hipLaunchKernelGGL(k_fitq_plain8_hs_filter, dim3(fx, M), dim3(256), 0, s, ws, V, Vp, 1u, 0u);
        hipLaunchKernelGGL(k_fitq_plain8_hs2_top16_final, dim3(M), dim3(1024), 0, s, ai, amx, sam, p8, srw, ws, oid, ovl, K);
        hipLaunchKernelGGL(k_fitq_plain8_hs2_top16_fb_p1, dim3(kHsFbBlocks, M), dim3(256), 0, s,
                           ai, amx, sam, p8, srw, ws, V, Vp, K);
        hipLaunchKernelGGL(k_fitq_plain8_hs2_top16_fb_p2, dim3(M), dim3(32), 0, s, ws, oid, ovl, kHsFbBlocks);
        return;
    }

    HsScreenArgs a{};
    a.a_i8     = static_cast<const int8_t*>(a_i8);
    a.q4       = static_cast<const uint8_t*>(q4_data);
    a.gs16     = static_cast<const uint16_t*>(gscale_u8);
    a.beta16   = nullptr;
    a.s_row    = static_cast<const uint16_t*>(s_row_f16);
    a.a_gsum   = ws.a_gsum;
    a.a_seg    = ws.a_seg;
    a.m_scal   = ws.m_scal;
    a.seed_ids = nullptr;
    a.u_buf    = ws.u_buf;
    a.V = V; a.Vp = Vp; a.K = K; a.G = G; a.Mact = M;
    if (fitq_hs_dedup_p25_enabled()) {
        g_fitq_hs_dedup_p25_screen_launches.fetch_add(1u, std::memory_order_relaxed);
        if (fitq_hs_opt_p23_enabled()) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs_top16_wmma_p25<true>), dim3(nb), dim3(256), 0, s, a);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs_top16_wmma_p25<false>), dim3(nb), dim3(256), 0, s, a);
        }
    } else if (fitq_hs_opt_p23_enabled()) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs_top16_wmma<true>), dim3(nb), dim3(256), 0, s, a);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_plain8_hs_top16_wmma<false>), dim3(nb), dim3(256), 0, s, a);
    }

    hipLaunchKernelGGL(k_fitq_plain8_hs_top16_pick, dim3(kHsTop16Blks, M), dim3(256), 0, s, ws, V, Vp);

    const uint32_t num_cands = kHsTop16Blks * kHsTop16PerBlk;
    hipLaunchKernelGGL(k_fitq_plain8_hs_top16_rescore, dim3(M), dim3(1024), 0, s,
                       static_cast<const int8_t*>(a_i8),
                       static_cast<const float*>(amax_f32),
                       static_cast<const int32_t*>(sum_a_i32),
                       static_cast<const uint8_t*>(p8_u8),
                       static_cast<const uint16_t*>(s_row_f16),
                       ws,
                       static_cast<int32_t*>(out_ids_i32),
                       static_cast<float*>(out_vals_f32),
                       V, K, num_cands);
}

void launch_fitq_plain8_coalesced_argmax(void* stream,
                                         const void* a_i8,
                                         const void* amax_f32,
                                         const void* sum_a_i32,
                                         const void* p8_u8,
                                         const void* s_row_f16,
                                         void* ws_dev,
                                         void* out_id_i32,
                                         void* out_val_f32,
                                         uint32_t N,
                                         uint32_t K) {
    if (N == 0u || K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    auto* ws = static_cast<HsArgmaxWorkspace*>(ws_dev);
    const uint32_t nb_rows  = (N + 7u) / 8u;
    const uint32_t num_blks = (nb_rows < kArgmaxBlocks) ? nb_rows : kArgmaxBlocks;
    hipLaunchKernelGGL(k_fitq_plain8_argmax_p1, dim3(num_blks), dim3(256), 0, s,
                       static_cast<const int8_t*>(a_i8),
                       static_cast<const float*>(amax_f32),
                       static_cast<const int32_t*>(sum_a_i32),
                       static_cast<const uint8_t*>(p8_u8),
                       static_cast<const uint16_t*>(s_row_f16),
                       ws, N, K);
    hipLaunchKernelGGL(k_fitq_plain8_argmax_p2, dim3(1), dim3(256), 0, s,
                       static_cast<const HsArgmaxWorkspace*>(ws),
                       static_cast<int32_t*>(out_id_i32),
                       static_cast<float*>(out_val_f32),
                       num_blks);
}

} // namespace magneto::kernels
