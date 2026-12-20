// kernels/fitq_p30w2_dense.hip — Phase 30 Wave 2 Plain8 Dense FITQ Kernels (`gfx1201`, RDNA 4, wave32, 64 KiB LDS).
//
// Separate TU (zero conflict with `fitq_wmma.hip`), compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`, the file
// name does not match the fast-math regex of `cmake/HipR9700.cmake`). Host API + contract: `fitq_p30w2_dense.hpp`.
//
//   1. `k_fitq_p8_dec_nosk_p30w2<kNG, kKG, kRot>`  (`MAGNETO_FITQ_P8_DEC_NOSK_P30W2`): Plain8 `M <= 16` decode / verify,
//      NO Split-K. WG = kNG N-waves x kKG K-waves; every wave owns 2 N-tiles (32 columns) and the interleaved 64-byte K
//      chunks `kg, kg + kKG, ...`; exact int32 WMMA partials are reduced in LDS with `ds_add_u32`, then the fused epilogue.
//   2. `k_fitq_p8_pf_gemm_p30w2<BM>`              (`MAGNETO_FITQ_P8_PF_GEMM_P30W2`): Plain8 `M >= 65` prefill GEMM,
//      BM x 128 x 64 tiles, 2 x 4 wave grid ((BM / 2) x 32 per wave), LDS-staged 128-column epilogue strips.
//
// Exactness: identical int32 dot products (the WMMA K-dim is permuted identically on A and B; wrapping int32 sums are
// order-free) + the verbatim FP32 epilogue of `k_fitq_dense_a8_wmma_1x8_p24` / `fitq_dense_bm16_sk_epilogue_wave` =>
// 0-bit-diff vs `launch_fitq_dense_a8_wmma` and `launch_fitq_dense_a8_simt` (Plain8), `rows_exact`.
// Synchronization: LDS-only `s_wait_dscnt 0; s_barrier` (`lds_barrier`), LDS-only atomics => no `global_inv`, no global
// atomics, no fences, no scratch, no allocations => HipGraph capture / replay safe.

#include "fitq_device.cuh"
#include "fitq_p30w2_dense.hpp"

#include <atomic>
#include <cstdlib>

namespace magneto::kernels {

using namespace fitq_dev;

namespace {

typedef uint32_t p30w2_v4u32 __attribute__((ext_vector_type(4)));

// Plain 16-byte load (activations / prefill weights: re-read across workgroups, keep them cached).
__device__ __forceinline__ uint4 p30w2_ld(const void* p) {
    return *reinterpret_cast<const uint4*>(p);
}

// Non-temporal 16-byte load (decode weights are streamed exactly once). Pure cache-policy hint => identical bytes.
__device__ __forceinline__ uint4 p30w2_ld_nt(const void* p) {
    const p30w2_v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const p30w2_v4u32*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ float p30w2_h2f(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// Verbatim copy of `wave32_hadamard_regs_strict` (fitq_wmma.hip, anonymous namespace there), itself the register twin of
// `wave32_hadamard_lds_128_strict` (identical butterfly / IEEE-strict `1 / sqrtf` order => 0-bit-diff): the `block`-wide
// orthonormal Hadamard of the 128 columns held by one wave32 (lane `l` = columns `4l .. 4l + 3`). ALL 32 lanes must call it.
__device__ __forceinline__ void p30w2_hadamard_regs_strict(float& a0, float& a1, float& a2, float& a3,
                                                           uint32_t lane, uint32_t block) {
    if (block <= 1u) return;
    if (block >= 2u) {
        const float t0 = a0 + a1, t1 = a0 - a1;
        const float t2 = a2 + a3, t3 = a2 - a3;
        a0 = t0; a1 = t1; a2 = t2; a3 = t3;
    }
    if (block >= 4u) {
        const float t0 = a0 + a2, t2 = a0 - a2;
        const float t1 = a1 + a3, t3 = a1 - a3;
        a0 = t0; a1 = t1; a2 = t2; a3 = t3;
    }
    #pragma unroll
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
        if (block >= (mask << 3)) {
            const bool hi = (lane & mask) != 0u;
            const float b0 = __shfl_xor(a0, static_cast<int>(mask));
            const float b1 = __shfl_xor(a1, static_cast<int>(mask));
            const float b2 = __shfl_xor(a2, static_cast<int>(mask));
            const float b3 = __shfl_xor(a3, static_cast<int>(mask));
            a0 = hi ? (b0 - a0) : (a0 + b0);
            a1 = hi ? (b1 - a1) : (a1 + b1);
            a2 = hi ? (b2 - a2) : (a2 + b2);
            a3 = hi ? (b3 - a3) : (a3 + b3);
        }
    }
    const float inv_s = 1.0f / sqrtf(static_cast<float>(block));
    a0 *= inv_s;
    a1 *= inv_s;
    a2 *= inv_s;
    a3 *= inv_s;
}

// Output-side split rule shared by every FITQ dense kernel (P17 W4): split output only for BF16, `0 < split_n < N`,
// `split_n % 128 == 0` (a 128-column group never straddles it).
__device__ __forceinline__ bool p30w2_use_split2(bool out_is_f32, const uint16_t* y_out2_bf16, uint32_t split_n,
                                                 uint32_t N) {
    return !out_is_f32 && y_out2_bf16 != nullptr && split_n > 0u && split_n < N && (split_n & 127u) == 0u;
}

// Final stores of 4 consecutive (post-WHT) output values `v[0..3]` = columns `g0 .. g0 + 3` of output row `m`:
// out signs (`rot_out > 1`), then F32 or BF16-RNE, `ld_out` / split2 addressing, 16 B / 8 B vector stores when the four
// columns are in range and aligned, else per-column. Verbatim the store sequence of `k_fitq_dense_a8_wmma_1x8_p24` and
// `fitq_dense_bm16_sk_epilogue_wave` (identical per-element values => identical bytes).
__device__ __forceinline__ void p30w2_store4(float (&v)[4],
                                             const uint32_t* __restrict__ out_signs_u32,
                                             void* __restrict__ y_out,
                                             uint16_t* __restrict__ y_out2_bf16,
                                             uint32_t m,
                                             uint32_t g0,
                                             uint32_t N,
                                             uint32_t rot_out,
                                             bool out_is_f32,
                                             uint32_t ld_out,
                                             bool use_split2,
                                             uint32_t split_n) {
    if (out_is_f32) {
        float* dst = static_cast<float*>(y_out) + static_cast<uint64_t>(m) * ld_out + g0;
        if (((g0 + 4u) <= N) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
            if (rot_out > 1u) {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] *= fitq_sign_at(out_signs_u32, g0 + i);
            }
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (g0 + i < N) {
                    float t = v[i];
                    if (rot_out > 1u) t *= fitq_sign_at(out_signs_u32, g0 + i);
                    dst[i] = t;
                }
            }
        }
        return;
    }
    const bool     in_second = use_split2 && g0 >= split_n;
    const uint32_t ld_bf16   = use_split2 ? (in_second ? (N - split_n) : split_n) : ld_out;
    uint16_t* dst = (in_second ? y_out2_bf16 : static_cast<uint16_t*>(y_out)) + static_cast<uint64_t>(m) * ld_bf16 +
                    (in_second ? (g0 - split_n) : g0);
    if (((g0 + 4u) <= N) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
        uint32_t o[4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            float t = v[i];
            if (rot_out > 1u) t *= fitq_sign_at(out_signs_u32, g0 + i);
            o[i] = static_cast<uint32_t>(f2bf_rne(t));
        }
        *reinterpret_cast<uint2*>(dst) = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (g0 + i < N) {
                float t = v[i];
                if (rot_out > 1u) t *= fitq_sign_at(out_signs_u32, g0 + i);
                dst[i] = f2bf_rne(t);
            }
        }
    }
}

// ============================================================================
// 1. Plain8 decode / verify (`M <= 16`), NO Split-K
// ============================================================================
// Grid: `ceil(N / BN)` WGs (padded by `avoid_2048_wave_stall`; padding WGs exit before any barrier). WG = `kNG * kKG`
// waves: wave `w` -> N-group `ng = w % kNG` (columns `n0 + 32 ng + [0, 32)` = 2 N-tiles) and K-group `kg = w / kNG`
// (64-byte K chunks `kg, kg + kKG, ...`, interleaved so the WG's K-waves sweep `kKG * 64` contiguous bytes of every
// weight row at a time). Per chunk a lane (`l_idx`, `k_half`) loads 32 contiguous bytes (2 x `uint4`) of token row
// `l_idx` (only if `l_idx < M`: rows >= M cost no memory traffic) and of its 2 weight rows (non-temporal), then issues
// 4 x 2 WMMAs; step `ks` consumes K bytes `[32 k_half + 8 ks, +8)` on BOTH A and B (identical permutation => exact).
// 2-stage register pipeline (chunk `c + kKG` in flight while chunk `c` is multiplied). After the K loop each wave
// `ds_add_u32`s its int32 tile rows `< M` into `red[16][BN + 4]` (wrapping int32 => order-free, deterministic), one
// barrier, then the epilogue reads exact int32 totals from LDS:
//   - `kRot` (BN = 128): one wave per token, lane = 4 consecutive columns => `fitq_dense_bm16_sk_epilogue_wave` math +
//     register WHT (`rot_out` 2..128) + out signs.
//   - `!kRot` (BN = 32, `rot_out == 1`): thread `t` -> token `t >> 3`, columns `4 (t & 7) .. +3`.
// Row stride `BN + 4` puts the `k_half = 1` rows (r + 8) 32 banks away from the `k_half = 0` rows (conflict-free
// `ds_add`), and keeps 16-byte aligned rows for the `uint4` epilogue reads.
// VGPRs (analytic): 2 acc tiles 16 + 2 stages x (A 8 + B 16) 48 + ~20 addressing ~= 84 (<= 128 even in CU mode at the
// 512-thread `kRot` size => PRIV = VSP = SSP = 0). Instantiations: <1, 8, false> (256 threads), <4, 4, true> (512).
// The LDS reduction relies on InferAddressSpaces turning the `&sh.red[..]` atomics into `ds_add_u32` (DScnt-tracked, so
// `lds_barrier`'s `s_wait_dscnt 0` orders them) — verify with `--save-temps` (no `flat_atomic_add` in the ISA).
// LDS: BN = 32: 16 x 36 x 4 = 2,304 B; BN = 128: 16 x 132 x 4 = 8,448 B.
template <uint32_t kNG, uint32_t kKG, bool kRot>
__global__ __launch_bounds__(32u * kNG * kKG, 1)
void k_fitq_p8_dec_nosk_p30w2(const int8_t* __restrict__ a_i8,
                              const float* __restrict__ amax_f32,
                              const int32_t* __restrict__ sum_a_i32,
                              const uint8_t* __restrict__ w_u8,
                              const uint16_t* __restrict__ s_row_f16,
                              const uint32_t* __restrict__ out_signs_u32,
                              void* __restrict__ y_out,
                              uint32_t M,
                              uint32_t N,
                              uint32_t K,
                              uint32_t rot_out,
                              bool out_is_f32,
                              uint32_t ld_out,
                              uint16_t* __restrict__ y_out2_bf16,
                              uint32_t split_n) {
    constexpr uint32_t BN       = 32u * kNG;
    constexpr uint32_t kWaves   = kNG * kKG;
    constexpr uint32_t kThreads = 32u * kWaves;
    constexpr uint32_t kStride  = BN + 4u;
    constexpr uint32_t kKC      = 64u;
    constexpr int32_t  kC256    = 128 * 256;
    static_assert(!kRot || BN == 128u, "rot_out > 1 needs the whole 128-column WHT group in one WG");
    static_assert(kKG >= 1u && kWaves <= 32u, "WG size");

    struct DecLds {
        alignas(16) uint32_t red[16u * kStride];
    };
    __shared__ DecLds sh;

    const uint32_t n0 = blockIdx.x * BN;
    if (n0 >= N) return; // block-uniform (`avoid_2048_wave_stall` padding), before any barrier

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t ng     = wave % kNG;
    const uint32_t kg     = wave / kNG;
    const uint32_t rows   = min(M, 16u);

    const uint32_t col0 = n0 + ng * 32u + l_idx;
    const uint32_t col1 = col0 + 16u;
    const bool     ok0  = col0 < N;
    const bool     ok1  = col1 < N;
    const bool     a_ok = l_idx < rows;
    const uint32_t kb   = k_half * 32u;
    const uint8_t* w0p  = w_u8 + static_cast<uint64_t>(ok0 ? col0 : 0u) * K + kb;
    const uint8_t* w1p  = w_u8 + static_cast<uint64_t>(ok1 ? col1 : 0u) * K + kb;
    const int8_t*  ap   = a_i8 + static_cast<uint64_t>(a_ok ? l_idx : 0u) * K + kb;
    const uint32_t nck  = K / kKC;

    struct Stage {
        uint4 a0, a1, p0, p1, q0, q1; // A row bytes [0,16) / [16,32); tile-0 weight row; tile-1 weight row
    };
    auto load_stage = [&](uint32_t kc) -> Stage {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        Stage s{z, z, z, z, z, z};
        if (kc < nck) {
            const uint64_t off = static_cast<uint64_t>(kc) * kKC;
            if (a_ok) {
                s.a0 = p30w2_ld(ap + off);
                s.a1 = p30w2_ld(ap + off + 16u);
            }
            if (ok0) {
                s.p0 = p30w2_ld_nt(w0p + off);
                s.p1 = p30w2_ld_nt(w0p + off + 16u);
            }
            if (ok1) {
                s.q0 = p30w2_ld_nt(w1p + off);
                s.q1 = p30w2_ld_nt(w1p + off + 16u);
            }
        }
        return s;
    };

    v8i32 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i32 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    auto mma_stage = [&](const Stage& s) {
        const uint2 a_k0 = make_uint2(s.a0.x, s.a0.y);
        const uint2 a_k1 = make_uint2(s.a0.z, s.a0.w);
        const uint2 a_k2 = make_uint2(s.a1.x, s.a1.y);
        const uint2 a_k3 = make_uint2(s.a1.z, s.a1.w);
        acc0 = fitq_wmma_i32_iu8(a_k0, make_uint2(s.p0.x, s.p0.y), acc0);
        acc1 = fitq_wmma_i32_iu8(a_k0, make_uint2(s.q0.x, s.q0.y), acc1);
        acc0 = fitq_wmma_i32_iu8(a_k1, make_uint2(s.p0.z, s.p0.w), acc0);
        acc1 = fitq_wmma_i32_iu8(a_k1, make_uint2(s.q0.z, s.q0.w), acc1);
        acc0 = fitq_wmma_i32_iu8(a_k2, make_uint2(s.p1.x, s.p1.y), acc0);
        acc1 = fitq_wmma_i32_iu8(a_k2, make_uint2(s.q1.x, s.q1.y), acc1);
        acc0 = fitq_wmma_i32_iu8(a_k3, make_uint2(s.p1.z, s.p1.w), acc0);
        acc1 = fitq_wmma_i32_iu8(a_k3, make_uint2(s.q1.z, s.q1.w), acc1);
    };

    // Issue the first chunk, then zero the reduction buffer while it is in flight.
    Stage cur = load_stage(kg);
    for (uint32_t i = tid; i < 16u * kStride; i += kThreads) sh.red[i] = 0u;
    lds_barrier(); // zeroed `red` visible to every wave before any `ds_add`

    for (uint32_t kc = kg; kc < nck; kc += kKG) {
        const Stage nxt = load_stage(kc + kKG); // zero (no loads) past the end
        mma_stage(cur);
        cur = nxt;
    }

    // In-WG K reduction: D layout = lane (`l_idx`, `k_half`) holds column `l_idx`, rows `8 k_half + j`.
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t r = k_half * 8u + j;
        if (r < rows) {
            uint32_t* row = &sh.red[r * kStride + ng * 32u + l_idx];
            if (ok0) (void)__hip_atomic_fetch_add(row, static_cast<uint32_t>(acc0[j]), __ATOMIC_RELAXED,
                                                  __HIP_MEMORY_SCOPE_WORKGROUP);
            if (ok1) (void)__hip_atomic_fetch_add(row + 16u, static_cast<uint32_t>(acc1[j]), __ATOMIC_RELAXED,
                                                  __HIP_MEMORY_SCOPE_WORKGROUP);
        }
    }
    lds_barrier();

    const bool use_split2 = p30w2_use_split2(out_is_f32, y_out2_bf16, split_n, N);
    // `fitq_dense_bm16_sk_epilogue_wave` value math for 4 columns `g0 .. g0 + 3` of token `m` (columns >= N -> 0.0f).
    auto values4 = [&](uint32_t m, uint32_t c_loc, float (&a)[4]) {
        const uint32_t g0 = n0 + c_loc;
        a[0] = 0.0f; a[1] = 0.0f; a[2] = 0.0f; a[3] = 0.0f;
        if (g0 >= N) return;
        const uint4   t4     = *reinterpret_cast<const uint4*>(&sh.red[m * kStride + c_loc]);
        const int32_t tot[4] = {static_cast<int32_t>(t4.x), static_cast<int32_t>(t4.y), static_cast<int32_t>(t4.z),
                                static_cast<int32_t>(t4.w)};
        const float tok_s = (amax_f32[m] / 127.0f) * 1.0f * (1.0f / 256.0f);
        const float bias  = static_cast<float>(kC256) * static_cast<float>(sum_a_i32[m]);
        float sr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (((g0 + 4u) <= N) && ((reinterpret_cast<uintptr_t>(s_row_f16 + g0) & 7u) == 0u)) {
            const uint2 r2 = *reinterpret_cast<const uint2*>(s_row_f16 + g0);
            sr[0] = p30w2_h2f(static_cast<uint16_t>(r2.x & 0xFFFFu));
            sr[1] = p30w2_h2f(static_cast<uint16_t>(r2.x >> 16));
            sr[2] = p30w2_h2f(static_cast<uint16_t>(r2.y & 0xFFFFu));
            sr[3] = p30w2_h2f(static_cast<uint16_t>(r2.y >> 16));
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (g0 + i < N) sr[i] = p30w2_h2f(s_row_f16[g0 + i]);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (g0 + i < N) a[i] = (256.0f * static_cast<float>(tot[i]) - bias) * tok_s * sr[i];
        }
    };

    if constexpr (kRot) {
        // One wave per token (wave-uniform trip count, no barrier inside); ALL lanes run the WHT butterflies.
        for (uint32_t m = wave; m < rows; m += kWaves) {
            const uint32_t c_loc = lane * 4u;
            float a[4];
            values4(m, c_loc, a);
            p30w2_hadamard_regs_strict(a[0], a[1], a[2], a[3], lane, rot_out);
            p30w2_store4(a, out_signs_u32, y_out, y_out2_bf16, m, n0 + c_loc, N, rot_out, out_is_f32, ld_out,
                         use_split2, split_n);
        }
    } else {
        static_assert(kRot || kThreads >= 16u * (BN / 4u), "one thread per (token, 4 columns)");
        const uint32_t m = tid / (BN / 4u);
        if (m < rows) {
            const uint32_t c_loc = (tid % (BN / 4u)) * 4u;
            float a[4];
            values4(m, c_loc, a);
            p30w2_store4(a, out_signs_u32, y_out, y_out2_bf16, m, n0 + c_loc, N, 1u, out_is_f32, ld_out, use_split2,
                         split_n);
        }
    }
}

// ============================================================================
// 2. Plain8 prefill GEMM (`M >= 65`)
// ============================================================================
// 1D grid over `ceil(M / BM) x ceil(N / 128)` tiles (grouped L2 swizzle `swizzle_gm` M-blocks per N-block, padded by
// `avoid_2048_wave_stall`; padding WGs exit before any barrier). 256 threads = 2 (M) x 4 (N) waves: wave (`wm`, `wn`) owns
// tile rows `wm * BM / 2 + [0, BM / 2)` (`kMT = BM / 32` M-tiles) x columns `n0 + 32 wn + [0, 32)` (2 N-tiles) =>
// `2 kMT` v8i32 accumulators (BM = 128: 64 VGPRs). Per BK = 64 chunk and WMMA step `ks`: `kMT` LDS A fragments
// (`ds_read_b64`, stride 80 B => conflict-free) x 2 register B fragments => 2 WMMAs per A fragment, `kMT` per B fragment.
// B: lane (`l_idx`, `k_half`) loads 2 x `uint4` = K bytes `[32 k_half, +32)` of each of its 2 weight rows per chunk (the 2
// k-halves cover 64 contiguous bytes of a row), held in a 2-chunk-deep ring (`bA` even / `bB` odd chunks); step `ks` uses
// bytes `[32 k_half + 8 ks, +8)` on A and B alike (identical permutation => exact). A: `kVecs` `uint4` per thread,
// prefetched one chunk ahead into registers, double-buffered LDS tiles, ONE barrier per chunk (the buffer written at a
// chunk was last read one chunk earlier, before the barrier every wave has since passed).
// Epilogue (after one barrier, `epi` aliases the A tiles): `kMT` passes; pass `s` stages tile rows
// `{wm * BM / 2 + 16 s + [0, 16)}` (32 rows x 128 columns, stride 132 floats => conflict-free) as the verbatim
// `centered * tok_scale * s_row` FP32 values of the p24 kernel, then every wave takes 4 full 128-column rows: register WHT
// (`rot_out`), out signs, F32 / BF16 stores (`out_stride`, `split2`), 16 B / 8 B per lane.
// LDS: BM = 128: max(20,480, 16,896) + 1,024 = 21,504 B; BM = 64: max(10,240, 16,896) + 512 = 17,408 B.
// VGPRs (analytic): BM = 128: 64 acc + 32 B ring + 8 A prefetch + 2-4 A fragments + ~25 ~= 133; BM = 64: 32 + 32 + 4 +
// 2-4 + ~25 ~= 97. `__launch_bounds__(256, 2)` = 16 waves / CU (8 per SIMD) => 192-VGPR cap => PRIV = VSP = SSP = 0.
template <uint32_t BM>
__global__ __launch_bounds__(256, 2)
void k_fitq_p8_pf_gemm_p30w2(const int8_t* __restrict__ a_i8,
                             const float* __restrict__ amax_f32,
                             const int32_t* __restrict__ sum_a_i32,
                             const uint8_t* __restrict__ w_u8,
                             const uint16_t* __restrict__ s_row_f16,
                             const uint32_t* __restrict__ out_signs_u32,
                             void* __restrict__ y_out,
                             uint32_t M,
                             uint32_t N,
                             uint32_t K,
                             uint32_t rot_out,
                             bool out_is_f32,
                             uint32_t ld_out,
                             uint16_t* __restrict__ y_out2_bf16,
                             uint32_t split_n,
                             uint32_t swizzle_gm) {
    static_assert(BM == 64u || BM == 128u, "P30W2 prefill BM must be 64 or 128");
    constexpr uint32_t BN         = 128u;
    constexpr uint32_t BK         = 64u;
    constexpr uint32_t BK_STRIDE  = BK + 16u;               // 80 B rows: conflict-free `ds_read_b64` A fragments
    constexpr uint32_t kHalfM     = BM / 2u;                // rows per M-wave
    constexpr uint32_t kMT        = BM / 32u;               // M-tiles per wave (4 / 2)
    constexpr uint32_t kVecs      = (BM * BK) / (16u * 256u); // A `uint4` per thread per chunk (2 / 1)
    constexpr uint32_t kEpiRows   = 32u;
    constexpr uint32_t kEpiStride = BN + 4u;                // 132 floats: rows r and r + 8 are 32 banks apart
    constexpr int32_t  kC256      = 128 * 256;

    const uint32_t nbk = (N + BN - 1u) / BN;
    const uint32_t mbk = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    if (pid >= nbk * mbk) return; // block-uniform padding exit, before any barrier

    uint32_t n_blk = 0u;
    uint32_t m_blk = 0u;
    if (swizzle_gm != 0u) {
        const uint32_t in_grp = swizzle_gm * nbk;
        const uint32_t grp    = pid / in_grp;
        const uint32_t first  = grp * swizzle_gm;
        const uint32_t gsz    = min(mbk - first, swizzle_gm);
        const uint32_t loc    = pid - grp * in_grp;
        m_blk                 = first + (loc % gsz);
        n_blk                 = loc / gsz;
    } else {
        m_blk = pid / nbk;
        n_blk = pid - m_blk * nbk;
    }
    const uint32_t m0 = m_blk * BM;
    const uint32_t n0 = n_blk * BN;
    if (m0 >= M || n0 >= N) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t l_idx  = lane & 15u;
    const uint32_t k_half = lane >> 4;
    const uint32_t wm     = wave >> 2;
    const uint32_t wn     = wave & 3u;

    struct MainLds {
        alignas(16) int8_t x[2][BM][BK_STRIDE];
    };
    union SharedMem {
        MainLds m;
        alignas(16) float epi[kEpiRows][kEpiStride];
    };
    __shared__ SharedMem sh;
    __shared__ float s_tok_scale[BM];
    __shared__ float s_tok_bias[BM];

    const uint32_t rows = min(BM, M - m0);
    if (tid < BM) {
        if (tid < rows) {
            s_tok_scale[tid] = (amax_f32[m0 + tid] / 127.0f) * 1.0f * (1.0f / 256.0f);
            s_tok_bias[tid]  = static_cast<float>(kC256) * static_cast<float>(sum_a_i32[m0 + tid]);
        } else {
            s_tok_scale[tid] = 0.0f;
            s_tok_bias[tid]  = 0.0f;
        }
    }

    // ---- B (weights): 2 rows per lane, 32 contiguous K bytes per row per chunk ----
    const uint32_t col0 = n0 + wn * 32u + l_idx;
    const uint32_t col1 = col0 + 16u;
    const bool     ok0  = col0 < N;
    const bool     ok1  = col1 < N;
    const uint8_t* w0p  = w_u8 + static_cast<uint64_t>(ok0 ? col0 : 0u) * K + k_half * 32u;
    const uint8_t* w1p  = w_u8 + static_cast<uint64_t>(ok1 ? col1 : 0u) * K + k_half * 32u;
    struct BRegs {
        uint4 p0, p1, q0, q1; // tile 0 bytes [0,16) / [16,32); tile 1 likewise
    };
    auto load_b = [&](uint32_t kc) -> BRegs {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        BRegs b{z, z, z, z};
        const uint64_t off = static_cast<uint64_t>(kc) * BK;
        if (ok0) {
            b.p0 = p30w2_ld(w0p + off);
            b.p1 = p30w2_ld(w0p + off + 16u);
        }
        if (ok1) {
            b.q0 = p30w2_ld(w1p + off);
            b.q1 = p30w2_ld(w1p + off + 16u);
        }
        return b;
    };

    // ---- A (activations): `kVecs` x 16 B per thread per chunk, rows >= `rows` zero-filled ----
    auto prefetch_x = [&](uint32_t kc, uint4 (&out)[kVecs]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecs; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r_loc < rows) {
                val = p30w2_ld(a_i8 + static_cast<uint64_t>(m0 + r_loc) * K + static_cast<uint64_t>(kc) * BK + c_loc);
            }
            out[i] = val;
        }
    };
    auto store_x = [&](uint32_t buf, const uint4 (&in)[kVecs]) {
        #pragma unroll
        for (uint32_t i = 0u; i < kVecs; ++i) {
            const uint32_t v     = tid + i * 256u;
            const uint32_t r_loc = v >> 2;
            const uint32_t c_loc = (v & 3u) << 4;
            *reinterpret_cast<uint4*>(&sh.m.x[buf][r_loc][c_loc]) = in[i];
        }
    };

    v8i32 acc[kMT][2];
    #pragma unroll
    for (uint32_t i = 0u; i < kMT; ++i) {
        acc[i][0] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc[i][1] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint32_t a_row0 = wm * kHalfM + l_idx;
    auto run_chunk = [&](uint32_t buf, const BRegs& b) {
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint4    bp    = (ks < 2u) ? b.p0 : b.p1;
            const uint4    bq    = (ks < 2u) ? b.q0 : b.q1;
            const uint2    b0    = (ks & 1u) ? make_uint2(bp.z, bp.w) : make_uint2(bp.x, bp.y);
            const uint2    b1    = (ks & 1u) ? make_uint2(bq.z, bq.w) : make_uint2(bq.x, bq.y);
            const uint32_t k_off = k_half * 32u + ks * 8u;
            uint2 a_cur = *reinterpret_cast<const uint2*>(&sh.m.x[buf][a_row0][k_off]);
            #pragma unroll
            for (uint32_t i = 0u; i < kMT; ++i) {
                uint2 a_nxt = a_cur;
                if (i + 1u < kMT) a_nxt = *reinterpret_cast<const uint2*>(&sh.m.x[buf][a_row0 + (i + 1u) * 16u][k_off]);
                acc[i][0] = fitq_wmma_i32_iu8(a_cur, b0, acc[i][0]);
                acc[i][1] = fitq_wmma_i32_iu8(a_cur, b1, acc[i][1]);
                a_cur = a_nxt;
            }
        }
    };

    const uint32_t nck = K / BK; // eligibility: K % 64 == 0, K >= 64

    // Prologue: A chunk 0 -> LDS buf 0, A chunk 1 -> registers, B chunks 0 / 1 -> ring.
    uint4 xr[kVecs];
    prefetch_x(0u, xr);
    BRegs bA = load_b(0u);
    BRegs bB = bA;
    if (nck > 1u) bB = load_b(1u);
    store_x(0u, xr);
    if (nck > 1u) prefetch_x(1u, xr);
    lds_barrier(); // A buf 0 + `s_tok_*` published

    for (uint32_t kc = 0u; kc < nck; kc += 2u) {
        // Even chunk `kc` from LDS buf 0.
        run_chunk(0u, bA);
        if (kc + 2u < nck) bA = load_b(kc + 2u);
        if (kc + 1u < nck) {
            store_x(1u, xr); // buf 1 was last read at chunk kc - 1, before the previous barrier
            if (kc + 2u < nck) prefetch_x(kc + 2u, xr);
            lds_barrier();
            // Odd chunk `kc + 1` from LDS buf 1.
            run_chunk(1u, bB);
            if (kc + 3u < nck) bB = load_b(kc + 3u);
            if (kc + 2u < nck) {
                store_x(0u, xr); // buf 0 was last read at chunk kc, before the barrier above
                if (kc + 3u < nck) prefetch_x(kc + 3u, xr);
                lds_barrier();
            }
        }
    }

    // ---- Epilogue ----
    const float sr0 = ok0 ? p30w2_h2f(s_row_f16[col0]) : 0.0f;
    const float sr1 = ok1 ? p30w2_h2f(s_row_f16[col1]) : 0.0f;
    const bool  use_split2 = p30w2_use_split2(out_is_f32, y_out2_bf16, split_n, N);
    lds_barrier(); // every wave is done with the A tiles before `epi` overwrites them

    // Constant trip count (no early exit) => full unroll => every `acc[s]` index is static (no scratch). The strip guard
    // is block-uniform, so the barriers inside it are safe.
    #pragma unroll
    for (uint32_t s = 0u; s < kMT; ++s) {
        if (s * 16u >= rows) continue; // this and every later strip is empty
        // Stage: strip row `q = 16 wm + 8 k_half + j` <-> tile row `wm * BM / 2 + 16 s + 8 k_half + j`.
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t q     = wm * 16u + k_half * 8u + j;
            const uint32_t r_loc = wm * kHalfM + s * 16u + k_half * 8u + j;
            const float    bias  = s_tok_bias[r_loc];
            const float    scale = s_tok_scale[r_loc];
            const float    c0    = 256.0f * static_cast<float>(acc[s][0][j]) - bias;
            const float    c1    = 256.0f * static_cast<float>(acc[s][1][j]) - bias;
            sh.epi[q][wn * 32u + l_idx]       = c0 * scale * sr0;
            sh.epi[q][wn * 32u + 16u + l_idx] = c1 * scale * sr1;
        }
        lds_barrier();

        for (uint32_t q = wave; q < kEpiRows; q += 8u) { // 4 rows per wave
            const uint32_t r_loc = (q >> 4) * kHalfM + s * 16u + (q & 15u);
            if (r_loc < rows) { // wave-uniform
                const float4 v4 = *reinterpret_cast<const float4*>(&sh.epi[q][lane * 4u]);
                float v[4] = {v4.x, v4.y, v4.z, v4.w};
                p30w2_hadamard_regs_strict(v[0], v[1], v[2], v[3], lane, rot_out);
                p30w2_store4(v, out_signs_u32, y_out, y_out2_bf16, m0 + r_loc, n0 + lane * 4u, N, rot_out, out_is_f32,
                             ld_out, use_split2, split_n);
            }
        }
        if (s + 1u < kMT && (s + 1u) * 16u < rows) lds_barrier(); // block-uniform: `epi` is rewritten next pass
    }
}

// ============================================================================
// Host gates / counters
// ============================================================================
std::atomic<int>      g_p30w2_dec_override{-1};
std::atomic<int>      g_p30w2_pf_override{-1};
std::atomic<int>      g_p30w2_pf_bm_override{0};
std::atomic<int>      g_p30w2_rot_min_groups_override{0};
std::atomic<uint64_t> g_p30w2_dec_launches{0u};
std::atomic<uint64_t> g_p30w2_dec_rot_launches{0u};
std::atomic<uint64_t> g_p30w2_pf_launches{0u};
std::atomic<uint64_t> g_p30w2_pf_bm64_launches{0u};

// Default ON; ONLY the exact string "0" disables.
bool p30w2_env_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

constexpr bool p30w2_rot_ok(uint32_t r) noexcept {
    return r >= 1u && r <= 128u && (r & (r - 1u)) == 0u;
}

bool p30w2_ptrs_ok(const void* a_i8, const void* w_payload, const void* out_signs, uint32_t rot_out) noexcept {
    return a_i8 != nullptr && w_payload != nullptr && (reinterpret_cast<uintptr_t>(a_i8) & 15u) == 0u &&
           (reinterpret_cast<uintptr_t>(w_payload) & 15u) == 0u && (rot_out <= 1u || out_signs != nullptr);
}

// Same grouped-swizzle width as `fitq_pf_1x8_swizzle_gm` (fitq_wmma.hip).
uint32_t p30w2_swizzle_gm(uint32_t mbk, uint32_t nbk) noexcept {
    if (mbk < 2u || nbk < 2u) return 0u;
    return (mbk < 8u) ? mbk : 8u;
}

// BM = 128 halves the weight re-reads; BM = 64 doubles the WG count when BM = 128 would leave CUs idle
// (< 2 WGs per CU on the 64-CU R9700).
constexpr uint64_t kP30w2Bm128MinBlocks = 128u;

void p30w2_launch_dec(hipStream_t s,
                      const void* a_i8,
                      const void* amax_f32,
                      const void* sum_a_i32,
                      const void* w_payload,
                      const void* s_row_f16,
                      const void* out_signs_u32,
                      void* y_out,
                      const FitqDenseParams& p) {
    const uint32_t ld_out = (p.out_stride > 0u) ? p.out_stride : p.N;
    auto run = [&]<uint32_t kNG, uint32_t kKG, bool kRot>() {
        constexpr uint32_t BN       = 32u * kNG;
        constexpr uint32_t kThreads = 32u * kNG * kKG;
        const uint32_t     groups   = (p.N + BN - 1u) / BN;
        const uint32_t     grid_x   = avoid_2048_wave_stall(groups, 1u, kThreads);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_p8_dec_nosk_p30w2<kNG, kKG, kRot>),
                           dim3(grid_x), dim3(kThreads), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           static_cast<const uint8_t*>(w_payload),
                           static_cast<const uint16_t*>(s_row_f16),
                           static_cast<const uint32_t*>(out_signs_u32),
                           y_out,
                           p.M, p.N, p.K, p.rot_out, p.out_is_f32, ld_out,
                           static_cast<uint16_t*>(p.y_out2), p.split_n);
    };
    g_p30w2_dec_launches.fetch_add(1u, std::memory_order_relaxed);
    if (p.rot_out > 1u) {
        g_p30w2_dec_rot_launches.fetch_add(1u, std::memory_order_relaxed);
        run.template operator()<4u, 4u, true>();   // BN = 128, 512 threads (4 N-waves x 4 K-waves)
    } else {
        run.template operator()<1u, 8u, false>();  // BN = 32, 256 threads
    }
}

} // namespace

// ---- public gates ----
bool fitq_p8_dec_nosk_p30w2_enabled() noexcept {
    const int ov = g_p30w2_dec_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* s = std::getenv("MAGNETO_FITQ_P8_DEC_NOSK_P30W2");
        return s != nullptr && s[0] != '\0' && s[0] != '0';  // [P30W2] pruned to opt-in default 0
    }();
    return env_on;
}

bool fitq_p8_pf_gemm_p30w2_enabled() noexcept {
    const int ov = g_p30w2_pf_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = p30w2_env_on("MAGNETO_FITQ_P8_PF_GEMM_P30W2");
    return env_on;
}

void fitq_set_p8_dec_nosk_p30w2_override_for_test(int mode) {
    g_p30w2_dec_override.store(mode, std::memory_order_relaxed);
}

void fitq_set_p8_pf_gemm_p30w2_override_for_test(int mode) {
    g_p30w2_pf_override.store(mode, std::memory_order_relaxed);
}

void fitq_set_p8_pf_gemm_p30w2_bm_override_for_test(int bm) {
    g_p30w2_pf_bm_override.store(bm, std::memory_order_relaxed);
}

uint32_t fitq_p8_dec_nosk_p30w2_rot_min_groups() noexcept {
    const int ov = g_p30w2_rot_min_groups_override.load(std::memory_order_relaxed);
    if (ov > 0) return static_cast<uint32_t>(ov);
    static const uint32_t env_v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_FITQ_P8_DEC_NOSK_P30W2_ROT_MIN_GROUPS");
        if (s == nullptr || s[0] == '\0') return kFitqP30w2DecRotMinGroupsDefault;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s || x == 0ul) return kFitqP30w2DecRotMinGroupsDefault;
        return static_cast<uint32_t>(x > 65536ul ? 65536ul : x);
    }();
    return env_v;
}

void fitq_set_p8_dec_nosk_p30w2_rot_min_groups_override_for_test(int groups) {
    g_p30w2_rot_min_groups_override.store(groups, std::memory_order_relaxed);
}

bool fitq_p8_dec_nosk_p30w2_eligible(const FitqDenseParams& p) noexcept {
    if (!fitq_p8_dec_nosk_p30w2_enabled()) return false;
    if (p.kind != FitqStorageKind::Plain8) return false;
    if (p.M == 0u || p.M > kFitqP30w2DecMaxM) return false;
    if (p.K < 64u || (p.K & 63u) != 0u) return false;
    if (p.N == 0u || p.N > kFitqP30w2DecMaxN) return false;
    if (!p30w2_rot_ok(p.rot_out)) return false;
    if (p.rot_out > 1u && (p.N + 127u) / 128u < fitq_p8_dec_nosk_p30w2_rot_min_groups()) return false;
    return true;
}

bool fitq_p8_pf_gemm_p30w2_eligible(const FitqDenseParams& p) noexcept {
    return fitq_p8_pf_gemm_p30w2_enabled() && p.kind == FitqStorageKind::Plain8 && p.M >= kFitqP30w2PfMinM &&
           p.K >= 64u && (p.K & 63u) == 0u && p.N != 0u && p30w2_rot_ok(p.rot_out);
}

FitqP30w2Counters fitq_p30w2_dense_counters() noexcept {
    FitqP30w2Counters c{};
    c.dec     = g_p30w2_dec_launches.load(std::memory_order_relaxed);
    c.dec_rot = g_p30w2_dec_rot_launches.load(std::memory_order_relaxed);
    c.pf      = g_p30w2_pf_launches.load(std::memory_order_relaxed);
    c.pf_bm64 = g_p30w2_pf_bm64_launches.load(std::memory_order_relaxed);
    return c;
}

void fitq_reset_p30w2_dense_counters_for_test() noexcept {
    g_p30w2_dec_launches.store(0u, std::memory_order_relaxed);
    g_p30w2_dec_rot_launches.store(0u, std::memory_order_relaxed);
    g_p30w2_pf_launches.store(0u, std::memory_order_relaxed);
    g_p30w2_pf_bm64_launches.store(0u, std::memory_order_relaxed);
}

// ---- public launchers ----
void launch_fitq_dense_p8_p30w2(void* stream,
                                const void* a_i8,
                                const void* amax_f32,
                                const void* sum_a_i32,
                                const void* w_payload,
                                const void* s_row_f16,
                                const void* out_signs_u32,
                                void* y_out,
                                const FitqDenseParams& p,
                                void* splitk_ws) {
    if (p.M == 0u || p.N == 0u || p.K == 0u) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const bool ptrs = p30w2_ptrs_ok(a_i8, w_payload, out_signs_u32, p.rot_out);

    if (ptrs && fitq_p8_dec_nosk_p30w2_eligible(p)) {
        p30w2_launch_dec(s, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out, p);
        return;
    }
    if (!(ptrs && fitq_p8_pf_gemm_p30w2_eligible(p))) {
        launch_fitq_dense_p8_r128_pf_p30(stream, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out,
                                         p, splitk_ws);
        return;
    }

    const uint32_t nbk    = (p.N + 127u) / 128u;
    const uint32_t ld_out = (p.out_stride > 0u) ? p.out_stride : p.N;
    const int      bm_ov  = g_p30w2_pf_bm_override.load(std::memory_order_relaxed);
    uint32_t bm = 0u;
    if (bm_ov == 64 || bm_ov == 128) {
        bm = static_cast<uint32_t>(bm_ov);
    } else {
        bm = (static_cast<uint64_t>(nbk) * ((p.M + 127u) / 128u) >= kP30w2Bm128MinBlocks) ? 128u : 64u;
    }
    auto run = [&]<uint32_t BM>() {
        const uint32_t mbk    = (p.M + BM - 1u) / BM;
        const uint32_t grid_x = avoid_2048_wave_stall(nbk * mbk, 1u, 256u);
        const uint32_t swz_gm = p30w2_swizzle_gm(mbk, nbk);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_fitq_p8_pf_gemm_p30w2<BM>),
                           dim3(grid_x), dim3(256), 0, s,
                           static_cast<const int8_t*>(a_i8),
                           static_cast<const float*>(amax_f32),
                           static_cast<const int32_t*>(sum_a_i32),
                           static_cast<const uint8_t*>(w_payload),
                           static_cast<const uint16_t*>(s_row_f16),
                           static_cast<const uint32_t*>(out_signs_u32),
                           y_out,
                           p.M, p.N, p.K, p.rot_out, p.out_is_f32, ld_out,
                           static_cast<uint16_t*>(p.y_out2), p.split_n, swz_gm);
    };
    g_p30w2_pf_launches.fetch_add(1u, std::memory_order_relaxed);
    if (bm == 64u) {
        g_p30w2_pf_bm64_launches.fetch_add(1u, std::memory_order_relaxed);
        run.template operator()<64u>();
    } else {
        run.template operator()<128u>();
    }
}

void launch_fitq_dense_a8_simt_p30w2(void* stream,
                                     const void* a_i8,
                                     const void* amax_f32,
                                     const void* sum_a_i32,
                                     const void* w_payload,
                                     const void* s_row_f16,
                                     const void* out_signs_u32,
                                     void* y_out,
                                     const FitqDenseParams& p,
                                     void* splitk_f32_scratch) {
    if (p.M == 0u || p.N == 0u || p.K == 0u) return;
    if (p30w2_ptrs_ok(a_i8, w_payload, out_signs_u32, p.rot_out) && fitq_p8_dec_nosk_p30w2_eligible(p)) {
        p30w2_launch_dec(static_cast<hipStream_t>(stream), a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16,
                         out_signs_u32, y_out, p);
        return;
    }
    launch_fitq_dense_a8_simt(stream, a_i8, amax_f32, sum_a_i32, w_payload, s_row_f16, out_signs_u32, y_out, p,
                              splitk_f32_scratch);
}

} // namespace magneto::kernels
