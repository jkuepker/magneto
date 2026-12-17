// tools/pack_exl3_moe_gpu.hip -- [P25-W4] OFFLINE GPU packer for 3bpw (`KB = 3`) EXL3-INT8 `mul24` trellis tiles (gfx1201).
//
// OFFLINE TOOLING ONLY (never linked into `magneto-serve` / `magneto-bench`). Driven from `tools/pack_qwen4_3bpw_moe.py` through the
// C ABI below (`ctypes`), or standalone (`-DPACK_EXL3_MOE_STANDALONE`, `--smoke`).
//
// Build (shared library for the Python driver, and the standalone smoke binary):
//   hipcc --offload-arch=gfx1201 -O3 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -shared -fPIC \
//         -o libpack_exl3_moe.so tools/pack_exl3_moe_gpu.hip
//   hipcc --offload-arch=gfx1201 -O3 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -DPACK_EXL3_MOE_STANDALONE \
//         -o pack_exl3_moe_smoke tools/pack_exl3_moe_gpu.hip && ./pack_exl3_moe_smoke --smoke
//
// Format (bit-exact with `core/kernels/exl3_device.cuh` `extract_mul1_states<3u>` + `mul24_decode1_i8_u8`, and with
// `tools/pack_exl3_int8.py`): a 16 x 16 tile is a circular MSB-first 768-bit stream of 256 3-bit chunks (chunk t = stream bits
// [3t, 3t + 3)), stored as 24 uint32 words (== 48 little-endian int16). Trellis state t (t = lane * 8 + j, element
// (k, n) = (8 (lane >> 4) + j, lane & 15)) is the 16-bit window ENDING at chunk t:
//     state_t = ((state_{t-1} << 3) | chunk_t) & 0xFFFF,   state_{-1} = state_255   (circular / tail-biting)
//     W_trellis(state) = 0.027069091796875 * q_i8,  q_i8 = ((byte_sum(state * 0x00DCD12D) + 3) >> 2) - 128   (exact in FP32)
// The kernel receives the 256 targets of each tile already in STATE order (the Python driver gathers them), so it never depends
// on the (k, n) element map.
//
// Algorithm: EXACT 2-pass tail-biting Viterbi over the 13-bit trellis memory (== the 65,536-state Viterbi of
// `pack_exl3_int8.py`, NOT an approximation). With 3-bit chunks, state_{t+1} = ((state_t << 3) | c) & 0xFFFF keeps only bits
// 0..12 of state_t, so every future decoded value depends on x_t = state_t & 0x1FFF alone: merging the 8 states that share x_t
// (keeping the cheapest) loses nothing. Recursion over the 8192 13-bit states x:
//     C_t[x] = min_{top = 0..7} ( C_{t-1}[(top << 10) | (x >> 3)] + (W((top << 13) | x) - target_t)^2 )
//   (candidate = predecessor cost + squared error, three separately rounded FP32 ops; first strict minimum over `top` ascending:
//   the op order of `_viterbi_np_pass`). The full 16-bit state of the survivor is (top << 13) | x: no state array is stored.
//   Pass 1: C_{-1} = 0 everywhere, f = argmin_x C_255 (ties -> lowest x). Pass 2: C_{-1}[x] = (x == f) ? 0 : +inf, read C_255[f]
//   and trace back from x_255 = f. Both ends carry the same 13-bit memory f, which is EXACTLY the circular-stream condition
//   (state_0 = ((state_255 << 3) | c0) & 0xFFFF only sees state_255 & 0x1FFF): the decoded windows of the packed stream are the
//   Viterbi path states, and C_255[f] is that path's squared error.
//   [P25-W4 design note] The 4096-bucket (12-bit) reduced-state variant with a 16-bit pinned end state was measured (pure-Python
//   mirror, Gaussian tiles, exact alpha * q scoring): aggregate rel_l2 1.69% worse than this exact recursion over 20 tiles
//   (per-tile 0.99x .. 1.07x), failing the "< 1.5% of exact" gate; the exact 13-bit recursion needs no `full_state` array and
//   only ONE 32 KiB LDS cost buffer (successors are staged in registers between two LDS-only barriers), at 2x the VALU.
//
// gfx1201 resources: 1 workgroup = 256 threads (8 wave32) = 1 tile at a time (persistent grid-stride loop over tiles).
//   Thread `tid` owns the 4 predecessor groups g = tid + 256 j (j = 0..3, g = x >> 3): 32 LDS reads (8 tops x 4 groups, consecutive
//   across lanes -> conflict-free), 4 x 8 x 8 candidates, 32 successor costs kept in registers -> `lds_barrier` -> 8 x 16 B stores
//   -> `lds_barrier`. LDS (dynamic, `PackLds`): cost 8192 F32 (32 KiB) + targets / chunks / reduction = 34,128 B (alignas 16).
//   Backpointers (3 bits per (t, x), nibble-packed: per step and thread ONE `uint4` = its 4 x 8 choices) live in a preallocated
//   per-workgroup global slot of 256 x 1024 x 4 B = 1 MiB (pass 2 only) -> constant-index register arrays only, no runtime-indexed
//   private arrays (PRIV = VSP = SSP = 0 by construction; verify with the ISA audit). Barriers: LDS-only (`s_barrier` +
//   workgroup/local fences). The single-lane traceback reads the backpointers of the other waves after `s_wait_storecnt 0` +
//   `s_barrier` through agent-scope atomic loads (served by L2, never a stale L0 line) -> no `global_inv` / `buffer_gl0_inv`.
//   Targets are sanitized (NaN -> 0) and clamped to |x| <= 1e4 (no FP32 overflow of the path costs).

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

namespace pexl3 {

constexpr uint32_t kStates       = 8192u; // 13-bit trellis memory
constexpr uint32_t kGroups       = 1024u; // predecessor groups g = x >> 3 (successors (g << 3) | sym share preds (top << 10) | g)
constexpr uint32_t kSteps        = 256u;  // trellis steps per 16 x 16 tile
constexpr uint32_t kThreads      = 256u;  // one workgroup; thread `tid` owns groups tid + 256 j, j = 0..3
constexpr uint32_t kGpt          = kGroups / kThreads; // 4
constexpr uint32_t kTileWords    = 24u;   // 768 bits
constexpr uint32_t kBpWordsStep  = kStates / 8u;                    // 4 bits / state -> 1024 uint32 per step
constexpr uint64_t kBpWordsWg    = uint64_t(kSteps) * kBpWordsStep; // per workgroup slot (1 MiB)
constexpr uint32_t kMul24        = 0x00DCD12Du;
constexpr uint32_t kTopMul       = 8192u * kMul24; // (top << 13) * 0x00DCD12D mod 2^32 == top * kTopMul
constexpr float    kAlpha        = 0.027069091796875f; // 887 / 2^15 == kMul24Alpha
constexpr float    kClamp        = 1.0e4f;
constexpr uint64_t kChunkTiles   = 32768u; // host <-> device staging chunk (32 MiB of targets)
constexpr int      kMaxDevices   = 16;
constexpr int      kAbiVersion   = 2;

static_assert(kGroups == kGpt * kThreads && kGpt == 4u, "4 groups per thread");

struct alignas(16) PackLds {
    float buf0[kStates]; // 32 KiB: C_{-1}, C_1, ..., C_255
    union Tail {
        float buf1[kStates]; // 32 KiB: C_0, C_2, ..., C_254
        struct {
            uint8_t  chunk[kSteps];
            float    rv[8];
            uint32_t ri[8];
            uint32_t f;
            uint32_t ok;
        } end;
    } u;
};
static_assert(sizeof(PackLds) == 64u * 1024u, "PackLds must fit the 64 KiB gfx1201 workgroup LDS");

// W_trellis from the 32-bit product p = (w16 * 0x00DCD12D) mod 2^32: alpha * (((byte_sum(p) + 3) >> 2 & 0xFF) - 128), exact in FP32.
__host__ __device__ __forceinline__ float mul24_value_p(uint32_t p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t bs = __builtin_amdgcn_sad_u8(p, 0u, 3u);
#else
    const uint32_t bs = 3u + (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + (p >> 24);
#endif
    return kAlpha * static_cast<float>(static_cast<int32_t>((bs >> 2) & 0xFFu) - 128);
}

// Bit-identical to `exl3_dev::mul24_decode1_i8_u8` (`v_mul_u32_u24` + `v_sad_u8`) scaled by alpha.
__host__ __device__ __forceinline__ float mul24_value(uint32_t w16) {
    return mul24_value_p((w16 & 0xFFFFFFu) * kMul24);
}

// c + (v - x)^2 as three separately rounded FP32 ops (identical on host and device; NumPy twin: `mn + d * d`).
__host__ __device__ __forceinline__ float cand_cost_v(float c, float v, float x) {
#pragma clang fp contract(off)
    const float d = v - x;
    const float e = d * d;
    return c + e;
}

__host__ __device__ __forceinline__ float sanitize_target(float v) {
    if (!(v == v)) return 0.0f;
    return (v > kClamp) ? kClamp : ((v < -kClamp) ? -kClamp : v);
}

// LDS-only (`g_inv = 0`) workgroup barrier (same pattern as `exl3_dev::lds_barrier`).
__device__ __forceinline__ void lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Waits until this wave's global stores are performed (written through to L2) -- no cache invalidation.
__device__ __forceinline__ void wait_global_stores() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#elif defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
#endif
}

// One predecessor group g: reads C[(top << 10) | g] (top = 0..7) from `src`, writes successor costs directly to `dst`,
// and returns the 8 chosen tops as nibbles (sym 0 in bits [3:0]).
__device__ __forceinline__ uint32_t step_group(const float* __restrict__ src, float* __restrict__ dst, uint32_t g, float x) {
#pragma clang fp contract(off)
    float pc[8];
#pragma unroll
    for (uint32_t top = 0u; top < 8u; ++top) pc[top] = src[(top << 10) | g];
    const uint32_t pg  = __umul24(g << 3, kMul24);
    uint32_t       bpw = 0u;
#pragma unroll
    for (uint32_t sym = 0u; sym < 8u; ++sym) {
        const uint32_t ps = pg + sym * kMul24;
        float          bc = cand_cost_v(pc[0], mul24_value_p(ps), x);
        uint32_t       bt = 0u;
#pragma unroll
        for (uint32_t top = 1u; top < 8u; ++top) {
            const float c = cand_cost_v(pc[top], mul24_value_p(ps + top * kTopMul), x);
            if (c < bc) {
                bc = c;
                bt = top;
            }
        }
        dst[(g << 3) | sym] = bc;
        bpw |= bt << (4u * sym);
    }
    return bpw;
}

// One trellis step over all 8192 states (`src` -> `dst`, single LDS-only barrier). `bp_step` == nullptr: no backpointers.
__device__ __forceinline__ void dp_step(const float* __restrict__ src, float* __restrict__ dst, uint32_t tid, float x,
                                        uint32_t* __restrict__ bp_step) {
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
#pragma unroll 1
    for (uint32_t j = 0u; j < kGpt; ++j) {
        const uint32_t bpw = step_group(src, dst, tid + kThreads * j, x);
        if (j == 0u)      w0 = bpw;
        else if (j == 1u) w1 = bpw;
        else if (j == 2u) w2 = bpw;
        else              w3 = bpw;
    }
    if (bp_step != nullptr) *reinterpret_cast<uint4*>(bp_step + 4u * tid) = make_uint4(w0, w1, w2, w3);
    lds_barrier(); // C_t visible in dst
}

// Persistent grid-stride packer. `tgt` [n_tiles][256] F32 (state order), `out_words` [n_tiles][24], `out_states` (nullable)
// [n_tiles][256] U16, `out_sqerr` (nullable) [n_tiles] F32 (= C_255[f] of pass 2 = sum_t (W(state_t) - x_t)^2 in step order),
// `bp_ws` [gridDim.x][256][1024] U32 backpointer slots, `bad` = count of tiles whose closure check failed (must stay 0).
__global__ __launch_bounds__(256, 1)
void k_pexl3_viterbi_kb3(const float* __restrict__ tgt, uint64_t n_tiles, uint32_t* __restrict__ out_words,
                         uint16_t* __restrict__ out_states, float* __restrict__ out_sqerr, uint32_t* __restrict__ bp_ws,
                         uint32_t* __restrict__ bad) {
    extern __shared__ __attribute__((aligned(16))) uint8_t s_pexl3_dyn[];
    PackLds&        L    = *reinterpret_cast<PackLds*>(s_pexl3_dyn);
    const uint32_t  tid  = threadIdx.x;
    const uint32_t  lane = tid & 31u;
    const uint32_t  wave = tid >> 5;
    uint32_t* const bp   = bp_ws + static_cast<uint64_t>(blockIdx.x) * kBpWordsWg;
    const float     inf  = __builtin_inff();

    for (uint64_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        uint32_t f = 0u;
        // Pass 0: free start, free end -> f = argmin_x C_255[x].
        // Pass 1: pinned at f -> record backpointers into `bp`.
#pragma unroll 1
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            for (uint32_t i = tid; i < kStates; i += kThreads) {
                L.buf0[i] = (pass == 0u || i == f) ? 0.0f : inf;
            }
            lds_barrier();
#pragma unroll 1
            for (uint32_t t = 0u; t < kSteps; ++t) {
                const float* const src = ((t & 1u) == 0u) ? L.buf0 : L.u.buf1;
                float* const       dst = ((t & 1u) == 0u) ? L.u.buf1 : L.buf0;
                const float        xt  = sanitize_target(tgt[tile * kSteps + t]);
                dp_step(src, dst, tid, xt, (pass == 0u) ? nullptr : (bp + static_cast<uint64_t>(t) * kBpWordsStep));
            }
            if (pass == 0u) {
                const uint32_t x0 = tid * 32u;
                float          bv = L.buf0[x0];
                uint32_t       bi = x0;
                for (uint32_t i = 1u; i < 32u; ++i) {
                    const float v = L.buf0[x0 + i];
                    if (v < bv) {
                        bv = v;
                        bi = x0 + i;
                    }
                }
#pragma unroll
                for (uint32_t off = 16u; off >= 1u; off >>= 1) {
                    const float    ov = __shfl_xor(bv, static_cast<int>(off), 32);
                    const uint32_t oi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bi), static_cast<int>(off), 32));
                    if (ov < bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0u) {
                    L.u.end.rv[wave] = bv;
                    L.u.end.ri[wave] = bi;
                }
                lds_barrier();
                if (tid == 0u) {
                    float    v = L.u.end.rv[0];
                    uint32_t b = L.u.end.ri[0];
                    for (uint32_t w = 1u; w < 8u; ++w) {
                        if (L.u.end.rv[w] < v || (L.u.end.rv[w] == v && L.u.end.ri[w] < b)) {
                            v = L.u.end.rv[w];
                            b = L.u.end.ri[w];
                        }
                    }
                    L.u.end.f = b;
                }
                lds_barrier();
                f = L.u.end.f;
            }
        }
        wait_global_stores(); // this wave's backpointers reached L2 ...
        lds_barrier();        // ... for every wave (LDS-only barrier; the traceback reads L2 through agent-scope loads)

        // ---- traceback (one lane; 256 dependent L2 reads) ---------------------------------------------------------------------
        if (tid == 0u) {
            const float fin = L.buf0[f];
            uint32_t    x   = f;
            for (int32_t t = static_cast<int32_t>(kSteps) - 1; t >= 0; --t) {
                L.u.end.chunk[t]   = static_cast<uint8_t>(x & 7u);
                const uint32_t g   = x >> 3;
                const uint64_t idx = static_cast<uint64_t>(t) * kBpWordsStep + 4u * (g & (kThreads - 1u)) + (g >> 8);
                const uint32_t w   = __hip_atomic_load(bp + idx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const uint32_t top = (w >> (4u * (x & 7u))) & 7u;
                x                  = (top << 10) | g; // 13-bit memory of state_{t-1} = ((top << 13) | x_t) >> 3
            }
            L.u.end.ok = (fin < inf && x == f) ? 1u : 0u; // the path starts in the pinned memory
            if (out_sqerr != nullptr) out_sqerr[tile] = fin;
        }
        lds_barrier();

        // ---- emit the 768-bit stream (24 words) and the 256 path states ------------------------------------------------------
        if (tid < kTileWords) {
            uint32_t word = 0u;
            for (uint32_t bit = 0u; bit < 32u; ++bit) {
                const uint32_t pos = tid * 32u + bit;
                const uint32_t t   = pos / 3u;
                const uint32_t r   = pos - 3u * t; // 0 = chunk MSB
                word |= ((static_cast<uint32_t>(L.u.end.chunk[t]) >> (2u - r)) & 1u) << (31u - bit);
            }
            out_words[tile * kTileWords + tid] = word;
        }
        {
            // state_t = window ending at chunk t: chunks t-5 .. t; the virtual prefix chunk -j (j = 1..5) = (f >> 3 (j - 1)) & 7.
            uint32_t s = 0u;
            for (int32_t j = 5; j >= 0; --j) {
                const int32_t  idx = static_cast<int32_t>(tid) - j;
                const uint32_t c   = (idx >= 0) ? static_cast<uint32_t>(L.u.end.chunk[idx])
                                                : ((f >> (3u * static_cast<uint32_t>(-idx - 1))) & 7u);
                s                  = (s << 3) | c;
            }
            s &= 0xFFFFu;
            if (out_states != nullptr) out_states[tile * kSteps + tid] = static_cast<uint16_t>(s);
            const bool closure_bad = (tid == kSteps - 1u) && ((s & (kStates - 1u)) != f);
            if ((tid == 0u && L.u.end.ok == 0u) || closure_bad) atomicAdd(bad, 1u);
        }
        lds_barrier(); // `tgt` / `u` are rewritten by the next tile
    }
}

// =================================================================================================================================
// Host reference implementations (FP32 op-for-op twin of the kernel; 65,536-state Viterbi; bit readers)
// =================================================================================================================================
struct HostPack {
    std::vector<uint32_t> words;  // 24
    std::vector<uint16_t> states; // 256
    float                 sqerr = 0.0f;
    bool                  ok    = false;
};

// Op-for-op host twin of `k_pexl3_viterbi_kb3` (same recursion, same order, same tie rules, FP32).
HostPack host_dp13_viterbi(const float* x_in) {
#pragma clang fp contract(off)
    HostPack             r;
    std::vector<float>   cost(kStates), nxt(kStates);
    std::vector<uint8_t> bpt(static_cast<size_t>(kSteps) * kStates);
    float                x[kSteps];
    for (uint32_t t = 0u; t < kSteps; ++t) x[t] = sanitize_target(x_in[t]);
    auto run = [&](bool keep_bp) {
        for (uint32_t t = 0u; t < kSteps; ++t) {
            for (uint32_t xs = 0u; xs < kStates; ++xs) {
                const uint32_t g  = xs >> 3;
                float          bc = cand_cost_v(cost[g], mul24_value(xs), x[t]);
                uint32_t       bt = 0u;
                for (uint32_t top = 1u; top < 8u; ++top) {
                    const float c = cand_cost_v(cost[(top << 10) | g], mul24_value((top << 13) | xs), x[t]);
                    if (c < bc) {
                        bc = c;
                        bt = top;
                    }
                }
                nxt[xs] = bc;
                if (keep_bp) bpt[static_cast<size_t>(t) * kStates + xs] = static_cast<uint8_t>(bt);
            }
            cost.swap(nxt);
        }
    };
    std::fill(cost.begin(), cost.end(), 0.0f);
    run(false);
    uint32_t f = 0u;
    for (uint32_t i = 1u; i < kStates; ++i) {
        if (cost[i] < cost[f]) f = i;
    }
    const float inf = std::numeric_limits<float>::infinity();
    std::fill(cost.begin(), cost.end(), inf);
    cost[f] = 0.0f;
    run(true);
    r.sqerr = cost[f];
    uint8_t  chunk[kSteps];
    uint32_t xs = f;
    for (int32_t t = static_cast<int32_t>(kSteps) - 1; t >= 0; --t) {
        chunk[t]           = static_cast<uint8_t>(xs & 7u);
        const uint32_t top = bpt[static_cast<size_t>(t) * kStates + xs];
        xs                 = (top << 10) | (xs >> 3);
    }
    r.ok = (r.sqerr < inf) && (xs == f);
    r.words.assign(kTileWords, 0u);
    for (uint32_t pos = 0u; pos < kTileWords * 32u; ++pos) {
        const uint32_t t = pos / 3u, q = pos - 3u * (pos / 3u);
        r.words[pos >> 5] |= ((static_cast<uint32_t>(chunk[t]) >> (2u - q)) & 1u) << (31u - (pos & 31u));
    }
    r.states.resize(kSteps);
    uint32_t s = f; // state_{-1} & 0x1FFF == f (its top 3 bits never reach a window)
    for (uint32_t t = 0u; t < kSteps; ++t) {
        s           = ((s << 3) | chunk[t]) & 0xFFFFu;
        r.states[t] = static_cast<uint16_t>(s);
    }
    r.ok = r.ok && ((s & (kStates - 1u)) == f);
    return r;
}

// The 65,536-state formulation of `tools/pack_exl3_int8.py` (FP32, exact `alpha * q` values): cost16_t[s'] = mn_{t-1}[s' >> 3] +
// (W(s') - x_t)^2, mn_t[low] = min_top cost16_t[(top << 13) | low]. Returns the path states (cross-check of the 13-bit recursion).
std::vector<uint16_t> host_exact_viterbi(const float* x_in) {
#pragma clang fp contract(off)
    constexpr uint32_t S = 65536u, NB = 8192u;
    std::vector<float>   lut(S), cost(S), mn(NB);
    std::vector<uint8_t> bp(static_cast<size_t>(kSteps) * NB);
    float                x[kSteps];
    for (uint32_t t = 0u; t < kSteps; ++t) x[t] = sanitize_target(x_in[t]);
    for (uint32_t s = 0u; s < S; ++s) lut[s] = mul24_value(s);
    const float inf = std::numeric_limits<float>::infinity();
    auto pass = [&](int32_t start_low, int32_t end_low, std::vector<uint16_t>* states) -> uint32_t {
        for (uint32_t s = 0u; s < S; ++s) cost[s] = (start_low < 0 || (s & (NB - 1u)) == static_cast<uint32_t>(start_low)) ? 0.0f : inf;
        for (uint32_t t = 0u; t < kSteps; ++t) {
            for (uint32_t low = 0u; low < NB; ++low) {
                float   bv = cost[low];
                uint8_t bt = 0u;
                for (uint32_t top = 1u; top < 8u; ++top) {
                    const float v = cost[(top << 13) | low];
                    if (v < bv) {
                        bv = v;
                        bt = static_cast<uint8_t>(top);
                    }
                }
                mn[low]                               = bv;
                bp[static_cast<size_t>(t) * NB + low] = bt;
            }
            for (uint32_t s = 0u; s < S; ++s) cost[s] = cand_cost_v(mn[s >> 3], lut[s], x[t]);
        }
        uint32_t se = 0u;
        float    bv = inf;
        for (uint32_t s = 0u; s < S; ++s) {
            if (end_low >= 0 && (s & (NB - 1u)) != static_cast<uint32_t>(end_low)) continue;
            if (cost[s] < bv) {
                bv = cost[s];
                se = s;
            }
        }
        if (states != nullptr) {
            states->assign(kSteps, 0u);
            uint32_t s = se;
            for (int32_t t = static_cast<int32_t>(kSteps) - 1; t >= 0; --t) {
                (*states)[t]       = static_cast<uint16_t>(s);
                const uint32_t low = s >> 3;
                s                  = (static_cast<uint32_t>(bp[static_cast<size_t>(t) * NB + low]) << 13) | low;
            }
        }
        return se;
    };
    const uint32_t        s_end1 = pass(-1, -1, nullptr);
    const int32_t         fl     = static_cast<int32_t>(s_end1 & (NB - 1u));
    std::vector<uint16_t> st;
    (void)pass(fl, fl, &st);
    return st;
}

// Independent circular bit reader: state t = the 16-bit MSB-first window ending at stream bit (t + 257) * 3 mod 768.
void host_states_from_words(const uint32_t* w, uint16_t* out) {
    for (uint32_t t = 0u; t < kSteps; ++t) {
        const uint32_t start = ((t + 257u) * 3u - 16u) % 768u;
        uint32_t       v     = 0u;
        for (uint32_t b = 0u; b < 16u; ++b) {
            const uint32_t p = (start + b) % 768u;
            v                = (v << 1) | ((w[p >> 5] >> (31u - (p & 31u))) & 1u);
        }
        out[t] = static_cast<uint16_t>(v);
    }
}

inline uint32_t host_funnel(uint32_t hi, uint32_t lo, uint32_t s) {
    s &= 31u;
    return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
}

// Line-by-line host port of `make_mul1_lane_map<3u>` + `load_tile_words<3u>` + `extract_mul1_states<3u>` (2-shuffle form).
void host_lane_states_kb3(const uint32_t* tp, uint16_t* out) {
    uint32_t m0[32];
    for (uint32_t lane = 0u; lane < 32u; ++lane) m0[lane] = (lane < 24u) ? tp[lane] : 0u;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t e0 = (lane * 8u + 257u) * 3u;
        const uint32_t s0 = (e0 - 16u) % 768u;
        const uint32_t q  = s0 >> 5;
        const uint32_t so = s0 & 31u;
        uint32_t       wi[2];
        for (uint32_t t = 0u; t < 2u; ++t) {
            const uint32_t i = q + t;
            wi[t]            = (i >= 24u) ? (i - 24u) : i;
        }
        const uint32_t W0   = m0[wi[0] & 31u];
        const uint32_t W1   = m0[wi[1] & 31u];
        const uint32_t S0   = (W0 << so) | ((W1 >> 1) >> (31u - so));
        const uint32_t S1   = W1 << so;
        const uint32_t v[8] = {(S0 >> 16) & 0xFFFFu, (S0 >> 13) & 0xFFFFu, (S0 >> 10) & 0xFFFFu, (S0 >> 7) & 0xFFFFu,
                               (S0 >> 4) & 0xFFFFu,  (S0 >> 1) & 0xFFFFu,  host_funnel(S0, S1, 30u) & 0xFFFFu,
                               host_funnel(S0, S1, 27u) & 0xFFFFu};
        for (uint32_t j = 0u; j < 8u; ++j) out[lane * 8u + j] = static_cast<uint16_t>(v[j]);
    }
}

// =================================================================================================================================
// Device context + packing driver
// =================================================================================================================================
struct DevCtx {
    bool        init     = false;
    float*      d_tgt    = nullptr;
    uint32_t*   d_words  = nullptr;
    uint16_t*   d_states = nullptr;
    float*      d_err    = nullptr;
    uint32_t*   d_bp     = nullptr;
    uint32_t*   d_bad    = nullptr;
    uint32_t    grid     = 0u;
    hipStream_t stream   = nullptr;
};

std::mutex g_mu[kMaxDevices];
DevCtx     g_ctx[kMaxDevices];

void set_err(char* buf, uint64_t len, const std::string& m) {
    if (buf == nullptr || len == 0u) return;
    const size_t n = std::min<size_t>(m.size(), static_cast<size_t>(len - 1u));
    std::memcpy(buf, m.data(), n);
    buf[n] = '\0';
}

#define PEXL3_TRY(expr)                                                                                       \
    do {                                                                                                      \
        const hipError_t _e = (expr);                                                                         \
        if (_e != hipSuccess) {                                                                               \
            set_err(errbuf, errlen, std::string(#expr) + " failed: " + hipGetErrorString(_e));                \
            return 2;                                                                                         \
        }                                                                                                     \
    } while (0)

void ctx_release(DevCtx& c) {
    if (!c.init) return;
    (void)hipFree(c.d_tgt);
    (void)hipFree(c.d_words);
    (void)hipFree(c.d_states);
    (void)hipFree(c.d_err);
    (void)hipFree(c.d_bp);
    (void)hipFree(c.d_bad);
    if (c.stream != nullptr) (void)hipStreamDestroy(c.stream);
    c = DevCtx{};
}

int ctx_init(int device, DevCtx& c, char* errbuf, uint64_t errlen) {
    if (c.init) return 0;
    PEXL3_TRY(hipSetDevice(device));
    hipDeviceProp_t prop{};
    PEXL3_TRY(hipGetDeviceProperties(&prop, device));
    if (static_cast<size_t>(prop.sharedMemPerBlock) < sizeof(PackLds)) {
        set_err(errbuf, errlen, "device sharedMemPerBlock < sizeof(PackLds)");
        return 1;
    }
    (void)hipFuncSetAttribute(reinterpret_cast<const void*>(k_pexl3_viterbi_kb3),
                              hipFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PackLds)));
    const uint32_t units = prop.multiProcessorCount > 0 ? static_cast<uint32_t>(prop.multiProcessorCount) : 64u;
    c.grid               = units; // 64 KiB LDS / workgroup (1 WG/CU), 1 MiB backpointer slot each (64 MiB for 64 units)
    PEXL3_TRY(hipStreamCreateWithFlags(&c.stream, hipStreamNonBlocking));
    PEXL3_TRY(hipMalloc(reinterpret_cast<void**>(&c.d_tgt), kChunkTiles * kSteps * sizeof(float)));
    PEXL3_TRY(hipMalloc(reinterpret_cast<void**>(&c.d_words), kChunkTiles * kTileWords * sizeof(uint32_t)));
    PEXL3_TRY(hipMalloc(reinterpret_cast<void**>(&c.d_states), kChunkTiles * kSteps * sizeof(uint16_t)));
    PEXL3_TRY(hipMalloc(reinterpret_cast<void**>(&c.d_err), kChunkTiles * sizeof(float)));
    PEXL3_TRY(hipMalloc(reinterpret_cast<void**>(&c.d_bp), static_cast<uint64_t>(c.grid) * kBpWordsWg * sizeof(uint32_t)));
    PEXL3_TRY(hipMalloc(reinterpret_cast<void**>(&c.d_bad), sizeof(uint32_t)));
    c.init = true;
    return 0;
}

int pack_impl(int device, const float* tgt, uint64_t n_tiles, uint32_t* out_words, uint16_t* out_states, float* out_sqerr,
              uint64_t* out_bad, char* errbuf, uint64_t errlen) {
    if (device < 0 || device >= kMaxDevices) {
        set_err(errbuf, errlen, "device id out of range");
        return 1;
    }
    if (n_tiles == 0u) return 0;
    if (tgt == nullptr || out_words == nullptr) {
        set_err(errbuf, errlen, "null tgt / out_words");
        return 1;
    }
    std::lock_guard<std::mutex> lock(g_mu[device]);
    DevCtx&                     c = g_ctx[device];
    if (const int e = ctx_init(device, c, errbuf, errlen); e != 0) return e;
    PEXL3_TRY(hipSetDevice(device));
    uint64_t bad_total = 0u;
    for (uint64_t t0 = 0u; t0 < n_tiles; t0 += kChunkTiles) {
        const uint64_t n = std::min<uint64_t>(kChunkTiles, n_tiles - t0);
        PEXL3_TRY(hipMemcpyAsync(c.d_tgt, tgt + t0 * kSteps, n * kSteps * sizeof(float), hipMemcpyHostToDevice, c.stream));
        PEXL3_TRY(hipMemsetAsync(c.d_bad, 0, sizeof(uint32_t), c.stream));
        const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>(c.grid, n));
        hipLaunchKernelGGL(k_pexl3_viterbi_kb3, dim3(grid), dim3(kThreads), sizeof(PackLds), c.stream, c.d_tgt, n, c.d_words,
                           out_states != nullptr ? c.d_states : nullptr, out_sqerr != nullptr ? c.d_err : nullptr, c.d_bp,
                           c.d_bad);
        PEXL3_TRY(hipGetLastError());
        PEXL3_TRY(hipMemcpyAsync(out_words + t0 * kTileWords, c.d_words, n * kTileWords * sizeof(uint32_t), hipMemcpyDeviceToHost,
                                 c.stream));
        if (out_states != nullptr) {
            PEXL3_TRY(hipMemcpyAsync(out_states + t0 * kSteps, c.d_states, n * kSteps * sizeof(uint16_t), hipMemcpyDeviceToHost,
                                     c.stream));
        }
        if (out_sqerr != nullptr) {
            PEXL3_TRY(hipMemcpyAsync(out_sqerr + t0, c.d_err, n * sizeof(float), hipMemcpyDeviceToHost, c.stream));
        }
        uint32_t bad = 0u;
        PEXL3_TRY(hipMemcpyAsync(&bad, c.d_bad, sizeof(uint32_t), hipMemcpyDeviceToHost, c.stream));
        PEXL3_TRY(hipStreamSynchronize(c.stream));
        bad_total += bad;
    }
    if (out_bad != nullptr) *out_bad = bad_total;
    if (bad_total != 0u) {
        set_err(errbuf, errlen, "tail-biting closure failed on " + std::to_string(bad_total) + " tile(s)");
        return 3;
    }
    return 0;
}

// Deterministic Gaussian targets (xorshift64* + Box-Muller) and edge tiles.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 1ULL) {}
    uint64_t u64() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
    double uni() { return static_cast<double>(u64() >> 11) * (1.0 / 9007199254740992.0); }
    double gauss() {
        double u1 = uni();
        if (u1 < 1e-300) u1 = 1e-300;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * uni());
    }
};

int selftest_impl(int device, uint32_t n_tiles, uint64_t seed, double* metrics, char* errbuf, uint64_t errlen) {
    constexpr uint32_t kEdge = 6u;
    if (n_tiles < kEdge + 8u) n_tiles = kEdge + 8u;
    double sigma = 0.0;
    for (uint32_t s = 0u; s < 65536u; ++s) sigma += static_cast<double>(mul24_value(s)) * mul24_value(s);
    sigma = std::sqrt(sigma / 65536.0);
    std::vector<float> tgt(static_cast<size_t>(n_tiles) * kSteps);
    Rng                rng(seed);
    for (uint32_t i = 0u; i < n_tiles; ++i) {
        float* x = &tgt[static_cast<size_t>(i) * kSteps];
        for (uint32_t t = 0u; t < kSteps; ++t) {
            float v = static_cast<float>(rng.gauss() * sigma);
            switch (i) { // edge tiles first: zeros, codebook max, ramp, alternating, NaN / inf (sanitized), huge (clamped)
                case 0u: v = 0.0f; break;
                case 1u: v = 3.4f; break;
                case 2u: v = -3.5f + 7.0f * static_cast<float>(t) / 255.0f; break;
                case 3u: v = (t & 1u) ? 2.0f : -2.0f; break;
                case 4u: v = (t % 3u == 0u) ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity(); break;
                case 5u: v = (t & 1u) ? 1.0e6f : -1.0e6f; break;
                default: break;
            }
            x[t] = v;
        }
    }
    std::vector<uint32_t> words(static_cast<size_t>(n_tiles) * kTileWords);
    std::vector<uint16_t> states(static_cast<size_t>(n_tiles) * kSteps);
    std::vector<float>    sqerr(n_tiles);
    uint64_t              bad = 0u;
    const auto            t0  = std::chrono::steady_clock::now();
    if (const int e = pack_impl(device, tgt.data(), n_tiles, words.data(), states.data(), sqerr.data(), &bad, errbuf, errlen);
        e != 0) {
        return e;
    }
    const double gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    uint64_t mis_reader = 0u, mis_lane = 0u, mis_rec = 0u, mis_err = 0u, mis_ref = 0u, n_ref = 0u, mis_ex = 0u;
    double   e_gpu = 0.0, e_ex = 0.0, nrm = 0.0;
    uint32_t n_ex = 0u;
    for (uint32_t i = 0u; i < n_tiles; ++i) {
        const uint32_t* w  = &words[static_cast<size_t>(i) * kTileWords];
        const uint16_t* st = &states[static_cast<size_t>(i) * kSteps];
        const float*    x  = &tgt[static_cast<size_t>(i) * kSteps];
        uint16_t        rd[kSteps], ln[kSteps];
        host_states_from_words(w, rd);
        host_lane_states_kb3(w, ln);
        bool r_ok = true, l_ok = true, c_ok = true;
        for (uint32_t t = 0u; t < kSteps; ++t) {
            r_ok                = r_ok && (rd[t] == st[t]);
            l_ok                = l_ok && (ln[t] == rd[t]);
            const uint32_t prev = rd[(t + kSteps - 1u) % kSteps];
            c_ok                = c_ok && (rd[t] == (((prev << 3) | (rd[t] & 7u)) & 0xFFFFu));
        }
        mis_reader += r_ok ? 0u : 1u;
        mis_lane += l_ok ? 0u : 1u;
        mis_rec += c_ok ? 0u : 1u;
        {
            float acc = 0.0f; // same op order as the kernel's path cost (C_t = C_{t-1} + e_t)
            for (uint32_t t = 0u; t < kSteps; ++t) acc = cand_cost_v(acc, mul24_value(st[t]), sanitize_target(x[t]));
            mis_err += (acc == sqerr[i]) ? 0u : 1u;
        }
        if (n_ref < 16u) { // op-for-op FP32 host twin: identical stream
            const HostPack hp = host_dp13_viterbi(x);
            mis_ref += (hp.ok && std::memcmp(hp.words.data(), w, kTileWords * sizeof(uint32_t)) == 0) ? 0u : 1u;
            ++n_ref;
        }
        if (i >= kEdge && n_ex < 8u) { // 65,536-state formulation on Gaussian tiles: same optimum
            const std::vector<uint16_t> ex = host_exact_viterbi(x);
            float                       a  = 0.0f; // `cand_cost_v`: separately rounded FP32 ops (fp contract off)
            for (uint32_t t = 0u; t < kSteps; ++t) a = cand_cost_v(a, mul24_value(ex[t]), sanitize_target(x[t]));
            mis_ex += (std::fabs(static_cast<double>(a) - sqerr[i]) <= 1e-6 * std::max(1.0, static_cast<double>(a))) ? 0u : 1u;
            e_gpu += sqerr[i];
            e_ex += a;
            for (uint32_t t = 0u; t < kSteps; ++t) nrm += static_cast<double>(x[t]) * x[t];
            ++n_ex;
        }
    }
    const double ratio = std::sqrt(e_gpu / std::max(e_ex, 1e-300));
    const double rel_g = std::sqrt(e_gpu / std::max(nrm, 1e-300));
    const double rel_e = std::sqrt(e_ex / std::max(nrm, 1e-300));
    if (metrics != nullptr) {
        const double m[13] = {static_cast<double>(n_tiles), static_cast<double>(mis_reader), static_cast<double>(mis_lane),
                              static_cast<double>(mis_rec), static_cast<double>(mis_err),    static_cast<double>(mis_ref),
                              static_cast<double>(n_ref),   ratio,                          rel_g,
                              rel_e,                        gpu_ms,                         static_cast<double>(bad),
                              static_cast<double>(mis_ex)};
        std::memcpy(metrics, m, sizeof(m));
    }
    std::string why;
    if (mis_reader) why += " circular-reader!=gpu_states=" + std::to_string(mis_reader);
    if (mis_lane) why += " lane_port!=reader=" + std::to_string(mis_lane);
    if (mis_rec) why += " recurrence=" + std::to_string(mis_rec);
    if (mis_err) why += " sqerr=" + std::to_string(mis_err);
    if (mis_ref) why += " host_twin=" + std::to_string(mis_ref);
    if (mis_ex) why += " cost!=65536-state_optimum=" + std::to_string(mis_ex);
    if (!(ratio <= 1.0 + 1e-6)) why += " rel_l2_ratio_vs_exact=" + std::to_string(ratio);
    if (!why.empty()) {
        set_err(errbuf, errlen, "selftest FAILED:" + why);
        return 4;
    }
    return 0;
}

} // namespace pexl3

// =================================================================================================================================
// C ABI (libpack_exl3_moe.so). Every function returns 0 on success; on failure a message is written to `errbuf` (if non-null).
// =================================================================================================================================
extern "C" {

int pexl3_abi_version(void) { return pexl3::kAbiVersion; }

int pexl3_device_count(void) {
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess) return 0;
    return n;
}

// Packs `n_tiles` 3bpw tiles. `tgt_f32` [n_tiles][256] (STATE order), `out_words_u32` [n_tiles][24] (== [n_tiles][48] int16 LE),
// `out_states_u16` (nullable) [n_tiles][256], `out_sqerr_f32` (nullable) [n_tiles]. Thread-safe per device (one mutex each).
int pexl3_pack_kb3(int device, const float* tgt_f32, uint64_t n_tiles, uint32_t* out_words_u32, uint16_t* out_states_u16,
                   float* out_sqerr_f32, char* errbuf, uint64_t errlen) {
    return pexl3::pack_impl(device, tgt_f32, n_tiles, out_words_u32, out_states_u16, out_sqerr_f32, nullptr, errbuf, errlen);
}

// GPU smoke: packs `n_tiles` (>= 14: 6 edge + Gaussian) tiles and checks them on the host. `metrics_f64` (nullable, 13 doubles):
// [n_tiles, reader_mismatch, lane_port_mismatch, recurrence_mismatch, sqerr_mismatch, host_twin_mismatch, host_twin_tiles,
//  rel_l2_ratio_vs_65536_state, rel_l2_gpu, rel_l2_65536_state, gpu_ms, closure_bad, cost_mismatch_vs_65536_state].
// Passes iff every mismatch is 0 (the GPU optimum == the 65,536-state optimum on every checked Gaussian tile).
int pexl3_selftest(int device, uint32_t n_tiles, uint64_t seed, double* metrics_f64, char* errbuf, uint64_t errlen) {
    return pexl3::selftest_impl(device, n_tiles, seed, metrics_f64, errbuf, errlen);
}

// Host-only FP32 twin of the kernel for ONE tile (no GPU needed): `out_words_u32` [24], `out_states_u16` (nullable) [256].
int pexl3_host_pack_kb3(const float* tgt_f32, uint32_t* out_words_u32, uint16_t* out_states_u16, float* out_sqerr_f32) {
    if (tgt_f32 == nullptr || out_words_u32 == nullptr) return 1;
    const pexl3::HostPack hp = pexl3::host_dp13_viterbi(tgt_f32);
    std::memcpy(out_words_u32, hp.words.data(), pexl3::kTileWords * sizeof(uint32_t));
    if (out_states_u16 != nullptr) std::memcpy(out_states_u16, hp.states.data(), pexl3::kSteps * sizeof(uint16_t));
    if (out_sqerr_f32 != nullptr) *out_sqerr_f32 = hp.sqerr;
    return hp.ok ? 0 : 3;
}

void pexl3_release(int device) {
    if (device < 0 || device >= pexl3::kMaxDevices) return;
    std::lock_guard<std::mutex> lock(pexl3::g_mu[device]);
    if (pexl3::g_ctx[device].init) (void)hipSetDevice(device);
    pexl3::ctx_release(pexl3::g_ctx[device]);
}

} // extern "C"

#if defined(PACK_EXL3_MOE_STANDALONE)
int main(int argc, char** argv) {
    int      device = 0;
    uint32_t tiles  = 4096u;
    uint64_t seed   = 25u;
    bool     smoke  = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--smoke") smoke = true;
        else if (a == "--device" && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (a == "--tiles" && i + 1 < argc) tiles = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else {
            std::fprintf(stderr, "usage: %s --smoke [--device N] [--tiles N] [--seed S]\n", argv[0]);
            return 2;
        }
    }
    if (!smoke) {
        std::fprintf(stderr, "usage: %s --smoke [--device N] [--tiles N] [--seed S]\n", argv[0]);
        return 2;
    }
    double    m[13]    = {};
    char      err[512] = {};
    const int rc       = pexl3_selftest(device, tiles, seed, m, err, sizeof(err));
    std::printf("pack_exl3_moe_gpu --smoke: tiles=%.0f reader_mismatch=%.0f lane_port_mismatch=%.0f recurrence_mismatch=%.0f "
                "sqerr_mismatch=%.0f host_twin_mismatch=%.0f/%.0f closure_bad=%.0f cost_vs_65536_state_mismatch=%.0f\n",
                m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[11], m[12]);
    std::printf("  rel_l2 gpu=%.5f 65536-state=%.5f ratio=%.6f  gpu=%.1f ms (%.0f tiles/s incl. H2D/D2H)\n", m[8], m[9], m[7],
                m[10], m[10] > 0.0 ? m[0] * 1000.0 / m[10] : 0.0);
    pexl3_release(device);
    if (rc != 0) {
        std::fprintf(stderr, "FAILED (%d): %s\n", rc, err);
        return 1;
    }
    std::printf("SMOKE PASSED\n");
    return 0;
}
#endif
