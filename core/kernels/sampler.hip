// kernels/sampler.hip — IEEE-Strict Wave32 GPU Sampler, Speculative Verification
// (Greedy / Philox4x32-10 Mode A Gumbel-Max / Zero-Bias Mode B norm(max(0, p-q))),
// and Teacher-Forced Prompt Logprobs Top-K + Actual Rank Extractor.
//
// CRITICAL NUMERICS RULES (§0, §5.4):
//   - MANDATORY `30.0f * tanhf(x / 30.0f)` softcap BEFORE any T>0 temperature scaling,
//     filtering, speculative rejection, or prompt_logprobs log-softmax!
//   - Greedy argmax (`T == 0`): strict lowest-ID tie-break (`+0 == -0`), NaN NEVER wins!
//   - Fixed-address `StepParams` support for HIP Graph capture/replay invariance.
//   - Compiled IEEE-strict (`-O3 -fno-fast-math -ffp-contract=off`) via `cmake/HipR9700.cmake`.

#include "attn_common.cuh"
#include "attn_launchers.hpp"

#include <cstdlib>

namespace magneto::k_attn {

void hip_launch_sample_keyed_gumbel_max(void* hip_stream, const SamplerLaunchArgs& a);

namespace {

bool spec_gumbel_keyed_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* e = std::getenv("MAGNETO_SPEC_GUMBEL_KEYED");
        return e != nullptr && e[0] != '\0' && !(e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

__device__ __forceinline__ uint64_t samp_splitmix64_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t samp_gumbel_pos_key(uint64_t seed, uint64_t pos) {
    return samp_splitmix64_mix(samp_splitmix64_mix(seed + 0x9E3779B97F4A7C15ULL) ^
                               (pos * 0xD1B54A32D192ED03ULL));
}

// Fast pure-float SplitMix64 keyed Gumbel(0, 1) noise:
//   u = (float(h >> 41) + 0.5f) * 2^-23 is exact in IEEE-754 FP32 for all 2^23 values,
//   strictly in [2^-24, 1 - 2^-24] subset (0, 1), so g = -logf(-logf(u)) is always finite!
__device__ __forceinline__ float samp_gumbel_keyed_f32(uint64_t pos_key, uint32_t token_id) {
    const uint64_t h = samp_splitmix64_mix(pos_key ^ static_cast<uint64_t>(token_id));
    const float    u = (static_cast<float>(h >> 41) + 0.5f) * (1.0f / 8388608.0f);
    return -logf(-logf(u));
}

constexpr uint32_t kSampChunks = 64u;
constexpr uint32_t kPlpMaxK    = 64u;

__device__ __forceinline__ bool samp_better(float va, int32_t ia, float vb, int32_t ib) {
    const bool na = is_nan_f32(va);
    const bool nb = is_nan_f32(vb);
    if (na != nb) return !na; // NaN NEVER wins
    if (va != vb) return va > vb;
    return ia < ib;           // Strict lowest-ID tie-break (+0 == -0 -> lower ID)
}

// Exact Philox4x32-10 PRNG (bit-identical across decode, verify, and CPU reference!)
__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(kM0, ctr.x);
        const uint32_t lo0 = kM0 * ctr.x;
        const uint32_t hi1 = __umulhi(kM1, ctr.z);
        const uint32_t lo1 = kM1 * ctr.z;
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += kW0;
        key.y += kW1;
    }
    return ctr;
}

__device__ __forceinline__ float samp_gumbel(uint32_t token_id, uint32_t pos, uint32_t stream_tag, uint2 key) {
    const uint32_t x = philox4x32_10(make_uint4(token_id, pos, stream_tag, 0u), key).x;
    const float    w = fminf((static_cast<float>(x) + 0.5f) * (1.0f / 4294967296.0f),
                             1.0f - 1.0f / 16777216.0f);
    const float    e = (w < 0.0625f)
                         ? w * (1.0f + w * (0.5f + w * (1.0f / 3.0f + w * (0.25f + 0.2f * w))))
                         : -logf(1.0f - w);
    return -logf(e);
}

__device__ __forceinline__ float samp_uniform(uint32_t pos, uint32_t lane_idx, uint2 key) {
    const uint32_t x = philox4x32_10(make_uint4(0x52454A45u, pos, lane_idx, 0u), key).x;
    return (static_cast<float>(x) + 0.5f) * (1.0f / 4294967296.0f);
}

struct EffectiveSampParams {
    uint32_t pos0;
    uint32_t seq_id;
    uint32_t step_index;
    float    temperature;
    float    inv_temp;
    float    top_p;
    int32_t  top_k;
    float    min_p;
    uint2    key;
    bool     ignore_eos;
    bool     is_sampled;
};

__device__ __forceinline__ EffectiveSampParams resolve_samp_params(const SamplerLaunchArgs& a) {
    EffectiveSampParams e{};
    const StepParams* sp = static_cast<const StepParams*>(a.step_params);
    if (sp != nullptr) {
        e.pos0        = sp->pos0;
        e.seq_id      = sp->seq_id;
        e.step_index  = sp->step_index;
        e.temperature = sp->temperature;
        e.top_p       = sp->top_p;
        e.top_k       = sp->top_k;
        e.min_p       = sp->min_p;
        e.key         = make_uint2(static_cast<uint32_t>(sp->rng_seed & 0xFFFFFFFFULL),
                                   static_cast<uint32_t>(sp->rng_seed >> 32));
        e.ignore_eos  = (sp->ignore_eos != 0u);
    } else {
        e.pos0        = a.pos0;
        e.seq_id      = 0u;
        e.step_index  = a.pos0;
        e.temperature = a.temperature;
        e.top_p       = a.top_p;
        e.top_k       = a.top_k;
        e.min_p       = a.min_p;
        e.key         = make_uint2(static_cast<uint32_t>(a.philox_seed & 0xFFFFFFFFULL),
                                   static_cast<uint32_t>(a.philox_seed >> 32));
        e.ignore_eos  = a.ignore_eos;
    }
    e.is_sampled = (e.temperature > 0.0f);
    e.inv_temp   = e.is_sampled ? (1.0f / e.temperature) : 1.0f;
    return e;
}

// ============================================================================
// 1. Prepare Logits: Mandatory Softcap-30 + Grammar Bitset + ignore_eos
// Grid: (ceil(V / 256), R, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void k_samp_prepare_logits(SamplerLaunchArgs a) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (i >= a.vocab_size || r >= a.num_rows) return;

    const EffectiveSampParams ep = resolve_samp_params(a);
    const uint64_t idx = static_cast<uint64_t>(r) * a.vocab_size + i;

    bool masked = false;
    if (a.grammar_mask != nullptr) {
        const uint32_t word = static_cast<const uint32_t*>(a.grammar_mask)[i >> 5u];
        if (((word >> (i & 31u)) & 1u) == 0u) masked = true;
    }
    if (ep.ignore_eos && static_cast<int32_t>(i) == kTokEos) {
        masked = true;
    }

    float* dst = static_cast<float*>(a.work_logits);
    if (masked) {
        dst[idx] = -INFINITY;
    } else {
        const float raw = static_cast<const float*>(a.logits)[idx];
        // Preserve NaN and ±INF; apply mandatory 30*tanh(x/30) softcap to all finite logits!
        dst[idx] = is_finite_f32(raw) ? softcap_f32(raw, a.softcap) : raw;
    }
}

// Sparse additive logit_bias application (after softcap, respects -INF / NaN)
__global__ void k_samp_apply_bias(SamplerLaunchArgs a) {
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (m >= a.bias_count || r >= a.num_rows) return;

    const int32_t tid = static_cast<const int32_t*>(a.logit_bias_ids)[m];
    if (tid < 0 || static_cast<uint32_t>(tid) >= a.vocab_size) return;

    const uint64_t idx = static_cast<uint64_t>(r) * a.vocab_size + static_cast<uint32_t>(tid);
    float* work = static_cast<float*>(a.work_logits);
    const float cur = work[idx];
    if (is_finite_f32(cur)) {
        work[idx] = cur + static_cast<const float*>(a.logit_bias_vals)[m];
    }
}

// ============================================================================
// 2. Softmax Stats (max_scaled, sum_exp) in 2 Parallel Stages
// ============================================================================
__global__ void k_samp_softmax_stats_s1(SamplerLaunchArgs a) {
    const uint32_t chunk = blockIdx.x;
    const uint32_t r     = blockIdx.y;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    if (chunk >= kSampChunks || r >= a.num_rows) return;

    const EffectiveSampParams ep = resolve_samp_params(a);
    const uint32_t chunk_sz = (a.vocab_size + kSampChunks - 1u) / kSampChunks;
    const uint32_t lo       = chunk * chunk_sz;
    const uint32_t hi       = min(lo + chunk_sz, a.vocab_size);
    const float*   row      = static_cast<const float*>(a.work_logits) + static_cast<uint64_t>(r) * a.vocab_size;

    float local_m = -INFINITY;
    for (uint32_t i = lo + tid; i < hi; i += 256u) {
        const float v = row[i];
        if (is_finite_f32(v)) local_m = fmaxf(local_m, v * ep.inv_temp);
    }
    local_m = wave_max_f32(local_m);

    __shared__ float s_buf[8];
    __shared__ float s_mc;
    if (lane == 0u) s_buf[wave] = local_m;
    __syncthreads();
    if (tid == 0u) {
        float mc = -INFINITY;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) mc = fmaxf(mc, s_buf[w]);
        s_mc = mc;
    }
    __syncthreads();
    const float m_chunk = s_mc;

    float local_s = 0.0f;
    if (is_finite_f32(m_chunk)) {
        for (uint32_t i = lo + tid; i < hi; i += 256u) {
            const float v = row[i];
            if (is_finite_f32(v)) local_s += expf(v * ep.inv_temp - m_chunk);
        }
    }
    local_s = wave_sum_f32(local_s);
    if (lane == 0u) s_buf[wave] = local_s;
    __syncthreads();

    if (tid == 0u) {
        float sc = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) sc += s_buf[w];
        const uint64_t off = static_cast<uint64_t>(r) * kSampChunks + chunk;
        static_cast<float*>(a.part_max)[off] = m_chunk;
        static_cast<float*>(a.part_sum)[off] = sc;
    }
}

__global__ void k_samp_softmax_stats_s2(SamplerLaunchArgs a) {
    const uint32_t r   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (r >= a.num_rows) return;

    __shared__ float s_m[kSampChunks];
    __shared__ float s_s[kSampChunks];
    const uint64_t off = static_cast<uint64_t>(r) * kSampChunks;
    if (tid < kSampChunks) {
        s_m[tid] = static_cast<const float*>(a.part_max)[off + tid];
        s_s[tid] = static_cast<const float*>(a.part_sum)[off + tid];
    }
    __syncthreads();

    if (tid == 0u) {
        float m_tot = -INFINITY;
        for (uint32_t c = 0u; c < kSampChunks; ++c) m_tot = fmaxf(m_tot, s_m[c]);
        float s_tot = 0.0f;
        if (is_finite_f32(m_tot)) {
            for (uint32_t c = 0u; c < kSampChunks; ++c) {
                if (is_finite_f32(s_m[c]) && s_s[c] > 0.0f) {
                    s_tot += s_s[c] * expf(s_m[c] - m_tot);
                }
            }
        }
        static_cast<float*>(a.row_max)[r] = m_tot;
        static_cast<float*>(a.row_sum)[r] = s_tot;
    }
}

// ============================================================================
// 3. Exact GPU Filtering (min_p, top_k, top_p) with Lowest-ID Tie Preservation
// Grid: (R, 1, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void k_samp_filter_logits(SamplerLaunchArgs a) {
    const uint32_t r    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (r >= a.num_rows) return;

    const EffectiveSampParams ep = resolve_samp_params(a);
    if (!ep.is_sampled) return;
    if (!(ep.min_p > 0.0f || ep.top_k > 0 || (ep.top_p > 0.0f && ep.top_p < 1.0f))) return;

    const float m_scaled = static_cast<const float*>(a.row_max)[r];
    const float s_tot    = static_cast<const float*>(a.row_sum)[r];
    if (!is_finite_f32(m_scaled) || s_tot <= 0.0f) return;

    float* row = static_cast<float*>(a.work_logits) + static_cast<uint64_t>(r) * a.vocab_size;

    __shared__ float    s_f[8];
    __shared__ uint32_t s_u[8];
    __shared__ float    s_scalar_f;
    __shared__ uint32_t s_scalar_u;

    // Step 1: min_p + find min surviving scaled logit
    const float min_p_cut = (ep.min_p > 0.0f) ? (m_scaled + logf(ep.min_p)) : -INFINITY;
    float local_min = INFINITY;
    for (uint32_t i = tid; i < a.vocab_size; i += 256u) {
        const float v = row[i];
        if (is_finite_f32(v)) {
            const float vs = v * ep.inv_temp;
            if (vs < min_p_cut) row[i] = -INFINITY;
            else                local_min = fminf(local_min, vs);
        }
    }
    local_min = wave_min_f32(local_min);
    if (lane == 0u) s_f[wave] = local_min;
    __syncthreads();
    if (tid == 0u) {
        float mn = INFINITY;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) mn = fminf(mn, s_f[w]);
        s_scalar_f = mn;
    }
    __syncthreads();
    const float lo_init = s_scalar_f;
    if (!is_finite_f32(lo_init)) return;

    // Step 2: Exact top_k with lowest-ID tie-breaking
    if (ep.top_k > 0 && static_cast<uint32_t>(ep.top_k) < a.vocab_size) {
        const uint32_t k_lim = static_cast<uint32_t>(ep.top_k);
        float lo = lo_init;
        float hi = m_scaled;
        for (int it = 0; it < 28; ++it) {
            const float mid = 0.5f * (lo + hi);
            if (mid == lo || mid == hi) break;
            uint32_t cnt = 0u;
            for (uint32_t i = tid; i < a.vocab_size; i += 256u) {
                const float v = row[i];
                if (is_finite_f32(v) && (v * ep.inv_temp) >= mid) ++cnt;
            }
            cnt = wave_sum_u32(cnt);
            if (lane == 0u) s_u[wave] = cnt;
            __syncthreads();
            if (tid == 0u) {
                uint32_t tot = 0u;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) tot += s_u[w];
                s_scalar_u = tot;
            }
            __syncthreads();
            if (s_scalar_u >= k_lim) lo = mid;
            else                     hi = mid;
        }
        // Snap tau_k to exact surviving value
        uint32_t cnt_hi = 0u;
        float    min_ge = INFINITY;
        for (uint32_t i = tid; i < a.vocab_size; i += 256u) {
            const float v = row[i];
            if (is_finite_f32(v)) {
                const float vs = v * ep.inv_temp;
                if (vs >= hi) ++cnt_hi;
                if (vs >= lo) min_ge = fminf(min_ge, vs);
            }
        }
        cnt_hi = wave_sum_u32(cnt_hi);
        min_ge = wave_min_f32(min_ge);
        if (lane == 0u) { s_u[wave] = cnt_hi; s_f[wave] = min_ge; }
        __syncthreads();
        if (tid == 0u) {
            uint32_t tot_hi = 0u;
            float    sn_lo  = INFINITY;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                tot_hi += s_u[w];
                sn_lo   = fminf(sn_lo, s_f[w]);
            }
            s_scalar_f = (tot_hi >= k_lim) ? hi : sn_lo;
        }
        __syncthreads();
        const float tau_k = s_scalar_f;

        uint32_t gt_cnt = 0u;
        for (uint32_t i = tid; i < a.vocab_size; i += 256u) {
            const float v = row[i];
            if (is_finite_f32(v) && (v * ep.inv_temp) > tau_k) ++gt_cnt;
        }
        gt_cnt = wave_sum_u32(gt_cnt);
        if (lane == 0u) s_u[wave] = gt_cnt;
        __syncthreads();
        if (tid == 0u) {
            uint32_t tot_gt = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) tot_gt += s_u[w];
            s_scalar_u = tot_gt;
        }
        __syncthreads();
        const uint32_t allow_eq = (k_lim > s_scalar_u) ? (k_lim - s_scalar_u) : 0u;

        if (allow_eq == 0u) {
            if (tid == 0u) s_scalar_u = 0u;
            __syncthreads();
        } else {
            if (tid == 0u) s_scalar_u = a.vocab_size;
            __syncthreads();
            uint32_t running = 0u;
            for (uint32_t base = 0u; base < a.vocab_size; base += 256u) {
                const uint32_t i       = base + tid;
                const uint32_t eq      = (i < a.vocab_size && is_finite_f32(row[i]) && (row[i] * ep.inv_temp) == tau_k) ? 1u : 0u;
                const uint32_t w_inc   = wave_prefix_inclusive_sum_u32(eq, lane);
                const uint32_t w_tot   = __shfl(w_inc, 31, 32);
                if (lane == 0u) s_u[wave] = w_tot;
                __syncthreads();
                uint32_t w_off = 0u, blk_tot = 0u;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    if (w < wave) w_off += s_u[w];
                    blk_tot += s_u[w];
                }
                if (eq != 0u && (running + w_off + w_inc) == allow_eq) {
                    s_scalar_u = i + 1u;
                }
                running += blk_tot;
                __syncthreads();
                if (running >= allow_eq) break;
            }
        }
        const uint32_t eq_cut = s_scalar_u;
        for (uint32_t i = tid; i < a.vocab_size; i += 256u) {
            const float v = row[i];
            if (is_finite_f32(v)) {
                const float vs = v * ep.inv_temp;
                if (vs < tau_k || (vs == tau_k && i >= eq_cut)) row[i] = -INFINITY;
            }
        }
        __syncthreads();
    }

    // Step 3: Exact top_p (nucleus) filtering
    if (ep.top_p > 0.0f && ep.top_p < 1.0f) {
        float z_part = 0.0f;
        float min_s  = INFINITY;
        for (uint32_t i = tid; i < a.vocab_size; i += 256u) {
            const float v = row[i];
            if (is_finite_f32(v)) {
                const float vs = v * ep.inv_temp;
                z_part += expf(vs - m_scaled);
                min_s   = fminf(min_s, vs);
            }
        }
        z_part = wave_sum_f32(z_part);
        min_s  = wave_min_f32(min_s);
        if (lane == 0u) s_f[wave] = z_part;
        __syncthreads();
        if (tid == 0u) {
            float zt = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) zt += s_f[w];
            s_scalar_f = zt;
        }
        __syncthreads();
        const float z_tot = s_scalar_f;

        if (lane == 0u) s_f[wave] = min_s;
        __syncthreads();
        if (tid == 0u) {
            float mn = INFINITY;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) mn = fminf(mn, s_f[w]);
            s_scalar_f = mn;
        }
        __syncthreads();
        float lo = s_scalar_f;

        if (z_tot > 0.0f && is_finite_f32(lo)) {
            const float target_mass = ep.top_p * z_tot;
            float hi = m_scaled;
            for (int it = 0; it < 24; ++it) {
                const float mid = 0.5f * (lo + hi);
                float mass = 0.0f;
                for (uint32_t i = tid; i < a.vocab_size; i += 256u) {
                    const float v = row[i];
                    if (is_finite_f32(v)) {
                        const float vs = v * ep.inv_temp;
                        if (vs >= mid) mass += expf(vs - m_scaled);
                    }
                }
                mass = wave_sum_f32(mass);
                if (lane == 0u) s_f[wave] = mass;
                __syncthreads();
                if (tid == 0u) {
                    float tm = 0.0f;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) tm += s_f[w];
                    s_scalar_f = tm;
                }
                __syncthreads();
                if (s_scalar_f >= target_mass) lo = mid;
                else                           hi = mid;
            }
            const float tau_p = fminf(lo, m_scaled);
            for (uint32_t i = tid; i < a.vocab_size; i += 256u) {
                const float v = row[i];
                if (is_finite_f32(v) && (v * ep.inv_temp) < tau_p) row[i] = -INFINITY;
            }
        }
    }
}

// ============================================================================
// 4. Parallel Greedy Argmax & Keyed Philox4x32-10 Gumbel-Max Reduction
// ============================================================================
__global__ void k_samp_pick_stage1(SamplerLaunchArgs a) {
    const uint32_t chunk = blockIdx.x;
    const uint32_t r     = blockIdx.y;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    if (chunk >= kSampChunks || r >= a.num_rows) return;

    const EffectiveSampParams ep = resolve_samp_params(a);
    const uint32_t chunk_sz = (a.vocab_size + kSampChunks - 1u) / kSampChunks;
    const uint32_t lo       = chunk * chunk_sz;
    const uint32_t hi       = min(lo + chunk_sz, a.vocab_size);
    const float*   row      = static_cast<const float*>(a.work_logits) + static_cast<uint64_t>(r) * a.vocab_size;
    const uint32_t abs_pos  = ep.pos0 + r;

    float   best_v = -INFINITY;
    int32_t best_i = 0x7FFFFFFF;

    for (uint32_t i = lo + tid; i < hi; i += 256u) {
        const float v = row[i];
        if (!is_finite_f32(v)) continue;
        const float score = ep.is_sampled
                              ? (v * ep.inv_temp + samp_gumbel(i, abs_pos, 0u, ep.key))
                              : v;
        if (samp_better(score, static_cast<int32_t>(i), best_v, best_i)) {
            best_v = score;
            best_i = static_cast<int32_t>(i);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   pv = __shfl_xor(best_v, off, 32);
        const int32_t pi = __shfl_xor(best_i, off, 32);
        if (samp_better(pv, pi, best_v, best_i)) {
            best_v = pv;
            best_i = pi;
        }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0u) {
        s_v[wave] = best_v;
        s_i[wave] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float   bv  = -INFINITY;
        int32_t bi  = 0;
        bool    any = false;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (s_i[w] != 0x7FFFFFFF && (!any || samp_better(s_v[w], s_i[w], bv, bi))) {
                bv  = s_v[w];
                bi  = s_i[w];
                any = true;
            }
        }
        const uint64_t out_off = static_cast<uint64_t>(r) * kSampChunks + chunk;
        static_cast<float*>(a.part_vals)[out_off]  = any ? bv : -INFINITY;
        static_cast<int32_t*>(a.part_ids)[out_off] = any ? bi : 0x7FFFFFFF;
    }
}

__global__ __launch_bounds__(256) void k_samp_pick_stage1_keyed(SamplerLaunchArgs a) {
    const uint32_t chunk = blockIdx.x;
    const uint32_t r     = blockIdx.y;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    if (chunk >= kSampChunks || r >= a.num_rows) return;

    const EffectiveSampParams ep = resolve_samp_params(a);
    const uint32_t chunk_sz = (a.vocab_size + kSampChunks - 1u) / kSampChunks;
    const uint32_t lo       = chunk * chunk_sz;
    const uint32_t hi       = min(lo + chunk_sz, a.vocab_size);
    const float*   row      = static_cast<const float*>(a.work_logits) + static_cast<uint64_t>(r) * a.vocab_size;
    const uint64_t seed64   = (static_cast<uint64_t>(ep.key.y) << 32) | static_cast<uint64_t>(ep.key.x);
    const uint64_t pos_key  = ep.is_sampled
                                ? samp_gumbel_pos_key(seed64, static_cast<uint64_t>(ep.pos0) + static_cast<uint64_t>(r))
                                : 0ULL;

    float   best_v = -INFINITY;
    int32_t best_i = 0x7FFFFFFF;

    for (uint32_t i = lo + tid; i < hi; i += 256u) {
        const float v = row[i];
        if (!is_finite_f32(v)) continue;
        const float score = ep.is_sampled
                              ? (v * ep.inv_temp + samp_gumbel_keyed_f32(pos_key, i))
                              : v;
        if (samp_better(score, static_cast<int32_t>(i), best_v, best_i)) {
            best_v = score;
            best_i = static_cast<int32_t>(i);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   pv = __shfl_xor(best_v, off, 32);
        const int32_t pi = __shfl_xor(best_i, off, 32);
        if (samp_better(pv, pi, best_v, best_i)) {
            best_v = pv;
            best_i = pi;
        }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0u) {
        s_v[wave] = best_v;
        s_i[wave] = best_i;
    }
    lds_barrier();

    if (tid == 0u) {
        float   bv  = -INFINITY;
        int32_t bi  = 0;
        bool    any = false;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (s_i[w] != 0x7FFFFFFF && (!any || samp_better(s_v[w], s_i[w], bv, bi))) {
                bv  = s_v[w];
                bi  = s_i[w];
                any = true;
            }
        }
        const uint64_t out_off = static_cast<uint64_t>(r) * kSampChunks + chunk;
        static_cast<float*>(a.part_vals)[out_off]  = any ? bv : -INFINITY;
        static_cast<int32_t*>(a.part_ids)[out_off] = any ? bi : 0x7FFFFFFF;
    }
}

__global__ void k_samp_pick_stage2(SamplerLaunchArgs a) {
    const uint32_t r = blockIdx.x;
    if (r >= a.num_rows || threadIdx.x != 0u) return;

    const uint64_t off = static_cast<uint64_t>(r) * kSampChunks;
    const float*   pv  = static_cast<const float*>(a.part_vals) + off;
    const int32_t* pi  = static_cast<const int32_t*>(a.part_ids) + off;

    float   bv  = -INFINITY;
    int32_t bi  = 0;
    bool    any = false;
    for (uint32_t c = 0u; c < kSampChunks; ++c) {
        if (pi[c] != 0x7FFFFFFF && (!any || samp_better(pv[c], pi[c], bv, bi))) {
            bv  = pv[c];
            bi  = pi[c];
            any = true;
        }
    }
    static_cast<int32_t*>(a.sampled_ids)[r] = any ? bi : 0;
}

// ============================================================================
// 5. Speculative Verify & TokenFeedbackSlot Writer:
//    Greedy, Mode A (Gumbel-Max Match), and Zero-Bias Mode B (`norm(max(0, p - q))`)
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void k_samp_verify_and_emit(SamplerLaunchArgs a) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;

    constexpr uint32_t kBloomWords = 256u; // 8192-bit exact sound Bloom filter in LDS (1 KB)
    __shared__ int32_t  s_tokens[16];
    __shared__ uint32_t s_num_emitted;
    __shared__ uint32_t s_resamp_meta[2]; // [0]=need_resamp, [1]=reject_row
    __shared__ int32_t  s_cids[32];
    __shared__ float    s_cprobs[32];
    __shared__ uint32_t s_bloom[kBloomWords];
    __shared__ float    s_v[8];
    __shared__ int32_t  s_i[8];

    const EffectiveSampParams ep = resolve_samp_params(a);
    const StepParams* sp         = static_cast<const StepParams*>(a.step_params);
    const int32_t*    draft_ids  = (sp != nullptr && a.draft_ids == nullptr)
                                     ? sp->draft_ids : static_cast<const int32_t*>(a.draft_ids);
    const float*      draft_pr   = (sp != nullptr && a.draft_probs == nullptr)
                                     ? sp->draft_probs : static_cast<const float*>(a.draft_probs);
    const int32_t*    samp_ids   = static_cast<const int32_t*>(a.sampled_ids);
    const float*      rmax_arr   = static_cast<const float*>(a.row_max);
    const float*      rsum_arr   = static_cast<const float*>(a.row_sum);
    const float*      work_all   = static_cast<const float*>(a.work_logits);

    const uint32_t R = min(a.num_rows, static_cast<uint32_t>(kDFlashMaxDraft + 1u));
    const uint32_t S = (a.cand_ids != nullptr && a.cand_probs != nullptr) ? min(a.cand_stride, 32u) : 0u;
    const bool     do_mode_b = a.is_verify_step && a.use_mode_b && ep.is_sampled && (R > 1u);

    if (tid == 0u) {
        for (uint32_t i = 0u; i < 16u; ++i) s_tokens[i] = 0;
        s_num_emitted    = 0u;
        s_resamp_meta[0] = 0u;
        s_resamp_meta[1] = 0u;

        if (!a.is_verify_step || R <= 1u || draft_ids == nullptr) {
            s_tokens[0]   = samp_ids[0];
            s_num_emitted = 1u;
        } else if (!do_mode_b) {
            // Greedy / Mode A prefix match
            const uint32_t K = R - 1u;
            uint32_t accepted = 0u;
            while (accepted < K && samp_ids[accepted] == draft_ids[accepted]) {
                s_tokens[accepted] = draft_ids[accepted];
                ++accepted;
            }
            s_tokens[accepted] = samp_ids[accepted];
            s_num_emitted      = accepted + 1u;
        } else {
            // Exact Zero-Bias Mode B Rejection (`min(1, p(d) / q(d))`)
            const uint32_t K = R - 1u;
            uint32_t accepted = 0u;
            bool     rejected = false;
            const int32_t* cids_all = static_cast<const int32_t*>(a.cand_ids);
            const float*   cpr_all  = static_cast<const float*>(a.cand_probs);

            for (uint32_t r = 0u; r < K; ++r) {
                const int32_t d   = draft_ids[r];
                float         p_d = 0.0f;
                if (d >= 0 && static_cast<uint32_t>(d) < a.vocab_size &&
                    is_finite_f32(rmax_arr[r]) && rsum_arr[r] > 0.0f) {
                    const float lv = work_all[static_cast<uint64_t>(r) * a.vocab_size + static_cast<uint32_t>(d)];
                    if (is_finite_f32(lv)) {
                        p_d = expf(lv * ep.inv_temp - rmax_arr[r]) / rsum_arr[r];
                    }
                }
                float q_d = 0.0f;
                if (S > 0u) {
                    const uint64_t base = static_cast<uint64_t>(r) * a.cand_stride;
                    for (uint32_t j = 0u; j < S; ++j) {
                        if (cids_all[base + j] == d) q_d += fmaxf(0.0f, cpr_all[base + j]);
                    }
                } else if (draft_pr != nullptr) {
                    q_d = fmaxf(0.0f, draft_pr[r]);
                }
                const float ratio = (q_d > 0.0f) ? fminf(1.0f, p_d / q_d) : ((p_d > 0.0f) ? 1.0f : 0.0f);
                const float u     = samp_uniform(ep.pos0 + r, r, ep.key);
                if (u < ratio) {
                    s_tokens[accepted] = d;
                    ++accepted;
                } else {
                    s_resamp_meta[0] = 1u;
                    s_resamp_meta[1] = r;
                    s_num_emitted    = accepted + 1u;
                    rejected         = true;
                    break;
                }
            }
            if (!rejected) {
                s_tokens[accepted] = samp_ids[K];
                s_num_emitted      = accepted + 1u;
            }
        }
    }
    __syncthreads();

    // Parallel 256-thread exact residual draw from `norm(max(0, p_r - q_r))` on Mode B rejection!
    if (s_resamp_meta[0] != 0u) {
        const uint32_t r        = s_resamp_meta[1];
        const float    rmax     = rmax_arr[r];
        const float    rsum     = rsum_arr[r];
        const float    inv_rsum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
        const float    log_rsum = (rsum > 0.0f) ? logf(rsum) : 0.0f;
        const float*   row      = work_all + static_cast<uint64_t>(r) * a.vocab_size;

        s_bloom[tid] = 0u;
        if (tid < S) {
            const uint64_t base = static_cast<uint64_t>(r) * a.cand_stride;
            s_cids[tid]   = static_cast<const int32_t*>(a.cand_ids)[base + tid];
            s_cprobs[tid] = fmaxf(0.0f, static_cast<const float*>(a.cand_probs)[base + tid]);
        }
        __syncthreads();

        if (tid == 0u) {
            if (S == 0u) {
                const int32_t d = draft_ids[r];
                s_cids[0]   = d;
                s_cprobs[0] = (draft_pr != nullptr) ? fmaxf(0.0f, draft_pr[r]) : 0.0f;
                if (d >= 0) {
                    const uint32_t h = static_cast<uint32_t>(d) & 8191u;
                    s_bloom[h >> 5u] |= (1u << (h & 31u));
                }
            } else {
                for (uint32_t j = 0u; j < S; ++j) {
                    const int32_t cid = s_cids[j];
                    if (cid >= 0) {
                        const uint32_t h = static_cast<uint32_t>(cid) & 8191u;
                        s_bloom[h >> 5u] |= (1u << (h & 31u));
                    }
                }
            }
        }
        __syncthreads();

        const uint32_t S_eff = (S > 0u) ? S : 1u;
        float   best_s = -INFINITY;
        int32_t best_i = 0x7FFFFFFF;

        for (uint32_t i = tid; i < a.vocab_size; i += 256u) {
            const float lv = row[i];
            if (!is_finite_f32(lv)) continue;

            float log_w = (lv * ep.inv_temp - rmax) - log_rsum;
            const uint32_t h = i & 8191u;
            if (((s_bloom[h >> 5u] >> (h & 31u)) & 1u) != 0u) {
                float q_i = 0.0f;
                for (uint32_t j = 0u; j < S_eff; ++j) {
                    if (s_cids[j] == static_cast<int32_t>(i)) q_i += s_cprobs[j];
                }
                if (q_i > 0.0f) {
                    const float p_i = expf(lv * ep.inv_temp - rmax) * inv_rsum;
                    const float w_i = p_i - q_i;
                    if (w_i <= 0.0f) continue;
                    log_w = logf(w_i);
                }
            }
            const float sc = log_w + samp_gumbel(i, ep.pos0 + r, 3u, ep.key);
            if (samp_better(sc, static_cast<int32_t>(i), best_s, best_i)) {
                best_s = sc;
                best_i = static_cast<int32_t>(i);
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   pv = __shfl_xor(best_s, off, 32);
            const int32_t pi = __shfl_xor(best_i, off, 32);
            if (samp_better(pv, pi, best_s, best_i)) {
                best_s = pv;
                best_i = pi;
            }
        }
        if (lane == 0u) {
            s_v[wave] = best_s;
            s_i[wave] = best_i;
        }
        __syncthreads();
        if (tid == 0u) {
            float   bv  = -INFINITY;
            int32_t bi  = 0x7FFFFFFF;
            bool    any = false;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (s_i[w] != 0x7FFFFFFF && (!any || samp_better(s_v[w], s_i[w], bv, bi))) {
                    bv  = s_v[w];
                    bi  = s_i[w];
                    any = true;
                }
            }
            s_tokens[r] = any ? bi : samp_ids[r];
        }
        __syncthreads();
    }

    if (tid == 0u && a.out_feedback_dev != nullptr) {
        uint32_t emitted = min(s_num_emitted, static_cast<uint32_t>(kDFlashMaxDraft + 1u));
        uint32_t flags   = 0u;
        if (!ep.ignore_eos) {
            for (uint32_t i = 0u; i < emitted; ++i) {
                if (s_tokens[i] == kTokEos) {
                    emitted = i + 1u;
                    flags  |= 1u; // EOS hit
                    break;
                }
            }
        }
        TokenFeedbackSlot slot{};
        for (uint32_t i = 0u; i < kDFlashMaxDraft + 1u; ++i) {
            slot.token_ids[i] = (i < emitted) ? s_tokens[i] : 0;
        }
        slot.num_emitted      = emitted;
        slot.seq_id           = ep.seq_id;
        slot.step_index       = ep.step_index;
        slot.flags            = flags | 2u; // ready
        slot.gpu_timestamp_ns = 0ULL;
        *static_cast<TokenFeedbackSlot*>(a.out_feedback_dev) = slot;
    }
}

// ============================================================================
// 6. Teacher-Forced Prompt Logprobs Top-K + Actual Token Rank & Logprob
//    Applies exact `30.0f * tanhf(x / 30.0f)` softcap + FP32 log-softmax!
// ============================================================================
__device__ __forceinline__ void plp_bitonic_128(float* vals, int32_t* ids, uint32_t tid) {
    for (uint32_t k = 2u; k <= 128u; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t idx = tid + pass * 64u;
                const uint32_t ixj = idx ^ j;
                if (ixj > idx) {
                    const bool desc     = ((idx & k) == 0u);
                    const bool a_better = samp_better(vals[idx], ids[idx], vals[ixj], ids[ixj]);
                    if (desc ? (!a_better) : a_better) {
                        const float   tv = vals[idx];
                        const int32_t ti = ids[idx];
                        vals[idx] = vals[ixj]; ids[idx] = ids[ixj];
                        vals[ixj] = tv;        ids[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Stage 1: Grid (kSampChunks=64, T, 1), Block (64, 1, 1) (2 waves)
__global__ void k_prompt_logprobs_s1(PromptLogprobsLaunchArgs a) {
    const uint32_t chunk = blockIdx.x;
    const uint32_t t     = blockIdx.y;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    if (chunk >= kSampChunks || t >= a.num_tokens) return;

    const uint32_t chunk_sz = (a.vocab_size + kSampChunks - 1u) / kSampChunks;
    const uint32_t lo       = chunk * chunk_sz;
    const uint32_t hi       = min(lo + chunk_sz, a.vocab_size);
    const float*   row      = static_cast<const float*>(a.logits) + static_cast<uint64_t>(t) * a.vocab_size;

    const int32_t actual_id = static_cast<const int32_t*>(a.prompt_ids)[t];
    float actual_c = -INFINITY;
    if (actual_id >= 0 && static_cast<uint32_t>(actual_id) < a.vocab_size) {
        const float raw_a = row[static_cast<uint32_t>(actual_id)];
        actual_c = is_finite_f32(raw_a) ? softcap_f32(raw_a, a.softcap) : raw_a;
    }

    __shared__ float    s_vals[128];
    __shared__ int32_t  s_ids[128];
    __shared__ uint32_t s_any[2];
    __shared__ float    s_red[2];
    __shared__ float    s_sum[2];
    __shared__ uint32_t s_cnt[2];

    s_vals[tid]       = -INFINITY;
    s_ids[tid]        = 0x7FFFFFFF;
    s_vals[tid + 64u] = -INFINITY;
    s_ids[tid + 64u]  = 0x7FFFFFFF;
    __syncthreads();

    float    local_max    = -INFINITY;
    uint32_t local_better = 0u;

    for (uint32_t base = lo; base < hi; base += 64u) {
        const uint32_t idx      = base + tid;
        const bool     in_range = (idx < hi);
        float c = -INFINITY;
        if (in_range) {
            const float raw = row[idx];
            c = is_finite_f32(raw) ? softcap_f32(raw, a.softcap) : raw;
        }
        const int32_t id = in_range ? static_cast<int32_t>(idx) : 0x7FFFFFFF;

        if (in_range && is_finite_f32(c)) {
            local_max = fmaxf(local_max, c);
            if (static_cast<int32_t>(idx) != actual_id &&
                samp_better(c, static_cast<int32_t>(idx), actual_c, actual_id)) {
                ++local_better;
            }
        }

        const bool beats = in_range && samp_better(c, id, s_vals[63], s_ids[63]);
        const uint32_t hit = wave_any(beats) ? 1u : 0u;
        if (lane == 0u) s_any[wave] = hit;
        __syncthreads();
        const uint32_t any_hit = s_any[0] | s_any[1];
        __syncthreads();

        if (any_hit != 0u) {
            s_vals[tid + 64u] = c;
            s_ids[tid + 64u]  = id;
            __syncthreads();
            plp_bitonic_128(s_vals, s_ids, tid);
        }
    }

    local_max    = wave_max_f32(local_max);
    local_better = wave_sum_u32(local_better);
    if (lane == 0u) {
        s_red[wave] = local_max;
        s_cnt[wave] = local_better;
    }
    __syncthreads();

    const float    chunk_max    = fmaxf(s_red[0], s_red[1]);
    const uint32_t chunk_better = s_cnt[0] + s_cnt[1];

    float local_sum = 0.0f;
    if (is_finite_f32(chunk_max)) {
        for (uint32_t idx = lo + tid; idx < hi; idx += 64u) {
            const float raw = row[idx];
            const float c   = is_finite_f32(raw) ? softcap_f32(raw, a.softcap) : raw;
            if (is_finite_f32(c)) local_sum += expf(c - chunk_max);
        }
    }
    local_sum = wave_sum_f32(local_sum);
    if (lane == 0u) s_sum[wave] = local_sum;
    __syncthreads();

    const uint64_t c_off = static_cast<uint64_t>(t) * kSampChunks + chunk;
    if (tid == 0u) {
        static_cast<float*>(a.s1_max)[c_off]       = chunk_max;
        static_cast<float*>(a.s1_sum)[c_off]       = s_sum[0] + s_sum[1];
        static_cast<uint32_t*>(a.s1_better)[c_off] = chunk_better;
    }
    const uint64_t out_off = c_off * kPlpMaxK + tid;
    static_cast<int32_t*>(a.s1_ids)[out_off] = s_ids[tid];
    static_cast<float*>(a.s1_vals)[out_off]  = s_vals[tid];
}

// Stage 2: Grid (T, 1, 1), Block (64, 1, 1) (2 waves)
__global__ void k_prompt_logprobs_s2(PromptLogprobsLaunchArgs a) {
    const uint32_t t    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (t >= a.num_tokens) return;

    const uint32_t K           = min(a.top_k, kPlpMaxK);
    const uint32_t total_cands = kSampChunks * kPlpMaxK;
    const int32_t* in_ids      = static_cast<const int32_t*>(a.s1_ids)  + static_cast<uint64_t>(t) * total_cands;
    const float*   in_vals     = static_cast<const float*>(a.s1_vals)   + static_cast<uint64_t>(t) * total_cands;

    __shared__ float    s_vals[128];
    __shared__ int32_t  s_ids[128];
    __shared__ uint32_t s_any[2];
    __shared__ float    s_lse;
    __shared__ uint32_t s_rank;

    s_vals[tid]       = -INFINITY;
    s_ids[tid]        = 0x7FFFFFFF;
    s_vals[tid + 64u] = -INFINITY;
    s_ids[tid + 64u]  = 0x7FFFFFFF;
    __syncthreads();

    for (uint32_t base = 0u; base < total_cands; base += 64u) {
        const uint32_t idx   = base + tid;
        const float    v     = (idx < total_cands) ? in_vals[idx] : -INFINITY;
        const int32_t  id    = (idx < total_cands) ? in_ids[idx]  : 0x7FFFFFFF;
        const bool     beats = (idx < total_cands) && samp_better(v, id, s_vals[63], s_ids[63]);
        const uint32_t hit   = wave_any(beats) ? 1u : 0u;
        if (lane == 0u) s_any[wave] = hit;
        __syncthreads();
        const uint32_t any_hit = s_any[0] | s_any[1];
        __syncthreads();

        if (any_hit != 0u) {
            s_vals[tid + 64u] = v;
            s_ids[tid + 64u]  = id;
            __syncthreads();
            plp_bitonic_128(s_vals, s_ids, tid);
        }
    }

    if (tid == 0u) {
        const uint64_t  c0       = static_cast<uint64_t>(t) * kSampChunks;
        const float*    s1m      = static_cast<const float*>(a.s1_max) + c0;
        const float*    s1s      = static_cast<const float*>(a.s1_sum) + c0;
        const uint32_t* s1b      = static_cast<const uint32_t*>(a.s1_better) + c0;
        float    m_tot = -INFINITY;
        uint32_t b_tot = 0u;
        for (uint32_t c = 0u; c < kSampChunks; ++c) {
            m_tot  = fmaxf(m_tot, s1m[c]);
            b_tot += s1b[c];
        }
        float s_tot = 0.0f;
        if (is_finite_f32(m_tot)) {
            for (uint32_t c = 0u; c < kSampChunks; ++c) {
                if (is_finite_f32(s1m[c]) && s1s[c] > 0.0f) {
                    s_tot += s1s[c] * expf(s1m[c] - m_tot);
                }
            }
        }
        s_lse  = (s_tot > 0.0f) ? (m_tot + logf(s_tot)) : 0.0f;
        s_rank = b_tot + 1u; // 1-based exact rank
    }
    __syncthreads();

    const uint64_t row_out = static_cast<uint64_t>(t) * (K + 1u);
    int32_t* out_ids = static_cast<int32_t*>(a.out_topk_ids);
    float*   out_lp  = static_cast<float*>(a.out_topk_logprobs);
    int32_t* out_rnk = static_cast<int32_t*>(a.out_topk_ranks);

    if (tid < K) {
        out_ids[row_out + tid] = s_ids[tid];
        out_lp[row_out + tid]  = s_vals[tid] - s_lse;
        out_rnk[row_out + tid] = static_cast<int32_t>(tid + 1u);
    }
    if (tid == 0u) {
        const int32_t actual_id = static_cast<const int32_t*>(a.prompt_ids)[t];
        float actual_c = -INFINITY;
        if (actual_id >= 0 && static_cast<uint32_t>(actual_id) < a.vocab_size) {
            const float raw = static_cast<const float*>(a.logits)[static_cast<uint64_t>(t) * a.vocab_size +
                                                                  static_cast<uint32_t>(actual_id)];
            actual_c = is_finite_f32(raw) ? softcap_f32(raw, a.softcap) : raw;
        }
        out_ids[row_out + K] = actual_id;
        out_lp[row_out + K]  = actual_c - s_lse;
        out_rnk[row_out + K] = static_cast<int32_t>(s_rank);
    }
}

} // namespace

// ============================================================================
// Pure-C++ Launch Wrappers
// ============================================================================
void hip_launch_sample_keyed_gumbel_max(void* hip_stream, const SamplerLaunchArgs& a) {
    if (a.num_rows == 0u || a.vocab_size == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    // COMPARE-ONLY CONTRACT: keyed Gumbel-Max coupled drafts MUST NEVER enter Mode B rejection.
    SamplerLaunchArgs a_eff = a;
    a_eff.use_mode_b = false;

    const uint32_t prep_gx = (a_eff.vocab_size + 255u) / 256u;
    hipLaunchKernelGGL(k_samp_prepare_logits,
                       dim3(prep_gx, a_eff.num_rows, 1u), dim3(256u, 1u, 1u), 0, st, a_eff);

    if (a_eff.bias_count > 0u && a_eff.logit_bias_ids != nullptr && a_eff.logit_bias_vals != nullptr) {
        hipLaunchKernelGGL(k_samp_apply_bias,
                           dim3((a_eff.bias_count + 255u) / 256u, a_eff.num_rows, 1u),
                           dim3(256u, 1u, 1u), 0, st, a_eff);
    }

    const bool has_filter = (a_eff.min_p > 0.0f) || (a_eff.top_k > 0) ||
                            (a_eff.top_p > 0.0f && a_eff.top_p < 1.0f);
    const bool need_filter = (a_eff.step_params != nullptr) || (a_eff.temperature > 0.0f && has_filter);
    if (need_filter) {
        hipLaunchKernelGGL(k_samp_softmax_stats_s1,
                           dim3(kSampChunks, a_eff.num_rows, 1u), dim3(256u, 1u, 1u), 0, st, a_eff);
        hipLaunchKernelGGL(k_samp_softmax_stats_s2,
                           dim3(a_eff.num_rows, 1u, 1u), dim3(64u, 1u, 1u), 0, st, a_eff);
        hipLaunchKernelGGL(k_samp_filter_logits,
                           dim3(a_eff.num_rows, 1u, 1u), dim3(256u, 1u, 1u), 0, st, a_eff);
    }

    hipLaunchKernelGGL(k_samp_pick_stage1_keyed,
                       dim3(kSampChunks, a_eff.num_rows, 1u), dim3(256u, 1u, 1u), 0, st, a_eff);
    hipLaunchKernelGGL(k_samp_pick_stage2,
                       dim3(a_eff.num_rows, 1u, 1u), dim3(32u, 1u, 1u), 0, st, a_eff);
    hipLaunchKernelGGL(k_samp_verify_and_emit,
                       dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0, st, a_eff);
}

void hip_launch_sample_or_verify(void* hip_stream, const SamplerLaunchArgs& a) {
    if (a.num_rows == 0u || a.vocab_size == 0u) return;
    // Preserve uncoupled Mode B rejection callers (e.g. Inkling2): only route non-Mode-B calls
    // automatically when `MAGNETO_SPEC_GUMBEL_KEYED=1`; coupled callers invoke `hip_launch_sample_keyed_gumbel_max`.
    if (spec_gumbel_keyed_enabled() && !a.use_mode_b) {
        hip_launch_sample_keyed_gumbel_max(hip_stream, a);
        return;
    }
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    // 1. Mandatory softcap-30 + grammar mask + ignore_eos -> work_logits
    const uint32_t prep_gx = (a.vocab_size + 255u) / 256u;
    hipLaunchKernelGGL(k_samp_prepare_logits,
                       dim3(prep_gx, a.num_rows, 1u), dim3(256u, 1u, 1u), 0, st, a);

    // 2. Optional sparse additive logit_bias
    if (a.bias_count > 0u && a.logit_bias_ids != nullptr && a.logit_bias_vals != nullptr) {
        hipLaunchKernelGGL(k_samp_apply_bias,
                           dim3((a.bias_count + 255u) / 256u, a.num_rows, 1u),
                           dim3(256u, 1u, 1u), 0, st, a);
    }

    // 3. Softmax stats + filtering (needed when T > 0 with filtering or Mode B, or when StepParams dynamic!)
    const bool has_filter = (a.min_p > 0.0f) || (a.top_k > 0) || (a.top_p > 0.0f && a.top_p < 1.0f);
    const bool need_stats = (a.step_params != nullptr) ||
                            (a.temperature > 0.0f && (has_filter || (a.is_verify_step && a.use_mode_b)));
    if (need_stats) {
        hipLaunchKernelGGL(k_samp_softmax_stats_s1,
                           dim3(kSampChunks, a.num_rows, 1u), dim3(256u, 1u, 1u), 0, st, a);
        hipLaunchKernelGGL(k_samp_softmax_stats_s2,
                           dim3(a.num_rows, 1u, 1u), dim3(64u, 1u, 1u), 0, st, a);
        if (has_filter || a.step_params != nullptr) {
            hipLaunchKernelGGL(k_samp_filter_logits,
                               dim3(a.num_rows, 1u, 1u), dim3(256u, 1u, 1u), 0, st, a);
            // Recompute exact post-filter softmax stats for Mode B rejection!
            if (a.use_mode_b || a.step_params != nullptr) {
                hipLaunchKernelGGL(k_samp_softmax_stats_s1,
                                   dim3(kSampChunks, a.num_rows, 1u), dim3(256u, 1u, 1u), 0, st, a);
                hipLaunchKernelGGL(k_samp_softmax_stats_s2,
                                   dim3(a.num_rows, 1u, 1u), dim3(64u, 1u, 1u), 0, st, a);
            }
        }
    }

    // 4. Greedy argmax or keyed Philox4x32-10 Gumbel-max pick
    hipLaunchKernelGGL(k_samp_pick_stage1,
                       dim3(kSampChunks, a.num_rows, 1u), dim3(256u, 1u, 1u), 0, st, a);
    hipLaunchKernelGGL(k_samp_pick_stage2,
                       dim3(a.num_rows, 1u, 1u), dim3(32u, 1u, 1u), 0, st, a);

    // 5. Verify prefix / Mode B residual draw + TokenFeedbackSlot writer
    hipLaunchKernelGGL(k_samp_verify_and_emit,
                       dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), 0, st, a);
}

// ============================================================================
// 7. Phase 7 Batched Greedy Sampler (`B = 1..16` in 2 launches, `g_inv=0`, `PRIV=0`)
//    & 1-Wave HipGraph-Safe `k_verify_from_argmax_ids` (~2 us for HeadScreen!)
// ============================================================================
namespace {

__global__ __launch_bounds__(256, 2) void k_sample_batch_greedy_s1(SampleBatchGreedyLaunchArgs a) {
    const uint32_t chunk = blockIdx.x;
    const uint32_t b     = blockIdx.y;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    if (chunk >= a.num_chunks || b >= a.batch_size) return;

    const uint32_t chunk_sz   = (a.vocab_size + a.num_chunks - 1u) / a.num_chunks;
    const uint32_t lo         = chunk * chunk_sz;
    const uint32_t hi         = min(lo + chunk_sz, a.vocab_size);
    const float*   row        = static_cast<const float*>(a.logits) + static_cast<uint64_t>(b) * a.vocab_size;
    const bool     ignore_eos = ((a.ignore_eos_bits >> b) & 1u) != 0u;

    float   best_v = -INFINITY;
    int32_t best_i = 0x7FFFFFFF;

    auto consider = [&](float v, uint32_t idx) {
        if (ignore_eos && static_cast<int32_t>(idx) == kTokEos) return;
        if (!is_finite_f32(v)) return;
        if (samp_better(v, static_cast<int32_t>(idx), best_v, best_i)) {
            best_v = v;
            best_i = static_cast<int32_t>(idx);
        }
    };

    if (lo < hi) {
        const uintptr_t addr_lo = reinterpret_cast<uintptr_t>(row + lo);
        const uint32_t  mis_b   = static_cast<uint32_t>(addr_lo & 15ULL);
        if ((mis_b & 3u) == 0u) {
            const uint32_t mis_f  = mis_b >> 2u;
            const uint32_t vec_lo = (mis_f == 0u) ? lo : (lo + (4u - mis_f));
            const uint32_t vec_hi = (hi > vec_lo) ? (vec_lo + ((hi - vec_lo) & ~3u)) : vec_lo;
            if (lo + tid < min(vec_lo, hi)) {
                consider(row[lo + tid], lo + tid);
            }
            for (uint32_t i = vec_lo + tid * 4u; i < vec_hi; i += 256u * 4u) {
                const float4 v4 = *reinterpret_cast<const float4*>(row + i);
                consider(v4.x, i + 0u);
                consider(v4.y, i + 1u);
                consider(v4.z, i + 2u);
                consider(v4.w, i + 3u);
            }
            if (vec_hi + tid < hi) {
                consider(row[vec_hi + tid], vec_hi + tid);
            }
        } else {
            for (uint32_t i = lo + tid; i < hi; i += 256u) {
                consider(row[i], i);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   pv = __shfl_xor(best_v, off, 32);
        const int32_t pi = __shfl_xor(best_i, off, 32);
        if (samp_better(pv, pi, best_v, best_i)) {
            best_v = pv;
            best_i = pi;
        }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0u) {
        s_v[wave] = best_v;
        s_i[wave] = best_i;
    }
    lds_barrier();

    if (tid == 0u) {
        float   bv  = -INFINITY;
        int32_t bi  = 0x7FFFFFFF;
        bool    any = false;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (s_i[w] != 0x7FFFFFFF && (!any || samp_better(s_v[w], s_i[w], bv, bi))) {
                bv  = s_v[w];
                bi  = s_i[w];
                any = true;
            }
        }
        const uint64_t out_off = static_cast<uint64_t>(b) * kSampChunks + chunk;
        static_cast<float*>(a.part_vals)[out_off]  = any ? bv : -INFINITY;
        static_cast<int32_t*>(a.part_ids)[out_off] = any ? bi : 0x7FFFFFFF;
    }
}

__global__ __launch_bounds__(64, 4) void k_sample_batch_greedy_s2(SampleBatchGreedyLaunchArgs a) {
    const uint32_t b    = blockIdx.x;
    const uint32_t tid  = threadIdx.x; // 0..63 (2 waves)
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (b >= a.batch_size || a.out_feedback_slots == nullptr) return;

    const uint64_t off = static_cast<uint64_t>(b) * kSampChunks;
    float   bv = -INFINITY;
    int32_t bi = 0x7FFFFFFF;
    if (tid < a.num_chunks) {
        bv = static_cast<const float*>(a.part_vals)[off + tid];
        bi = static_cast<const int32_t*>(a.part_ids)[off + tid];
    }

    #pragma unroll
    for (int off_s = 16; off_s > 0; off_s >>= 1) {
        const float   pv = __shfl_xor(bv, off_s, 32);
        const int32_t pi = __shfl_xor(bi, off_s, 32);
        if (pi != 0x7FFFFFFF && (bi == 0x7FFFFFFF || samp_better(pv, pi, bv, bi))) {
            bv = pv;
            bi = pi;
        }
    }

    __shared__ float   s_v[2];
    __shared__ int32_t s_i[2];
    if (lane == 0u) {
        s_v[wave] = bv;
        s_i[wave] = bi;
    }
    lds_barrier();

    if (tid == 0u) {
        float   fv = s_v[0];
        int32_t fi = s_i[0];
        if (s_i[1] != 0x7FFFFFFF && (fi == 0x7FFFFFFF || samp_better(s_v[1], s_i[1], fv, fi))) {
            fv = s_v[1];
            fi = s_i[1];
        }
        const int32_t winner     = (fi == 0x7FFFFFFF) ? 0 : fi;
        const bool    ignore_eos = ((a.ignore_eos_bits >> b) & 1u) != 0u;
        const uint32_t eos_flag  = (!ignore_eos && winner == kTokEos) ? 1u : 0u;

        TokenFeedbackSlot slot{};
        slot.token_ids[0] = winner;
        #pragma unroll
        for (uint32_t i = 1u; i < kDFlashMaxDraft + 1u; ++i) {
            slot.token_ids[i] = 0;
        }
        slot.num_emitted      = 1u;
        slot.seq_id           = 0u;
        slot.step_index       = 0u;
        slot.flags            = eos_flag | 2u; // bit0=EOS hit, bit1=ready
        slot.gpu_timestamp_ns = 0ULL;
        static_cast<TokenFeedbackSlot*>(a.out_feedback_slots)[b] = slot;
    }
}

__global__ __launch_bounds__(32, 1) void k_verify_from_argmax_ids(VerifyFromArgmaxLaunchArgs a) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    if (a.argmax_ids == nullptr || a.out_feedback_dev == nullptr) return;

    const StepParams* sp = static_cast<const StepParams*>(a.step_params);
    const int32_t* argmax_ids = static_cast<const int32_t*>(a.argmax_ids);
    const int32_t* draft_ids  = (a.draft_ids != nullptr)
                                  ? static_cast<const int32_t*>(a.draft_ids)
                                  : ((sp != nullptr) ? sp->draft_ids : nullptr);

    const uint32_t R_arg = (a.num_rows > 0u) ? a.num_rows : 1u;
    const uint32_t R     = min(R_arg, static_cast<uint32_t>(kDFlashMaxDraft + 1u));
    const bool     eff_ignore_eos = (sp != nullptr) ? (sp->ignore_eos != 0u) : a.ignore_eos;
    const int32_t  eff_eos        = (a.eos_token_id >= 0) ? a.eos_token_id : kTokEos;

    int32_t  tokens[kDFlashMaxDraft + 1u];
    #pragma unroll
    for (uint32_t i = 0u; i < kDFlashMaxDraft + 1u; ++i) tokens[i] = 0;

    uint32_t emitted = 1u;
    if (R <= 1u || draft_ids == nullptr) {
        tokens[0] = argmax_ids[0];
        emitted   = 1u;
    } else {
        uint32_t K = R - 1u;
        if (sp != nullptr && sp->draft_k > 0u) {
            K = min(K, sp->draft_k);
        }
        uint32_t accepted = 0u;
        while (accepted < K && argmax_ids[accepted] == draft_ids[accepted]) {
            tokens[accepted] = draft_ids[accepted];
            ++accepted;
        }
        tokens[accepted] = argmax_ids[accepted];
        emitted          = accepted + 1u;
    }

    uint32_t flags = 0u;
    if (!eff_ignore_eos) {
        for (uint32_t i = 0u; i < emitted; ++i) {
            if (tokens[i] == eff_eos) {
                emitted = i + 1u;
                flags  |= 1u; // EOS hit
                break;
            }
        }
    }

    TokenFeedbackSlot slot{};
    #pragma unroll
    for (uint32_t i = 0u; i < kDFlashMaxDraft + 1u; ++i) {
        slot.token_ids[i] = (i < emitted) ? tokens[i] : 0;
    }
    slot.num_emitted      = emitted;
    slot.seq_id           = (sp != nullptr) ? sp->seq_id : 0u;
    slot.step_index       = (sp != nullptr) ? sp->step_index : 0u;
    slot.flags            = flags | 2u; // ready
    slot.gpu_timestamp_ns = 0ULL;
    *static_cast<TokenFeedbackSlot*>(a.out_feedback_dev) = slot;
}

} // namespace

void hip_launch_sample_batch_greedy(void* hip_stream, const SampleBatchGreedyLaunchArgs& a) {
    if (a.batch_size == 0u || a.vocab_size == 0u || a.num_chunks == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    SampleBatchGreedyLaunchArgs args = a;
    if (args.num_chunks > kSampChunks) args.num_chunks = kSampChunks;

    hipLaunchKernelGGL(k_sample_batch_greedy_s1,
                       dim3(args.num_chunks, args.batch_size, 1u), dim3(256u, 1u, 1u), 0, st, args);
    hipLaunchKernelGGL(k_sample_batch_greedy_s2,
                       dim3(args.batch_size, 1u, 1u), dim3(64u, 1u, 1u), 0, st, args);
}

void hip_launch_verify_from_argmax_ids(void* hip_stream, const VerifyFromArgmaxLaunchArgs& a) {
    if (a.argmax_ids == nullptr || a.out_feedback_dev == nullptr) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);
    hipLaunchKernelGGL(k_verify_from_argmax_ids,
                       dim3(1u, 1u, 1u), dim3(32u, 1u, 1u), 0, st, a);
}

void hip_launch_prompt_logprobs(void* hip_stream, const PromptLogprobsLaunchArgs& a) {
    if (a.num_tokens == 0u || a.vocab_size == 0u) return;
    hipStream_t st = static_cast<hipStream_t>(hip_stream);

    hipLaunchKernelGGL(k_prompt_logprobs_s1,
                       dim3(kSampChunks, a.num_tokens, 1u), dim3(64u, 1u, 1u), 0, st, a);
    hipLaunchKernelGGL(k_prompt_logprobs_s2,
                       dim3(a.num_tokens, 1u, 1u), dim3(64u, 1u, 1u), 0, st, a);
}

} // namespace magneto::k_attn
