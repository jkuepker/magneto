// models/muse_glimmer/kernels/mg_dflash_ops.hip — Muse-Glimmer-1.5 DFlash-2 assistant AMD RDNA 4
// (gfx1201, wave32) IEEE-strict HIP kernels (`PRIV=0`, explicit `__launch_bounds__`, `avoid_2048_wave_stall`).

#include "mg_dflash_ops.hpp"

#include "common.cuh"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace magneto::muse_glimmer {
namespace {

using kernels::bf2f;
using kernels::f2bf_rne;
using kernels::wave32_sum;

typedef __bf16 df_v8bf16 __attribute__((ext_vector_type(8)));
typedef float  df_v8f32  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ df_v8bf16 df_u4_to_v8bf16(uint4 x) {
    return __builtin_bit_cast(df_v8bf16, x);
}

__device__ __forceinline__ df_v8f32 df_wmma_bf16_16x16x16(df_v8bf16 a, df_v8bf16 b, df_v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ uint4 df_load_bf8(const uint16_t* p, bool aligned16) {
    if (aligned16) return *reinterpret_cast<const uint4*>(p);
    return make_uint4(
        static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16),
        static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16),
        static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 16),
        static_cast<uint32_t>(p[6]) | (static_cast<uint32_t>(p[7]) << 16));
}

__device__ __forceinline__ void df_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float df_neg_inf() { return -__builtin_inff(); }
__device__ __forceinline__ float df_sanitize(float v) { return (v != v) ? df_neg_inf() : v; }

__device__ __forceinline__ bool df_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void df_block_best256(float* bv, int32_t* bi, float* sv, int32_t* si) {
    float   v = *bv;
    int32_t i = *bi;
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor(v, off, 32);
        const int32_t oi = __shfl_xor(i, off, 32);
        if (df_better(ov, oi, v, i)) {
            v = ov;
            i = oi;
        }
    }
    df_lds_barrier();
    if ((threadIdx.x & 31u) == 0u) {
        sv[threadIdx.x >> 5] = v;
        si[threadIdx.x >> 5] = i;
    }
    df_lds_barrier();
    v = sv[0];
    i = si[0];
    for (uint32_t w = 1u; w < 8u; ++w) {
        if (df_better(sv[w], si[w], v, i)) {
            v = sv[w];
            i = si[w];
        }
    }
    *bv = v;
    *bi = i;
}

// ============================================================================
// 1. Tap capture & non-contiguous path gather
// ============================================================================
__global__ __launch_bounds__(256) void mg_df_capture_tap_kernel(
    const uint16_t* __restrict__ h, uint16_t* __restrict__ taps,
    uint32_t rows, uint32_t hidden, uint32_t tap_idx, uint32_t num_taps) {
    const uint32_t r = blockIdx.y;
    if (r >= rows) return;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= hidden) return;
    taps[(static_cast<size_t>(r) * num_taps + tap_idx) * hidden + c] = h[static_cast<size_t>(r) * hidden + c];
}

__global__ __launch_bounds__(256) void mg_df_gather_taps_kernel(
    const uint16_t* __restrict__ taps_in, const uint32_t* __restrict__ d_path,
    uint16_t* __restrict__ taps_out, uint32_t max_rows, uint32_t row_elems) {
    const uint32_t count = d_path[0];
    const uint32_t r     = blockIdx.y;
    if (r >= count || r >= max_rows) return;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= row_elems) return;
    const uint32_t src_row = d_path[2u + r];
    taps_out[static_cast<size_t>(r) * row_elems + c] =
        taps_in[static_cast<size_t>(src_row) * row_elems + c];
}

// ============================================================================
// 2. Grouped dynamic conv (+ optional residual add)
// ============================================================================
__global__ __launch_bounds__(256) void mg_df_dyn_conv_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ kp,
    const uint16_t* __restrict__ base, uint16_t* __restrict__ out,
    uint32_t rows, uint32_t hidden, uint32_t conv_k, uint32_t groups, uint32_t conv_g,
    uint32_t side, bool add_to_res) {
    const uint32_t r = blockIdx.y;
    if (r >= rows) return;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= hidden) return;
    const uint32_t  g  = c / conv_g;
    const size_t    i  = static_cast<size_t>(r) * hidden + c;
    const uint16_t* kr = kp + static_cast<size_t>(r) * (2u * conv_k * groups);
    const float     w0 = bf2f(base[static_cast<size_t>(side * conv_k) * hidden + c]) +
                         bf2f(kr[(side * conv_k) * groups + g]);
    float y = w0 * bf2f(x[i]);
    if (conv_k == 2u && r > 0u) {
        const float w1 = bf2f(base[static_cast<size_t>(side * conv_k + 1u) * hidden + c]) +
                         bf2f(kr[(side * conv_k + 1u) * groups + g]);
        y = fmaf(w1, bf2f(x[i - hidden]), y);
    }
    if (add_to_res) {
        out[i] = f2bf_rne(bf2f(out[i]) + bf2f(f2bf_rne(y)));
    } else {
        out[i] = f2bf_rne(y);
    }
}

// ============================================================================
// 3. Weighted Q/K Standard RMSNorm + NeoX RoPE + KV ring write
// ============================================================================
__global__ __launch_bounds__(128) void mg_df_qk_norm_rope_ring_kernel(
    const uint16_t* __restrict__ q_in, const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in, const uint16_t* __restrict__ q_norm,
    const uint16_t* __restrict__ k_norm, uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring,
    uint32_t rows, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
    uint32_t pos0_val, const uint32_t* __restrict__ d_pos0, uint32_t ring_cap,
    float eps, float log_rope_theta) {
    const uint32_t hd = blockIdx.x;
    const uint32_t r  = blockIdx.y;
    if (hd >= q_heads + kv_heads || r >= rows) return;

    __shared__ float xs[128];
    __shared__ float red[4];
    const uint32_t d    = threadIdx.x;
    const uint32_t lane = d & 31u;
    const uint32_t wave = d >> 5;
    const bool     isq  = hd < q_heads;
    const uint32_t kvh  = isq ? 0u : (hd - q_heads);
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_val;
    const uint32_t pos  = pos0 + r;
    const uint32_t half = head_dim >> 1;

    const uint16_t* src = isq ? (q_in + (static_cast<size_t>(r) * q_heads + hd) * head_dim)
                              : (k_in + (static_cast<size_t>(r) * kv_heads + kvh) * head_dim);
    const bool  active = d < head_dim;
    const float xv     = active ? bf2f(src[d]) : 0.0f;
    const float ws     = wave32_sum(xv * xv);
    if (lane == 0u) red[wave] = ws;
    df_lds_barrier();
    float tot = (lane < 4u) ? red[lane] : 0.0f;
    tot = wave32_sum(tot);
    const float inv_rms = 1.0f / sqrtf(tot / static_cast<float>(head_dim) + eps);
    const float wv      = active ? bf2f(isq ? q_norm[d] : k_norm[d]) : 0.0f;
    const float xn      = (xv * inv_rms) * wv;
    if (active) xs[d] = xn;
    df_lds_barrier();

    if (!active) return;

    const uint32_t pair_i   = (d < half) ? d : (d - half);
    const float    exponent = (2.0f * static_cast<float>(pair_i)) / static_cast<float>(head_dim);
    const float    angle    = static_cast<float>(pos) * expf(-exponent * log_rope_theta);
    const float    cs       = cosf(angle);
    const float    sn       = sinf(angle);
    const float    y        = (d < half) ? fmaf(xn, cs, -(xs[d + half] * sn))
                                         : fmaf(xn, cs, xs[d - half] * sn);
    if (isq) {
        q_out[(static_cast<size_t>(r) * q_heads + hd) * head_dim + d] = f2bf_rne(y);
    } else if ((rows - r) <= ring_cap) {
        const size_t ring_off = (static_cast<size_t>(pos % ring_cap) * kv_heads + kvh) * head_dim + d;
        k_ring[ring_off] = f2bf_rne(y);
        v_ring[ring_off] = v_in[(static_cast<size_t>(r) * kv_heads + kvh) * head_dim + d];
    }
}

// ============================================================================
// 4. Sliding-window block attention (non-causal for DFlash-2!)
// ============================================================================
__global__ __launch_bounds__(128) void mg_df_block_attn_kernel(
    const uint16_t* __restrict__ q_buf, const uint16_t* __restrict__ k_ring,
    const uint16_t* __restrict__ v_ring, uint16_t* __restrict__ out_buf,
    uint32_t rows, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
    uint32_t pos0, uint32_t ring_cap, uint32_t window, bool is_causal) {
    const uint32_t h = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (h >= q_heads || r >= rows) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t lane     = tid & 31u;
    const uint32_t wave     = tid >> 5;
    const uint32_t kvh      = h / (q_heads / kv_heads);
    const size_t   kv_dim   = static_cast<size_t>(kv_heads) * head_dim;
    const size_t   q_off    = (static_cast<size_t>(r) * q_heads + h) * head_dim;
    const uint32_t pos_r    = pos0 + r;
    const uint32_t lo       = (pos_r + 1u > window) ? (pos_r + 1u - window) : 0u;
    const uint32_t hi_excl  = is_causal ? (pos_r + 1u) : (pos0 + rows);
    const float    scale    = 1.0f / sqrtf(static_cast<float>(head_dim));

    __shared__ float lds_w[2][4];
    const bool  active = tid < head_dim;
    const float qv     = active ? bf2f(q_buf[q_off + tid]) : 0.0f;
    float       m_run  = df_neg_inf();
    float       l_run  = 0.0f;
    float       o_acc  = 0.0f;

    for (uint32_t kp = lo; kp < hi_excl; ++kp) {
        const size_t c_off = static_cast<size_t>(kp % ring_cap) * kv_dim + static_cast<size_t>(kvh) * head_dim;
        const float kv = active ? bf2f(k_ring[c_off + tid]) : 0.0f;
        const float vv = active ? bf2f(v_ring[c_off + tid]) : 0.0f;
        const uint32_t b  = kp & 1u;
        const float    ws = wave32_sum(qv * kv);
        if (lane == 0u) lds_w[b][wave] = ws;
        df_lds_barrier();
        float dot = (lane < 4u) ? lds_w[b][lane] : 0.0f;
        dot = wave32_sum(dot);
        const float score = dot * scale;
        const float m_new = fmaxf(m_run, score);
        const float alpha = (m_run == df_neg_inf()) ? 0.0f : expf(m_run - m_new);
        const float p     = expf(score - m_new);
        l_run = fmaf(l_run, alpha, p);
        o_acc = fmaf(o_acc, alpha, p * vv);
        m_run = m_new;
    }
    if (active) {
        out_buf[q_off + tid] = f2bf_rne((l_run > 0.0f) ? (o_acc / l_run) : 0.0f);
    }
}

__device__ __forceinline__ float4 df_ld_bf4_u2(const uint16_t* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(bf2f(static_cast<uint16_t>(u.x & 0xFFFFu)),
                       bf2f(static_cast<uint16_t>(u.x >> 16)),
                       bf2f(static_cast<uint16_t>(u.y & 0xFFFFu)),
                       bf2f(static_cast<uint16_t>(u.y >> 16)));
}

__device__ __forceinline__ void df_st_bf4_u2(uint16_t* p, float4 v) {
    const uint32_t lo = static_cast<uint32_t>(f2bf_rne(v.x)) | (static_cast<uint32_t>(f2bf_rne(v.y)) << 16);
    const uint32_t hi = static_cast<uint32_t>(f2bf_rne(v.z)) | (static_cast<uint32_t>(f2bf_rne(v.w)) << 16);
    *reinterpret_cast<uint2*>(p) = make_uint2(lo, hi);
}

__device__ __forceinline__ uint32_t df_splitk_active(uint32_t n_vis) {
    const uint32_t want = (n_vis + 63u) >> 6;
    if (want <= 1u) return 1u;
    return (want < kMgDfAttnMaxSplits) ? want : kMgDfAttnMaxSplits;
}

// IEEE-strict Wave32 Split-KV DFlash-2 Block Attention (`head_dim == 128`, 4 Q-heads per block).
// Zero LDS barriers in KV loop, HipGraph-invariant via `d_pos0`.
__global__ __launch_bounds__(128) void mg_df_block_attn_splitk_dh128_kernel(
    const uint16_t* __restrict__ q_buf, const uint16_t* __restrict__ k_ring,
    const uint16_t* __restrict__ v_ring, float* __restrict__ partial_f32,
    uint32_t rows, uint32_t q_heads, uint32_t kv_heads, uint32_t pos0_val,
    const uint32_t* __restrict__ d_pos0, uint32_t ring_cap, uint32_t window, bool is_causal) {
    constexpr uint32_t kDh = 128u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h    = blockIdx.x * 4u + wave;
    const uint32_t r    = blockIdx.y;
    const uint32_t sp   = blockIdx.z;
    if (h >= q_heads || r >= rows || sp >= kMgDfAttnMaxSplits) return;

    const uint32_t pos0    = d_pos0 ? *d_pos0 : pos0_val;
    const uint32_t pos_r   = pos0 + r;
    const uint32_t lo_all  = (pos_r + 1u > window) ? (pos_r + 1u - window) : 0u;
    const uint32_t hi_excl = is_causal ? (pos_r + 1u) : (pos0 + rows);
    const uint32_t n_vis   = (hi_excl > lo_all) ? (hi_excl - lo_all) : 0u;
    const uint32_t active  = df_splitk_active(n_vis);
    if (sp >= active) return;

    const uint32_t chunk = (n_vis + active - 1u) / active;
    const uint32_t lo    = lo_all + sp * chunk;
    const uint32_t hi    = (lo + chunk < hi_excl) ? (lo + chunk) : hi_excl;

    const uint32_t kvh    = h / (q_heads / kv_heads);
    const size_t   kv_dim = static_cast<size_t>(kv_heads) * kDh;
    const uint32_t d0     = lane * 4u;
    const size_t   q_off  = (static_cast<size_t>(r) * q_heads + h) * kDh + d0;
    const float4   qv     = df_ld_bf4_u2(q_buf + q_off);
    constexpr float kLog2E = 1.44269504088896340736f;
    const float    scale_log2 = (1.0f / sqrtf(static_cast<float>(kDh))) * kLog2E;

    float  m_run = df_neg_inf();
    float  l_run = 0.0f;
    float4 o_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint32_t kp = lo; kp < hi; ++kp) {
        const size_t c_off = static_cast<size_t>(kp % ring_cap) * kv_dim + static_cast<size_t>(kvh) * kDh + d0;
        const float4 kv    = df_ld_bf4_u2(k_ring + c_off);
        const float4 vv    = df_ld_bf4_u2(v_ring + c_off);
        const float  prod  = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        const float  score = wave32_sum(prod) * scale_log2;
        if (score > m_run) {
            const float alpha = (m_run == df_neg_inf()) ? 0.0f : exp2f(m_run - score);
            l_run   *= alpha;
            o_acc.x *= alpha;
            o_acc.y *= alpha;
            o_acc.z *= alpha;
            o_acc.w *= alpha;
            m_run    = score;
        }
        const float p = exp2f(score - m_run);
        l_run   += p;
        o_acc.x  = fmaf(p, vv.x, o_acc.x);
        o_acc.y  = fmaf(p, vv.y, o_acc.y);
        o_acc.z  = fmaf(p, vv.z, o_acc.z);
        o_acc.w  = fmaf(p, vv.w, o_acc.w);
    }

    const size_t p_off = ((static_cast<size_t>(r) * q_heads + h) * kMgDfAttnMaxSplits + sp) * kMgDfSplitStrideF;
    *reinterpret_cast<float4*>(partial_f32 + p_off + d0) = o_acc;
    if (lane == 0u) {
        partial_f32[p_off + kDh]      = m_run;
        partial_f32[p_off + kDh + 1u] = l_run;
    }
}

__global__ __launch_bounds__(128) void mg_df_block_attn_combine_dh128_kernel(
    const float* __restrict__ partial_f32, uint16_t* __restrict__ out_buf,
    uint32_t rows, uint32_t q_heads, uint32_t pos0_val, const uint32_t* __restrict__ d_pos0,
    uint32_t window, bool is_causal) {
    constexpr uint32_t kDh = 128u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h    = blockIdx.x * 4u + wave;
    const uint32_t r    = blockIdx.y;
    if (h >= q_heads || r >= rows) return;

    const uint32_t pos0    = d_pos0 ? *d_pos0 : pos0_val;
    const uint32_t pos_r   = pos0 + r;
    const uint32_t lo_all  = (pos_r + 1u > window) ? (pos_r + 1u - window) : 0u;
    const uint32_t hi_excl = is_causal ? (pos_r + 1u) : (pos0 + rows);
    const uint32_t n_vis   = (hi_excl > lo_all) ? (hi_excl - lo_all) : 0u;
    const uint32_t active  = df_splitk_active(n_vis);

    const uint32_t d0   = lane * 4u;
    const size_t   base = (static_cast<size_t>(r) * q_heads + h) * kMgDfAttnMaxSplits * kMgDfSplitStrideF;

    float  m_acc = df_neg_inf();
    float  l_acc = 0.0f;
    float4 o_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint32_t sp = 0u; sp < active; ++sp) {
        const size_t p_off = base + static_cast<size_t>(sp) * kMgDfSplitStrideF;
        const float  ms    = partial_f32[p_off + kDh];
        const float  ls    = partial_f32[p_off + kDh + 1u];
        if (ls <= 0.0f) continue;
        const float4 os    = *reinterpret_cast<const float4*>(partial_f32 + p_off + d0);
        const float  m_new = fmaxf(m_acc, ms);
        const float  a_old = (m_acc == df_neg_inf()) ? 0.0f : exp2f(m_acc - m_new);
        const float  a_new = exp2f(ms - m_new);
        l_acc   = fmaf(l_acc, a_old, ls * a_new);
        o_acc.x = fmaf(o_acc.x, a_old, os.x * a_new);
        o_acc.y = fmaf(o_acc.y, a_old, os.y * a_new);
        o_acc.z = fmaf(o_acc.z, a_old, os.z * a_new);
        o_acc.w = fmaf(o_acc.w, a_old, os.w * a_new);
        m_acc   = m_new;
    }

    const float  inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    const size_t q_off = (static_cast<size_t>(r) * q_heads + h) * kDh + d0;
    df_st_bf4_u2(out_buf + q_off,
                 make_float4(o_acc.x * inv_l, o_acc.y * inv_l, o_acc.z * inv_l, o_acc.w * inv_l));
}

// ============================================================================
// 5. BF16 linear: gfx1201 WMMA 16x16x16 (K_WAVES=4 Split-K, BM=16, BN=16) + SIMT fallback
// ============================================================================
__global__ __launch_bounds__(128) void mg_df_bf16_wmma_bm16_sk4_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    void* __restrict__ out, uint32_t rows, uint32_t out_n, uint32_t in_k,
    bool out_is_f32, bool x_a16, bool w_a16) {
    constexpr uint32_t K_WAVES = 4u;
    const uint32_t col_blk = blockIdx.x * 16u;
    const uint32_t m0      = blockIdx.y * 16u;
    if (col_blk >= out_n || m0 >= rows) return;
    const uint32_t m_valid = (rows - m0 < 16u) ? (rows - m0) : 16u;

    const uint32_t tid   = threadIdx.x;
    const uint32_t kw    = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t h_hlf = lane >> 4;
    const uint32_t l_idx = lane & 15u;
    const uint32_t sub_r = lane >> 3; // 0..3
    const uint32_t sub_c = lane & 7u; // 0..7 (each = 8 BF16 = 64 K total)

    const bool      mr_ok     = (l_idx < m_valid);
    const uint16_t* x_row_ptr = x + static_cast<size_t>(m0 + (mr_ok ? l_idx : 0u)) * in_k;

    union SharedDfBf16 {
        alignas(16) uint4 s_w[K_WAVES][16][8];
        alignas(16) float s_red[K_WAVES][16][16];
    };
    __shared__ SharedDfBf16 sh;

    df_v8f32 acc = df_v8f32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = kw * 64u; k0 < in_k; k0 += K_WAVES * 64u) {
        const uint32_t kc_w = k0 + sub_c * 8u;
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t r_loc = q * 4u + sub_r;
            const uint32_t n_cl  = (col_blk + r_loc < out_n) ? (col_blk + r_loc) : (out_n - 1u);
            uint4 wv = make_uint4(0u, 0u, 0u, 0u);
            if (kc_w + 8u <= in_k) {
                wv = df_load_bf8(w + static_cast<size_t>(n_cl) * in_k + kc_w, w_a16);
            }
            sh.s_w[kw][r_loc][sub_c ^ (r_loc & 7u)] = wv;
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_wave_barrier();
#endif
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t  c_loc = ks * 2u + h_hlf;
            const df_v8bf16 wf    = df_u4_to_v8bf16(sh.s_w[kw][l_idx][c_loc ^ (l_idx & 7u)]);
            const uint32_t  kc    = k0 + ks * 16u + h_hlf * 8u;
            const df_v8bf16 xf    = (mr_ok && kc + 8u <= in_k)
                                        ? df_u4_to_v8bf16(df_load_bf8(x_row_ptr + kc, x_a16))
                                        : df_u4_to_v8bf16(make_uint4(0u, 0u, 0u, 0u));
            acc = df_wmma_bf16_16x16x16(wf, xf, acc);
        }
    }

    df_lds_barrier();
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        sh.s_red[kw][l_idx][h_hlf * 8u + j] = acc[j];
    }
    df_lds_barrier();

    if (kw != 0u || !mr_ok) return;
    const uint32_t col0 = col_blk + h_hlf * 8u;
    if (col0 >= out_n) return;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        if (col0 + j < out_n) {
            const uint32_t col = h_hlf * 8u + j;
            const float sum = (sh.s_red[0][l_idx][col] + sh.s_red[1][l_idx][col])
                            + (sh.s_red[2][l_idx][col] + sh.s_red[3][l_idx][col]);
            const size_t idx = static_cast<size_t>(m0 + l_idx) * out_n + (col0 + j);
            if (out_is_f32) {
                static_cast<float*>(out)[idx] = sum;
            } else {
                static_cast<uint16_t*>(out)[idx] = f2bf_rne(sum);
            }
        }
    }
}

// SIMT BF16 linear fallback for in_k not multiple of 16.
template <uint32_t kTileM>
__global__ __launch_bounds__(256) void mg_df_bf16_linear_tiled_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    void* __restrict__ out, uint32_t rows, uint32_t out_n, uint32_t in_k,
    bool out_is_f32, bool vec8_ok) {
    static_assert(kTileM >= 1u && kTileM <= 16u);
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + wave;
    const uint32_t r0   = blockIdx.y * kTileM;
    if (n >= out_n || r0 >= rows) return;

    const uint16_t* wr = w + static_cast<size_t>(n) * in_k;
    float acc[kTileM];
    #pragma unroll
    for (uint32_t r = 0u; r < kTileM; ++r) acc[r] = 0.0f;

    if (vec8_ok) {
        const uint32_t nvec = in_k >> 3;
        const uint4*   wv   = reinterpret_cast<const uint4*>(wr);
        for (uint32_t g = lane; g < nvec; g += 32u) {
            const uint4 w4 = wv[g];
            const float w0 = bf2f(static_cast<uint16_t>(w4.x & 0xFFFFu));
            const float w1 = bf2f(static_cast<uint16_t>(w4.x >> 16));
            const float w2 = bf2f(static_cast<uint16_t>(w4.y & 0xFFFFu));
            const float w3 = bf2f(static_cast<uint16_t>(w4.y >> 16));
            const float w4f = bf2f(static_cast<uint16_t>(w4.z & 0xFFFFu));
            const float w5 = bf2f(static_cast<uint16_t>(w4.z >> 16));
            const float w6 = bf2f(static_cast<uint16_t>(w4.w & 0xFFFFu));
            const float w7 = bf2f(static_cast<uint16_t>(w4.w >> 16));
            #pragma unroll
            for (uint32_t r = 0u; r < kTileM; ++r) {
                if (r0 + r < rows) {
                    const uint4 x4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r0 + r) * in_k)[g];
                    float a = acc[r];
                    a = fmaf(bf2f(static_cast<uint16_t>(x4.x & 0xFFFFu)), w0, a);
                    a = fmaf(bf2f(static_cast<uint16_t>(x4.x >> 16)),     w1, a);
                    a = fmaf(bf2f(static_cast<uint16_t>(x4.y & 0xFFFFu)), w2, a);
                    a = fmaf(bf2f(static_cast<uint16_t>(x4.y >> 16)),     w3, a);
                    a = fmaf(bf2f(static_cast<uint16_t>(x4.z & 0xFFFFu)), w4f, a);
                    a = fmaf(bf2f(static_cast<uint16_t>(x4.z >> 16)),     w5, a);
                    a = fmaf(bf2f(static_cast<uint16_t>(x4.w & 0xFFFFu)), w6, a);
                    a = fmaf(bf2f(static_cast<uint16_t>(x4.w >> 16)),     w7, a);
                    acc[r] = a;
                }
            }
        }
    } else {
        for (uint32_t c = lane; c < in_k; c += 32u) {
            const float wv = bf2f(wr[c]);
            #pragma unroll
            for (uint32_t r = 0u; r < kTileM; ++r) {
                if (r0 + r < rows) {
                    acc[r] = fmaf(bf2f(x[static_cast<size_t>(r0 + r) * in_k + c]), wv, acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < kTileM; ++r) {
        if (r0 + r < rows) {
            const float total = wave32_sum(acc[r]);
            if (lane == 0u) {
                const size_t idx = static_cast<size_t>(r0 + r) * out_n + n;
                if (out_is_f32) {
                    static_cast<float*>(out)[idx] = total;
                } else {
                    static_cast<uint16_t*>(out)[idx] = f2bf_rne(total);
                }
            }
        }
    }
}

// ============================================================================
// 6. Top-16 extraction (chunk + merge)
// ============================================================================
__global__ __launch_bounds__(256) void mg_df_top16_chunk_kernel(
    const float* __restrict__ logits, uint32_t rows, uint32_t vocab_local, uint32_t vocab_offset,
    int32_t* __restrict__ sid, float* __restrict__ sval) {
    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    const uint32_t c = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (c >= kMgDfTopChunks || r >= rows) return;

    const uint32_t cs  = (vocab_local + kMgDfTopChunks - 1u) / kMgDfTopChunks;
    const uint64_t lo  = static_cast<uint64_t>(c) * cs;
    const uint64_t hi  = (lo + cs < vocab_local) ? (lo + cs) : vocab_local;
    const float*   row = logits + static_cast<size_t>(r) * vocab_local;

    float   pv       = 0.0f;
    int32_t pi       = -1;
    bool    has_prev = false;
    bool    done     = false;

    for (uint32_t p = 0u; p < kMgDfTopK; ++p) {
        float   bv = df_neg_inf();
        int32_t bi = -1;
        if (!done) {
            for (uint64_t i = lo + threadIdx.x; i < hi; i += 256u) {
                const float   v  = df_sanitize(row[i]);
                const int32_t id = static_cast<int32_t>(i + vocab_offset);
                if (has_prev && !df_better(pv, pi, v, id)) continue;
                if (df_better(v, id, bv, bi)) {
                    bv = v;
                    bi = id;
                }
            }
            df_block_best256(&bv, &bi, sv, si);
        }
        if (threadIdx.x == 0u) {
            const size_t o = (static_cast<size_t>(c) * rows + r) * kMgDfTopK + p;
            sid[o]  = bi;
            sval[o] = (bi >= 0) ? bv : df_neg_inf();
        }
        if (bi < 0) done = true;
        pv       = bv;
        pi       = bi;
        has_prev = true;
    }
}

__global__ __launch_bounds__(256) void mg_df_top16_merge_kernel(
    const int32_t* __restrict__ sid, const float* __restrict__ sval,
    uint32_t rows, int32_t* __restrict__ oid, float* __restrict__ oval) {
    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;

    const uint32_t n      = kMgDfTopChunks * kMgDfTopK;
    const size_t   stride = static_cast<size_t>(rows) * kMgDfTopK;
    float   pv       = 0.0f;
    int32_t pi       = -1;
    bool    has_prev = false;
    bool    done     = false;

    for (uint32_t p = 0u; p < kMgDfTopK; ++p) {
        float   bv = df_neg_inf();
        int32_t bi = -1;
        if (!done) {
            for (uint32_t e = threadIdx.x; e < n; e += 256u) {
                const size_t  o  = static_cast<size_t>(e >> 4) * stride + static_cast<size_t>(r) * kMgDfTopK + (e & 15u);
                const int32_t id = sid[o];
                if (id < 0) continue;
                const float v = df_sanitize(sval[o]);
                if (has_prev && !df_better(pv, pi, v, id)) continue;
                if (df_better(v, id, bv, bi)) {
                    bv = v;
                    bi = id;
                }
            }
            df_block_best256(&bv, &bi, sv, si);
        }
        if (threadIdx.x == 0u) {
            oid[static_cast<size_t>(r) * kMgDfTopK + p]  = bi;
            oval[static_cast<size_t>(r) * kMgDfTopK + p] = (bi >= 0) ? bv : df_neg_inf();
        }
        if (bi < 0) done = true;
        pv       = bv;
        pi       = bi;
        has_prev = true;
    }
}

// ============================================================================
// 6b. TP=2 P2P Top-16 Pack & Merge (enables single paired HipGraph for DFlash-2)
// ============================================================================
__global__ __launch_bounds__(256) void mg_df_top16_pack_p2p_kernel(
    const int32_t* __restrict__ ids, const float* __restrict__ vals,
    float* __restrict__ p2p_f32, uint32_t cnt, uint32_t rank) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= cnt) return;
    if (rank == 0u) {
        p2p_f32[i]               = df_sanitize(vals[i]);
        p2p_f32[cnt + i]         = static_cast<float>(ids[i]);
        p2p_f32[2u * cnt + i]    = 0.0f;
        p2p_f32[3u * cnt + i]    = 0.0f;
    } else {
        p2p_f32[i]               = 0.0f;
        p2p_f32[cnt + i]         = 0.0f;
        p2p_f32[2u * cnt + i]    = df_sanitize(vals[i]);
        p2p_f32[3u * cnt + i]    = static_cast<float>(ids[i]);
    }
}

__global__ __launch_bounds__(32) void mg_df_top16_merge_tp2_kernel(
    const float* __restrict__ p2p_f32, int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals, uint32_t rows) {
    const uint32_t row = blockIdx.x * 32u + threadIdx.x;
    if (row >= rows) return;
    const uint32_t cnt  = rows * kMgDfTopK;
    const uint32_t base = row * kMgDfTopK;
    const float*   v0   = p2p_f32 + base;
    const float*   i0   = p2p_f32 + cnt + base;
    const float*   v1   = p2p_f32 + 2u * cnt + base;
    const float*   i1   = p2p_f32 + 3u * cnt + base;

    uint32_t p0 = 0u, p1 = 0u;
    for (uint32_t k = 0u; k < kMgDfTopK; ++k) {
        const float   fv0   = (p0 < kMgDfTopK) ? df_sanitize(v0[p0]) : df_neg_inf();
        const int32_t id0   = (p0 < kMgDfTopK) ? static_cast<int32_t>(i0[p0]) : -1;
        const float   fv1   = (p1 < kMgDfTopK) ? df_sanitize(v1[p1]) : df_neg_inf();
        const int32_t id1   = (p1 < kMgDfTopK) ? static_cast<int32_t>(i1[p1]) : -1;
        const bool    take0 = (p1 >= kMgDfTopK) || (p0 < kMgDfTopK && df_better(fv0, id0, fv1, id1));
        if (take0) {
            out_ids[base + k]  = id0;
            out_vals[base + k] = fv0;
            ++p0;
        } else {
            out_ids[base + k]  = id1;
            out_vals[base + k] = fv1;
            ++p1;
        }
    }
}

// ============================================================================
// 7. Sequential candidate selector (1 block of 256 threads)
// ============================================================================
__global__ __launch_bounds__(256) void mg_df_selector_kernel(
    const float* __restrict__ hp, const uint16_t* __restrict__ pcb,
    const uint16_t* __restrict__ scb, const int32_t* __restrict__ cid,
    const float* __restrict__ cval, int32_t anchor_val, const int32_t* __restrict__ d_anchor,
    uint32_t draft_k, uint32_t vocab_size,
    uint32_t rank, float mult, float cap, int32_t* __restrict__ out) {
    __shared__ float   ph[kMgDfMaxRank];
    __shared__ float   lj[kMgDfTopK];
    __shared__ int32_t lid[kMgDfTopK];
    __shared__ int32_t prev_s;
    __shared__ int32_t stop_s;
    __shared__ int32_t nk_s;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    for (uint32_t i = tid; i < 33u; i += 256u) out[i] = 0;
    if (tid == 0u) {
        prev_s = d_anchor ? d_anchor[0] : anchor_val;
        stop_s = 0;
        nk_s   = 0;
    }
    df_lds_barrier();

    for (uint32_t s = 0u; s < draft_k; ++s) {
        if (stop_s != 0) break;
        const int32_t prev = prev_s;
        for (uint32_t i = tid; i < rank; i += 256u) {
            ph[i] = (prev >= 0 && static_cast<uint32_t>(prev) < vocab_size)
                        ? (bf2f(pcb[static_cast<size_t>(prev) * rank + i]) * hp[static_cast<size_t>(s) * rank + i])
                        : 0.0f;
        }
        df_lds_barrier();

        for (uint32_t q = 0u; q < 2u; ++q) {
            const uint32_t j  = warp + 8u * q;
            const int32_t  id = cid[static_cast<size_t>(s) * kMgDfTopK + j];
            const bool     ok = id >= 0 && static_cast<uint32_t>(id) < vocab_size;
            float          l  = df_neg_inf();
            if (ok) {
                float d = 0.0f;
                for (uint32_t i = lane; i < rank; i += 32u) {
                    d = fmaf(bf2f(scb[static_cast<size_t>(id) * rank + i]), ph[i], d);
                }
                d = wave32_sum(d);
                const float scaled = df_sanitize(cval[static_cast<size_t>(s) * kMgDfTopK + j]) * mult;
                const float capped = (cap > 0.0f) ? (cap * tanhf(scaled / cap)) : scaled;
                l = capped + d;
            }
            if (lane == 0u) {
                lj[j]  = df_sanitize(l);
                lid[j] = ok ? id : -1;
            }
        }
        df_lds_barrier();

        if (tid == 0u) {
            float   bv = df_neg_inf();
            int32_t bi = -1;
            for (uint32_t j = 0u; j < kMgDfTopK; ++j) {
                if (df_better(lj[j], lid[j], bv, bi)) {
                    bv = lj[j];
                    bi = lid[j];
                }
            }
            if (bi < 0) {
                stop_s = 1;
            } else {
                float sum = 0.0f;
                for (uint32_t j = 0u; j < kMgDfTopK; ++j) {
                    if (lid[j] < 0) continue;
                    sum += (lj[j] == bv) ? 1.0f : expf(lj[j] - bv);
                }
                const float prob = 1.0f / sum;
                out[1u + s]             = bi;
                out[1u + kMgDfTopK + s] = __float_as_int(prob);
                prev_s                  = bi;
                nk_s                    = static_cast<int32_t>(s + 1u);
            }
        }
        df_lds_barrier();
    }
    if (tid == 0u) out[0] = nk_s;
}

// ============================================================================
// 8. Full DFlash-2 candidate transition lattice (for 16-node draft tree)
// ============================================================================
// Grid: (draft_k, 16), Block: 256 threads (8 waves).
// Computes scores[s, pred_col, j] for s in [0..draft_k-1], pred_col in [0..15], j in [0..15].
// For s == 0, pred_col == 0 uses anchor_token (pred_col > 0 fills -inf).
// For s >= 1, pred_col uses cid[(s - 1) * 16 + pred_col].
__global__ __launch_bounds__(256) void mg_df_lattice_kernel(
    const float* __restrict__ hp, const uint16_t* __restrict__ pcb,
    const uint16_t* __restrict__ scb, const int32_t* __restrict__ cid,
    const float* __restrict__ cval, int32_t anchor_val, const int32_t* __restrict__ d_anchor,
    uint32_t draft_k, uint32_t vocab_size, uint32_t rank,
    float mult, float cap, float* __restrict__ out_scores) {
    const uint32_t s        = blockIdx.x;
    const uint32_t pred_col = blockIdx.y;
    if (s >= draft_k || pred_col >= kMgDfTopK) return;

    const uint32_t tid      = threadIdx.x;
    const size_t   out_base = (static_cast<size_t>(s) * kMgDfTopK + pred_col) * kMgDfTopK;
    if (s == 0u && pred_col > 0u) {
        if (tid < kMgDfTopK) out_scores[out_base + tid] = df_neg_inf();
        return;
    }

    __shared__ float ph[kMgDfMaxRank];
    const int32_t prev = (s == 0u)
                             ? (d_anchor ? d_anchor[0] : anchor_val)
                             : cid[static_cast<size_t>(s - 1u) * kMgDfTopK + pred_col];
    const bool prev_ok = prev >= 0 && static_cast<uint32_t>(prev) < vocab_size;
    for (uint32_t i = tid; i < rank; i += 256u) {
        ph[i] = prev_ok
                    ? (bf2f(pcb[static_cast<size_t>(prev) * rank + i]) * hp[static_cast<size_t>(s) * rank + i])
                    : 0.0f;
    }
    df_lds_barrier();

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    for (uint32_t q = 0u; q < 2u; ++q) {
        const uint32_t j  = warp + 8u * q;
        const int32_t  id = cid[static_cast<size_t>(s) * kMgDfTopK + j];
        const bool     ok = id >= 0 && static_cast<uint32_t>(id) < vocab_size;
        float          l  = df_neg_inf();
        if (ok) {
            float d = 0.0f;
            for (uint32_t i = lane; i < rank; i += 32u) {
                d = fmaf(bf2f(scb[static_cast<size_t>(id) * rank + i]), ph[i], d);
            }
            d = wave32_sum(d);
            const float scaled = df_sanitize(cval[static_cast<size_t>(s) * kMgDfTopK + j]) * mult;
            const float capped = (cap > 0.0f) ? (cap * tanhf(scaled / cap)) : scaled;
            l = df_sanitize(capped + d);
        }
        if (lane == 0u) {
            out_scores[out_base + j] = l;
        }
    }
}

Status hip_check(const char* name) {
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string(name) + ": " + hipGetErrorString(err));
    }
    return Status::Ok();
}

hipStream_t raw_stream(HipStream& s) noexcept { return static_cast<hipStream_t>(s.native_handle()); }

} // namespace

// ============================================================================
// Launchers
// ============================================================================

Status launch_mg_df_capture_tap(HipStream& stream, DeviceView h_bf16, DeviceView taps_bf16,
                                uint32_t rows, uint32_t hidden, uint32_t tap_idx, uint32_t num_taps) {
    if (rows == 0u) return Status::Ok();
    if (hidden == 0u || num_taps == 0u || tap_idx >= num_taps) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_capture_tap: invalid args");
    }
    const uint64_t h_bytes = static_cast<uint64_t>(rows) * hidden * sizeof(uint16_t);
    const uint64_t t_bytes = static_cast<uint64_t>(rows) * num_taps * hidden * sizeof(uint16_t);
    if (!h_bf16.dev_ptr || !taps_bf16.dev_ptr || h_bf16.size < h_bytes || taps_bf16.size < t_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_capture_tap: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall((hidden + 255u) / 256u, rows, 256u);
    hipLaunchKernelGGL(mg_df_capture_tap_kernel, dim3(gx, rows), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(h_bf16.dev_ptr),
                       static_cast<uint16_t*>(taps_bf16.dev_ptr), rows, hidden, tap_idx, num_taps);
    return hip_check("mg_df_capture_tap_kernel");
}

Status launch_mg_df_gather_taps(HipStream& stream, DeviceView taps_in_bf16, DeviceView d_path_u32,
                                DeviceView taps_out_bf16, uint32_t max_rows, uint32_t row_elems) {
    if (max_rows == 0u || row_elems == 0u) return Status::Ok();
    const uint64_t row_bytes  = static_cast<uint64_t>(row_elems) * sizeof(uint16_t);
    const uint64_t out_bytes  = static_cast<uint64_t>(max_rows) * row_bytes;
    const uint64_t path_bytes = (2ULL + max_rows) * sizeof(uint32_t);
    if (!taps_in_bf16.dev_ptr || !d_path_u32.dev_ptr || !taps_out_bf16.dev_ptr ||
        taps_in_bf16.size < row_bytes || taps_out_bf16.size < out_bytes ||
        d_path_u32.size < path_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_gather_taps: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall((row_elems + 255u) / 256u, max_rows, 256u);
    hipLaunchKernelGGL(mg_df_gather_taps_kernel, dim3(gx, max_rows), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(taps_in_bf16.dev_ptr),
                       static_cast<const uint32_t*>(d_path_u32.dev_ptr),
                       static_cast<uint16_t*>(taps_out_bf16.dev_ptr),
                       max_rows, row_elems);
    return hip_check("mg_df_gather_taps_kernel");
}

Status launch_mg_df_dyn_conv(HipStream& stream, DeviceView x_bf16, DeviceView kp_bf16,
                             DeviceView base_bf16, DeviceView out_bf16, uint32_t rows,
                             uint32_t hidden, uint32_t conv_k, uint32_t conv_g, uint32_t side,
                             bool add_to_res) {
    if (rows == 0u) return Status::Ok();
    if (hidden == 0u || conv_g == 0u || (hidden % conv_g) != 0u || (conv_k != 1u && conv_k != 2u) || side > 1u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_dyn_conv: invalid geometry");
    }
    const uint32_t groups   = hidden / conv_g;
    const uint64_t x_bytes  = static_cast<uint64_t>(rows) * hidden * sizeof(uint16_t);
    const uint64_t kp_bytes = static_cast<uint64_t>(rows) * 2u * conv_k * groups * sizeof(uint16_t);
    const uint64_t b_bytes  = static_cast<uint64_t>(2u) * conv_k * hidden * sizeof(uint16_t);
    if (!x_bf16.dev_ptr || !kp_bf16.dev_ptr || !base_bf16.dev_ptr || !out_bf16.dev_ptr ||
        x_bf16.size < x_bytes || out_bf16.size < x_bytes || kp_bf16.size < kp_bytes || base_bf16.size < b_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_dyn_conv: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall((hidden + 255u) / 256u, rows, 256u);
    hipLaunchKernelGGL(mg_df_dyn_conv_kernel, dim3(gx, rows), dim3(256u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(x_bf16.dev_ptr),
                       static_cast<const uint16_t*>(kp_bf16.dev_ptr),
                       static_cast<const uint16_t*>(base_bf16.dev_ptr),
                       static_cast<uint16_t*>(out_bf16.dev_ptr),
                       rows, hidden, conv_k, groups, conv_g, side, add_to_res);
    return hip_check("mg_df_dyn_conv_kernel");
}

Status launch_mg_df_qk_norm_rope_ring(HipStream& stream, DeviceView q_in_bf16, DeviceView k_in_bf16,
                                      DeviceView v_in_bf16, DeviceView q_norm_bf16,
                                      DeviceView k_norm_bf16, DeviceView q_out_bf16,
                                      DeviceView k_ring_bf16, DeviceView v_ring_bf16,
                                      uint32_t rows, uint32_t q_heads, uint32_t kv_heads,
                                      uint32_t head_dim, uint32_t pos0, uint32_t ring_cap,
                                      float eps, float rope_theta, DeviceView d_pos0) {
    if (rows == 0u) return Status::Ok();
    if (kv_heads == 0u || head_dim == 0u || head_dim > 128u || (head_dim & 1u) != 0u || ring_cap == 0u ||
        !std::isfinite(rope_theta) || !(rope_theta > 0.0f)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_qk_norm_rope_ring: invalid geometry");
    }
    if (d_pos0.dev_ptr && d_pos0.size < sizeof(uint32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_qk_norm_rope_ring: d_pos0 too small");
    }
    const uint64_t kv_bytes   = static_cast<uint64_t>(rows) * kv_heads * head_dim * sizeof(uint16_t);
    const uint64_t ring_bytes = static_cast<uint64_t>(ring_cap) * kv_heads * head_dim * sizeof(uint16_t);
    const uint64_t nw_bytes   = static_cast<uint64_t>(head_dim) * sizeof(uint16_t);
    if (!k_in_bf16.dev_ptr || !v_in_bf16.dev_ptr || !k_norm_bf16.dev_ptr ||
        !k_ring_bf16.dev_ptr || !v_ring_bf16.dev_ptr ||
        k_in_bf16.size < kv_bytes || v_in_bf16.size < kv_bytes || k_norm_bf16.size < nw_bytes ||
        k_ring_bf16.size < ring_bytes || v_ring_bf16.size < ring_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_qk_norm_rope_ring: KV buffer too small");
    }
    if (q_heads > 0u) {
        const uint64_t q_bytes = static_cast<uint64_t>(rows) * q_heads * head_dim * sizeof(uint16_t);
        if (!q_in_bf16.dev_ptr || !q_out_bf16.dev_ptr || !q_norm_bf16.dev_ptr ||
            q_in_bf16.size < q_bytes || q_out_bf16.size < q_bytes || q_norm_bf16.size < nw_bytes) {
            return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_qk_norm_rope_ring: Q buffer too small");
        }
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall(q_heads + kv_heads, rows, 128u);
    hipLaunchKernelGGL(mg_df_qk_norm_rope_ring_kernel, dim3(gx, rows), dim3(128u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(q_in_bf16.dev_ptr),
                       static_cast<const uint16_t*>(k_in_bf16.dev_ptr),
                       static_cast<const uint16_t*>(v_in_bf16.dev_ptr),
                       static_cast<const uint16_t*>(q_norm_bf16.dev_ptr),
                       static_cast<const uint16_t*>(k_norm_bf16.dev_ptr),
                       static_cast<uint16_t*>(q_out_bf16.dev_ptr),
                       static_cast<uint16_t*>(k_ring_bf16.dev_ptr),
                       static_cast<uint16_t*>(v_ring_bf16.dev_ptr),
                       rows, q_heads, kv_heads, head_dim, pos0,
                       static_cast<const uint32_t*>(d_pos0.dev_ptr),
                       ring_cap, eps, std::log(rope_theta));
    return hip_check("mg_df_qk_norm_rope_ring_kernel");
}

Status launch_mg_df_block_attn(HipStream& stream, DeviceView q_bf16, DeviceView k_ring_bf16,
                               DeviceView v_ring_bf16, DeviceView out_bf16, uint32_t rows,
                               uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
                               uint32_t pos0, uint32_t ring_cap, uint32_t window, bool is_causal) {
    if (rows == 0u) return Status::Ok();
    if (q_heads == 0u || kv_heads == 0u || (q_heads % kv_heads) != 0u ||
        head_dim == 0u || head_dim > 128u || ring_cap == 0u || window == 0u ||
        static_cast<uint64_t>(window) + rows > static_cast<uint64_t>(ring_cap) + 1ULL) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_block_attn: invalid geometry");
    }
    const uint64_t q_bytes    = static_cast<uint64_t>(rows) * q_heads * head_dim * sizeof(uint16_t);
    const uint64_t ring_bytes = static_cast<uint64_t>(ring_cap) * kv_heads * head_dim * sizeof(uint16_t);
    if (!q_bf16.dev_ptr || !k_ring_bf16.dev_ptr || !v_ring_bf16.dev_ptr || !out_bf16.dev_ptr ||
        q_bf16.size < q_bytes || out_bf16.size < q_bytes ||
        k_ring_bf16.size < ring_bytes || v_ring_bf16.size < ring_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_block_attn: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall(q_heads, rows, 128u);
    hipLaunchKernelGGL(mg_df_block_attn_kernel, dim3(gx, rows), dim3(128u), 0, raw_stream(stream),
                       static_cast<const uint16_t*>(q_bf16.dev_ptr),
                       static_cast<const uint16_t*>(k_ring_bf16.dev_ptr),
                       static_cast<const uint16_t*>(v_ring_bf16.dev_ptr),
                       static_cast<uint16_t*>(out_bf16.dev_ptr),
                       rows, q_heads, kv_heads, head_dim, pos0, ring_cap, window, is_causal);
    return hip_check("mg_df_block_attn_kernel");
}

Status launch_mg_df_block_attn_splitk(HipStream& stream, DeviceView q_bf16, DeviceView k_ring_bf16,
                                      DeviceView v_ring_bf16, DeviceView split_partial_f32,
                                      DeviceView out_bf16, uint32_t rows, uint32_t q_heads,
                                      uint32_t kv_heads, uint32_t head_dim, uint32_t pos0,
                                      uint32_t ring_cap, uint32_t window, bool is_causal,
                                      DeviceView d_pos0) {
    if (rows == 0u) return Status::Ok();
    if (head_dim != 128u || q_heads == 0u || kv_heads == 0u || (q_heads % kv_heads) != 0u ||
        ring_cap == 0u || window == 0u ||
        static_cast<uint64_t>(window) + rows > static_cast<uint64_t>(ring_cap) + 1ULL) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_block_attn_splitk: requires head_dim==128");
    }
    if (d_pos0.dev_ptr && d_pos0.size < sizeof(uint32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_block_attn_splitk: d_pos0 too small");
    }
    const uint64_t q_bytes     = static_cast<uint64_t>(rows) * q_heads * head_dim * sizeof(uint16_t);
    const uint64_t ring_bytes  = static_cast<uint64_t>(ring_cap) * kv_heads * head_dim * sizeof(uint16_t);
    const uint64_t split_bytes = static_cast<uint64_t>(rows) * q_heads * kMgDfAttnMaxSplits *
                                 kMgDfSplitStrideF * sizeof(float);
    if (!q_bf16.dev_ptr || !k_ring_bf16.dev_ptr || !v_ring_bf16.dev_ptr ||
        !split_partial_f32.dev_ptr || !out_bf16.dev_ptr ||
        q_bf16.size < q_bytes || out_bf16.size < q_bytes ||
        k_ring_bf16.size < ring_bytes || v_ring_bf16.size < ring_bytes ||
        split_partial_f32.size < split_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_block_attn_splitk: buffer too small");
    }
    if (((reinterpret_cast<uintptr_t>(q_bf16.dev_ptr) | reinterpret_cast<uintptr_t>(k_ring_bf16.dev_ptr) |
          reinterpret_cast<uintptr_t>(v_ring_bf16.dev_ptr) | reinterpret_cast<uintptr_t>(out_bf16.dev_ptr)) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(split_partial_f32.dev_ptr) & 15u) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_block_attn_splitk: misaligned buffers");
    }

    const uint32_t hgroups = (q_heads + 3u) / 4u;
    const uint32_t gx1     = kernels::avoid_2048_wave_stall(hgroups, rows * kMgDfAttnMaxSplits, 128u);
    hipLaunchKernelGGL(mg_df_block_attn_splitk_dh128_kernel, dim3(gx1, rows, kMgDfAttnMaxSplits), dim3(128u), 0,
                       raw_stream(stream),
                       static_cast<const uint16_t*>(q_bf16.dev_ptr),
                       static_cast<const uint16_t*>(k_ring_bf16.dev_ptr),
                       static_cast<const uint16_t*>(v_ring_bf16.dev_ptr),
                       static_cast<float*>(split_partial_f32.dev_ptr),
                       rows, q_heads, kv_heads, pos0,
                       static_cast<const uint32_t*>(d_pos0.dev_ptr),
                       ring_cap, window, is_causal);
    if (Status st = hip_check("mg_df_block_attn_splitk_dh128_kernel"); !st.ok()) return st;

    const uint32_t gx2 = kernels::avoid_2048_wave_stall(hgroups, rows, 128u);
    hipLaunchKernelGGL(mg_df_block_attn_combine_dh128_kernel, dim3(gx2, rows), dim3(128u), 0, raw_stream(stream),
                       static_cast<const float*>(split_partial_f32.dev_ptr),
                       static_cast<uint16_t*>(out_bf16.dev_ptr),
                       rows, q_heads, pos0, static_cast<const uint32_t*>(d_pos0.dev_ptr),
                       window, is_causal);
    return hip_check("mg_df_block_attn_combine_dh128_kernel");
}

Status launch_mg_df_bf16_linear(HipStream& stream, DeviceView x_bf16, DeviceView w_bf16,
                                DeviceView out_buf, uint32_t rows, uint32_t out_n, uint32_t in_k,
                                bool out_is_f32) {
    if (rows == 0u || out_n == 0u) return Status::Ok();
    if (in_k == 0u) return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_bf16_linear: in_k == 0");
    const uint64_t x_bytes = static_cast<uint64_t>(rows) * in_k * sizeof(uint16_t);
    const uint64_t w_bytes = static_cast<uint64_t>(out_n) * in_k * sizeof(uint16_t);
    const uint64_t o_bytes = static_cast<uint64_t>(rows) * out_n * (out_is_f32 ? sizeof(float) : sizeof(uint16_t));
    if (!x_bf16.dev_ptr || !w_bf16.dev_ptr || !out_buf.dev_ptr ||
        x_bf16.size < x_bytes || w_bf16.size < w_bytes || out_buf.size < o_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_bf16_linear: buffer too small");
    }
    if ((in_k % 16u) == 0u) {
        const bool x_a16 = ((reinterpret_cast<uintptr_t>(x_bf16.dev_ptr) & 15u) == 0u);
        const bool w_a16 = ((reinterpret_cast<uintptr_t>(w_bf16.dev_ptr) & 15u) == 0u);
        const uint32_t gy = (rows + 15u) / 16u;
        const uint32_t gx = kernels::avoid_2048_wave_stall((out_n + 15u) / 16u, gy, 128u);
        hipLaunchKernelGGL(mg_df_bf16_wmma_bm16_sk4_kernel, dim3(gx, gy), dim3(128u), 0, raw_stream(stream),
                           static_cast<const uint16_t*>(x_bf16.dev_ptr),
                           static_cast<const uint16_t*>(w_bf16.dev_ptr),
                           out_buf.dev_ptr, rows, out_n, in_k, out_is_f32, x_a16, w_a16);
        return hip_check("mg_df_bf16_wmma_bm16_sk4_kernel");
    }
    const bool vec8_ok = ((in_k & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(x_bf16.dev_ptr) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w_bf16.dev_ptr) & 15u) == 0u);
    auto launch_tiled = [&]<uint32_t kTileM>() -> Status {
        const uint32_t gy = (rows + kTileM - 1u) / kTileM;
        const uint32_t gx = kernels::avoid_2048_wave_stall((out_n + 7u) / 8u, gy, 256u);
        hipLaunchKernelGGL((mg_df_bf16_linear_tiled_kernel<kTileM>), dim3(gx, gy), dim3(256u), 0, raw_stream(stream),
                           static_cast<const uint16_t*>(x_bf16.dev_ptr),
                           static_cast<const uint16_t*>(w_bf16.dev_ptr),
                           out_buf.dev_ptr, rows, out_n, in_k, out_is_f32, vec8_ok);
        return hip_check("mg_df_bf16_linear_tiled_kernel");
    };
    if (rows == 1u) return launch_tiled.template operator()<1u>();
    if (rows <= 4u) return launch_tiled.template operator()<4u>();
    if (rows <= 8u) return launch_tiled.template operator()<8u>();
    if (rows <= 16u) return launch_tiled.template operator()<16u>();
    return launch_tiled.template operator()<8u>();
}

Status launch_mg_df_top16(HipStream& stream, DeviceView logits_f32, DeviceView scratch_ids,
                          DeviceView scratch_vals, DeviceView out_ids_i32, DeviceView out_vals_f32,
                          uint32_t rows, uint32_t vocab_local, uint32_t vocab_offset) {
    if (rows == 0u || vocab_local == 0u) return Status::Ok();
    const uint64_t l_bytes = static_cast<uint64_t>(rows) * vocab_local * sizeof(float);
    const uint64_t s_cnt   = static_cast<uint64_t>(kMgDfTopChunks) * rows * kMgDfTopK;
    const uint64_t o_cnt   = static_cast<uint64_t>(rows) * kMgDfTopK;
    if (!logits_f32.dev_ptr || !scratch_ids.dev_ptr || !scratch_vals.dev_ptr ||
        !out_ids_i32.dev_ptr || !out_vals_f32.dev_ptr ||
        logits_f32.size < l_bytes || scratch_ids.size < s_cnt * sizeof(int32_t) ||
        scratch_vals.size < s_cnt * sizeof(float) ||
        out_ids_i32.size < o_cnt * sizeof(int32_t) || out_vals_f32.size < o_cnt * sizeof(float)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_top16: buffer too small");
    }
    const uint32_t gx1 = kernels::avoid_2048_wave_stall(kMgDfTopChunks, rows, 256u);
    hipLaunchKernelGGL(mg_df_top16_chunk_kernel, dim3(gx1, rows), dim3(256u), 0, raw_stream(stream),
                       static_cast<const float*>(logits_f32.dev_ptr), rows, vocab_local, vocab_offset,
                       static_cast<int32_t*>(scratch_ids.dev_ptr),
                       static_cast<float*>(scratch_vals.dev_ptr));
    if (Status st = hip_check("mg_df_top16_chunk_kernel"); !st.ok()) return st;
    const uint32_t gx2 = kernels::avoid_2048_wave_stall(rows, 1u, 256u);
    hipLaunchKernelGGL(mg_df_top16_merge_kernel, dim3(gx2), dim3(256u), 0, raw_stream(stream),
                       static_cast<const int32_t*>(scratch_ids.dev_ptr),
                       static_cast<const float*>(scratch_vals.dev_ptr), rows,
                       static_cast<int32_t*>(out_ids_i32.dev_ptr),
                       static_cast<float*>(out_vals_f32.dev_ptr));
    return hip_check("mg_df_top16_merge_kernel");
}

Status launch_mg_df_top16_pack_p2p(HipStream& stream, DeviceView ids_i32, DeviceView vals_f32,
                                   DeviceView p2p_f32, uint32_t rows, uint32_t rank) {
    if (rows == 0u) return Status::Ok();
    if (rank > 1u) return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_top16_pack_p2p: rank > 1");
    const uint32_t cnt = rows * kMgDfTopK;
    if (!ids_i32.dev_ptr || !vals_f32.dev_ptr || !p2p_f32.dev_ptr ||
        ids_i32.size < static_cast<uint64_t>(cnt) * sizeof(int32_t) ||
        vals_f32.size < static_cast<uint64_t>(cnt) * sizeof(float) ||
        p2p_f32.size < static_cast<uint64_t>(cnt) * 4u * sizeof(float)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_top16_pack_p2p: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall((cnt + 255u) / 256u, 1u, 256u);
    hipLaunchKernelGGL(mg_df_top16_pack_p2p_kernel, dim3(gx), dim3(256u), 0, raw_stream(stream),
                       static_cast<const int32_t*>(ids_i32.dev_ptr),
                       static_cast<const float*>(vals_f32.dev_ptr),
                       static_cast<float*>(p2p_f32.dev_ptr), cnt, rank);
    return hip_check("mg_df_top16_pack_p2p_kernel");
}

Status launch_mg_df_top16_merge_tp2(HipStream& stream, DeviceView p2p_f32, DeviceView out_ids_i32,
                                    DeviceView out_vals_f32, uint32_t rows) {
    if (rows == 0u) return Status::Ok();
    const uint32_t cnt = rows * kMgDfTopK;
    if (!p2p_f32.dev_ptr || !out_ids_i32.dev_ptr || !out_vals_f32.dev_ptr ||
        p2p_f32.size < static_cast<uint64_t>(cnt) * 4u * sizeof(float) ||
        out_ids_i32.size < static_cast<uint64_t>(cnt) * sizeof(int32_t) ||
        out_vals_f32.size < static_cast<uint64_t>(cnt) * sizeof(float)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_top16_merge_tp2: buffer too small");
    }
    const uint32_t gx = (rows + 31u) / 32u;
    hipLaunchKernelGGL(mg_df_top16_merge_tp2_kernel, dim3(gx), dim3(32u), 0, raw_stream(stream),
                       static_cast<const float*>(p2p_f32.dev_ptr),
                       static_cast<int32_t*>(out_ids_i32.dev_ptr),
                       static_cast<float*>(out_vals_f32.dev_ptr), rows);
    return hip_check("mg_df_top16_merge_tp2_kernel");
}

Status launch_mg_df_selector(HipStream& stream, DeviceView hp_f32, DeviceView pcb_bf16,
                             DeviceView scb_bf16, DeviceView cand_ids_i32, DeviceView cand_vals_f32,
                             int32_t anchor_token, uint32_t draft_k, uint32_t vocab_size,
                             uint32_t rank, float output_multiplier, float softcap,
                             DeviceView out_pack_i32, DeviceView d_anchor_token) {
    if (draft_k == 0u || draft_k > 15u || rank == 0u || rank > kMgDfMaxRank || vocab_size == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_selector: invalid geometry");
    }
    if (d_anchor_token.dev_ptr && d_anchor_token.size < sizeof(int32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_selector: d_anchor_token too small");
    }
    const uint64_t hp_bytes = static_cast<uint64_t>(draft_k) * rank * sizeof(float);
    const uint64_t cb_bytes = static_cast<uint64_t>(vocab_size) * rank * sizeof(uint16_t);
    const uint64_t ci_bytes = static_cast<uint64_t>(draft_k) * kMgDfTopK * sizeof(int32_t);
    const uint64_t cv_bytes = static_cast<uint64_t>(draft_k) * kMgDfTopK * sizeof(float);
    if (!hp_f32.dev_ptr || !pcb_bf16.dev_ptr || !scb_bf16.dev_ptr || !cand_ids_i32.dev_ptr ||
        !cand_vals_f32.dev_ptr || !out_pack_i32.dev_ptr ||
        hp_f32.size < hp_bytes || pcb_bf16.size < cb_bytes || scb_bf16.size < cb_bytes ||
        cand_ids_i32.size < ci_bytes || cand_vals_f32.size < cv_bytes ||
        out_pack_i32.size < 33u * sizeof(int32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_selector: buffer too small");
    }
    hipLaunchKernelGGL(mg_df_selector_kernel, dim3(1u), dim3(256u), 0, raw_stream(stream),
                       static_cast<const float*>(hp_f32.dev_ptr),
                       static_cast<const uint16_t*>(pcb_bf16.dev_ptr),
                       static_cast<const uint16_t*>(scb_bf16.dev_ptr),
                       static_cast<const int32_t*>(cand_ids_i32.dev_ptr),
                       static_cast<const float*>(cand_vals_f32.dev_ptr),
                       anchor_token, static_cast<const int32_t*>(d_anchor_token.dev_ptr),
                       draft_k, vocab_size, rank, output_multiplier, softcap,
                       static_cast<int32_t*>(out_pack_i32.dev_ptr));
    return hip_check("mg_df_selector_kernel");
}

Status launch_mg_df_lattice(HipStream& stream, DeviceView hp_f32, DeviceView pcb_bf16,
                            DeviceView scb_bf16, DeviceView cand_ids_i32, DeviceView cand_vals_f32,
                            int32_t anchor_token, uint32_t draft_k, uint32_t vocab_size,
                            uint32_t rank, float output_multiplier, float softcap,
                            DeviceView out_scores_f32, DeviceView d_anchor_token) {
    if (draft_k == 0u || draft_k > 15u || rank == 0u || rank > kMgDfMaxRank || vocab_size == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_lattice: invalid geometry");
    }
    if (d_anchor_token.dev_ptr && d_anchor_token.size < sizeof(int32_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_lattice: d_anchor_token too small");
    }
    const uint64_t hp_bytes = static_cast<uint64_t>(draft_k) * rank * sizeof(float);
    const uint64_t cb_bytes = static_cast<uint64_t>(vocab_size) * rank * sizeof(uint16_t);
    const uint64_t ci_bytes = static_cast<uint64_t>(draft_k) * kMgDfTopK * sizeof(int32_t);
    const uint64_t cv_bytes = static_cast<uint64_t>(draft_k) * kMgDfTopK * sizeof(float);
    const uint64_t os_bytes = static_cast<uint64_t>(draft_k) * kMgDfTopK * kMgDfTopK * sizeof(float);
    if (!hp_f32.dev_ptr || !pcb_bf16.dev_ptr || !scb_bf16.dev_ptr || !cand_ids_i32.dev_ptr ||
        !cand_vals_f32.dev_ptr || !out_scores_f32.dev_ptr ||
        hp_f32.size < hp_bytes || pcb_bf16.size < cb_bytes || scb_bf16.size < cb_bytes ||
        cand_ids_i32.size < ci_bytes || cand_vals_f32.size < cv_bytes ||
        out_scores_f32.size < os_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_mg_df_lattice: buffer too small");
    }
    const uint32_t gx = kernels::avoid_2048_wave_stall(draft_k, kMgDfTopK, 256u);
    hipLaunchKernelGGL(mg_df_lattice_kernel, dim3(gx, kMgDfTopK), dim3(256u), 0, raw_stream(stream),
                       static_cast<const float*>(hp_f32.dev_ptr),
                       static_cast<const uint16_t*>(pcb_bf16.dev_ptr),
                       static_cast<const uint16_t*>(scb_bf16.dev_ptr),
                       static_cast<const int32_t*>(cand_ids_i32.dev_ptr),
                       static_cast<const float*>(cand_vals_f32.dev_ptr),
                       anchor_token, static_cast<const int32_t*>(d_anchor_token.dev_ptr),
                       draft_k, vocab_size, rank, output_multiplier, softcap,
                       static_cast<float*>(out_scores_f32.dev_ptr));
    return hip_check("mg_df_lattice_kernel");
}

} // namespace magneto::muse_glimmer
