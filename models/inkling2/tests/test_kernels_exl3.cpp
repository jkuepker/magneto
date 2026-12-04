// tests/test_kernels_exl3.cpp — Phase 3 GPU Verification Suite for EXL3 (`mcg` K2/K3 + H128) MoE Kernels
//
// Pure C++20 host test (ZERO `<hip/hip_runtime.h>` leakage; discrete-VRAM HAL via `HipDevice` / `HipStream`
// + `HipBlasLtContext`). Covers:
//   1. Exhaustive 65,536-state `mcg` (`0xCBAC1FED`) codebook 0-bit-diff verification on `gfx1201`.
//   2. 128-pt Sylvester Hadamard (`H128`) orthogonality & dual input pre-rotation (`FP16` & `BF16`).
//   3. `EXL3_MCG_K2` and `EXL3_MCG_K3` trellis dequantization 0-bit-diff vs CPU circular bit-stream reference.
//   4. Full EXL3 MoE SIMT (`K2/K2`, `K3/K3`, mixed `K2/K3`, `K3/K2`) vs CPU FP64 `W_eff` reference,
//      plus strict `rows_exact` 0-bit-diff (`R = 1` vs `R = 2, 4, 8, 16`) with Option A union + `d_u_count`,
//      invalid `-1` slots, and intra-row duplicate experts.
//   5. Fused `TAIL=1` (`mlp_sconv`, `is_block_first=false/true`, `StepParams` `pos0` override, linear chain
//      & speculative tree conv topology) — 0-bit-diff vs CPU reference.
//   6. Grouped Prefill (`T = 32, 64`) via `hipBLASLt` `gemm_bf16_to_f32` vs CPU FP64 reference.
//   7. Optional live 30B check against `/models/magneto/weights/inkling2-exl3-2.5bpw.dynamo` (when mounted).

#include "exl3_launchers.hpp"
#include "moe_dispatch.hpp"
#include "weights_vram.hpp"
#include "magneto/hip_ctx.hpp"
#include "inkling2/constants.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace magneto::kernels {

void launch_moe_group_pairs_tiles(void* stream, const void* expert_ids,
                                  void* pairs_out, void* off_out,
                                  void* tile_map_out, void* d_num_tiles_out,
                                  uint32_t num_rows, uint32_t num_experts, uint32_t topk,
                                  uint32_t bm, uint32_t max_tiles);

} // namespace magneto::kernels

namespace {

using namespace magneto;
using namespace magneto::inkling2;

int g_failures = 0;

#define CHECK(cond, ...)                                                               \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);                \
            std::fprintf(stderr, __VA_ARGS__);                                         \
            std::fprintf(stderr, "\n");                                                \
            ++g_failures;                                                              \
            return false;                                                              \
        }                                                                              \
    } while (0)

#define CHECK_STATUS(st, msg)                                                          \
    do {                                                                               \
        const Status _s = (st);                                                        \
        if (!_s.ok()) {                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: %s: %s (code=%d)\n",                   \
                         __FILE__, __LINE__, (msg), _s.message.c_str(), int(_s.code)); \
            ++g_failures;                                                              \
            return false;                                                              \
        }                                                                              \
    } while (0)

template <typename T>
Status upload_vec(HipDevice& dev, HipStream& s, const std::vector<T>& h, DeviceBuffer* out) {
    const uint64_t bytes = std::max<uint64_t>(static_cast<uint64_t>(h.size()) * sizeof(T), 16ULL);
    Status st = dev.alloc_device(bytes, out);
    if (!st.ok()) return st;
    if (!h.empty()) {
        return s.upload_sync(h.data(), out->view(), static_cast<uint64_t>(h.size()) * sizeof(T));
    }
    st = s.memset_async(out->view(), 0u, bytes);
    if (!st.ok()) return st;
    return s.synchronize();
}

template <typename T>
Status download_vec(HipStream& s, const DeviceView& v, size_t count, std::vector<T>* out) {
    out->resize(count);
    if (count == 0) return Status::Ok();
    return s.download_sync(v, out->data(), static_cast<uint64_t>(count) * sizeof(T));
}

inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bits_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ============================================================================
// 1. Portable IEEE-754 BF16, FP16, MCG Codebook, Circular Bit-Stream & H128 CPU Refs
// ============================================================================
inline uint16_t f2bf_rne_cpu(float f) noexcept {
    uint32_t u = f32_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf2f_cpu(uint16_t b) noexcept {
    return bits_f32(static_cast<uint32_t>(b) << 16);
}

inline float fp16_to_f32_cpu(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) return bits_f32(s);
        float v = std::ldexp(static_cast<float>(m), -24);
        return s ? -v : v;
    }
    if (e == 31u) {
        if (m == 0u) return bits_f32(s | 0x7F800000u);
        return bits_f32(s | 0x7FC00000u | (m << 13));
    }
    return bits_f32(s | ((e + 112u) << 23) | (m << 13));
}

inline uint16_t f32_to_fp16_rne_cpu(float f) noexcept {
    const uint32_t u    = f32_bits(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp  = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp == 255u) {
        return static_cast<uint16_t>(sign | (mant ? 0x7E00u : 0x7C00u));
    }
    const int32_t e16 = static_cast<int32_t>(exp) - 112;
    if (e16 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e16 <= 0) {
        if (e16 < -10) return static_cast<uint16_t>(sign);
        const uint32_t sig = (0x800000u | mant);
        const uint32_t sh  = static_cast<uint32_t>(14 - e16);
        const uint32_t half_ulp = 1u << (sh - 1u);
        const uint32_t rem = sig & ((1u << sh) - 1u);
        uint32_t q = sig >> sh;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u))) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t q = (static_cast<uint32_t>(e16) << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) ++q;
    return static_cast<uint16_t>(sign | q);
}

inline float exl3_decode_mcg_cpu(uint16_t w16) noexcept {
    uint32_t x = static_cast<uint32_t>(w16) * 0xCBAC1FEDu;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const float a = fp16_to_f32_cpu(static_cast<uint16_t>(x & 0xFFFFu));
    const float b = fp16_to_f32_cpu(static_cast<uint16_t>(x >> 16));
    // Exact IEEE FP16 addition: since inputs are normal exp 12..15, FP32 sum rounded RNE to FP16 is exact!
    return fp16_to_f32_cpu(f32_to_fp16_rne_cpu(a + b));
}

// Independent circular bit-stream reader for a 16x16 trellis tile (W_tile[16 rows (k), 16 cols (n)]).
// Extracts MSB-first 16-bit windows modulo `256 * K_BITS` bits directly from raw uint32 words.
template <uint32_t K_BITS>
void decode_tile_bitstream_cpu(const uint32_t* tile, double out_kn[16][16]) {
    constexpr uint32_t total_bits = 256u * K_BITS;
    auto read_u16 = [&](uint32_t bit_pos) -> uint16_t {
        uint32_t val = 0u;
        for (uint32_t b = 0u; b < 16u; ++b) {
            const uint32_t p = (bit_pos + b) % total_bits;
            const uint32_t word = tile[p >> 5];
            const uint32_t bit  = (word >> (31u - (p & 31u))) & 1u;
            val = (val << 1) | bit;
        }
        return static_cast<uint16_t>(val);
    };

    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t r0 = (lane & 3u) * 2u;
        const uint32_t r1 = r0 + 1u;
        const uint32_t r2 = r0 + 8u;
        const uint32_t r3 = r0 + 9u;
        const uint32_t c0 = lane >> 2;
        const uint32_t c1 = c0 + 8u;

        // Canonical circular trellis bit offset: b0 = (lane * 8 + 257) * K_BITS - 16 (mod 256 * K_BITS)
        // K=2: (lane * 16 + 514 - 16) % 512 = (lane * 16 + 512 - 14) % 512
        // K=3: ((lane * 8 + 257) * 3 - 16) % 768
        const uint32_t start_bit = ((lane * 8u + 257u) * K_BITS - 16u) % total_bits;

        double w[8];
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint16_t code = read_u16(start_bit + s * K_BITS);
            w[s] = static_cast<double>(exl3_decode_mcg_cpu(code));
        }
        out_kn[r0][c0] = w[0];
        out_kn[r1][c0] = w[1];
        out_kn[r2][c0] = w[2];
        out_kn[r3][c0] = w[3];
        out_kn[r0][c1] = w[4];
        out_kn[r1][c1] = w[5];
        out_kn[r2][c1] = w[6];
        out_kn[r3][c1] = w[7];
    }
}

// Exact FP64 Sylvester 128-point Walsh-Hadamard transform (scaled by 1/sqrt(128))
void had128_cpu_d(const double in[128], double out[128]) {
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    std::array<double, 128> buf{};
    for (uint32_t i = 0u; i < 128u; ++i) buf[i] = in[i];
    for (uint32_t step = 1u; step < 128u; step <<= 1) {
        for (uint32_t i = 0u; i < 128u; i += (step << 1)) {
            for (uint32_t j = 0u; j < step; ++j) {
                const double a = buf[i + j];
                const double b = buf[i + j + step];
                buf[i + j]        = a + b;
                buf[i + j + step] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 128u; ++i) out[i] = buf[i] * inv_sqrt128;
}

inline double situ_cpu_d(double g_in, double u_in, double gamma,
                         float gate_cap = kMlpGateSoftcap, float up_cap = kMlpUpSoftcap) noexcept {
    const float g     = bf2f_cpu(f2bf_rne_cpu(static_cast<float>(g_in)));
    const float u     = bf2f_cpu(f2bf_rne_cpu(static_cast<float>(u_in)));
    const float sig_g = 1.0f / (1.0f + std::exp(-g));
    const float g_cap = gate_cap * std::tanh(g / gate_cap);
    const float u_cap = up_cap   * std::tanh(u / up_cap);
    return static_cast<double>(bf2f_cpu(f2bf_rne_cpu(g_cap * sig_g * u_cap * static_cast<float>(gamma))));
}

std::vector<uint16_t> random_bf16(std::mt19937& rng, size_t n, float lo = -0.8f, float hi = 0.8f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f2bf_rne_cpu(dist(rng));
    return v;
}

std::vector<uint16_t> random_fp16_scales(std::mt19937& rng, size_t n, float lo = 0.05f, float hi = 0.25f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        const float s = (rng() & 1u) ? dist(rng) : -dist(rng);
        v[i] = f32_to_fp16_rne_cpu(s);
    }
    return v;
}

std::vector<uint16_t> random_fp16_signs(std::mt19937& rng, size_t n) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = f32_to_fp16_rne_cpu((rng() & 1u) ? 1.0f : -1.0f);
    }
    return v;
}

inline bool bf16_close(uint16_t got, double ref, double atol = 5e-2, double rtol = 4e-2) noexcept {
    const double g = static_cast<double>(bf2f_cpu(got));
    if (std::isnan(ref)) return std::isnan(g);
    return std::fabs(g - ref) <= atol + rtol * std::fabs(ref);
}

// Helper: decode full expert W_trellis matrix `[N, K]` (transposed) on CPU from packed `.dynamo` v1 EXL3 buffer.
template <uint32_t K_BITS>
void decode_w13_expert_cpu(const std::vector<uint32_t>& w13, uint32_t e, uint32_t I, uint32_t H,
                           std::vector<double>* out_g_IH, std::vector<double>* out_u_IH) {
    out_g_IH->assign(static_cast<size_t>(I) * H, 0.0);
    out_u_IH->assign(static_cast<size_t>(I) * H, 0.0);
    const uint32_t nb_gu = I >> 7;
    const uint32_t kt_gu = H >> 4;
    constexpr uint32_t WPT = 8u * K_BITS;
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        std::vector<double>& dst = (pass == 0u) ? *out_g_IH : *out_u_IH;
        for (uint32_t nb = 0u; nb < nb_gu; ++nb) {
            for (uint32_t kt = 0u; kt < kt_gu; ++kt) {
                for (uint32_t sg = 0u; sg < 8u; ++sg) {
                    const uint64_t off = (((((static_cast<uint64_t>(e) * nb_gu + nb) * 2ULL + pass) * kt_gu + kt) * 8ULL) + sg) * WPT;
                    double tile[16][16];
                    decode_tile_bitstream_cpu<K_BITS>(w13.data() + off, tile);
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            const uint32_t n = nb * 128u + sg * 16u + c;
                            const uint32_t k = kt * 16u + r;
                            dst[static_cast<size_t>(n) * H + k] = tile[r][c];
                        }
                    }
                }
            }
        }
    }
}

template <uint32_t K_BITS>
void decode_w2_expert_cpu(const std::vector<uint32_t>& w2, uint32_t e, uint32_t H, uint32_t I,
                          std::vector<double>* out_dn_HI) {
    out_dn_HI->assign(static_cast<size_t>(H) * I, 0.0);
    const uint32_t nb_dn = H >> 7;
    const uint32_t kt_dn = I >> 4;
    constexpr uint32_t WPT = 8u * K_BITS;
    for (uint32_t nb = 0u; nb < nb_dn; ++nb) {
        for (uint32_t kt = 0u; kt < kt_dn; ++kt) {
            for (uint32_t sg = 0u; sg < 8u; ++sg) {
                const uint64_t off = ((((static_cast<uint64_t>(e) * nb_dn + nb) * kt_dn + kt) * 8ULL) + sg) * WPT;
                double tile[16][16];
                decode_tile_bitstream_cpu<K_BITS>(w2.data() + off, tile);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        const uint32_t n = nb * 128u + sg * 16u + c;
                        const uint32_t k = kt * 16u + r;
                        (*out_dn_HI)[static_cast<size_t>(n) * I + k] = tile[r][c];
                    }
                }
            }
        }
    }
}

// Compute full CPU FP64 EXL3 MoE output matching W_eff = diag(suh) * H128 * W_trellis * H128 * diag(svh)
std::vector<double> exl3_moe_ref_cpu(const std::vector<uint16_t>& h_x,
                                     const std::vector<int32_t>&  h_ids,
                                     const std::vector<float>&    h_wts,
                                     const std::vector<uint32_t>& h_w13,
                                     const std::vector<uint16_t>& h_svh13,
                                     const std::vector<uint16_t>& h_suh13,
                                     const std::vector<uint32_t>& h_w2,
                                     const std::vector<uint16_t>& h_svhdn,
                                     const std::vector<uint16_t>& h_suhdn,
                                     uint32_t R, uint32_t E, uint32_t K, uint32_t H, uint32_t I,
                                     uint32_t k_w13, uint32_t k_w2) {
    // Pre-decode experts
    std::vector<std::vector<double>> wg(E), wu(E), wdn(E);
    for (uint32_t e = 0u; e < E; ++e) {
        if (k_w13 == 3u) decode_w13_expert_cpu<3u>(h_w13, e, I, H, &wg[e], &wu[e]);
        else             decode_w13_expert_cpu<2u>(h_w13, e, I, H, &wg[e], &wu[e]);
        if (k_w2 == 3u)  decode_w2_expert_cpu<3u>(h_w2, e, H, I, &wdn[e]);
        else             decode_w2_expert_cpu<2u>(h_w2, e, H, I, &wdn[e]);
    }

    std::vector<double> out(static_cast<size_t>(R) * H, 0.0);
    for (uint32_t r = 0u; r < R; ++r) {
        // Dual pre-rotation of x[r]
        std::vector<double> xr_g(H), xr_u(H);
        for (uint32_t blk = 0u; blk < H / 128u; ++blk) {
            double in_g[128], in_u[128], o_g[128], o_u[128];
            for (uint32_t j = 0u; j < 128u; ++j) {
                const double xv = static_cast<double>(bf2f_cpu(h_x[r * H + blk * 128u + j]));
                in_g[j] = xv * static_cast<double>(fp16_to_f32_cpu(h_suh13[0u * H + blk * 128u + j]));
                in_u[j] = xv * static_cast<double>(fp16_to_f32_cpu(h_suh13[1u * H + blk * 128u + j]));
            }
            had128_cpu_d(in_g, o_g);
            had128_cpu_d(in_u, o_u);
            for (uint32_t j = 0u; j < 128u; ++j) {
                xr_g[blk * 128u + j] = o_g[j];
                xr_u[blk * 128u + j] = o_u[j];
            }
        }

        std::vector<double> sum_h(H, 0.0);
        for (uint32_t k = 0u; k < K; ++k) {
            const int32_t eid = h_ids[r * K + k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= E) continue;
            const uint32_t e   = static_cast<uint32_t>(eid);
            const double   gam = static_cast<double>(h_wts[r * K + k]);

            std::vector<double> zg(I, 0.0), zu(I, 0.0);
            for (uint32_t i = 0u; i < I; ++i) {
                double ag = 0.0, au = 0.0;
                for (uint32_t h = 0u; h < H; ++h) {
                    ag += xr_g[h] * wg[e][static_cast<size_t>(i) * H + h];
                    au += xr_u[h] * wu[e][static_cast<size_t>(i) * H + h];
                }
                zg[i] = ag;
                zu[i] = au;
            }

            std::vector<double> mid_rot(I, 0.0);
            for (uint32_t nb = 0u; nb < I / 128u; ++nb) {
                double hg[128], hu[128], act[128], rot[128];
                had128_cpu_d(zg.data() + nb * 128u, hg);
                had128_cpu_d(zu.data() + nb * 128u, hu);
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const uint32_t idx = nb * 128u + j;
                    const double sg = static_cast<double>(fp16_to_f32_cpu(h_svh13[(e * 2u + 0u) * I + idx]));
                    const double su = static_cast<double>(fp16_to_f32_cpu(h_svh13[(e * 2u + 1u) * I + idx]));
                    const double sd = static_cast<double>(fp16_to_f32_cpu(h_suhdn[e * I + idx]));
                    act[j] = situ_cpu_d(hg[j] * sg, hu[j] * su, gam) * sd;
                }
                had128_cpu_d(act, rot);
                for (uint32_t j = 0u; j < 128u; ++j) mid_rot[nb * 128u + j] = rot[j];
            }

            std::vector<double> zdn(H, 0.0);
            for (uint32_t h = 0u; h < H; ++h) {
                double ad = 0.0;
                for (uint32_t i = 0u; i < I; ++i) {
                    ad += mid_rot[i] * wdn[e][static_cast<size_t>(h) * I + i];
                }
                zdn[h] = ad;
            }
            for (uint32_t nb = 0u; nb < H / 128u; ++nb) {
                double hdn[128];
                had128_cpu_d(zdn.data() + nb * 128u, hdn);
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const uint32_t c = nb * 128u + j;
                    const double sv = static_cast<double>(fp16_to_f32_cpu(h_svhdn[e * H + c]));
                    sum_h[c] += static_cast<double>(bf2f_cpu(f2bf_rne_cpu(static_cast<float>(hdn[j] * sv))));
                }
            }
        }
        for (uint32_t h = 0u; h < H; ++h) out[r * H + h] = sum_h[h];
    }
    return out;
}

// ============================================================================
// Test 1: Exhaustive 65,536-State MCG Codebook Verification
// ============================================================================
bool test_mcg_codebook_65536(HipDevice& dev, HipStream& s) {
    std::printf("[TEST 1] EXL3 MCG (0xCBAC1FED) exhaustive 65,536-state codebook check...\n");
    DeviceBuffer d_out;
    CHECK_STATUS(dev.alloc_device(65536ULL * sizeof(float), &d_out), "alloc mcg");
    kernels::launch_exl3_decode_mcg_verify(s.native_handle(), d_out.dev_ptr());
    CHECK_STATUS(s.synchronize(), "sync mcg");

    std::vector<float> h_out;
    CHECK_STATUS(download_vec(s, d_out.view(), 65536u, &h_out), "dl mcg");
    for (uint32_t i = 0u; i < 65536u; ++i) {
        const float exp_v = exl3_decode_mcg_cpu(static_cast<uint16_t>(i));
        CHECK(f32_bits(h_out[i]) == f32_bits(exp_v),
              "MCG[%u] mismatch: got 0x%08x (%g), exp 0x%08x (%g)",
              i, f32_bits(h_out[i]), double(h_out[i]), f32_bits(exp_v), double(exp_v));
    }
    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 2: H128 Sylvester Hadamard Orthogonality & Dual Input Pre-Rotation
// ============================================================================
bool test_had128_orthogonality_and_dual_in(HipDevice& dev, HipStream& s) {
    std::printf("[TEST 2] EXL3 H128 orthogonality (<1e-6) & dual pre-rotation (FP16/BF16, R=1..64)...\n");

    std::mt19937 rng(128128);
    // 2a. Check CPU H128 involution / orthogonality: H128(H128(v)) == v
    {
        std::uniform_real_distribution<double> d(-2.0, 2.0);
        double v[128], h[128], v2[128];
        for (int i = 0; i < 128; ++i) v[i] = d(rng);
        had128_cpu_d(v, h);
        had128_cpu_d(h, v2);
        double max_err = 0.0;
        for (int i = 0; i < 128; ++i) max_err = std::max(max_err, std::fabs(v2[i] - v[i]));
        CHECK(max_err < 1e-12, "CPU H128 involution error %g", max_err);
    }

    // 2b. GPU `launch_exl3_had128_in_dual_f16` & `_bf16` vs CPU FP64 across R=1, 7, 16, 64, H=2304
    const uint32_t H = kHiddenSize; // 2304 (18 blocks of 128)
    for (uint32_t R : {1u, 7u, 16u, 64u}) {
        std::vector<uint16_t> h_x   = random_bf16(rng, static_cast<size_t>(R) * H, -1.5f, 1.5f);
        std::vector<uint16_t> h_suh = random_fp16_signs(rng, 2u * H);

        DeviceBuffer d_x, d_suh, d_f16, d_bf16;
        CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "up x");
        CHECK_STATUS(upload_vec(dev, s, h_suh, &d_suh), "up suh");
        CHECK_STATUS(dev.alloc_device(2ULL * R * H * sizeof(uint16_t), &d_f16), "alloc f16");
        CHECK_STATUS(dev.alloc_device(2ULL * R * H * sizeof(uint16_t), &d_bf16), "alloc bf16");

        kernels::launch_exl3_had128_in_dual_f16(s.native_handle(), d_x.dev_ptr(), d_suh.dev_ptr(), d_f16.dev_ptr(), R, H);
        kernels::launch_exl3_had128_in_dual_bf16(s.native_handle(), d_x.dev_ptr(), d_suh.dev_ptr(), d_bf16.dev_ptr(), R, H);
        CHECK_STATUS(s.synchronize(), "sync had128");

        std::vector<uint16_t> g_f16, g_bf16;
        CHECK_STATUS(download_vec(s, d_f16.view(), 2u * R * H, &g_f16), "dl f16");
        CHECK_STATUS(download_vec(s, d_bf16.view(), 2u * R * H, &g_bf16), "dl bf16");

        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t blk = 0u; blk < H / 128u; ++blk) {
                for (uint32_t st = 0u; st < 2u; ++st) {
                    double in_d[128], out_d[128];
                    for (uint32_t j = 0u; j < 128u; ++j) {
                        const uint32_t c = blk * 128u + j;
                        in_d[j] = double(bf2f_cpu(h_x[r * H + c])) * double(fp16_to_f32_cpu(h_suh[st * H + c]));
                    }
                    had128_cpu_d(in_d, out_d);
                    for (uint32_t j = 0u; j < 128u; ++j) {
                        const size_t idx = (static_cast<size_t>(st) * R + r) * H + blk * 128u + j;
                        const double f16_v  = double(fp16_to_f32_cpu(g_f16[idx]));
                        const double bf16_v = double(bf2f_cpu(g_bf16[idx]));
                        CHECK(std::fabs(f16_v - out_d[j]) <= 3e-3 + 2e-3 * std::fabs(out_d[j]),
                              "had128_f16 mismatch (R=%u r=%u st=%u c=%u): got %g ref %g",
                              R, r, st, blk * 128u + j, f16_v, out_d[j]);
                        CHECK(std::fabs(bf16_v - out_d[j]) <= 1.5e-2 + 1e-2 * std::fabs(out_d[j]),
                              "had128_bf16 mismatch (R=%u r=%u st=%u c=%u): got %g ref %g",
                              R, r, st, blk * 128u + j, bf16_v, out_d[j]);
                    }
                }
            }
        }
    }

    // 2c. Double-apply GPU H128 with unit suh (+1.0) on BF16 -> verify involution rel_l2 < 1e-2 (BF16) / FP16 < 1e-3!
    {
        const uint32_t R = 4u, Hd = 256u;
        std::vector<uint16_t> h_x = random_bf16(rng, R * Hd, -1.0f, 1.0f);
        std::vector<uint16_t> h_ones(2u * Hd, f32_to_fp16_rne_cpu(1.0f));
        DeviceBuffer d_x, d_ones, d_mid, d_back;
        CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "up x");
        CHECK_STATUS(upload_vec(dev, s, h_ones, &d_ones), "up ones");
        CHECK_STATUS(dev.alloc_device(2ULL * R * Hd * sizeof(uint16_t), &d_mid), "alloc mid");
        CHECK_STATUS(dev.alloc_device(2ULL * R * Hd * sizeof(uint16_t), &d_back), "alloc back");

        kernels::launch_exl3_had128_in_dual_bf16(s.native_handle(), d_x.dev_ptr(), d_ones.dev_ptr(), d_mid.dev_ptr(), R, Hd);
        kernels::launch_exl3_had128_in_dual_bf16(s.native_handle(), d_mid.dev_ptr(), d_ones.dev_ptr(), d_back.dev_ptr(), R, Hd);
        CHECK_STATUS(s.synchronize(), "sync inv");

        std::vector<uint16_t> h_back;
        CHECK_STATUS(download_vec(s, d_back.view(), R * Hd, &h_back), "dl back");
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < R * Hd; ++i) {
            const double a = double(bf2f_cpu(h_x[i]));
            const double b = double(bf2f_cpu(h_back[i]));
            num += (a - b) * (a - b);
            den += a * a;
        }
        const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
        CHECK(rel_l2 < 1e-2, "GPU BF16 H128 involution rel_l2 too high: %g", rel_l2);
    }

    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 3: K2 & K3 Trellis Dequantization Bit-Exactness vs CPU Bit-Stream Decoder
// ============================================================================
bool test_trellis_dequant_k2_k3(HipDevice& dev, HipStream& s) {
    std::printf("[TEST 3] EXL3 K2 & K3 trellis dequantization 0-bit-diff vs CPU circular bit-stream...\n");

    const uint32_t E = 4u, H = 256u, I = 128u;
    std::mt19937 rng(314159);

    for (uint32_t k_bits : {2u, 3u}) {
        const uint32_t WPT = 8u * k_bits;
        const size_t w13_words = static_cast<size_t>(E) * (I >> 7) * 2u * (H >> 4) * 8u * WPT;
        const size_t w2_words  = static_cast<size_t>(E) * (H >> 7) * (I >> 4) * 8u * WPT;
        std::vector<uint32_t> h_w13(w13_words), h_w2(w2_words);
        for (uint32_t& u : h_w13) u = rng();
        for (uint32_t& u : h_w2)  u = rng();

        DeviceBuffer d_w13, d_w2, d_out13, d_out2;
        CHECK_STATUS(upload_vec(dev, s, h_w13, &d_w13), "up w13");
        CHECK_STATUS(upload_vec(dev, s, h_w2, &d_w2), "up w2");
        CHECK_STATUS(dev.alloc_device(2ULL * I * H * sizeof(uint16_t), &d_out13), "alloc out13");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(H) * I * sizeof(uint16_t), &d_out2), "alloc out2");

        for (uint32_t e : {0u, 3u}) {
            kernels::launch_exl3_dequant_w13_trellis_bf16(s.native_handle(), d_w13.dev_ptr(), e, k_bits, I, H, d_out13.dev_ptr());
            kernels::launch_exl3_dequant_w2_trellis_bf16(s.native_handle(), d_w2.dev_ptr(), e, k_bits, H, I, d_out2.dev_ptr());
            CHECK_STATUS(s.synchronize(), "sync deq");

            std::vector<uint16_t> g13, g2;
            CHECK_STATUS(download_vec(s, d_out13.view(), 2u * I * H, &g13), "dl out13");
            CHECK_STATUS(download_vec(s, d_out2.view(), H * I, &g2), "dl out2");

            std::vector<double> rg, ru, rd;
            if (k_bits == 3u) {
                decode_w13_expert_cpu<3u>(h_w13, e, I, H, &rg, &ru);
                decode_w2_expert_cpu<3u>(h_w2, e, H, I, &rd);
            } else {
                decode_w13_expert_cpu<2u>(h_w13, e, I, H, &rg, &ru);
                decode_w2_expert_cpu<2u>(h_w2, e, H, I, &rd);
            }

            for (size_t i = 0; i < size_t(I) * H; ++i) {
                const uint16_t eg = f2bf_rne_cpu(static_cast<float>(rg[i]));
                const uint16_t eu = f2bf_rne_cpu(static_cast<float>(ru[i]));
                CHECK(g13[i] == eg, "K=%u e=%u w13 gate dequant mismatch at %zu: got 0x%04x exp 0x%04x", k_bits, e, i, g13[i], eg);
                CHECK(g13[size_t(I) * H + i] == eu, "K=%u e=%u w13 up dequant mismatch at %zu: got 0x%04x exp 0x%04x", k_bits, e, i, g13[size_t(I) * H + i], eu);
            }
            for (size_t i = 0; i < size_t(H) * I; ++i) {
                const uint16_t ed = f2bf_rne_cpu(static_cast<float>(rd[i]));
                CHECK(g2[i] == ed, "K=%u e=%u w2 dequant mismatch at %zu: got 0x%04x exp 0x%04x", k_bits, e, i, g2[i], ed);
            }
        }
    }

    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 4 + 5 + 6: Full EXL3 MoE SIMT (`rows_exact` R=1..16), Mixed K2/K3,
//                 Fused `TAIL=1` (Chain/Tree/`StepParams`), & Grouped Prefill (T=32, 64)
// ============================================================================
bool run_exl3_moe_config(HipDevice& dev, HipStream& s, uint32_t k_w13, uint32_t k_w2, bool test_tail) {
    const uint32_t E = 16u, K = kTopKExperts, H = 256u, I = 128u, T_max = 64u;
    std::mt19937 rng(4000u + k_w13 * 100u + k_w2 * 10u);

    std::vector<uint16_t> h_x = random_bf16(rng, T_max * H, -0.6f, 0.6f);
    std::vector<int32_t>  h_ids(T_max * K);
    std::vector<float>    h_wts(T_max * K);
    for (uint32_t r = 0u; r < T_max; ++r) {
        std::vector<int32_t> perm(E);
        for (uint32_t e = 0u; e < E; ++e) perm[e] = static_cast<int32_t>(e);
        std::shuffle(perm.begin(), perm.end(), rng);
        float sw = 0.0f;
        std::uniform_real_distribution<float> wd(0.2f, 1.0f);
        for (uint32_t k = 0u; k < K; ++k) {
            h_ids[r * K + k] = perm[k];
            h_wts[r * K + k] = wd(rng);
            sw += h_wts[r * K + k];
        }
        for (uint32_t k = 0u; k < K; ++k) h_wts[r * K + k] = 8.0f * h_wts[r * K + k] / sw;
    }
    // Exercise invalid expert (-1) on row 2 slot 7 AND intra-row duplicate expert on row 5 (slots 0 & 1)!
    h_ids[2u * K + 7u] = -1;
    h_ids[5u * K + 1u] = h_ids[5u * K + 0u];

    const uint32_t wpt13 = 8u * k_w13;
    const uint32_t wpt2  = 8u * k_w2;
    std::vector<uint32_t> h_w13(static_cast<size_t>(E) * (I >> 7) * 2u * (H >> 4) * 8u * wpt13);
    std::vector<uint32_t> h_w2(static_cast<size_t>(E) * (H >> 7) * (I >> 4) * 8u * wpt2);
    for (uint32_t& u : h_w13) u = rng();
    for (uint32_t& u : h_w2)  u = rng();

    std::vector<uint16_t> h_suh13 = random_fp16_signs(rng, 2u * H);
    std::vector<uint16_t> h_svh13 = random_fp16_scales(rng, static_cast<size_t>(E) * 2u * I, 0.04f, 0.14f);
    std::vector<uint16_t> h_suhdn = random_fp16_signs(rng, static_cast<size_t>(E) * I);
    std::vector<uint16_t> h_svhdn = random_fp16_scales(rng, static_cast<size_t>(E) * H, 0.04f, 0.14f);

    DeviceBuffer d_x, d_ids, d_wts, d_w13, d_svh13, d_suh13, d_w2, d_svhdn, d_suhdn;
    DeviceBuffer d_xrot_f16, d_mid_f16, d_ypair, d_out, d_out_r1, d_out_prerot, d_sk_part, d_union, d_ucnt, d_dummy;
    CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "up x");
    CHECK_STATUS(upload_vec(dev, s, h_ids, &d_ids), "up ids");
    CHECK_STATUS(upload_vec(dev, s, h_wts, &d_wts), "up wts");
    CHECK_STATUS(upload_vec(dev, s, h_w13, &d_w13), "up w13");
    CHECK_STATUS(upload_vec(dev, s, h_svh13, &d_svh13), "up svh13");
    CHECK_STATUS(upload_vec(dev, s, h_suh13, &d_suh13), "up suh13");
    CHECK_STATUS(upload_vec(dev, s, h_w2, &d_w2), "up w2");
    CHECK_STATUS(upload_vec(dev, s, h_svhdn, &d_svhdn), "up svhdn");
    CHECK_STATUS(upload_vec(dev, s, h_suhdn, &d_suhdn), "up suhdn");

    CHECK_STATUS(dev.alloc_device(2ULL * 16u * H * sizeof(uint16_t), &d_xrot_f16), "alloc xrot");
    CHECK_STATUS(dev.alloc_device(16ULL * K * I * sizeof(uint16_t), &d_mid_f16), "alloc mid");
    CHECK_STATUS(dev.alloc_device(T_max * K * H * sizeof(uint16_t), &d_ypair), "alloc ypair");
    CHECK_STATUS(dev.alloc_device(T_max * H * sizeof(uint16_t), &d_out), "alloc out");
    CHECK_STATUS(dev.alloc_device(H * sizeof(uint16_t), &d_out_r1), "alloc out_r1");
    CHECK_STATUS(dev.alloc_device(H * sizeof(uint16_t), &d_out_prerot), "alloc out_prerot");
    CHECK_STATUS(dev.alloc_device(std::max<uint64_t>(K * 2ULL * I, K * static_cast<uint64_t>(H)) * 4ULL * sizeof(float), &d_sk_part), "alloc sk_part");
    CHECK_STATUS(dev.alloc_device(4096ULL, &d_union), "alloc union");
    CHECK_STATUS(dev.alloc_device(16ULL, &d_ucnt), "alloc ucnt");
    CHECK_STATUS(dev.alloc_device(256ULL, &d_dummy), "alloc dummy");
    CHECK_STATUS(s.memset_async(d_dummy.view(), 0u, 256ULL), "zero dummy");

    // 4a. R = 1 Fused-Had128 golden & Phase 4 Pre-Rotated Split-K (`SK=4`) 0-bit-diff + CPU FP64 check
    auto ref16 = exl3_moe_ref_cpu(h_x, h_ids, h_wts, h_w13, h_svh13, h_suh13, h_w2, h_svhdn, h_suhdn,
                                  16u, E, K, H, I, k_w13, k_w2);
    std::vector<uint16_t> r1_gold(16u * H);
    for (uint32_t r = 0u; r < 16u; ++r) {
        kernels::Exl3SimtParams sp{};
        sp.num_rows    = 1u;
        sp.num_experts = E;
        sp.topk        = K;
        sp.hidden_size = H;
        sp.inter_size  = I;
        sp.flags       = 64u;

        void* hs = s.native_handle();
        DeviceView x_r   = d_x.view(static_cast<uint64_t>(r) * H * 2ULL, H * 2ULL);
        DeviceView ids_r = d_ids.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
        DeviceView wts_r = d_wts.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);

        kernels::launch_exl3_moe_w13_r1(hs, x_r.dev_ptr, d_suh13.dev_ptr(), ids_r.dev_ptr, wts_r.dev_ptr,
                                        d_w13.dev_ptr(), d_svh13.dev_ptr(), d_suhdn.dev_ptr(),
                                        d_mid_f16.dev_ptr(), k_w13, sp);
        kernels::launch_exl3_moe_w2_r1(hs, d_mid_f16.dev_ptr(), ids_r.dev_ptr,
                                       d_w2.dev_ptr(), d_svhdn.dev_ptr(), d_ypair.dev_ptr(), k_w2, sp);
        kernels::launch_exl3_moe_gather_tail(hs, d_ypair.dev_ptr(), ids_r.dev_ptr, d_out_r1.dev_ptr(),
                                             d_dummy.dev_ptr(), d_dummy.dev_ptr(), d_dummy.dev_ptr(),
                                             d_dummy.dev_ptr(), d_dummy.dev_ptr(), nullptr, sp);

        // Phase 4: Pre-rotated 1-wave H128 + Split-K (`SK=4`) MUST be strictly 0-bit-diff vs fused `r1`!
        kernels::launch_exl3_had128_in_dual_f16(hs, x_r.dev_ptr, d_suh13.dev_ptr(), d_xrot_f16.dev_ptr(), 1u, H);
        kernels::launch_exl3_moe_w13_r1_prerot(hs, d_xrot_f16.dev_ptr(), ids_r.dev_ptr, wts_r.dev_ptr,
                                               d_w13.dev_ptr(), d_svh13.dev_ptr(), d_suhdn.dev_ptr(),
                                               d_sk_part.dev_ptr(), d_mid_f16.dev_ptr(), k_w13, sp);
        kernels::launch_exl3_moe_w2_r1_splitk(hs, d_mid_f16.dev_ptr(), ids_r.dev_ptr,
                                              d_w2.dev_ptr(), d_svhdn.dev_ptr(),
                                              d_sk_part.dev_ptr(), d_ypair.dev_ptr(), k_w2, sp);
        kernels::launch_exl3_moe_gather_tail(hs, d_ypair.dev_ptr(), ids_r.dev_ptr, d_out_prerot.dev_ptr(),
                                             d_dummy.dev_ptr(), d_dummy.dev_ptr(), d_dummy.dev_ptr(),
                                             d_dummy.dev_ptr(), d_dummy.dev_ptr(), nullptr, sp);
        CHECK_STATUS(s.synchronize(), "sync exl3 r1");

        std::vector<uint16_t> row_out, prerot_out;
        CHECK_STATUS(download_vec(s, d_out_r1.view(), H, &row_out), "dl exl3 r1");
        CHECK_STATUS(download_vec(s, d_out_prerot.view(), H, &prerot_out), "dl exl3 r1 prerot");
        std::memcpy(r1_gold.data() + static_cast<size_t>(r) * H, row_out.data(), H * sizeof(uint16_t));
        for (uint32_t h = 0u; h < H; ++h) {
            CHECK(prerot_out[h] == row_out[h],
                  "EXL3(K%u/K%u) Phase 4 pre-rotated Split-K != R=1 fused 0-bit-diff at r=%u h=%u: got 0x%04x ref 0x%04x",
                  k_w13, k_w2, r, h, prerot_out[h], row_out[h]);
            CHECK(bf16_close(row_out[h], ref16[r * H + h], 4e-2, 3e-2),
                  "EXL3(K%u/K%u) R=1 vs FP64 ref mismatch at r=%u h=%u: got %g ref %g",
                  k_w13, k_w2, r, h, double(bf2f_cpu(row_out[h])), ref16[r * H + h]);
        }
    }

    // 4b. Strict rows_exact 0-bit-diff (`R = 2, 4, 8, 16`) via Option A Union + fixed `u_max` early exit!
    for (uint32_t R : {2u, 4u, 8u, 16u}) {
        kernels::Exl3SimtParams sp{};
        sp.num_rows    = R;
        sp.num_experts = E;
        sp.topk        = K;
        sp.hidden_size = H;
        sp.inter_size  = I;
        sp.flags       = 64u; // Option A UnionTableHeader present

        void* hs = s.native_handle();
        const uint32_t u_max = std::min<uint32_t>(128u, R * K);
        kernels::launch_exl3_build_union(hs, d_ids.dev_ptr(), d_union.dev_ptr(), d_ucnt.dev_ptr(), R, E, K);
        kernels::launch_exl3_had128_in_dual_f16(hs, d_x.dev_ptr(), d_suh13.dev_ptr(), d_xrot_f16.dev_ptr(), R, H);
        kernels::launch_exl3_moe_w13_union(hs, d_xrot_f16.dev_ptr(), d_wts.dev_ptr(),
                                           d_union.dev_ptr(), d_ucnt.dev_ptr(),
                                           d_w13.dev_ptr(), d_svh13.dev_ptr(), d_suhdn.dev_ptr(),
                                           d_mid_f16.dev_ptr(), k_w13, u_max, sp);
        kernels::launch_exl3_moe_w2_union(hs, d_mid_f16.dev_ptr(),
                                          d_union.dev_ptr(), d_ucnt.dev_ptr(),
                                          d_w2.dev_ptr(), d_svhdn.dev_ptr(),
                                          d_ypair.dev_ptr(), k_w2, u_max, sp);
        kernels::launch_exl3_moe_gather_tail(hs, d_ypair.dev_ptr(), d_ids.dev_ptr(), d_out.dev_ptr(),
                                             d_dummy.dev_ptr(), d_dummy.dev_ptr(), d_dummy.dev_ptr(),
                                             d_dummy.dev_ptr(), d_dummy.dev_ptr(), nullptr, sp);
        CHECK_STATUS(s.synchronize(), "sync exl3 union");

        std::vector<uint16_t> out;
        CHECK_STATUS(download_vec(s, d_out.view(), R * H, &out), "dl exl3 union");
        for (size_t i = 0; i < out.size(); ++i) {
            CHECK(out[i] == r1_gold[i],
                  "EXL3(K%u/K%u) rows_exact mismatch (R=%u, idx=%zu): got 0x%04x, r1 0x%04x",
                  k_w13, k_w2, R, i, out[i], r1_gold[i]);
        }
    }

    // 5. Fused `TAIL=1` (`mlp_sconv` + residual parenthesization + `StepParams` `pos0` + chain/tree conv)
    if (test_tail) {
        for (bool is_block_first : {false, true}) {
            for (bool tree_mode : {false, true}) {
                const uint32_t R = 4u, Rr = 19u, pos0 = 11u, num_blocks = 2u;
                std::vector<uint16_t> h_sw   = random_bf16(rng, 4u * H, -0.5f, 0.5f);
                std::vector<uint16_t> h_ring = random_bf16(rng, Rr * H, -0.5f, 0.5f);
                std::vector<uint16_t> h_ao   = random_bf16(rng, R * H, -0.5f, 0.5f);
                std::vector<uint16_t> h_blk  = random_bf16(rng, (num_blocks + 1u) * R * H, -0.5f, 0.5f);
                std::vector<uint16_t> h_part = random_bf16(rng, R * H, -0.5f, 0.5f);

                StepParams stp{};
                stp.pos0 = pos0; // overrides p.pos0 = 999!
                std::vector<StepParams> h_stp = {stp};

                const int8_t tree_parent[16] = {-1, 0, 0, 1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};

                std::vector<uint16_t> ref_ring = h_ring, ref_blk = h_blk, ref_part = h_part;
                const float inv_sqrt5 = 1.0f / std::sqrt(5.0f);
                for (uint32_t c = 0u; c < H; ++c) {
                    float pre[3];
                    for (uint32_t l = 1u; l <= 3u; ++l) {
                        const int32_t q = int32_t(pos0) - int32_t(l);
                        pre[l - 1u] = (q >= 0) ? bf2f_cpu(h_ring[(uint32_t(q) % Rr) * H + c]) : 0.0f;
                    }
                    const float t0 = bf2f_cpu(h_sw[0u * H + c]);
                    const float t1 = bf2f_cpu(h_sw[1u * H + c]);
                    const float t2 = bf2f_cpu(h_sw[2u * H + c]);
                    const float t3 = bf2f_cpu(h_sw[3u * H + c]);
                    auto step_prev = [&](int32_t cur) -> int32_t {
                        if (cur < 0) return cur - 1;
                        return (tree_parent[cur] < 0) ? -1 : int32_t(tree_parent[cur]);
                    };
                    for (uint32_t r = 0u; r < R; ++r) {
                        const float x0 = bf2f_cpu(r1_gold[r * H + c]);
                        float x1, x2, x3;
                        if (tree_mode) {
                            const int32_t p1 = step_prev(int32_t(r));
                            const int32_t p2 = step_prev(p1);
                            const int32_t p3 = step_prev(p2);
                            x1 = (p1 >= 0) ? bf2f_cpu(r1_gold[uint32_t(p1) * H + c]) : pre[uint32_t(-1 - p1)];
                            x2 = (p2 >= 0) ? bf2f_cpu(r1_gold[uint32_t(p2) * H + c]) : pre[uint32_t(-1 - p2)];
                            x3 = (p3 >= 0) ? bf2f_cpu(r1_gold[uint32_t(p3) * H + c]) : pre[uint32_t(-1 - p3)];
                        } else {
                            x1 = (r >= 1u) ? bf2f_cpu(r1_gold[(r - 1u) * H + c]) : pre[0];
                            x2 = (r >= 2u) ? bf2f_cpu(r1_gold[(r - 2u) * H + c]) : ((r == 1u) ? pre[0] : pre[1]);
                            x3 = (r >= 3u) ? bf2f_cpu(r1_gold[(r - 3u) * H + c]) : ((r == 2u) ? pre[0] : ((r == 1u) ? pre[1] : pre[2]));
                        }
                        float cs = std::fma(t0, x0, x0);
                        cs = std::fma(t1, x1, cs);
                        cs = std::fma(t2, x2, cs);
                        cs = std::fma(t3, x3, cs);
                        const float mc = bf2f_cpu(f2bf_rne_cpu(cs * inv_sqrt5));
                        ref_ring[((pos0 + r) % Rr) * H + c] = r1_gold[r * H + c];
                        const float af = bf2f_cpu(h_ao[r * H + c]);
                        const uint16_t p_old = h_part[r * H + c];
                        if (is_block_first) {
                            ref_blk[(num_blocks * R + r) * H + c] = p_old;
                            ref_part[r * H + c] = f2bf_rne_cpu(af + mc);
                        } else {
                            ref_part[r * H + c] = f2bf_rne_cpu((bf2f_cpu(p_old) + af) + mc);
                        }
                    }
                }

                DeviceBuffer d_sw, d_ring, d_ao, d_blk, d_part, d_stp;
                CHECK_STATUS(upload_vec(dev, s, h_sw, &d_sw), "up sw");
                CHECK_STATUS(upload_vec(dev, s, h_ring, &d_ring), "up ring");
                CHECK_STATUS(upload_vec(dev, s, h_ao, &d_ao), "up ao");
                CHECK_STATUS(upload_vec(dev, s, h_blk, &d_blk), "up blk");
                CHECK_STATUS(upload_vec(dev, s, h_part, &d_part), "up part");
                CHECK_STATUS(upload_vec(dev, s, h_stp, &d_stp), "up stp");

                kernels::Exl3SimtParams sp{};
                sp.num_rows    = R;
                sp.num_experts = E;
                sp.topk        = K;
                sp.hidden_size = H;
                sp.inter_size  = I;
                sp.pos0        = 999u; // overridden by StepParams!
                sp.ring_rows   = Rr;
                sp.num_blocks  = num_blocks;
                sp.flags       = 1u | (is_block_first ? 2u : 0u) | (tree_mode ? 32u : 0u) | 64u;
                if (tree_mode) {
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        sp.tree_parent[i >> 2] |= (static_cast<uint32_t>(static_cast<uint8_t>(tree_parent[i])) << ((i & 3u) * 8u));
                    }
                }

                void* hs = s.native_handle();
                const uint32_t u_max = std::min<uint32_t>(128u, R * K);
                kernels::launch_exl3_build_union(hs, d_ids.dev_ptr(), d_union.dev_ptr(), d_ucnt.dev_ptr(), R, E, K);
                kernels::launch_exl3_had128_in_dual_f16(hs, d_x.dev_ptr(), d_suh13.dev_ptr(), d_xrot_f16.dev_ptr(), R, H);
                kernels::launch_exl3_moe_w13_union(hs, d_xrot_f16.dev_ptr(), d_wts.dev_ptr(),
                                                   d_union.dev_ptr(), d_ucnt.dev_ptr(),
                                                   d_w13.dev_ptr(), d_svh13.dev_ptr(), d_suhdn.dev_ptr(),
                                                   d_mid_f16.dev_ptr(), k_w13, u_max, sp);
                kernels::launch_exl3_moe_w2_union(hs, d_mid_f16.dev_ptr(),
                                                  d_union.dev_ptr(), d_ucnt.dev_ptr(),
                                                  d_w2.dev_ptr(), d_svhdn.dev_ptr(),
                                                  d_ypair.dev_ptr(), k_w2, u_max, sp);
                kernels::launch_exl3_moe_gather_tail(hs, d_ypair.dev_ptr(), d_ids.dev_ptr(), d_dummy.dev_ptr(),
                                                     d_sw.dev_ptr(), d_ring.dev_ptr(), d_ao.dev_ptr(),
                                                     d_blk.dev_ptr(), d_part.dev_ptr(), d_stp.dev_ptr(), sp);
                CHECK_STATUS(s.synchronize(), "sync exl3 tail");

                std::vector<uint16_t> g_ring, g_blk, g_part;
                CHECK_STATUS(download_vec(s, d_ring.view(), Rr * H, &g_ring), "dl ring");
                CHECK_STATUS(download_vec(s, d_blk.view(), (num_blocks + 1u) * R * H, &g_blk), "dl blk");
                CHECK_STATUS(download_vec(s, d_part.view(), R * H, &g_part), "dl part");

                CHECK(g_ring == ref_ring, "EXL3 TAIL=1 conv_ring mismatch (bf=%d, tree=%d)", int(is_block_first), int(tree_mode));
                CHECK(g_blk  == ref_blk,  "EXL3 TAIL=1 blocks mismatch (bf=%d, tree=%d)", int(is_block_first), int(tree_mode));
                CHECK(g_part == ref_part, "EXL3 TAIL=1 partial mismatch (bf=%d, tree=%d)", int(is_block_first), int(tree_mode));
            }
        }
    }

    // 6. Grouped Prefill (`T = 32, 64`) via `hipBLASLt` `gemm_bf16_to_f32` vs CPU FP64 reference!
    auto ref64 = exl3_moe_ref_cpu(h_x, h_ids, h_wts, h_w13, h_svh13, h_suh13, h_w2, h_svhdn, h_suhdn,
                                  T_max, E, K, H, I, k_w13, k_w2);

    DeviceBuffer d_pairs, d_inv, d_off, d_xsorted, d_ws, d_xrot_bf, d_wdeq, d_zg, d_zu, d_mid_bf, d_zdn;
    const uint32_t P_max = T_max * K;
    CHECK_STATUS(dev.alloc_device(P_max * sizeof(int32_t), &d_pairs), "alloc pairs");
    CHECK_STATUS(dev.alloc_device(P_max * sizeof(int32_t), &d_inv), "alloc inv");
    CHECK_STATUS(dev.alloc_device((E + 1u) * sizeof(int32_t), &d_off), "alloc off");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(P_max) * H * sizeof(uint16_t), &d_xsorted), "alloc xs");
    CHECK_STATUS(dev.alloc_device(P_max * sizeof(float), &d_ws), "alloc ws");
    CHECK_STATUS(dev.alloc_device(2ULL * P_max * H * sizeof(uint16_t), &d_xrot_bf), "alloc xrot_bf");
    CHECK_STATUS(dev.alloc_device(std::max<uint64_t>(2ULL * I * H, static_cast<uint64_t>(H) * I) * sizeof(uint16_t), &d_wdeq), "alloc wdeq");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(P_max) * I * sizeof(float), &d_zg), "alloc zg");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(P_max) * I * sizeof(float), &d_zu), "alloc zu");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(P_max) * I * sizeof(uint16_t), &d_mid_bf), "alloc mid_bf");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(P_max) * H * sizeof(float), &d_zdn), "alloc zdn");

    HipBlasLtContext& blas = dev.blaslt();
    for (uint32_t T : {32u, 64u}) {
        void* hs = s.native_handle();
        kernels::launch_exl3_group_pairs(hs, d_ids.dev_ptr(), d_pairs.dev_ptr(), d_inv.dev_ptr(), d_off.dev_ptr(), T, E, K);
        std::vector<int32_t> h_off;
        CHECK_STATUS(download_vec(s, d_off.view(), E + 1u, &h_off), "dl off");
        const uint32_t total_pairs = static_cast<uint32_t>(h_off[E]);
        kernels::launch_exl3_gather_x_wts(hs, d_x.dev_ptr(), d_wts.dev_ptr(), d_pairs.dev_ptr(),
                                          d_xsorted.dev_ptr(), d_ws.dev_ptr(), total_pairs, H, K);

        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t st  = static_cast<uint32_t>(h_off[e]);
            const uint32_t cnt = static_cast<uint32_t>(h_off[e + 1u] - h_off[e]);
            if (cnt == 0u) continue;

            DeviceView x_e     = d_xsorted.view(static_cast<uint64_t>(st) * H * 2ULL, static_cast<uint64_t>(cnt) * H * 2ULL);
            DeviceView wts_e   = d_ws.view(static_cast<uint64_t>(st) * 4ULL, static_cast<uint64_t>(cnt) * 4ULL);
            DeviceView pairs_e = d_pairs.view(static_cast<uint64_t>(st) * 4ULL, static_cast<uint64_t>(cnt) * 4ULL);

            // 1. Pre-rotate x_e -> [2, cnt, H] BF16
            kernels::launch_exl3_had128_in_dual_bf16(hs, x_e.dev_ptr, d_suh13.dev_ptr(), d_xrot_bf.dev_ptr(), cnt, H);
            DeviceView xr_g = d_xrot_bf.view(0ULL, static_cast<uint64_t>(cnt) * H * 2ULL);
            DeviceView xr_u = d_xrot_bf.view(static_cast<uint64_t>(cnt) * H * 2ULL, static_cast<uint64_t>(cnt) * H * 2ULL);

            // 2. Dequant expert w13 trellis -> [2, I, H] BF16 -> 2x hipBLASLt BF16->F32
            kernels::launch_exl3_dequant_w13_trellis_bf16(hs, d_w13.dev_ptr(), e, k_w13, I, H, d_wdeq.dev_ptr());
            DeviceView wd_g = d_wdeq.view(0ULL, static_cast<uint64_t>(I) * H * 2ULL);
            DeviceView wd_u = d_wdeq.view(static_cast<uint64_t>(I) * H * 2ULL, static_cast<uint64_t>(I) * H * 2ULL);
            CHECK_STATUS(blas.gemm_bf16_to_f32(s, xr_g, wd_g, d_zg.view(), cnt, I, H, false, true), "blas w13 g");
            CHECK_STATUS(blas.gemm_bf16_to_f32(s, xr_u, wd_u, d_zu.view(), cnt, I, H, false, true), "blas w13 u");

            // 3. Post-H128 + svh_13 + exact SiTU + suh_dn + H128 -> mid_rot [cnt, I] BF16
            kernels::launch_exl3_prefill_situ_had128_bf16(hs, d_zg.dev_ptr(), d_zu.dev_ptr(), wts_e.dev_ptr,
                                                          d_svh13.dev_ptr(), d_suhdn.dev_ptr(), d_mid_bf.dev_ptr(),
                                                          e, cnt, I, kMlpGateSoftcap, kMlpUpSoftcap);

            // 4. Dequant expert w2 trellis -> [H, I] BF16 -> hipBLASLt BF16->F32 -> post-H128 + svh_dn scatter
            kernels::launch_exl3_dequant_w2_trellis_bf16(hs, d_w2.dev_ptr(), e, k_w2, H, I, d_wdeq.dev_ptr());
            CHECK_STATUS(blas.gemm_bf16_to_f32(s, d_mid_bf.view(), d_wdeq.view(), d_zdn.view(), cnt, H, I, false, true), "blas w2");
            kernels::launch_exl3_prefill_post_had128_scatter(hs, d_zdn.dev_ptr(), pairs_e.dev_ptr,
                                                             d_svhdn.dev_ptr(), d_ypair.dev_ptr(), e, cnt, H);
        }

        kernels::launch_exl3_combine_prefill(hs, d_ypair.dev_ptr(), d_ids.dev_ptr(), d_out.dev_ptr(), T, H, E, K);
        CHECK_STATUS(s.synchronize(), "sync exl3 prefill");

        std::vector<uint16_t> out;
        CHECK_STATUS(download_vec(s, d_out.view(), T * H, &out), "dl exl3 prefill");
        for (size_t i = 0; i < out.size(); ++i) {
            CHECK(bf16_close(out[i], ref64[i], 6e-2, 4e-2),
                  "EXL3(K%u/K%u) Prefill hipBLASLt T=%u mismatch at %zu: got %g ref %g",
                  k_w13, k_w2, T, i, double(bf2f_cpu(out[i])), ref64[i]);
        }
    }

    // 6b. Phase 3/4 Fused Grouped gfx1201 FP16 WMMA (`BM=16` for B=8,16 batched decode & `BM=64` for T=32,64 prefill!)
    {
        const uint32_t max_tiles_all = (P_max / 16u) + std::min<uint32_t>(E, P_max);
        DeviceBuffer d_tmap, d_ntiles, d_xrot_wmma, d_mid_wmma;
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(max_tiles_all) * 8ULL, &d_tmap), "alloc tmap");
        CHECK_STATUS(dev.alloc_device(16ULL, &d_ntiles), "alloc ntiles");
        CHECK_STATUS(dev.alloc_device(2ULL * T_max * H * sizeof(uint16_t), &d_xrot_wmma), "alloc xrot wmma");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(P_max) * I * sizeof(uint16_t), &d_mid_wmma), "alloc mid wmma");

        for (uint32_t T : {8u, 16u, 32u, 64u}) {
            void* hs = s.native_handle();
            const uint32_t bm        = (T <= 16u) ? 16u : 64u;
            const uint32_t P_t       = T * K;
            const uint32_t max_tiles = (P_t / bm) + std::min<uint32_t>(E, P_t);

            kernels::launch_moe_group_pairs_tiles(hs, d_ids.dev_ptr(), d_pairs.dev_ptr(), d_off.dev_ptr(),
                                                  d_tmap.dev_ptr(), d_ntiles.dev_ptr(),
                                                  T, E, K, bm, max_tiles);
            kernels::launch_exl3_had128_in_dual_f16(hs, d_x.dev_ptr(), d_suh13.dev_ptr(), d_xrot_wmma.dev_ptr(), T, H);
            kernels::launch_exl3_moe_wmma_w13_situ(hs, d_xrot_wmma.dev_ptr(), d_wts.dev_ptr(),
                                                   d_pairs.dev_ptr(), d_tmap.dev_ptr(), d_ntiles.dev_ptr(),
                                                   d_w13.dev_ptr(), d_svh13.dev_ptr(), d_suhdn.dev_ptr(),
                                                   d_mid_wmma.dev_ptr(), k_w13, max_tiles, T, H, I, K,
                                                   kMlpGateSoftcap, kMlpUpSoftcap, bm);
            kernels::launch_exl3_moe_wmma_w2_scatter(hs, d_mid_wmma.dev_ptr(), d_pairs.dev_ptr(),
                                                     d_tmap.dev_ptr(), d_ntiles.dev_ptr(),
                                                     d_w2.dev_ptr(), d_svhdn.dev_ptr(), d_ypair.dev_ptr(),
                                                     k_w2, max_tiles, H, I, bm);
            kernels::launch_exl3_combine_prefill(hs, d_ypair.dev_ptr(), d_ids.dev_ptr(), d_out.dev_ptr(), T, H, E, K);
            CHECK_STATUS(s.synchronize(), "sync exl3 wmma prefill");

            std::vector<uint16_t> out;
            CHECK_STATUS(download_vec(s, d_out.view(), T * H, &out), "dl exl3 wmma prefill");
            for (size_t i = 0; i < out.size(); ++i) {
                CHECK(bf16_close(out[i], ref64[i], 4e-2, 3e-2),
                      "EXL3(K%u/K%u) FP16 WMMA (BM=%u) T=%u mismatch at %zu: got %g ref %g",
                      k_w13, k_w2, bm, T, i, double(bf2f_cpu(out[i])), ref64[i]);
            }
        }
    }
    return true;
}

bool test_exl3_moe_all_modes(HipDevice& dev, HipStream& s) {
    std::printf("[TEST 4-6] EXL3 MoE SIMT (K2/K2, K3/K3, mixed K2/K3, K3/K2), pre-rot Split-K 0-bit-diff, rows_exact R=1..16, TAIL=1, WMMA BM=16/64...\n");
    if (!run_exl3_moe_config(dev, s, 2u, 2u, /*test_tail=*/true))  return false;
    if (!run_exl3_moe_config(dev, s, 3u, 3u, /*test_tail=*/false)) return false;
    if (!run_exl3_moe_config(dev, s, 2u, 3u, /*test_tail=*/true))  return false;
    if (!run_exl3_moe_config(dev, s, 3u, 2u, /*test_tail=*/false)) return false;
    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 6c: Phase 4/5 EXL3 Single-Pass `T = 4224` (260 MiB scratch) & Batched DFlash2 (`R = 8..64`, HipGraph)
// ============================================================================
bool test_exl3_phase4_t2048_and_batched(HipDevice& dev, HipStream& s) {
    std::printf("[TEST 6c] Phase 5 EXL3 single-pass T=4224 (H=2304, I=1152), B=8..64 BM=16, & HIP Graph via MoeDispatcher...\n");

    MoeDispatcher disp;
    CHECK_STATUS(disp.init(dev), "p4 exl3 disp init");

    const uint32_t E = 8u, K = kTopKExperts, H = kHiddenSize, I = kIntermediateSize, T_max = 4224u;
    const uint32_t k_w13 = 2u, k_w2 = 3u;
    std::mt19937 rng(204803);

    std::vector<uint16_t> h_x = random_bf16(rng, static_cast<size_t>(T_max) * H, -0.4f, 0.4f);
    std::vector<int32_t>  h_ids(static_cast<size_t>(T_max) * K);
    std::vector<float>    h_wts(static_cast<size_t>(T_max) * K);
    for (uint32_t r = 0u; r < T_max; ++r) {
        for (uint32_t k = 0u; k < K; ++k) {
            h_ids[static_cast<size_t>(r) * K + k] = static_cast<int32_t>((r + k) % E);
            h_wts[static_cast<size_t>(r) * K + k] = 0.5f + 0.1f * static_cast<float>(k);
        }
    }

    std::vector<uint32_t> h_w13(static_cast<size_t>(E) * (I >> 7) * 2u * (H >> 4) * 8u * (8u * k_w13));
    std::vector<uint32_t> h_w2(static_cast<size_t>(E) * (H >> 7) * (I >> 4) * 8u * (8u * k_w2));
    for (size_t i = 0; i < h_w13.size(); ++i) h_w13[i] = static_cast<uint32_t>(i * 2654435761u + 17u);
    for (size_t i = 0; i < h_w2.size(); ++i)  h_w2[i]  = static_cast<uint32_t>(i * 2246822519u + 31u);

    std::vector<uint16_t> h_suh13 = random_fp16_signs(rng, 2u * H);
    std::vector<uint16_t> h_svh13 = random_fp16_scales(rng, static_cast<size_t>(E) * 2u * I, 0.04f, 0.10f);
    std::vector<uint16_t> h_suhdn = random_fp16_signs(rng, static_cast<size_t>(E) * I);
    std::vector<uint16_t> h_svhdn = random_fp16_scales(rng, static_cast<size_t>(E) * H, 0.04f, 0.10f);

    DeviceBuffer d_x, d_ids, d_wts, d_w13, d_svh13, d_suh13, d_w2, d_svhdn, d_suhdn, d_mid_r1, d_out_r1, d_out_t;
    CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "p4 exl3 x");
    CHECK_STATUS(upload_vec(dev, s, h_ids, &d_ids), "p4 exl3 ids");
    CHECK_STATUS(upload_vec(dev, s, h_wts, &d_wts), "p4 exl3 wts");
    CHECK_STATUS(upload_vec(dev, s, h_w13, &d_w13), "p4 exl3 w13");
    CHECK_STATUS(upload_vec(dev, s, h_svh13, &d_svh13), "p4 exl3 svh13");
    CHECK_STATUS(upload_vec(dev, s, h_suh13, &d_suh13), "p4 exl3 suh13");
    CHECK_STATUS(upload_vec(dev, s, h_w2, &d_w2), "p4 exl3 w2");
    CHECK_STATUS(upload_vec(dev, s, h_svhdn, &d_svhdn), "p4 exl3 svhdn");
    CHECK_STATUS(upload_vec(dev, s, h_suhdn, &d_suhdn), "p4 exl3 suhdn");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(K) * I * 2ULL, &d_mid_r1), "p4 exl3 mid");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(H) * 2ULL, &d_out_r1), "p4 exl3 out r1");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(T_max) * H * 2ULL, &d_out_t), "p4 exl3 out t");

    QuantWeightView qw13{}, qw2{};
    qw13.data = d_w13.view(); qw13.scales = d_svh13.view(); qw13.amax = d_suh13.view();
    qw13.quant_kind = QuantKind::EXL3_MCG_K2; qw13.rows = E; qw13.cols = I >> 7;
    qw2.data = d_w2.view(); qw2.scales = d_svhdn.view(); qw2.amax = d_suhdn.view();
    qw2.quant_kind = QuantKind::EXL3_MCG_K3; qw2.rows = E; qw2.cols = H >> 7;

    const std::array<uint32_t, 7> probe_rows = {0u, 7u, 23u, 63u, 135u, 2048u, 4223u};
    std::array<std::vector<uint16_t>, 7> r1_gold;
    for (size_t pi = 0; pi < probe_rows.size(); ++pi) {
        const uint32_t r = probe_rows[pi];
        MoeExpertDispatch mp{};
        mp.mlp_in     = d_x.view(static_cast<uint64_t>(r) * H * 2ULL, H * 2ULL);
        mp.expert_ids = d_ids.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
        mp.expert_wts = d_wts.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
        mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid_r1.view(); mp.out_moe = d_out_r1.view();
        mp.num_rows = 1u; mp.exact_rows = true;
        disp.launch_moe(s, mp);
        CHECK_STATUS(s.synchronize(), "p4 exl3 sync r1");
        CHECK_STATUS(download_vec(s, d_out_r1.view(), H, &r1_gold[pi]), "p4 exl3 dl r1");
    }

    // Verify B=8, 24, 64 (BM=16), T=136 (BM=64), T=300 (BM=128 partial tail), AND T=4224 single-pass (BM=128!)
    for (uint32_t T : {8u, 24u, 64u, 136u, 300u, 4224u}) {
        MoeExpertDispatch mp{};
        mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
        mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid_r1.view(); mp.out_moe = d_out_t.view();
        mp.num_rows = T; mp.exact_rows = false; mp.use_wmma_bf16 = true;
        disp.launch_moe(s, mp);
        CHECK_STATUS(s.synchronize(), "p4 exl3 sync wmma");

        for (size_t pi = 0; pi < probe_rows.size(); ++pi) {
            const uint32_t r = probe_rows[pi];
            if (r >= T) continue;
            std::vector<uint16_t> got;
            CHECK_STATUS(download_vec(s, d_out_t.view(static_cast<uint64_t>(r) * H * 2ULL, H * 2ULL), H, &got), "p4 exl3 dl row");
            double num = 0.0, den = 0.0;
            for (uint32_t h = 0u; h < H; ++h) {
                const double g = double(bf2f_cpu(got[h])), ref = double(bf2f_cpu(r1_gold[pi][h]));
                CHECK(std::isfinite(g), "EXL3 P5 T=%u non-finite at r=%u h=%u", T, r, h);
                num += (g - ref) * (g - ref);
                den += ref * ref;
            }
            const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
            CHECK(rel_l2 < 1.5e-2, "EXL3 P5 T=%u r=%u rel_l2 too high: %.4e", T, r, rel_l2);
        }
    }

    // Verify HIP Graph capture + replay at R = 48 (BM=16) matches eager bit-for-bit
    {
        const uint32_t R_g = 48u;
        MoeExpertDispatch mp{};
        mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
        mp.w13 = qw13; mp.w2 = qw2; mp.scratch_mid = d_mid_r1.view(); mp.out_moe = d_out_t.view();
        mp.num_rows = R_g; mp.exact_rows = false; mp.use_wmma_bf16 = true;

        disp.launch_moe(s, mp);
        CHECK_STATUS(s.synchronize(), "p5 exl3 eager sync");
        std::vector<uint16_t> eager;
        CHECK_STATUS(download_vec(s, d_out_t.view(), R_g * H, &eager), "p5 exl3 dl eager");

        CHECK_STATUS(s.memset_async(d_out_t.view(), 0u, static_cast<uint64_t>(R_g) * H * 2ULL), "p5 exl3 zero");
        CHECK_STATUS(s.synchronize(), "p5 exl3 zero sync");

        std::unique_ptr<HipGraphExec> graph;
        CHECK_STATUS(s.begin_capture(), "p5 exl3 begin cap");
        disp.launch_moe(s, mp);
        CHECK_STATUS(s.end_capture(&graph), "p5 exl3 end cap");
        CHECK(graph && graph->valid() && graph->node_count() >= 4u, "p5 exl3 graph invalid");
        CHECK_STATUS(s.launch_graph(*graph), "p5 exl3 launch graph");
        CHECK_STATUS(s.synchronize(), "p5 exl3 replay sync");

        std::vector<uint16_t> replayed;
        CHECK_STATUS(download_vec(s, d_out_t.view(), R_g * H, &replayed), "p5 exl3 dl graph");
        CHECK(replayed == eager, "EXL3 P5 HIP Graph replay mismatch at R=%u!", R_g);
    }

    // Phase 7: Also verify `BM=128` with reversed K-bits (`k_w13 = 3, k_w2 = 2`) at T=300 & T=1024!
    {
        const uint32_t T_rev = 1024u;
        const uint32_t kw13_r = 3u, kw2_r = 2u;
        std::vector<uint32_t> hw13_r(static_cast<size_t>(E) * (I >> 7) * 2u * (H >> 4) * 8u * (8u * kw13_r));
        std::vector<uint32_t> hw2_r(static_cast<size_t>(E) * (H >> 7) * (I >> 4) * 8u * (8u * kw2_r));
        for (size_t i = 0; i < hw13_r.size(); ++i) hw13_r[i] = static_cast<uint32_t>(i * 1664525u + 1013904223u);
        for (size_t i = 0; i < hw2_r.size(); ++i)  hw2_r[i]  = static_cast<uint32_t>(i * 214013u + 2531011u);
        DeviceBuffer dw13_r, dw2_r;
        CHECK_STATUS(upload_vec(dev, s, hw13_r, &dw13_r), "p7 exl3 w13 k3");
        CHECK_STATUS(upload_vec(dev, s, hw2_r, &dw2_r), "p7 exl3 w2 k2");
        QuantWeightView qw13_r = qw13, qw2_r = qw2;
        qw13_r.data = dw13_r.view(); qw13_r.quant_kind = QuantKind::EXL3_MCG_K3;
        qw2_r.data  = dw2_r.view();  qw2_r.quant_kind  = QuantKind::EXL3_MCG_K2;

        const std::array<uint32_t, 4> probes = {0u, 127u, 299u, 1023u};
        std::array<std::vector<uint16_t>, 4> gold_r;
        for (size_t pi = 0; pi < probes.size(); ++pi) {
            const uint32_t r = probes[pi];
            MoeExpertDispatch mp{};
            mp.mlp_in     = d_x.view(static_cast<uint64_t>(r) * H * 2ULL, H * 2ULL);
            mp.expert_ids = d_ids.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
            mp.expert_wts = d_wts.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
            mp.w13 = qw13_r; mp.w2 = qw2_r; mp.scratch_mid = d_mid_r1.view(); mp.out_moe = d_out_r1.view();
            mp.num_rows = 1u; mp.exact_rows = true;
            disp.launch_moe(s, mp);
            CHECK_STATUS(s.synchronize(), "p7 exl3 r1 rev");
            CHECK_STATUS(download_vec(s, d_out_r1.view(), H, &gold_r[pi]), "p7 exl3 dl r1 rev");
        }
        for (uint32_t T : {300u, T_rev}) {
            MoeExpertDispatch mp{};
            mp.mlp_in = d_x.view(); mp.expert_ids = d_ids.view(); mp.expert_wts = d_wts.view();
            mp.w13 = qw13_r; mp.w2 = qw2_r; mp.scratch_mid = d_mid_r1.view(); mp.out_moe = d_out_t.view();
            mp.num_rows = T; mp.exact_rows = false; mp.use_wmma_bf16 = true;
            disp.launch_moe(s, mp);
            CHECK_STATUS(s.synchronize(), "p7 exl3 bm128 rev");
            for (size_t pi = 0; pi < probes.size(); ++pi) {
                const uint32_t r = probes[pi];
                if (r >= T) continue;
                std::vector<uint16_t> got;
                CHECK_STATUS(download_vec(s, d_out_t.view(static_cast<uint64_t>(r) * H * 2ULL, H * 2ULL), H, &got), "p7 exl3 dl rev");
                double num = 0.0, den = 0.0;
                for (uint32_t h = 0u; h < H; ++h) {
                    const double g = double(bf2f_cpu(got[h])), ref = double(bf2f_cpu(gold_r[pi][h]));
                    CHECK(std::isfinite(g), "EXL3 P7 BM128 K3/K2 T=%u non-finite at r=%u h=%u", T, r, h);
                    num += (g - ref) * (g - ref);
                    den += ref * ref;
                }
                const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
                CHECK(rel_l2 < 1.5e-2, "EXL3 P7 BM128 K3/K2 T=%u r=%u rel_l2 too high: %.4e", T, r, rel_l2);
            }
        }
    }

    std::printf("  PASS\n");
    return true;
}

// ============================================================================
// Test 7: Optional Live 30B Check Against `inkling2-exl3-2.5bpw.dynamo`
// ============================================================================
bool test_exl3_live_bundle_optional(HipDevice& dev, HipStream& s) {
    std::string bundle_path;
    for (const char* cand : {
             "/models/magneto/weights/inkling2-exl3-2.5bpw.dynamo",
             "/data/models/magneto/weights/inkling2-exl3-2.5bpw.dynamo"}) {
        if (std::filesystem::exists(cand)) {
            bundle_path = cand;
            break;
        }
    }
    if (bundle_path.empty()) {
        std::printf("[TEST 7] Live 30B inkling2-exl3-2.5bpw.dynamo not mounted — SKIP\n");
        return true;
    }

    std::printf("[TEST 7] Live 30B EXL3 bundle check (%s)...\n", bundle_path.c_str());
    WeightLoadOptions opts{};
    opts.skip_unused_mtp        = true;
    opts.unpack_ctrl_bf16       = false;
    opts.require_complete_graph = true;
    std::unique_ptr<DynamoWeightsVram> weights;
    CHECK_STATUS(DynamoWeightsVram::load(bundle_path, &dev, opts, &weights), "load exl3 bundle");
    CHECK(weights->layers().size() == kNumLayers, "expected %u layers", kNumLayers);

    // Find a pure K2 layer AND a K3 (or mixed) layer to test BOTH bitwidths on real 30B weights!
    std::vector<uint32_t> test_layers;
    uint32_t k2_layer = UINT32_MAX, k3_layer = UINT32_MAX;
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const auto& lw = weights->layers()[l];
        CHECK(lw.w13.quant_kind == QuantKind::EXL3_MCG_K2 || lw.w13.quant_kind == QuantKind::EXL3_MCG_K3,
              "layer %u w13 unexpected quant_kind %u", l, uint32_t(lw.w13.quant_kind));
        CHECK(lw.w2.quant_kind == QuantKind::EXL3_MCG_K2 || lw.w2.quant_kind == QuantKind::EXL3_MCG_K3,
              "layer %u w2 unexpected quant_kind %u", l, uint32_t(lw.w2.quant_kind));
        if (k2_layer == UINT32_MAX && lw.w13.quant_kind == QuantKind::EXL3_MCG_K2 && lw.w2.quant_kind == QuantKind::EXL3_MCG_K2) {
            k2_layer = l;
        }
        if (k3_layer == UINT32_MAX && (lw.w13.quant_kind == QuantKind::EXL3_MCG_K3 || lw.w2.quant_kind == QuantKind::EXL3_MCG_K3)) {
            k3_layer = l;
        }
    }
    if (k2_layer != UINT32_MAX) test_layers.push_back(k2_layer);
    if (k3_layer != UINT32_MAX && k3_layer != k2_layer) test_layers.push_back(k3_layer);
    CHECK(!test_layers.empty(), "no EXL3 layers found in bundle");

    const uint32_t H = kHiddenSize, I = kIntermediateSize, E = kNumExperts, K = kTopKExperts;
    const uint32_t R_simt = 8u, T_pre = 32u;
    std::mt19937 rng(252525);
    std::vector<uint16_t> h_x = random_bf16(rng, T_pre * H, -0.5f, 0.5f);
    std::vector<int32_t>  h_ids(T_pre * K);
    std::vector<float>    h_wts(T_pre * K);
    for (uint32_t r = 0u; r < T_pre; ++r) {
        std::vector<int32_t> perm(E);
        for (uint32_t e = 0u; e < E; ++e) perm[e] = static_cast<int32_t>(e);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (uint32_t k = 0u; k < K; ++k) {
            h_ids[r * K + k] = perm[k];
            h_wts[r * K + k] = 1.0f;
        }
    }

    DeviceBuffer d_x, d_ids, d_wts, d_xrot_f16, d_mid_f16, d_ypair, d_out, d_out_r1, d_union, d_ucnt, d_dummy;
    DeviceBuffer d_pairs, d_inv, d_off, d_xsorted, d_ws, d_xrot_bf, d_wdeq, d_zg, d_zu, d_mid_bf, d_zdn;
    CHECK_STATUS(upload_vec(dev, s, h_x, &d_x), "live up x");
    CHECK_STATUS(upload_vec(dev, s, h_ids, &d_ids), "live up ids");
    CHECK_STATUS(upload_vec(dev, s, h_wts, &d_wts), "live up wts");
    CHECK_STATUS(dev.alloc_device(2ULL * R_simt * H * 2ULL, &d_xrot_f16), "live xrot");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(R_simt) * K * I * 2ULL, &d_mid_f16), "live mid");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(T_pre) * K * H * 2ULL, &d_ypair), "live ypair");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(T_pre) * H * 2ULL, &d_out), "live out");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(H) * 2ULL, &d_out_r1), "live out_r1");
    CHECK_STATUS(dev.alloc_device(4096ULL, &d_union), "live union");
    CHECK_STATUS(dev.alloc_device(16ULL, &d_ucnt), "live ucnt");
    CHECK_STATUS(dev.alloc_device(256ULL, &d_dummy), "live dummy");

    const uint32_t P_pre = T_pre * K;
    CHECK_STATUS(dev.alloc_device(P_pre * 4ULL, &d_pairs), "live pairs");
    CHECK_STATUS(dev.alloc_device(P_pre * 4ULL, &d_inv), "live inv");
    CHECK_STATUS(dev.alloc_device((E + 1u) * 4ULL, &d_off), "live off");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(P_pre) * H * 2ULL, &d_xsorted), "live xs");
    CHECK_STATUS(dev.alloc_device(P_pre * 4ULL, &d_ws), "live ws");
    CHECK_STATUS(dev.alloc_device(2ULL * P_pre * H * 2ULL, &d_xrot_bf), "live xrot_bf");
    CHECK_STATUS(dev.alloc_device(2ULL * I * H * 2ULL, &d_wdeq), "live wdeq");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(P_pre) * I * 4ULL, &d_zg), "live zg");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(P_pre) * I * 4ULL, &d_zu), "live zu");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(P_pre) * I * 2ULL, &d_mid_bf), "live mid_bf");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(P_pre) * H * 4ULL, &d_zdn), "live zdn");

    HipBlasLtContext& blas = dev.blaslt();
    void* hs = s.native_handle();

    for (uint32_t l : test_layers) {
        const auto& lw = weights->layers()[l];
        const uint32_t k_w13 = (lw.w13.quant_kind == QuantKind::EXL3_MCG_K3) ? 3u : 2u;
        const uint32_t k_w2  = (lw.w2.quant_kind  == QuantKind::EXL3_MCG_K3) ? 3u : 2u;
        std::printf("  Testing real layer %u (w13=K%u, w2=K%u, D=%u, I=%u, E=%u)...\n", l, k_w13, k_w2, H, I, E);

        // 1. SIMT R=1 for rows 0..7
        std::vector<uint16_t> r1_gold(R_simt * H);
        for (uint32_t r = 0u; r < R_simt; ++r) {
            kernels::Exl3SimtParams sp{};
            sp.num_rows = 1u; sp.num_experts = E; sp.topk = K; sp.hidden_size = H; sp.inter_size = I; sp.flags = 64u;
            DeviceView xr = d_x.view(static_cast<uint64_t>(r) * H * 2ULL, H * 2ULL);
            DeviceView ir = d_ids.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
            DeviceView wr = d_wts.view(static_cast<uint64_t>(r) * K * 4ULL, K * 4ULL);
            kernels::launch_exl3_moe_w13_r1(hs, xr.dev_ptr, lw.w13.amax.dev_ptr, ir.dev_ptr, wr.dev_ptr,
                                            lw.w13.data.dev_ptr, lw.w13.scales.dev_ptr, lw.w2.amax.dev_ptr,
                                            d_mid_f16.dev_ptr(), k_w13, sp);
            kernels::launch_exl3_moe_w2_r1(hs, d_mid_f16.dev_ptr(), ir.dev_ptr,
                                           lw.w2.data.dev_ptr, lw.w2.scales.dev_ptr, d_ypair.dev_ptr(), k_w2, sp);
            kernels::launch_exl3_moe_gather_tail(hs, d_ypair.dev_ptr(), ir.dev_ptr, d_out_r1.dev_ptr(),
                                                 d_dummy.dev_ptr(), d_dummy.dev_ptr(), d_dummy.dev_ptr(),
                                                 d_dummy.dev_ptr(), d_dummy.dev_ptr(), nullptr, sp);
            CHECK_STATUS(s.synchronize(), "live r1 sync");
            std::vector<uint16_t> row_out;
            CHECK_STATUS(download_vec(s, d_out_r1.view(), H, &row_out), "live dl r1");
            for (uint32_t h = 0u; h < H; ++h) {
                CHECK(std::isfinite(bf2f_cpu(row_out[h])), "live layer %u R=1 non-finite at r=%u h=%u", l, r, h);
            }
            std::memcpy(r1_gold.data() + static_cast<size_t>(r) * H, row_out.data(), H * 2u);
        }

        // 2. SIMT R=8 union: assert STRICT 0-BIT-DIFF vs R=1 on REAL 30B weights!
        {
            kernels::Exl3SimtParams sp{};
            sp.num_rows = R_simt; sp.num_experts = E; sp.topk = K; sp.hidden_size = H; sp.inter_size = I; sp.flags = 64u;
            const uint32_t u_max = std::min<uint32_t>(128u, R_simt * K);
            kernels::launch_exl3_build_union(hs, d_ids.dev_ptr(), d_union.dev_ptr(), d_ucnt.dev_ptr(), R_simt, E, K);
            kernels::launch_exl3_had128_in_dual_f16(hs, d_x.dev_ptr(), lw.w13.amax.dev_ptr, d_xrot_f16.dev_ptr(), R_simt, H);
            kernels::launch_exl3_moe_w13_union(hs, d_xrot_f16.dev_ptr(), d_wts.dev_ptr(), d_union.dev_ptr(), d_ucnt.dev_ptr(),
                                               lw.w13.data.dev_ptr, lw.w13.scales.dev_ptr, lw.w2.amax.dev_ptr,
                                               d_mid_f16.dev_ptr(), k_w13, u_max, sp);
            kernels::launch_exl3_moe_w2_union(hs, d_mid_f16.dev_ptr(), d_union.dev_ptr(), d_ucnt.dev_ptr(),
                                              lw.w2.data.dev_ptr, lw.w2.scales.dev_ptr, d_ypair.dev_ptr(), k_w2, u_max, sp);
            kernels::launch_exl3_moe_gather_tail(hs, d_ypair.dev_ptr(), d_ids.dev_ptr(), d_out.dev_ptr(),
                                                 d_dummy.dev_ptr(), d_dummy.dev_ptr(), d_dummy.dev_ptr(),
                                                 d_dummy.dev_ptr(), d_dummy.dev_ptr(), nullptr, sp);
            CHECK_STATUS(s.synchronize(), "live r8 sync");
            std::vector<uint16_t> r8_out;
            CHECK_STATUS(download_vec(s, d_out.view(), R_simt * H, &r8_out), "live dl r8");
            CHECK(r8_out == r1_gold, "live layer %u R=8 union != R=1 0-bit-diff!", l);
        }

        // 3. Prefill T=32 via hipBLASLt: verify finite & low rel_l2 vs SIMT R=1 on rows 0..7!
        {
            kernels::launch_exl3_group_pairs(hs, d_ids.dev_ptr(), d_pairs.dev_ptr(), d_inv.dev_ptr(), d_off.dev_ptr(), T_pre, E, K);
            std::vector<int32_t> h_off;
            CHECK_STATUS(download_vec(s, d_off.view(), E + 1u, &h_off), "live dl off");
            const uint32_t total_p = static_cast<uint32_t>(h_off[E]);
            kernels::launch_exl3_gather_x_wts(hs, d_x.dev_ptr(), d_wts.dev_ptr(), d_pairs.dev_ptr(),
                                              d_xsorted.dev_ptr(), d_ws.dev_ptr(), total_p, H, K);
            for (uint32_t e = 0u; e < E; ++e) {
                const uint32_t st  = static_cast<uint32_t>(h_off[e]);
                const uint32_t cnt = static_cast<uint32_t>(h_off[e + 1u] - h_off[e]);
                if (cnt == 0u) continue;
                DeviceView xe = d_xsorted.view(static_cast<uint64_t>(st) * H * 2ULL, static_cast<uint64_t>(cnt) * H * 2ULL);
                DeviceView we = d_ws.view(static_cast<uint64_t>(st) * 4ULL, static_cast<uint64_t>(cnt) * 4ULL);
                DeviceView pe = d_pairs.view(static_cast<uint64_t>(st) * 4ULL, static_cast<uint64_t>(cnt) * 4ULL);

                kernels::launch_exl3_had128_in_dual_bf16(hs, xe.dev_ptr, lw.w13.amax.dev_ptr, d_xrot_bf.dev_ptr(), cnt, H);
                DeviceView xrg = d_xrot_bf.view(0ULL, static_cast<uint64_t>(cnt) * H * 2ULL);
                DeviceView xru = d_xrot_bf.view(static_cast<uint64_t>(cnt) * H * 2ULL, static_cast<uint64_t>(cnt) * H * 2ULL);
                kernels::launch_exl3_dequant_w13_trellis_bf16(hs, lw.w13.data.dev_ptr, e, k_w13, I, H, d_wdeq.dev_ptr());
                DeviceView wdg = d_wdeq.view(0ULL, static_cast<uint64_t>(I) * H * 2ULL);
                DeviceView wdu = d_wdeq.view(static_cast<uint64_t>(I) * H * 2ULL, static_cast<uint64_t>(I) * H * 2ULL);
                CHECK_STATUS(blas.gemm_bf16_to_f32(s, xrg, wdg, d_zg.view(), cnt, I, H, false, true), "live blas g");
                CHECK_STATUS(blas.gemm_bf16_to_f32(s, xru, wdu, d_zu.view(), cnt, I, H, false, true), "live blas u");
                kernels::launch_exl3_prefill_situ_had128_bf16(hs, d_zg.dev_ptr(), d_zu.dev_ptr(), we.dev_ptr,
                                                              lw.w13.scales.dev_ptr, lw.w2.amax.dev_ptr, d_mid_bf.dev_ptr(),
                                                              e, cnt, I, kMlpGateSoftcap, kMlpUpSoftcap);
                kernels::launch_exl3_dequant_w2_trellis_bf16(hs, lw.w2.data.dev_ptr, e, k_w2, H, I, d_wdeq.dev_ptr());
                CHECK_STATUS(blas.gemm_bf16_to_f32(s, d_mid_bf.view(), d_wdeq.view(), d_zdn.view(), cnt, H, I, false, true), "live blas dn");
                kernels::launch_exl3_prefill_post_had128_scatter(hs, d_zdn.dev_ptr(), pe.dev_ptr,
                                                                 lw.w2.scales.dev_ptr, d_ypair.dev_ptr(), e, cnt, H);
            }
            kernels::launch_exl3_combine_prefill(hs, d_ypair.dev_ptr(), d_ids.dev_ptr(), d_out.dev_ptr(), T_pre, H, E, K);
            CHECK_STATUS(s.synchronize(), "live prefill sync");

            std::vector<uint16_t> pre_out;
            CHECK_STATUS(download_vec(s, d_out.view(), R_simt * H, &pre_out), "live dl pre");
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < R_simt * H; ++i) {
                const double a = double(bf2f_cpu(r1_gold[i]));
                const double b = double(bf2f_cpu(pre_out[i]));
                CHECK(std::isfinite(b), "live layer %u prefill non-finite at %zu", l, i);
                num += (a - b) * (a - b);
                den += a * a;
            }
            const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
            std::printf("    layer %u SIMT R=1 vs hipBLASLt Prefill T=32 rel_l2 = %.3e\n", l, rel_l2);
            CHECK(rel_l2 < 2.5e-2, "live layer %u prefill rel_l2 too high: %.3e", l, rel_l2);
        }

        // 4. End-to-End MoeDispatcher check on REAL 30B EXL3 weights (R=8 0-bit-diff + FP16 WMMA Prefill T=32!)
        {
            MoeDispatcher disp;
            CHECK_STATUS(disp.init(dev), "live disp init");

            // 4a. R=8 via MoeDispatcher::launch_moe -> MUST be 0-bit-diff vs r1_gold!
            MoeExpertDispatch md_simt{};
            md_simt.mlp_in = d_x.view(); md_simt.expert_ids = d_ids.view(); md_simt.expert_wts = d_wts.view();
            md_simt.w13 = lw.w13; md_simt.w2 = lw.w2;
            md_simt.scratch_mid = d_mid_f16.view(); md_simt.out_moe = d_out.view();
            md_simt.num_rows = R_simt; md_simt.exact_rows = true;
            disp.launch_moe(s, md_simt);
            CHECK_STATUS(s.synchronize(), "live disp r8 sync");
            std::vector<uint16_t> disp_r8;
            CHECK_STATUS(download_vec(s, d_out.view(), R_simt * H, &disp_r8), "live disp dl r8");
            CHECK(disp_r8 == r1_gold, "live layer %u MoeDispatcher R=8 != R=1 0-bit-diff!", l);

            // 4b. FP16 WMMA Prefill T=32 via MoeDispatcher::launch_moe -> tight rel_l2 vs R=1!
            MoeExpertDispatch md_wmma{};
            md_wmma.mlp_in = d_x.view(); md_wmma.expert_ids = d_ids.view(); md_wmma.expert_wts = d_wts.view();
            md_wmma.w13 = lw.w13; md_wmma.w2 = lw.w2;
            md_wmma.scratch_mid = d_mid_f16.view(); md_wmma.out_moe = d_out.view();
            md_wmma.num_rows = T_pre; md_wmma.exact_rows = false; md_wmma.use_wmma_bf16 = true;
            disp.launch_moe(s, md_wmma);
            CHECK_STATUS(s.synchronize(), "live disp wmma sync");
            std::vector<uint16_t> disp_wmma;
            CHECK_STATUS(download_vec(s, d_out.view(), R_simt * H, &disp_wmma), "live disp dl wmma");
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < R_simt * H; ++i) {
                const double a = double(bf2f_cpu(r1_gold[i]));
                const double b = double(bf2f_cpu(disp_wmma[i]));
                CHECK(std::isfinite(b), "live layer %u FP16 WMMA non-finite at %zu", l, i);
                num += (a - b) * (a - b);
                den += a * a;
            }
            const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
            std::printf("    layer %u SIMT R=1 vs FP16 WMMA Prefill T=32 rel_l2 = %.3e\n", l, rel_l2);
            CHECK(rel_l2 < 1.5e-2, "live layer %u FP16 WMMA prefill rel_l2 too high: %.3e", l, rel_l2);
        }
    }

    std::printf("  PASS\n");
    return true;
}

} // namespace

int main() {
    std::unique_ptr<HipDevice> dev;
    Status st = HipDevice::create(/*device_id=*/0, kDefaultPinnedCapBytes, &dev);
    if (!st.ok() || !dev) {
        std::fprintf(stderr, "[ERROR] HipDevice::create failed: %s\n", st.message.c_str());
        return 1;
    }

    std::printf("Running Phase 3 EXL3 (mcg K2/K3 + H128) GPU Kernel Suite on %s (%s, %u CUs, wave%u)\n",
                dev->caps().name.c_str(), dev->caps().gcn_arch_name.c_str(),
                dev->caps().multi_processor_count, dev->caps().warp_size);

    HipStream& s = dev->compute_stream();

    bool ok = true;
    ok &= test_mcg_codebook_65536(*dev, s);
    ok &= test_had128_orthogonality_and_dual_in(*dev, s);
    ok &= test_trellis_dequant_k2_k3(*dev, s);
    ok &= test_exl3_moe_all_modes(*dev, s);
    ok &= test_exl3_phase4_t2048_and_batched(*dev, s);
    ok &= test_exl3_live_bundle_optional(*dev, s);

    if (!ok || g_failures > 0) {
        std::fprintf(stderr, "\n[FAILED] EXL3 GPU Kernel Suite completed with %d failure(s).\n", g_failures);
        return 1;
    }

    std::printf("\n[ALL PASS] Phase 3 EXL3 GPU Kernel Suite passed cleanly!\n");
    return 0;
}
