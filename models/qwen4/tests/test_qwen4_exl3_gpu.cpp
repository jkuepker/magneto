// models/qwen4/tests/test_qwen4_exl3_gpu.cpp — Phase 8A GPU unit & property tests for EXL3 `mul1` (`0x83DCD12Du`)
// kernels declared in `core/kernels/exl3_mul1_launchers.hpp`. CTest labels: `gpu;model;qwen4`.
//
// PURE C++20 host test (ZERO `<hip/hip_runtime.h>` leakage): all device interaction goes through the frozen
// `magneto` HAL (`HipDevice`, `PinnedPool`, `DeviceBuffer`, `HipStream`, `HipBlasLtContext`).
// Every kernel is checked against independent FP64 / IEEE-754 CPU reference implementations written here.
//
// Skips cleanly (exit 0) ONLY when no GPU device can be opened; otherwise returns non-zero on any failure.
//
// Coverage:
//   [8a-1] `mul1` (`0x83DCD12Du`) 16-bit decode across ALL 65,536 states (0-bit-diff FP16).
//   [8a-2] `H128` Sylvester Hadamard + `suh` + `svh` orthogonality, involution, BF16<->F16 RNE, & linear algebra.
//   [8a-3] `launch_exl3_gemv_mr` for `K_BITS in {4, 5, 8}` across `M in {1, 2, 4, 8, 16}` (BF16 & F32 out)
//          vs FP64 ref AND strict `rows_exact` 0-bit-diff (`M=1` == every row of `M=2..16`).
//   [8a-4] `launch_exl3_reconstruct_f16` + `launch_exl3_reconstruct_had_f16` + `HipBlasLtContext::gemm_f16_to_f32`
//          / `gemm_f16_to_f16` + `launch_exl3_f16_to_bf16` for `K_BITS in {4, 5, 8}`, `M in {17, 64, 192}` vs FP64 ref.
//   [8a-5] `launch_exl3_moe_simt_w13` + `launch_exl3_moe_simt_w2` (`rows_exact` 0-bit-diff, `M in {1..16}`) AND
//          `launch_exl3_moe_wmma_forward` (`K_BITS in {4, 5}`, `M in {16, 32, 64, 128}`) vs FP64 ref,
//          with distinct per-expert `suh` and `svh`.
//   [8b-1] Single-launch `launch_exl3_gemv_mr` + deterministic `SK` split-K (`exl3_gemv_splitk_ws_bytes`) across
//          `K_BITS in {4, 5, 8}`, `(K=2048, N in {512, 2048, 4096, 8192})`, non-pow2 `M in {1, 3, 5, 7, 15, 16}`
//          (BF16 & F32 out): FP64 ref + 0-bit-diff `rows_exact`.
//   [8b-2] Grouped SIMT MoE (`M in {1, 2, 7, 15, 16}`) `rows_exact`: heavy expert sharing (`cnt > 8` splitting into
//          `8 + ...` tiles) & sparse/mixed sharing (`1, 2, 3, 5, 9`), `(H=2048, I=256)` & `(H=1024, I=512)`,
//          `K_BITS in {4, 5}`: FP64 ref + 0-bit-diff `rows_exact`.
//   [8b-3] Fused `launch_exl3_gemm_bm16` (`K_BITS in {4, 5, 8}`, `(2048, 384)`, `M in {1, 8, 15, 16, 25, 32, 47, 64}`)
//          & `RECON_MODE = 1` (`launch_exl3_reconstruct_f16_fast` 0-bit-diff + `had128_bf16_to_f16` + `hipBLASLt` +
//          `had128_out_f32_inplace` / `had128_out_f16(..., false)`, `M in {17, 64, 192}`).
//   [8b-4] `launch_exl3_moe_wmma_forward` `kBM = 64` + `atomic_w2 in {false, true}` (`M in {16, 64, 192}`,
//          `K_BITS in {4, 5}`, `E = 16, topk = 4, H = 256, I = 384`) under SKEWED (`> 100` hot-expert pairs spanning
//          multiple `kBM = 64` tiles + partial tails) & UNIFORM routing.
//   [8b-5] Differential property test: `launch_exl3_gemm_bm16` vs `launch_exl3_gemv_mr` across `K_BITS in {4, 5, 8}`,
//          `(2048,2048)`, `(2048,8192)`, `(4096,2048)`, `M in {8, 14, 15, 16, 32}`, BF16 & F32 out,
//          on both normal Gaussian and high-dynamic-range (`1e-5..100`) activations + large scales (`<= 2.0`).
//   [12-5] EXL3-INT8 `mul24` (codebook 3) tile ELEMENT MAP (WMMA B-fragment layout: state (lane, j) ->
//          k = 8 * (lane >> 4) + j, n = lane & 15) pinned to the CPU reference for EVERY codebook-3 decode path:
//          plain / Hadamard / FP8 reconstructs, FP16 GEMV + GEMM, W4A8 dense (fused, pre-quantized, SIMT, `bm16`,
//          BM = 64 / 128), shared gate+up, and routed MoE (W4A8 SIMT / dedup / WMMA kBM 16 / 64 / 128, FP16 SIMT /
//          WMMA). The older `mul24` tests ([10b-1], [10b-2], [11-3], [12-2*]) are GPU-vs-GPU parity only; they share
//          the kernels' element map and stay valid unchanged (`decode_trellis_*_cpu` default to codebook 2).

#include "exl3_head_screen.hpp"
#include "exl3_mul1_launchers.hpp"
#include "exl3_w4a8_launchers.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace magneto;
using namespace magneto::kernels;

namespace {

int g_checks   = 0;
int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            ++g_failures;                                                                \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                                \
    } while (0)

#define CHECK_OK(expr)                                                                \
    do {                                                                              \
        ++g_checks;                                                                   \
        const ::magneto::Status _st = (expr);                                         \
        if (!_st.ok()) {                                                              \
            ++g_failures;                                                             \
            std::fprintf(stderr, "CHECK_OK FAILED %s:%d: %s -> %s\n",                 \
                         __FILE__, __LINE__, #expr, _st.message.c_str());             \
        }                                                                             \
    } while (0)

// ============================================================================
// GPU Harness (pure HAL, no <hip/...>)
// ============================================================================
struct Gpu {
    std::unique_ptr<HipDevice>  dev;
    std::unique_ptr<PinnedPool> pool;
    HipStream*                  st = nullptr;
    PinnedBuffer                stage;
};
Gpu gpu;

constexpr uint64_t kPinnedCap = 64ULL << 20;
constexpr uint64_t kChunk     = 16ULL << 20;

bool gpu_ok(const Status& s, const char* what) {
    ++g_checks;
    if (!s.ok()) {
        ++g_failures;
        std::fprintf(stderr, "GPU op failed: %s: %s\n", what, s.message.c_str());
        return false;
    }
    return true;
}

void sync() { CHECK_OK(gpu.st->synchronize()); }

DeviceBuffer dalloc(uint64_t bytes, bool zero = true) {
    DeviceBuffer b;
    if (bytes == 0) bytes = 256;
    if (!gpu_ok(gpu.dev->alloc_device(bytes, &b), "alloc_device")) return b;
    if (zero) gpu_ok(gpu.st->memset_async(b.view(), 0, bytes), "memset_async");
    return b;
}

void upload_bytes(const DeviceView& dst, const void* src, uint64_t bytes) {
    const auto* p = static_cast<const uint8_t*>(src);
    for (uint64_t off = 0; off < bytes;) {
        const uint64_t n  = std::min<uint64_t>(bytes - off, kChunk);
        const PinnedView pv = gpu.stage.view(0, n);
        std::memcpy(pv.host_ptr, p + off, n);
        if (!gpu_ok(gpu.st->upload_async(pv, dst.slice(off, n), n), "upload_async")) return;
        if (!gpu_ok(gpu.st->synchronize(), "synchronize(upload)")) return;
        off += n;
    }
}

void download_bytes(const DeviceView& src, void* dst, uint64_t bytes) {
    auto* p = static_cast<uint8_t*>(dst);
    for (uint64_t off = 0; off < bytes;) {
        const uint64_t n  = std::min<uint64_t>(bytes - off, kChunk);
        const PinnedView pv = gpu.stage.view(0, n);
        if (!gpu_ok(gpu.st->download_async(src.slice(off, n), pv, n), "download_async")) return;
        if (!gpu_ok(gpu.st->synchronize(), "synchronize(download)")) return;
        std::memcpy(p + off, pv.host_ptr, n);
        off += n;
    }
}

template <class T>
DeviceBuffer dup(const std::vector<T>& v) {
    DeviceBuffer b = dalloc(static_cast<uint64_t>(v.size()) * sizeof(T), false);
    if (b.valid() && !v.empty()) upload_bytes(b.view(), v.data(), static_cast<uint64_t>(v.size()) * sizeof(T));
    return b;
}

template <class T>
std::vector<T> dl(const DeviceView& v, size_t n) {
    std::vector<T> out(n);
    if (n != 0) download_bytes(v, out.data(), static_cast<uint64_t>(n) * sizeof(T));
    return out;
}

void check_bits(const char* name, const void* a, const void* b, size_t bytes) {
    ++g_checks;
    if (std::memcmp(a, b, bytes) != 0) {
        ++g_failures;
        std::fprintf(stderr, "FAIL [%s]: bitwise mismatch over %zu bytes\n", name, bytes);
    } else {
        std::printf("  ok   %-56s bit-identical (%zu bytes)\n", name, bytes);
    }
}

// ============================================================================
// Portable IEEE-754 Numerics, PRNG, `mul1` Codebook, H128 & Trellis References
// ============================================================================
inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}
inline float bits_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f2b(float f) noexcept {
    uint32_t u = f32_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
inline float b2f(uint16_t b) noexcept {
    return bits_f32(static_cast<uint32_t>(b) << 16);
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) return bits_f32(s);
        const float v = std::ldexp(static_cast<float>(m), -24);
        return s ? -v : v;
    }
    if (e == 31u) {
        if (m == 0u) return bits_f32(s | 0x7F800000u);
        return bits_f32(s | 0x7FC00000u | (m << 13));
    }
    return bits_f32(s | ((e + 112u) << 23) | (m << 13));
}

inline double fp16_to_f64(uint16_t h) noexcept {
    const int sign = (h >> 15) & 1;
    const int e    = (h >> 10) & 31;
    const int m    = h & 1023;
    if (e == 0) {
        if (m == 0) return sign ? -0.0 : 0.0;
        const double v = std::ldexp(static_cast<double>(m), -24);
        return sign ? -v : v;
    }
    if (e == 31) {
        if (m == 0) return sign ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double v = std::ldexp(1.0 + static_cast<double>(m) / 1024.0, e - 15);
    return sign ? -v : v;
}

inline uint16_t f32_to_fp16_rne(float f) noexcept {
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
        const uint32_t sig      = 0x800000u | mant;
        const uint32_t sh       = static_cast<uint32_t>(14 - e16);
        const uint32_t half_ulp = 1u << (sh - 1u);
        const uint32_t rem      = sig & ((1u << sh) - 1u);
        uint32_t       q        = sig >> sh;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u))) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t       q   = (static_cast<uint32_t>(e16) << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) ++q;
    return static_cast<uint16_t>(sign | q);
}

inline uint16_t f64_to_fp16_rne(double d) noexcept {
    if (std::isnan(d)) return 0x7E00u;
    const uint16_t sign = std::signbit(d) ? 0x8000u : 0x0000u;
    const double   ad   = std::fabs(d);
    if (ad == 0.0) return sign;
    if (std::isinf(ad)) return static_cast<uint16_t>(sign | 0x7C00u);
    int          e2 = 0;
    const double m  = std::frexp(ad, &e2); // ad = m * 2^e2, m in [0.5, 1)
    const int    unbiased = e2 - 1;        // ad in [2^unbiased, 2^(unbiased+1))
    const int    e16      = unbiased + 15;
    if (e16 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e16 <= 0) {
        // Subnormal / underflow: value = sig * 2^-24, sig in [0, 1024]
        const double scaled = std::ldexp(ad, 24);
        if (scaled >= 1024.0) return static_cast<uint16_t>(sign | 0x0400u);
        const double   fl  = std::floor(scaled);
        const double   rem = scaled - fl;
        uint32_t       q   = static_cast<uint32_t>(fl);
        if (rem > 0.5 || (rem == 0.5 && (q & 1u))) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    const double   scaled = std::ldexp(m, 11); // in [1024, 2048)
    const double   fl     = std::floor(scaled);
    const double   rem    = scaled - fl;
    uint32_t       q      = static_cast<uint32_t>(fl) - 1024u;
    if (rem > 0.5 || (rem == 0.5 && (q & 1u))) ++q;
    uint32_t res_exp = static_cast<uint32_t>(e16);
    if (q == 1024u) {
        q = 0u;
        ++res_exp;
        if (res_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (res_exp << 10) | q);
}

inline uint16_t f16_to_bf16_rne_ref(uint16_t h) noexcept {
    return f2b(fp16_to_f32(h));
}

// Exact ExLlamaV3 `mul1` (`0x83DCD12Du`) scalar FP16 decode reference.
inline uint16_t exl3_decode_mul1_f16_cpu(uint16_t w16) noexcept {
    const uint32_t p        = static_cast<uint32_t>(w16) * 0x83DCD12Du;
    const uint32_t byte_sum = (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + (p >> 24);
    const double   a        = fp16_to_f64(static_cast<uint16_t>(0x6400u + byte_sum));
    const double   b        = fp16_to_f64(0x1eeeu);
    const double   c        = fp16_to_f64(0xc931u);
    return f64_to_fp16_rne(std::fma(a, b, c));
}

// Sylvester 128-point Walsh-Hadamard transform (scaled by 1/sqrt(128)) in FP64.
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

// Exact EXL3-INT8 `mul24` (`0x00DCD12Du`, codebook 3) scalar decode reference:
//   q_i8 = ((byte_sum(w16 * 0x00DCD12D) + 3) >> 2) - 128 in [-128, 127],  W = 0.027069091796875 * q_i8 (887 / 2^15,
//   exact in FP32 and FP64); the FP16 device fallback stores RNE(FP32(W)).
inline int32_t exl3_decode_mul24_q_cpu(uint16_t w16) noexcept {
    const uint32_t p        = static_cast<uint32_t>(w16) * 0x00DCD12Du;
    const uint32_t byte_sum = (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + (p >> 24);
    return static_cast<int32_t>(((byte_sum + 3u) >> 2) & 0xFFu) - 128;
}

inline uint16_t exl3_decode_mul24_f16_cpu(uint16_t w16) noexcept {
    return f32_to_fp16_rne(0.027069091796875f * static_cast<float>(exl3_decode_mul24_q_cpu(w16)));
}

// Independent circular bit-stream reader for an ExLlamaV3 [16, 16] trellis tile (`8 * k_bits` uint32_t words).
// Matches `exl3_mul1_simt.hip` / `moe_exl3.hip` circular MSB-first bit extraction:
//   b_end = (lane * 8 + j + 257) * k_bits, b_start = (b_end - 16) mod (256 * k_bits)
//   MSB-first within uint32_t words: bit p is `(tile[p >> 5] >> (31 - (p & 31))) & 1`.
// The bit stream / state windows are identical for both codebooks; the tile ELEMENT MAP is not:
//   codebook 2 (`mul1`):  state (lane, j) -> k = (lane & 3) * 2 + {0, 1, 8, 9}[j & 3], n = (lane >> 2) + 8 * (j >> 2)
//   codebook 3 (`mul24`): state (lane, j) -> k = 8 * (lane >> 4) + j,                  n = lane & 15
//                         (WMMA B-fragment map of `kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8`).
// `out_q_kn` (optional, codebook 3 only): the signed `q_i8` grid values.
void decode_trellis_tile_cpu(const uint32_t* tile, uint32_t k_bits, uint16_t out_f16_kn[16][16],
                             uint8_t codebook = kExl3CodebookMul1, int8_t (*out_q_kn)[16] = nullptr) {
    if (codebook == kExl3CodebookMul24) {
        const uint32_t nbits = 256u * k_bits;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t b_end   = (lane * 8u + j + 257u) * k_bits;
                const uint32_t b_start = (b_end - 16u) % nbits;
                uint32_t       w16     = 0u;
                for (uint32_t b = 0u; b < 16u; ++b) {
                    const uint32_t p = (b_start + b) % nbits;
                    w16 = (w16 << 1) | ((tile[p >> 5] >> (31u - (p & 31u))) & 1u);
                }
                const uint32_t k = 8u * (lane >> 4) + j;
                const uint32_t n = lane & 15u;
                out_f16_kn[k][n] = exl3_decode_mul24_f16_cpu(static_cast<uint16_t>(w16));
                if (out_q_kn) out_q_kn[k][n] = static_cast<int8_t>(exl3_decode_mul24_q_cpu(static_cast<uint16_t>(w16)));
            }
        }
        return;
    }
    (void)out_q_kn;
    const uint32_t total_bits = 256u * k_bits;
    auto read_u16 = [&](uint32_t bit_pos) -> uint16_t {
        uint32_t val = 0u;
        for (uint32_t b = 0u; b < 16u; ++b) {
            const uint32_t p    = (bit_pos + b) % total_bits;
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

        uint16_t w[8];
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t b_end   = (lane * 8u + j + 257u) * k_bits;
            const uint32_t b_start = (b_end - 16u) % total_bits;
            w[j] = exl3_decode_mul1_f16_cpu(read_u16(b_start));
        }
        out_f16_kn[r0][c0] = w[0];
        out_f16_kn[r1][c0] = w[1];
        out_f16_kn[r2][c0] = w[2];
        out_f16_kn[r3][c0] = w[3];
        out_f16_kn[r0][c1] = w[4];
        out_f16_kn[r1][c1] = w[5];
        out_f16_kn[r2][c1] = w[6];
        out_f16_kn[r3][c1] = w[7];
    }
}

// Decodes trellis `[K/16, N/16, 16 * k_bits]` int16_t -> row-major `[K, N]` FP16 bits & FP64 values.
// `codebook` selects BOTH the state decode and the tile element map (2 = `mul1` default, 3 = EXL3-INT8 `mul24`). For
// codebook 3 the FP64 values are the exact trellis weights `0.027069091796875 * q_i8` (what the INT8 paths consume),
// not the FP16-rounded fallback values.
void decode_trellis_matrix_cpu(const std::vector<int16_t>& trellis, uint32_t K, uint32_t N, uint32_t k_bits,
                               std::vector<uint16_t>* out_f16_kn, std::vector<double>* out_f64_kn,
                               uint8_t codebook = kExl3CodebookMul1) {
    const uint32_t kt = K / 16u;
    const uint32_t nt = N / 16u;
    const uint32_t i16_per_tile = 16u * k_bits;
    if (out_f16_kn) out_f16_kn->assign(static_cast<size_t>(K) * N, 0u);
    if (out_f64_kn) out_f64_kn->assign(static_cast<size_t>(K) * N, 0.0);

    for (uint32_t ki = 0u; ki < kt; ++ki) {
        for (uint32_t ni = 0u; ni < nt; ++ni) {
            const uint64_t off_i16 = (static_cast<uint64_t>(ki) * nt + ni) * i16_per_tile;
            const auto*    tile_u32 = reinterpret_cast<const uint32_t*>(trellis.data() + off_i16);
            uint16_t       tile_f16[16][16];
            int8_t         tile_q[16][16] = {};
            decode_trellis_tile_cpu(tile_u32, k_bits, tile_f16, codebook, tile_q);
            for (uint32_t r = 0u; r < 16u; ++r) {
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint32_t k   = ki * 16u + r;
                    const uint32_t n   = ni * 16u + c;
                    const size_t   idx = static_cast<size_t>(k) * N + n;
                    if (out_f16_kn) (*out_f16_kn)[idx] = tile_f16[r][c];
                    if (out_f64_kn) {
                        (*out_f64_kn)[idx] = (codebook == kExl3CodebookMul24)
                                                 ? 0.027069091796875 * static_cast<double>(tile_q[r][c])
                                                 : fp16_to_f64(tile_f16[r][c]);
                    }
                }
            }
        }
    }
}

// Computes exact FP64 W_eff[K, N] = diag(suh[K]) * H128_K * W_trellis[K, N] * H128_N * diag(svh[N]).
std::vector<double> compute_w_eff_cpu(const std::vector<double>& w_trellis_kn,
                                      const uint16_t* suh_f16, const uint16_t* svh_f16,
                                      uint32_t K, uint32_t N) {
    std::vector<double> tmp(static_cast<size_t>(K) * N, 0.0);
    // 1. Left-multiply columns by H128_K and scale rows by suh[K]
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t kb = 0u; kb < K; kb += 128u) {
            double in_d[128], out_d[128];
            for (uint32_t j = 0u; j < 128u; ++j) in_d[j] = w_trellis_kn[static_cast<size_t>(kb + j) * N + n];
            had128_cpu_d(in_d, out_d);
            for (uint32_t j = 0u; j < 128u; ++j) {
                const double s = fp16_to_f64(suh_f16[kb + j]);
                tmp[static_cast<size_t>(kb + j) * N + n] = out_d[j] * s;
            }
        }
    }
    // 2. Right-multiply rows by H128_N and scale cols by svh[N]
    std::vector<double> w_eff(static_cast<size_t>(K) * N, 0.0);
    for (uint32_t k = 0u; k < K; ++k) {
        for (uint32_t nb = 0u; nb < N; nb += 128u) {
            double out_d[128];
            had128_cpu_d(&tmp[static_cast<size_t>(k) * N + nb], out_d);
            for (uint32_t j = 0u; j < 128u; ++j) {
                const double s = fp16_to_f64(svh_f16[nb + j]);
                w_eff[static_cast<size_t>(k) * N + nb + j] = out_d[j] * s;
            }
        }
    }
    return w_eff;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 1ULL) {}
    uint64_t u64() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
    uint32_t u32() { return static_cast<uint32_t>(u64() >> 32); }
    double uni() { return static_cast<double>(u64() >> 11) * (1.0 / 9007199254740992.0); }
    double sym(double a) { return (uni() * 2.0 - 1.0) * a; }
    double gauss() {
        double u1 = uni();
        if (u1 < 1e-300) u1 = 1e-300;
        const double u2 = uni();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

std::vector<uint16_t> rand_bf16(Rng& r, size_t n, double scale) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f2b(static_cast<float>(r.gauss() * scale));
    return v;
}

std::vector<uint16_t> rand_f16_scales(Rng& r, size_t n, double lo = 0.03, double hi = 0.20) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const double mag = lo + (hi - lo) * r.uni();
        const double val = (r.u64() & 1u) ? mag : -mag;
        x = f32_to_fp16_rne(static_cast<float>(val));
    }
    return v;
}

std::vector<uint16_t> rand_f16_signs(Rng& r, size_t n) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f32_to_fp16_rne((r.u64() & 1u) ? 1.0f : -1.0f);
    return v;
}

std::vector<int16_t> rand_trellis(Rng& r, uint32_t K, uint32_t N, uint32_t k_bits) {
    const size_t n_i16 = static_cast<size_t>(K / 16u) * (N / 16u) * (16u * k_bits);
    std::vector<int16_t> v(n_i16);
    for (size_t i = 0; i < n_i16; ++i) v[i] = static_cast<int16_t>(r.u32() & 0xFFFFu);
    return v;
}

template <class A, class B>
double rel_l2(const A* a, const B* b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        num += (x - y) * (x - y);
        den += y * y;
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

double rel_l2_bf16(const std::vector<uint16_t>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(b2f(got[i]));
        const double r = ref[i];
        if (!std::isfinite(g)) return 1e9;
        num += (g - r) * (g - r);
        den += r * r;
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

double rel_l2_f32(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];
        if (!std::isfinite(g)) return 1e9;
        num += (g - r) * (g - r);
        den += r * r;
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

// ============================================================================
// [8a-1] Exhaustive 65,536-State `mul1` (`0x83DCD12Du`) Codebook Decode
// ============================================================================
void test_mul1_codebook_8a1() {
    std::printf("[8a-1] EXL3 mul1 (0x83DCD12Du) exhaustive 65,536-state decode...\n");
    DeviceBuffer d_out = dalloc(65536ULL * sizeof(uint16_t));
    launch_exl3_mul1_decode_verify(gpu.st->native_handle(), d_out.dev_ptr());
    sync();

    const std::vector<uint16_t> got = dl<uint16_t>(d_out.view(), 65536u);
    size_t bad = 0;
    for (uint32_t i = 0u; i < 65536u; ++i) {
        const uint16_t want = exl3_decode_mul1_f16_cpu(static_cast<uint16_t>(i));
        if (got[i] != want) {
            if (bad < 8) {
                std::fprintf(stderr, "  mul1[%u] mismatch: got 0x%04x (%g) want 0x%04x (%g)\n",
                             i, got[i], fp16_to_f64(got[i]), want, fp16_to_f64(want));
            }
            ++bad;
        }
    }
    CHECK(bad == 0);
    std::printf("  ok   mul1 65,536 states exact 0-bit-diff (bad=%zu)\n", bad);
}

// ============================================================================
// [8a-2] H128 Sylvester Hadamard + suh + svh Orthogonality & Exact Algebra
// ============================================================================
void test_had128_and_algebra_8a2() {
    std::printf("[8a-2] H128 Sylvester Hadamard + suh + svh orthogonality & exact linear algebra...\n");
    Rng r(8102);

    // 1. CPU FP64 H128 involution & orthogonality: <H128(u), H128(v)> == <u, v>, H128(H128(v)) == v
    {
        double u[128], v[128], hu[128], hv[128], v2[128];
        for (int i = 0; i < 128; ++i) {
            u[i] = r.sym(2.0);
            v[i] = r.sym(2.0);
        }
        had128_cpu_d(u, hu);
        had128_cpu_d(v, hv);
        had128_cpu_d(hv, v2);
        double dot_uv = 0.0, dot_h = 0.0, max_inv = 0.0;
        for (int i = 0; i < 128; ++i) {
            dot_uv += u[i] * v[i];
            dot_h += hu[i] * hv[i];
            max_inv = std::max(max_inv, std::fabs(v2[i] - v[i]));
        }
        CHECK(std::fabs(dot_uv - dot_h) < 1e-12);
        CHECK(max_inv < 1e-12);
        std::printf("  ok   CPU H128 orthogonality |dot_diff|=%.2e inv_err=%.2e\n",
                    std::fabs(dot_uv - dot_h), max_inv);
    }

    // 2. BF16 <-> F16 conversion kernels
    {
        const uint64_t n = 4096;
        auto h_bf = rand_bf16(r, n, 2.5);
        auto d_bf = dup(h_bf);
        auto d_f16 = dalloc(n * 2);
        auto d_bf2 = dalloc(n * 2);
        launch_exl3_bf16_to_f16(gpu.st->native_handle(), d_bf.dev_ptr(), d_f16.dev_ptr(), n);
        launch_exl3_f16_to_bf16(gpu.st->native_handle(), d_f16.dev_ptr(), d_bf2.dev_ptr(), n);
        sync();
        const auto g_f16 = dl<uint16_t>(d_f16.view(), n);
        const auto g_bf2 = dl<uint16_t>(d_bf2.view(), n);
        size_t bad1 = 0, bad2 = 0;
        for (size_t i = 0; i < n; ++i) {
            if (g_f16[i] != f32_to_fp16_rne(b2f(h_bf[i]))) ++bad1;
            if (g_bf2[i] != f16_to_bf16_rne_ref(g_f16[i])) ++bad2;
        }
        CHECK(bad1 == 0 && bad2 == 0);
        std::printf("  ok   launch_exl3_{bf16_to_f16,f16_to_bf16} RNE exact (bad=%zu/%zu)\n", bad1, bad2);
    }

    // 3. GPU `launch_exl3_had128_bf16_to_f16` & `launch_exl3_had128_out_f16` vs CPU FP64
    for (uint32_t rows : {1u, 4u, 17u, 64u}) {
        for (uint32_t dim : {128u, 256u, 2048u}) {
            const auto h_x   = rand_bf16(r, static_cast<size_t>(rows) * dim, 1.2);
            const auto h_suh = rand_f16_scales(r, dim, 0.25, 1.25);
            const auto h_svh = rand_f16_scales(r, dim, 0.25, 1.25);
            auto d_x   = dup(h_x);
            auto d_suh = dup(h_suh);
            auto d_svh = dup(h_svh);
            auto d_rot = dalloc(static_cast<uint64_t>(rows) * dim * 2);
            auto d_obf = dalloc(static_cast<uint64_t>(rows) * dim * 2);
            auto d_of32 = dalloc(static_cast<uint64_t>(rows) * dim * 4);

            launch_exl3_had128_bf16_to_f16(gpu.st->native_handle(), d_x.dev_ptr(), d_suh.dev_ptr(),
                                            d_rot.dev_ptr(), rows, dim);
            launch_exl3_had128_out_f16(gpu.st->native_handle(), d_rot.dev_ptr(), d_svh.dev_ptr(),
                                         d_obf.dev_ptr(), rows, dim, false);
            launch_exl3_had128_out_f16(gpu.st->native_handle(), d_rot.dev_ptr(), d_svh.dev_ptr(),
                                         d_of32.dev_ptr(), rows, dim, true);
            sync();

            const auto g_rot  = dl<uint16_t>(d_rot.view(), static_cast<size_t>(rows) * dim);
            const auto g_obf  = dl<uint16_t>(d_obf.view(), static_cast<size_t>(rows) * dim);
            const auto g_of32 = dl<float>(d_of32.view(), static_cast<size_t>(rows) * dim);

            std::vector<double> ref_rot(static_cast<size_t>(rows) * dim);
            std::vector<double> ref_out(static_cast<size_t>(rows) * dim);
            for (uint32_t row = 0; row < rows; ++row) {
                for (uint32_t b = 0; b < dim; b += 128u) {
                    double in_d[128], h1[128], h2[128];
                    for (uint32_t j = 0; j < 128u; ++j) {
                        in_d[j] = static_cast<double>(b2f(h_x[row * dim + b + j])) * fp16_to_f64(h_suh[b + j]);
                    }
                    had128_cpu_d(in_d, h1);
                    for (uint32_t j = 0; j < 128u; ++j) ref_rot[row * dim + b + j] = h1[j];
                    // Second H128 step in FP64 (also verify against rounded FP16 intermediate)
                    for (uint32_t j = 0; j < 128u; ++j) h1[j] = fp16_to_f64(g_rot[row * dim + b + j]);
                    had128_cpu_d(h1, h2);
                    for (uint32_t j = 0; j < 128u; ++j) ref_out[row * dim + b + j] = h2[j] * fp16_to_f64(h_svh[b + j]);
                }
            }
            std::vector<double> got_rot_d(g_rot.size());
            for (size_t i = 0; i < g_rot.size(); ++i) got_rot_d[i] = fp16_to_f64(g_rot[i]);
            const double rl_rot = rel_l2(got_rot_d.data(), ref_rot.data(), got_rot_d.size());
            const double rl_f32 = rel_l2_f32(g_of32, ref_out);
            const double rl_bf  = rel_l2_bf16(g_obf, ref_out);
            CHECK(rl_rot < 2e-3 && rl_f32 < 2e-3 && rl_bf < 8e-3);
        }
    }

    // 4. GPU orthogonality / involution: had128_out(had128_in(x * (+1))) * (+1) == x
    {
        const uint32_t rows = 8u, dim = 512u;
        const auto h_x    = rand_bf16(r, static_cast<size_t>(rows) * dim, 1.5);
        const std::vector<uint16_t> ones(dim, 0x3C00u);
        auto d_x    = dup(h_x);
        auto d_ones = dup(ones);
        auto d_rot  = dalloc(static_cast<uint64_t>(rows) * dim * 2);
        auto d_back = dalloc(static_cast<uint64_t>(rows) * dim * 4);
        launch_exl3_had128_bf16_to_f16(gpu.st->native_handle(), d_x.dev_ptr(), d_ones.dev_ptr(),
                                        d_rot.dev_ptr(), rows, dim);
        launch_exl3_had128_out_f16(gpu.st->native_handle(), d_rot.dev_ptr(), d_ones.dev_ptr(),
                                     d_back.dev_ptr(), rows, dim, true);
        sync();
        const auto g_back = dl<float>(d_back.view(), static_cast<size_t>(rows) * dim);
        std::vector<double> x_d(static_cast<size_t>(rows) * dim);
        for (size_t i = 0; i < x_d.size(); ++i) x_d[i] = static_cast<double>(b2f(h_x[i]));
        const double rl_inv = rel_l2_f32(g_back, x_d);
        CHECK(rl_inv < 1e-3);
        std::printf("  ok   GPU H128 involution rel_l2=%.3e\n", rl_inv);
    }

    // 5. Exact linear algebra identity:
    //    (H128_K(x * suh) @ W_trellis) -> H128_N(.) * svh == x @ (diag(suh) * H128_K * W_trellis * H128_N * diag(svh))
    {
        const uint32_t K = 256u, N = 256u;
        const auto tr  = rand_trellis(r, K, N, 4u);
        const auto suh = rand_f16_scales(r, K, 0.25, 1.5);
        const auto svh = rand_f16_scales(r, N, 0.05, 0.25);
        const auto x   = rand_bf16(r, K, 1.0);

        std::vector<double> w_tr;
        decode_trellis_matrix_cpu(tr, K, N, 4u, nullptr, &w_tr);
        const std::vector<double> w_eff = compute_w_eff_cpu(w_tr, suh.data(), svh.data(), K, N);

        std::vector<double> y_mat(N, 0.0);
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(b2f(x[k])) * w_eff[static_cast<size_t>(k) * N + n];
            y_mat[n] = acc;
        }

        std::vector<double> x_rot(K, 0.0);
        for (uint32_t kb = 0; kb < K; kb += 128u) {
            double in_d[128], out_d[128];
            for (uint32_t j = 0; j < 128u; ++j) in_d[j] = static_cast<double>(b2f(x[kb + j])) * fp16_to_f64(suh[kb + j]);
            had128_cpu_d(in_d, out_d);
            for (uint32_t j = 0; j < 128u; ++j) x_rot[kb + j] = out_d[j];
        }
        std::vector<double> z(N, 0.0);
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += x_rot[k] * w_tr[static_cast<size_t>(k) * N + n];
            z[n] = acc;
        }
        std::vector<double> y_factored(N, 0.0);
        double max_diff = 0.0;
        for (uint32_t nb = 0; nb < N; nb += 128u) {
            double out_d[128];
            had128_cpu_d(&z[nb], out_d);
            for (uint32_t j = 0; j < 128u; ++j) {
                y_factored[nb + j] = out_d[j] * fp16_to_f64(svh[nb + j]);
                max_diff = std::max(max_diff, std::fabs(y_factored[nb + j] - y_mat[nb + j]));
            }
        }
        CHECK(max_diff < 1e-11);
        std::printf("  ok   W_eff factored linear algebra identity max_diff=%.2e\n", max_diff);
    }
}

// ============================================================================
// [8a-3] `launch_exl3_gemv_mr`: K_BITS in {4,5,8}, M in {1,2,4,8,16}, rows_exact
// ============================================================================
void test_gemv_mr_8a3() {
    std::printf("[8a-3] EXL3 GEMV MR (K_BITS in {4,5,8}, M in {1,2,4,8,16}, BF16/F32, strict rows_exact)...\n");
    Rng r(8103);

    struct Shape { uint32_t K, N; };
    const std::vector<Shape> shapes = {{256u, 256u}, {512u, 384u}, {2048u, 256u}};
    const uint32_t M_max = 16u;

    for (uint32_t k_bits : {4u, 5u, 8u}) {
        for (size_t si = 0; si < shapes.size(); ++si) {
            if (si == 2 && k_bits != 4u) continue; // large-K check on K4
            const uint32_t K = shapes[si].K;
            const uint32_t N = shapes[si].N;

            const auto tr  = rand_trellis(r, K, N, k_bits);
            const auto suh = rand_f16_signs(r, K);
            const auto svh = rand_f16_scales(r, N, 0.04, 0.16);
            const auto x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.75);

            std::vector<double> w_tr;
            decode_trellis_matrix_cpu(tr, K, N, k_bits, nullptr, &w_tr);
            const std::vector<double> w_eff = compute_w_eff_cpu(w_tr, suh.data(), svh.data(), K, N);

            std::vector<double> y_ref(static_cast<size_t>(M_max) * N, 0.0);
            for (uint32_t m = 0; m < M_max; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += static_cast<double>(b2f(x[static_cast<size_t>(m) * K + k])) *
                               w_eff[static_cast<size_t>(k) * N + n];
                    }
                    y_ref[static_cast<size_t>(m) * N + n] = acc;
                }
            }

            DeviceBuffer d_tr  = dup(tr);
            DeviceBuffer d_suh = dup(suh);
            DeviceBuffer d_svh = dup(svh);
            DeviceBuffer d_x   = dup(x);
            DeviceBuffer d_scr = dalloc(static_cast<uint64_t>(M_max) * K * 2);
            DeviceBuffer d_y1  = dalloc(static_cast<uint64_t>(N) * 4);
            DeviceBuffer d_ym  = dalloc(static_cast<uint64_t>(M_max) * N * 4);

            Exl3LinearView wv{};
            wv.trellis_i16 = d_tr.dev_ptr();
            wv.suh_f16     = d_suh.dev_ptr();
            wv.svh_f16     = d_svh.dev_ptr();
            wv.K           = K;
            wv.N           = N;
            wv.k_bits      = k_bits;

            for (bool f32_out : {false, true}) {
                const size_t elem_bytes = f32_out ? 4u : 2u;
                std::vector<uint8_t> r1_gold(static_cast<size_t>(M_max) * N * elem_bytes);
                for (uint32_t row = 0; row < M_max; ++row) {
                    const DeviceView xr = d_x.view(static_cast<uint64_t>(row) * K * 2, static_cast<uint64_t>(K) * 2);
                    launch_exl3_gemv_mr(gpu.st->native_handle(), xr.dev_ptr, wv, d_y1.dev_ptr(), 1u, f32_out,
                                        d_scr.dev_ptr());
                    sync();
                    const auto g1 = dl<uint8_t>(d_y1.view(), static_cast<size_t>(N) * elem_bytes);
                    std::memcpy(r1_gold.data() + static_cast<size_t>(row) * N * elem_bytes, g1.data(),
                                static_cast<size_t>(N) * elem_bytes);
                }

                for (uint32_t M : {1u, 2u, 4u, 8u, 16u}) {
                    launch_exl3_gemv_mr(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ym.dev_ptr(), M, f32_out,
                                        d_scr.dev_ptr());
                    sync();

                    const std::vector<double> ref_slice(y_ref.begin(), y_ref.begin() + static_cast<std::ptrdiff_t>(M * N));
                    if (f32_out) {
                        const auto gm = dl<float>(d_ym.view(), static_cast<size_t>(M) * N);
                        const double rl = rel_l2_f32(gm, ref_slice);
                        CHECK(rl < 8e-3);
                        check_bits(("gemv_mr K" + std::to_string(k_bits) + " " + std::to_string(K) + "x" +
                                    std::to_string(N) + " F32 M=" + std::to_string(M) + " rows_exact")
                                       .c_str(),
                                   gm.data(), r1_gold.data(), static_cast<size_t>(M) * N * 4u);
                    } else {
                        const auto gm = dl<uint16_t>(d_ym.view(), static_cast<size_t>(M) * N);
                        const double rl = rel_l2_bf16(gm, ref_slice);
                        CHECK(rl < 1.2e-2);
                        check_bits(("gemv_mr K" + std::to_string(k_bits) + " " + std::to_string(K) + "x" +
                                    std::to_string(N) + " BF16 M=" + std::to_string(M) + " rows_exact")
                                       .c_str(),
                                   gm.data(), r1_gold.data(), static_cast<size_t>(M) * N * 2u);
                    }
                }
            }
        }
    }
}

// ============================================================================
// [8a-4] Reconstruct + Hadamard + hipBLASLt `gemm_f16_to_{f32,f16}`
// ============================================================================
void test_reconstruct_and_blaslt_8a4() {
    std::printf("[8a-4] EXL3 reconstruct_f16 / reconstruct_had_f16 + hipBLASLt (K_BITS in {4,5,8}, M in {17,64,192})...\n");
    Rng r(8104);
    HipBlasLtContext& blt = gpu.dev->blaslt();

    for (uint32_t k_bits : {4u, 5u, 8u}) {
        const uint32_t K = 256u, N = 384u; // N = 3 * 128 exercises multi-block & N-slice chunking
        const auto tr  = rand_trellis(r, K, N, k_bits);
        const auto suh = rand_f16_scales(r, K, 0.5, 1.5);
        const auto svh = rand_f16_scales(r, N, 0.04, 0.16);

        std::vector<uint16_t> w_tr_f16;
        std::vector<double>   w_tr_d;
        decode_trellis_matrix_cpu(tr, K, N, k_bits, &w_tr_f16, &w_tr_d);
        const std::vector<double> w_eff = compute_w_eff_cpu(w_tr_d, suh.data(), svh.data(), K, N);

        DeviceBuffer d_tr  = dup(tr);
        DeviceBuffer d_suh = dup(suh);
        DeviceBuffer d_svh = dup(svh);
        Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, k_bits};

        // 1. Raw trellis reconstruct (full & N-slice) -> 0-bit-diff vs CPU trellis decode
        {
            DeviceBuffer d_wraw = dalloc(static_cast<uint64_t>(K) * N * 2);
            launch_exl3_reconstruct_f16(gpu.st->native_handle(), wv, d_wraw.dev_ptr(), 0u, N);
            sync();
            const auto g_raw = dl<uint16_t>(d_wraw.view(), static_cast<size_t>(K) * N);
            check_bits(("reconstruct_f16 K" + std::to_string(k_bits) + " full").c_str(),
                       g_raw.data(), w_tr_f16.data(), static_cast<size_t>(K) * N * 2u);

            const uint32_t n0 = 128u, cn = 256u;
            DeviceBuffer d_wslice = dalloc(static_cast<uint64_t>(K) * cn * 2);
            launch_exl3_reconstruct_f16(gpu.st->native_handle(), wv, d_wslice.dev_ptr(), n0, cn);
            sync();
            const auto g_sl = dl<uint16_t>(d_wslice.view(), static_cast<size_t>(K) * cn);
            size_t bad = 0;
            for (uint32_t k = 0; k < K; ++k) {
                for (uint32_t n = 0; n < cn; ++n) {
                    if (g_sl[static_cast<size_t>(k) * cn + n] != w_tr_f16[static_cast<size_t>(k) * N + n0 + n]) ++bad;
                }
            }
            CHECK(bad == 0);
        }

        // 2. Hadamard-fused reconstruct_had_f16 (full & N-slice) vs FP64 W_eff
        DeviceBuffer d_weff_f16 = dalloc(static_cast<uint64_t>(K) * N * 2);
        {
            launch_exl3_reconstruct_had_f16(gpu.st->native_handle(), wv, d_weff_f16.dev_ptr(), 0u, N);
            sync();
            const auto g_weff = dl<uint16_t>(d_weff_f16.view(), static_cast<size_t>(K) * N);
            std::vector<double> g_weff_d(g_weff.size());
            for (size_t i = 0; i < g_weff.size(); ++i) g_weff_d[i] = fp16_to_f64(g_weff[i]);
            const double rl = rel_l2(g_weff_d.data(), w_eff.data(), w_eff.size());
            CHECK(rl < 2.5e-3);
            std::printf("  ok   reconstruct_had_f16 K%u full rel_l2=%.3e\n", k_bits, rl);

            const uint32_t n0 = 128u, cn = 256u;
            DeviceBuffer d_wslice = dalloc(static_cast<uint64_t>(K) * cn * 2);
            launch_exl3_reconstruct_had_f16(gpu.st->native_handle(), wv, d_wslice.dev_ptr(), n0, cn);
            sync();
            const auto g_sl = dl<uint16_t>(d_wslice.view(), static_cast<size_t>(K) * cn);
            size_t diff_slice = 0;
            for (uint32_t k = 0; k < K; ++k) {
                for (uint32_t n = 0; n < cn; ++n) {
                    if (g_sl[static_cast<size_t>(k) * cn + n] != g_weff[static_cast<size_t>(k) * N + n0 + n]) ++diff_slice;
                }
            }
            CHECK(diff_slice == 0);
        }

        // 3. HipBlasLt gemm_f16_to_f32 & gemm_f16_to_f16 (+ f16_to_bf16) for M in {17, 64, 192}
        for (uint32_t M : {17u, 64u, 192u}) {
            const auto x_bf = rand_bf16(r, static_cast<size_t>(M) * K, 0.75);
            std::vector<double> y_ref(static_cast<size_t>(M) * N, 0.0);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += static_cast<double>(b2f(x_bf[static_cast<size_t>(m) * K + k])) *
                               w_eff[static_cast<size_t>(k) * N + n];
                    }
                    y_ref[static_cast<size_t>(m) * N + n] = acc;
                }
            }

            DeviceBuffer d_xbf   = dup(x_bf);
            DeviceBuffer d_xf16  = dalloc(static_cast<uint64_t>(M) * K * 2);
            DeviceBuffer d_yf32  = dalloc(static_cast<uint64_t>(M) * N * 4);
            DeviceBuffer d_yf16  = dalloc(static_cast<uint64_t>(M) * N * 2);
            DeviceBuffer d_ybf   = dalloc(static_cast<uint64_t>(M) * N * 2);
            DeviceBuffer d_ychk  = dalloc(static_cast<uint64_t>(M) * N * 4);
            DeviceBuffer d_ychk16 = dalloc(static_cast<uint64_t>(M) * N * 2);
            DeviceBuffer d_ychkbf = dalloc(static_cast<uint64_t>(M) * N * 2);
            DeviceBuffer d_wchk  = dalloc(static_cast<uint64_t>(K) * 256u * 2);

            launch_exl3_bf16_to_f16(gpu.st->native_handle(), d_xbf.dev_ptr(), d_xf16.dev_ptr(),
                                     static_cast<uint64_t>(M) * K);
            CHECK_OK(blt.gemm_f16_to_f32(*gpu.st, d_xf16.view(), d_weff_f16.view(), d_yf32.view(),
                                         M, N, K, false, false));
            CHECK_OK(blt.gemm_f16_to_f16(*gpu.st, d_xf16.view(), d_weff_f16.view(), d_yf16.view(),
                                         M, N, K, false, false));
            launch_exl3_f16_to_bf16(gpu.st->native_handle(), d_yf16.dev_ptr(), d_ybf.dev_ptr(),
                                     static_cast<uint64_t>(M) * N);

            // N-chunked paths with `ldc_elems = N` for BOTH gemm_f16_to_f32 and gemm_f16_to_f16 (BF16 prefill)
            for (uint32_t n0 = 0; n0 < N;) {
                const uint32_t cn = std::min<uint32_t>(256u, N - n0);
                launch_exl3_reconstruct_had_f16(gpu.st->native_handle(), wv, d_wchk.dev_ptr(), n0, cn);
                CHECK_OK(blt.gemm_f16_to_f32(*gpu.st, d_xf16.view(),
                                             d_wchk.view(0, static_cast<uint64_t>(K) * cn * 2),
                                             d_ychk.view(static_cast<uint64_t>(n0) * 4,
                                                         static_cast<uint64_t>(M) * N * 4 - static_cast<uint64_t>(n0) * 4),
                                             M, cn, K, false, false, 1.0f, 0.0f, N));
                CHECK_OK(blt.gemm_f16_to_f16(*gpu.st, d_xf16.view(),
                                             d_wchk.view(0, static_cast<uint64_t>(K) * cn * 2),
                                             d_ychk16.view(static_cast<uint64_t>(n0) * 2,
                                                           static_cast<uint64_t>(M) * N * 2 - static_cast<uint64_t>(n0) * 2),
                                             M, cn, K, false, false, 1.0f, 0.0f, N));
                n0 += cn;
            }
            launch_exl3_f16_to_bf16(gpu.st->native_handle(), d_ychk16.dev_ptr(), d_ychkbf.dev_ptr(),
                                     static_cast<uint64_t>(M) * N);
            sync();

            const auto g_f32    = dl<float>(d_yf32.view(), static_cast<size_t>(M) * N);
            const auto g_bf     = dl<uint16_t>(d_ybf.view(), static_cast<size_t>(M) * N);
            const auto g_ychk   = dl<float>(d_ychk.view(), static_cast<size_t>(M) * N);
            const auto g_ychkbf = dl<uint16_t>(d_ychkbf.view(), static_cast<size_t>(M) * N);
            const double rl_f32   = rel_l2_f32(g_f32, y_ref);
            const double rl_bf    = rel_l2_bf16(g_bf, y_ref);
            const double rl_chk   = rel_l2_f32(g_ychk, y_ref);
            const double rl_chk16 = rel_l2_bf16(g_ychkbf, y_ref);
            CHECK(rl_f32 < 4e-3 && rl_bf < 8e-3 && rl_chk < 4e-3 && rl_chk16 < 8e-3);
            std::printf("  ok   reconstruct_had+blaslt K%u M=%-3u rel_l2(f32=%.2e, bf16=%.2e, chk32=%.2e, chk16=%.2e)\n",
                        k_bits, M, rl_f32, rl_bf, rl_chk, rl_chk16);
        }
    }
}

// ============================================================================
// [8a-5] MoE SIMT (`w13` + `w2`, `rows_exact`) & MoE WMMA (`K_BITS in {4,5}`)
// ============================================================================
inline double silu_d(double x) noexcept {
    return x / (1.0 + std::exp(-x));
}

std::vector<double> exl3_moe_ref_cpu(const std::vector<uint16_t>& x_bf16,
                                      const std::vector<int32_t>&  expert_ids,
                                      const std::vector<float>&    expert_wts,
                                      const std::vector<int16_t>&  gate_tr,
                                      const std::vector<uint16_t>& gate_suh,
                                      const std::vector<uint16_t>& gate_svh,
                                      const std::vector<int16_t>&  up_tr,
                                      const std::vector<uint16_t>& up_suh,
                                      const std::vector<uint16_t>& up_svh,
                                      const std::vector<int16_t>&  down_tr,
                                      const std::vector<uint16_t>& down_suh,
                                      const std::vector<uint16_t>& down_svh,
                                      uint32_t M, uint32_t E, uint32_t topk,
                                      uint32_t H, uint32_t I,
                                      uint32_t k_w13, uint32_t k_w2) {
    // Decode and materialize W_eff per expert (distinct per-expert suh & svh!).
    const size_t tr13_stride = static_cast<size_t>(H / 16u) * (I / 16u) * (16u * k_w13);
    const size_t tr2_stride  = static_cast<size_t>(I / 16u) * (H / 16u) * (16u * k_w2);
    std::vector<std::vector<double>> wg(E), wu(E), wdn(E);
    for (uint32_t e = 0; e < E; ++e) {
        std::vector<int16_t> tg(gate_tr.begin() + static_cast<std::ptrdiff_t>(e * tr13_stride),
                                gate_tr.begin() + static_cast<std::ptrdiff_t>((e + 1) * tr13_stride));
        std::vector<int16_t> tu(up_tr.begin() + static_cast<std::ptrdiff_t>(e * tr13_stride),
                                up_tr.begin() + static_cast<std::ptrdiff_t>((e + 1) * tr13_stride));
        std::vector<int16_t> td(down_tr.begin() + static_cast<std::ptrdiff_t>(e * tr2_stride),
                                down_tr.begin() + static_cast<std::ptrdiff_t>((e + 1) * tr2_stride));
        std::vector<double> wtg, wtu, wtd;
        decode_trellis_matrix_cpu(tg, H, I, k_w13, nullptr, &wtg);
        decode_trellis_matrix_cpu(tu, H, I, k_w13, nullptr, &wtu);
        decode_trellis_matrix_cpu(td, I, H, k_w2,  nullptr, &wtd);
        wg[e]  = compute_w_eff_cpu(wtg, &gate_suh[static_cast<size_t>(e) * H], &gate_svh[static_cast<size_t>(e) * I], H, I);
        wu[e]  = compute_w_eff_cpu(wtu, &up_suh[static_cast<size_t>(e) * H],   &up_svh[static_cast<size_t>(e) * I],   H, I);
        wdn[e] = compute_w_eff_cpu(wtd, &down_suh[static_cast<size_t>(e) * I], &down_svh[static_cast<size_t>(e) * H], I, H);
    }

    std::vector<double> out(static_cast<size_t>(M) * H, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<double> g(I), u(I), mid(I);
        for (uint32_t k = 0; k < topk; ++k) {
            const int32_t eid = expert_ids[static_cast<size_t>(m) * topk + k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= E) continue;
            const uint32_t e  = static_cast<uint32_t>(eid);
            const double   wt = static_cast<double>(expert_wts[static_cast<size_t>(m) * topk + k]);

            for (uint32_t i = 0; i < I; ++i) {
                double ag = 0.0, au = 0.0;
                for (uint32_t h = 0; h < H; ++h) {
                    const double xv = static_cast<double>(b2f(x_bf16[static_cast<size_t>(m) * H + h]));
                    ag += xv * wg[e][static_cast<size_t>(h) * I + i];
                    au += xv * wu[e][static_cast<size_t>(h) * I + i];
                }
                mid[i] = silu_d(ag) * au;
            }
            for (uint32_t h = 0; h < H; ++h) {
                double ad = 0.0;
                for (uint32_t i = 0; i < I; ++i) ad += mid[i] * wdn[e][static_cast<size_t>(i) * H + h];
                out[static_cast<size_t>(m) * H + h] += wt * ad;
            }
        }
    }
    return out;
}

void run_moe_suite(uint32_t k_w13, uint32_t k_w2, uint32_t E, uint32_t topk, uint32_t H, uint32_t I,
                   bool run_simt, bool run_wmma) {
    const uint32_t M_max = run_wmma ? 128u : 16u;
    Rng r(8105u + k_w13 * 100u + k_w2 * 10u + topk + I);

    const auto x_bf16 = rand_bf16(r, static_cast<size_t>(M_max) * H, 0.7);
    std::vector<int32_t> expert_ids(static_cast<size_t>(M_max) * topk);
    std::vector<float>   expert_wts(static_cast<size_t>(M_max) * topk);
    for (uint32_t m = 0; m < M_max; ++m) {
        std::vector<int32_t> perm(E);
        std::iota(perm.begin(), perm.end(), 0);
        for (uint32_t i = E - 1; i > 0; --i) std::swap(perm[i], perm[r.u32() % (i + 1)]);
        double sum_w = 0.0;
        for (uint32_t k = 0; k < topk; ++k) {
            expert_ids[static_cast<size_t>(m) * topk + k] = perm[k];
            const double w = 0.2 + 0.8 * r.uni();
            expert_wts[static_cast<size_t>(m) * topk + k] = static_cast<float>(w);
            sum_w += w;
        }
        for (uint32_t k = 0; k < topk; ++k) expert_wts[static_cast<size_t>(m) * topk + k] /= static_cast<float>(sum_w);
    }
    // Exercise invalid -1 slot & duplicate expert within a row in the first 16 rows
    expert_ids[2u * topk + 3u] = -1;
    expert_ids[5u * topk + 1u] = expert_ids[5u * topk + 0u];

    // Distinct per-expert suh & svh across ALL E experts (never identical across experts!)
    const size_t tr13_per_e = static_cast<size_t>(H / 16u) * (I / 16u) * (16u * k_w13);
    const size_t tr2_per_e  = static_cast<size_t>(I / 16u) * (H / 16u) * (16u * k_w2);
    std::vector<int16_t> gate_tr(E * tr13_per_e), up_tr(E * tr13_per_e), down_tr(E * tr2_per_e);
    for (auto& v : gate_tr) v = static_cast<int16_t>(r.u32() & 0xFFFFu);
    for (auto& v : up_tr)   v = static_cast<int16_t>(r.u32() & 0xFFFFu);
    for (auto& v : down_tr) v = static_cast<int16_t>(r.u32() & 0xFFFFu);

    const auto gate_suh = rand_f16_scales(r, static_cast<size_t>(E) * H, 0.5, 1.5);
    const auto gate_svh = rand_f16_scales(r, static_cast<size_t>(E) * I, 0.05, 0.18);
    const auto up_suh   = rand_f16_scales(r, static_cast<size_t>(E) * H, 0.5, 1.5);
    const auto up_svh   = rand_f16_scales(r, static_cast<size_t>(E) * I, 0.05, 0.18);
    const auto down_suh = rand_f16_scales(r, static_cast<size_t>(E) * I, 0.5, 1.5);
    const auto down_svh = rand_f16_scales(r, static_cast<size_t>(E) * H, 0.05, 0.18);

    const std::vector<double> y_ref = exl3_moe_ref_cpu(
        x_bf16, expert_ids, expert_wts,
        gate_tr, gate_suh, gate_svh,
        up_tr, up_suh, up_svh,
        down_tr, down_suh, down_svh,
        M_max, E, topk, H, I, k_w13, k_w2);

    DeviceBuffer d_x    = dup(x_bf16);
    DeviceBuffer d_ids  = dup(expert_ids);
    DeviceBuffer d_wts  = dup(expert_wts);
    DeviceBuffer d_gtr  = dup(gate_tr), d_gsuh = dup(gate_suh), d_gsvh = dup(gate_svh);
    DeviceBuffer d_utr  = dup(up_tr),   d_usuh = dup(up_suh),   d_usvh = dup(up_svh);
    DeviceBuffer d_dtr  = dup(down_tr), d_dsuh = dup(down_suh), d_dsvh = dup(down_svh);

    Exl3MoeGroupView gv{d_gtr.dev_ptr(), d_gsuh.dev_ptr(), d_gsvh.dev_ptr(), E, H, I, k_w13};
    Exl3MoeGroupView uv{d_utr.dev_ptr(), d_usuh.dev_ptr(), d_usvh.dev_ptr(), E, H, I, k_w13};
    Exl3MoeGroupView dv{d_dtr.dev_ptr(), d_dsuh.dev_ptr(), d_dsvh.dev_ptr(), E, I, H, k_w2};

    if (run_simt) {
        const uint64_t ws_bytes = exl3_moe_simt_ws_bytes(16u, topk, H, I);
        DeviceBuffer d_ws  = dalloc(ws_bytes);
        DeviceBuffer d_mid = dalloc(16ULL * topk * I * 2);
        DeviceBuffer d_y1  = dalloc(static_cast<uint64_t>(H) * 4);
        DeviceBuffer d_ym  = dalloc(16ULL * H * 4);

        for (bool f32_out : {false, true}) {
            const size_t elem_bytes = f32_out ? 4u : 2u;
            std::vector<uint8_t> r1_gold(16u * H * elem_bytes);
            for (uint32_t m = 0; m < 16u; ++m) {
                const DeviceView xm  = d_x.view(static_cast<uint64_t>(m) * H * 2, static_cast<uint64_t>(H) * 2);
                const DeviceView im  = d_ids.view(static_cast<uint64_t>(m) * topk * 4, static_cast<uint64_t>(topk) * 4);
                const DeviceView wm  = d_wts.view(static_cast<uint64_t>(m) * topk * 4, static_cast<uint64_t>(topk) * 4);
                launch_exl3_moe_simt_w13(gpu.st->native_handle(), xm.dev_ptr, im.dev_ptr, gv, uv,
                                         d_dsuh.dev_ptr(), d_mid.dev_ptr(), d_ws.dev_ptr(), 1u, topk);
                launch_exl3_moe_simt_w2(gpu.st->native_handle(), d_mid.dev_ptr(), im.dev_ptr, wm.dev_ptr, dv,
                                        d_y1.dev_ptr(), d_ws.dev_ptr(), 1u, topk, f32_out);
                sync();
                const auto g1 = dl<uint8_t>(d_y1.view(), static_cast<size_t>(H) * elem_bytes);
                std::memcpy(r1_gold.data() + static_cast<size_t>(m) * H * elem_bytes, g1.data(),
                            static_cast<size_t>(H) * elem_bytes);
            }

            for (uint32_t M : {1u, 2u, 4u, 8u, 16u}) {
                launch_exl3_moe_simt_w13(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), gv, uv,
                                         d_dsuh.dev_ptr(), d_mid.dev_ptr(), d_ws.dev_ptr(), M, topk);
                launch_exl3_moe_simt_w2(gpu.st->native_handle(), d_mid.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), dv,
                                        d_ym.dev_ptr(), d_ws.dev_ptr(), M, topk, f32_out);
                sync();
                const std::vector<double> ref_m(y_ref.begin(), y_ref.begin() + static_cast<std::ptrdiff_t>(M * H));
                if (f32_out) {
                    const auto gm = dl<float>(d_ym.view(), static_cast<size_t>(M) * H);
                    CHECK(rel_l2_f32(gm, ref_m) < 1e-2);
                    check_bits(("moe_simt K" + std::to_string(k_w13) + "/K" + std::to_string(k_w2) +
                                " F32 M=" + std::to_string(M) + " rows_exact")
                                   .c_str(),
                               gm.data(), r1_gold.data(), static_cast<size_t>(M) * H * 4u);
                } else {
                    const auto gm = dl<uint16_t>(d_ym.view(), static_cast<size_t>(M) * H);
                    CHECK(rel_l2_bf16(gm, ref_m) < 1.5e-2);
                    check_bits(("moe_simt K" + std::to_string(k_w13) + "/K" + std::to_string(k_w2) +
                                " BF16 M=" + std::to_string(M) + " rows_exact")
                                   .c_str(),
                               gm.data(), r1_gold.data(), static_cast<size_t>(M) * H * 2u);
                }
            }
        }
    }

    if (run_wmma) {
        const uint64_t ws_bytes = exl3_moe_wmma_ws_bytes(M_max, topk, E, H, I, H);
        DeviceBuffer d_ws = dalloc(ws_bytes);
        DeviceBuffer d_ym = dalloc(static_cast<uint64_t>(M_max) * H * 4);
        for (uint32_t M : {16u, 32u, 64u, 128u}) {
            for (bool f32_out : {false, true}) {
                launch_exl3_moe_wmma_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(),
                                             gv, uv, dv, d_ym.dev_ptr(), d_ws.dev_ptr(), M, topk, f32_out);
                sync();
                const std::vector<double> ref_m(y_ref.begin(), y_ref.begin() + static_cast<std::ptrdiff_t>(M * H));
                if (f32_out) {
                    const auto gm = dl<float>(d_ym.view(), static_cast<size_t>(M) * H);
                    const double rl = rel_l2_f32(gm, ref_m);
                    CHECK(rl < 1e-2);
                    std::printf("  ok   moe_wmma K%u/K%u F32  M=%-3u rel_l2=%.3e\n", k_w13, k_w2, M, rl);
                } else {
                    const auto gm = dl<uint16_t>(d_ym.view(), static_cast<size_t>(M) * H);
                    const double rl = rel_l2_bf16(gm, ref_m);
                    CHECK(rl < 1.5e-2);
                    std::printf("  ok   moe_wmma K%u/K%u BF16 M=%-3u rel_l2=%.3e\n", k_w13, k_w2, M, rl);
                }
            }
        }
    }
}

void test_moe_simt_and_wmma_8a5() {
    std::printf("[8a-5] EXL3 MoE SIMT (rows_exact) & WMMA (K_BITS in {4,5}, I!=H, per-expert suh/svh)...\n");
    run_moe_suite(4u, 4u, 16u, 8u, 256u, 384u, /*run_simt=*/true, /*run_wmma=*/true);
    run_moe_suite(5u, 5u, 16u, 8u, 256u, 128u, /*run_simt=*/true, /*run_wmma=*/true);
    run_moe_suite(4u, 5u, 8u,  4u, 384u, 256u, /*run_simt=*/true, /*run_wmma=*/true);
    run_moe_suite(5u, 4u, 8u,  4u, 256u, 384u, /*run_simt=*/true, /*run_wmma=*/true);
}

// ============================================================================
// Phase 8B Fast Exact FP64 Factored Reference Helpers
//   Uses symmetric H128 factorization `(H128_K(x * suh) @ W_trellis) -> H128_N(.) * svh`,
//   mathematically identical to `x @ W_eff` (verified `< 1e-11` in `[8a-2]`) while streaming
//   `W_trellis[k, n]` contiguously along `n` for large `(K=2048, N=8192)` / `E=32` shapes.
// ============================================================================
std::vector<double> exl3_linear_ref_factored_cpu(const std::vector<uint16_t>& x_bf16,
                                                 const std::vector<double>&   w_tr_kn,
                                                 const uint16_t*              suh_f16,
                                                 const uint16_t*              svh_f16,
                                                 uint32_t M, uint32_t K, uint32_t N) {
    std::vector<double> x_rot(static_cast<size_t>(M) * K, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t kb = 0; kb < K; kb += 128u) {
            double in_d[128], out_d[128];
            for (uint32_t j = 0; j < 128u; ++j) {
                in_d[j] = static_cast<double>(b2f(x_bf16[static_cast<size_t>(m) * K + kb + j])) *
                          fp16_to_f64(suh_f16[kb + j]);
            }
            had128_cpu_d(in_d, out_d);
            for (uint32_t j = 0; j < 128u; ++j) x_rot[static_cast<size_t>(m) * K + kb + j] = out_d[j];
        }
    }

    std::vector<double> z(static_cast<size_t>(M) * N, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        double*       zm = &z[static_cast<size_t>(m) * N];
        const double* xm = &x_rot[static_cast<size_t>(m) * K];
        for (uint32_t k = 0; k < K; ++k) {
            const double  xk = xm[k];
            const double* wk = &w_tr_kn[static_cast<size_t>(k) * N];
            for (uint32_t n = 0; n < N; ++n) zm[n] += xk * wk[n];
        }
    }

    std::vector<double> y(static_cast<size_t>(M) * N, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t nb = 0; nb < N; nb += 128u) {
            double out_d[128];
            had128_cpu_d(&z[static_cast<size_t>(m) * N + nb], out_d);
            for (uint32_t j = 0; j < 128u; ++j) {
                y[static_cast<size_t>(m) * N + nb + j] = out_d[j] * fp16_to_f64(svh_f16[nb + j]);
            }
        }
    }
    return y;
}

std::vector<double> exl3_moe_ref_factored_cpu(const std::vector<uint16_t>& x_bf16,
                                              const std::vector<int32_t>&  expert_ids,
                                              const std::vector<float>&    expert_wts,
                                              const std::vector<int16_t>&  gate_tr,
                                              const std::vector<uint16_t>& gate_suh,
                                              const std::vector<uint16_t>& gate_svh,
                                              const std::vector<int16_t>&  up_tr,
                                              const std::vector<uint16_t>& up_suh,
                                              const std::vector<uint16_t>& up_svh,
                                              const std::vector<int16_t>&  down_tr,
                                              const std::vector<uint16_t>& down_suh,
                                              const std::vector<uint16_t>& down_svh,
                                              uint32_t M, uint32_t E, uint32_t topk,
                                              uint32_t H, uint32_t I,
                                              uint32_t k_w13, uint32_t k_w2,
                                              uint8_t cb_w13 = kExl3CodebookMul1,
                                              uint8_t cb_w2 = kExl3CodebookMul1) {
    const size_t tr13_stride = static_cast<size_t>(H / 16u) * (I / 16u) * (16u * k_w13);
    const size_t tr2_stride  = static_cast<size_t>(I / 16u) * (H / 16u) * (16u * k_w2);

    std::vector<uint8_t> used(E, 0u);
    for (size_t idx = 0; idx < static_cast<size_t>(M) * topk; ++idx) {
        const int32_t eid = expert_ids[idx];
        if (eid >= 0 && static_cast<uint32_t>(eid) < E) used[static_cast<uint32_t>(eid)] = 1u;
    }

    std::vector<std::vector<double>> wtg(E), wtu(E), wtd(E);
    for (uint32_t e = 0; e < E; ++e) {
        if (!used[e]) continue;
        std::vector<int16_t> tg(gate_tr.begin() + static_cast<std::ptrdiff_t>(e * tr13_stride),
                                gate_tr.begin() + static_cast<std::ptrdiff_t>((e + 1) * tr13_stride));
        std::vector<int16_t> tu(up_tr.begin() + static_cast<std::ptrdiff_t>(e * tr13_stride),
                                up_tr.begin() + static_cast<std::ptrdiff_t>((e + 1) * tr13_stride));
        std::vector<int16_t> td(down_tr.begin() + static_cast<std::ptrdiff_t>(e * tr2_stride),
                                down_tr.begin() + static_cast<std::ptrdiff_t>((e + 1) * tr2_stride));
        decode_trellis_matrix_cpu(tg, H, I, k_w13, nullptr, &wtg[e], cb_w13);
        decode_trellis_matrix_cpu(tu, H, I, k_w13, nullptr, &wtu[e], cb_w13);
        decode_trellis_matrix_cpu(td, I, H, k_w2,  nullptr, &wtd[e], cb_w2);
    }

    auto had_in_vec = [](const double* x, const uint16_t* suh, uint32_t dim, std::vector<double>& out) {
        out.assign(dim, 0.0);
        for (uint32_t b = 0; b < dim; b += 128u) {
            double in_d[128], out_d[128];
            for (uint32_t j = 0; j < 128u; ++j) in_d[j] = x[b + j] * fp16_to_f64(suh[b + j]);
            had128_cpu_d(in_d, out_d);
            for (uint32_t j = 0; j < 128u; ++j) out[b + j] = out_d[j];
        }
    };
    auto had_out_vec = [](const std::vector<double>& z_in, const uint16_t* svh, uint32_t dim, std::vector<double>& out) {
        out.assign(dim, 0.0);
        for (uint32_t b = 0; b < dim; b += 128u) {
            double out_d[128];
            had128_cpu_d(&z_in[b], out_d);
            for (uint32_t j = 0; j < 128u; ++j) out[b + j] = out_d[j] * fp16_to_f64(svh[b + j]);
        }
    };

    std::vector<double> out(static_cast<size_t>(M) * H, 0.0);
    std::vector<double> xm_d(H), xrg, xru, zg(I), zu(I), ag, au, mid(I), mrd, zd(H), ad;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t h = 0; h < H; ++h) xm_d[h] = static_cast<double>(b2f(x_bf16[static_cast<size_t>(m) * H + h]));
        for (uint32_t k = 0; k < topk; ++k) {
            const int32_t eid = expert_ids[static_cast<size_t>(m) * topk + k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= E) continue;
            const uint32_t e  = static_cast<uint32_t>(eid);
            const double   wt = static_cast<double>(expert_wts[static_cast<size_t>(m) * topk + k]);

            had_in_vec(xm_d.data(), &gate_suh[static_cast<size_t>(e) * H], H, xrg);
            had_in_vec(xm_d.data(), &up_suh[static_cast<size_t>(e) * H],   H, xru);
            std::fill(zg.begin(), zg.end(), 0.0);
            std::fill(zu.begin(), zu.end(), 0.0);
            for (uint32_t h = 0; h < H; ++h) {
                const double  xgv = xrg[h];
                const double  xuv = xru[h];
                const double* wgr = &wtg[e][static_cast<size_t>(h) * I];
                const double* wur = &wtu[e][static_cast<size_t>(h) * I];
                for (uint32_t i = 0; i < I; ++i) {
                    zg[i] += xgv * wgr[i];
                    zu[i] += xuv * wur[i];
                }
            }
            had_out_vec(zg, &gate_svh[static_cast<size_t>(e) * I], I, ag);
            had_out_vec(zu, &up_svh[static_cast<size_t>(e) * I],   I, au);
            for (uint32_t i = 0; i < I; ++i) mid[i] = silu_d(ag[i]) * au[i];

            had_in_vec(mid.data(), &down_suh[static_cast<size_t>(e) * I], I, mrd);
            std::fill(zd.begin(), zd.end(), 0.0);
            for (uint32_t i = 0; i < I; ++i) {
                const double  mv  = mrd[i];
                const double* wdr = &wtd[e][static_cast<size_t>(i) * H];
                for (uint32_t h = 0; h < H; ++h) zd[h] += mv * wdr[h];
            }
            had_out_vec(zd, &down_svh[static_cast<size_t>(e) * H], H, ad);
            for (uint32_t h = 0; h < H; ++h) out[static_cast<size_t>(m) * H + h] += wt * ad[h];
        }
    }
    return out;
}

// ============================================================================
// [8b-1] Single-Launch `launch_exl3_gemv_mr` + Deterministic `SK` Split-K `rows_exact`
// ============================================================================
void test_gemv_mr_splitk_8b1() {
    std::printf("[8b-1] EXL3 single-launch gemv_mr + deterministic SK split-K (K_BITS in {4,5,8}, non-pow2 M)...\n");
    Rng r(8201);

    const uint32_t M_max = 16u;
    const uint64_t sk_ws_bytes = exl3_gemv_splitk_ws_bytes(M_max, 4096u);
    CHECK(sk_ws_bytes >= static_cast<uint64_t>(M_max) * 4096u * sizeof(float));
    DeviceBuffer d_sk = dalloc(sk_ws_bytes);

    struct Shape { uint32_t K, N; };
    const std::array<Shape, 4> shapes = {{{2048u, 512u}, {2048u, 2048u}, {2048u, 4096u}, {2048u, 8192u}}};
    const std::array<uint32_t, 6> m_list = {{1u, 3u, 5u, 7u, 15u, 16u}};

    for (uint32_t k_bits : {4u, 5u, 8u}) {
        for (const Shape& sh : shapes) {
            const uint32_t K = sh.K;
            const uint32_t N = sh.N;

            const auto tr  = rand_trellis(r, K, N, k_bits);
            const auto suh = rand_f16_scales(r, K, 0.5, 1.5);
            const auto svh = rand_f16_scales(r, N, 0.03, 0.12);
            const auto x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.65);

            std::vector<double> w_tr;
            decode_trellis_matrix_cpu(tr, K, N, k_bits, nullptr, &w_tr);
            const std::vector<double> y_ref =
                exl3_linear_ref_factored_cpu(x, w_tr, suh.data(), svh.data(), M_max, K, N);

            DeviceBuffer d_tr  = dup(tr);
            DeviceBuffer d_suh = dup(suh);
            DeviceBuffer d_svh = dup(svh);
            DeviceBuffer d_x   = dup(x);
            DeviceBuffer d_scr = dalloc(static_cast<uint64_t>(M_max) * K * 2);
            DeviceBuffer d_y1  = dalloc(static_cast<uint64_t>(N) * 4);
            DeviceBuffer d_ym  = dalloc(static_cast<uint64_t>(M_max) * N * 4);

            Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, k_bits};

            for (bool f32_out : {false, true}) {
                const size_t elem_bytes = f32_out ? 4u : 2u;
                std::vector<uint8_t> r1_gold(static_cast<size_t>(M_max) * N * elem_bytes);
                for (uint32_t row = 0; row < M_max; ++row) {
                    const DeviceView xr = d_x.view(static_cast<uint64_t>(row) * K * 2, static_cast<uint64_t>(K) * 2);
                    launch_exl3_gemv_mr(gpu.st->native_handle(), xr.dev_ptr, wv, d_y1.dev_ptr(), 1u, f32_out,
                                        d_scr.dev_ptr(), d_sk.dev_ptr());
                    sync();
                    const auto g1 = dl<uint8_t>(d_y1.view(), static_cast<size_t>(N) * elem_bytes);
                    std::memcpy(r1_gold.data() + static_cast<size_t>(row) * N * elem_bytes, g1.data(),
                                static_cast<size_t>(N) * elem_bytes);
                }

                for (uint32_t M : m_list) {
                    CHECK_OK(gpu.st->memset_async(d_ym.view(), 0x5A, static_cast<uint64_t>(M_max) * N * 4));
                    launch_exl3_gemv_mr(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ym.dev_ptr(), M, f32_out,
                                        d_scr.dev_ptr(), d_sk.dev_ptr());
                    sync();

                    const std::vector<double> ref_slice(y_ref.begin(),
                                                        y_ref.begin() + static_cast<std::ptrdiff_t>(M * N));
                    if (f32_out) {
                        const auto gm = dl<float>(d_ym.view(), static_cast<size_t>(M) * N);
                        const double rl = rel_l2_f32(gm, ref_slice);
                        CHECK(rl < 8e-3);
                        check_bits(("gemv_mr_sk K" + std::to_string(k_bits) + " " + std::to_string(K) + "x" +
                                    std::to_string(N) + " F32 M=" + std::to_string(M) + " rows_exact")
                                       .c_str(),
                                   gm.data(), r1_gold.data(), static_cast<size_t>(M) * N * 4u);
                    } else {
                        const auto gm = dl<uint16_t>(d_ym.view(), static_cast<size_t>(M) * N);
                        const double rl = rel_l2_bf16(gm, ref_slice);
                        CHECK(rl < 1.2e-2);
                        check_bits(("gemv_mr_sk K" + std::to_string(k_bits) + " " + std::to_string(K) + "x" +
                                    std::to_string(N) + " BF16 M=" + std::to_string(M) + " rows_exact")
                                       .c_str(),
                                   gm.data(), r1_gold.data(), static_cast<size_t>(M) * N * 2u);
                    }
                }

                // Also verify single-launch non-pow2 M with `splitk_f32_scratch == nullptr` (forces SK=1 LDS path)
                if (N == 512u) {
                    std::vector<uint8_t> r1_nosk(static_cast<size_t>(M_max) * N * elem_bytes);
                    for (uint32_t row = 0; row < M_max; ++row) {
                        const DeviceView xr =
                            d_x.view(static_cast<uint64_t>(row) * K * 2, static_cast<uint64_t>(K) * 2);
                        launch_exl3_gemv_mr(gpu.st->native_handle(), xr.dev_ptr, wv, d_y1.dev_ptr(), 1u, f32_out,
                                            d_scr.dev_ptr(), nullptr);
                        sync();
                        const auto g1 = dl<uint8_t>(d_y1.view(), static_cast<size_t>(N) * elem_bytes);
                        std::memcpy(r1_nosk.data() + static_cast<size_t>(row) * N * elem_bytes, g1.data(),
                                    static_cast<size_t>(N) * elem_bytes);
                    }
                    for (uint32_t M : {7u, 15u}) {
                        CHECK_OK(gpu.st->memset_async(d_ym.view(), 0x5A, static_cast<uint64_t>(M_max) * N * 4));
                        launch_exl3_gemv_mr(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ym.dev_ptr(), M, f32_out,
                                            d_scr.dev_ptr(), nullptr);
                        sync();
                        const auto gm = dl<uint8_t>(d_ym.view(), static_cast<size_t>(M) * N * elem_bytes);
                        check_bits(("gemv_mr_nosk K" + std::to_string(k_bits) + " 2048x512 " +
                                    (f32_out ? "F32" : "BF16") + " M=" + std::to_string(M) + " rows_exact")
                                       .c_str(),
                                   gm.data(), r1_nosk.data(), static_cast<size_t>(M) * N * elem_bytes);
                    }
                }
            }
        }
    }
}

// ============================================================================
// [8b-2] Grouped SIMT MoE (`M in {1, 2, 7, 15, 16}`) `rows_exact`
// ============================================================================
enum class SimtMoeRoutingMode { HeavyOverlap, SparseMixed };

void run_grouped_moe_simt_8b2_case(uint32_t k_bits, uint32_t H, uint32_t I, SimtMoeRoutingMode mode) {
    constexpr uint32_t M_max = 16u;
    constexpr uint32_t E     = 32u;
    constexpr uint32_t topk  = 8u;
    const char* mode_tag = (mode == SimtMoeRoutingMode::HeavyOverlap) ? "heavy" : "mixed";

    Rng r(8202u + k_bits * 97u + H + I + (mode == SimtMoeRoutingMode::HeavyOverlap ? 1u : 2u));

    std::vector<int32_t> expert_ids(static_cast<size_t>(M_max) * topk, 0);
    std::vector<float>   expert_wts(static_cast<size_t>(M_max) * topk, 0.0f);

    if (mode == SimtMoeRoutingMode::HeavyOverlap) {
        // Heavy expert overlap within E=32: experts 0..5 receive 16, 14, 12, 11, 10, 9 tokens (`cnt > 8` -> `8 + ...`
        // tiles at M=15 and M=16), experts 6..9 receive 8 tokens, plus one invalid -1 slot.
        for (uint32_t m = 0; m < M_max; ++m) {
            int32_t row[topk];
            row[0] = 0;
            row[1] = (m < 14u) ? 1 : 10;
            row[2] = (m < 12u) ? 2 : 11;
            row[3] = (m < 11u) ? 3 : 12;
            row[4] = (m < 10u) ? 4 : 13;
            row[5] = (m < 9u)  ? 5 : 14;
            row[6] = static_cast<int32_t>(6u + (m % 2u));
            row[7] = (m == 3u) ? -1 : static_cast<int32_t>(8u + (m % 2u));
            for (uint32_t i = topk - 1u; i > 0u; --i) std::swap(row[i], row[r.u32() % (i + 1u)]);
            for (uint32_t k = 0; k < topk; ++k) expert_ids[static_cast<size_t>(m) * topk + k] = row[k];
        }
    } else {
        // Sparse/mixed sharing across E=32 with exact diverse expert counts including {1, 2, 3, 5, 9} (and 0, 4, 6, 7, 8).
        // Each count <= 16, so sequential `m = slot % 16, k = slot / 16` assigns distinct experts per token row.
        const std::array<uint32_t, E> counts = {{
            9u, 5u, 3u, 2u, 1u,  9u, 5u, 3u, 2u, 1u,  8u, 7u, 6u, 5u, 4u,  5u,
            5u, 5u, 5u, 5u, 5u,  5u, 3u, 3u, 3u, 3u,  5u, 2u, 2u, 1u, 1u,  0u
        }};
        uint32_t slot = 0u;
        for (uint32_t e = 0; e < E; ++e) {
            for (uint32_t c = 0; c < counts[e]; ++c) {
                const uint32_t m = slot % M_max;
                const uint32_t k = slot / M_max;
                expert_ids[static_cast<size_t>(m) * topk + k] = static_cast<int32_t>(e);
                ++slot;
            }
        }
        CHECK(slot == M_max * topk);
        for (uint32_t m = 0; m < M_max; ++m) {
            int32_t* row = &expert_ids[static_cast<size_t>(m) * topk];
            for (uint32_t i = topk - 1u; i > 0u; --i) std::swap(row[i], row[r.u32() % (i + 1u)]);
        }
    }

    for (uint32_t m = 0; m < M_max; ++m) {
        double sum_w = 0.0;
        for (uint32_t k = 0; k < topk; ++k) {
            const double w = 0.15 + 0.85 * r.uni();
            expert_wts[static_cast<size_t>(m) * topk + k] = static_cast<float>(w);
            sum_w += w;
        }
        for (uint32_t k = 0; k < topk; ++k) {
            expert_wts[static_cast<size_t>(m) * topk + k] /= static_cast<float>(sum_w);
        }
    }

    const auto x_bf16 = rand_bf16(r, static_cast<size_t>(M_max) * H, 0.6);
    const size_t tr13_per_e = static_cast<size_t>(H / 16u) * (I / 16u) * (16u * k_bits);
    const size_t tr2_per_e  = static_cast<size_t>(I / 16u) * (H / 16u) * (16u * k_bits);
    std::vector<int16_t> gate_tr(E * tr13_per_e), up_tr(E * tr13_per_e), down_tr(E * tr2_per_e);
    for (auto& v : gate_tr) v = static_cast<int16_t>(r.u32() & 0xFFFFu);
    for (auto& v : up_tr)   v = static_cast<int16_t>(r.u32() & 0xFFFFu);
    for (auto& v : down_tr) v = static_cast<int16_t>(r.u32() & 0xFFFFu);

    const double svh_hi_13 = (H >= 2048u) ? 0.06 : 0.09;
    const auto gate_suh = rand_f16_scales(r, static_cast<size_t>(E) * H, 0.5, 1.3);
    const auto gate_svh = rand_f16_scales(r, static_cast<size_t>(E) * I, 0.02, svh_hi_13);
    const auto up_suh   = rand_f16_scales(r, static_cast<size_t>(E) * H, 0.5, 1.3);
    const auto up_svh   = rand_f16_scales(r, static_cast<size_t>(E) * I, 0.02, svh_hi_13);
    const auto down_suh = rand_f16_scales(r, static_cast<size_t>(E) * I, 0.5, 1.3);
    const auto down_svh = rand_f16_scales(r, static_cast<size_t>(E) * H, 0.03, 0.09);

    const std::vector<double> y_ref = exl3_moe_ref_factored_cpu(
        x_bf16, expert_ids, expert_wts,
        gate_tr, gate_suh, gate_svh,
        up_tr, up_suh, up_svh,
        down_tr, down_suh, down_svh,
        M_max, E, topk, H, I, k_bits, k_bits);

    DeviceBuffer d_x    = dup(x_bf16);
    DeviceBuffer d_ids  = dup(expert_ids);
    DeviceBuffer d_wts  = dup(expert_wts);
    DeviceBuffer d_gtr  = dup(gate_tr), d_gsuh = dup(gate_suh), d_gsvh = dup(gate_svh);
    DeviceBuffer d_utr  = dup(up_tr),   d_usuh = dup(up_suh),   d_usvh = dup(up_svh);
    DeviceBuffer d_dtr  = dup(down_tr), d_dsuh = dup(down_suh), d_dsvh = dup(down_svh);

    Exl3MoeGroupView gv{d_gtr.dev_ptr(), d_gsuh.dev_ptr(), d_gsvh.dev_ptr(), E, H, I, k_bits};
    Exl3MoeGroupView uv{d_utr.dev_ptr(), d_usuh.dev_ptr(), d_usvh.dev_ptr(), E, H, I, k_bits};
    Exl3MoeGroupView dv{d_dtr.dev_ptr(), d_dsuh.dev_ptr(), d_dsvh.dev_ptr(), E, I, H, k_bits};

    const uint64_t ws_bytes = exl3_moe_simt_ws_bytes(M_max, topk, H, I, E);
    DeviceBuffer d_ws  = dalloc(ws_bytes);
    DeviceBuffer d_mid = dalloc(static_cast<uint64_t>(M_max) * topk * I * 2);
    DeviceBuffer d_y1  = dalloc(static_cast<uint64_t>(H) * 4);
    DeviceBuffer d_ym  = dalloc(static_cast<uint64_t>(M_max) * H * 4);

    for (bool f32_out : {false, true}) {
        const size_t elem_bytes = f32_out ? 4u : 2u;
        std::vector<uint8_t> r1_gold(static_cast<size_t>(M_max) * H * elem_bytes);
        for (uint32_t m = 0; m < M_max; ++m) {
            const DeviceView xm = d_x.view(static_cast<uint64_t>(m) * H * 2, static_cast<uint64_t>(H) * 2);
            const DeviceView im = d_ids.view(static_cast<uint64_t>(m) * topk * 4, static_cast<uint64_t>(topk) * 4);
            const DeviceView wm = d_wts.view(static_cast<uint64_t>(m) * topk * 4, static_cast<uint64_t>(topk) * 4);
            launch_exl3_moe_simt_w13(gpu.st->native_handle(), xm.dev_ptr, im.dev_ptr, gv, uv,
                                     d_dsuh.dev_ptr(), d_mid.dev_ptr(), d_ws.dev_ptr(), 1u, topk);
            launch_exl3_moe_simt_w2(gpu.st->native_handle(), d_mid.dev_ptr(), im.dev_ptr, wm.dev_ptr, dv,
                                    d_y1.dev_ptr(), d_ws.dev_ptr(), 1u, topk, f32_out);
            sync();
            const auto g1 = dl<uint8_t>(d_y1.view(), static_cast<size_t>(H) * elem_bytes);
            std::memcpy(r1_gold.data() + static_cast<size_t>(m) * H * elem_bytes, g1.data(),
                        static_cast<size_t>(H) * elem_bytes);
        }

        for (uint32_t M : {1u, 2u, 7u, 15u, 16u}) {
            CHECK_OK(gpu.st->memset_async(d_ws.view(), 0xA5, ws_bytes));
            CHECK_OK(gpu.st->memset_async(d_ym.view(), 0x5A, static_cast<uint64_t>(M_max) * H * 4));
            launch_exl3_moe_simt_w13(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), gv, uv,
                                     d_dsuh.dev_ptr(), d_mid.dev_ptr(), d_ws.dev_ptr(), M, topk);
            launch_exl3_moe_simt_w2(gpu.st->native_handle(), d_mid.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), dv,
                                    d_ym.dev_ptr(), d_ws.dev_ptr(), M, topk, f32_out);
            sync();

            const std::vector<double> ref_m(y_ref.begin(), y_ref.begin() + static_cast<std::ptrdiff_t>(M * H));
            const std::string label = std::string("moe_simt_grp ") + mode_tag + " K" + std::to_string(k_bits) +
                                      " " + std::to_string(H) + "x" + std::to_string(I) +
                                      (f32_out ? " F32 M=" : " BF16 M=") + std::to_string(M) + " rows_exact";
            if (f32_out) {
                const auto gm = dl<float>(d_ym.view(), static_cast<size_t>(M) * H);
                CHECK(rel_l2_f32(gm, ref_m) < 1e-2);
                check_bits(label.c_str(), gm.data(), r1_gold.data(), static_cast<size_t>(M) * H * 4u);
            } else {
                const auto gm = dl<uint16_t>(d_ym.view(), static_cast<size_t>(M) * H);
                CHECK(rel_l2_bf16(gm, ref_m) < 1.5e-2);
                check_bits(label.c_str(), gm.data(), r1_gold.data(), static_cast<size_t>(M) * H * 2u);
            }
        }
    }
}

void test_grouped_moe_simt_8b2() {
    std::printf("[8b-2] EXL3 grouped SIMT MoE (M in {1,2,7,15,16}, heavy & sparse/mixed sharing, rows_exact)...\n");
    for (uint32_t k_bits : {4u, 5u}) {
        for (const auto& hi : std::array<std::pair<uint32_t, uint32_t>, 2>{{{2048u, 256u}, {1024u, 512u}}}) {
            run_grouped_moe_simt_8b2_case(k_bits, hi.first, hi.second, SimtMoeRoutingMode::HeavyOverlap);
            run_grouped_moe_simt_8b2_case(k_bits, hi.first, hi.second, SimtMoeRoutingMode::SparseMixed);
        }
    }
}

// ============================================================================
// [8b-3] Fused `launch_exl3_gemm_bm16` & `RECON_MODE = 1`
//        (`reconstruct_f16_fast` + `had128_bf16_to_f16` + `hipBLASLt` + `had128_out_f32_inplace` / `had128_out_f16`)
// ============================================================================
void test_gemm_bm16_and_recon_mode1_8b3() {
    std::printf("[8b-3] EXL3 fused gemm_bm16 (M in {1..64}) & RECON_MODE=1 (reconstruct_f16_fast + hipBLASLt)...\n");
    Rng r(8203);
    HipBlasLtContext& blt = gpu.dev->blaslt();

    constexpr uint32_t K     = 2048u;
    constexpr uint32_t N     = 384u;
    constexpr uint32_t M_max = 192u;

    for (uint32_t k_bits : {4u, 5u, 8u}) {
        const auto tr  = rand_trellis(r, K, N, k_bits);
        const auto suh = rand_f16_scales(r, K, 0.5, 1.5);
        const auto svh = rand_f16_scales(r, N, 0.03, 0.12);
        const auto x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.65);

        std::vector<uint16_t> w_tr_f16;
        std::vector<double>   w_tr_d;
        decode_trellis_matrix_cpu(tr, K, N, k_bits, &w_tr_f16, &w_tr_d);
        const std::vector<double> y_ref =
            exl3_linear_ref_factored_cpu(x, w_tr_d, suh.data(), svh.data(), M_max, K, N);

        DeviceBuffer d_tr  = dup(tr);
        DeviceBuffer d_suh = dup(suh);
        DeviceBuffer d_svh = dup(svh);
        DeviceBuffer d_x   = dup(x);
        Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, k_bits};

        // 1. `launch_exl3_reconstruct_f16_fast` 0-bit-diff vs CPU trellis decode (full & partial N-slices)
        {
            DeviceBuffer d_wfast = dalloc(static_cast<uint64_t>(K) * N * 2);
            launch_exl3_reconstruct_f16_fast(gpu.st->native_handle(), wv, d_wfast.dev_ptr(), 0u, N);
            sync();
            const auto g_fast = dl<uint16_t>(d_wfast.view(), static_cast<size_t>(K) * N);
            check_bits(("reconstruct_f16_fast K" + std::to_string(k_bits) + " full 2048x384").c_str(),
                       g_fast.data(), w_tr_f16.data(), static_cast<size_t>(K) * N * 2u);

            // Non-8-tile-aligned N-slice (n0=16, cn=240 = 15 tiles) exercises wave-block tail guard
            const uint32_t n0 = 16u, cn = 240u;
            DeviceBuffer d_wslice = dalloc(static_cast<uint64_t>(K) * cn * 2);
            launch_exl3_reconstruct_f16_fast(gpu.st->native_handle(), wv, d_wslice.dev_ptr(), n0, cn);
            sync();
            const auto g_sl = dl<uint16_t>(d_wslice.view(), static_cast<size_t>(K) * cn);
            std::vector<uint16_t> want_sl(static_cast<size_t>(K) * cn);
            for (uint32_t k = 0; k < K; ++k) {
                std::memcpy(&want_sl[static_cast<size_t>(k) * cn],
                            &w_tr_f16[static_cast<size_t>(k) * N + n0],
                            static_cast<size_t>(cn) * sizeof(uint16_t));
            }
            check_bits(("reconstruct_f16_fast K" + std::to_string(k_bits) + " slice n0=16,cn=240").c_str(),
                       g_sl.data(), want_sl.data(), want_sl.size() * sizeof(uint16_t));
        }

        // 2. Fused on-the-fly `launch_exl3_gemm_bm16` across M in {1, 8, 15, 16, 25, 32, 47, 64} (BF16 & F32 out)
        {
            DeviceBuffer d_xrot = dalloc(64ULL * K * 2);
            DeviceBuffer d_y    = dalloc(64ULL * N * 4);
            for (uint32_t M : {1u, 8u, 15u, 16u, 25u, 32u, 47u, 64u}) {
                const std::vector<double> ref_m(y_ref.begin(), y_ref.begin() + static_cast<std::ptrdiff_t>(M * N));
                for (bool f32_out : {false, true}) {
                    CHECK_OK(gpu.st->memset_async(d_y.view(), 0x5A, 64ULL * N * 4));
                    launch_exl3_gemm_bm16(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_y.dev_ptr(), M, f32_out,
                                          d_xrot.dev_ptr());
                    sync();
                    if (f32_out) {
                        const auto gm = dl<float>(d_y.view(), static_cast<size_t>(M) * N);
                        const double rl = rel_l2_f32(gm, ref_m);
                        CHECK(rl < 8e-3);
                        std::printf("  ok   gemm_bm16 K%u F32  M=%-2u rel_l2=%.3e\n", k_bits, M, rl);
                    } else {
                        const auto gm = dl<uint16_t>(d_y.view(), static_cast<size_t>(M) * N);
                        const double rl = rel_l2_bf16(gm, ref_m);
                        CHECK(rl < 1.2e-2);
                        std::printf("  ok   gemm_bm16 K%u BF16 M=%-2u rel_l2=%.3e\n", k_bits, M, rl);
                    }
                }
            }
        }

        // 3. Full `RECON_MODE = 1` pipeline (`had128_bf16_to_f16` + N-chunked `reconstruct_f16_fast` + `hipBLASLt` +
        //    `had128_out_f32_inplace` and `had128_out_f16(..., false)`) for M in {17, 64, 192}
        {
            DeviceBuffer d_xrot = dalloc(static_cast<uint64_t>(M_max) * K * 2);
            DeviceBuffer d_wchk = dalloc(static_cast<uint64_t>(K) * 256u * 2);
            DeviceBuffer d_yf32 = dalloc(static_cast<uint64_t>(M_max) * N * 4);
            DeviceBuffer d_cf16 = dalloc(static_cast<uint64_t>(M_max) * N * 2);
            DeviceBuffer d_ybf  = dalloc(static_cast<uint64_t>(M_max) * N * 2);

            for (uint32_t M : {17u, 64u, 192u}) {
                CHECK_OK(gpu.st->memset_async(d_yf32.view(), 0x5A, static_cast<uint64_t>(M) * N * 4));
                CHECK_OK(gpu.st->memset_async(d_cf16.view(), 0x5A, static_cast<uint64_t>(M) * N * 2));
                CHECK_OK(gpu.st->memset_async(d_ybf.view(),  0x5A, static_cast<uint64_t>(M) * N * 2));

                launch_exl3_had128_bf16_to_f16(gpu.st->native_handle(), d_x.dev_ptr(), d_suh.dev_ptr(),
                                               d_xrot.dev_ptr(), M, K);
                const DeviceView xrot_m = d_xrot.view(0, static_cast<uint64_t>(M) * K * 2);

                for (uint32_t n0 = 0; n0 < N;) {
                    const uint32_t cn = std::min<uint32_t>(256u, N - n0);
                    launch_exl3_reconstruct_f16_fast(gpu.st->native_handle(), wv, d_wchk.dev_ptr(), n0, cn);
                    const DeviceView w_view = d_wchk.view(0, static_cast<uint64_t>(K) * cn * 2);

                    CHECK_OK(blt.gemm_f16_to_f32(*gpu.st, xrot_m, w_view,
                                                 d_yf32.view(static_cast<uint64_t>(n0) * 4,
                                                             static_cast<uint64_t>(M) * N * 4 -
                                                                 static_cast<uint64_t>(n0) * 4),
                                                 M, cn, K, false, false, 1.0f, 0.0f, N));
                    CHECK_OK(blt.gemm_f16_to_f16(*gpu.st, xrot_m, w_view,
                                                 d_cf16.view(static_cast<uint64_t>(n0) * 2,
                                                             static_cast<uint64_t>(M) * N * 2 -
                                                                 static_cast<uint64_t>(n0) * 2),
                                                 M, cn, K, false, false, 1.0f, 0.0f, N));
                    n0 += cn;
                }

                launch_exl3_had128_out_f32_inplace(gpu.st->native_handle(), d_yf32.dev_ptr(), d_svh.dev_ptr(), M, N);
                launch_exl3_had128_out_f16(gpu.st->native_handle(), d_cf16.dev_ptr(), d_svh.dev_ptr(),
                                           d_ybf.dev_ptr(), M, N, /*out_is_f32=*/false);
                sync();

                const std::vector<double> ref_m(y_ref.begin(), y_ref.begin() + static_cast<std::ptrdiff_t>(M * N));
                const auto g_f32 = dl<float>(d_yf32.view(), static_cast<size_t>(M) * N);
                const auto g_bf  = dl<uint16_t>(d_ybf.view(), static_cast<size_t>(M) * N);
                const double rl_f32 = rel_l2_f32(g_f32, ref_m);
                const double rl_bf  = rel_l2_bf16(g_bf, ref_m);
                CHECK(rl_f32 < 8e-3);
                CHECK(rl_bf < 1.2e-2);
                std::printf("  ok   RECON_MODE=1 K%u M=%-3u rel_l2(f32_inplace=%.2e, bf16=%.2e)\n",
                            k_bits, M, rl_f32, rl_bf);
            }
        }
    }
}

// ============================================================================
// [8b-4] `launch_exl3_moe_wmma_forward` `kBM = 64` + `atomic_w2 in {false, true}`
// ============================================================================
enum class WmmaMoeRoutingMode { SkewedHot, Uniform };

void run_moe_wmma_8b4_case(uint32_t k_bits, WmmaMoeRoutingMode mode) {
    constexpr uint32_t M_max = 192u;
    constexpr uint32_t E     = 16u;
    constexpr uint32_t topk  = 4u;
    constexpr uint32_t H     = 256u;
    constexpr uint32_t I     = 384u;
    const char* mode_tag = (mode == WmmaMoeRoutingMode::SkewedHot) ? "skewed" : "uniform";

    Rng r(8204u + k_bits * 53u + (mode == WmmaMoeRoutingMode::SkewedHot ? 1u : 2u));

    std::vector<int32_t> expert_ids(static_cast<size_t>(M_max) * topk, 0);
    std::vector<float>   expert_wts(static_cast<size_t>(M_max) * topk, 0.0f);

    if (mode == WmmaMoeRoutingMode::SkewedHot) {
        // Skewed routing at M=192:
        //   e=0: 153 pairs (64 + 64 + 25, >100 pairs spanning 2 full kBM=64 tiles + <32 partial tail)
        //   e=1: 160 pairs (64 + 64 + 32, >100 pairs spanning 2 full kBM=64 tiles + exact 32 half-tile tail)
        //   e=2: 128 pairs (64 + 64, >100 pairs spanning 2 full kBM=64 tiles + 0 tail; exact 64 at M=64)
        //   e=3: 101 pairs (64 + 37, >100 pairs spanning 1 full kBM=64 tile + >32 2nd-epilogue-pass tail)
        //   e=6:  76 pairs (64 + 12), e=4: 38, e=5: 31, e=7..14: sparse, e=15: 0 (unused), plus m=185 all -1.
        for (uint32_t m = 0; m < M_max; ++m) {
            if (m == 185u) {
                for (uint32_t k = 0; k < topk; ++k) expert_ids[static_cast<size_t>(m) * topk + k] = -1;
                continue;
            }
            int32_t row[topk];
            row[0] = (m % 5u != 4u) ? 0 : 4;
            row[1] = (m % 6u != 5u) ? 1 : 5;
            row[2] = (m < 128u) ? 2 : static_cast<int32_t>(7u + ((m - 128u) % 7u));
            row[3] = (m < 101u) ? 3 : ((m < 178u) ? 6 : ((m == 191u) ? -1 : 14));
            for (uint32_t i = topk - 1u; i > 0u; --i) std::swap(row[i], row[r.u32() % (i + 1u)]);
            for (uint32_t k = 0; k < topk; ++k) expert_ids[static_cast<size_t>(m) * topk + k] = row[k];
        }
    } else {
        // Exact uniform load: every block of 4 tokens hits each of E=16 experts once (4, 16, 48 pairs at M=16, 64, 192).
        for (uint32_t m = 0; m < M_max; ++m) {
            int32_t row[topk];
            for (uint32_t k = 0; k < topk; ++k) {
                row[k] = static_cast<int32_t>(((m % 4u) * topk + k + (m / 4u)) % E);
            }
            for (uint32_t i = topk - 1u; i > 0u; --i) std::swap(row[i], row[r.u32() % (i + 1u)]);
            for (uint32_t k = 0; k < topk; ++k) expert_ids[static_cast<size_t>(m) * topk + k] = row[k];
        }
    }

    for (uint32_t m = 0; m < M_max; ++m) {
        double sum_w = 0.0;
        for (uint32_t k = 0; k < topk; ++k) {
            const double w = 0.2 + 0.8 * r.uni();
            expert_wts[static_cast<size_t>(m) * topk + k] = static_cast<float>(w);
            sum_w += w;
        }
        for (uint32_t k = 0; k < topk; ++k) {
            expert_wts[static_cast<size_t>(m) * topk + k] /= static_cast<float>(sum_w);
        }
    }

    const auto x_bf16 = rand_bf16(r, static_cast<size_t>(M_max) * H, 0.7);
    const size_t tr13_per_e = static_cast<size_t>(H / 16u) * (I / 16u) * (16u * k_bits);
    const size_t tr2_per_e  = static_cast<size_t>(I / 16u) * (H / 16u) * (16u * k_bits);
    std::vector<int16_t> gate_tr(E * tr13_per_e), up_tr(E * tr13_per_e), down_tr(E * tr2_per_e);
    for (auto& v : gate_tr) v = static_cast<int16_t>(r.u32() & 0xFFFFu);
    for (auto& v : up_tr)   v = static_cast<int16_t>(r.u32() & 0xFFFFu);
    for (auto& v : down_tr) v = static_cast<int16_t>(r.u32() & 0xFFFFu);

    const auto gate_suh = rand_f16_scales(r, static_cast<size_t>(E) * H, 0.5, 1.5);
    const auto gate_svh = rand_f16_scales(r, static_cast<size_t>(E) * I, 0.05, 0.16);
    const auto up_suh   = rand_f16_scales(r, static_cast<size_t>(E) * H, 0.5, 1.5);
    const auto up_svh   = rand_f16_scales(r, static_cast<size_t>(E) * I, 0.05, 0.16);
    const auto down_suh = rand_f16_scales(r, static_cast<size_t>(E) * I, 0.5, 1.5);
    const auto down_svh = rand_f16_scales(r, static_cast<size_t>(E) * H, 0.05, 0.16);

    const std::vector<double> y_ref = exl3_moe_ref_factored_cpu(
        x_bf16, expert_ids, expert_wts,
        gate_tr, gate_suh, gate_svh,
        up_tr, up_suh, up_svh,
        down_tr, down_suh, down_svh,
        M_max, E, topk, H, I, k_bits, k_bits);

    DeviceBuffer d_x    = dup(x_bf16);
    DeviceBuffer d_ids  = dup(expert_ids);
    DeviceBuffer d_wts  = dup(expert_wts);
    DeviceBuffer d_gtr  = dup(gate_tr), d_gsuh = dup(gate_suh), d_gsvh = dup(gate_svh);
    DeviceBuffer d_utr  = dup(up_tr),   d_usuh = dup(up_suh),   d_usvh = dup(up_svh);
    DeviceBuffer d_dtr  = dup(down_tr), d_dsuh = dup(down_suh), d_dsvh = dup(down_svh);

    Exl3MoeGroupView gv{d_gtr.dev_ptr(), d_gsuh.dev_ptr(), d_gsvh.dev_ptr(), E, H, I, k_bits};
    Exl3MoeGroupView uv{d_utr.dev_ptr(), d_usuh.dev_ptr(), d_usvh.dev_ptr(), E, H, I, k_bits};
    Exl3MoeGroupView dv{d_dtr.dev_ptr(), d_dsuh.dev_ptr(), d_dsvh.dev_ptr(), E, I, H, k_bits};

    const uint64_t ws_non_atomic_b = exl3_moe_wmma_ws_bytes(M_max, topk, E, H, I, H, /*atomic_w2=*/false);
    const uint64_t ws_atomic_b     = exl3_moe_wmma_ws_bytes(M_max, topk, E, H, I, H, /*atomic_w2=*/true);
    CHECK(ws_atomic_b < ws_non_atomic_b);

    DeviceBuffer d_ws_non_atomic = dalloc(ws_non_atomic_b);
    DeviceBuffer d_ws_atomic     = dalloc(ws_atomic_b);
    DeviceBuffer d_y_non_atomic  = dalloc(static_cast<uint64_t>(M_max) * H * 4);
    DeviceBuffer d_y_atomic      = dalloc(static_cast<uint64_t>(M_max) * H * 4);
    DeviceBuffer d_y_bf16        = dalloc(static_cast<uint64_t>(M_max) * H * 2);

    for (uint32_t M : {16u, 64u, 192u}) {
        // Poison workspaces (0xA5) & pre-fill outputs with non-zero finite floats (0x3F3F3F3F ~ 0.747f)
        // to verify dirty-arena safety and atomic_w2 internal y_out zeroing.
        CHECK_OK(gpu.st->memset_async(d_ws_non_atomic.view(), 0xA5, ws_non_atomic_b));
        CHECK_OK(gpu.st->memset_async(d_ws_atomic.view(),     0xA5, ws_atomic_b));
        CHECK_OK(gpu.st->memset_async(d_y_non_atomic.view(),  0x3F, static_cast<uint64_t>(M) * H * 4));
        CHECK_OK(gpu.st->memset_async(d_y_atomic.view(),      0x3F, static_cast<uint64_t>(M) * H * 4));
        CHECK_OK(gpu.st->memset_async(d_y_bf16.view(),        0x3F, static_cast<uint64_t>(M) * H * 2));

        launch_exl3_moe_wmma_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(),
                                     gv, uv, dv, d_y_non_atomic.dev_ptr(), d_ws_non_atomic.dev_ptr(),
                                     M, topk, /*out_is_f32=*/true, /*atomic_w2=*/false);
        launch_exl3_moe_wmma_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(),
                                     gv, uv, dv, d_y_atomic.dev_ptr(), d_ws_atomic.dev_ptr(),
                                     M, topk, /*out_is_f32=*/true, /*atomic_w2=*/true);
        launch_exl3_moe_wmma_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(),
                                     gv, uv, dv, d_y_bf16.dev_ptr(), d_ws_non_atomic.dev_ptr(),
                                     M, topk, /*out_is_f32=*/false, /*atomic_w2=*/false);
        sync();

        const std::vector<double> ref_m(y_ref.begin(), y_ref.begin() + static_cast<std::ptrdiff_t>(M * H));
        const auto g_non_atomic = dl<float>(d_y_non_atomic.view(), static_cast<size_t>(M) * H);
        const auto g_atomic     = dl<float>(d_y_atomic.view(),     static_cast<size_t>(M) * H);
        const auto g_bf16       = dl<uint16_t>(d_y_bf16.view(),    static_cast<size_t>(M) * H);

        const double rl_non_atomic = rel_l2_f32(g_non_atomic, ref_m);
        const double rl_atomic     = rel_l2_f32(g_atomic,     ref_m);
        const double rl_ab         = rel_l2(g_atomic.data(), g_non_atomic.data(), g_atomic.size());
        const double rl_bf16       = rel_l2_bf16(g_bf16, ref_m);

        CHECK(rl_non_atomic < 1.5e-2);
        CHECK(rl_atomic < 1.5e-2);
        CHECK(rl_ab < 1e-4);
        CHECK(rl_bf16 < 1.5e-2);
        std::printf("  ok   moe_wmma_kbm64 %-7s K%u M=%-3u rel_l2(non_atom=%.2e, atom=%.2e, diff=%.2e, bf16=%.2e)\n",
                    mode_tag, k_bits, M, rl_non_atomic, rl_atomic, rl_ab, rl_bf16);
    }
}

void test_moe_wmma_kbm64_atomic_8b4() {
    std::printf("[8b-4] EXL3 MoE WMMA kBM=64 + atomic_w2 in {false,true} (skewed >100 hot & uniform, M in {16,64,192})...\n");
    for (uint32_t k_bits : {4u, 5u}) {
        run_moe_wmma_8b4_case(k_bits, WmmaMoeRoutingMode::SkewedHot);
        run_moe_wmma_8b4_case(k_bits, WmmaMoeRoutingMode::Uniform);
    }
}

// ============================================================================
// [8b-5] Differential Property Test: `launch_exl3_gemm_bm16` vs `launch_exl3_gemv_mr`
// ============================================================================
std::vector<uint16_t> hdr_bf16_x(Rng& r, size_t n) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t bucket = r.u32() % 20u;
        double val = 0.0;
        if (bucket == 0u) {
            val = r.gauss() * 100.0; // occasional heavy outlier (clipped to +-150)
            val = std::max(-150.0, std::min(150.0, val));
        } else if (bucket <= 4u) {
            val = r.sym(1e-4); // subnormal / near-denormal magnitudes
        } else {
            val = r.gauss() * 1.0;
        }
        v[i] = f2b(static_cast<float>(val));
    }
    return v;
}

void run_diff_bm16_vs_gemv_8b5(uint32_t k_bits, uint32_t K, uint32_t N, bool hdr_inputs) {
    constexpr uint32_t M_max = 32u;
    Rng r(8205u + k_bits * 131u + K * 7u + N * 3u + (hdr_inputs ? 1000u : 0u));

    const auto tr  = rand_trellis(r, K, N, k_bits);
    const auto suh = rand_f16_scales(r, K, 0.25, hdr_inputs ? 2.0 : 1.5);
    const auto svh = rand_f16_scales(r, N, 0.02, hdr_inputs ? 2.0 : 0.25);
    const auto x   = hdr_inputs ? hdr_bf16_x(r, static_cast<size_t>(M_max) * K)
                                : rand_bf16(r, static_cast<size_t>(M_max) * K, 0.65);

    DeviceBuffer d_tr  = dup(tr);
    DeviceBuffer d_suh = dup(suh);
    DeviceBuffer d_svh = dup(svh);
    DeviceBuffer d_x   = dup(x);
    Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, k_bits};

    DeviceBuffer d_xrot = dalloc(static_cast<uint64_t>(M_max) * K * 2);
    DeviceBuffer d_sk   = dalloc(exl3_gemv_splitk_ws_bytes(16u, N));
    DeviceBuffer d_y_gv = dalloc(static_cast<uint64_t>(M_max) * N * 4);
    DeviceBuffer d_y_bm = dalloc(static_cast<uint64_t>(M_max) * N * 4);

    for (uint32_t M : {8u, 14u, 15u, 16u, 32u}) {
        for (bool f32_out : {false, true}) {
            const uint64_t elem_b = f32_out ? 4ULL : 2ULL;
            CHECK_OK(gpu.st->memset_async(d_y_gv.view(), 0x5A, static_cast<uint64_t>(M) * N * elem_b));
            CHECK_OK(gpu.st->memset_async(d_y_bm.view(), 0xA5, static_cast<uint64_t>(M) * N * elem_b));

            for (uint32_t c0 = 0u; c0 < M; c0 += 16u) {
                const uint32_t cm = std::min(16u, M - c0);
                launch_exl3_gemv_mr(gpu.st->native_handle(),
                                    static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(c0) * K * 2u, wv,
                                    static_cast<uint8_t*>(d_y_gv.dev_ptr()) + uint64_t(c0) * N * elem_b, cm, f32_out,
                                    d_xrot.dev_ptr(), d_sk.dev_ptr());
            }
            launch_exl3_gemm_bm16(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_y_bm.dev_ptr(), M, f32_out,
                                  d_xrot.dev_ptr());
            sync();

            double   max_abs = 0.0;
            uint32_t worst_r = 0u, worst_c = 0u;
            double   rl = 0.0;
            if (f32_out) {
                const auto gv = dl<float>(d_y_gv.view(), static_cast<size_t>(M) * N);
                const auto bm = dl<float>(d_y_bm.view(), static_cast<size_t>(M) * N);
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < gv.size(); ++i) {
                    const double a = static_cast<double>(bm[i]);
                    const double b = static_cast<double>(gv[i]);
                    if (!std::isfinite(a) || !std::isfinite(b)) { rl = 1e9; break; }
                    const double d = std::fabs(a - b);
                    if (d > max_abs) { max_abs = d; worst_r = static_cast<uint32_t>(i / N); worst_c = static_cast<uint32_t>(i % N); }
                    num += d * d;
                    den += b * b;
                }
                if (rl < 1e8) rl = std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
                CHECK(rl < 1e-3);
            } else {
                const auto gv = dl<uint16_t>(d_y_gv.view(), static_cast<size_t>(M) * N);
                const auto bm = dl<uint16_t>(d_y_bm.view(), static_cast<size_t>(M) * N);
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < gv.size(); ++i) {
                    const double a = static_cast<double>(b2f(bm[i]));
                    const double b = static_cast<double>(b2f(gv[i]));
                    if (!std::isfinite(a) || !std::isfinite(b)) { rl = 1e9; break; }
                    const double d = std::fabs(a - b);
                    if (d > max_abs) { max_abs = d; worst_r = static_cast<uint32_t>(i / N); worst_c = static_cast<uint32_t>(i % N); }
                    num += d * d;
                    den += b * b;
                }
                if (rl < 1e8) rl = std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
                CHECK(rl < 5e-3);
            }
            std::printf("  diff gemm_bm16 vs gemv_mr %-4s K%u %ux%u %-4s M=%-2u rel_l2=%.3e max_abs=%.3e @(%u,%u)\n",
                        hdr_inputs ? "hdr" : "norm", k_bits, K, N, f32_out ? "F32" : "BF16", M,
                        rl, max_abs, worst_r, worst_c);
        }
    }
}

void test_diff_bm16_vs_gemv_8b5() {
    std::printf("[8b-5] Differential check gemm_bm16 vs gemv_mr (norm + HDR, K_BITS in {4,5,8}, M in {8,14,15,16,32})...\n");
    for (uint32_t k_bits : {4u, 5u, 8u}) {
        run_diff_bm16_vs_gemv_8b5(k_bits, 2048u, 2048u, false);
        run_diff_bm16_vs_gemv_8b5(k_bits, 2048u, 8192u, true);
        if (k_bits == 4u || k_bits == 8u) {
            run_diff_bm16_vs_gemv_8b5(k_bits, 4096u, 2048u, true);
        }
    }
}

// ============================================================================
// [9a-1] Exact EXL3 HeadScreen (`q4 + q2`, 0-bit-diff argmax + top16 WMMA)
// ============================================================================
void test_exl3_head_screen_9a1() {
    std::printf("[9a-1] EXL3 HeadScreen 0-bit-diff argmax (q4+q2, M in {1,4,8,16}) & top16_wmma...\n");
    Rng r(9001);
    constexpr uint32_t V = 4096u, K = 2048u, M_max = 16u, chunk_n = 2048u;
    for (uint32_t k_bits : {4u, 8u}) {
        const auto tr  = rand_trellis(r, K, V, k_bits);
        const auto suh = rand_f16_signs(r, K);
        const auto svh = rand_f16_scales(r, V, 0.02, 0.15);
        auto       x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.75);
        // Tie/extreme row at row 1 (exact duplicate input -> tie check, large scale row at row 3)
        std::copy(x.begin(), x.begin() + K, x.begin() + K);
        for (uint32_t k = 0u; k < K; ++k) x[3u * K + k] = f2b(b2f(x[2u * K + k]) * 8.0f);

        DeviceBuffer d_tr  = dup(tr);
        DeviceBuffer d_suh = dup(suh);
        DeviceBuffer d_svh = dup(svh);
        DeviceBuffer d_x   = dup(x);
        Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, V, k_bits};

        const auto sz  = exl3_hs_table_sizes(V, K);
        const auto sz2 = exl3_hs2_table_sizes(V, K);
        DeviceBuffer d_chunk = dalloc(static_cast<uint64_t>(K) * chunk_n * 2u);
        DeviceBuffer d_q4    = dalloc(sz.q4_bytes);
        DeviceBuffer d_gs    = dalloc(sz.gscale_bytes);
        DeviceBuffer d_beta  = dalloc(sz.beta_bytes);
        DeviceBuffer d_srow  = dalloc(sz.srow_bytes);
        DeviceBuffer d_wl2   = dalloc(sz.wl2_bytes);
        DeviceBuffer d_q2    = dalloc(sz2.q2_bytes);
        DeviceBuffer d_b2    = dalloc(sz2.beta_bytes);
        DeviceBuffer d_ws    = dalloc(exl3_hs_workspace_bytes(M_max, V));
        DeviceBuffer d_xrot  = dalloc(static_cast<uint64_t>(M_max) * K * 2u);
        DeviceBuffer d_sk    = dalloc(exl3_gemv_splitk_ws_bytes(M_max, V));
        DeviceBuffer d_ref   = dalloc(static_cast<uint64_t>(M_max) * V * 4u);
        DeviceBuffer d_ids   = dalloc(static_cast<uint64_t>(M_max) * 16u * 4u);
        DeviceBuffer d_vals  = dalloc(static_cast<uint64_t>(M_max) * 16u * 4u);

        launch_exl3_hs_build(gpu.st->native_handle(), wv, d_chunk.dev_ptr(), chunk_n, d_q4.dev_ptr(),
                             d_gs.dev_ptr(), d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(),
                             d_q2.dev_ptr(), d_b2.dev_ptr());
        launch_exl3_gemv_mr(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref.dev_ptr(), M_max, true,
                            d_xrot.dev_ptr(), nullptr);
        sync();
        const auto ref_logits = dl<float>(d_ref.view(), static_cast<size_t>(M_max) * V);

        for (uint32_t M : {1u, 4u, 8u, 16u}) {
            CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(M) * 4u));
            CHECK_OK(gpu.st->memset_async(d_vals.view(), 0x00, static_cast<uint64_t>(M) * 4u));
            launch_exl3_hs_pipeline(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                    d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_ws.dev_ptr(),
                                    d_xrot.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M,
                                    (M == 1u) ? d_q2.dev_ptr() : nullptr,
                                    (M == 1u) ? d_b2.dev_ptr() : nullptr, nullptr);
            sync();
            const auto g_id  = dl<int32_t>(d_ids.view(), M);
            const auto g_val = dl<float>(d_vals.view(), M);
            size_t bad = 0;
            for (uint32_t m = 0u; m < M; ++m) {
                int32_t best_id = -1;
                float   best_v  = -std::numeric_limits<float>::infinity();
                for (uint32_t v = 0u; v < V; ++v) {
                    const float lv = ref_logits[static_cast<size_t>(m) * V + v];
                    if (std::isfinite(lv) && (best_id < 0 || lv > best_v)) {
                        best_id = static_cast<int32_t>(v);
                        best_v  = lv;
                    }
                }
                if (g_id[m] != best_id || f32_bits(g_val[m]) != f32_bits(best_v)) {
                    if (bad < 4) {
                        std::fprintf(stderr, "  [9a-1 hs K%u M=%u m=%u] got (%d, %g 0x%08x) want (%d, %g 0x%08x)\n",
                                     k_bits, M, m, g_id[m], g_val[m], f32_bits(g_val[m]), best_id, best_v, f32_bits(best_v));
                    }
                    ++bad;
                }
            }
            CHECK(bad == 0);
        }

        for (uint32_t M : {1u, 6u, 8u}) {
            CHECK(exl3_hs_top16_supported(M, V, K));
            launch_exl3_hs_top16_wmma(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                      d_srow.dev_ptr(), d_ws.dev_ptr(), d_xrot.dev_ptr(), d_ids.dev_ptr(),
                                      d_vals.dev_ptr(), M);
            sync();
            const auto t_ids  = dl<int32_t>(d_ids.view(), static_cast<size_t>(M) * 16u);
            const auto t_vals = dl<float>(d_vals.view(), static_cast<size_t>(M) * 16u);
            size_t bad = 0;
            for (uint32_t m = 0u; m < M; ++m) {
                int32_t best_id = 0;
                float   best_v  = -std::numeric_limits<float>::infinity();
                for (uint32_t v = 0u; v < V; ++v) {
                    const float lv = ref_logits[static_cast<size_t>(m) * V + v];
                    if (lv > best_v) { best_id = static_cast<int32_t>(v); best_v = lv; }
                }
                if (t_ids[m * 16u] != best_id) {
                    if (bad < 4) {
                        std::fprintf(stderr, "  [9a-1 top16 K%u M=%u m=%u] top1 got %d (%g) want %d (%g)\n",
                                     k_bits, M, m, t_ids[m * 16u], t_vals[m * 16u], best_id, best_v);
                    }
                    ++bad;
                }
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const int32_t id = t_ids[m * 16u + j];
                    if (id < 0 || id >= static_cast<int32_t>(V)) { ++bad; continue; }
                    if (f32_bits(t_vals[m * 16u + j]) != f32_bits(ref_logits[static_cast<size_t>(m) * V + id])) {
                        if (bad < 4) {
                            std::fprintf(stderr, "  [9a-1 top16 val K%u M=%u m=%u j=%u id=%d] got %g (0x%08x) want %g (0x%08x)\n",
                                         k_bits, M, m, j, id, t_vals[m * 16u + j], f32_bits(t_vals[m * 16u + j]),
                                         ref_logits[static_cast<size_t>(m) * V + id],
                                         f32_bits(ref_logits[static_cast<size_t>(m) * V + id]));
                        }
                        ++bad;
                    }
                    if (j > 0u && t_vals[m * 16u + j] > t_vals[m * 16u + j - 1u]) ++bad;
                    for (uint32_t p = 0u; p < j; ++p) {
                        if (t_ids[m * 16u + p] == id) ++bad;
                    }
                }
            }
            CHECK(bad == 0);
        }
        std::printf("  ok   EXL3 HeadScreen K%u exact 0-bit-diff & top16 exact (V=%u, K=%u)\n", k_bits, V, K);
    }

    // Qwen4-scale outlier test: 16 heavy channels at 40x RMS, V=4096, K=2048 (~26% isotropic Cauchy-Schwarz
    // pass rate stays ~1065 < 2048, whereas an unrotated 40x outlier blows up to 4096 > 2048 and fails) -> assert 0-bit-diff AND 0 fallbacks!
    {
        constexpr uint32_t V = 4096u, K = 2048u, M_max = 16u, chunk_n = 2048u, k_bits = 8u;
        const auto tr  = rand_trellis(r, K, V, k_bits);
        const auto suh = rand_f16_scales(r, K, 0.25, 2.0);
        const auto svh = rand_f16_scales(r, V, 0.02, 0.15);
        auto       x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.50);
        for (uint32_t m = 0u; m < M_max; ++m) {
            for (uint32_t oc = 0u; oc < 16u; ++oc) {
                const uint32_t ch = (oc * 127u + m * 7u) % K;
                x[static_cast<size_t>(m) * K + ch] = f2b(((oc & 1u) ? -1.0f : 1.0f) * 20.0f);
            }
        }
        DeviceBuffer d_tr  = dup(tr);
        DeviceBuffer d_suh = dup(suh);
        DeviceBuffer d_svh = dup(svh);
        DeviceBuffer d_x   = dup(x);
        Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, V, k_bits};

        const auto sz = exl3_hs_table_sizes(V, K);
        DeviceBuffer d_chunk = dalloc(static_cast<uint64_t>(K) * chunk_n * 2u);
        DeviceBuffer d_q4    = dalloc(sz.q4_bytes);
        DeviceBuffer d_gs    = dalloc(sz.gscale_bytes);
        DeviceBuffer d_beta  = dalloc(sz.beta_bytes);
        DeviceBuffer d_srow  = dalloc(sz.srow_bytes);
        DeviceBuffer d_wl2   = dalloc(sz.wl2_bytes);
        DeviceBuffer d_ws    = dalloc(exl3_hs_workspace_bytes(M_max, V));
        DeviceBuffer d_xrot  = dalloc(static_cast<uint64_t>(M_max) * K * 2u);
        DeviceBuffer d_ref   = dalloc(static_cast<uint64_t>(M_max) * V * 4u);
        DeviceBuffer d_ids   = dalloc(static_cast<uint64_t>(M_max) * 4u);
        DeviceBuffer d_vals  = dalloc(static_cast<uint64_t>(M_max) * 4u);

        launch_exl3_hs_build(gpu.st->native_handle(), wv, d_chunk.dev_ptr(), chunk_n, d_q4.dev_ptr(),
                             d_gs.dev_ptr(), d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr());
        launch_exl3_gemv_mr(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref.dev_ptr(), M_max, true,
                            d_xrot.dev_ptr(), nullptr);
        sync();
        const auto ref_logits = dl<float>(d_ref.view(), static_cast<size_t>(M_max) * V);

        uint32_t max_cand = 0u;
        for (uint32_t M : {1u, 4u, 8u, 16u}) {
            CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(M) * 4u));
            CHECK_OK(gpu.st->memset_async(d_vals.view(), 0x00, static_cast<uint64_t>(M) * 4u));
            launch_exl3_hs_pipeline(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                    d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_ws.dev_ptr(),
                                    d_xrot.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M);
            sync();
            const auto g_id  = dl<int32_t>(d_ids.view(), M);
            const auto g_val = dl<float>(d_vals.view(), M);
            size_t bad = 0;
            for (uint32_t m = 0u; m < M; ++m) {
                Exl3HsRowStats st{};
                exl3_hs_read_row_stats(gpu.st->native_handle(), d_ws.dev_ptr(), V, m, &st);
                max_cand = std::max(max_cand, st.cand_cnt);
                if (st.need_fb != 0u || st.late_fb != 0u) {
                    std::fprintf(stderr, "  [9a-1 outlier M=%u m=%u] unexpected fallback cand=%u need=%u late=%u\n",
                                 M, m, st.cand_cnt, st.need_fb, st.late_fb);
                    ++bad;
                }
                if (st.cand_cnt > 2048u) {
                    std::fprintf(stderr, "  [9a-1 outlier OVERFLOW M=%u m=%u] cand=%u need=%u late=%u\n",
                                 M, m, st.cand_cnt, st.need_fb, st.late_fb);
                    ++bad;
                }
                int32_t best_id = -1;
                float   best_v  = -std::numeric_limits<float>::infinity();
                for (uint32_t v = 0u; v < V; ++v) {
                    const float lv = ref_logits[static_cast<size_t>(m) * V + v];
                    if (std::isfinite(lv) && (best_id < 0 || lv > best_v)) {
                        best_id = static_cast<int32_t>(v);
                        best_v  = lv;
                    }
                }
                if (g_id[m] != best_id || f32_bits(g_val[m]) != f32_bits(best_v)) {
                    if (bad < 4) {
                        std::fprintf(stderr, "  [9a-1 outlier M=%u m=%u] got (%d, %g) want (%d, %g)\n",
                                     M, m, g_id[m], g_val[m], best_id, best_v);
                    }
                    ++bad;
                }
            }
            CHECK(bad == 0);
        }
        std::fflush(stdout);
        std::printf("  ok   EXL3 HeadScreen 40x-outlier K8 (V=%u, K=%u, max_cand=%u, 0 fallbacks, 0-bit-diff)\n",
                    V, K, max_cand);
    }
}

// ============================================================================
// [9a-2] Native EXL3 W4A8 Dense (`M=1` fused == `sdot4` == `bm16` == `BM=64/128` 0-bit-diff)
// ============================================================================
void test_exl3_w4a8_dense_9a2() {
    std::printf("[9a-2] EXL3 W4A8 dense INT8 WMMA + sdot4 accuracy & 0-bit-diff rows_exact (M=1..300)...\n");
    Rng r(9002);
    constexpr uint32_t K = 2048u, M_max = 300u;
    for (uint32_t k_bits : {4u, 5u, 8u}) {
        for (uint32_t N : {512u, 2048u}) {
            const auto tr  = rand_trellis(r, K, N, k_bits);
            const auto suh = rand_f16_signs(r, K);
            const auto svh = rand_f16_scales(r, N, 0.03, 0.20);
            const auto x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.75);

            std::vector<double> w_trellis_d;
            decode_trellis_matrix_cpu(tr, K, N, k_bits, nullptr, &w_trellis_d);
            const auto w_eff = compute_w_eff_cpu(w_trellis_d, suh.data(), svh.data(), K, N);

            DeviceBuffer d_tr  = dup(tr);
            DeviceBuffer d_suh = dup(suh);
            DeviceBuffer d_svh = dup(svh);
            DeviceBuffer d_x   = dup(x);
            Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, k_bits};
            DeviceBuffer d_ws = dalloc(exl3_w4a8_dense_ws_bytes(M_max, K, N));
            DeviceBuffer d_y  = dalloc(static_cast<uint64_t>(M_max) * N * 4u);
            DeviceBuffer d_y1 = dalloc(static_cast<uint64_t>(N) * 4u);

            // Reference M=1 fused outputs for sampled rows tested across all batch paths
            const std::array<uint32_t, 8> probe_rows = {0u, 1u, 2u, 7u, 15u, 63u, 199u, 299u};
            for (bool f32_out : {false, true}) {
                std::vector<uint32_t> m1_bits(probe_rows.size() * N, 0u);
                for (size_t pi = 0; pi < probe_rows.size(); ++pi) {
                    const uint32_t row = probe_rows[pi];
                    launch_exl3_w4a8_dense(gpu.st->native_handle(),
                                           static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(row) * K * 2u,
                                           wv, d_y1.dev_ptr(), d_ws.dev_ptr(), 1u, f32_out, 4u, false);
                    sync();
                    if (f32_out) {
                        const auto g = dl<uint32_t>(d_y1.view(), N);
                        std::copy(g.begin(), g.end(), m1_bits.begin() + static_cast<ptrdiff_t>(pi * N));
                    } else {
                        const auto g = dl<uint16_t>(d_y1.view(), N);
                        for (uint32_t c = 0u; c < N; ++c) m1_bits[pi * N + c] = g[c];
                    }
                }

                for (uint32_t M : {3u, 4u, 16u, 64u, 128u, 256u, 300u}) {
                    launch_exl3_w4a8_dense(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(),
                                           M, f32_out, 4u, false);
                    sync();

                    size_t bit_diff = 0;
                    for (size_t pi = 0; pi < probe_rows.size(); ++pi) {
                        const uint32_t row = probe_rows[pi];
                        if (row >= M) continue;
                        if (f32_out) {
                            const auto g = dl<uint32_t>(d_y.view().slice(uint64_t(row) * N * 4u, N * 4u), N);
                            for (uint32_t c = 0u; c < N; ++c) {
                                if (g[c] != m1_bits[pi * N + c]) ++bit_diff;
                            }
                        } else {
                            const auto g = dl<uint16_t>(d_y.view().slice(uint64_t(row) * N * 2u, N * 2u), N);
                            for (uint32_t c = 0u; c < N; ++c) {
                                if (g[c] != static_cast<uint16_t>(m1_bits[pi * N + c])) ++bit_diff;
                            }
                        }
                    }
                    CHECK(bit_diff == 0);

                    if (f32_out && (M == 3u || M == 16u || M == 300u)) {
                        const auto got = dl<float>(d_y.view(), static_cast<size_t>(M) * N);
                        std::vector<double> ref(static_cast<size_t>(M) * N, 0.0);
                        for (uint32_t m = 0u; m < M; ++m) {
                            for (uint32_t n = 0u; n < N; ++n) {
                                double s = 0.0;
                                for (uint32_t k = 0u; k < K; ++k) {
                                    s += static_cast<double>(b2f(x[static_cast<size_t>(m) * K + k])) *
                                         w_eff[static_cast<size_t>(k) * N + n];
                                }
                                ref[static_cast<size_t>(m) * N + n] = s;
                            }
                        }
                        const double rl = rel_l2(got.data(), ref.data(), ref.size());
                        CHECK(rl < 0.025);
                        std::printf("  ok   w4a8_dense K%u %ux%u M=%-3u rel_l2=%.5f bit_diff=%zu\n",
                                    k_bits, K, N, M, rl, bit_diff);
                    }
                }
            }
        }
    }
}

// ============================================================================
// [9a-3] W4A8 Shared Gate+Up Fusion & Routed MoE (`sdot4` + WMMA + `int64` Overflow Replay)
// ============================================================================
void test_exl3_w4a8_shared_and_moe_9a3() {
    std::printf("[9a-3] EXL3 W4A8 shared gate+up & routed MoE (0-bit-diff M=1..64 + forced int64 overflow)...\n");
    Rng r(9003);

    // 1. Shared gate+up fusion
    for (uint32_t k_up : {4u, 5u}) {
        constexpr uint32_t K = 2048u, I = 512u;
        const auto tg   = rand_trellis(r, K, I, 4u);
        const auto tu   = rand_trellis(r, K, I, k_up);
        const auto gsuh = rand_f16_signs(r, K), usuh = rand_f16_signs(r, K);
        const auto gsvh = rand_f16_scales(r, I, 0.04, 0.16), usvh = rand_f16_scales(r, I, 0.04, 0.16);
        const auto x    = rand_bf16(r, 4u * K, 0.8);
        const auto ginp = rand_bf16(r, K, 0.3);

        DeviceBuffer d_tg = dup(tg), d_tu = dup(tu);
        DeviceBuffer d_gs = dup(gsuh), d_us = dup(usuh), d_gv = dup(gsvh), d_uv = dup(usvh);
        DeviceBuffer d_x = dup(x), d_gi = dup(ginp);
        Exl3LinearView wg{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), K, I, 4u};
        Exl3LinearView wu{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), K, I, k_up};

        DeviceBuffer d_ws   = dalloc(exl3_w4a8_dense_ws_bytes(4u, K, I));
        DeviceBuffer d_gf   = dalloc(4u * I * 4u), d_uf = dalloc(4u * I * 4u);
        DeviceBuffer d_mid1 = dalloc(4u * I * 2u), d_mid = dalloc(4u * I * 2u), d_sg = dalloc(4u * 4u);

        launch_exl3_w4a8_dense(gpu.st->native_handle(), d_x.dev_ptr(), wg, d_gf.dev_ptr(), d_ws.dev_ptr(), 4u, true, 4u);
        launch_exl3_w4a8_dense(gpu.st->native_handle(), d_x.dev_ptr(), wu, d_uf.dev_ptr(), d_ws.dev_ptr(), 4u, true, 4u);
        launch_exl3_w4a8_shared_gate_up(gpu.st->native_handle(), d_x.dev_ptr(), wg, wu, d_gi.dev_ptr(),
                                        d_mid1.dev_ptr(), d_sg.dev_ptr(), d_ws.dev_ptr(), 1u);
        sync();
        const auto m1_ref = dl<uint16_t>(d_mid1.view(), I);
        const auto g_ref  = dl<float>(d_gf.view(), 4u * I);
        const auto u_ref  = dl<float>(d_uf.view(), 4u * I);

        for (uint32_t M : {1u, 2u, 4u}) {
            launch_exl3_w4a8_shared_gate_up(gpu.st->native_handle(), d_x.dev_ptr(), wg, wu, d_gi.dev_ptr(),
                                            d_mid.dev_ptr(), d_sg.dev_ptr(), d_ws.dev_ptr(), M);
            sync();
            const auto g_mid = dl<uint16_t>(d_mid.view(), static_cast<size_t>(M) * I);
            const auto g_sg  = dl<float>(d_sg.view(), M);
            size_t row0_diff = 0;
            for (uint32_t i = 0u; i < I; ++i) {
                if (g_mid[i] != m1_ref[i]) ++row0_diff;
            }
            CHECK(row0_diff == 0);
            double max_mid_err = 0.0, max_sg_err = 0.0;
            for (uint32_t m = 0u; m < M; ++m) {
                double dot = 0.0;
                for (uint32_t k = 0u; k < K; ++k) dot += static_cast<double>(b2f(x[m * K + k])) * b2f(ginp[k]);
                const double sig = 1.0 / (1.0 + std::exp(-dot));
                max_sg_err = std::max(max_sg_err, std::fabs(g_sg[m] - sig));
                for (uint32_t i = 0u; i < I; ++i) {
                    const float gv = g_ref[m * I + i], uv = u_ref[m * I + i];
                    const float want = (gv / (1.0f + std::exp(-gv))) * uv;
                    const float gotv = b2f(g_mid[m * I + i]);
                    max_mid_err = std::max<double>(max_mid_err, std::fabs(gotv - want) / std::max(std::fabs(want), 1e-2f));
                }
            }
            CHECK(max_sg_err < 1e-4);
            CHECK(max_mid_err < 2e-2);
        }
        std::printf("  ok   w4a8_shared_gate_up (4,%u) M=1,2,4 0-bit-diff vs M=1\n", k_up);
    }

    // 2. Routed MoE (`sdot4` M=1,3 vs grouped WMMA M=4,16,64 + forced int32 overflow replay)
    auto run_moe_case = [&](uint32_t E, uint32_t topk, uint32_t K, uint32_t I, uint32_t N,
                            uint32_t kgb, uint32_t kub, uint32_t kdb, double x_scale, double wt_scale,
                            bool expect_ovf) {
        constexpr uint32_t M_max = 64u;
        const size_t e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kgb);
        const size_t e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kub);
        const size_t e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kdb);

        std::vector<int16_t> tg(E * e_tr_g), tu(E * e_tr_u), td(E * e_tr_d);
        std::vector<uint16_t> gsuh(E * K), usuh(E * K), dsuh(E * I);
        std::vector<uint16_t> gsvh(E * I), usvh(E * I), dsvh(E * N);
        std::vector<std::vector<double>> wg_eff(E), wu_eff(E), wd_eff(E);
        for (uint32_t e = 0u; e < E; ++e) {
            auto tge = rand_trellis(r, K, I, kgb), tue = rand_trellis(r, K, I, kub), tde = rand_trellis(r, I, N, kdb);
            auto gs0 = rand_f16_signs(r, K), us0 = rand_f16_signs(r, K), ds0 = rand_f16_signs(r, I);
            auto gv0 = rand_f16_scales(r, I, 0.05, 0.18), uv0 = rand_f16_scales(r, I, 0.05, 0.18);
            auto dv0 = rand_f16_scales(r, N, expect_ovf ? 0.8 : 0.05, expect_ovf ? 1.5 : 0.18);
            std::copy(tge.begin(), tge.end(), tg.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
            std::copy(tue.begin(), tue.end(), tu.begin() + static_cast<ptrdiff_t>(e * e_tr_u));
            std::copy(tde.begin(), tde.end(), td.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
            std::copy(gs0.begin(), gs0.end(), gsuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(us0.begin(), us0.end(), usuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(ds0.begin(), ds0.end(), dsuh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(gv0.begin(), gv0.end(), gsvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(uv0.begin(), uv0.end(), usvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(dv0.begin(), dv0.end(), dsvh.begin() + static_cast<ptrdiff_t>(e * N));

            std::vector<double> dg_d, du_d, dd_d;
            decode_trellis_matrix_cpu(tge, K, I, kgb, nullptr, &dg_d);
            decode_trellis_matrix_cpu(tue, K, I, kub, nullptr, &du_d);
            decode_trellis_matrix_cpu(tde, I, N, kdb, nullptr, &dd_d);
            wg_eff[e] = compute_w_eff_cpu(dg_d, gs0.data(), gv0.data(), K, I);
            wu_eff[e] = compute_w_eff_cpu(du_d, us0.data(), uv0.data(), K, I);
            wd_eff[e] = compute_w_eff_cpu(dd_d, ds0.data(), dv0.data(), I, N);
        }

        const auto x = rand_bf16(r, static_cast<size_t>(M_max) * K, x_scale);
        std::vector<int32_t> ids(M_max * topk);
        std::vector<float>   wts(M_max * topk);
        for (uint32_t m = 0u; m < M_max; ++m) {
            for (uint32_t k = 0u; k < topk; ++k) {
                ids[m * topk + k] = static_cast<int32_t>((m * 3u + k * 5u) % E);
                wts[m * topk + k] = static_cast<float>((1.0 / double(topk)) * wt_scale);
            }
        }

        DeviceBuffer d_tg = dup(tg), d_tu = dup(tu), d_td = dup(td);
        DeviceBuffer d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
        DeviceBuffer d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
        DeviceBuffer d_x = dup(x), d_ids = dup(ids), d_wts = dup(wts);

        Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, kgb};
        Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, kub};
        Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, kdb};
        DeviceBuffer d_ws = dalloc(exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N));
        DeviceBuffer d_y  = dalloc(static_cast<uint64_t>(M_max) * N * 4u);
        DeviceBuffer d_y1 = dalloc(static_cast<uint64_t>(N) * 4u);

        // FP64 reference over M <= 16 (fast)
        auto compute_ref = [&](uint32_t M) {
            std::vector<double> ref(static_cast<size_t>(M) * N, 0.0);
            std::vector<double> gh(I), uh(I);
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t tk = 0u; tk < topk; ++tk) {
                    const uint32_t e = static_cast<uint32_t>(ids[m * topk + tk]);
                    for (uint32_t i = 0u; i < I; ++i) {
                        double gs = 0.0, us = 0.0;
                        for (uint32_t k = 0u; k < K; ++k) {
                            const double xv = b2f(x[m * K + k]);
                            gs += xv * wg_eff[e][k * I + i];
                            us += xv * wu_eff[e][k * I + i];
                        }
                        const double act = (gs / (1.0 + std::exp(-gs))) * us;
                        gh[i] = act;
                    }
                    const double w = wts[m * topk + tk];
                    for (uint32_t n = 0u; n < N; ++n) {
                        double ds = 0.0;
                        for (uint32_t i = 0u; i < I; ++i) ds += gh[i] * wd_eff[e][i * N + n];
                        ref[m * N + n] += w * ds;
                    }
                }
            }
            return ref;
        };

        const std::vector<uint32_t> batch_ms = expect_ovf ? std::vector<uint32_t>{1u, 8u}
                                                          : std::vector<uint32_t>{1u, 3u, 4u, 16u, 64u};
        std::vector<uint32_t> m1_bits(N, 0u);
        launch_exl3_w4a8_moe_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(),
                                     gv, uv, dv, d_y1.dev_ptr(), d_ws.dev_ptr(), 1u, topk, true, 4u);
        sync();
        m1_bits = dl<uint32_t>(d_y1.view(), N);

        for (uint32_t M : batch_ms) {
            launch_exl3_w4a8_moe_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(),
                                         gv, uv, dv, d_y.dev_ptr(), d_ws.dev_ptr(), M, topk, true, 4u);
            sync();
            const auto g = dl<float>(d_y.view(), static_cast<size_t>(M) * N);
            size_t row0_diff = 0, nonfinite = 0;
            float  max_abs   = 0.0f;
            for (uint32_t c = 0u; c < N; ++c) {
                if (f32_bits(g[c]) != m1_bits[c]) ++row0_diff;
            }
            for (float v : g) {
                if (!std::isfinite(v)) ++nonfinite;
                else max_abs = std::max(max_abs, std::fabs(v));
            }
            CHECK(nonfinite == 0);
            CHECK(row0_diff == 0);
            if (expect_ovf) CHECK(max_abs > 16384.0f);
            if (M <= 16u) {
                const auto   ref = compute_ref(M);
                const double rl  = rel_l2(g.data(), ref.data(), ref.size());
                CHECK(rl < 0.035);
                std::printf("  ok   w4a8_moe E=%u k=%u (%u/%u/%u) M=%-2u %s rel_l2=%.5f max=%.1f row0_diff=%zu\n",
                            E, topk, kgb, kub, kdb, M, expect_ovf ? "OVF" : "norm", rl, max_abs, row0_diff);
            }
        }
    };

    run_moe_case(16u, 4u, 512u, 512u, 512u, 4u, 4u, 4u, 0.85, 1.0, false);
    run_moe_case(32u, 8u, 512u, 512u, 512u, 5u, 4u, 5u, 0.85, 1.0, false);
    run_moe_case(16u, 4u, 512u, 512u, 512u, 4u, 4u, 4u, 16.0, 8.0, true);
}

// ============================================================================
// [9c-4] W4A8 MoE BM=128 + rot_quant_2048 (K=2048, I=512, N=2048, 0-bit-diff vs BM=64 & M=1 SIMT)
// ============================================================================
void test_exl3_w4a8_moe_bm128_and_rot2048_9c4() {
    std::printf("[9c-4] W4A8 MoE BM=128 + rot_quant_2048 (K=2048, I=512, N=2048, 0-bit-diff)...\n");
    Rng r(9304);

    auto run_case = [&](uint32_t kgb, uint32_t kub, uint32_t kdb, bool expect_ovf) {
        const uint32_t E = 4u, topk = 4u, K = 2048u, I = 512u, N = 2048u, M_max = 193u;
        const size_t e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kgb);
        const size_t e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kub);
        const size_t e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kdb);

        std::vector<int16_t>  tg(E * e_tr_g), tu(E * e_tr_u), td(E * e_tr_d);
        std::vector<uint16_t> gsuh(E * K), usuh(E * K), dsuh(E * I);
        std::vector<uint16_t> gsvh(E * I), usvh(E * I), dsvh(E * N);
        for (uint32_t e = 0u; e < E; ++e) {
            auto tge = rand_trellis(r, K, I, kgb), tue = rand_trellis(r, K, I, kub), tde = rand_trellis(r, I, N, kdb);
            auto gs0 = rand_f16_signs(r, K), us0 = rand_f16_signs(r, K), ds0 = rand_f16_signs(r, I);
            auto gv0 = rand_f16_scales(r, I, 0.04, 0.14), uv0 = rand_f16_scales(r, I, 0.04, 0.14);
            auto dv0 = rand_f16_scales(r, N, expect_ovf ? 0.9 : 0.04, expect_ovf ? 1.6 : 0.14);
            std::copy(tge.begin(), tge.end(), tg.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
            std::copy(tue.begin(), tue.end(), tu.begin() + static_cast<ptrdiff_t>(e * e_tr_u));
            std::copy(tde.begin(), tde.end(), td.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
            std::copy(gs0.begin(), gs0.end(), gsuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(us0.begin(), us0.end(), usuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(ds0.begin(), ds0.end(), dsuh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(gv0.begin(), gv0.end(), gsvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(uv0.begin(), uv0.end(), usvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(dv0.begin(), dv0.end(), dsvh.begin() + static_cast<ptrdiff_t>(e * N));
        }

        const auto           x = rand_bf16(r, static_cast<size_t>(M_max) * K, expect_ovf ? 16.0 : 0.75);
        std::vector<int32_t> ids(M_max * topk);
        std::vector<float>   wts(M_max * topk);
        // Uneven routing: expert 0 gets 1 row, expert 1 gets 17 rows, expert 2 gets 127 rows, expert 3 gets rest.
        uint32_t p = 0u;
        auto push_pair = [&](int32_t e, uint32_t m, uint32_t k) {
            ids[p] = e;
            wts[p] = expect_ovf ? 8.0f : (0.1f + 0.05f * static_cast<float>((m + k) % 4u));
            ++p;
        };
        for (uint32_t m = 0u; m < M_max; ++m) {
            for (uint32_t k = 0u; k < topk; ++k) {
                int32_t e = 3;
                if (p == 0u) e = 0;
                else if (p <= 17u) e = 1;
                else if (p <= 144u) e = 2;
                push_pair(e, m, k);
            }
        }

        DeviceBuffer d_tg = dup(tg), d_tu = dup(tu), d_td = dup(td);
        DeviceBuffer d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
        DeviceBuffer d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
        DeviceBuffer d_x = dup(x), d_ids = dup(ids), d_wts = dup(wts);

        Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, kgb};
        Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, kub};
        Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, kdb};
        DeviceBuffer     d_ws   = dalloc(exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N));
        DeviceBuffer     d_y64  = dalloc(static_cast<uint64_t>(M_max) * N * 4u);
        DeviceBuffer     d_y128 = dalloc(static_cast<uint64_t>(M_max) * N * 4u);
        DeviceBuffer     d_y1   = dalloc(static_cast<uint64_t>(N) * 4u);

        exl3_w4a8_moe_set_bm128_override_for_test(0);
        launch_exl3_w4a8_moe_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(),
                                     gv, uv, dv, d_y1.dev_ptr(), d_ws.dev_ptr(), 1u, topk, true, 4u);
        sync();
        const auto m1_bits = dl<uint32_t>(d_y1.view(), N);

        exl3_w4a8_moe_set_noatomic_override_for_test(0);
        for (uint32_t M : expect_ovf ? std::vector<uint32_t>{64u, 193u} : std::vector<uint32_t>{64u, 128u, 193u}) {
            exl3_w4a8_moe_set_bm128_override_for_test(0);
            launch_exl3_w4a8_moe_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(),
                                         gv, uv, dv, d_y64.dev_ptr(), d_ws.dev_ptr(), M, topk, true, 4u);
            sync();
            exl3_w4a8_moe_set_bm128_override_for_test(64);
            launch_exl3_w4a8_moe_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(),
                                         gv, uv, dv, d_y128.dev_ptr(), d_ws.dev_ptr(), M, topk, true, 4u);
            sync();

            const auto y64  = dl<float>(d_y64.view(), static_cast<size_t>(M) * N);
            const auto y128 = dl<float>(d_y128.view(), static_cast<size_t>(M) * N);
            size_t     diff = 0u, row0_diff = 0u, nonfinite = 0u;
            for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i) {
                if (!std::isfinite(y128[i])) ++nonfinite;
                if (f32_bits(y64[i]) != f32_bits(y128[i])) ++diff;
            }
            for (uint32_t c = 0u; c < N; ++c) {
                if (f32_bits(y128[c]) != m1_bits[c]) ++row0_diff;
            }
            CHECK(nonfinite == 0);
            CHECK(diff == 0);
            CHECK(row0_diff == 0);
            std::printf("  ok   w4a8_moe_bm128 (%u/%u/%u) M=%-3u %s diff_vs_bm64=%zu row0_diff=%zu nonfinite=%zu\n",
                        kgb, kub, kdb, M, expect_ovf ? "OVF" : "norm", diff, row0_diff, nonfinite);
        }
    };

    run_case(4u, 4u, 4u, false);
    run_case(5u, 4u, 5u, false);
    run_case(4u, 4u, 4u, true);
    exl3_w4a8_moe_set_bm128_override_for_test(-1);
    exl3_w4a8_moe_set_noatomic_override_for_test(-1);
}

// ============================================================================
// [9d-1] EXL3 FP8 hipBLASLt prefill pipeline (KB in {4,5,8}, multi-chunk ldc=N, F32 & BF16 out)
// ============================================================================
void test_exl3_fp8_prefill_9d1() {
    std::printf("[9d-1] EXL3 FP8 hipBLASLt prefill (K_BITS in {4,5,8}, M in {257,512}, F32 & BF16 out)...\n");
    Rng               r(9401);
    HipBlasLtContext& blt = gpu.dev->blaslt();

    struct CaseSpec {
        uint32_t M, K, N, chunk_n;
    };
    const CaseSpec specs[] = {
        {257u, 2048u, 512u, 512u},
        {512u, 2048u, 2048u, 1024u},
    };

    for (uint32_t kb : {4u, 5u, 8u}) {
        for (const CaseSpec& sp : specs) {
            const uint32_t M = sp.M, K = sp.K, N = sp.N, chunk_n = sp.chunk_n;
            const auto     tr  = rand_trellis(r, K, N, kb);
            const auto     suh = rand_f16_signs(r, K);
            const auto     svh = rand_f16_scales(r, N, 0.04, 0.14);
            const auto     x   = rand_bf16(r, static_cast<size_t>(M) * K, 1.0);

            DeviceBuffer   d_tr   = dup(tr);
            DeviceBuffer   d_suh  = dup(suh);
            DeviceBuffer   d_svh  = dup(svh);
            DeviceBuffer   d_x    = dup(x);
            Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, kb};

            DeviceBuffer d_xrot = dalloc(static_cast<uint64_t>(16u) * K * 2u);
            DeviceBuffer d_yref = dalloc(static_cast<uint64_t>(M) * N * 4u);
            for (uint32_t m0 = 0u; m0 < M; m0 += 16u) {
                const uint32_t cm = std::min(16u, M - m0);
                launch_exl3_gemv_mr(gpu.st->native_handle(),
                                    static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(m0) * K * 2u, wv,
                                    static_cast<uint8_t*>(d_yref.dev_ptr()) + uint64_t(m0) * N * 4u, cm,
                                    /*out_is_f32=*/true, d_xrot.dev_ptr(), nullptr);
            }
            sync();
            const auto          ref_f32 = dl<float>(d_yref.view(), static_cast<size_t>(M) * N);
            std::vector<double> ref_d(ref_f32.begin(), ref_f32.end());

            DeviceBuffer d_afp8 = dalloc(static_cast<uint64_t>(M) * K);
            DeviceBuffer d_asc  = dalloc(static_cast<uint64_t>(M) * 4u);
            DeviceBuffer d_wfp8 = dalloc(static_cast<uint64_t>(K) * chunk_n);
            DeviceBuffer d_wsc  = dalloc(static_cast<uint64_t>(chunk_n) * 8u);  // w_scale[cn] + amax staging[cn]
            DeviceBuffer d_one  = dup(std::vector<float>{1.0f});

            for (bool f32_out : {true, false}) {
                DeviceBuffer d_out = dalloc(static_cast<uint64_t>(M) * N * (f32_out ? 4u : 2u));
                void*        st    = gpu.st->native_handle();
                launch_exl3_had_quant_fp8(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_afp8.dev_ptr(), d_asc.dev_ptr(), M, K,
                                          true);
                for (uint32_t n0 = 0u; n0 < N; n0 += chunk_n) {
                    const uint32_t cn      = std::min(chunk_n, N - n0);
                    const uint64_t c_elems = uint64_t(M - 1u) * N + cn;
                    launch_exl3_reconstruct_fp8_tn(st, wv, d_wfp8.dev_ptr(), n0, cn, d_wsc.dev_ptr());
                    const DeviceView wv_sl = d_wfp8.view().slice(0, uint64_t(K) * cn);
                    const DeviceView w_sc  = d_wsc.view().slice(0, uint64_t(cn) * 4u);
                    if (f32_out) {
                        CHECK_OK(blt.gemm_fp8_to_f32(*gpu.st, d_afp8.view(), wv_sl, d_one.view(), d_one.view(),
                                                     d_out.view().slice(uint64_t(n0) * 4u, c_elems * 4u), M, cn, K,
                                                     false, true, 1.0f, 0.0f, N));
                        launch_exl3_had128_out_f32_scaled_inplace(
                            st, static_cast<uint8_t*>(d_out.dev_ptr()) + uint64_t(n0) * 4u, d_asc.dev_ptr(),
                            static_cast<const uint8_t*>(d_svh.dev_ptr()) + uint64_t(n0) * 2u, M, cn, d_wsc.dev_ptr(),
                            N);
                    } else {
                        CHECK_OK(blt.gemm_fp8_to_bf16(*gpu.st, d_afp8.view(), wv_sl, d_asc.view(), w_sc,
                                                      d_out.view().slice(uint64_t(n0) * 2u, c_elems * 2u), M, cn, K,
                                                      false, true, 1.0f, 0.0f, N));
                    }
                }
                if (!f32_out) {
                    launch_exl3_had128_out_bf16_inplace(st, d_out.dev_ptr(), d_svh.dev_ptr(), M, N);
                }
                sync();

                size_t nonfinite = 0u;
                double rl        = 0.0;
                if (f32_out) {
                    const auto got = dl<float>(d_out.view(), static_cast<size_t>(M) * N);
                    for (float v : got) {
                        if (!std::isfinite(v)) ++nonfinite;
                    }
                    rl = rel_l2_f32(got, ref_d);
                } else {
                    const auto got = dl<uint16_t>(d_out.view(), static_cast<size_t>(M) * N);
                    for (uint16_t u : got) {
                        if (!std::isfinite(b2f(u))) ++nonfinite;
                    }
                    rl = rel_l2_bf16(got, ref_d);
                }
                CHECK(nonfinite == 0u);
                // Theoretical E4M3 quantization noise floor is ~0.02652 per tensor, so E4M3xE4M3 floor is sqrt(2)*0.02652 = 0.03750.
                CHECK(rl < 0.045);
                std::printf("  ok   exl3_fp8_prefill KB=%u M=%-3u K=%u N=%-4u chunk=%-4u %s rel_l2=%.5f nonfinite=%zu\n",
                            kb, M, K, N, chunk_n, f32_out ? "F32 " : "BF16", rl, nonfinite);
            }
        }
    }
}

// ============================================================================
// [9e-hs] HeadScreen kHsCandCap=4096: M=1/M=16 0-bit-diff argmax, wide-candidate row, no fallback overflow
// ============================================================================
void test_exl3_head_screen_9e() {
    std::printf("[9e-hs] EXL3 HeadScreen cand cap 4096 (M in {1,16}, wide-candidate row, no fallback)...\n");
    Rng r(9099);
    constexpr uint32_t V = 4096u, K = 2048u, M_max = 16u, chunk_n = 2048u, k_bits = 8u;
    const auto tr  = rand_trellis(r, K, V, k_bits);
    const auto suh = rand_f16_signs(r, K);
    const auto svh = rand_f16_scales(r, V, 0.05, 0.06); // near-uniform column scales -> flat logit spread
    auto       x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.5);
    // Row 5: a few huge channels + tiny bulk -> coarse int8 quantisation, large ex_margin vs logit spread
    // (drives cand_cnt far above 2048 on a V=4096 head when the bound is loose).
    for (uint32_t k = 0u; k < K; ++k) x[5u * K + k] = f2b(b2f(x[5u * K + k]) * 0.02f);
    for (uint32_t oc = 0u; oc < 4u; ++oc) x[5u * K + oc * 509u] = f2b(((oc & 1u) ? -1.0f : 1.0f) * 60.0f);
    // Row 9: exact duplicate of row 8 (tie handling must match the reference lowest-id-wins rule)
    std::copy(x.begin() + 8u * K, x.begin() + 9u * K, x.begin() + 9u * K);

    DeviceBuffer d_tr  = dup(tr);
    DeviceBuffer d_suh = dup(suh);
    DeviceBuffer d_svh = dup(svh);
    DeviceBuffer d_x   = dup(x);
    Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, V, k_bits};

    const auto sz = exl3_hs_table_sizes(V, K);
    DeviceBuffer d_chunk = dalloc(static_cast<uint64_t>(K) * chunk_n * 2u);
    DeviceBuffer d_q4    = dalloc(sz.q4_bytes);
    DeviceBuffer d_gs    = dalloc(sz.gscale_bytes);
    DeviceBuffer d_beta  = dalloc(sz.beta_bytes);
    DeviceBuffer d_srow  = dalloc(sz.srow_bytes);
    DeviceBuffer d_wl2   = dalloc(sz.wl2_bytes);
    DeviceBuffer d_ws    = dalloc(exl3_hs_workspace_bytes(M_max, V));
    DeviceBuffer d_xrot  = dalloc(static_cast<uint64_t>(M_max) * K * 2u);
    DeviceBuffer d_ref   = dalloc(static_cast<uint64_t>(M_max) * V * 4u);
    DeviceBuffer d_ids   = dalloc(static_cast<uint64_t>(M_max) * 4u);
    DeviceBuffer d_vals  = dalloc(static_cast<uint64_t>(M_max) * 4u);

    launch_exl3_hs_build(gpu.st->native_handle(), wv, d_chunk.dev_ptr(), chunk_n, d_q4.dev_ptr(),
                         d_gs.dev_ptr(), d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr());
    launch_exl3_gemv_mr(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref.dev_ptr(), M_max, true,
                        d_xrot.dev_ptr(), nullptr);
    sync();
    const auto ref_logits = dl<float>(d_ref.view(), static_cast<size_t>(M_max) * V);

    uint32_t max_cand = 0u;
    for (uint32_t M : {1u, 16u}) {
        CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(M) * 4u));
        CHECK_OK(gpu.st->memset_async(d_vals.view(), 0x00, static_cast<uint64_t>(M) * 4u));
        launch_exl3_hs_pipeline(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_ws.dev_ptr(),
                                d_xrot.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M);
        sync();
        const auto g_id  = dl<int32_t>(d_ids.view(), M);
        const auto g_val = dl<float>(d_vals.view(), M);
        size_t bad = 0;
        for (uint32_t m = 0u; m < M; ++m) {
            Exl3HsRowStats st{};
            exl3_hs_read_row_stats(gpu.st->native_handle(), d_ws.dev_ptr(), V, m, &st);
            max_cand = std::max(max_cand, st.cand_cnt);
            // Up to the 4096 cap the rescore path must complete without the full-vocab fallback.
            if (st.need_fb != 0u || st.late_fb != 0u || st.cand_cnt > 4096u) {
                std::fprintf(stderr, "  [9e-hs M=%u m=%u] fallback/overflow cand=%u need=%u late=%u\n",
                             M, m, st.cand_cnt, st.need_fb, st.late_fb);
                ++bad;
            }
            int32_t best_id = -1;
            float   best_v  = -std::numeric_limits<float>::infinity();
            for (uint32_t v = 0u; v < V; ++v) {
                const float lv = ref_logits[static_cast<size_t>(m) * V + v];
                if (std::isfinite(lv) && (best_id < 0 || lv > best_v)) {
                    best_id = static_cast<int32_t>(v);
                    best_v  = lv;
                }
            }
            if (g_id[m] != best_id || f32_bits(g_val[m]) != f32_bits(best_v)) {
                std::fprintf(stderr, "  [9e-hs M=%u m=%u] got (%d, %g) want (%d, %g)\n", M, m, g_id[m], g_val[m],
                             best_id, best_v);
                ++bad;
            }
        }
        CHECK(bad == 0);
    }
    std::printf("  ok   EXL3 HeadScreen 9e (V=%u, K=%u, max_cand=%u, 0 fallbacks, 0-bit-diff)\n", V, K, max_cand);
}

// ============================================================================
// [10a-2] 2-bit HeadScreen top-16 (DFlash2) & multi-row (M=2..16) 0-bit-diff
// ============================================================================
void test_exl3_head_screen_2bit_10a2() {
    std::printf("[10a-2] EXL3 2-bit HeadScreen top-16 & M=2..16 exact pipeline (0-bit-diff)...\n");
    Rng                r(1002);
    constexpr uint32_t V = 4096u, K = 2048u, M_max = 16u, chunk_n = 2048u, k_bits = 4u;
    const auto         tr  = rand_trellis(r, K, V, k_bits);
    const auto         suh = rand_f16_signs(r, K);
    const auto         svh = rand_f16_scales(r, V, 0.04, 0.14);
    const auto         x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);

    DeviceBuffer   d_tr  = dup(tr);
    DeviceBuffer   d_suh = dup(suh);
    DeviceBuffer   d_svh = dup(svh);
    DeviceBuffer   d_x   = dup(x);
    Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, V, k_bits};

    const auto   sz  = exl3_hs_table_sizes(V, K);
    const auto   sz2 = exl3_hs2_table_sizes(V, K);
    DeviceBuffer d_chunk = dalloc(static_cast<uint64_t>(K) * chunk_n * 2u);
    DeviceBuffer d_q4    = dalloc(sz.q4_bytes);
    DeviceBuffer d_gs    = dalloc(sz.gscale_bytes);
    DeviceBuffer d_beta  = dalloc(sz.beta_bytes);
    DeviceBuffer d_srow  = dalloc(sz.srow_bytes);
    DeviceBuffer d_wl2   = dalloc(sz.wl2_bytes);
    DeviceBuffer d_q2    = dalloc(sz2.q2_bytes);
    DeviceBuffer d_beta2 = dalloc(sz2.beta_bytes);
    DeviceBuffer d_ws    = dalloc(exl3_hs_workspace_bytes(M_max, V));
    DeviceBuffer d_xrot  = dalloc(static_cast<uint64_t>(M_max) * K * 2u);
    DeviceBuffer d_ref   = dalloc(static_cast<uint64_t>(M_max) * V * 4u);
    DeviceBuffer d_ids   = dalloc(static_cast<uint64_t>(M_max) * 16u * 4u);
    DeviceBuffer d_vals  = dalloc(static_cast<uint64_t>(M_max) * 16u * 4u);

    launch_exl3_hs_build(gpu.st->native_handle(), wv, d_chunk.dev_ptr(), chunk_n, d_q4.dev_ptr(), d_gs.dev_ptr(),
                         d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_q2.dev_ptr(), d_beta2.dev_ptr());
    launch_exl3_gemv_mr(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref.dev_ptr(), M_max, true, d_xrot.dev_ptr(),
                        nullptr);
    sync();
    const auto ref_logits = dl<float>(d_ref.view(), static_cast<size_t>(M_max) * V);

    // 1. Top-16 2-bit screen (rescore values must be exact EXL3 logits, descending)
    for (uint32_t M : {1u, 8u, 16u}) {
        exl3_hs_set_mode_override_for_test(1, -1);
        launch_exl3_hs_top16_wmma(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                  d_srow.dev_ptr(), d_ws.dev_ptr(), d_xrot.dev_ptr(), d_ids.dev_ptr(),
                                  d_vals.dev_ptr(), M, d_q2.dev_ptr());
        sync();
        const auto ids  = dl<int32_t>(d_ids.view(), static_cast<size_t>(M) * 16u);
        const auto vals = dl<float>(d_vals.view(), static_cast<size_t>(M) * 16u);
        size_t     bad  = 0u;
        size_t     top1_hits = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            int32_t best_id = -1;
            float   best_v  = -std::numeric_limits<float>::infinity();
            for (uint32_t v = 0u; v < V; ++v) {
                const float lv = ref_logits[static_cast<size_t>(m) * V + v];
                if (std::isfinite(lv) && (best_id < 0 || lv > best_v)) {
                    best_id = static_cast<int32_t>(v);
                    best_v  = lv;
                }
            }
            if (ids[m * 16u] == best_id) ++top1_hits;
            for (uint32_t k = 0u; k < 16u; ++k) {
                const int32_t id = ids[m * 16u + k];
                const float   v  = vals[m * 16u + k];
                if (id < 0 || static_cast<uint32_t>(id) >= V || !std::isfinite(v)) {
                    ++bad;
                    continue;
                }
                if (f32_bits(v) != f32_bits(ref_logits[static_cast<size_t>(m) * V + id])) ++bad;
                if (k > 0u && v > vals[m * 16u + k - 1u]) ++bad;
            }
        }
        CHECK(bad == 0u);
        CHECK(top1_hits * 2u >= M);
        std::printf("  ok   hs_top16_2bit M=%-2u top1_hits=%zu/%u exact_rescore_bad=%zu\n", M, top1_hits, M, bad);
    }

    // 2. Multi-row 2-bit HeadScreen pipeline (`MAGNETO_EXL3_HS_2BIT_MULTI=1`): exact 0-bit-diff argmax
    exl3_hs_set_mode_override_for_test(-1, 1);
    for (uint32_t M : {2u, 4u, 8u, 16u}) {
        CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(M) * 4u));
        CHECK_OK(gpu.st->memset_async(d_vals.view(), 0x00, static_cast<uint64_t>(M) * 4u));
        launch_exl3_hs_pipeline(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_ws.dev_ptr(), d_xrot.dev_ptr(),
                                d_ids.dev_ptr(), d_vals.dev_ptr(), M, d_q2.dev_ptr(), d_beta2.dev_ptr());
        sync();
        const auto g_id  = dl<int32_t>(d_ids.view(), M);
        const auto g_val = dl<float>(d_vals.view(), M);
        size_t     bad   = 0u;
        uint32_t   max_cand = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            Exl3HsRowStats st{};
            exl3_hs_read_row_stats(gpu.st->native_handle(), d_ws.dev_ptr(), V, m, &st);
            max_cand = std::max(max_cand, st.cand_cnt);
            int32_t best_id = -1;
            float   best_v  = -std::numeric_limits<float>::infinity();
            for (uint32_t v = 0u; v < V; ++v) {
                const float lv = ref_logits[static_cast<size_t>(m) * V + v];
                if (std::isfinite(lv) && (best_id < 0 || lv > best_v)) {
                    best_id = static_cast<int32_t>(v);
                    best_v  = lv;
                }
            }
            if (g_id[m] != best_id || f32_bits(g_val[m]) != f32_bits(best_v)) ++bad;
        }
        CHECK(bad == 0u);
        std::printf("  ok   hs_multi_2bit M=%-2u max_cand=%u 0-bit-diff=PASS\n", M, max_cand);
    }
    exl3_hs_set_mode_override_for_test(-1, -1);
}

// ============================================================================
// [10a-3] Fused Shared Expert M=5..16 & 1-WG Dedup Single-Read MoE M=2..8
// ============================================================================
void test_exl3_w4a8_shared16_and_dedup_moe_10a3() {
    std::printf("[10a-3] EXL3 W4A8 shared gate+up M=5..16 & 1-WG dedup MoE M=2..8 (0-bit-diff)...\n");
    Rng r(1003);

    // 1. Shared gate+up M=5..16 (0-bit-diff vs M=1..16 row-by-row)
    for (uint32_t k_up : {4u, 5u}) {
        constexpr uint32_t K = 2048u, I = 512u, M_max = 16u;
        const auto         tg   = rand_trellis(r, K, I, 4u);
        const auto         tu   = rand_trellis(r, K, I, k_up);
        const auto         gsuh = rand_f16_signs(r, K), usuh = rand_f16_signs(r, K);
        const auto         gsvh = rand_f16_scales(r, I, 0.04, 0.16), usvh = rand_f16_scales(r, I, 0.04, 0.16);
        const auto         x    = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.8);
        const auto         ginp = rand_bf16(r, K, 0.3);

        DeviceBuffer   d_tg = dup(tg), d_tu = dup(tu);
        DeviceBuffer   d_gs = dup(gsuh), d_us = dup(usuh), d_gv = dup(gsvh), d_uv = dup(usvh);
        DeviceBuffer   d_x  = dup(x), d_gi = dup(ginp);
        Exl3LinearView wg{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), K, I, 4u};
        Exl3LinearView wu{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), K, I, k_up};

        DeviceBuffer d_ws   = dalloc(exl3_w4a8_dense_ws_bytes(M_max, K, I));
        DeviceBuffer d_m1   = dalloc(static_cast<uint64_t>(M_max) * I * 2u);
        DeviceBuffer d_sg1  = dalloc(static_cast<uint64_t>(M_max) * 4u);
        DeviceBuffer d_mid  = dalloc(static_cast<uint64_t>(M_max) * I * 2u);
        DeviceBuffer d_sg   = dalloc(static_cast<uint64_t>(M_max) * 4u);

        for (uint32_t m = 0u; m < M_max; ++m) {
            launch_exl3_w4a8_shared_gate_up(gpu.st->native_handle(),
                                            static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(m) * K * 2u, wg, wu,
                                            d_gi.dev_ptr(),
                                            static_cast<uint8_t*>(d_m1.dev_ptr()) + uint64_t(m) * I * 2u,
                                            static_cast<uint8_t*>(d_sg1.dev_ptr()) + uint64_t(m) * 4u, d_ws.dev_ptr(),
                                            1u);
        }
        sync();
        const auto m1_ref = dl<uint16_t>(d_m1.view(), static_cast<size_t>(M_max) * I);
        const auto sg_ref = dl<float>(d_sg1.view(), M_max);

        for (uint32_t M : {5u, 8u, 16u}) {
            launch_exl3_w4a8_shared_gate_up(gpu.st->native_handle(), d_x.dev_ptr(), wg, wu, d_gi.dev_ptr(),
                                            d_mid.dev_ptr(), d_sg.dev_ptr(), d_ws.dev_ptr(), M);
            sync();
            const auto g_mid = dl<uint16_t>(d_mid.view(), static_cast<size_t>(M) * I);
            const auto g_sg  = dl<float>(d_sg.view(), M);
            size_t     diff_mid = 0u;
            double     max_sg   = 0.0;
            for (size_t i = 0u; i < static_cast<size_t>(M) * I; ++i) {
                if (g_mid[i] != m1_ref[i]) ++diff_mid;
            }
            for (uint32_t m = 0u; m < M; ++m) {
                max_sg = std::max<double>(max_sg, std::fabs(g_sg[m] - sg_ref[m]));
            }
            CHECK(diff_mid == 0u);
            CHECK(max_sg < 1e-6);
            std::printf("  ok   w4a8_shared_gate_up (4,%u) M=%-2u diff_vs_m1=%zu max_sg_diff=%.2e\n", k_up, M,
                        diff_mid, max_sg);
        }
    }

    // 2. 1-WG dedup single-read MoE M=2..8 (deliberately >4 duplicates of the same expert + overflow replay)
    auto run_dedup_case = [&](uint32_t kgb, uint32_t kub, uint32_t kdb, bool expect_ovf) {
        constexpr uint32_t E = 4u, topk = 8u, K = 2048u, I = 512u, N = 2048u, M_max = 8u;
        const size_t       e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kgb);
        const size_t       e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kub);
        const size_t       e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kdb);

        std::vector<int16_t>  tg(E * e_tr_g), tu(E * e_tr_u), td(E * e_tr_d);
        std::vector<uint16_t> gsuh(E * K), usuh(E * K), dsuh(E * I);
        std::vector<uint16_t> gsvh(E * I), usvh(E * I), dsvh(E * N);
        for (uint32_t e = 0u; e < E; ++e) {
            auto tge = rand_trellis(r, K, I, kgb), tue = rand_trellis(r, K, I, kub), tde = rand_trellis(r, I, N, kdb);
            auto gs0 = rand_f16_signs(r, K), us0 = rand_f16_signs(r, K), ds0 = rand_f16_signs(r, I);
            auto gv0 = rand_f16_scales(r, I, 0.05, 0.16), uv0 = rand_f16_scales(r, I, 0.05, 0.16);
            auto dv0 = rand_f16_scales(r, N, expect_ovf ? 0.9 : 0.05, expect_ovf ? 1.5 : 0.16);
            std::copy(tge.begin(), tge.end(), tg.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
            std::copy(tue.begin(), tue.end(), tu.begin() + static_cast<ptrdiff_t>(e * e_tr_u));
            std::copy(tde.begin(), tde.end(), td.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
            std::copy(gs0.begin(), gs0.end(), gsuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(us0.begin(), us0.end(), usuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(ds0.begin(), ds0.end(), dsuh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(gv0.begin(), gv0.end(), gsvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(uv0.begin(), uv0.end(), usvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(dv0.begin(), dv0.end(), dsvh.begin() + static_cast<ptrdiff_t>(e * N));
        }
        const auto x = rand_bf16(r, static_cast<size_t>(M_max) * K, expect_ovf ? 4.0 : 0.7);
        std::vector<int32_t> ids(M_max * topk);
        std::vector<float>   wts(M_max * topk);
        for (uint32_t p = 0u; p < M_max * topk; ++p) {
            // Bias heavily toward expert 0/1 so >4 pairs collide into multiple tiles of <=4, plus expert 2/3.
            ids[p] = static_cast<int32_t>((p % 5u == 0u) ? 2u : ((p % 7u == 0u) ? 3u : (p & 1u)));
            wts[p] = expect_ovf ? 12.0f : static_cast<float>(0.05 + 0.02 * (p & 3u));
        }

        DeviceBuffer     d_tg = dup(tg), d_tu = dup(tu), d_td = dup(td);
        DeviceBuffer     d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
        DeviceBuffer     d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
        DeviceBuffer     d_x  = dup(x), d_ids = dup(ids), d_wts = dup(wts);
        Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, kgb};
        Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, kub};
        Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, kdb};

        DeviceBuffer d_ws    = dalloc(exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N));
        DeviceBuffer d_yref  = dalloc(static_cast<uint64_t>(M_max) * N * 4u);
        DeviceBuffer d_yded  = dalloc(static_cast<uint64_t>(M_max) * N * 4u);

        for (uint32_t M : {2u, 4u, 7u, 8u}) {
            exl3_w4a8_moe_set_dedup_override_for_test(0);
            launch_exl3_w4a8_moe_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv,
                                         uv, dv, d_yref.dev_ptr(), d_ws.dev_ptr(), M, topk, true, 9u);
            sync();
            exl3_w4a8_moe_set_dedup_override_for_test(8);
            launch_exl3_w4a8_moe_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv,
                                         uv, dv, d_yded.dev_ptr(), d_ws.dev_ptr(), M, topk, true, 9u);
            sync();

            const auto yref = dl<float>(d_yref.view(), static_cast<size_t>(M) * N);
            const auto yded = dl<float>(d_yded.view(), static_cast<size_t>(M) * N);
            size_t     diff = 0u, nonfinite = 0u;
            for (size_t i = 0u; i < static_cast<size_t>(M) * N; ++i) {
                if (!std::isfinite(yded[i])) ++nonfinite;
                if (f32_bits(yded[i]) != f32_bits(yref[i])) ++diff;
            }
            CHECK(nonfinite == 0u);
            CHECK(diff == 0u);
            std::printf("  ok   w4a8_moe_dedup (%u/%u/%u) M=%-2u %s diff_vs_simt=%zu nonfinite=%zu\n", kgb, kub, kdb,
                        M, expect_ovf ? "OVF" : "norm", diff, nonfinite);
        }
    };

    run_dedup_case(4u, 4u, 4u, false);
    run_dedup_case(5u, 4u, 5u, false);
    run_dedup_case(4u, 4u, 4u, true);
    exl3_w4a8_moe_set_dedup_override_for_test(-1);
}

// ============================================================================
// [10b-1] Multi-row 2-bit HeadScreen (M=1..16, K<=2048 & K=4096 fallback) + mul24 (KB=6)
// ============================================================================
void test_exl3_hs_multi_2bit_and_mul24_10b1() {
    std::printf("[10b-1] EXL3 2-bit multi-row HeadScreen & EXL3-INT8 mul24 (KB=6)...\n");
    Rng r(10101);

    auto run_hs_case = [&](uint32_t V, uint32_t K, uint32_t k_bits, uint8_t cb, bool test_top16) {
        const uint32_t     M_max = 16u, chunk_n = std::min<uint32_t>(V, 2048u);
        const auto         tr  = rand_trellis(r, K, V, k_bits);
        const auto         suh = rand_f16_signs(r, K);
        const auto         svh = rand_f16_scales(r, V, 0.04, 0.14);
        const auto         x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);

        DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
        Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, V, k_bits, cb};
        CHECK(exl3_hs_view_supported(wv));

        const auto   sz  = exl3_hs_table_sizes(V, K);
        const auto   sz2 = exl3_hs2_table_sizes(V, K);
        DeviceBuffer d_chunk = dalloc(static_cast<uint64_t>(K) * chunk_n * 2u);
        DeviceBuffer d_q4    = dalloc(sz.q4_bytes);
        DeviceBuffer d_gs    = dalloc(sz.gscale_bytes);
        DeviceBuffer d_beta  = dalloc(sz.beta_bytes);
        DeviceBuffer d_srow  = dalloc(sz.srow_bytes);
        DeviceBuffer d_wl2   = dalloc(sz.wl2_bytes);
        DeviceBuffer d_q2    = dalloc(sz2.q2_bytes);
        DeviceBuffer d_beta2 = dalloc(sz2.beta_bytes);
        DeviceBuffer d_ws    = dalloc(exl3_hs_workspace_bytes(M_max, V));
        DeviceBuffer d_xrot  = dalloc(static_cast<uint64_t>(M_max) * K * 2u);
        DeviceBuffer d_ref   = dalloc(static_cast<uint64_t>(M_max) * V * 4u);
        DeviceBuffer d_ids   = dalloc(static_cast<uint64_t>(M_max) * 16u * 4u);
        DeviceBuffer d_vals  = dalloc(static_cast<uint64_t>(M_max) * 16u * 4u);

        launch_exl3_hs_build(gpu.st->native_handle(), wv, d_chunk.dev_ptr(), chunk_n, d_q4.dev_ptr(), d_gs.dev_ptr(),
                             d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_q2.dev_ptr(), d_beta2.dev_ptr());
        launch_exl3_gemv_mr(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref.dev_ptr(), M_max, true, d_xrot.dev_ptr(),
                            nullptr);
        sync();
        const auto ref_logits = dl<float>(d_ref.view(), static_cast<size_t>(M_max) * V);

        exl3_hs_set_mode_override_for_test(1, 1);
        for (uint32_t M : {1u, 2u, 4u, 8u, 16u}) {
            CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(M) * 4u));
            CHECK_OK(gpu.st->memset_async(d_vals.view(), 0x00, static_cast<uint64_t>(M) * 4u));
            launch_exl3_hs_pipeline(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                    d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_ws.dev_ptr(),
                                    d_xrot.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M, d_q2.dev_ptr(),
                                    d_beta2.dev_ptr());
            sync();
            const auto g_id  = dl<int32_t>(d_ids.view(), M);
            const auto g_val = dl<float>(d_vals.view(), M);
            size_t     bad = 0u, fb_cnt = 0u;
            uint32_t   max_cand = 0u;
            for (uint32_t m = 0u; m < M; ++m) {
                Exl3HsRowStats st{};
                exl3_hs_read_row_stats(gpu.st->native_handle(), d_ws.dev_ptr(), V, m, &st);
                max_cand = std::max(max_cand, st.cand_cnt);
                if (st.need_fb != 0u || st.late_fb != 0u) ++fb_cnt;
                int32_t best_id = -1;
                float   best_v  = -std::numeric_limits<float>::infinity();
                for (uint32_t v = 0u; v < V; ++v) {
                    const float lv = ref_logits[static_cast<size_t>(m) * V + v];
                    if (std::isfinite(lv) && (best_id < 0 || lv > best_v)) {
                        best_id = static_cast<int32_t>(v);
                        best_v  = lv;
                    }
                }
                if (g_id[m] != best_id || f32_bits(g_val[m]) != f32_bits(best_v)) ++bad;
            }
            CHECK(bad == 0u);
            if (K <= 2048u) CHECK(fb_cnt == 0u);
            std::printf("  ok   hs_2bit V=%u K=%u kb=%u cb=%u M=%-2u max_cand=%u fb=%zu 0-bit-diff\n", V, K, k_bits, cb, M,
                        max_cand, fb_cnt);
        }

        if (test_top16) {
            for (uint32_t M : {1u, 16u}) {
                launch_exl3_hs_top16_wmma(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                          d_srow.dev_ptr(), d_ws.dev_ptr(), d_xrot.dev_ptr(), d_ids.dev_ptr(),
                                          d_vals.dev_ptr(), M, d_q2.dev_ptr());
                sync();
                const auto ids  = dl<int32_t>(d_ids.view(), static_cast<size_t>(M) * 16u);
                const auto vals = dl<float>(d_vals.view(), static_cast<size_t>(M) * 16u);
                size_t     bad  = 0u;
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const int32_t id = ids[m * 16u + k];
                        const float   v  = vals[m * 16u + k];
                        if (id < 0 || static_cast<uint32_t>(id) >= V || !std::isfinite(v) ||
                            f32_bits(v) != f32_bits(ref_logits[static_cast<size_t>(m) * V + id]) ||
                            (k > 0u && v > vals[m * 16u + k - 1u])) {
                            ++bad;
                        }
                    }
                }
                CHECK(bad == 0u);
                std::printf("  ok   hs_top16_mul24 K=%u kb=%u cb=%u M=%-2u bad=%zu\n", K, k_bits, cb, M, bad);
            }
        }
        exl3_hs_set_mode_override_for_test(-1, -1);
    };

    run_hs_case(4096u, 2048u, 4u, kExl3CodebookMul1, false);
    run_hs_case(4096u, 2048u, 6u, kExl3CodebookMul24, true);
    run_hs_case(2048u, 4096u, 6u, kExl3CodebookMul24, false); // K > 2048 fallback path
}

// ============================================================================
// [12-3] 1-pass 2-bit IU8 WMMA multi-row HeadScreen (`k_exl3_hs_screen2_wmma`, M = 2..16):
//   1. exact parity: pipeline argmax (id, value) 0-bit-diff vs the full exact GEMV, for the 1-pass kernel (mode 1),
//      the legacy 2-bit kernel (mode 2) and the 4-bit screens (mode 0), with zero exact fallbacks;
//   2. bound A/B without the 4-bit refine filter: the candidate count of the 1-pass kernel tracks the legacy kernel
//      (a loose / broken upper bound would blow the shortlist up, a too-small one would break (1));
//   3. top-K parity: the top-16 path (top-240 approximate -> top-64 exact rescore -> top-16) is bit-identical
//      whichever multi-row mode is selected, every value is the exact logit, descending.
// Shapes: K = 2048 (G = 64: 4 full 16-group bias slices), K = 1152 (G = 36: 2 full slices + a 1-chunk slice) and
// K = 384 (G = 12: one partial slice ending on a k_half = 1 sub-chunk). 32 vocab rows carry a ~300x output scale so
// the head is peaked like a real lm_head (the 2-bit bound is vacuous on an unstructured random head), and rows
// 14 / 15 of `x` are one-hot per 128-column block (every |a_i8| = 127: extreme group sums for the base-128 digit
// split and the i32 accumulators).
// ============================================================================
void test_exl3_hs_screen2_1pass_12_3() {
    std::printf("[12-3] EXL3 1-pass 2-bit WMMA HeadScreen (M=2..16): exact parity, bound A/B, top-16 parity...\n");
    Rng r(120301);

    auto run_case = [&](uint32_t V, uint32_t K, uint32_t k_bits) {
        constexpr uint32_t M_max = 16u, kBoost = 32u;
        const uint32_t     chunk_n = std::min<uint32_t>(V, 2048u);
        const auto         tr  = rand_trellis(r, K, V, k_bits);
        const auto         suh = rand_f16_signs(r, K);
        auto               svh = rand_f16_scales(r, V, 0.04, 0.14);
        for (uint32_t i = 0u; i < kBoost; ++i) {  // 127 is coprime with V (a power of two): distinct rows
            svh[(i * 127u + 5u) % V] = f32_to_fp16_rne((i & 1u) ? 30.0f : -30.0f);
        }
        auto x = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
        for (uint32_t m = 14u; m < M_max; ++m) {
            for (uint32_t k = 0u; k < K; ++k) {
                const bool  neg = (m == 15u) && (((k >> 7) & 1u) != 0u);
                const float v   = ((k & 127u) == 0u) ? (neg ? -1.0f : 1.0f) : 0.0f;
                x[static_cast<size_t>(m) * K + k] = f2b(v);
            }
        }

        DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
        Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, V, k_bits};
        CHECK(exl3_hs_view_supported(wv));

        const auto   sz  = exl3_hs_table_sizes(V, K);
        const auto   sz2 = exl3_hs2_table_sizes(V, K);
        DeviceBuffer d_chunk = dalloc(static_cast<uint64_t>(K) * chunk_n * 2u);
        DeviceBuffer d_q4    = dalloc(sz.q4_bytes);
        DeviceBuffer d_gs    = dalloc(sz.gscale_bytes);
        DeviceBuffer d_beta  = dalloc(sz.beta_bytes);
        DeviceBuffer d_srow  = dalloc(sz.srow_bytes);
        DeviceBuffer d_wl2   = dalloc(sz.wl2_bytes);
        DeviceBuffer d_q2    = dalloc(sz2.q2_bytes);
        DeviceBuffer d_beta2 = dalloc(sz2.beta_bytes);
        DeviceBuffer d_ws    = dalloc(exl3_hs_workspace_bytes(M_max, V));
        DeviceBuffer d_xrot  = dalloc(static_cast<uint64_t>(M_max) * K * 2u);
        DeviceBuffer d_ref   = dalloc(static_cast<uint64_t>(M_max) * V * 4u);
        DeviceBuffer d_ids   = dalloc(static_cast<uint64_t>(M_max) * 16u * 4u);
        DeviceBuffer d_vals  = dalloc(static_cast<uint64_t>(M_max) * 16u * 4u);

        launch_exl3_hs_build(gpu.st->native_handle(), wv, d_chunk.dev_ptr(), chunk_n, d_q4.dev_ptr(), d_gs.dev_ptr(),
                             d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_q2.dev_ptr(), d_beta2.dev_ptr());
        launch_exl3_gemv_mr(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref.dev_ptr(), M_max, true, d_xrot.dev_ptr(),
                            nullptr);
        sync();
        const auto ref_logits = dl<float>(d_ref.view(), static_cast<size_t>(M_max) * V);
        std::vector<int32_t> ref_id(M_max, -1);
        std::vector<float>   ref_v(M_max, -std::numeric_limits<float>::infinity());
        for (uint32_t m = 0u; m < M_max; ++m) {
            for (uint32_t v = 0u; v < V; ++v) {
                const float lv = ref_logits[static_cast<size_t>(m) * V + v];
                if (std::isfinite(lv) && (ref_id[m] < 0 || lv > ref_v[m])) {
                    ref_id[m] = static_cast<int32_t>(v);
                    ref_v[m]  = lv;
                }
            }
        }

        struct PipeRes {
            size_t   bad = 0u, fb = 0u;
            uint32_t max_cand = 0u;
            uint64_t sum_cand = 0u;
        };
        // multi_mode: 0 = 4-bit, 1 = 1-pass 2-bit, 2 = legacy 2-bit. refine == false withholds the 4-bit tables, so
        // the candidate list is admitted by the raw 2-bit bound (modes 1 / 2 only).
        const auto run_pipeline = [&](uint32_t M, int multi_mode, bool refine) {
            exl3_hs_set_mode_override_for_test(-1, multi_mode);
            CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(M) * 4u));
            CHECK_OK(gpu.st->memset_async(d_vals.view(), 0x00, static_cast<uint64_t>(M) * 4u));
            launch_exl3_hs_pipeline(gpu.st->native_handle(), d_x.dev_ptr(), wv, refine ? d_q4.dev_ptr() : nullptr,
                                    d_gs.dev_ptr(), refine ? d_beta.dev_ptr() : nullptr, d_srow.dev_ptr(),
                                    d_wl2.dev_ptr(), d_ws.dev_ptr(), d_xrot.dev_ptr(), d_ids.dev_ptr(),
                                    d_vals.dev_ptr(), M, d_q2.dev_ptr(), d_beta2.dev_ptr());
            sync();
            const auto g_id  = dl<int32_t>(d_ids.view(), M);
            const auto g_val = dl<float>(d_vals.view(), M);
            PipeRes    res;
            for (uint32_t m = 0u; m < M; ++m) {
                Exl3HsRowStats st{};
                exl3_hs_read_row_stats(gpu.st->native_handle(), d_ws.dev_ptr(), V, m, &st);
                res.max_cand = std::max(res.max_cand, st.cand_cnt);
                res.sum_cand += st.cand_cnt;
                if (st.need_fb != 0u || st.late_fb != 0u) ++res.fb;
                if (g_id[m] != ref_id[m] || f32_bits(g_val[m]) != f32_bits(ref_v[m])) {
                    std::fprintf(stderr, "  [12-3 hs K=%u M=%u mode=%d refine=%d m=%u] got (%d, %g) want (%d, %g)\n", K,
                                 M, multi_mode, refine ? 1 : 0, m, g_id[m], g_val[m], ref_id[m], ref_v[m]);
                    ++res.bad;
                }
            }
            return res;
        };

        // 1. Exact parity (production configuration: 2-bit screen + 4-bit refine filter) for every multi-row mode.
        for (uint32_t M : {2u, 3u, 5u, 8u, 13u, 16u}) {
            const PipeRes p1 = run_pipeline(M, 1, true);
            const PipeRes p2 = run_pipeline(M, 2, true);
            const PipeRes p0 = run_pipeline(M, 0, true);
            CHECK(p1.bad == 0u);
            CHECK(p2.bad == 0u);
            CHECK(p0.bad == 0u);
            CHECK(p1.fb == 0u);
            CHECK(p2.fb == 0u);
            std::printf("  ok   hs2_1pass V=%u K=%u kb=%u M=%-2u max_cand 1pass=%u legacy=%u 4bit=%u fb=%zu 0-bit-diff\n", V,
                        K, k_bits, M, p1.max_cand, p2.max_cand, p0.max_cand, p1.fb);
        }

        // 2. Raw 2-bit bound (no 4-bit refine): still exact, and the 1-pass shortlist tracks the legacy one.
        for (uint32_t M : {2u, 16u}) {
            const PipeRes p1 = run_pipeline(M, 1, false);
            const PipeRes p2 = run_pipeline(M, 2, false);
            CHECK(p1.bad == 0u);
            CHECK(p2.bad == 0u);
            CHECK(p1.sum_cand <= p2.sum_cand + p2.sum_cand / 8u + 4u * M);
            CHECK(p2.sum_cand <= p1.sum_cand + p1.sum_cand / 8u + 4u * M);
            std::printf("  ok   hs2_1pass raw-bound V=%u K=%u M=%-2u cand(sum/max) 1pass=%llu/%u legacy=%llu/%u\n", V, K, M,
                        static_cast<unsigned long long>(p1.sum_cand), p1.max_cand,
                        static_cast<unsigned long long>(p2.sum_cand), p2.max_cand);
        }

        // 3. Top-K parity: the top-16 path does not depend on the multi-row mode; values are exact, descending.
        for (uint32_t M : {2u, 16u}) {
            CHECK(exl3_hs_top16_supported(M, V, K));
            std::vector<int32_t> ids_first;
            std::vector<float>   vals_first;
            for (int multi_mode : {1, 2, 0}) {
                exl3_hs_set_mode_override_for_test(1, multi_mode);
                launch_exl3_hs_top16_wmma(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                          d_srow.dev_ptr(), d_ws.dev_ptr(), d_xrot.dev_ptr(), d_ids.dev_ptr(),
                                          d_vals.dev_ptr(), M, d_q2.dev_ptr());
                sync();
                const auto ids  = dl<int32_t>(d_ids.view(), static_cast<size_t>(M) * 16u);
                const auto vals = dl<float>(d_vals.view(), static_cast<size_t>(M) * 16u);
                size_t     bad = 0u, top1_hits = 0u;
                for (uint32_t m = 0u; m < M; ++m) {
                    if (ids[m * 16u] == ref_id[m] && f32_bits(vals[m * 16u]) == f32_bits(ref_v[m])) ++top1_hits;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const int32_t id = ids[m * 16u + k];
                        const float   v  = vals[m * 16u + k];
                        if (id < 0 || static_cast<uint32_t>(id) >= V || !std::isfinite(v) ||
                            f32_bits(v) != f32_bits(ref_logits[static_cast<size_t>(m) * V + id]) ||
                            (k > 0u && v > vals[m * 16u + k - 1u])) {
                            ++bad;
                        }
                    }
                }
                CHECK(bad == 0u);
                CHECK(top1_hits * 2u >= M);
                if (ids_first.empty()) {
                    ids_first  = ids;
                    vals_first = vals;
                } else {
                    CHECK(std::memcmp(ids.data(), ids_first.data(), ids.size() * sizeof(int32_t)) == 0);
                    CHECK(std::memcmp(vals.data(), vals_first.data(), vals.size() * sizeof(float)) == 0);
                }
                std::printf("  ok   hs2_1pass top16 V=%u K=%u M=%-2u multi_mode=%d top1_hits=%zu/%u bad=%zu\n", V, K, M,
                            multi_mode, top1_hits, M, bad);
            }
        }
        exl3_hs_set_mode_override_for_test(-1, -1);
    };

    run_case(4096u, 2048u, 4u);
    run_case(4096u, 1152u, 5u);
    run_case(2048u, 384u, 4u);
}

// ============================================================================
// [10b-2] Cooperative BM=64/128 W4A8 Dense Prefill (0-bit-diff vs SIMT) & EXL3-INT8 mul24
// ============================================================================
void test_exl3_w4a8_dense_bm64_128_and_mul24_10b2() {
    std::printf("[10b-2] EXL3 W4A8 BM=64/128 dense prefill & EXL3-INT8 mul24 (0-bit-diff)...\n");
    Rng r(10102);

    // 1. Dense prefill BM=64/128 across {kb=4,5,6,8} x {cb=mul1,mul24}, M in {64,65,128,133,300}
    const struct {
        uint32_t kb;
        uint8_t  cb;
    } dense_cfgs[] = {
        {4u, kExl3CodebookMul1},
        {5u, kExl3CodebookMul1},
        {6u, kExl3CodebookMul24},
        {8u, kExl3CodebookMul24},
    };
    for (const auto& dc : dense_cfgs) {
        constexpr uint32_t K = 2048u, N = 2560u, M_max = 300u;
        const auto         tr  = rand_trellis(r, K, N, dc.kb);
        const auto         suh = rand_f16_signs(r, K);
        const auto         svh = rand_f16_scales(r, N, 0.04, 0.16);
        const auto         x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);

        DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
        Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, dc.kb, dc.cb};

        DeviceBuffer d_ws     = dalloc(exl3_w4a8_dense_ws_bytes(M_max, K, N));
        DeviceBuffer d_ref_bf = dalloc(static_cast<uint64_t>(M_max) * N * 2u);
        DeviceBuffer d_ref_f3 = dalloc(static_cast<uint64_t>(M_max) * N * 4u);
        DeviceBuffer d_y_bf   = dalloc(static_cast<uint64_t>(M_max) * N * 2u);
        DeviceBuffer d_y_f3   = dalloc(static_cast<uint64_t>(M_max) * N * 4u);

        launch_exl3_w4a8_dense(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref_bf.dev_ptr(), d_ws.dev_ptr(), M_max,
                               false, 4u, /*force_simt=*/true);
        launch_exl3_w4a8_dense(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref_f3.dev_ptr(), d_ws.dev_ptr(), M_max,
                               true, 4u, /*force_simt=*/true);
        sync();
        const auto ref_bf = dl<uint16_t>(d_ref_bf.view(), static_cast<size_t>(M_max) * N);
        const auto ref_f3 = dl<float>(d_ref_f3.view(), static_cast<size_t>(M_max) * N);

        for (uint32_t M : {64u, 65u, 128u, 133u, 300u}) {
            launch_exl3_w4a8_dense(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_y_bf.dev_ptr(), d_ws.dev_ptr(), M,
                                   false, 4u, /*force_simt=*/false);
            launch_exl3_w4a8_dense(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_y_f3.dev_ptr(), d_ws.dev_ptr(), M,
                                   true, 4u, /*force_simt=*/false);
            sync();
            const auto g_bf = dl<uint16_t>(d_y_bf.view(), static_cast<size_t>(M) * N);
            const auto g_f3 = dl<float>(d_y_f3.view(), static_cast<size_t>(M) * N);
            size_t     diff_bf = 0u, diff_f3 = 0u, nonfin = 0u;
            for (size_t i = 0u; i < static_cast<size_t>(M) * N; ++i) {
                if (!std::isfinite(g_f3[i])) ++nonfin;
                if (g_bf[i] != ref_bf[i]) ++diff_bf;
                if (f32_bits(g_f3[i]) != f32_bits(ref_f3[i])) ++diff_f3;
            }
            CHECK(nonfin == 0u);
            CHECK(diff_bf == 0u);
            CHECK(diff_f3 == 0u);
        }
        std::printf("  ok   w4a8_dense BM64/128 kb=%u cb=%u M=64..300 (BF16+F32 0-bit-diff vs SIMT)\n", dc.kb, dc.cb);
    }

    // 2. EXL3-INT8 mul24 shared gate+up (M=1,4,5,16) + routed MoE (M=4,8,32) rows_exact 0-bit-diff vs M=1
    {
        constexpr uint32_t K = 2048u, I = 512u, M_max = 16u;
        const auto         tg = rand_trellis(r, K, I, 6u), tu = rand_trellis(r, K, I, 6u);
        const auto         gs = rand_f16_signs(r, K), us = rand_f16_signs(r, K);
        const auto         gv = rand_f16_scales(r, I, 0.04, 0.16), uv = rand_f16_scales(r, I, 0.04, 0.16);
        const auto         x  = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.8);
        const auto         gi = rand_bf16(r, K, 0.3);

        DeviceBuffer   d_tg = dup(tg), d_tu = dup(tu), d_gs = dup(gs), d_us = dup(us), d_gv = dup(gv), d_uv = dup(uv);
        DeviceBuffer   d_x  = dup(x), d_gi = dup(gi);
        Exl3LinearView wg{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), K, I, 6u, kExl3CodebookMul24};
        Exl3LinearView wu{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), K, I, 6u, kExl3CodebookMul24};

        DeviceBuffer d_ws = dalloc(exl3_w4a8_dense_ws_bytes(M_max, K, I));
        DeviceBuffer d_m1 = dalloc(static_cast<uint64_t>(M_max) * I * 2u), d_sg1 = dalloc(static_cast<uint64_t>(M_max) * 4u);
        DeviceBuffer d_mb = dalloc(static_cast<uint64_t>(M_max) * I * 2u), d_sgb = dalloc(static_cast<uint64_t>(M_max) * 4u);
        for (uint32_t m = 0u; m < M_max; ++m) {
            launch_exl3_w4a8_shared_gate_up(gpu.st->native_handle(),
                                            static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(m) * K * 2u, wg, wu,
                                            d_gi.dev_ptr(),
                                            static_cast<uint8_t*>(d_m1.dev_ptr()) + uint64_t(m) * I * 2u,
                                            static_cast<uint8_t*>(d_sg1.dev_ptr()) + uint64_t(m) * 4u, d_ws.dev_ptr(), 1u);
        }
        sync();
        const auto m1_ref = dl<uint16_t>(d_m1.view(), static_cast<size_t>(M_max) * I);
        for (uint32_t M : {4u, 5u, 16u}) {
            launch_exl3_w4a8_shared_gate_up(gpu.st->native_handle(), d_x.dev_ptr(), wg, wu, d_gi.dev_ptr(),
                                            d_mb.dev_ptr(), d_sgb.dev_ptr(), d_ws.dev_ptr(), M);
            sync();
            const auto gm   = dl<uint16_t>(d_mb.view(), static_cast<size_t>(M) * I);
            size_t     diff = 0u;
            for (size_t i = 0u; i < static_cast<size_t>(M) * I; ++i) {
                if (gm[i] != m1_ref[i]) ++diff;
            }
            CHECK(diff == 0u);
        }
        std::printf("  ok   w4a8_shared_gate_up mul24 kb=6 M=1..16 0-bit-diff\n");
    }

    {
        constexpr uint32_t E = 4u, topk = 8u, K = 2048u, I = 512u, N = 2048u, M_max = 32u, kb = 6u;
        const size_t       e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kb);
        const size_t       e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kb);
        std::vector<int16_t>  tg(E * e_tr_g), tu(E * e_tr_g), td(E * e_tr_d);
        std::vector<uint16_t> gsuh(E * K), usuh(E * K), dsuh(E * I), gsvh(E * I), usvh(E * I), dsvh(E * N);
        for (uint32_t e = 0u; e < E; ++e) {
            auto tge = rand_trellis(r, K, I, kb), tue = rand_trellis(r, K, I, kb), tde = rand_trellis(r, I, N, kb);
            auto gs0 = rand_f16_signs(r, K), us0 = rand_f16_signs(r, K), ds0 = rand_f16_signs(r, I);
            auto gv0 = rand_f16_scales(r, I, 0.05, 0.15), uv0 = rand_f16_scales(r, I, 0.05, 0.15), dv0 = rand_f16_scales(r, N, 0.05, 0.15);
            std::copy(tge.begin(), tge.end(), tg.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
            std::copy(tue.begin(), tue.end(), tu.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
            std::copy(tde.begin(), tde.end(), td.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
            std::copy(gs0.begin(), gs0.end(), gsuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(us0.begin(), us0.end(), usuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(ds0.begin(), ds0.end(), dsuh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(gv0.begin(), gv0.end(), gsvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(uv0.begin(), uv0.end(), usvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(dv0.begin(), dv0.end(), dsvh.begin() + static_cast<ptrdiff_t>(e * N));
        }
        const auto x = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
        std::vector<int32_t> ids(M_max * topk);
        std::vector<float>   wts(M_max * topk);
        for (uint32_t p = 0u; p < M_max * topk; ++p) {
            ids[p] = static_cast<int32_t>(p % E);
            wts[p] = static_cast<float>(0.06 + 0.02 * (p & 3u));
        }
        DeviceBuffer     d_tg = dup(tg), d_tu = dup(tu), d_td = dup(td);
        DeviceBuffer     d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
        DeviceBuffer     d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
        DeviceBuffer     d_x  = dup(x), d_ids = dup(ids), d_wts = dup(wts);
        Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, kb, kExl3CodebookMul24};
        Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, kb, kExl3CodebookMul24};
        Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, kb, kExl3CodebookMul24};

        DeviceBuffer d_ws   = dalloc(exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N));
        DeviceBuffer d_yref = dalloc(static_cast<uint64_t>(M_max) * N * 4u);
        DeviceBuffer d_y    = dalloc(static_cast<uint64_t>(M_max) * N * 4u);
        for (uint32_t m = 0u; m < M_max; ++m) {
            launch_exl3_w4a8_moe_forward(gpu.st->native_handle(),
                                         static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(m) * K * 2u,
                                         static_cast<const uint8_t*>(d_ids.dev_ptr()) + uint64_t(m) * topk * 4u,
                                         static_cast<const uint8_t*>(d_wts.dev_ptr()) + uint64_t(m) * topk * 4u,
                                         gv, uv, dv,
                                         static_cast<uint8_t*>(d_yref.dev_ptr()) + uint64_t(m) * N * 4u,
                                         d_ws.dev_ptr(), 1u, topk, true, 4u);
        }
        sync();
        const auto yref = dl<float>(d_yref.view(), static_cast<size_t>(M_max) * N);
        for (uint32_t M : {4u, 8u, 32u}) {
            launch_exl3_w4a8_moe_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv,
                                         dv, d_y.dev_ptr(), d_ws.dev_ptr(), M, topk, true, 4u);
            sync();
            const auto yg   = dl<float>(d_y.view(), static_cast<size_t>(M) * N);
            size_t     diff = 0u, nonfin = 0u;
            for (size_t i = 0u; i < static_cast<size_t>(M) * N; ++i) {
                if (!std::isfinite(yg[i])) ++nonfin;
                if (f32_bits(yg[i]) != f32_bits(yref[i])) ++diff;
            }
            CHECK(nonfin == 0u);
            CHECK(diff == 0u);
        }
        std::printf("  ok   w4a8_moe mul24 kb=6 M=4/8/32 0-bit-diff vs M=1 SIMT\n");
    }
}

// ============================================================================
// [11-3] 1-WG Dedup Single-Read MoE M<=16 / P<=128 (tile<=8): 0-bit-diff vs same-M SIMT & per-token M=1 SIMT
// ============================================================================
void test_exl3_w4a8_dedup_moe_m16_11_3() {
    std::printf("[11-3] EXL3 W4A8 1-WG dedup MoE M<=16 / P<=128 (0-bit-diff vs SIMT)...\n");
    Rng r(1103);
    constexpr uint32_t topk = 8u, K = 2048u, I = 512u, N = 2048u, M_max = 16u, kPool = 8u;
    enum class Route { SamePrompt, Distinct, CapStress };

    auto run = [&](uint8_t cb, uint32_t kgb, uint32_t kub, uint32_t kdb, Route route, bool ovf) {
        const uint32_t E      = (route == Route::CapStress) ? 63u : 64u;
        const size_t   e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kgb);
        const size_t   e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kub);
        const size_t   e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kdb);

        std::vector<std::vector<int16_t>> pg, pu, pd;
        for (uint32_t i = 0u; i < kPool; ++i) {
            pg.push_back(rand_trellis(r, K, I, kgb));
            pu.push_back(rand_trellis(r, K, I, kub));
            pd.push_back(rand_trellis(r, I, N, kdb));
        }
        std::vector<int16_t>  tg(E * e_tr_g), tu(E * e_tr_u), td(E * e_tr_d);
        std::vector<uint16_t> gsuh(E * K), usuh(E * K), dsuh(E * I), gsvh(E * I), usvh(E * I), dsvh(E * N);
        for (uint32_t e = 0u; e < E; ++e) {
            std::copy(pg[e % kPool].begin(), pg[e % kPool].end(), tg.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
            std::copy(pu[e % kPool].begin(), pu[e % kPool].end(), tu.begin() + static_cast<ptrdiff_t>(e * e_tr_u));
            std::copy(pd[e % kPool].begin(), pd[e % kPool].end(), td.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
            auto gs0 = rand_f16_signs(r, K), us0 = rand_f16_signs(r, K), ds0 = rand_f16_signs(r, I);
            auto gv0 = rand_f16_scales(r, I, 0.05, 0.16), uv0 = rand_f16_scales(r, I, 0.05, 0.16);
            auto dv0 = rand_f16_scales(r, N, ovf ? 0.9 : 0.05, ovf ? 1.5 : 0.16);
            std::copy(gs0.begin(), gs0.end(), gsuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(us0.begin(), us0.end(), usuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(ds0.begin(), ds0.end(), dsuh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(gv0.begin(), gv0.end(), gsvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(uv0.begin(), uv0.end(), usvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(dv0.begin(), dv0.end(), dsvh.begin() + static_cast<ptrdiff_t>(e * N));
        }
        const auto           x = rand_bf16(r, static_cast<size_t>(M_max) * K, ovf ? 4.0 : 0.7);
        std::vector<int32_t> ids(M_max * topk);
        std::vector<float>   wts(M_max * topk);
        for (uint32_t m = 0u; m < M_max; ++m) {
            for (uint32_t k = 0u; k < topk; ++k) {
                uint32_t id = 0u;
                switch (route) {
                    case Route::SamePrompt: id = (3u + 7u * k) % E; break;
                    case Route::Distinct:   id = (m * 11u + k * 8u) % 64u; break;
                    case Route::CapStress:  id = (k < 3u) ? ((m + k) % 3u)
                                                          : (3u + ((m * 5u + (k - 3u)) % 60u)); break;
                }
                ids[m * topk + k] = static_cast<int32_t>(id);
                wts[m * topk + k] = ovf ? 12.0f : static_cast<float>(0.05 + 0.02 * ((m + k) & 3u));
            }
        }

        DeviceBuffer     d_tg = dup(tg), d_tu = dup(tu), d_td = dup(td);
        DeviceBuffer     d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
        DeviceBuffer     d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
        DeviceBuffer     d_x  = dup(x), d_ids = dup(ids), d_wts = dup(wts);
        Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, kgb, cb};
        Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, kub, cb};
        Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, kdb, cb};

        DeviceBuffer d_ws   = dalloc(exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N));
        DeviceBuffer d_y1   = dalloc(static_cast<uint64_t>(M_max) * N * 4u);
        DeviceBuffer d_yref = dalloc(static_cast<uint64_t>(M_max) * N * 4u);
        DeviceBuffer d_yded = dalloc(static_cast<uint64_t>(M_max) * N * 4u);

        for (uint32_t m = 0u; m < M_max; ++m) {
            launch_exl3_w4a8_moe_forward(gpu.st->native_handle(),
                                         static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(m) * K * 2u,
                                         static_cast<const uint8_t*>(d_ids.dev_ptr()) + uint64_t(m) * topk * 4u,
                                         static_cast<const uint8_t*>(d_wts.dev_ptr()) + uint64_t(m) * topk * 4u, gv, uv,
                                         dv, static_cast<uint8_t*>(d_y1.dev_ptr()) + uint64_t(m) * N * 4u,
                                         d_ws.dev_ptr(), 1u, topk, true, 17u);
        }
        sync();
        const auto y1 = dl<float>(d_y1.view(), static_cast<size_t>(M_max) * N);

        for (uint32_t M : {7u, 8u, 12u, 16u}) {
            exl3_w4a8_moe_set_dedup_override_for_test(0);
            launch_exl3_w4a8_moe_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv,
                                         uv, dv, d_yref.dev_ptr(), d_ws.dev_ptr(), M, topk, true, 17u);
            sync();
            exl3_w4a8_moe_set_dedup_override_for_test(16);
            launch_exl3_w4a8_moe_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv,
                                         uv, dv, d_yded.dev_ptr(), d_ws.dev_ptr(), M, topk, true, 17u);
            sync();
            const auto yref = dl<float>(d_yref.view(), static_cast<size_t>(M) * N);
            const auto yded = dl<float>(d_yded.view(), static_cast<size_t>(M) * N);
            size_t     diff = 0u, diff_m1 = 0u, nonfinite = 0u;
            for (size_t i = 0u; i < static_cast<size_t>(M) * N; ++i) {
                if (!std::isfinite(yded[i])) ++nonfinite;
                if (f32_bits(yded[i]) != f32_bits(yref[i])) ++diff;
                if (f32_bits(yded[i]) != f32_bits(y1[i])) ++diff_m1;
            }
            CHECK(nonfinite == 0u);
            CHECK(diff == 0u);
            if (!ovf) CHECK(diff_m1 == 0u);
            std::printf("  ok   w4a8_dedup cb=%u (%u/%u/%u) %-10s M=%-2u %s diff_vs_simt=%zu diff_vs_m1=%zu nonfinite=%zu\n",
                        cb, kgb, kub, kdb,
                        route == Route::SamePrompt ? "same" : (route == Route::Distinct ? "distinct" : "cap-stress"), M,
                        ovf ? "OVF " : "norm", diff, diff_m1, nonfinite);
        }
    };

    for (uint8_t cb : {uint8_t{2}, uint8_t{3}}) {
        for (const auto& kb : {std::array<uint32_t, 3>{4u, 4u, 4u}, std::array<uint32_t, 3>{5u, 4u, 5u},
                               std::array<uint32_t, 3>{6u, 6u, 6u}}) {
            for (Route rt : {Route::SamePrompt, Route::Distinct, Route::CapStress}) run(cb, kb[0], kb[1], kb[2], rt, false);
        }
        run(cb, 4u, 4u, 4u, Route::SamePrompt, true);
        run(cb, 4u, 4u, 4u, Route::Distinct, true);
    }
    exl3_w4a8_moe_set_dedup_override_for_test(-1);
}

// ============================================================================
// [12-2a] M = 1 pre-quant (`k_exl3_w4a8_had_quant_m1`) + barrier-free GEMV (`k_exl3_w4a8_gemv_m1_preq`)
// ============================================================================
void test_exl3_w4a8_preq_m1_12_2() {
    std::printf("[12-2a] EXL3 W4A8 M=1 pre-quant + barrier-free GEMV, shared-input reuse (0-bit-diff vs fused)...\n");
    Rng r(12021);

    const struct {
        uint32_t kb, kb2;
        uint8_t  cb;
    } cfgs[] = {
        {4u, 5u, kExl3CodebookMul1},  {5u, 8u, kExl3CodebookMul1},  {8u, 4u, kExl3CodebookMul1},
        {4u, 6u, kExl3CodebookMul24}, {6u, 8u, kExl3CodebookMul24}, {8u, 5u, kExl3CodebookMul24},
    };
    const struct {
        uint32_t K, N, N2;
    } shapes[] = {
        {2048u, 2048u, 512u},  // SK = 4 / 16 (0 barriers in `gemv_m1_preq`)
        {2048u, 4096u, 1024u}, // SK = 2 / 8
        {4096u, 1024u, 2048u}, // 4 chunks / thread quantizer, SK = 8 / 4
        {2048u, 4224u, 2560u}, // N > 4096 -> SK = 1 (in-kernel H128, 1 LDS barrier) / SK = 4
        {1024u, 8192u, 128u},  // 64 n-blocks -> SK = 1 / SK = 16
    };

    for (const auto& cf : cfgs) {
        for (const auto& sh : shapes) {
            const uint32_t K = sh.K, N = sh.N, N2 = sh.N2;
            const auto     tr   = rand_trellis(r, K, N, cf.kb);
            const auto     tr2  = rand_trellis(r, K, N2, cf.kb2);
            const auto     suh  = rand_f16_signs(r, K);
            const auto     svh  = rand_f16_scales(r, N, 0.03, 0.20);
            const auto     svh2 = rand_f16_scales(r, N2, 0.03, 0.20);
            const auto     x    = rand_bf16(r, static_cast<size_t>(2u) * K, 0.75);

            DeviceBuffer d_tr = dup(tr), d_tr2 = dup(tr2), d_suh = dup(suh), d_svh = dup(svh), d_svh2 = dup(svh2);
            DeviceBuffer d_x = dup(x);
            // Two projections of the SAME input that share ONE `suh` handle (different trellis / svh / N / k_bits).
            Exl3LinearView w1{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, cf.cb};
            Exl3LinearView w2{d_tr2.dev_ptr(), d_suh.dev_ptr(), d_svh2.dev_ptr(), K, N2, cf.kb2, cf.cb};

            const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(1u, K, std::max(N, N2));
            DeviceBuffer   d_ws     = dalloc(ws_bytes);
            DeviceBuffer   d_rbf = dalloc(uint64_t(N) * 2u), d_rf3 = dalloc(uint64_t(N) * 4u), d_r2 = dalloc(uint64_t(N2) * 4u);
            DeviceBuffer   d_ybf = dalloc(uint64_t(N) * 2u), d_yf3 = dalloc(uint64_t(N) * 4u), d_y2 = dalloc(uint64_t(N2) * 4u);
            DeviceBuffer   d_ym2 = dalloc(uint64_t(N) * 4u);

            size_t diff = 0u, nonfin = 0u;
            for (uint32_t row = 0u; row < 2u; ++row) {
                const void* xr = static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(row) * K * 2u;

                // Reference: 1-launch fused M = 1 kernel (mode 1 keeps `launch_exl3_w4a8_dense(M == 1)` fused).
                exl3_w4a8_set_preq_override_for_test(1);
                launch_exl3_w4a8_dense(gpu.st->native_handle(), xr, w1, d_rbf.dev_ptr(), d_ws.dev_ptr(), 1u, false);
                launch_exl3_w4a8_dense(gpu.st->native_handle(), xr, w1, d_rf3.dev_ptr(), d_ws.dev_ptr(), 1u, true);
                launch_exl3_w4a8_dense(gpu.st->native_handle(), xr, w2, d_r2.dev_ptr(), d_ws.dev_ptr(), 1u, true);
                sync();

                // Quantize ONCE, then three consumers (BF16 + F32 of w1, F32 of the shared-`suh` w2).
                CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                CHECK(exl3_w4a8_preq_enabled());
                launch_exl3_w4a8_preq(gpu.st->native_handle(), xr, d_suh.dev_ptr(), d_ws.dev_ptr(), 1u, K,
                                      /*need_sum_a=*/cf.cb == kExl3CodebookMul1);
                launch_exl3_w4a8_dense_preq(gpu.st->native_handle(), w1, d_ybf.dev_ptr(), d_ws.dev_ptr(), 1u, false);
                launch_exl3_w4a8_dense_preq(gpu.st->native_handle(), w1, d_yf3.dev_ptr(), d_ws.dev_ptr(), 1u, true);
                launch_exl3_w4a8_dense_preq(gpu.st->native_handle(), w2, d_y2.dev_ptr(), d_ws.dev_ptr(), 1u, true);
                // `MAGNETO_EXL3_W4A8_PREQ=2`: the plain single-projection launcher takes the preq route as well.
                exl3_w4a8_set_preq_override_for_test(2);
                launch_exl3_w4a8_dense(gpu.st->native_handle(), xr, w1, d_ym2.dev_ptr(), d_ws.dev_ptr(), 1u, true);
                sync();

                const auto rbf = dl<uint16_t>(d_rbf.view(), N), ybf = dl<uint16_t>(d_ybf.view(), N);
                const auto rf3 = dl<float>(d_rf3.view(), N), yf3 = dl<float>(d_yf3.view(), N);
                const auto ym2 = dl<float>(d_ym2.view(), N);
                const auto r2  = dl<float>(d_r2.view(), N2), y2 = dl<float>(d_y2.view(), N2);
                for (uint32_t c = 0u; c < N; ++c) {
                    if (!std::isfinite(yf3[c])) ++nonfin;
                    if (ybf[c] != rbf[c]) ++diff;
                    if (f32_bits(yf3[c]) != f32_bits(rf3[c])) ++diff;
                    if (f32_bits(ym2[c]) != f32_bits(rf3[c])) ++diff;
                }
                for (uint32_t c = 0u; c < N2; ++c) {
                    if (!std::isfinite(y2[c])) ++nonfin;
                    if (f32_bits(y2[c]) != f32_bits(r2[c])) ++diff;
                }
            }
            CHECK(nonfin == 0u);
            CHECK(diff == 0u);
            std::printf("  ok   w4a8_m1_preq kb=%u/%u cb=%u K=%u N=%u/%u diff_vs_fused=%zu nonfinite=%zu\n", cf.kb,
                        cf.kb2, cf.cb, K, N, N2, diff, nonfin);
        }
    }
    exl3_w4a8_set_preq_override_for_test(-1);

    // M >= 2 through the same API (plain pre-quantized rows -> SIMT / bm16 / GEMM) == SIMT rows_exact reference.
    for (const auto& cf : {std::pair<uint32_t, uint8_t>{4u, kExl3CodebookMul1},
                           std::pair<uint32_t, uint8_t>{6u, kExl3CodebookMul24}}) {
        constexpr uint32_t K = 2048u, N = 1024u, M_max = 70u;
        const auto         tr  = rand_trellis(r, K, N, cf.first);
        const auto         suh = rand_f16_signs(r, K);
        const auto         svh = rand_f16_scales(r, N, 0.03, 0.20);
        const auto         x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.75);
        DeviceBuffer       d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
        Exl3LinearView     wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.first, cf.second};
        const uint64_t     ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, N);
        DeviceBuffer       d_ws = dalloc(ws_bytes);
        DeviceBuffer       d_ref = dalloc(uint64_t(M_max) * N * 4u), d_y = dalloc(uint64_t(M_max) * N * 4u);

        launch_exl3_w4a8_dense(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref.dev_ptr(), d_ws.dev_ptr(), M_max, true,
                               4u, /*force_simt=*/true);
        sync();
        const auto ref = dl<float>(d_ref.view(), static_cast<size_t>(M_max) * N);
        for (uint32_t M : {2u, 5u, 16u, 70u}) {
            CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
            launch_exl3_w4a8_preq(gpu.st->native_handle(), d_x.dev_ptr(), d_suh.dev_ptr(), d_ws.dev_ptr(), M, K, true);
            launch_exl3_w4a8_dense_preq(gpu.st->native_handle(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, true, 4u, false);
            sync();
            const auto y    = dl<float>(d_y.view(), static_cast<size_t>(M) * N);
            size_t     diff = 0u;
            for (size_t i = 0u; i < static_cast<size_t>(M) * N; ++i) {
                if (f32_bits(y[i]) != f32_bits(ref[i])) ++diff;
            }
            CHECK(diff == 0u);
            std::printf("  ok   w4a8_preq_api kb=%u cb=%u M=%-2u diff_vs_simt=%zu\n", cf.first, cf.second, M, diff);
        }
    }

    // M == 1 with K = 8192 (> the packed-quantizer cap): the API falls back to plain rows + SIMT, still exact.
    for (uint8_t cb : {kExl3CodebookMul1, kExl3CodebookMul24}) {
        constexpr uint32_t K = 8192u, N = 512u, kb = 4u;
        const auto         tr  = rand_trellis(r, K, N, kb);
        const auto         suh = rand_f16_signs(r, K);
        const auto         svh = rand_f16_scales(r, N, 0.03, 0.20);
        const auto         x   = rand_bf16(r, K, 0.75);
        DeviceBuffer       d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
        Exl3LinearView     wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, kb, cb};
        DeviceBuffer       d_ws = dalloc(exl3_w4a8_dense_ws_bytes(1u, K, N));
        DeviceBuffer       d_ref = dalloc(uint64_t(N) * 4u), d_y = dalloc(uint64_t(N) * 4u);
        launch_exl3_w4a8_dense(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref.dev_ptr(), d_ws.dev_ptr(), 1u, true);
        sync();
        launch_exl3_w4a8_preq(gpu.st->native_handle(), d_x.dev_ptr(), d_suh.dev_ptr(), d_ws.dev_ptr(), 1u, K, true);
        launch_exl3_w4a8_dense_preq(gpu.st->native_handle(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), 1u, true);
        sync();
        const auto ref = dl<float>(d_ref.view(), N), y = dl<float>(d_y.view(), N);
        size_t     diff = 0u;
        for (uint32_t c = 0u; c < N; ++c) {
            if (f32_bits(y[c]) != f32_bits(ref[c])) ++diff;
        }
        CHECK(diff == 0u);
        std::printf("  ok   w4a8_preq_api K=8192 cb=%u M=1 diff=%zu\n", cb, diff);
    }
}

// ============================================================================
// [12-2b] `mul24` zero-`sum_a` fast path: `dense_bm16` (Split-K + in-kernel epilogue) and `dense_gemm` (BM = 64 / 128)
// ============================================================================
void test_exl3_w4a8_mul24_zero_sum_12_2() {
    std::printf("[12-2b] EXL3 W4A8 mul24 zero-sum_a bm16 / BM64 / BM128 (0-bit-diff vs SIMT, poisoned sum_a)...\n");
    Rng r(12022);

    const struct {
        uint32_t kb;
        uint8_t  cb;
    } cfgs[] = {
        {4u, kExl3CodebookMul24}, {5u, kExl3CodebookMul24}, {6u, kExl3CodebookMul24}, {8u, kExl3CodebookMul24},
        {5u, kExl3CodebookMul1}, // regression guard for the shared (refactored) dispatch tail
    };
    for (const auto& cf : cfgs) {
        for (uint32_t N : {2048u /* bm16 Split-K (SK = 4) + sk_reduce_had_zs */, 4224u /* bm16 SK = 1 epilogue */}) {
            constexpr uint32_t K = 2048u, M_max = 300u;
            const auto         tr  = rand_trellis(r, K, N, cf.kb);
            const auto         suh = rand_f16_signs(r, K);
            const auto         svh = rand_f16_scales(r, N, 0.04, 0.16);
            const auto         x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);

            DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
            Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, cf.cb};

            const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, N);
            DeviceBuffer   d_ws     = dalloc(ws_bytes);
            DeviceBuffer   d_ref_bf = dalloc(uint64_t(M_max) * N * 2u), d_ref_f3 = dalloc(uint64_t(M_max) * N * 4u);
            DeviceBuffer   d_y_bf   = dalloc(uint64_t(M_max) * N * 2u), d_y_f3 = dalloc(uint64_t(M_max) * N * 4u);

            launch_exl3_w4a8_dense(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref_bf.dev_ptr(), d_ws.dev_ptr(), M_max,
                                   false, 4u, /*force_simt=*/true);
            launch_exl3_w4a8_dense(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref_f3.dev_ptr(), d_ws.dev_ptr(), M_max,
                                   true, 4u, /*force_simt=*/true);
            sync();
            const auto ref_bf = dl<uint16_t>(d_ref_bf.view(), static_cast<size_t>(M_max) * N);
            const auto ref_f3 = dl<float>(d_ref_f3.view(), static_cast<size_t>(M_max) * N);

            size_t diff = 0u, nonfin = 0u;
            for (uint32_t M : {4u, 16u, 17u, 33u, 63u, 64u, 65u, 128u, 133u, 300u}) {
                // Poison the whole workspace: the SIMT reference left a VALID `sum_a` behind, the zero-`sum_a` path must
                // neither need it nor be affected by garbage in its slot.
                CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                launch_exl3_w4a8_dense(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_y_bf.dev_ptr(), d_ws.dev_ptr(), M,
                                       false, 4u, /*force_simt=*/false);
                CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                launch_exl3_w4a8_dense(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_y_f3.dev_ptr(), d_ws.dev_ptr(), M,
                                       true, 4u, /*force_simt=*/false);
                sync();
                const auto g_bf = dl<uint16_t>(d_y_bf.view(), static_cast<size_t>(M) * N);
                const auto g_f3 = dl<float>(d_y_f3.view(), static_cast<size_t>(M) * N);
                for (size_t i = 0u; i < static_cast<size_t>(M) * N; ++i) {
                    if (!std::isfinite(g_f3[i])) ++nonfin;
                    if (g_bf[i] != ref_bf[i]) ++diff;
                    if (f32_bits(g_f3[i]) != f32_bits(ref_f3[i])) ++diff;
                }
            }
            CHECK(nonfin == 0u);
            CHECK(diff == 0u);
            std::printf("  ok   w4a8_dense zero-sum kb=%u cb=%u N=%u M=4..300 diff_vs_simt=%zu nonfinite=%zu\n", cf.kb,
                        cf.cb, N, diff, nonfin);
        }
    }
}

// ============================================================================
// [12-2c] Pre-quantized dedup MoE: `moe_dedup_preq` + SIMT (`dedup_w13_preq`) / WMMA (`dedup_w13_wmma`, `dedup_w2_wmma`)
// ============================================================================
void test_exl3_w4a8_dedup_preq_wmma_12_2() {
    std::printf("[12-2c] EXL3 W4A8 pre-quantized dedup MoE, SIMT + iu8 WMMA (0-bit-diff vs SIMT)...\n");
    Rng r(12023);
    constexpr uint32_t topk = 8u, M_max = 16u, kPool = 4u;
    enum class Route { SamePrompt, Distinct, CapStress, DupInvalid };

    auto run = [&](uint8_t cb_gu, uint8_t cb_d, uint32_t kgb, uint32_t kub, uint32_t kdb, uint32_t E, uint32_t K,
                   uint32_t I, uint32_t N, Route route, bool ovf) {
        const size_t e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kgb);
        const size_t e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kub);
        const size_t e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kdb);

        std::vector<std::vector<int16_t>> pg, pu, pd;
        for (uint32_t i = 0u; i < kPool; ++i) {
            pg.push_back(rand_trellis(r, K, I, kgb));
            pu.push_back(rand_trellis(r, K, I, kub));
            pd.push_back(rand_trellis(r, I, N, kdb));
        }
        std::vector<int16_t>  tg(E * e_tr_g), tu(E * e_tr_u), td(E * e_tr_d);
        std::vector<uint16_t> gsuh(E * K), usuh(E * K), dsuh(E * I), gsvh(E * I), usvh(E * I), dsvh(E * N);
        for (uint32_t e = 0u; e < E; ++e) {
            std::copy(pg[e % kPool].begin(), pg[e % kPool].end(), tg.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
            std::copy(pu[e % kPool].begin(), pu[e % kPool].end(), tu.begin() + static_cast<ptrdiff_t>(e * e_tr_u));
            std::copy(pd[e % kPool].begin(), pd[e % kPool].end(), td.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
            auto gs0 = rand_f16_signs(r, K), us0 = rand_f16_signs(r, K), ds0 = rand_f16_signs(r, I);
            auto gv0 = rand_f16_scales(r, I, 0.05, 0.16), uv0 = rand_f16_scales(r, I, 0.05, 0.16);
            auto dv0 = rand_f16_scales(r, N, ovf ? 0.9 : 0.05, ovf ? 1.5 : 0.16);
            std::copy(gs0.begin(), gs0.end(), gsuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(us0.begin(), us0.end(), usuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(ds0.begin(), ds0.end(), dsuh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(gv0.begin(), gv0.end(), gsvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(uv0.begin(), uv0.end(), usvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(dv0.begin(), dv0.end(), dsvh.begin() + static_cast<ptrdiff_t>(e * N));
        }
        const auto           x = rand_bf16(r, static_cast<size_t>(M_max) * K, ovf ? 4.0 : 0.7);
        std::vector<int32_t> ids(M_max * topk);
        std::vector<float>   wts(M_max * topk);
        for (uint32_t m = 0u; m < M_max; ++m) {
            for (uint32_t k = 0u; k < topk; ++k) {
                int32_t id = 0;
                switch (route) {
                    case Route::SamePrompt: id = static_cast<int32_t>((3u + 7u * k) % E); break;
                    case Route::Distinct:   id = static_cast<int32_t>((m * 11u + k * 8u) % E); break;
                    case Route::CapStress:  id = static_cast<int32_t>((k < 3u) ? ((m + k) % 3u) : (3u + ((m * 5u + (k - 3u)) % (E - 3u)))); break;
                    case Route::DupInvalid:
                        // Even tokens: all 8 slots hit ONE expert (> 16 pairs / expert at M = 16 -> several tiles of the
                        // same expert, duplicate (expert, token) rows). Odd tokens: dropped pairs (id < 0, id >= E).
                        id = ((m & 1u) == 0u) ? static_cast<int32_t>(5u % E)
                                              : ((k == 2u) ? -1
                                                           : ((k == 5u) ? static_cast<int32_t>(E + 3u)
                                                                        : static_cast<int32_t>((m * 3u + k) % E)));
                        break;
                }
                ids[m * topk + k] = id;
                wts[m * topk + k] = ovf ? 12.0f : static_cast<float>(0.05 + 0.02 * ((m + k) & 3u));
            }
        }

        DeviceBuffer     d_tg = dup(tg), d_tu = dup(tu), d_td = dup(td);
        DeviceBuffer     d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
        DeviceBuffer     d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
        DeviceBuffer     d_x  = dup(x), d_ids = dup(ids), d_wts = dup(wts);
        Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, kgb, cb_gu};
        Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, kub, cb_gu};
        Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, kdb, cb_d};

        const uint64_t ws_bytes = exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N);
        DeviceBuffer   d_ws   = dalloc(ws_bytes);
        exl3_w4a8_moe_set_i64_override_for_test(1);  // tests below 0x5A-poison d_ws before each call
        DeviceBuffer   d_y1   = dalloc(static_cast<uint64_t>(M_max) * N * 4u);
        DeviceBuffer   d_yref = dalloc(static_cast<uint64_t>(M_max) * N * 4u);
        DeviceBuffer   d_y    = dalloc(static_cast<uint64_t>(M_max) * N * 4u);

        // Per-token M = 1 fused SIMT reference (never touches a dedup path).
        for (uint32_t m = 0u; m < M_max; ++m) {
            launch_exl3_w4a8_moe_forward(gpu.st->native_handle(),
                                         static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(m) * K * 2u,
                                         static_cast<const uint8_t*>(d_ids.dev_ptr()) + uint64_t(m) * topk * 4u,
                                         static_cast<const uint8_t*>(d_wts.dev_ptr()) + uint64_t(m) * topk * 4u, gv, uv,
                                         dv, static_cast<uint8_t*>(d_y1.dev_ptr()) + uint64_t(m) * N * 4u,
                                         d_ws.dev_ptr(), 1u, topk, true, 17u);
        }
        sync();
        const auto y1 = dl<float>(d_y1.view(), static_cast<size_t>(M_max) * N);

        // {preq mode, dedup WMMA min M}: legacy fused dedup | preq + SIMT everywhere | default (WMMA for M >= 4) |
        // WMMA everywhere (M = 2, 3 included).
        const struct {
            int         preq, wmma_min;
            const char* name;
        } modes[] = {{0, 4, "legacy"}, {1, 17, "preq+simt"}, {1, 4, "preq+wmma4"}, {1, 2, "preq+wmma2"}};

        size_t diff = 0u, diff_m1 = 0u, nonfinite = 0u;
        for (uint32_t M : {2u, 3u, 4u, 7u, 8u, 12u, 16u}) {
            exl3_w4a8_moe_set_dedup_override_for_test(0);
            launch_exl3_w4a8_moe_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv,
                                         uv, dv, d_yref.dev_ptr(), d_ws.dev_ptr(), M, topk, true, 17u);
            sync();
            const auto yref = dl<float>(d_yref.view(), static_cast<size_t>(M) * N);

            exl3_w4a8_moe_set_dedup_override_for_test(16);
            for (const auto& md : modes) {
                exl3_w4a8_set_preq_override_for_test(md.preq);
                exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(md.wmma_min);
                // Garbage everywhere: stale `xg_sum / xu_sum / mid_sum` of an earlier mode can never be picked up.
                CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                launch_exl3_w4a8_moe_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(),
                                             gv, uv, dv, d_y.dev_ptr(), d_ws.dev_ptr(), M, topk, true, 17u);
                sync();
                const auto y = dl<float>(d_y.view(), static_cast<size_t>(M) * N);
                size_t     d_mode = 0u;
                for (size_t i = 0u; i < static_cast<size_t>(M) * N; ++i) {
                    if (!std::isfinite(y[i])) ++nonfinite;
                    if (f32_bits(y[i]) != f32_bits(yref[i])) ++d_mode;
                    if (!ovf && f32_bits(y[i]) != f32_bits(y1[i])) ++diff_m1;
                }
                if (d_mode != 0u) {
                    std::fprintf(stderr, "  FAIL w4a8_dedup12 mode=%s M=%u diff=%zu\n", md.name, M, d_mode);
                }
                diff += d_mode;
            }
        }
        CHECK(nonfinite == 0u);
        CHECK(diff == 0u);
        CHECK(diff_m1 == 0u);
        exl3_w4a8_moe_set_i64_override_for_test(-1);
        std::printf("  ok   w4a8_dedup12 cb=%u/%u (%u/%u/%u) E=%u K=%u I=%u N=%u %-11s %s M=2..16 x4 modes "
                    "diff_vs_simt=%zu diff_vs_m1=%zu nonfinite=%zu\n",
                    cb_gu, cb_d, kgb, kub, kdb, E, K, I, N,
                    route == Route::SamePrompt ? "same"
                                               : (route == Route::Distinct ? "distinct"
                                                                           : (route == Route::CapStress ? "cap-stress"
                                                                                                        : "dup+invalid")),
                    ovf ? "OVF " : "norm", diff, diff_m1, nonfinite);
    };

    const uint8_t c1 = kExl3CodebookMul1, c24 = kExl3CodebookMul24;
    // Uniform codebooks x k_bits x routes (E = 64, K = 2048, I = 512 (4 kg), N = 2048).
    for (uint8_t cb : {c1, c24}) {
        for (const auto& kb : {std::array<uint32_t, 3>{4u, 4u, 4u}, std::array<uint32_t, 3>{5u, 4u, 5u},
                               std::array<uint32_t, 3>{6u, 6u, 6u}}) {
            for (Route rt : {Route::SamePrompt, Route::Distinct, Route::CapStress, Route::DupInvalid}) {
                run(cb, cb, kb[0], kb[1], kb[2], 64u, 2048u, 512u, 2048u, rt, false);
            }
        }
        run(cb, cb, 4u, 4u, 4u, 64u, 2048u, 512u, 2048u, Route::SamePrompt, true);  // int64 overflow replay
        run(cb, cb, 4u, 4u, 4u, 64u, 2048u, 512u, 2048u, Route::DupInvalid, true);
    }
    // Mixed gate/up vs down codebooks (zero-`sum_a` on exactly one side), small E (expert spans several 16-row tiles),
    // I = 1024 (8 kg), K = 1024, N = 1024.
    run(c24, c1, 4u, 5u, 4u, 6u, 1024u, 1024u, 1024u, Route::CapStress, false);
    run(c1, c24, 5u, 4u, 6u, 6u, 1024u, 1024u, 1024u, Route::DupInvalid, false);
    run(c24, c24, 6u, 6u, 4u, 6u, 2048u, 1024u, 512u, Route::Distinct, false);

    // `MAGNETO_EXL3_MOE_DEDUP_P_MAX` gate: P = 96 > p_max = 64 must leave the dedup path (and stay exact, trivially),
    // P = 64 <= p_max must still take it. Sanity-only: both must match the default run of the same shape above.
    exl3_w4a8_set_preq_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_p_max_override_for_test(64);
    run(c24, c24, 4u, 4u, 4u, 64u, 2048u, 512u, 2048u, Route::Distinct, false);
    exl3_w4a8_moe_set_dedup_p_max_override_for_test(-1);

    exl3_w4a8_moe_set_dedup_override_for_test(-1);
    exl3_w4a8_set_preq_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(-1);
}

// ============================================================================
// [12-5] EXL3-INT8 `mul24` (codebook 3) WMMA B-fragment tile ELEMENT MAP vs the independent CPU reference
//   Every other `mul24` test above is GPU-vs-GPU parity (0-bit-diff vs SIMT), which a consistently WRONG element map
//   still passes. This test pins EVERY codebook-3 decode path to `decode_trellis_tile_cpu(..., codebook 3)`
//   (state (lane, j) -> k = 8 * (lane >> 4) + j, n = lane & 15). The `mul1` quad map misplaces 248 of the 256
//   elements of a tile (rel_l2 ~ 1.4 on every accuracy check below; 0-bit-diff checks fail outright), so the
//   thresholds are simply those of the matching `mul1` accuracy tests ([8a-*], [8b-*], [9a-2], [9a-3], [9d-1]).
// ============================================================================

// FP8 E4M3 (1 sign, 4 exponent bits (bias 7), 3 mantissa bits, no infinities) -> FP64.
inline double fp8_e4m3_to_f64(uint8_t b) noexcept {
    const int sign = (b >> 7) & 1;
    const int e    = (b >> 3) & 0xF;
    const int m    = b & 7;
    if (e == 15 && m == 7) return std::numeric_limits<double>::quiet_NaN();
    const double v = (e == 0) ? std::ldexp(static_cast<double>(m), -9)       // subnormal: (m / 8) * 2^-6
                              : std::ldexp(static_cast<double>(8 + m), e - 10); // (1 + m / 8) * 2^(e - 7)
    return sign ? -v : v;
}

// Dense linears (K x N, `k_bits`, codebook 3). `full`: plain / Hadamard / FP8 reconstructs, FP16 GEMV + GEMM, and every
// W4A8 dense path (fused M = 1, pre-quantized M = 1, SIMT, `bm16`, BM = 64 / 128 GEMM). `!full` (N >= 8192 -> SK == 1):
// the single-pass (no Split-K) M = 1 / SIMT epilogues only.
void run_mul24_map_dense_12_5(Rng& r, uint32_t k_bits, uint32_t K, uint32_t N, uint32_t M_max, bool full) {
    const uint8_t cb = kExl3CodebookMul24;
    void* const   st = gpu.st->native_handle();

    const auto tr  = rand_trellis(r, K, N, k_bits);
    const auto suh = rand_f16_scales(r, K, 0.5, 1.5);
    const auto svh = rand_f16_scales(r, N, 0.04, 0.16);
    const auto x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);

    std::vector<uint16_t> w_f16; // FP16 fallback bits (what the FP16 paths decode)
    std::vector<double>   w_q;   // exact 0.027069091796875 * q_i8 (what the INT8 paths consume)
    decode_trellis_matrix_cpu(tr, K, N, k_bits, &w_f16, &w_q, cb);
    std::vector<double> w_h(w_f16.size());
    for (size_t i = 0; i < w_f16.size(); ++i) w_h[i] = fp16_to_f64(w_f16[i]);

    DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
    Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, k_bits, cb};
    const size_t   kn = static_cast<size_t>(K) * N;

    if (full) {
        // 1a. Plain trellis reconstruct: IEEE SIMT kernel + fast (wave-LDS) kernel, full + 16-aligned N-slice.
        {
            DeviceBuffer d_w = dalloc(kn * 2u);
            launch_exl3_reconstruct_f16(st, wv, d_w.dev_ptr(), 0u, N);
            sync();
            const auto g_simt = dl<uint16_t>(d_w.view(), kn);
            launch_exl3_reconstruct_f16_fast(st, wv, d_w.dev_ptr(), 0u, N);
            sync();
            const auto g_fast = dl<uint16_t>(d_w.view(), kn);
            check_bits(("mul24 map reconstruct_f16 K" + std::to_string(k_bits)).c_str(), g_simt.data(), w_f16.data(),
                       kn * 2u);
            check_bits(("mul24 map reconstruct_f16_fast K" + std::to_string(k_bits)).c_str(), g_fast.data(),
                       w_f16.data(), kn * 2u);

            const uint32_t n0 = 48u, cn = 208u; // straddles the 128-column blocks, partial last 8-tile block
            DeviceBuffer   d_s = dalloc(static_cast<uint64_t>(K) * cn * 2u);
            launch_exl3_reconstruct_f16(st, wv, d_s.dev_ptr(), n0, cn);
            sync();
            const auto s_simt = dl<uint16_t>(d_s.view(), static_cast<size_t>(K) * cn);
            launch_exl3_reconstruct_f16_fast(st, wv, d_s.dev_ptr(), n0, cn);
            sync();
            const auto s_fast = dl<uint16_t>(d_s.view(), static_cast<size_t>(K) * cn);
            size_t     bad    = 0;
            for (uint32_t k = 0; k < K; ++k) {
                for (uint32_t n = 0; n < cn; ++n) {
                    const uint16_t want = w_f16[static_cast<size_t>(k) * N + n0 + n];
                    if (s_simt[static_cast<size_t>(k) * cn + n] != want) ++bad;
                    if (s_fast[static_cast<size_t>(k) * cn + n] != want) ++bad;
                }
            }
            CHECK(bad == 0);
        }

        // 1b. Hadamard-folded reconstructs: `had` = W_eff, `rot` = W_trellis * H128_N * svh (HeadScreen table source).
        {
            const auto          w_eff = compute_w_eff_cpu(w_h, suh.data(), svh.data(), K, N);
            std::vector<double> w_rot(kn, 0.0);
            for (uint32_t k = 0; k < K; ++k) {
                for (uint32_t nb = 0; nb < N; nb += 128u) {
                    double out_d[128];
                    had128_cpu_d(&w_h[static_cast<size_t>(k) * N + nb], out_d);
                    for (uint32_t j = 0; j < 128u; ++j) {
                        w_rot[static_cast<size_t>(k) * N + nb + j] = out_d[j] * fp16_to_f64(svh[nb + j]);
                    }
                }
            }
            DeviceBuffer d_w = dalloc(kn * 2u);
            launch_exl3_reconstruct_had_f16(st, wv, d_w.dev_ptr(), 0u, N);
            sync();
            const auto g_had = dl<uint16_t>(d_w.view(), kn);
            launch_exl3_reconstruct_rot_f16(st, wv, d_w.dev_ptr(), 0u, N);
            sync();
            const auto          g_rot = dl<uint16_t>(d_w.view(), kn);
            std::vector<double> had_d(kn), rot_d(kn);
            for (size_t i = 0; i < kn; ++i) {
                had_d[i] = fp16_to_f64(g_had[i]);
                rot_d[i] = fp16_to_f64(g_rot[i]);
            }
            const double rl_had = rel_l2(had_d.data(), w_eff.data(), kn);
            const double rl_rot = rel_l2(rot_d.data(), w_rot.data(), kn);
            CHECK(rl_had < 2.5e-3);
            CHECK(rl_rot < 2.5e-3);
            std::printf("  ok   mul24 map reconstruct had / rot K%u rel_l2=%.3e / %.3e\n", k_bits, rl_had, rl_rot);
        }

        // 1c. FP8 `[n][k]` reconstruct: E4M3 byte * w_scale[n] vs the trellis weights (E4M3 noise floor ~0.027).
        {
            DeviceBuffer d_w8 = dalloc(kn);
            DeviceBuffer d_sc = dalloc(static_cast<uint64_t>(N) * 8u); // w_scale[N] + amax staging[N]
            launch_exl3_reconstruct_fp8_tn(st, wv, d_w8.dev_ptr(), 0u, N, d_sc.dev_ptr());
            sync();
            const auto          g8 = dl<uint8_t>(d_w8.view(), kn);
            const auto          sc = dl<float>(d_sc.view(), N);
            std::vector<double> got(kn), ref(kn);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t k = 0; k < K; ++k) {
                    const size_t o = static_cast<size_t>(n) * K + k;
                    got[o]         = fp8_e4m3_to_f64(g8[o]) * static_cast<double>(sc[n]);
                    ref[o]         = w_h[static_cast<size_t>(k) * N + n];
                }
            }
            const double rl = rel_l2(got.data(), ref.data(), kn);
            CHECK(rl < 0.06);
            std::printf("  ok   mul24 map reconstruct_fp8_tn K%u rel_l2=%.4f\n", k_bits, rl);
        }
    }

    // 2. FP16 linears vs FP64: SIMT `gemv_mr` (SK == 1 and deterministic Split-K) + fused FP16-WMMA `gemm_bm16`.
    {
        const uint32_t      M_fp = std::min(M_max, 40u);
        const auto          y_h  = exl3_linear_ref_factored_cpu(x, w_h, suh.data(), svh.data(), M_fp, K, N);
        DeviceBuffer        d_xrot = dalloc(static_cast<uint64_t>(M_fp) * K * 2u);
        DeviceBuffer        d_y    = dalloc(static_cast<uint64_t>(M_fp) * N * 4u);
        DeviceBuffer        d_sk   = dalloc(exl3_gemv_splitk_ws_bytes(16u, N));
        auto check_fp16 = [&](const char* what, uint32_t M, double tol) {
            sync();
            const auto                g = dl<float>(d_y.view(), static_cast<size_t>(M) * N);
            const std::vector<double> ref(y_h.begin(), y_h.begin() + static_cast<std::ptrdiff_t>(M) * N);
            const double              rl = rel_l2_f32(g, ref);
            CHECK(rl < tol);
            std::printf("  ok   mul24 map %-16s K%u %ux%-4u M=%-2u rel_l2=%.3e\n", what, k_bits, K, N, M, rl);
        };
        for (uint32_t M : {1u, 5u, 16u}) {
            if (M > M_fp) continue;
            launch_exl3_gemv_mr(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), M, true, d_xrot.dev_ptr(), nullptr);
            check_fp16("gemv_mr", M, 8e-3);
            launch_exl3_gemv_mr(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), M, true, d_xrot.dev_ptr(), d_sk.dev_ptr());
            check_fp16("gemv_mr splitk", M, 8e-3);
        }
        if (full) {
            for (uint32_t M : {1u, 16u, 20u, 40u}) { // NM = 1, 1, 2, 4
                launch_exl3_gemm_bm16(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), M, true, d_xrot.dev_ptr());
                check_fp16("gemm_bm16", M, 8e-3);
            }
        }
    }

    // 3. W4A8 INT8 dense paths vs FP64 (exact `alpha * q_i8` weights; only the activation is quantized).
    {
        const auto   y_q  = exl3_linear_ref_factored_cpu(x, w_q, suh.data(), svh.data(), M_max, K, N);
        DeviceBuffer d_ws = dalloc(exl3_w4a8_dense_ws_bytes(M_max, K, N));
        DeviceBuffer d_y  = dalloc(static_cast<uint64_t>(M_max) * N * 4u);
        auto check_w4 = [&](const char* what, uint32_t M) -> std::vector<float> {
            sync();
            auto                      g = dl<float>(d_y.view(), static_cast<size_t>(M) * N);
            const std::vector<double> ref(y_q.begin(), y_q.begin() + static_cast<std::ptrdiff_t>(M) * N);
            const double              rl = rel_l2_f32(g, ref);
            CHECK(rl < 0.025);
            std::printf("  ok   mul24 map w4a8 %-11s K%u %ux%-4u M=%-3u rel_l2=%.5f\n", what, k_bits, K, N, M, rl);
            return g;
        };

        // M = 1: fused quantize + `sdot4` (default route), then the explicit pre-quantized route (both `sum_a` modes).
        exl3_w4a8_set_preq_override_for_test(1);
        launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), 1u, true, 4u, false);
        const std::vector<float> m1 = check_w4("m1_fused", 1u);
        for (bool need_sum : {true, false}) {
            launch_exl3_w4a8_preq(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_ws.dev_ptr(), 1u, K, need_sum);
            launch_exl3_w4a8_dense_preq(st, wv, d_y.dev_ptr(), d_ws.dev_ptr(), 1u, true);
            const std::vector<float> pq = check_w4(need_sum ? "m1_preq+sum" : "m1_preq", 1u);
            CHECK(std::memcmp(pq.data(), m1.data(), static_cast<size_t>(N) * 4u) == 0);
        }
        exl3_w4a8_set_preq_override_for_test(-1);

        const struct {
            uint32_t    M;
            bool        simt;
            const char* what;
        } cases[] = {{3u, false, "simt"},    {16u, true, "simt16"},  {16u, false, "bm16"},
                     {40u, false, "bm16x4"}, {64u, false, "gemm64"}, {300u, false, "gemm128"}};
        for (const auto& c : cases) {
            if (c.M > M_max) continue;
            launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), c.M, true, 4u, c.simt);
            const std::vector<float> g = check_w4(c.what, c.M);
            CHECK(std::memcmp(g.data(), m1.data(), static_cast<size_t>(N) * 4u) == 0); // row 0 == fused M = 1
        }
    }
}

void test_exl3_mul24_element_map_12_5() {
    std::printf("[12-5] EXL3-INT8 mul24 (codebook 3) B-fragment tile element map vs CPU reference...\n");
    Rng           r(12505);
    const uint8_t cb = kExl3CodebookMul24;
    void* const   st = gpu.st->native_handle();

    // 0. Exhaustive 65,536-state `mul24` FP16 decode (codebook only; map independent).
    {
        DeviceBuffer d_out = dalloc(65536ULL * sizeof(uint16_t));
        launch_exl3_mul1_decode_verify(st, d_out.dev_ptr(), cb);
        sync();
        const auto got = dl<uint16_t>(d_out.view(), 65536u);
        size_t     bad = 0;
        for (uint32_t i = 0u; i < 65536u; ++i) {
            if (got[i] != exl3_decode_mul24_f16_cpu(static_cast<uint16_t>(i))) ++bad;
        }
        CHECK(bad == 0);
        std::printf("  ok   mul24 65,536 states exact 0-bit-diff (bad=%zu)\n", bad);
    }

    // 1. - 3. Dense linears: every k_bits on the Split-K shape, plus the SK == 1 (N = 8192) single-pass epilogues.
    for (uint32_t k_bits : {4u, 5u, 6u, 8u}) run_mul24_map_dense_12_5(r, k_bits, 256u, 384u, 300u, /*full=*/true);
    for (uint32_t k_bits : {4u, 6u}) run_mul24_map_dense_12_5(r, k_bits, 256u, 8192u, 16u, /*full=*/false);

    // 4. W4A8 shared gate + up (M = 1..4 fused Split-K SIMT, M = 5..16 `prep` + `bm16` WMMA) vs FP64.
    for (uint32_t k_bits : {4u, 6u}) {
        constexpr uint32_t K = 256u, I = 384u, M_max = 16u;
        const auto         tg = rand_trellis(r, K, I, k_bits), tu = rand_trellis(r, K, I, k_bits);
        const auto         gs = rand_f16_signs(r, K), us = rand_f16_signs(r, K);
        const auto         gv = rand_f16_scales(r, I, 0.04, 0.16), uv = rand_f16_scales(r, I, 0.04, 0.16);
        const auto         x  = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.8);
        const auto         gi = rand_bf16(r, K, 0.3);

        std::vector<double> wg_q, wu_q;
        decode_trellis_matrix_cpu(tg, K, I, k_bits, nullptr, &wg_q, cb);
        decode_trellis_matrix_cpu(tu, K, I, k_bits, nullptr, &wu_q, cb);
        const auto          yg = exl3_linear_ref_factored_cpu(x, wg_q, gs.data(), gv.data(), M_max, K, I);
        const auto          yu = exl3_linear_ref_factored_cpu(x, wu_q, us.data(), uv.data(), M_max, K, I);
        std::vector<double> mid_ref(yg.size());
        for (size_t i = 0; i < yg.size(); ++i) mid_ref[i] = silu_d(yg[i]) * yu[i];

        DeviceBuffer   d_tg = dup(tg), d_tu = dup(tu), d_gs = dup(gs), d_us = dup(us), d_gv = dup(gv), d_uv = dup(uv);
        DeviceBuffer   d_x = dup(x), d_gi = dup(gi);
        Exl3LinearView wg{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), K, I, k_bits, cb};
        Exl3LinearView wu{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), K, I, k_bits, cb};
        DeviceBuffer   d_ws  = dalloc(exl3_w4a8_dense_ws_bytes(M_max, K, I));
        DeviceBuffer   d_mid = dalloc(static_cast<uint64_t>(M_max) * I * 2u);
        DeviceBuffer   d_sg  = dalloc(static_cast<uint64_t>(M_max) * 4u);
        for (uint32_t M : {1u, 4u, 5u, 16u}) {
            launch_exl3_w4a8_shared_gate_up(st, d_x.dev_ptr(), wg, wu, d_gi.dev_ptr(), d_mid.dev_ptr(), d_sg.dev_ptr(),
                                            d_ws.dev_ptr(), M);
            sync();
            const auto                g = dl<uint16_t>(d_mid.view(), static_cast<size_t>(M) * I);
            const std::vector<double> ref(mid_ref.begin(), mid_ref.begin() + static_cast<std::ptrdiff_t>(M) * I);
            const double              rl = rel_l2_bf16(g, ref);
            CHECK(rl < 0.06);
            std::printf("  ok   mul24 map w4a8 shared_gate_up K%u M=%-2u rel_l2=%.5f\n", k_bits, M, rl);
        }
    }

    // 5. Routed MoE (gate / up K = 4, down K = 5, codebook 3 everywhere) vs FP64: W4A8 fused SIMT, dedup SIMT
    //    (pre-quantized + legacy fused), dedup WMMA, grouped WMMA (kBM = 16 / 64 / 128), then the FP16 SIMT + WMMA MoE.
    {
        constexpr uint32_t E = 8u, topk = 4u, H = 2048u, I = 256u, M_max = 40u, kg = 4u, kd = 5u;
        const auto         x = rand_bf16(r, static_cast<size_t>(M_max) * H, 0.7);
        std::vector<int32_t> ids(static_cast<size_t>(M_max) * topk);
        std::vector<float>   wts(static_cast<size_t>(M_max) * topk);
        for (uint32_t m = 0; m < M_max; ++m) {
            std::vector<int32_t> perm(E);
            std::iota(perm.begin(), perm.end(), 0);
            for (uint32_t i = E - 1u; i > 0u; --i) std::swap(perm[i], perm[r.u32() % (i + 1u)]);
            for (uint32_t k = 0; k < topk; ++k) {
                ids[static_cast<size_t>(m) * topk + k] = perm[k];
                wts[static_cast<size_t>(m) * topk + k] = static_cast<float>(0.15 + 0.2 * r.uni());
            }
        }
        const size_t         tr13 = static_cast<size_t>(H / 16u) * (I / 16u) * (16u * kg);
        const size_t         tr2  = static_cast<size_t>(I / 16u) * (H / 16u) * (16u * kd);
        std::vector<int16_t> tg(E * tr13), tu(E * tr13), td(E * tr2);
        for (auto& v : tg) v = static_cast<int16_t>(r.u32() & 0xFFFFu);
        for (auto& v : tu) v = static_cast<int16_t>(r.u32() & 0xFFFFu);
        for (auto& v : td) v = static_cast<int16_t>(r.u32() & 0xFFFFu);
        const auto gsuh = rand_f16_signs(r, static_cast<size_t>(E) * H), usuh = rand_f16_signs(r, static_cast<size_t>(E) * H);
        const auto dsuh = rand_f16_signs(r, static_cast<size_t>(E) * I);
        const auto gsvh = rand_f16_scales(r, static_cast<size_t>(E) * I, 0.05, 0.15);
        const auto usvh = rand_f16_scales(r, static_cast<size_t>(E) * I, 0.05, 0.15);
        const auto dsvh = rand_f16_scales(r, static_cast<size_t>(E) * H, 0.05, 0.15);

        const std::vector<double> y_ref = exl3_moe_ref_factored_cpu(x, ids, wts, tg, gsuh, gsvh, tu, usuh, usvh, td, dsuh,
                                                                    dsvh, M_max, E, topk, H, I, kg, kd, cb, cb);

        DeviceBuffer     d_x = dup(x), d_ids = dup(ids), d_wts = dup(wts);
        DeviceBuffer     d_tg = dup(tg), d_tu = dup(tu), d_td = dup(td);
        DeviceBuffer     d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
        DeviceBuffer     d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
        Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, H, I, kg, cb};
        Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, H, I, kg, cb};
        Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, H, kd, cb};
        DeviceBuffer     d_y = dalloc(static_cast<uint64_t>(M_max) * H * 4u);

        auto check_moe = [&](const char* what, uint32_t M, double tol) {
            sync();
            const auto                g = dl<float>(d_y.view(), static_cast<size_t>(M) * H);
            const std::vector<double> ref(y_ref.begin(), y_ref.begin() + static_cast<std::ptrdiff_t>(M) * H);
            const double              rl = rel_l2_f32(g, ref);
            CHECK(rl < tol);
            std::printf("  ok   mul24 map moe %-22s M=%-2u rel_l2=%.5f\n", what, M, rl);
        };

        // 5a. W4A8 routed MoE (`wmma_min_m` = 4).
        {
            DeviceBuffer d_ws = dalloc(exl3_w4a8_moe_ws_bytes(M_max, topk, E, H, I, H));
            auto run_w4 = [&](const char* what, uint32_t M) {
                launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, d_y.dev_ptr(),
                                             d_ws.dev_ptr(), M, topk, true, 4u);
                check_moe(what, M, 0.035);
            };
            exl3_w4a8_set_preq_override_for_test(1);
            run_w4("w4a8 simt_sk", 1u);        // fused Split-K `sdot4` (packed LDS words) + `simt_w2`
            run_w4("w4a8 dedup preq simt", 3u); // `dedup_preq` + `dedup_w13_preq` + `dedup_w2`
            run_w4("w4a8 dedup wmma", 8u);      // `dedup_w13_wmma` + `dedup_w2_wmma`
            run_w4("w4a8 wmma bm16", 20u);      // grouped WMMA kBM = 16 (rows <= 2 SIMT tiles + WMMA strips)
            run_w4("w4a8 wmma bm64", 40u);      // grouped WMMA kBM = 64
            exl3_w4a8_set_preq_override_for_test(0);
            run_w4("w4a8 dedup fused simt", 3u); // legacy `dedup_w13` (fused quantizer, multi-row LDS words)
            exl3_w4a8_set_preq_override_for_test(-1);
            exl3_w4a8_moe_set_dedup_override_for_test(0);
            run_w4("w4a8 simt_sk (no dedup)", 3u);
            exl3_w4a8_moe_set_dedup_override_for_test(-1);
            exl3_w4a8_moe_set_bm128_override_for_test(33);
            run_w4("w4a8 wmma bm128", 40u); // cooperative shared-LDS weight tiles (`tile_decode_store_lds_i8`)
            exl3_w4a8_moe_set_bm128_override_for_test(-1);
        }

        // 5b. FP16 SIMT MoE (rows_exact path) + grouped FP16-WMMA MoE.
        {
            DeviceBuffer d_ws  = dalloc(exl3_moe_simt_ws_bytes(16u, topk, H, I));
            DeviceBuffer d_mid = dalloc(16ULL * topk * I * 2u);
            for (uint32_t M : {1u, 5u, 16u}) {
                launch_exl3_moe_simt_w13(st, d_x.dev_ptr(), d_ids.dev_ptr(), gv, uv, d_ds.dev_ptr(), d_mid.dev_ptr(),
                                         d_ws.dev_ptr(), M, topk);
                launch_exl3_moe_simt_w2(st, d_mid.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), dv, d_y.dev_ptr(),
                                        d_ws.dev_ptr(), M, topk, true);
                check_moe("fp16 simt", M, 1e-2);
            }
            DeviceBuffer d_ww = dalloc(exl3_moe_wmma_ws_bytes(M_max, topk, E, H, I, H));
            for (uint32_t M : {16u, 40u}) {
                launch_exl3_moe_wmma_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, d_y.dev_ptr(),
                                             d_ww.dev_ptr(), M, topk, true);
                check_moe("fp16 wmma", M, 1e-2);
            }
        }
    }

    // 6. A second MoE shape with K != 2048: the single-pass (SK == 1) fused `simt_w13` over packed LDS activation words.
    {
        constexpr uint32_t E = 4u, topk = 4u, H = 1024u, I = 256u, M_max = 3u, kb = 4u;
        const auto         x = rand_bf16(r, static_cast<size_t>(M_max) * H, 0.7);
        std::vector<int32_t> ids(static_cast<size_t>(M_max) * topk);
        std::vector<float>   wts(static_cast<size_t>(M_max) * topk);
        for (uint32_t p = 0; p < M_max * topk; ++p) {
            ids[p] = static_cast<int32_t>((p * 3u + p / topk) % E);
            wts[p] = static_cast<float>(0.15 + 0.05 * (p & 3u));
        }
        const size_t         tr13 = static_cast<size_t>(H / 16u) * (I / 16u) * (16u * kb);
        const size_t         tr2  = static_cast<size_t>(I / 16u) * (H / 16u) * (16u * kb);
        std::vector<int16_t> tg(E * tr13), tu(E * tr13), td(E * tr2);
        for (auto& v : tg) v = static_cast<int16_t>(r.u32() & 0xFFFFu);
        for (auto& v : tu) v = static_cast<int16_t>(r.u32() & 0xFFFFu);
        for (auto& v : td) v = static_cast<int16_t>(r.u32() & 0xFFFFu);
        const auto gsuh = rand_f16_signs(r, static_cast<size_t>(E) * H), usuh = rand_f16_signs(r, static_cast<size_t>(E) * H);
        const auto dsuh = rand_f16_signs(r, static_cast<size_t>(E) * I);
        const auto gsvh = rand_f16_scales(r, static_cast<size_t>(E) * I, 0.05, 0.15);
        const auto usvh = rand_f16_scales(r, static_cast<size_t>(E) * I, 0.05, 0.15);
        const auto dsvh = rand_f16_scales(r, static_cast<size_t>(E) * H, 0.05, 0.15);
        const std::vector<double> y_ref = exl3_moe_ref_factored_cpu(x, ids, wts, tg, gsuh, gsvh, tu, usuh, usvh, td, dsuh,
                                                                    dsvh, M_max, E, topk, H, I, kb, kb, cb, cb);

        DeviceBuffer     d_x = dup(x), d_ids = dup(ids), d_wts = dup(wts);
        DeviceBuffer     d_tg = dup(tg), d_tu = dup(tu), d_td = dup(td);
        DeviceBuffer     d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
        DeviceBuffer     d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
        Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, H, I, kb, cb};
        Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, H, I, kb, cb};
        Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, H, kb, cb};
        DeviceBuffer     d_ws = dalloc(exl3_w4a8_moe_ws_bytes(M_max, topk, E, H, I, H));
        DeviceBuffer     d_y  = dalloc(static_cast<uint64_t>(M_max) * H * 4u);
        exl3_w4a8_moe_set_dedup_override_for_test(0);
        for (uint32_t M : {1u, 3u}) {
            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv, uv, dv, d_y.dev_ptr(),
                                         d_ws.dev_ptr(), M, topk, true, 4u);
            sync();
            const auto                g = dl<float>(d_y.view(), static_cast<size_t>(M) * H);
            const std::vector<double> ref(y_ref.begin(), y_ref.begin() + static_cast<std::ptrdiff_t>(M) * H);
            const double              rl = rel_l2_f32(g, ref);
            CHECK(rl < 0.035);
            std::printf("  ok   mul24 map moe w4a8 simt (K=1024, SK=1) M=%u rel_l2=%.5f\n", M, rl);
        }
        exl3_w4a8_moe_set_dedup_override_for_test(-1);
    }
}

// ============================================================================
// [12-9b-1] W4A8 dense squeeze: `bm16` trellis pipeline depth (`MAGNETO_EXL3_W4A8_BM16_PF` = 1 / 2 / 4), forced
//   Split-K (`MAGNETO_EXL3_W4A8_SK`), and zero-`sum_a` `mul24` SIMT (`gemv_m1_fused`, `gemv_simt`).
//   Every combination must be 0-bit-diff vs the SIMT `rows_exact` reference AND vs the legacy 1-deep `bm16`
//   (`PF = 1`, heuristic Split-K: the pre-[12-9B] WMMA kernel, i.e. an anchor the SIMT sign change cannot move),
//   with the workspace poisoned before every launch (a stale / garbage `sum_a` must never matter for `mul24`).
// ============================================================================
void test_exl3_w4a8_bm16_pf_sk_zero_sum_12_9b() {
    std::printf("[12-9b-1] EXL3 W4A8 bm16 pipeline depth x forced Split-K x zero-sum_a SIMT (0-bit-diff)...\n");
    Rng         r(12091);
    void* const st = gpu.st->native_handle();

    const struct {
        uint32_t kb;
        uint8_t  cb;
        bool     wide; // also run the N = 8192 (heuristic SK = 1) and K = 4096 / N = 512 (heuristic SK = 16) shapes
    } cfgs[] = {
        {4u, kExl3CodebookMul24, true},  {5u, kExl3CodebookMul24, false}, {6u, kExl3CodebookMul24, true},
        {8u, kExl3CodebookMul24, false}, {4u, kExl3CodebookMul1, true},   {5u, kExl3CodebookMul1, false},
        {6u, kExl3CodebookMul1, false},  {8u, kExl3CodebookMul1, false},
    };
    const struct {
        uint32_t K, N;
        bool     wide_only;
    } shapes[] = {
        {2048u, 2048u, false}, // heuristic SK = 4
        {2048u, 8192u, true},  // heuristic SK = 1 (in-kernel epilogue); forced SK <= 8 (Split-K workspace capacity)
        {4096u, 512u, true},   // heuristic SK = 16, 256 k-tiles
    };

    for (const auto& cf : cfgs) {
        for (const auto& sh : shapes) {
            if (sh.wide_only && !cf.wide) continue;
            constexpr uint32_t M_max = 63u;
            const uint32_t     K = sh.K, N = sh.N;
            const auto         tr  = rand_trellis(r, K, N, cf.kb);
            const auto         suh = rand_f16_signs(r, K);
            const auto         svh = rand_f16_scales(r, N, 0.04, 0.16);
            const auto         x   = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);

            DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
            Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, N, cf.kb, cf.cb};

            const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, N);
            DeviceBuffer   d_ws     = dalloc(ws_bytes);
            DeviceBuffer   d_ref    = dalloc(uint64_t(M_max) * N * 4u), d_anchor = dalloc(uint64_t(M_max) * N * 4u);
            DeviceBuffer   d_y      = dalloc(uint64_t(M_max) * N * 4u);

            // Reference 1: SIMT rows_exact, heuristic Split-K, default pipeline depth.
            exl3_w4a8_set_sk_override_for_test(0);
            exl3_w4a8_set_bm16_pf_override_for_test(-1);
            CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
            launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_ref.dev_ptr(), d_ws.dev_ptr(), M_max, true, 4u,
                                   /*force_simt=*/true);
            // Reference 2 (anchor): the legacy 1-deep `bm16` WMMA kernel, heuristic Split-K.
            exl3_w4a8_set_bm16_pf_override_for_test(1);
            CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
            launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_anchor.dev_ptr(), d_ws.dev_ptr(), M_max, true, 4u,
                                   /*force_simt=*/false);
            sync();
            const auto ref    = dl<float>(d_ref.view(), static_cast<size_t>(M_max) * N);
            const auto anchor = dl<float>(d_anchor.view(), static_cast<size_t>(M_max) * N);
            size_t     diff_anchor = 0u, nonfin = 0u;
            for (size_t i = 0u; i < static_cast<size_t>(M_max) * N; ++i) {
                if (!std::isfinite(ref[i])) ++nonfin;
                if (f32_bits(ref[i]) != f32_bits(anchor[i])) ++diff_anchor;
            }
            CHECK(nonfin == 0u);
            CHECK(diff_anchor == 0u);

            auto count_diff = [&](const DeviceBuffer& d_out, uint32_t M) {
                const auto y = dl<float>(d_out.view(), static_cast<size_t>(M) * N);
                size_t     d = 0u;
                for (size_t i = 0u; i < static_cast<size_t>(M) * N; ++i) {
                    if (f32_bits(y[i]) != f32_bits(ref[i])) ++d;
                }
                return d;
            };

            // (a) `bm16` WMMA: pipeline depth x Split-K x M (NM = 1 / 2 / 4 strips, masked tail rows).
            size_t diff_bm16 = 0u;
            for (int pf : {1, 2, 4}) {
                for (int sk : {0, 1, 2, 8}) {
                    exl3_w4a8_set_bm16_pf_override_for_test(pf);
                    exl3_w4a8_set_sk_override_for_test(sk);
                    for (uint32_t M : {4u, 8u, 16u, 17u, 33u, 63u}) {
                        CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                        launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, true, 4u,
                                               /*force_simt=*/false);
                        sync();
                        const size_t d = count_diff(d_y, M);
                        if (d != 0u) {
                            std::fprintf(stderr, "  FAIL w4a8_bm16 pf=%d sk=%d M=%u diff=%zu\n", pf, sk, M, d);
                        }
                        diff_bm16 += d;
                    }
                }
            }
            CHECK(diff_bm16 == 0u);

            // (b) SIMT `gemv_simt` (MR = 2 / 4 / 8 / 16, 16-row launch chunks) under forced Split-K, and the pre-quantized
            //     API (`had_quant` WITH `sum_a` -> the `mul24` consumers must ignore it).
            size_t diff_simt = 0u;
            exl3_w4a8_set_bm16_pf_override_for_test(-1);
            for (int sk : {0, 1, 3, 16}) {
                exl3_w4a8_set_sk_override_for_test(sk);
                for (uint32_t M : {2u, 3u, 7u, 16u, 21u}) {
                    CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                    launch_exl3_w4a8_dense(st, d_x.dev_ptr(), wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, true, 4u,
                                           /*force_simt=*/true);
                    sync();
                    diff_simt += count_diff(d_y, M);
                    CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                    launch_exl3_w4a8_preq(st, d_x.dev_ptr(), d_suh.dev_ptr(), d_ws.dev_ptr(), M, K, true);
                    launch_exl3_w4a8_dense_preq(st, wv, d_y.dev_ptr(), d_ws.dev_ptr(), M, true, 4u, /*force_simt=*/true);
                    sync();
                    diff_simt += count_diff(d_y, M);
                }
            }
            CHECK(diff_simt == 0u);

            // (c) Fused M = 1 (`gemv_m1_fused`, K <= 4096) per row == the matching row of the M-row reference
            //     (rows_exact), heuristic and forced Split-K (Split-K partials + `sk_reduce_had[_zs]` vs in-kernel H128).
            size_t diff_m1 = 0u;
            exl3_w4a8_set_preq_override_for_test(0);
            exl3_w4a8_set_atomic_sk_override_for_test(1);  // loop below 0x5A-poisons d_ws before each M = 1 call
            for (int sk : {0, 1, 2}) {
                exl3_w4a8_set_sk_override_for_test(sk);
                for (uint32_t row : {0u, 5u, 62u}) {
                    CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                    launch_exl3_w4a8_dense(st, static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(row) * K * 2u, wv,
                                           d_y.dev_ptr(), d_ws.dev_ptr(), 1u, true);
                    sync();
                    const auto y = dl<float>(d_y.view(), N);
                    for (uint32_t c = 0u; c < N; ++c) {
                        if (f32_bits(y[c]) != f32_bits(ref[static_cast<size_t>(row) * N + c])) ++diff_m1;
                    }
                }
            }
            exl3_w4a8_set_atomic_sk_override_for_test(-1);
            exl3_w4a8_set_preq_override_for_test(-1);
            CHECK(diff_m1 == 0u);

            exl3_w4a8_set_sk_override_for_test(-1);
            exl3_w4a8_set_bm16_pf_override_for_test(-1);
            std::printf("  ok   w4a8_dense12_9b kb=%u cb=%u K=%u N=%u simt_vs_bm16pf1=%zu bm16(pf x sk x M)=%zu "
                        "simt(sk x M)=%zu m1_fused=%zu nonfinite=%zu\n",
                        cf.kb, cf.cb, K, N, diff_anchor, diff_bm16, diff_simt, diff_m1, nonfin);
        }
    }
    exl3_w4a8_set_sk_override_for_test(-1);
    exl3_w4a8_set_bm16_pf_override_for_test(-1);
}

// ============================================================================
// [12-9b-2] Shared gate+up (`M = 5..16`: `prep` + `shared_gu_bm16` + reduce) with the deep trellis pipeline and the
//   zero-`sum_a` `mul24` chain: `PF = 4` (default) == `PF = 1`, for every Split-K the launcher allows, and each row
//   == the same row computed alone through the `M = 1` fused SIMT `shared_gu_sk` (offset-binary dots + `sum_a`
//   fixup, untouched by [12-9B]) -> pins the signed-weight path to an independent implementation.
// ============================================================================
void test_exl3_w4a8_shared_bm16_pf_zero_sum_12_9b() {
    std::printf("[12-9b-2] EXL3 W4A8 shared gate+up bm16: pipeline depth + zero-sum_a (0-bit-diff vs M=1 SIMT)...\n");
    Rng         r(12092);
    void* const st = gpu.st->native_handle();

    const struct {
        uint32_t kbg, kbu;
        uint8_t  cb;
    } cfgs[] = {
        {4u, 4u, kExl3CodebookMul24}, {5u, 8u, kExl3CodebookMul24}, {6u, 4u, kExl3CodebookMul24},
        {4u, 4u, kExl3CodebookMul1},  {8u, 5u, kExl3CodebookMul1},
    };
    for (const auto& cf : cfgs) {
        for (const auto& sh : {std::pair<uint32_t, uint32_t>{2048u, 512u}, std::pair<uint32_t, uint32_t>{1024u, 1280u}}) {
            constexpr uint32_t M_max = 16u;
            const uint32_t     K = sh.first, I = sh.second;
            const auto         tg = rand_trellis(r, K, I, cf.kbg), tu = rand_trellis(r, K, I, cf.kbu);
            const auto         gs = rand_f16_signs(r, K), us = rand_f16_signs(r, K);
            const auto         gv = rand_f16_scales(r, I, 0.05, 0.16), uv = rand_f16_scales(r, I, 0.05, 0.16);
            const auto         x  = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.7);
            const auto         gi = rand_bf16(r, K, 0.05);

            DeviceBuffer   d_tg = dup(tg), d_tu = dup(tu), d_gs = dup(gs), d_us = dup(us), d_gv = dup(gv), d_uv = dup(uv);
            DeviceBuffer   d_x = dup(x), d_gi = dup(gi);
            Exl3LinearView gw{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), K, I, cf.kbg, cf.cb};
            Exl3LinearView uw{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), K, I, cf.kbu, cf.cb};

            const uint64_t ws_bytes = exl3_w4a8_dense_ws_bytes(M_max, K, I);
            DeviceBuffer   d_ws     = dalloc(ws_bytes);
            DeviceBuffer   d_mid1 = dalloc(uint64_t(M_max) * I * 2u), d_sg1 = dalloc(uint64_t(M_max) * 4u);
            DeviceBuffer   d_mid  = dalloc(uint64_t(M_max) * I * 2u), d_sg = dalloc(uint64_t(M_max) * 4u);

            // Per-row M = 1 reference (fused SIMT `shared_gu_sk<.., 1>` + `shared_gu_reduce<.., false>`).
            exl3_w4a8_set_sk_override_for_test(0);
            exl3_w4a8_set_bm16_pf_override_for_test(-1);
            for (uint32_t m = 0u; m < M_max; ++m) {
                launch_exl3_w4a8_shared_gate_up(st, static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(m) * K * 2u, gw,
                                                uw, d_gi.dev_ptr(),
                                                static_cast<uint8_t*>(d_mid1.dev_ptr()) + uint64_t(m) * I * 2u,
                                                static_cast<uint8_t*>(d_sg1.dev_ptr()) + uint64_t(m) * 4u,
                                                d_ws.dev_ptr(), 1u);
            }
            sync();
            const auto mid1 = dl<uint16_t>(d_mid1.view(), static_cast<size_t>(M_max) * I);
            const auto sg1  = dl<float>(d_sg1.view(), M_max);

            // `mid` must be bit-identical; the sigmoid gate keeps the [10a-3] tolerance (it is computed by a different
            // kernel on the M = 1 path and is not touched by [12-9B]).
            size_t diff   = 0u;
            double max_sg = 0.0;
            for (int pf : {1, 4}) {
                for (int sk : {0, 1, 3}) {
                    exl3_w4a8_set_bm16_pf_override_for_test(pf);
                    exl3_w4a8_set_sk_override_for_test(sk);
                    for (uint32_t M : {5u, 8u, 13u, 16u}) {
                        CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                        launch_exl3_w4a8_shared_gate_up(st, d_x.dev_ptr(), gw, uw, d_gi.dev_ptr(), d_mid.dev_ptr(),
                                                        d_sg.dev_ptr(), d_ws.dev_ptr(), M);
                        sync();
                        const auto mid = dl<uint16_t>(d_mid.view(), static_cast<size_t>(M) * I);
                        const auto sg  = dl<float>(d_sg.view(), M);
                        size_t     d   = 0u;
                        for (size_t i = 0u; i < static_cast<size_t>(M) * I; ++i) {
                            if (mid[i] != mid1[i]) ++d;
                        }
                        for (uint32_t m = 0u; m < M; ++m) {
                            max_sg = std::max<double>(max_sg, std::fabs(static_cast<double>(sg[m]) - sg1[m]));
                        }
                        if (d != 0u) {
                            std::fprintf(stderr, "  FAIL w4a8_shared12_9b pf=%d sk=%d M=%u diff=%zu\n", pf, sk, M, d);
                        }
                        diff += d;
                    }
                }
            }
            CHECK(diff == 0u);
            CHECK(max_sg < 1e-6);
            std::printf("  ok   w4a8_shared12_9b kb=%u/%u cb=%u K=%u I=%u (pf x sk x M) diff_vs_m1=%zu max_sg_diff=%.2e\n",
                        cf.kbg, cf.kbu, cf.cb, K, I, diff, max_sg);
        }
    }
    exl3_w4a8_set_sk_override_for_test(-1);
    exl3_w4a8_set_bm16_pf_override_for_test(-1);
}

// ============================================================================
// [12-9b-3] SIMT dedup MoE after [12-9B]: K-half streamed fused `dedup_w13` (LDS ~40.3 -> ~16.7 KiB at 8-pair tiles,
//   epilogue `sm` aliased onto the activation rows), zero-`sum_a` `mul24` `dedup_w13` / `dedup_w13_preq` / `dedup_w2`,
//   and the 4- vs 8-pair tile knob (`MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M`).
//   Reference = the per-token `M = 1` fused SIMT MoE and the dedup-OFF M-row run (`simt_w13` / `simt_w2`: offset-binary
//   dots + `sum_a` fixup, single-pass LDS, NOT touched by [12-9B]) -> an independent anchor for the sign change, the
//   K split and the tile grouping. K = 2048 (two full halves), 1536 (K-half 1 owned by waves 0..3 only) and 1024
//   (single half); `same`-prompt routing gives `cnt == M` rows per expert (MR = 8 at M >= 8, several tiles at M = 16).
// ============================================================================
void test_exl3_w4a8_dedup_khalf_zero_sum_12_9b() {
    std::printf("[12-9b-3] EXL3 W4A8 SIMT dedup MoE: K-half LDS + zero-sum_a + tile knob (0-bit-diff vs SIMT)...\n");
    Rng r(12093);
    constexpr uint32_t topk = 8u, M_max = 16u, kPool = 4u;
    enum class Route { SamePrompt, Distinct, DupInvalid };

    auto run = [&](uint8_t cb_gu, uint8_t cb_d, uint32_t kgb, uint32_t kub, uint32_t kdb, uint32_t E, uint32_t K,
                   uint32_t I, uint32_t N, Route route, bool ovf) {
        const size_t e_tr_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kgb);
        const size_t e_tr_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kub);
        const size_t e_tr_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kdb);

        std::vector<std::vector<int16_t>> pg, pu, pd;
        for (uint32_t i = 0u; i < kPool; ++i) {
            pg.push_back(rand_trellis(r, K, I, kgb));
            pu.push_back(rand_trellis(r, K, I, kub));
            pd.push_back(rand_trellis(r, I, N, kdb));
        }
        std::vector<int16_t>  tg(E * e_tr_g), tu(E * e_tr_u), td(E * e_tr_d);
        std::vector<uint16_t> gsuh(E * K), usuh(E * K), dsuh(E * I), gsvh(E * I), usvh(E * I), dsvh(E * N);
        for (uint32_t e = 0u; e < E; ++e) {
            std::copy(pg[e % kPool].begin(), pg[e % kPool].end(), tg.begin() + static_cast<ptrdiff_t>(e * e_tr_g));
            std::copy(pu[e % kPool].begin(), pu[e % kPool].end(), tu.begin() + static_cast<ptrdiff_t>(e * e_tr_u));
            std::copy(pd[e % kPool].begin(), pd[e % kPool].end(), td.begin() + static_cast<ptrdiff_t>(e * e_tr_d));
            auto gs0 = rand_f16_signs(r, K), us0 = rand_f16_signs(r, K), ds0 = rand_f16_signs(r, I);
            auto gv0 = rand_f16_scales(r, I, 0.05, 0.16), uv0 = rand_f16_scales(r, I, 0.05, 0.16);
            auto dv0 = rand_f16_scales(r, N, ovf ? 0.9 : 0.05, ovf ? 1.5 : 0.16);
            std::copy(gs0.begin(), gs0.end(), gsuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(us0.begin(), us0.end(), usuh.begin() + static_cast<ptrdiff_t>(e * K));
            std::copy(ds0.begin(), ds0.end(), dsuh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(gv0.begin(), gv0.end(), gsvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(uv0.begin(), uv0.end(), usvh.begin() + static_cast<ptrdiff_t>(e * I));
            std::copy(dv0.begin(), dv0.end(), dsvh.begin() + static_cast<ptrdiff_t>(e * N));
        }
        const auto           x = rand_bf16(r, static_cast<size_t>(M_max) * K, ovf ? 4.0 : 0.7);
        std::vector<int32_t> ids(M_max * topk);
        std::vector<float>   wts(M_max * topk);
        for (uint32_t m = 0u; m < M_max; ++m) {
            for (uint32_t k = 0u; k < topk; ++k) {
                int32_t id = 0;
                switch (route) {
                    case Route::SamePrompt: id = static_cast<int32_t>((3u + 7u * k) % E); break;
                    case Route::Distinct:   id = static_cast<int32_t>((m * 11u + k * 8u) % E); break;
                    case Route::DupInvalid:
                        // Even tokens: all 8 slots hit ONE expert (duplicate (expert, token) rows, several tiles of the
                        // same expert). Odd tokens: dropped pairs (id < 0, id >= E).
                        id = ((m & 1u) == 0u) ? static_cast<int32_t>(5u % E)
                                              : ((k == 2u) ? -1
                                                           : ((k == 5u) ? static_cast<int32_t>(E + 3u)
                                                                        : static_cast<int32_t>((m * 3u + k) % E)));
                        break;
                }
                ids[m * topk + k] = id;
                wts[m * topk + k] = ovf ? 12.0f : static_cast<float>(0.05 + 0.02 * ((m + k) & 3u));
            }
        }

        DeviceBuffer     d_tg = dup(tg), d_tu = dup(tu), d_td = dup(td);
        DeviceBuffer     d_gs = dup(gsuh), d_us = dup(usuh), d_ds = dup(dsuh);
        DeviceBuffer     d_gv = dup(gsvh), d_uv = dup(usvh), d_dv = dup(dsvh);
        DeviceBuffer     d_x  = dup(x), d_ids = dup(ids), d_wts = dup(wts);
        Exl3MoeGroupView gv{d_tg.dev_ptr(), d_gs.dev_ptr(), d_gv.dev_ptr(), E, K, I, kgb, cb_gu};
        Exl3MoeGroupView uv{d_tu.dev_ptr(), d_us.dev_ptr(), d_uv.dev_ptr(), E, K, I, kub, cb_gu};
        Exl3MoeGroupView dv{d_td.dev_ptr(), d_ds.dev_ptr(), d_dv.dev_ptr(), E, I, N, kdb, cb_d};

        const uint64_t ws_bytes = exl3_w4a8_moe_ws_bytes(M_max, topk, E, K, I, N);
        DeviceBuffer   d_ws   = dalloc(ws_bytes);
        exl3_w4a8_moe_set_i64_override_for_test(1);  // tests below 0x5A-poison d_ws before each call
        DeviceBuffer   d_y1   = dalloc(static_cast<uint64_t>(M_max) * N * 4u);
        DeviceBuffer   d_yref = dalloc(static_cast<uint64_t>(M_max) * N * 4u);
        DeviceBuffer   d_y    = dalloc(static_cast<uint64_t>(M_max) * N * 4u);

        // Per-token M = 1 fused SIMT reference (never touches a dedup path).
        for (uint32_t m = 0u; m < M_max; ++m) {
            launch_exl3_w4a8_moe_forward(gpu.st->native_handle(),
                                         static_cast<const uint8_t*>(d_x.dev_ptr()) + uint64_t(m) * K * 2u,
                                         static_cast<const uint8_t*>(d_ids.dev_ptr()) + uint64_t(m) * topk * 4u,
                                         static_cast<const uint8_t*>(d_wts.dev_ptr()) + uint64_t(m) * topk * 4u, gv, uv,
                                         dv, static_cast<uint8_t*>(d_y1.dev_ptr()) + uint64_t(m) * N * 4u,
                                         d_ws.dev_ptr(), 1u, topk, true, 17u);
        }
        sync();
        const auto y1 = dl<float>(d_y1.view(), static_cast<size_t>(M_max) * N);

        // {preq mode, 4-pair-tile max M}: fused (K-half) dedup with the default tile split (4-pair M <= 7, 8-pair above),
        // 4-pair tiles everywhere, 8-pair tiles everywhere; pre-quantized SIMT dedup with 8-pair tiles everywhere and
        // with the default split. The dedup WMMA min M is 17, so every mode stays on the SIMT `sdot4` kernels.
        const struct {
            int         preq, tile4_max_m;
            const char* name;
        } modes[] = {{0, -1, "fused/default"}, {0, 16, "fused/tile4"}, {0, 0, "fused/tile8"},
                     {1, 0, "preq/tile8"},     {1, -1, "preq/default"}};

        size_t diff = 0u, diff_m1 = 0u, nonfinite = 0u;
        exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(17);
        for (uint32_t M : {2u, 3u, 5u, 8u, 12u, 16u}) {
            exl3_w4a8_moe_set_dedup_override_for_test(0);
            launch_exl3_w4a8_moe_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), gv,
                                         uv, dv, d_yref.dev_ptr(), d_ws.dev_ptr(), M, topk, true, 17u);
            sync();
            const auto yref = dl<float>(d_yref.view(), static_cast<size_t>(M) * N);

            exl3_w4a8_moe_set_dedup_override_for_test(16);
            for (const auto& md : modes) {
                exl3_w4a8_set_preq_override_for_test(md.preq);
                exl3_w4a8_moe_set_dedup_tile4_max_m_override_for_test(md.tile4_max_m);
                // Garbage everywhere: stale `xg_sum / xu_sum / mid_sum` can never be picked up.
                CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));
                launch_exl3_w4a8_moe_forward(gpu.st->native_handle(), d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(),
                                             gv, uv, dv, d_y.dev_ptr(), d_ws.dev_ptr(), M, topk, true, 17u);
                sync();
                const auto y = dl<float>(d_y.view(), static_cast<size_t>(M) * N);
                size_t     d_mode = 0u;
                for (size_t i = 0u; i < static_cast<size_t>(M) * N; ++i) {
                    if (!std::isfinite(y[i])) ++nonfinite;
                    if (f32_bits(y[i]) != f32_bits(yref[i])) ++d_mode;
                    if (!ovf && f32_bits(y[i]) != f32_bits(y1[i])) ++diff_m1;
                }
                if (d_mode != 0u) {
                    std::fprintf(stderr, "  FAIL w4a8_dedup12_9b mode=%s M=%u diff=%zu\n", md.name, M, d_mode);
                }
                diff += d_mode;
            }
        }
        CHECK(nonfinite == 0u);
        CHECK(diff == 0u);
        CHECK(diff_m1 == 0u);
        exl3_w4a8_moe_set_i64_override_for_test(-1);
        std::printf("  ok   w4a8_dedup12_9b cb=%u/%u (%u/%u/%u) E=%u K=%u I=%u N=%u %-11s %s M=2..16 x5 modes "
                    "diff_vs_simt=%zu diff_vs_m1=%zu nonfinite=%zu\n",
                    cb_gu, cb_d, kgb, kub, kdb, E, K, I, N,
                    route == Route::SamePrompt ? "same" : (route == Route::Distinct ? "distinct" : "dup+invalid"),
                    ovf ? "OVF " : "norm", diff, diff_m1, nonfinite);
    };

    const uint8_t c1 = kExl3CodebookMul1, c24 = kExl3CodebookMul24;
    // Real-model shape (K = 2048: two full K-halves, I = 512, N = 2048), uniform codebooks x k_bits x routes.
    for (uint8_t cb : {c24, c1}) {
        for (const auto& kb : {std::array<uint32_t, 3>{4u, 4u, 4u}, std::array<uint32_t, 3>{5u, 6u, 5u},
                               std::array<uint32_t, 3>{6u, 4u, 6u}}) {
            for (Route rt : {Route::SamePrompt, Route::Distinct, Route::DupInvalid}) {
                run(cb, cb, kb[0], kb[1], kb[2], 64u, 2048u, 512u, 2048u, rt, false);
            }
        }
        run(cb, cb, 4u, 4u, 4u, 64u, 2048u, 512u, 2048u, Route::SamePrompt, true); // int64 overflow replay
    }
    // Mixed gate/up vs down codebooks (zero-`sum_a` on exactly one side), small E (experts span several tiles).
    run(c24, c1, 4u, 5u, 4u, 6u, 2048u, 256u, 1024u, Route::SamePrompt, false);
    run(c1, c24, 5u, 4u, 6u, 6u, 2048u, 256u, 1024u, Route::DupInvalid, false);
    // K = 1536: K-half 1 has only 4 chunks (stored by waves 0..3 / 8..11); K = 1024: single K-half.
    for (uint8_t cb : {c24, c1}) {
        run(cb, cb, 4u, 6u, 5u, 8u, 1536u, 256u, 512u, Route::SamePrompt, false);
        run(cb, cb, 6u, 4u, 4u, 8u, 1536u, 256u, 512u, Route::DupInvalid, false);
        run(cb, cb, 5u, 5u, 4u, 8u, 1024u, 384u, 512u, Route::SamePrompt, false);
    }

    exl3_w4a8_moe_set_dedup_override_for_test(-1);
    exl3_w4a8_set_preq_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_wmma_min_m_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_tile4_max_m_override_for_test(-1);
}

// ============================================================================
void test_exl3_hs_dedup_rescore_12_9() {
    std::printf("[12-9A] EXL3 HeadScreen dedup + load-balanced rescore vs legacy (0-bit-diff, skewed rows)...\n");
    Rng r(12091);

    struct HsOut {
        std::vector<int32_t>        ids;
        std::vector<uint32_t>       bits;
        std::vector<Exl3HsRowStats> st;
    };

    auto run_case = [&](uint32_t V, uint32_t K, uint32_t k_bits, uint8_t cb, bool small_v) {
        const uint32_t M_max = 16u, chunk_n = std::min<uint32_t>(V, 2048u), nblk = V / 128u;
        const auto     tr    = rand_trellis(r, K, V, k_bits);
        const auto     suh   = rand_f16_signs(r, K);
        auto           svh   = rand_f16_scales(r, V, 0.05, 0.06); // near-uniform column scales -> flat logit spread
        auto           x     = rand_bf16(r, static_cast<size_t>(M_max) * K, 0.5);
        if (!small_v) {
            // Large vocabulary: 600 boosted columns spread over ~300 blocks on both sides of block 256 keep the
            // candidate lists short enough that at least some rows are rescored instead of overflowing.
            for (uint32_t j = 0u; j < 600u; ++j) {
                const uint32_t n = (j * 67u + 3u) % V;
                svh[n] = f32_to_fp16_rne(fp16_to_f32(svh[n]) * 8.0f);
            }
        }
        // Skewed candidate counts: a few huge channels over a scaled-down bulk (coarse int8 activations -> loose bound).
        auto spike = [&](uint32_t row, float bulk, float amp, uint32_t n_spk) {
            for (uint32_t k = 0u; k < K; ++k) x[static_cast<size_t>(row) * K + k] = f2b(b2f(x[static_cast<size_t>(row) * K + k]) * bulk);
            for (uint32_t oc = 0u; oc < n_spk; ++oc) {
                x[static_cast<size_t>(row) * K + (oc * 509u) % K] = f2b(((oc & 1u) ? -1.0f : 1.0f) * amp);
            }
        };
        spike(1u, 0.02f, 60.0f, 4u);
        spike(5u, 0.10f, 30.0f, 2u);
        spike(6u, 0.30f, 12.0f, 2u);
        std::copy(x.begin() + 8u * K, x.begin() + 9u * K, x.begin() + 9u * K);   // row 9  = row 8
        std::copy(x.begin() + 1u * K, x.begin() + 2u * K, x.begin() + 13u * K);  // row 13 = row 1 (two heavy rows)

        DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
        Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, V, k_bits, cb};
        CHECK(exl3_hs_view_supported(wv));

        const auto   sz  = exl3_hs_table_sizes(V, K);
        const auto   sz2 = exl3_hs2_table_sizes(V, K);
        DeviceBuffer d_chunk = dalloc(static_cast<uint64_t>(K) * chunk_n * 2u);
        DeviceBuffer d_q4    = dalloc(sz.q4_bytes);
        DeviceBuffer d_gs    = dalloc(sz.gscale_bytes);
        DeviceBuffer d_beta  = dalloc(sz.beta_bytes);
        DeviceBuffer d_srow  = dalloc(sz.srow_bytes);
        DeviceBuffer d_wl2   = dalloc(sz.wl2_bytes);
        DeviceBuffer d_q2    = dalloc(sz2.q2_bytes);
        DeviceBuffer d_beta2 = dalloc(sz2.beta_bytes);
        DeviceBuffer d_ws    = dalloc(exl3_hs_workspace_bytes(M_max, V));
        DeviceBuffer d_xrot  = dalloc(static_cast<uint64_t>(M_max) * K * 2u);
        DeviceBuffer d_ref   = dalloc(static_cast<uint64_t>(M_max) * V * 4u);
        DeviceBuffer d_ids   = dalloc(static_cast<uint64_t>(M_max) * 4u);
        DeviceBuffer d_vals  = dalloc(static_cast<uint64_t>(M_max) * 4u);

        launch_exl3_hs_build(gpu.st->native_handle(), wv, d_chunk.dev_ptr(), chunk_n, d_q4.dev_ptr(), d_gs.dev_ptr(),
                             d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_q2.dev_ptr(), d_beta2.dev_ptr());
        launch_exl3_gemv_mr(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref.dev_ptr(), M_max, true, d_xrot.dev_ptr(),
                            nullptr);
        sync();
        const auto ref_logits = dl<float>(d_ref.view(), static_cast<size_t>(M_max) * V);

        auto run = [&](uint32_t M, bool two_bit, int dedup, int grid) {
            exl3_hs_set_dedup_override_for_test(dedup, grid);
            CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(M) * 4u));
            CHECK_OK(gpu.st->memset_async(d_vals.view(), 0x00, static_cast<uint64_t>(M) * 4u));
            launch_exl3_hs_pipeline(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                    d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_ws.dev_ptr(),
                                    d_xrot.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M,
                                    two_bit ? d_q2.dev_ptr() : nullptr, two_bit ? d_beta2.dev_ptr() : nullptr, nullptr);
            sync();
            HsOut o;
            o.ids  = dl<int32_t>(d_ids.view(), M);
            o.bits = dl<uint32_t>(d_vals.view(), M);
            o.st.resize(M);
            // Read while the override is still set: `uniq_blks` is reported for the ACTIVE rescore mode only.
            for (uint32_t m = 0u; m < M; ++m) {
                exl3_hs_read_row_stats(gpu.st->native_handle(), d_ws.dev_ptr(), V, m, &o.st[m]);
            }
            return o;
        };

        exl3_hs_set_mode_override_for_test(-1, 1); // M >= 2 with q2 / beta2 -> [12-3] 1-pass 2-bit screen + refine4
        for (bool two_bit : {false, true}) {
            for (uint32_t M : {16u, 8u, 4u, 1u}) {
                const HsOut leg = run(M, two_bit, 0, 0);

                // 1. Legacy == full-vocabulary exact argmax (lowest id wins ties).
                size_t   bad_ref = 0u;
                uint32_t resc = 0u, fbk = 0u, cand_sum = 0u, cand_min = 0xFFFFFFFFu, cand_max = 0u;
                for (uint32_t m = 0u; m < M; ++m) {
                    int32_t best_id = -1;
                    float   best_v  = -std::numeric_limits<float>::infinity();
                    for (uint32_t v = 0u; v < V; ++v) {
                        const float lv = ref_logits[static_cast<size_t>(m) * V + v];
                        if (std::isfinite(lv) && (best_id < 0 || lv > best_v)) {
                            best_id = static_cast<int32_t>(v);
                            best_v  = lv;
                        }
                    }
                    if (leg.ids[m] != best_id || leg.bits[m] != f32_bits(best_v)) {
                        if (bad_ref < 4u) {
                            std::fprintf(stderr, "  [12-9A legacy V=%u kb=%u cb=%u 2bit=%d M=%u m=%u] got (%d, 0x%08x) want (%d, 0x%08x)\n",
                                         V, k_bits, cb, two_bit ? 1 : 0, M, m, leg.ids[m], leg.bits[m], best_id,
                                         f32_bits(best_v));
                        }
                        ++bad_ref;
                    }
                    if (leg.st[m].need_fb == 0u && leg.st[m].late_fb == 0u) {
                        ++resc;
                        cand_sum += leg.st[m].cand_cnt;
                        cand_min = std::min(cand_min, leg.st[m].cand_cnt);
                        cand_max = std::max(cand_max, leg.st[m].cand_cnt);
                    } else {
                        ++fbk;
                    }
                }
                CHECK(bad_ref == 0u);
                // V = 4096: `cand_cnt <= V <= kHsCandCap`, so no row can overflow into the late fallback.
                if (small_v) CHECK(resc > 0u);

                // 2. Dedup (every grid) == legacy, bit for bit; stats consistent.
                uint32_t uniq_sum_def = 0u;
                for (int grid : {0, 1, 3, 64, 503}) {
                    const HsOut dd = run(M, two_bit, 1, grid);
                    size_t   bad = 0u, bad_st = 0u;
                    uint32_t uniq_sum = 0u;
                    for (uint32_t m = 0u; m < M; ++m) {
                        if (dd.ids[m] != leg.ids[m] || dd.bits[m] != leg.bits[m]) {
                            if (bad < 4u) {
                                std::fprintf(stderr, "  [12-9A dedup V=%u kb=%u cb=%u 2bit=%d M=%u grid=%d m=%u] dedup (%d, 0x%08x) legacy (%d, 0x%08x) cand=%u uniq=%u\n",
                                             V, k_bits, cb, two_bit ? 1 : 0, M, grid, m, dd.ids[m], dd.bits[m],
                                             leg.ids[m], leg.bits[m], dd.st[m].cand_cnt, dd.st[m].uniq_blks);
                            }
                            ++bad;
                        }
                        const Exl3HsRowStats& a = leg.st[m];
                        const Exl3HsRowStats& b = dd.st[m];
                        if (a.cand_cnt != b.cand_cnt || a.need_fb != b.need_fb || a.late_fb != b.late_fb) ++bad_st;
                        if (a.uniq_blks != 0u) ++bad_st; // legacy never queues blocks
                        if (b.need_fb == 0u && b.late_fb == 0u) {
                            if (b.uniq_blks > std::min(b.cand_cnt, nblk)) ++bad_st;
                            if ((b.uniq_blks == 0u) != (b.cand_cnt == 0u)) ++bad_st;
                            uniq_sum += b.uniq_blks;
                        } else if (b.uniq_blks != 0u) {
                            ++bad_st; // fallback rows queue nothing
                        }
                    }
                    CHECK(bad == 0u);
                    CHECK(bad_st == 0u);
                    if (grid == 0) uniq_sum_def = uniq_sum;
                    else CHECK(uniq_sum == uniq_sum_def); // the queue does not depend on the grid
                }
                // V = 4096 has 32 blocks: any rescored row with more than 32 candidates shares blocks.
                if (small_v && M >= 4u) CHECK(cand_sum > uniq_sum_def);
                std::printf("  ok   hs_dedup V=%-5u K=%u kb=%u cb=%u 2bit=%d M=%-2u rescored=%u fallback=%u cand[min=%u max=%u sum=%u] "
                            "uniq_blk_sum=%u (%.1fx fewer exact block dots) 0-bit-diff x5 grids\n",
                            V, K, k_bits, cb, two_bit ? 1 : 0, M, resc, fbk, (resc != 0u) ? cand_min : 0u, cand_max,
                            cand_sum, uniq_sum_def,
                            (uniq_sum_def != 0u) ? static_cast<double>(cand_sum) / static_cast<double>(uniq_sum_def) : 0.0);
            }
        }
        exl3_hs_set_mode_override_for_test(-1, -1);
        exl3_hs_set_dedup_override_for_test(-1, 0);
    };

    for (uint32_t k_bits : {4u, 6u, 8u}) {
        for (uint8_t cb : {kExl3CodebookMul1, kExl3CodebookMul24}) {
            run_case(4096u, 2048u, k_bits, cb, /*small_v=*/true);
        }
    }
    // > 256 blocks: second compaction pass + queue segments longer than one pass (production k_bits / codebook).
    run_case(40960u, 2048u, 6u, kExl3CodebookMul24, /*small_v=*/false);
}

// ============================================================================
// [P16-W9] M = 8, K = 2048 multi-row 2-bit HeadScreen (`k_exl3_hs_screen2_wmma`, multi2_mode = 1) vs the 4-bit screens.
// The 1x serving default (`MAGNETO_EXL3_HS_2BIT` unset, V >= 200000) passes q2 / beta2 to `launch_exl3_hs_pipeline`
// for every M >= 2 chunk, so this checks, for BOTH EXL3 codebooks (mul1 = 2, mul24 = 3):
//   1. q2 / beta2 passed (2-bit screen + 4-bit refine) and q2 / beta2 == nullptr (4-bit screens) return bit-identical
//      `(id, value)` for all 8 rows, and both equal the exact `launch_exl3_gemv_mr` argmax (0-bit-diff);
//   2. the shapes cover the multi-pass vocab loop (V = 65,664 > 480 blocks * 128 rows = 61,440: the first 33 blocks take
//      a second 16-row tile per wave) and a short (1152-row) tail chunk of the 2048-row table build;
//   3. activation edge cases through `k_exl3_hs_prep_a` (K = 2048, one group per thread): tiny magnitudes (rows with
//      |x| ~ 2^-14), huge isolated spikes, all-negative rows and a ~300x boosted head so the bound is non-vacuous.
// Wave count of the screen at V = 248,320: min(ceil(V / 64), 480) = 480 blocks * 8 waves = 3840 waves, outside the
// gfx1201 `2048 k +- 64` dispatch-stall bands (1984..2112, 4032..4160).
// ============================================================================
void test_exl3_hs_m8_2bit_vs_4bit_p16_w9() {
    std::printf("[P16-W9] EXL3 M=8 K=2048 multi-row 2-bit HeadScreen vs 4-bit (mul1 + mul24): 0-bit-diff...\n");
    Rng r(160901);

    auto run_case = [&](uint32_t V, uint32_t k_bits, uint8_t cb) {
        constexpr uint32_t M = 8u, K = 2048u, kBoost = 32u;
        const uint32_t     chunk_n = 2048u;
        const auto         tr  = rand_trellis(r, K, V, k_bits);
        const auto         suh = rand_f16_signs(r, K);
        auto               svh = rand_f16_scales(r, V, 0.04, 0.14);
        for (uint32_t i = 0u; i < kBoost; ++i) {
            svh[(i * 127u + 5u) % V] = f32_to_fp16_rne((i & 1u) ? 30.0f : -30.0f);
        }
        auto x = rand_bf16(r, static_cast<size_t>(M) * K, 0.7);
        for (uint32_t k = 0u; k < K; ++k) {
            x[5u * K + k] = f2b(static_cast<float>(r.gauss() * 0x1.0p-14));                      // tiny dynamic range
            const bool  spike = (k % 257u) == 3u;
            x[6u * K + k] = f2b(static_cast<float>(r.gauss() * (spike ? 500.0 : 0.05)));         // isolated spikes
            x[7u * K + k] = f2b(-std::fabs(static_cast<float>(r.gauss() * 40.0)) - 0.25f);       // all negative
        }

        DeviceBuffer   d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
        Exl3LinearView wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, V, k_bits, cb};
        CHECK(exl3_hs_view_supported(wv));

        const auto   sz  = exl3_hs_table_sizes(V, K);
        const auto   sz2 = exl3_hs2_table_sizes(V, K);
        DeviceBuffer d_chunk = dalloc(static_cast<uint64_t>(K) * chunk_n * 2u);
        DeviceBuffer d_q4    = dalloc(sz.q4_bytes);
        DeviceBuffer d_gs    = dalloc(sz.gscale_bytes);
        DeviceBuffer d_beta  = dalloc(sz.beta_bytes);
        DeviceBuffer d_srow  = dalloc(sz.srow_bytes);
        DeviceBuffer d_wl2   = dalloc(sz.wl2_bytes);
        DeviceBuffer d_q2    = dalloc(sz2.q2_bytes);
        DeviceBuffer d_beta2 = dalloc(sz2.beta_bytes);
        DeviceBuffer d_ws    = dalloc(exl3_hs_workspace_bytes(M, V));
        DeviceBuffer d_xrot  = dalloc(static_cast<uint64_t>(M) * K * 2u);
        DeviceBuffer d_ref   = dalloc(static_cast<uint64_t>(M) * V * 4u);
        DeviceBuffer d_ids   = dalloc(static_cast<uint64_t>(M) * 4u);
        DeviceBuffer d_vals  = dalloc(static_cast<uint64_t>(M) * 4u);

        launch_exl3_hs_build(gpu.st->native_handle(), wv, d_chunk.dev_ptr(), chunk_n, d_q4.dev_ptr(), d_gs.dev_ptr(),
                             d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_q2.dev_ptr(), d_beta2.dev_ptr());
        launch_exl3_gemv_mr(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_ref.dev_ptr(), M, true, d_xrot.dev_ptr(),
                            nullptr);
        sync();
        const auto           ref_logits = dl<float>(d_ref.view(), static_cast<size_t>(M) * V);
        std::vector<int32_t> ref_id(M, -1);
        std::vector<float>   ref_v(M, -std::numeric_limits<float>::infinity());
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t v = 0u; v < V; ++v) {
                const float lv = ref_logits[static_cast<size_t>(m) * V + v];
                if (std::isfinite(lv) && (ref_id[m] < 0 || lv > ref_v[m])) {
                    ref_id[m] = static_cast<int32_t>(v);
                    ref_v[m]  = lv;
                }
            }
        }

        struct PipeOut {
            std::vector<int32_t> ids;
            std::vector<float>   vals;
            uint32_t             max_cand = 0u;
            size_t               fb       = 0u;
        };
        const auto run_pipeline = [&](bool use_q2) {
            exl3_hs_set_mode_override_for_test(-1, 1);  // multi2_mode = 1 whenever q2 / beta2 are passed
            CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(M) * 4u));
            CHECK_OK(gpu.st->memset_async(d_vals.view(), 0x00, static_cast<uint64_t>(M) * 4u));
            launch_exl3_hs_pipeline(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                    d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_ws.dev_ptr(),
                                    d_xrot.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M,
                                    use_q2 ? d_q2.dev_ptr() : nullptr, use_q2 ? d_beta2.dev_ptr() : nullptr);
            sync();
            PipeOut out;
            out.ids  = dl<int32_t>(d_ids.view(), M);
            out.vals = dl<float>(d_vals.view(), M);
            for (uint32_t m = 0u; m < M; ++m) {
                Exl3HsRowStats st{};
                exl3_hs_read_row_stats(gpu.st->native_handle(), d_ws.dev_ptr(), V, m, &st);
                out.max_cand = std::max(out.max_cand, st.cand_cnt);
                if (st.need_fb != 0u || st.late_fb != 0u) ++out.fb;
            }
            return out;
        };

        const PipeOut p2 = run_pipeline(true);   // 2-bit multi-row screen (`k_exl3_hs_screen2_wmma`) + 4-bit refine
        const PipeOut p4 = run_pipeline(false);  // 4-bit screens only
        exl3_hs_set_mode_override_for_test(-1, -1);

        size_t bad_ref = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            if (p2.ids[m] != ref_id[m] || f32_bits(p2.vals[m]) != f32_bits(ref_v[m]) ||
                p4.ids[m] != ref_id[m] || f32_bits(p4.vals[m]) != f32_bits(ref_v[m])) {
                std::fprintf(stderr, "  [P16-W9 V=%u kb=%u cb=%u m=%u] 2bit (%d, %g) 4bit (%d, %g) want (%d, %g)\n", V,
                             k_bits, static_cast<unsigned>(cb), m, p2.ids[m], p2.vals[m], p4.ids[m], p4.vals[m],
                             ref_id[m], ref_v[m]);
                ++bad_ref;
            }
        }
        CHECK(bad_ref == 0u);
        CHECK(std::memcmp(p2.ids.data(), p4.ids.data(), M * sizeof(int32_t)) == 0);
        CHECK(std::memcmp(p2.vals.data(), p4.vals.data(), M * sizeof(float)) == 0);
        std::printf("  ok   hs_m8_2bit V=%u K=%u kb=%u cb=%u max_cand 2bit=%u 4bit=%u fb=%zu/%zu 0-bit-diff\n", V, K,
                    k_bits, static_cast<unsigned>(cb), p2.max_cand, p4.max_cand, p2.fb, p4.fb);
    };

    run_case(65664u, 4u, kExl3CodebookMul1);
    run_case(65664u, 6u, kExl3CodebookMul24);
}

// ============================================================================
// [P16-W10] (1) `MAGNETO_EXL3_HS_TOP16_DEDUP`: cross-row block-dedup exact rescore of `launch_exl3_hs_top16_wmma`
// (`k_exl3_hs_top16_dedup_compact` + `k_exl3_hs_top16_rescore_dedup`) vs the per-candidate `k_exl3_hs_top16_rescore_blocks`;
// (2) `MAGNETO_EXL3_HS_SCREEN_W10`: `k_exl3_hs_screen_wmma_w10` (LDS-staged activations, 3-deep weight ring, Mact <= 8) vs
// `k_exl3_hs_screen_wmma_v2` (pipeline) and `k_exl3_hs_top16_wmma_w10` vs `k_exl3_hs_top16_wmma` (kind 1; `only_w10` is the
// direct A/B incl. the whole `u_buf`; a K = 128 case has nch = 1, so every ring stage crosses a tile). Both must be 0-bit-diff: output ids / value bits, the whole `u_buf` region, and every value
// equals the dense exact `launch_exl3_gemv_mr` logit of its id (pipeline: the exact dense argmax).
//   Shapes: V = 4096 (32 blocks of 128 columns: the 64 / 240 candidates of every row collide heavily inside a row and
//   across rows; identical / near-identical rows + boosted columns packed into two blocks), V = 65664 (513 blocks, more
//   than 480 * 128 rows: waves iterate several tiles; mostly disjoint per-row candidate blocks, plus a K = 384 case with
//   an odd chunk count). M in {1, 4, 7, 8, 16}, both codebooks, KB in {4, 6}. The top-16 runs poison the WHOLE workspace
//   (0x5A) before every launch so a stale-scratch read in the new kernels cannot hide.
// ============================================================================
void test_exl3_hs_top16_dedup_p16_w10() {
    std::printf("[P16-W10] EXL3 HeadScreen top-16 cross-row dedup rescore + WMMA W10 screen: 0-bit-diff...\n");

    // Restores every override (and the WMMA_DIRECT env var, which would route the screens to the `_lds` twins) on exit.
    struct Guard {
        bool        had;
        std::string prev;
        Guard() : had(false) {
            const char* e = std::getenv("MAGNETO_EXL3_HS_WMMA_DIRECT");
            had           = (e != nullptr);
            if (had) prev = e;
            (void)unsetenv("MAGNETO_EXL3_HS_WMMA_DIRECT");
        }
        ~Guard() {
            exl3_hs_set_top16_dedup_override_for_test(-1);
            exl3_hs_set_screen_w10_override_for_test(-1);
            exl3_hs_set_mode_override_for_test(-1, -1);
            exl3_hs_set_wmma_v2_override_for_test(-1);
            exl3_hs_set_opt_override_for_test(-1);
            exl3_hs_set_wmma_tuned_override_for_test(-1);
            exl3_hs_set_dedup_override_for_test(-1, 0);
            exl3_hs_set_w2_override_for_test(-1, -1);
            if (had) (void)setenv("MAGNETO_EXL3_HS_WMMA_DIRECT", prev.c_str(), 1);
        }
    } guard;

    // Hook state: env/default is ON, override 0 / 1 force, -1 returns to env/default.
    exl3_hs_set_top16_dedup_override_for_test(-1);
    if (std::getenv("MAGNETO_EXL3_HS_TOP16_DEDUP") == nullptr) CHECK(exl3_hs_top16_dedup_active());
    exl3_hs_set_top16_dedup_override_for_test(0);
    CHECK(!exl3_hs_top16_dedup_active());
    exl3_hs_set_top16_dedup_override_for_test(1);
    CHECK(exl3_hs_top16_dedup_active());
    exl3_hs_set_top16_dedup_override_for_test(-1);
    if (std::getenv("MAGNETO_EXL3_HS_TOP16_DEDUP") == nullptr) CHECK(exl3_hs_top16_dedup_active());
    exl3_hs_set_screen_w10_override_for_test(-1);
    if (std::getenv("MAGNETO_EXL3_HS_SCREEN_W10") == nullptr) CHECK(!exl3_hs_screen_w10_active());  // [P16-W11] default off
    exl3_hs_set_screen_w10_override_for_test(0);
    CHECK(!exl3_hs_screen_w10_active());
    exl3_hs_set_screen_w10_override_for_test(1);
    CHECK(exl3_hs_screen_w10_active());
    exl3_hs_set_screen_w10_override_for_test(-1);
    if (std::getenv("MAGNETO_EXL3_HS_SCREEN_W10") == nullptr) CHECK(!exl3_hs_screen_w10_active());

    exl3_hs_set_dedup_override_for_test(1, 0);  // block-deduplicated pipeline rescore ...
    exl3_hs_set_w2_override_for_test(0, 1);     // ... with cross-row dedup

    struct Case {
        uint32_t    V, K, k_bits;
        uint8_t     cb;
        bool        heavy;  // true: identical rows + boosted columns packed into two blocks; false: sparse independent rows
        const char* name;
    };
    const Case cases[] = {
        {4096u, 2048u, 4u, kExl3CodebookMul1, true, "V4096-K2048-kb4-mul1-heavy"},
        {4096u, 2048u, 6u, kExl3CodebookMul24, true, "V4096-K2048-kb6-mul24-heavy"},
        {65664u, 2048u, 4u, kExl3CodebookMul24, false, "V65664-K2048-kb4-mul24-sparse"},
        {65664u, 384u, 6u, kExl3CodebookMul1, false, "V65664-K384-kb6-mul1-sparse"},
        // K = 128: nch = 1, so every chunk of the 3-deep W10 weight ring crosses a row-tile boundary.
        {65664u, 128u, 4u, kExl3CodebookMul24, false, "V65664-K128-kb4-mul24-sparse"},
    };
    const uint32_t Ms[] = {1u, 4u, 7u, 8u, 16u};
    constexpr uint32_t kRows = 16u;
    Rng                r(161001u);

    for (const Case& c : cases) {
        const uint32_t V = c.V, K = c.K;
        const auto     tr  = rand_trellis(r, K, V, c.k_bits);
        const auto     suh = rand_f16_signs(r, K);
        auto           svh = rand_f16_scales(r, V, 0.04, 0.14);
        auto           x   = rand_bf16(r, static_cast<size_t>(kRows) * K, 0.7);
        if (c.heavy) {
            for (uint32_t i = 0u; i < 48u; ++i) svh[5u * 128u + i] = f32_to_fp16_rne((i & 1u) ? 30.0f : -30.0f);
            for (uint32_t i = 0u; i < 24u; ++i) svh[17u * 128u + i * 3u] = f32_to_fp16_rne((i & 1u) ? -25.0f : 25.0f);
            for (uint32_t k = 0u; k < K; ++k) {
                x[3u * K + k]  = x[0u * K + k];   // identical rows
                x[11u * K + k] = x[0u * K + k];
                x[6u * K + k]  = x[1u * K + k];   // near-identical rows (one element differs)
                x[14u * K + k] = x[1u * K + k];
            }
            x[6u * K + 7u] = f2b(0.5f);
        } else {
            for (uint32_t i = 0u; i < 32u; ++i) svh[(i * 127u + 5u) % V] = f32_to_fp16_rne((i & 1u) ? 30.0f : -30.0f);
        }

        DeviceBuffer       d_tr = dup(tr), d_suh = dup(suh), d_svh = dup(svh), d_x = dup(x);
        Exl3LinearView     wv{d_tr.dev_ptr(), d_suh.dev_ptr(), d_svh.dev_ptr(), K, V, c.k_bits, c.cb};
        CHECK(exl3_hs_view_supported(wv));
        CHECK(exl3_hs_top16_supported(kRows, V, K));

        const uint32_t chunk_n  = std::min<uint32_t>(V, 2048u);
        const auto     sz       = exl3_hs_table_sizes(V, K);
        const auto     sz2      = exl3_hs2_table_sizes(V, K);
        const uint64_t ws_bytes = exl3_hs_workspace_bytes(kRows, V);
        DeviceBuffer   d_chunk  = dalloc(static_cast<uint64_t>(K) * chunk_n * 2u);
        DeviceBuffer   d_q4     = dalloc(sz.q4_bytes);
        DeviceBuffer   d_gs     = dalloc(sz.gscale_bytes);
        DeviceBuffer   d_beta   = dalloc(sz.beta_bytes);
        DeviceBuffer   d_srow   = dalloc(sz.srow_bytes);
        DeviceBuffer   d_wl2    = dalloc(sz.wl2_bytes);
        DeviceBuffer   d_q2     = dalloc(sz2.q2_bytes);
        DeviceBuffer   d_beta2  = dalloc(sz2.beta_bytes);
        DeviceBuffer   d_ws     = dalloc(ws_bytes);
        DeviceBuffer   d_xrot   = dalloc(static_cast<uint64_t>(kRows) * K * 2u);
        DeviceBuffer   d_ref    = dalloc(8ULL * V * 4u);
        DeviceBuffer   d_ids    = dalloc(static_cast<uint64_t>(kRows) * 16u * 4u);
        DeviceBuffer   d_vals   = dalloc(static_cast<uint64_t>(kRows) * 16u * 4u);
        launch_exl3_hs_build(gpu.st->native_handle(), wv, d_chunk.dev_ptr(), chunk_n, d_q4.dev_ptr(), d_gs.dev_ptr(),
                             d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_q2.dev_ptr(), d_beta2.dev_ptr());
        sync();

        // Dense exact reference logits [kRows, V] (gemv_mr in 8-row slices) + per-row exact argmax (lowest id on ties).
        std::vector<float> ref(static_cast<size_t>(kRows) * V);
        for (uint32_t m0 = 0u; m0 < kRows; m0 += 8u) {
            launch_exl3_gemv_mr(gpu.st->native_handle(),
                                static_cast<const uint8_t*>(d_x.dev_ptr()) + static_cast<uint64_t>(m0) * K * 2u, wv,
                                d_ref.dev_ptr(), 8u, true, d_xrot.dev_ptr(), nullptr);
            sync();
            const auto part = dl<float>(d_ref.view(), static_cast<size_t>(8u) * V);
            std::copy(part.begin(), part.end(), ref.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(m0) * V));
        }
        std::vector<int32_t>  ref_id(kRows, -1);
        std::vector<uint32_t> ref_bits(kRows, 0u);
        for (uint32_t m = 0u; m < kRows; ++m) {
            float best = -std::numeric_limits<float>::infinity();
            for (uint32_t v = 0u; v < V; ++v) {
                const float lv = ref[static_cast<size_t>(m) * V + v];
                if (std::isfinite(lv) && (ref_id[m] < 0 || lv > best)) {
                    ref_id[m] = static_cast<int32_t>(v);
                    best      = lv;
                }
            }
            ref_bits[m] = f32_bits(best);
        }

        struct Out {
            std::vector<int32_t>  ids;
            std::vector<uint32_t> vals;
            std::vector<uint32_t> ubuf;
        };
        const uint64_t Vp = (static_cast<uint64_t>(V) + 3u) & ~3ULL;
        // kind 0 = launch_exl3_hs_pipeline (4-bit), 1 = top-16 4-bit screen (n_resc 64), 2 = top-16 2-bit screen (n_resc 240).
        auto run = [&](uint32_t kind, uint32_t M, int dedup, int w10, int tuned) {
            Out o;
            exl3_hs_set_top16_dedup_override_for_test(dedup);
            exl3_hs_set_screen_w10_override_for_test(w10);
            exl3_hs_set_wmma_tuned_override_for_test(tuned);
            exl3_hs_set_wmma_v2_override_for_test(1);
            exl3_hs_set_opt_override_for_test(0);
            exl3_hs_set_mode_override_for_test(kind == 2u ? 1 : 0, -1);
            const uint32_t rows  = std::min<uint32_t>(M, kRows);
            const uint64_t u_len = (static_cast<uint64_t>(rows) * Vp * 4u + 255u) & ~255ULL;
            const uint64_t u_off = exl3_hs_workspace_bytes(M, V) - u_len;  // `u_buf` is the LAST workspace region
            if (kind != 0u) {
                CHECK_OK(gpu.st->memset_async(d_ws.view(), 0x5A, ws_bytes));  // whole-workspace poison (top-16 path)
            } else {
                CHECK_OK(gpu.st->memset_async(d_ws.view(u_off, u_len), 0xA5, u_len));
            }
            CHECK_OK(gpu.st->memset_async(d_ids.view(), 0xFF, static_cast<uint64_t>(kRows) * 16u * 4u));
            CHECK_OK(gpu.st->memset_async(d_vals.view(), 0xFF, static_cast<uint64_t>(kRows) * 16u * 4u));
            if (kind == 0u) {
                launch_exl3_hs_pipeline(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                        d_beta.dev_ptr(), d_srow.dev_ptr(), d_wl2.dev_ptr(), d_ws.dev_ptr(),
                                        d_xrot.dev_ptr(), d_ids.dev_ptr(), d_vals.dev_ptr(), M, nullptr, nullptr);
            } else {
                launch_exl3_hs_top16_wmma(gpu.st->native_handle(), d_x.dev_ptr(), wv, d_q4.dev_ptr(), d_gs.dev_ptr(),
                                          d_srow.dev_ptr(), d_ws.dev_ptr(), d_xrot.dev_ptr(), d_ids.dev_ptr(),
                                          d_vals.dev_ptr(), M, kind == 2u ? d_q2.dev_ptr() : nullptr);
            }
            sync();
            const size_t per = (kind == 0u) ? 1u : 16u;
            o.ids  = dl<int32_t>(d_ids.view(), static_cast<size_t>(M) * per);
            o.vals = dl<uint32_t>(d_vals.view(), static_cast<size_t>(M) * per);
            o.ubuf = dl<uint32_t>(d_ws.view(u_off, u_len), static_cast<size_t>(rows) * Vp);
            return o;
        };
        // Mode-independent exactness: pipeline = dense argmax; top-16 = dense exact logit bits, distinct ids, descending.
        auto exact_ok = [&](const Out& o, uint32_t kind, uint32_t M) {
            bool ok = true;
            if (kind == 0u) {
                for (uint32_t m = 0u; m < M; ++m) ok = ok && o.ids[m] == ref_id[m] && o.vals[m] == ref_bits[m];
                return ok;
            }
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const int32_t id = o.ids[static_cast<size_t>(m) * 16u + i];
                    if (id < 0 || static_cast<uint32_t>(id) >= V) {
                        ok = false;
                        continue;
                    }
                    ok = ok && o.vals[static_cast<size_t>(m) * 16u + i] ==
                                   f32_bits(ref[static_cast<size_t>(m) * V + static_cast<uint32_t>(id)]);
                    for (uint32_t j = 0u; j < i; ++j) ok = ok && o.ids[static_cast<size_t>(m) * 16u + j] != id;
                    if (i > 0u) {
                        const float a = bits_f32(o.vals[static_cast<size_t>(m) * 16u + i - 1u]);
                        const float b = bits_f32(o.vals[static_cast<size_t>(m) * 16u + i]);
                        ok            = ok && !(a < b);
                    }
                }
            }
            return ok;
        };
        auto same = [&](const Out& a, const Out& b) {
            return a.ids.size() == b.ids.size() && a.ubuf.size() == b.ubuf.size() &&
                   std::memcmp(a.ids.data(), b.ids.data(), a.ids.size() * sizeof(int32_t)) == 0 &&
                   std::memcmp(a.vals.data(), b.vals.data(), a.vals.size() * sizeof(uint32_t)) == 0 &&
                   std::memcmp(a.ubuf.data(), b.ubuf.data(), a.ubuf.size() * sizeof(uint32_t)) == 0;
        };

        static const char* const kKindName[3] = {"pipeline", "top16-4bit", "top16-2bit"};
        for (uint32_t kind = 0u; kind < 3u; ++kind) {
            for (const uint32_t M : Ms) {
                const Out base = run(kind, M, 0, 0, 1);   // legacy rescore + V2 screen: the reference configuration
                const Out both = run(kind, M, 1, 1, 1);   // dedup rescore + W10 screen (defaults)
                const Out only_dd  = run(kind, M, 1, 0, 1);
                const Out only_w10 = run(kind, M, 0, 1, 1);
                const Out jm8      = run(kind, M, 1, 1, 0);  // WMMA_TUNED = 0: JM = 8 forced (also for Mact <= 4)
                const bool ex = exact_ok(base, kind, M) && exact_ok(both, kind, M);
                const bool eq = same(base, both) && same(base, only_dd) && same(base, only_w10) && same(base, jm8);
                CHECK(ex);
                CHECK(eq);
                if (!ex || !eq) {
                    std::fprintf(stderr, "  [P16-W10 %s %s M=%u] exact=%d same(both)=%d dd=%d w10=%d jm8=%d\n", c.name,
                                 kKindName[kind], M, ex ? 1 : 0, same(base, both) ? 1 : 0, same(base, only_dd) ? 1 : 0,
                                 same(base, only_w10) ? 1 : 0, same(base, jm8) ? 1 : 0);
                }
            }
        }
        std::printf("  ok   p16_w10 %-32s M in {1,4,7,8,16} x {pipeline, top16 4-bit, top16 2-bit}\n", c.name);
    }
}

#include "test_p13_w1.inc"
#include "test_p13_w2.inc"
#include "test_p14_w1.inc"
#include "test_p15_w1.inc"
#define MAGNETO_P14W3_HS_SECTION 1
#include "test_p14_w3.inc"
#undef MAGNETO_P14W3_HS_SECTION
#include "test_p15_w3.inc"
#include "test_p16_w14_w4a8.inc"
#include "test_p16_w15_w4a8.inc"
#include "test_p16_w16_w4a8.inc"
#include "test_p18_w1_exl3.inc"
#include "test_p19_w1_exl3.inc"
#include "test_p20_w2_exl3.inc"
#include "test_p21_w2_exl3.inc"
#include "test_p22_w1_exl3_moe.inc"
#include "test_p23_w1_exl3.inc"
#include "test_p24_w3_exl3.inc"
#include "test_p25_w4_exl3_kb3.inc"
#include "test_p27b_exl3_pf.inc"
#define MAGNETO_P27C_MOE34_GPU_SECTION 1
#include "test_p27c_moe34.inc"
#undef MAGNETO_P27C_MOE34_GPU_SECTION
#include "test_p28_exl3_gudn_wide.inc"
#include "test_p29_dedup_w13.inc"
#include "test_p29w2_exl3_w10.inc"
#include "test_p29w5_exl3_hot.inc"
#include "test_p29w6_exl3_noinv.inc"

} // namespace

int main() {
    Status st = HipDevice::create(0, kPinnedCap, &gpu.dev);
    if (!st.ok() || !gpu.dev) {
        std::printf("SKIP: no GPU device available (%s)\n", st.message.c_str());
        return 0;
    }
    gpu.st = &gpu.dev->compute_stream();
    st = PinnedPool::create(kPinnedCap, &gpu.pool);
    if (!st.ok()) {
        std::fprintf(stderr, "FATAL: PinnedPool::create failed: %s\n", st.message.c_str());
        return 1;
    }
    st = gpu.pool->alloc(kChunk, &gpu.stage);
    if (!st.ok() || !gpu.stage.valid()) {
        std::fprintf(stderr, "FATAL: pinned staging alloc failed: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("test_qwen4_exl3_gpu: device '%s' (%s)\n",
                gpu.dev->caps().name.c_str(), gpu.dev->caps().gcn_arch_name.c_str());

    // [P16-W16] pre-W16 EXL3 tests assert pre-W16 default dedup counters:
    exl3_w4a8_set_recon_i8_w16_override_for_test(0);
    exl3_w4a8_set_moe_prepq_w16_override_for_test(0);
    exl3_w4a8_moe_set_fin_p18_override_for_test(0);
    exl3_w4a8_set_dense_pf_p19_override_for_test(0);
    exl3_w4a8_set_dense_fuse_q_p19_override_for_test(0);
    exl3_w4a8_moe_set_moe_pf_p19_override_for_test(0);
    exl3_w4a8_set_shared_2k_p20_override_for_test(0);
    exl3_w4a8_moe_set_w13_256t_p20_override_for_test(0);
    exl3_w4a8_moe_set_pf_multi_m_p20_override_for_test(0);
    exl3_w4a8_set_dense_pf_lds_b_p20_override_for_test(0);
    exl3_w4a8_set_multi_mixed_p21_override_for_test(0);
    exl3_w4a8_set_dense_occ_p21_override_for_test(0);
    exl3_w4a8_moe_set_rotq_tok_p21_override_for_test(0);
    exl3_hs_set_occ_p21_override_for_test(0);
    exl3_w4a8_moe_set_recon_p22_override_for_test(0);
    exl3_w4a8_set_shared_fuse_p22_override_for_test(0);
    // [P24] pre-P24 EXL3 tests assert pre-P24 launch counters / kernels:
    exl3_w4a8_moe_set_dedup_w2_p24_override_for_test(0);
    exl3_w4a8_moe_set_dedup_w13_nb4_p24_override_for_test(0);
    exl3_w4a8_set_pf_dense_u4_p24_override_for_test(0);
    exl3_w4a8_set_dense_bm16_p24_override_for_test(0);
    exl3_w4a8_set_dense_pf_p27_override_for_test(0);
    exl3_w4a8_moe_set_moe_pf_p27_override_for_test(0);
    exl3_w4a8_moe_set_gudn_p28_override_for_test(0);
    exl3_w4a8_set_wide_pf_p28_override_for_test(0);
    exl3_hs_set_mall_p28_override_for_test(0);
    exl3_w4a8_moe_set_dedup_w13_p29_override_for_test(0);
    exl3_w4a8_moe_set_dedup_tile4_m16_p29_override_for_test(0);
    exl3_w4a8_moe_set_w10_p29w2_override_for_test(0);
    exl3_w4a8_set_single_fq_p29w5_override_for_test(0);
    exl3_w4a8_set_w13_t16_p29w5_override_for_test(0);
    exl3_w4a8_set_multi_fq_p29w3_override_for_test(0);
    exl3_w4a8_set_gdn_out_fuse_p29w3_override_for_test(0);

    test_mul1_codebook_8a1();
    test_had128_and_algebra_8a2();
    test_gemv_mr_8a3();
    test_reconstruct_and_blaslt_8a4();
    test_moe_simt_and_wmma_8a5();
    test_gemv_mr_splitk_8b1();
    test_grouped_moe_simt_8b2();
    test_gemm_bm16_and_recon_mode1_8b3();
    test_moe_wmma_kbm64_atomic_8b4();
    test_diff_bm16_vs_gemv_8b5();
    test_exl3_head_screen_9a1();
    test_exl3_w4a8_dense_9a2();
    test_exl3_w4a8_shared_and_moe_9a3();
    test_exl3_w4a8_moe_bm128_and_rot2048_9c4();
    test_exl3_fp8_prefill_9d1();
    test_exl3_head_screen_9e();
    test_exl3_head_screen_2bit_10a2();
    test_exl3_w4a8_shared16_and_dedup_moe_10a3();
    test_exl3_hs_multi_2bit_and_mul24_10b1();
    test_exl3_w4a8_dense_bm64_128_and_mul24_10b2();
    test_exl3_w4a8_dedup_moe_m16_11_3();
    test_exl3_hs_screen2_1pass_12_3();
    test_exl3_w4a8_preq_m1_12_2();
    test_exl3_w4a8_mul24_zero_sum_12_2();
    test_exl3_w4a8_dedup_preq_wmma_12_2();
    test_exl3_mul24_element_map_12_5();
    test_exl3_w4a8_bm16_pf_sk_zero_sum_12_9b();
    test_exl3_w4a8_shared_bm16_pf_zero_sum_12_9b();
    test_exl3_w4a8_dedup_khalf_zero_sum_12_9b();
    test_exl3_hs_dedup_rescore_12_9();
    test_exl3_hs_m8_2bit_vs_4bit_p16_w9();
    test_p13_w1_w4a8_fused_bm16();
    test_p13_w2_lloydmax_hs2();
    test_p14_w1_w4a8_atomic_multi_i64();
    test_p14_w3_hs_direct();
    test_p14_w3_hs_shard_no_fallback();
    test_p15_w1_megakernels();
    test_p15_w3_hs_dflash();
    test_exl3_hs_top16_dedup_p16_w10();
    p16w14_w4a8_test();
    p16w15_w4a8_test();
    exl3_w4a8_set_recon_i8_w16_override_for_test(-1);
    exl3_w4a8_set_moe_prepq_w16_override_for_test(-1);
    p16w16_w4a8_test();
    exl3_w4a8_moe_set_fin_p18_override_for_test(-1);
    p18w1_exl3_test();
    exl3_w4a8_set_dense_pf_p19_override_for_test(-1);
    exl3_w4a8_set_dense_fuse_q_p19_override_for_test(-1);
    exl3_w4a8_moe_set_moe_pf_p19_override_for_test(-1);
    p19w1_exl3_test();
    exl3_w4a8_set_shared_2k_p20_override_for_test(-1);
    exl3_w4a8_moe_set_w13_256t_p20_override_for_test(-1);
    exl3_w4a8_moe_set_pf_multi_m_p20_override_for_test(-1);
    exl3_w4a8_set_dense_pf_lds_b_p20_override_for_test(-1);
    p20w2_exl3_test();
    exl3_w4a8_set_multi_mixed_p21_override_for_test(-1);
    exl3_w4a8_set_dense_occ_p21_override_for_test(-1);
    exl3_w4a8_moe_set_rotq_tok_p21_override_for_test(-1);
    exl3_hs_set_occ_p21_override_for_test(-1);
    test_p21_w2_exl3_gpu();
    exl3_w4a8_moe_set_recon_p22_override_for_test(-1);
    exl3_w4a8_set_shared_fuse_p22_override_for_test(-1);
    p22w1_exl3_moe_test();
    p23w1_exl3_test();
    exl3_w4a8_moe_set_dedup_w2_p24_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_w13_nb4_p24_override_for_test(-1);
    exl3_w4a8_set_pf_dense_u4_p24_override_for_test(-1);
    exl3_w4a8_set_dense_bm16_p24_override_for_test(-1);
    run_p24_w3_exl3_tests();
    run_p25_w4_exl3_kb3_tests();
    exl3_w4a8_set_dense_pf_p27_override_for_test(-1);
    exl3_w4a8_moe_set_moe_pf_p27_override_for_test(-1);
    p27b_exl3_pf_gpu_test();
    p27c_moe34_gpu_test();
    exl3_w4a8_moe_set_gudn_p28_override_for_test(-1);
    exl3_w4a8_set_wide_pf_p28_override_for_test(-1);
    exl3_hs_set_mall_p28_override_for_test(-1);
    (void)qwen4_p28_exl3_gudn_wide_gpu_test();
    exl3_w4a8_moe_set_dedup_w13_p29_override_for_test(-1);
    exl3_w4a8_moe_set_dedup_tile4_m16_p29_override_for_test(-1);
    p29_dedup_w13_gpu_test();
    exl3_w4a8_moe_set_w10_p29w2_override_for_test(-1);
    p29w2_exl3_w10_gpu_test();
    exl3_w4a8_set_single_fq_p29w5_override_for_test(-1);
    exl3_w4a8_set_w13_t16_p29w5_override_for_test(-1);
    p29w5_exl3_hot_gpu_test();
    exl3_w4a8_set_w13_noinv_p29w6_override_for_test(-1);
    exl3_w4a8_set_w2_noinv_p29w6_override_for_test(-1);
    p29w6_exl3_noinv_gpu_test();

    gpu.stage.reset();
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures != 0) {
        std::fprintf(stderr, "test_qwen4_exl3_gpu: FAILED\n");
        return 1;
    }
    std::printf("test_qwen4_exl3_gpu: PASSED\n");
    return 0;
}
