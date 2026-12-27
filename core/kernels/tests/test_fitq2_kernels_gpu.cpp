// core/kernels/tests/test_fitq2_kernels_gpu.cpp — G0 & E2E GPU Conformance Tests for FITQ 2.0 `gfx1201` Kernels
//
// CTest label `gpu` (auto-discovered via `MAGNETO_GPU_TEST_REGEX`). Pure C++20 host TU (zero `<hip/hip_runtime.h>`).
//
// Coverage:
//   1. G0 `launch_fitq2_decode_rings`: 0-bit-diff vs CPU `fitq2_decode_ring` across ALL 15 codes (`fq0p5..fq6`),
//      full 256-val tiles + all-zero invariant + valid short rings (`fq0p5`/64, `fq0p75`/192, `fq1`/160, `fq5p5`/128).
//   2. `launch_fitq2_rotate_quant_a8_b128`: 0-bit-diff vs `fitq2_quantize_a8_b128_ref` (`a_i8`, `scale_blk`,
//      `weighted_suma`) across `rot_in = 1, 128, 256, 2048`, `a8_block_size = 128` & whole-token (`0`), ties-to-even
//      and `1e-8` zero-floor edge cases.
//   3. Dense SIMT & INT8 WMMA (`launch_fitq2_dense_a8_simt` & `launch_fitq2_dense_a8_wmma`): ALL 15 codes + `Plain8`,
//      `rot_in = 128`, `rot_out = 1 / 128`, `out_is_f32 = false / true`, `y_out2 / split_n`, single-pass & Split-K,
//      `BM = 16` (`M = 1, 4, 8`) & `BM = 64` (`M = 20, 64`) vs `fitq2_matmul_a8_b128_ref`, plus `rows_exact`
//      0-bit-diff `M = 1 == M = 4 == M = 8`.
//   4. Heterogeneous MoE `w13` + `w2` (mixing `fq2p5, fq3, fq3p5, fq4, fq4p5, fq5` like Qwen4-35B-FITQ2-3.75bpw, plus
//      all remaining codes): SIMT single-pass & Split-K (`rows_exact` 0-bit-diff `T = 1 == T = 4`, BF16 & F32 out,
//      optional BF16 shared-expert fusion) AND grouped WMMA (`T = 16, 64, 80`) vs CPU reference.

#include <cstdio>

#ifndef MAGNETO_ENABLE_HIP
int main() {
    std::printf("test_fitq2_kernels_gpu: skipped (MAGNETO_ENABLE_HIP=OFF)\n");
    return 0;
}
#else

#include "fitq2_launchers.hpp"
#include "fitq_launchers.hpp"
#include "fitq_wmma_tiles.hpp"
#include "magneto/fitq2.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

using namespace magneto;
using namespace magneto::kernels;

namespace {

int g_checks   = 0;
int g_failures = 0;

#define CHECK(cond, ...)                                                               \
    do {                                                                               \
        ++g_checks;                                                                    \
        if (!(cond)) {                                                                 \
            ++g_failures;                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);                \
            std::fprintf(stderr, __VA_ARGS__);                                         \
            std::fprintf(stderr, "\n");                                                \
            return;                                                                    \
        }                                                                              \
    } while (0)

#define CHECK_OK(st)                                                                   \
    do {                                                                               \
        const Status _s = (st);                                                        \
        CHECK(_s.ok(), "Status error: %s", _s.message.c_str());                        \
    } while (0)

uint32_t xorshift32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

uint16_t host_f32_to_bf16_rne(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float host_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

float host_silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

float host_sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

uint16_t host_situ_bf16(float g_in, float u_in, float wt, float gate_cap, float up_cap) {
    const float g     = host_bf16_to_f32(host_f32_to_bf16_rne(g_in));
    const float u     = host_bf16_to_f32(host_f32_to_bf16_rne(u_in));
    const float sig_g = 1.0f / (1.0f + std::exp(-g));
    const float g_cap = gate_cap * std::tanh(g / gate_cap);
    const float u_cap = up_cap * std::tanh(u / up_cap);
    return host_f32_to_bf16_rne(g_cap * sig_g * u_cap * wt);
}

// Fill valid ring words (clearing any unused coarse/fine trailing pad bits).
void fill_valid_ring_words(Fitq2CodeType code, uint32_t nvals, uint32_t& rng, std::vector<uint32_t>& out) {
    const Fitq2CodeSpec* sp = fitq2_code_spec(code);
    const uint32_t wc       = fitq2_ring_coarse_words(code, nvals);
    const uint32_t wf       = fitq2_ring_fine_words(code, nvals);
    const uint32_t nw       = wc + wf;
    const size_t   base     = out.size();
    out.resize(base + nw);
    for (uint32_t i = 0; i < nw; ++i) {
        out[base + i] = xorshift32(rng);
    }
    const uint32_t n_steps = nvals / sp->V;
    const uint32_t cpad    = 32u * wc - n_steps * sp->kS_c;
    if (cpad > 0u) {
        out[base + wc - 1u] &= ~((1u << cpad) - 1u);
    }
    if (sp->f_bits == 1u && (n_steps % 8u) == 4u) {
        out[base + wc + wf - 1u] &= 0x0F0F0F0Fu;
    } else if (sp->f_bits == 3u && (n_steps % 8u) == 4u) {
        out[base + wc + wf - 2u] &= 0x3F3F3F3Fu;
        out[base + wc + wf - 1u] &= 0x3F3F3F3Fu;
    }
}

std::vector<uint32_t> make_random_signs(uint32_t n, uint32_t& rng) {
    const uint32_t nw = (n + 31u) >> 5;
    std::vector<uint32_t> bits(nw, 0u);
    for (uint32_t i = 0; i < nw; ++i) bits[i] = xorshift32(rng);
    const uint32_t rem = n & 31u;
    if (rem != 0u) bits[nw - 1u] &= ((1u << rem) - 1u);
    return bits;
}

std::vector<uint16_t> make_random_bf16(size_t n, float scale, uint32_t& rng) {
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        const float u = static_cast<float>(static_cast<int32_t>(xorshift32(rng) & 0xFFFFu) - 32768) / 32768.0f;
        out[i] = host_f32_to_bf16_rne(u * scale);
    }
    return out;
}

std::vector<float> bf16_vec_to_f32(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = host_bf16_to_f32(v[i]);
    return out;
}

std::vector<float> make_random_srow(uint32_t N, uint32_t& rng) {
    std::vector<float> sr(N);
    for (uint32_t i = 0; i < N; ++i) {
        const float u = static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f;
        sr[i] = 0.02f + 0.18f * u;
    }
    return sr;
}

std::vector<uint32_t> make_packed_matrix_input_major(Fitq2CodeType code, uint32_t N, uint32_t K, uint32_t& rng) {
    const Fitq2CodeSpec* sp = fitq2_code_spec(code);
    const uint32_t num_tiles = (N / 16u) * (K / 16u);
    std::vector<uint32_t> streams;
    streams.reserve(static_cast<size_t>(num_tiles) * sp->W);
    for (uint32_t t = 0; t < num_tiles; ++t) {
        fill_valid_ring_words(code, 256u, rng, streams);
    }
    return streams;
}

// ============================================================================
// Test 1: G0 `launch_fitq2_decode_rings` 0-Bit-Diff Across All 15 Codes + Short Rings
// ============================================================================

void test_g0_decode_rings(HipDevice& dev) {
    HipStream& st = dev.compute_stream();
    uint32_t rng  = 0xF1720001u;

    // All 15 codes on full 256-value tiles (1 all-zero ring + 7 pseudo-random rings = 8 rings)
    for (uint32_t ci = 0; ci < kFitq2NumCodeTypes; ++ci) {
        const auto code         = static_cast<Fitq2CodeType>(ci);
        const Fitq2CodeSpec* sp = fitq2_code_spec(code);
        const uint32_t num_rings = 8u;
        std::vector<uint32_t> h_words(sp->W, 0u); // ring 0: all-zero invariant
        for (uint32_t r = 1u; r < num_rings; ++r) {
            fill_valid_ring_words(code, 256u, rng, h_words);
        }

        std::vector<uint8_t> h_ref(num_rings * 256u, 0u);
        for (uint32_t r = 0u; r < num_rings; ++r) {
            CHECK(fitq2_check_pad_bits(code, h_words.data() + r * sp->W, 256u),
                  "pad check failed for %s ring %u", sp->name, r);
            fitq2_decode_ring(code, h_words.data() + r * sp->W, 256u, h_ref.data() + r * 256u);
        }
        // Verify all-zero ring 0 == 0
        for (uint32_t i = 0; i < 256u; ++i) {
            CHECK(h_ref[i] == 0u, "all-zero invariant failed on CPU for %s", sp->name);
        }

        DeviceBuffer d_w, d_q;
        CHECK_OK(dev.alloc_device(h_words.size() * sizeof(uint32_t), &d_w));
        CHECK_OK(dev.alloc_device(h_ref.size(), &d_q));
        CHECK_OK(st.upload_sync(h_words.data(), d_w.view(), d_w.size()));

        launch_fitq2_decode_rings(st.native_handle(), d_w.dev_ptr(), d_q.dev_ptr(), code, 256u, num_rings);
        CHECK_OK(st.synchronize());

        std::vector<uint8_t> h_gpu(h_ref.size(), 0xAAu);
        CHECK_OK(st.download_sync(d_q.view(), h_gpu.data(), h_gpu.size()));

        for (size_t i = 0; i < h_ref.size(); ++i) {
            CHECK(h_gpu[i] == h_ref[i],
                  "G0 decode mismatch for %s idx=%zu: gpu=%u ref=%u",
                  sp->name, i, h_gpu[i], h_ref[i]);
        }
    }

    // Valid short rings (matching check_spec_20.py + extra planar fine tails)
    struct ShortCase {
        Fitq2CodeType code;
        uint32_t      nvals;
    };
    const ShortCase short_cases[] = {
        {Fitq2CodeType::FQ0P5,  64u},
        {Fitq2CodeType::FQ0P75, 192u},
        {Fitq2CodeType::FQ1,    160u},
        {Fitq2CodeType::FQ1P75, 96u},
        {Fitq2CodeType::FQ2P5,  96u},
        {Fitq2CodeType::FQ3,    96u},
        {Fitq2CodeType::FQ3P5,  128u},
        {Fitq2CodeType::FQ5,    160u},
        {Fitq2CodeType::FQ5P5,  128u},
        {Fitq2CodeType::FQ6,    192u},
    };
    for (const auto& sc : short_cases) {
        const uint32_t rw        = fitq2_ring_words(sc.code, sc.nvals);
        const uint32_t num_rings = 4u;
        std::vector<uint32_t> h_words;
        for (uint32_t r = 0u; r < num_rings; ++r) {
            fill_valid_ring_words(sc.code, sc.nvals, rng, h_words);
        }
        std::vector<uint8_t> h_ref(num_rings * sc.nvals, 0u);
        for (uint32_t r = 0u; r < num_rings; ++r) {
            CHECK(fitq2_check_pad_bits(sc.code, h_words.data() + r * rw, sc.nvals),
                  "short pad check failed code=%u nvals=%u", static_cast<unsigned>(sc.code), sc.nvals);
            fitq2_decode_ring(sc.code, h_words.data() + r * rw, sc.nvals, h_ref.data() + r * sc.nvals);
        }

        DeviceBuffer d_w, d_q;
        CHECK_OK(dev.alloc_device(h_words.size() * sizeof(uint32_t), &d_w));
        CHECK_OK(dev.alloc_device(h_ref.size(), &d_q));
        CHECK_OK(st.upload_sync(h_words.data(), d_w.view(), d_w.size()));

        launch_fitq2_decode_rings(st.native_handle(), d_w.dev_ptr(), d_q.dev_ptr(), sc.code, sc.nvals, num_rings);
        CHECK_OK(st.synchronize());

        std::vector<uint8_t> h_gpu(h_ref.size(), 0x55u);
        CHECK_OK(st.download_sync(d_q.view(), h_gpu.data(), h_gpu.size()));
        for (size_t i = 0; i < h_ref.size(); ++i) {
            CHECK(h_gpu[i] == h_ref[i],
                  "G0 short ring mismatch code=%u nvals=%u idx=%zu: gpu=%u ref=%u",
                  static_cast<unsigned>(sc.code), sc.nvals, i, h_gpu[i], h_ref[i]);
        }
    }
    std::printf("  [PASS] G0 launch_fitq2_decode_rings (all 15 codes + 10 short rings, 0-bit-diff)\n");
}

// ============================================================================
// Test 2: Block-128 Dynamic A8 Quantizer 0-Bit-Diff (`rot_in = 1, 128, 256, 2048`)
// ============================================================================

void test_rotate_quant_a8_b128(HipDevice& dev) {
    HipStream& st = dev.compute_stream();
    uint32_t rng  = 0xF1720002u;

    struct QuantCase {
        uint32_t M;
        uint32_t K;
        uint32_t rot_in;
        uint32_t a8_blk;
    };
    const QuantCase cases[] = {
        {4u, 256u,  1u,    128u}, // ties + zero-floor with rot_in=1
        {4u, 512u,  128u,  128u}, // canonical fast128 path
        {4u, 2048u, 128u,  128u}, // Qwen4 H=2048 fast128 path
        {3u, 512u,  256u,  128u}, // rot_in=256 > b_a8=128
        {2u, 2048u, 2048u, 128u}, // rot_in=2048 > b_a8=128
        {2u, 256u,  128u,  0u},   // whole-token A8 (null => b_a8 = K)
        {2u, 5120u, 128u,  128u}, // K > 4096 multi-chunk path
    };

    for (const auto& tc : cases) {
        std::vector<uint16_t> h_x_bf16 = make_random_bf16(static_cast<size_t>(tc.M) * tc.K, 1.5f, rng);
        // Inject deterministic ties-to-even + all-zero block on row 0 when rot_in == 1
        if (tc.rot_in == 1u && tc.K >= 256u) {
            h_x_bf16[0] = host_f32_to_bf16_rne(127.0f);
            h_x_bf16[1] = host_f32_to_bf16_rne(0.5f);
            h_x_bf16[2] = host_f32_to_bf16_rne(1.5f);
            h_x_bf16[3] = host_f32_to_bf16_rne(2.5f);
            h_x_bf16[4] = host_f32_to_bf16_rne(-0.5f);
            h_x_bf16[5] = host_f32_to_bf16_rne(-1.5f);
            h_x_bf16[6] = host_f32_to_bf16_rne(-2.5f);
            h_x_bf16[7] = host_f32_to_bf16_rne(-127.0f);
            for (uint32_t i = 128u; i < 256u; ++i) h_x_bf16[i] = 0u; // exact zero block -> 1e-8 floor
        }

        const std::vector<float>    h_x_f32 = bf16_vec_to_f32(h_x_bf16);
        const std::vector<uint32_t> h_signs = make_random_signs(tc.K, rng);
        const uint32_t b_a8                 = fitq2_effective_a8_block(tc.K, tc.a8_blk);
        const uint32_t num_blks             = tc.K / b_a8;

        std::vector<int8_t> ref_a8(static_cast<size_t>(tc.M) * tc.K);
        std::vector<float>  ref_sc(static_cast<size_t>(tc.M) * num_blks);
        std::vector<float>  ref_ws(tc.M);
        for (uint32_t m = 0; m < tc.M; ++m) {
            fitq2_quantize_a8_b128_ref(h_x_f32.data() + static_cast<size_t>(m) * tc.K,
                                       tc.K, tc.rot_in,
                                       (tc.rot_in > 1u) ? h_signs.data() : nullptr,
                                       tc.a8_blk,
                                       ref_a8.data() + static_cast<size_t>(m) * tc.K,
                                       ref_sc.data() + static_cast<size_t>(m) * num_blks,
                                       &ref_ws[m]);
        }

        DeviceBuffer d_x, d_sig, d_a8, d_sc, d_ws;
        CHECK_OK(dev.alloc_device(h_x_bf16.size() * sizeof(uint16_t), &d_x));
        CHECK_OK(dev.alloc_device(h_signs.size() * sizeof(uint32_t), &d_sig));
        CHECK_OK(dev.alloc_device(ref_a8.size(), &d_a8));
        CHECK_OK(dev.alloc_device(ref_sc.size() * sizeof(float), &d_sc));
        CHECK_OK(dev.alloc_device(ref_ws.size() * sizeof(float), &d_ws));
        CHECK_OK(st.upload_sync(h_x_bf16.data(), d_x.view(), d_x.size()));
        CHECK_OK(st.upload_sync(h_signs.data(), d_sig.view(), d_sig.size()));

        launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(),
                                          (tc.rot_in > 1u) ? d_sig.dev_ptr() : nullptr,
                                          d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                          tc.M, tc.K, tc.rot_in, tc.a8_blk);
        CHECK_OK(st.synchronize());

        std::vector<int8_t> gpu_a8(ref_a8.size());
        std::vector<float>  gpu_sc(ref_sc.size());
        std::vector<float>  gpu_ws(ref_ws.size());
        CHECK_OK(st.download_sync(d_a8.view(), gpu_a8.data(), gpu_a8.size()));
        CHECK_OK(st.download_sync(d_sc.view(), gpu_sc.data(), gpu_sc.size() * sizeof(float)));
        CHECK_OK(st.download_sync(d_ws.view(), gpu_ws.data(), gpu_ws.size() * sizeof(float)));

        for (size_t i = 0; i < ref_a8.size(); ++i) {
            CHECK(gpu_a8[i] == ref_a8[i],
                  "A8 quant mismatch (K=%u rot=%u blk=%u) idx=%zu: gpu=%d ref=%d",
                  tc.K, tc.rot_in, tc.a8_blk, i, static_cast<int>(gpu_a8[i]), static_cast<int>(ref_a8[i]));
        }
        for (size_t i = 0; i < ref_sc.size(); ++i) {
            CHECK(f32_bits(gpu_sc[i]) == f32_bits(ref_sc[i]),
                  "A8 scale mismatch (K=%u rot=%u blk=%u) idx=%zu: gpu=%.8g ref=%.8g",
                  tc.K, tc.rot_in, tc.a8_blk, i, gpu_sc[i], ref_sc[i]);
        }
        for (size_t i = 0; i < ref_ws.size(); ++i) {
            CHECK(f32_bits(gpu_ws[i]) == f32_bits(ref_ws[i]),
                  "A8 wsuma mismatch (K=%u rot=%u blk=%u) row=%zu: gpu=%.8g ref=%.8g",
                  tc.K, tc.rot_in, tc.a8_blk, i, gpu_ws[i], ref_ws[i]);
        }
    }
    std::printf("  [PASS] launch_fitq2_rotate_quant_a8_b128 (rot_in=1/128/256/2048, K<=5120, 0-bit-diff)\n");
}

// ============================================================================
// Test 3: Dense SIMT & INT8 WMMA (All 15 Codes + Plain8, `rows_exact`, `split_n`)
// ============================================================================

void test_dense_simt_and_wmma(HipDevice& dev) {
    HipStream& st = dev.compute_stream();
    uint32_t rng  = 0xF1720003u;

    const uint32_t N = 256u;
    const uint32_t K = 512u; // 4 block-128 A8 blocks (exercises Split-K=4 too!)
    const uint32_t num_blks = K / 128u;
    const std::vector<uint32_t> h_sig_in  = make_random_signs(K, rng);
    const std::vector<uint32_t> h_sig_out = make_random_signs(N, rng);
    const std::vector<float>    h_srow    = make_random_srow(N, rng);

    // Prepare M_max = 64 rows so we can test M=1, M=4, M=8 (SIMT rows_exact + WMMA BM=16) and M=64 (WMMA BM=64)
    const uint32_t M_max = 64u;
    const std::vector<uint16_t> h_x_bf16 = make_random_bf16(static_cast<size_t>(M_max) * K, 1.0f, rng);
    const std::vector<float>    h_x_f32  = bf16_vec_to_f32(h_x_bf16);

    DeviceBuffer d_x, d_sig_in, d_sig_out, d_srow, d_a8, d_sc, d_ws, d_splitk;
    CHECK_OK(dev.alloc_device(h_x_bf16.size() * sizeof(uint16_t), &d_x));
    CHECK_OK(dev.alloc_device(h_sig_in.size() * sizeof(uint32_t), &d_sig_in));
    CHECK_OK(dev.alloc_device(h_sig_out.size() * sizeof(uint32_t), &d_sig_out));
    CHECK_OK(dev.alloc_device(h_srow.size() * sizeof(float), &d_srow));
    CHECK_OK(dev.alloc_device(static_cast<size_t>(M_max) * K, &d_a8));
    CHECK_OK(dev.alloc_device(static_cast<size_t>(M_max) * num_blks * sizeof(float), &d_sc));
    CHECK_OK(dev.alloc_device(M_max * sizeof(float), &d_ws));
    CHECK_OK(dev.alloc_device(kFitqDenseSplitkScratchBytes, &d_splitk));

    CHECK_OK(st.upload_sync(h_x_bf16.data(), d_x.view(), d_x.size()));
    CHECK_OK(st.upload_sync(h_sig_in.data(), d_sig_in.view(), d_sig_in.size()));
    CHECK_OK(st.upload_sync(h_sig_out.data(), d_sig_out.view(), d_sig_out.size()));
    CHECK_OK(st.upload_sync(h_srow.data(), d_srow.view(), d_srow.size()));

    launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(), d_sig_in.dev_ptr(),
                                      d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                      M_max, K, 128u, 128u);
    CHECK_OK(st.synchronize());

    DeviceBuffer d_y_simt_1, d_y_simt_4, d_y_simt_8, d_y_wmma_8, d_y_wmma_64;
    CHECK_OK(dev.alloc_device(static_cast<size_t>(M_max) * N * sizeof(float), &d_y_simt_1));
    CHECK_OK(dev.alloc_device(static_cast<size_t>(M_max) * N * sizeof(float), &d_y_simt_4));
    CHECK_OK(dev.alloc_device(static_cast<size_t>(M_max) * N * sizeof(float), &d_y_simt_8));
    CHECK_OK(dev.alloc_device(static_cast<size_t>(M_max) * N * sizeof(float), &d_y_wmma_8));
    CHECK_OK(dev.alloc_device(static_cast<size_t>(M_max) * N * sizeof(float), &d_y_wmma_64));

    // Test ALL 15 Packed codes + Plain8 (ci = 15)
    for (uint32_t ci = 0u; ci <= kFitq2NumCodeTypes; ++ci) {
        const bool is_plain8   = (ci == kFitq2NumCodeTypes);
        const auto code        = is_plain8 ? Fitq2CodeType::FQ4 : static_cast<Fitq2CodeType>(ci);
        const Fitq2CodeSpec* sp = fitq2_code_spec(code);
        const float unit       = is_plain8 ? 1.0f : sp->default_unit;
        const uint32_t rot_out = (ci % 2u == 0u) ? 128u : 1u;
        const bool out_is_f32  = (ci % 3u == 0u);

        std::vector<uint32_t> h_streams;
        std::vector<uint8_t>  h_p8;
        const void*           h_payload = nullptr;
        DeviceBuffer          d_w;
        if (is_plain8) {
            h_p8.resize(static_cast<size_t>(N) * K);
            for (size_t i = 0; i < h_p8.size(); ++i) h_p8[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
            h_payload = h_p8.data();
            CHECK_OK(dev.alloc_device(h_p8.size(), &d_w));
            CHECK_OK(st.upload_sync(h_p8.data(), d_w.view(), d_w.size()));
        } else {
            h_streams = make_packed_matrix_input_major(code, N, K, rng);
            h_payload = h_streams.data();
            CHECK_OK(dev.alloc_device(h_streams.size() * sizeof(uint32_t), &d_w));
            CHECK_OK(st.upload_sync(h_streams.data(), d_w.view(), d_w.size()));
        }

        // CPU reference for all 64 rows
        std::vector<float> ref_y(static_cast<size_t>(M_max) * N, 0.0f);
        fitq2_matmul_a8_b128_ref(h_x_f32.data(), M_max, N, K,
                                 is_plain8 ? FitqStorageKind::Plain8 : FitqStorageKind::Packed,
                                 code, unit, h_payload, h_srow.data(),
                                 128u, h_sig_in.data(),
                                 rot_out, (rot_out > 1u) ? h_sig_out.data() : nullptr,
                                 128u, ref_y.data());

        Fitq2DenseParams p{};
        p.N             = N;
        p.K             = K;
        p.rot_in        = 128u;
        p.rot_out       = rot_out;
        p.a8_block_size = 128u;
        p.unit          = unit;
        p.kind          = is_plain8 ? FitqStorageKind::Plain8 : FitqStorageKind::Packed;
        p.code          = code;
        p.out_is_f32    = out_is_f32;

        // Run SIMT M=1 (sequential for rows 0..3), M=4, M=8 (both Split-K and single-pass)
        void*    sk_ptr = (ci % 2u == 0u) ? d_splitk.dev_ptr() : nullptr;
        uint64_t sk_sz  = (ci % 2u == 0u) ? d_splitk.size() : 0u;
        const size_t elem_sz = out_is_f32 ? sizeof(float) : sizeof(uint16_t);

        p.M = 1u;
        for (uint32_t r = 0u; r < 4u; ++r) {
            launch_fitq2_dense_a8_simt(st.native_handle(),
                                       static_cast<const int8_t*>(d_a8.dev_ptr()) + static_cast<size_t>(r) * K,
                                       static_cast<const float*>(d_sc.dev_ptr()) + static_cast<size_t>(r) * num_blks,
                                       static_cast<const float*>(d_ws.dev_ptr()) + r,
                                       d_w.dev_ptr(), d_srow.dev_ptr(),
                                       (rot_out > 1u) ? d_sig_out.dev_ptr() : nullptr,
                                       static_cast<uint8_t*>(d_y_simt_1.dev_ptr()) + static_cast<size_t>(r) * N * elem_sz,
                                       p, sk_ptr, sk_sz);
        }
        p.M = 4u;
        launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                   d_w.dev_ptr(), d_srow.dev_ptr(),
                                   (rot_out > 1u) ? d_sig_out.dev_ptr() : nullptr,
                                   d_y_simt_4.dev_ptr(), p, sk_ptr, sk_sz);
        p.M = 8u;
        launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                   d_w.dev_ptr(), d_srow.dev_ptr(),
                                   (rot_out > 1u) ? d_sig_out.dev_ptr() : nullptr,
                                   d_y_simt_8.dev_ptr(), p, sk_ptr, sk_sz);

        // Run WMMA M=8 (BM=16) and M=64 (BM=64)
        p.M = 8u;
        launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                   d_w.dev_ptr(), d_srow.dev_ptr(),
                                   (rot_out > 1u) ? d_sig_out.dev_ptr() : nullptr,
                                   d_y_wmma_8.dev_ptr(), p);
        p.M = M_max;
        launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                   d_w.dev_ptr(), d_srow.dev_ptr(),
                                   (rot_out > 1u) ? d_sig_out.dev_ptr() : nullptr,
                                   d_y_wmma_64.dev_ptr(), p);
        CHECK_OK(st.synchronize());

        const size_t bytes_4  = 4u * N * elem_sz;
        const size_t bytes_8  = 8u * N * elem_sz;
        const size_t bytes_64 = M_max * N * elem_sz;
        std::vector<uint8_t> y_s1(bytes_4), y_s4(bytes_4), y_s8(bytes_8), y_w8(bytes_8), y_w64(bytes_64);
        CHECK_OK(st.download_sync(d_y_simt_1.view(0, bytes_4), y_s1.data(), bytes_4));
        CHECK_OK(st.download_sync(d_y_simt_4.view(0, bytes_4), y_s4.data(), bytes_4));
        CHECK_OK(st.download_sync(d_y_simt_8.view(0, bytes_8), y_s8.data(), bytes_8));
        CHECK_OK(st.download_sync(d_y_wmma_8.view(0, bytes_8), y_w8.data(), bytes_8));
        CHECK_OK(st.download_sync(d_y_wmma_64.view(0, bytes_64), y_w64.data(), bytes_64));

        // 1. Strict `rows_exact` 0-bit-diff: M=1 == M=4 == M=8
        CHECK(std::memcmp(y_s1.data(), y_s4.data(), bytes_4) == 0,
              "Dense SIMT rows_exact M=1 != M=4 for code=%s", is_plain8 ? "plain8" : sp->name);
        CHECK(std::memcmp(y_s4.data(), y_s8.data(), bytes_4) == 0,
              "Dense SIMT rows_exact M=4 != M=8 for code=%s", is_plain8 ? "plain8" : sp->name);

        // 2. Accuracy vs CPU reference (`fitq2_matmul_a8_b128_ref`) for SIMT M=8 and WMMA M=8, M=64
        auto check_against_ref = [&](const std::vector<uint8_t>& buf, uint32_t rows, const char* tag) {
            float max_abs = 0.0f;
            float max_ref = 1e-6f;
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t c = 0u; c < N; ++c) {
                    const size_t idx = static_cast<size_t>(r) * N + c;
                    const float rv   = ref_y[idx];
                    float       gv   = 0.0f;
                    if (out_is_f32) {
                        std::memcpy(&gv, buf.data() + idx * 4u, 4u);
                    } else {
                        uint16_t b = 0u;
                        std::memcpy(&b, buf.data() + idx * 2u, 2u);
                        gv = host_bf16_to_f32(b);
                    }
                    CHECK(std::isfinite(gv), "Non-finite %s output code=%s (%u,%u)",
                          tag, is_plain8 ? "plain8" : sp->name, r, c);
                    const float expected = out_is_f32 ? rv : host_bf16_to_f32(host_f32_to_bf16_rne(rv));
                    max_abs = std::max(max_abs, std::fabs(gv - expected));
                    max_ref = std::max(max_ref, std::fabs(expected));
                }
            }
            const float tol = out_is_f32 ? (5e-4f * max_ref + 1e-5f) : (2e-2f * max_ref + 1e-3f);
            CHECK(max_abs <= tol,
                  "%s parity FAIL code=%s (rot_out=%u f32=%d): max_abs=%.6g tol=%.6g",
                  tag, is_plain8 ? "plain8" : sp->name, rot_out, int(out_is_f32), max_abs, tol);
        };
        check_against_ref(y_s8, 8u, "SIMT_M8");
        check_against_ref(y_w8, 8u, "WMMA_M8");
        check_against_ref(y_w64, M_max, "WMMA_M64");
    }

    // Verify `y_out2` / `split_n` exact column split on both SIMT and WMMA (N=256, split_n=128)
    {
        const Fitq2CodeType code = Fitq2CodeType::FQ4;
        const Fitq2CodeSpec* sp  = fitq2_code_spec(code);
        const std::vector<uint32_t> h_st = make_packed_matrix_input_major(code, N, K, rng);
        DeviceBuffer d_w, d_y0, d_y1, d_yfull;
        CHECK_OK(dev.alloc_device(h_st.size() * sizeof(uint32_t), &d_w));
        CHECK_OK(st.upload_sync(h_st.data(), d_w.view(), d_w.size()));
        const uint32_t M_sp = 4u;
        const uint32_t split_n = 128u;
        CHECK_OK(dev.alloc_device(M_sp * split_n * sizeof(uint16_t), &d_y0));
        CHECK_OK(dev.alloc_device(M_sp * (N - split_n) * sizeof(uint16_t), &d_y1));
        CHECK_OK(dev.alloc_device(M_sp * N * sizeof(uint16_t), &d_yfull));

        Fitq2DenseParams pf{};
        pf.M = M_sp; pf.N = N; pf.K = K; pf.rot_in = 128u; pf.rot_out = 128u;
        pf.a8_block_size = 128u; pf.unit = sp->default_unit;
        pf.kind = FitqStorageKind::Packed; pf.code = code; pf.out_is_f32 = false;

        Fitq2DenseParams ps = pf;
        ps.y_out2  = d_y1.dev_ptr();
        ps.split_n = split_n;

        // SIMT split_n == full 0-bit-diff
        launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                   d_w.dev_ptr(), d_srow.dev_ptr(), d_sig_out.dev_ptr(), d_yfull.dev_ptr(), pf);
        launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                   d_w.dev_ptr(), d_srow.dev_ptr(), d_sig_out.dev_ptr(), d_y0.dev_ptr(), ps);
        CHECK_OK(st.synchronize());
        std::vector<uint16_t> hf(M_sp * N), h0(M_sp * split_n), h1(M_sp * (N - split_n));
        CHECK_OK(st.download_sync(d_yfull.view(), hf.data(), d_yfull.size()));
        CHECK_OK(st.download_sync(d_y0.view(), h0.data(), d_y0.size()));
        CHECK_OK(st.download_sync(d_y1.view(), h1.data(), d_y1.size()));
        for (uint32_t m = 0; m < M_sp; ++m) {
            for (uint32_t c = 0; c < split_n; ++c) CHECK(h0[m * split_n + c] == hf[m * N + c], "SIMT split_n y0 diff");
            for (uint32_t c = split_n; c < N; ++c) CHECK(h1[m * (N - split_n) + (c - split_n)] == hf[m * N + c], "SIMT split_n y1 diff");
        }

        // WMMA split_n == full 0-bit-diff
        launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                   d_w.dev_ptr(), d_srow.dev_ptr(), d_sig_out.dev_ptr(), d_yfull.dev_ptr(), pf);
        launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                   d_w.dev_ptr(), d_srow.dev_ptr(), d_sig_out.dev_ptr(), d_y0.dev_ptr(), ps);
        CHECK_OK(st.synchronize());
        CHECK_OK(st.download_sync(d_yfull.view(), hf.data(), d_yfull.size()));
        CHECK_OK(st.download_sync(d_y0.view(), h0.data(), d_y0.size()));
        CHECK_OK(st.download_sync(d_y1.view(), h1.data(), d_y1.size()));
        for (uint32_t m = 0; m < M_sp; ++m) {
            for (uint32_t c = 0; c < split_n; ++c) CHECK(h0[m * split_n + c] == hf[m * N + c], "WMMA split_n y0 diff");
            for (uint32_t c = split_n; c < N; ++c) CHECK(h1[m * (N - split_n) + (c - split_n)] == hf[m * N + c], "WMMA split_n y1 diff");
        }
    }

    std::printf("  [PASS] Dense SIMT & WMMA (all 15 codes + Plain8, BM=16/64, split_n, rows_exact 0-bit-diff)\n");
}

// ============================================================================
// Test 4: Heterogeneous MoE `w13` + `w2` (SIMT `rows_exact` & Grouped WMMA `T=16, 64, 80`)
// ============================================================================

void test_het_moe_simt_and_wmma(HipDevice& dev) {
    HipStream& st = dev.compute_stream();
    uint32_t rng  = 0xF1720004u;

    const uint32_t E    = 12u;
    const uint32_t topk = 4u;
    const uint32_t H    = 512u; // 4 block-128 blocks
    const uint32_t I    = 256u; // 2 block-128 blocks
    const uint32_t num_blks_h = H / 128u;
    const uint32_t num_blks_i = I / 128u;

    // Mix 6 Qwen4-35B-FITQ2-3.75bpw codes + 6 extra codes across the 12 experts!
    const Fitq2CodeType w13_codes[12] = {
        Fitq2CodeType::FQ2P5, Fitq2CodeType::FQ3,   Fitq2CodeType::FQ3P5,
        Fitq2CodeType::FQ4,   Fitq2CodeType::FQ4P5, Fitq2CodeType::FQ5,
        Fitq2CodeType::FQ0P5, Fitq2CodeType::FQ1,   Fitq2CodeType::FQ1P75,
        Fitq2CodeType::FQ2,   Fitq2CodeType::FQ5P5, Fitq2CodeType::FQ6,
    };
    const Fitq2CodeType w2_codes[12] = {
        Fitq2CodeType::FQ3,   Fitq2CodeType::FQ4,   Fitq2CodeType::FQ5,
        Fitq2CodeType::FQ2P5, Fitq2CodeType::FQ3P5, Fitq2CodeType::FQ4P5,
        Fitq2CodeType::FQ0P75,Fitq2CodeType::FQ1P25,Fitq2CodeType::FQ1P5,
        Fitq2CodeType::FQ6,   Fitq2CodeType::FQ5P5, Fitq2CodeType::FQ4,
    };

    std::vector<uint32_t>        w13_slab, w2_slab;
    std::vector<Fitq2ExpertDesc> h_w13_desc(E), h_w2_desc(E);
    std::vector<float>           h_w13_srow(E * 2u * I), h_w2_srow(E * H);
    const uint32_t os13_words = (2u * I + 31u) >> 5;
    const uint32_t os2_words  = (H + 31u) >> 5;
    const uint32_t sin2_words = (I + 31u) >> 5;
    std::vector<uint32_t>        h_w13_os(E * os13_words), h_w2_os(E * os2_words), h_w2_sin(E * sin2_words);

    uint32_t mask_w13 = 0u, mask_w2 = 0u;
    for (uint32_t e = 0u; e < E; ++e) {
        const auto c13 = w13_codes[e];
        const auto c2  = w2_codes[e];
        mask_w13 |= (1u << static_cast<uint8_t>(c13));
        mask_w2  |= (1u << static_cast<uint8_t>(c2));

        auto st13 = make_packed_matrix_input_major(c13, 2u * I, H, rng);
        h_w13_desc[e].payload_offset_u32 = w13_slab.size();
        h_w13_desc[e].unit               = fitq2_code_spec(c13)->default_unit;
        h_w13_desc[e].code_type          = static_cast<uint8_t>(c13);
        w13_slab.insert(w13_slab.end(), st13.begin(), st13.end());

        auto st2 = make_packed_matrix_input_major(c2, H, I, rng);
        h_w2_desc[e].payload_offset_u32 = w2_slab.size();
        h_w2_desc[e].unit               = fitq2_code_spec(c2)->default_unit;
        h_w2_desc[e].code_type          = static_cast<uint8_t>(c2);
        w2_slab.insert(w2_slab.end(), st2.begin(), st2.end());

        auto sr13 = make_random_srow(2u * I, rng);
        auto sr2  = make_random_srow(H, rng);
        std::memcpy(h_w13_srow.data() + e * 2u * I, sr13.data(), 2u * I * sizeof(float));
        std::memcpy(h_w2_srow.data() + e * H, sr2.data(), H * sizeof(float));

        auto o13 = make_random_signs(2u * I, rng);
        auto o2  = make_random_signs(H, rng);
        auto s2  = make_random_signs(I, rng);
        std::memcpy(h_w13_os.data() + e * os13_words, o13.data(), os13_words * sizeof(uint32_t));
        std::memcpy(h_w2_os.data() + e * os2_words, o2.data(), os2_words * sizeof(uint32_t));
        std::memcpy(h_w2_sin.data() + e * sin2_words, s2.data(), sin2_words * sizeof(uint32_t));
    }

    const std::vector<uint32_t> h_sig_in = make_random_signs(H, rng);
    const uint32_t T_max = 80u;
    const std::vector<uint16_t> h_x_bf16 = make_random_bf16(static_cast<size_t>(T_max) * H, 1.0f, rng);
    const std::vector<float>    h_x_f32  = bf16_vec_to_f32(h_x_bf16);

    // Distinct top-k experts per token
    std::vector<int32_t> h_eids(T_max * topk);
    std::vector<float>   h_ewts(T_max * topk);
    for (uint32_t t = 0u; t < T_max; ++t) {
        for (uint32_t k = 0u; k < topk; ++k) {
            h_eids[t * topk + k] = static_cast<int32_t>((t * 3u + k * 2u) % E);
            h_ewts[t * topk + k] = 0.15f + 0.10f * static_cast<float>(k);
        }
    }

    // CPU reference for all T_max tokens (`SiluSwiglu`)
    std::vector<float> ref_y(static_cast<size_t>(T_max) * H, 0.0f);
    for (uint32_t t = 0u; t < T_max; ++t) {
        const float* xt = h_x_f32.data() + static_cast<size_t>(t) * H;
        for (uint32_t k = 0u; k < topk; ++k) {
            const uint32_t e  = static_cast<uint32_t>(h_eids[t * topk + k]);
            const float    wt = h_ewts[t * topk + k];

            std::vector<float> gu(2u * I, 0.0f);
            fitq2_matmul_a8_b128_ref(xt, 1u, 2u * I, H, FitqStorageKind::Packed,
                                     w13_codes[e], h_w13_desc[e].unit,
                                     w13_slab.data() + h_w13_desc[e].payload_offset_u32,
                                     h_w13_srow.data() + e * 2u * I,
                                     128u, h_sig_in.data(),
                                     128u, h_w13_os.data() + e * os13_words,
                                     128u, gu.data());
            std::vector<float> mid(I, 0.0f);
            for (uint32_t i = 0u; i < I; ++i) {
                const float g = gu[i];
                const float u = gu[I + i];
                mid[i] = host_bf16_to_f32(host_f32_to_bf16_rne(host_silu_f32(g) * u * wt));
            }
            std::vector<float> yk(H, 0.0f);
            fitq2_matmul_a8_b128_ref(mid.data(), 1u, H, I, FitqStorageKind::Packed,
                                     w2_codes[e], h_w2_desc[e].unit,
                                     w2_slab.data() + h_w2_desc[e].payload_offset_u32,
                                     h_w2_srow.data() + e * H,
                                     128u, h_w2_sin.data() + e * sin2_words,
                                     128u, h_w2_os.data() + e * os2_words,
                                     128u, yk.data());
            for (uint32_t h = 0u; h < H; ++h) {
                ref_y[static_cast<size_t>(t) * H + h] += host_bf16_to_f32(host_f32_to_bf16_rne(yk[h]));
            }
        }
    }

    // Upload static weights + inputs
    DeviceBuffer d_x, d_sig_in, d_a8, d_sc, d_ws;
    DeviceBuffer d_w13_slab, d_w2_slab, d_w13_desc, d_w2_desc;
    DeviceBuffer d_w13_sr, d_w2_sr, d_w13_os, d_w2_os, d_w2_sin;
    DeviceBuffer d_eids, d_ewts, d_splitk;
    CHECK_OK(dev.alloc_device(h_x_bf16.size() * sizeof(uint16_t), &d_x));
    CHECK_OK(dev.alloc_device(h_sig_in.size() * sizeof(uint32_t), &d_sig_in));
    CHECK_OK(dev.alloc_device(static_cast<size_t>(T_max) * H, &d_a8));
    CHECK_OK(dev.alloc_device(static_cast<size_t>(T_max) * num_blks_h * sizeof(float), &d_sc));
    CHECK_OK(dev.alloc_device(T_max * sizeof(float), &d_ws));
    CHECK_OK(dev.alloc_device(w13_slab.size() * sizeof(uint32_t), &d_w13_slab));
    CHECK_OK(dev.alloc_device(w2_slab.size() * sizeof(uint32_t), &d_w2_slab));
    CHECK_OK(dev.alloc_device(h_w13_desc.size() * sizeof(Fitq2ExpertDesc), &d_w13_desc));
    CHECK_OK(dev.alloc_device(h_w2_desc.size() * sizeof(Fitq2ExpertDesc), &d_w2_desc));
    CHECK_OK(dev.alloc_device(h_w13_srow.size() * sizeof(float), &d_w13_sr));
    CHECK_OK(dev.alloc_device(h_w2_srow.size() * sizeof(float), &d_w2_sr));
    CHECK_OK(dev.alloc_device(h_w13_os.size() * sizeof(uint32_t), &d_w13_os));
    CHECK_OK(dev.alloc_device(h_w2_os.size() * sizeof(uint32_t), &d_w2_os));
    CHECK_OK(dev.alloc_device(h_w2_sin.size() * sizeof(uint32_t), &d_w2_sin));
    CHECK_OK(dev.alloc_device(h_eids.size() * sizeof(int32_t), &d_eids));
    CHECK_OK(dev.alloc_device(h_ewts.size() * sizeof(float), &d_ewts));
    CHECK_OK(dev.alloc_device(4ULL << 20, &d_splitk));

    CHECK_OK(st.upload_sync(h_x_bf16.data(), d_x.view(), d_x.size()));
    CHECK_OK(st.upload_sync(h_sig_in.data(), d_sig_in.view(), d_sig_in.size()));
    CHECK_OK(st.upload_sync(w13_slab.data(), d_w13_slab.view(), d_w13_slab.size()));
    CHECK_OK(st.upload_sync(w2_slab.data(), d_w2_slab.view(), d_w2_slab.size()));
    CHECK_OK(st.upload_sync(h_w13_desc.data(), d_w13_desc.view(), d_w13_desc.size()));
    CHECK_OK(st.upload_sync(h_w2_desc.data(), d_w2_desc.view(), d_w2_desc.size()));
    CHECK_OK(st.upload_sync(h_w13_srow.data(), d_w13_sr.view(), d_w13_sr.size()));
    CHECK_OK(st.upload_sync(h_w2_srow.data(), d_w2_sr.view(), d_w2_sr.size()));
    CHECK_OK(st.upload_sync(h_w13_os.data(), d_w13_os.view(), d_w13_os.size()));
    CHECK_OK(st.upload_sync(h_w2_os.data(), d_w2_os.view(), d_w2_os.size()));
    CHECK_OK(st.upload_sync(h_w2_sin.data(), d_w2_sin.view(), d_w2_sin.size()));
    CHECK_OK(st.upload_sync(h_eids.data(), d_eids.view(), d_eids.size()));
    CHECK_OK(st.upload_sync(h_ewts.data(), d_ewts.view(), d_ewts.size()));

    launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(), d_sig_in.dev_ptr(),
                                      d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                      T_max, H, 128u, 128u);
    CHECK_OK(st.synchronize());

    // 4a. SIMT MoE: test single-pass (splitk=nullptr) AND Split-K (splitk!=nullptr), `rows_exact` T=1 == T=4
    for (int use_sk = 0; use_sk < 2; ++use_sk) {
        const uint32_t P4 = 4u * topk;
        DeviceBuffer d_mid_bf, d_mid_a8, d_mid_sc, d_mid_ws, d_y_t1, d_y_t4;
        CHECK_OK(dev.alloc_device(P4 * I * sizeof(uint16_t), &d_mid_bf));
        CHECK_OK(dev.alloc_device(P4 * I, &d_mid_a8));
        CHECK_OK(dev.alloc_device(P4 * num_blks_i * sizeof(float), &d_mid_sc));
        CHECK_OK(dev.alloc_device(P4 * sizeof(float), &d_mid_ws));
        CHECK_OK(dev.alloc_device(4u * H * sizeof(uint16_t), &d_y_t1));
        CHECK_OK(dev.alloc_device(4u * H * sizeof(uint16_t), &d_y_t4));

        void*    sk_p = use_sk ? d_splitk.dev_ptr() : nullptr;
        uint64_t sk_b = use_sk ? d_splitk.size() : 0u;

        Fitq2MoeParams p13{};
        p13.num_experts = E; p13.topk = topk; p13.hidden_size = H; p13.inter_size = I;
        p13.rot_in = 128u; p13.rot_out = 128u; p13.a8_block_size = 128u;
        p13.activation = FitqMoeActivation::SiluSwiglu;
        p13.code_mask  = mask_w13;
        Fitq2MoeParams p2 = p13;
        p2.code_mask      = mask_w2;

        // T=1 sequentially for rows 0..3
        p13.num_rows = 1u;
        p2.num_rows  = 1u;
        for (uint32_t r = 0u; r < 4u; ++r) {
            launch_fitq2_moe_w13_het_a8_simt(
                st.native_handle(),
                static_cast<const int8_t*>(d_a8.dev_ptr()) + static_cast<size_t>(r) * H,
                static_cast<const float*>(d_sc.dev_ptr()) + static_cast<size_t>(r) * num_blks_h,
                static_cast<const float*>(d_ws.dev_ptr()) + r,
                static_cast<const int32_t*>(d_eids.dev_ptr()) + static_cast<size_t>(r) * topk,
                static_cast<const float*>(d_ewts.dev_ptr()) + static_cast<size_t>(r) * topk,
                d_w13_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w13_desc.dev_ptr()),
                d_w13_sr.dev_ptr(), d_w13_os.dev_ptr(), d_w2_sin.dev_ptr(), 128u,
                d_mid_bf.dev_ptr(), d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(), d_mid_ws.dev_ptr(),
                p13, sk_p, sk_b, nullptr);
            launch_fitq2_moe_w2_het_a8_simt_combine(
                st.native_handle(),
                d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(), d_mid_ws.dev_ptr(),
                static_cast<const int32_t*>(d_eids.dev_ptr()) + static_cast<size_t>(r) * topk,
                d_w2_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w2_desc.dev_ptr()),
                d_w2_sr.dev_ptr(), d_w2_os.dev_ptr(),
                static_cast<uint16_t*>(d_y_t1.dev_ptr()) + static_cast<size_t>(r) * H,
                false, p2, sk_p, sk_b, nullptr);
        }

        // T=4 batched
        p13.num_rows = 4u;
        p2.num_rows  = 4u;
        launch_fitq2_moe_w13_het_a8_simt(
            st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
            d_eids.dev_ptr(), d_ewts.dev_ptr(),
            d_w13_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w13_desc.dev_ptr()),
            d_w13_sr.dev_ptr(), d_w13_os.dev_ptr(), d_w2_sin.dev_ptr(), 128u,
            d_mid_bf.dev_ptr(), d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(), d_mid_ws.dev_ptr(),
            p13, sk_p, sk_b, nullptr);
        launch_fitq2_moe_w2_het_a8_simt_combine(
            st.native_handle(), d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(), d_mid_ws.dev_ptr(),
            d_eids.dev_ptr(), d_w2_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w2_desc.dev_ptr()),
            d_w2_sr.dev_ptr(), d_w2_os.dev_ptr(), d_y_t4.dev_ptr(),
            false, p2, sk_p, sk_b, nullptr);
        CHECK_OK(st.synchronize());

        std::vector<uint16_t> h_t1(4u * H), h_t4(4u * H);
        CHECK_OK(st.download_sync(d_y_t1.view(), h_t1.data(), d_y_t1.size()));
        CHECK_OK(st.download_sync(d_y_t4.view(), h_t4.data(), d_y_t4.size()));
        CHECK(std::memcmp(h_t1.data(), h_t4.data(), h_t1.size() * sizeof(uint16_t)) == 0,
              "MoE SIMT rows_exact T=1 != T=4 (use_sk=%d)", use_sk);

        float max_abs = 0.0f, max_ref = 1e-6f;
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (uint32_t h = 0u; h < H; ++h) {
                const float gv = host_bf16_to_f32(h_t4[r * H + h]);
                const float rv = host_bf16_to_f32(host_f32_to_bf16_rne(ref_y[r * H + h]));
                CHECK(std::isfinite(gv), "MoE SIMT non-finite (%u,%u)", r, h);
                max_abs = std::max(max_abs, std::fabs(gv - rv));
                max_ref = std::max(max_ref, std::fabs(rv));
            }
        }
        CHECK(max_abs <= 2e-2f * max_ref + 2e-3f,
              "MoE SIMT parity FAIL (use_sk=%d): max_abs=%.6g max_ref=%.6g", use_sk, max_abs, max_ref);
    }

    // 4a-prop. Property test: chunked-8 SIMT `rows_exact` T=32 == per-row T=1 (0-bit-diff across all 32 verify rows,
    // exercising the 1-launch mixed-code `*_any` Split-K kernels across 12 distinct FITQ2 codes).
    {
        const uint32_t T32 = 32u;
        DeviceBuffer d_mid_bf, d_mid_a8, d_mid_sc, d_mid_ws, d_y_t1, d_y_t32;
        CHECK_OK(dev.alloc_device(8u * topk * I * 2u, &d_mid_bf));
        CHECK_OK(dev.alloc_device(8u * topk * I, &d_mid_a8));
        CHECK_OK(dev.alloc_device(8u * topk * num_blks_i * 4u, &d_mid_sc));
        CHECK_OK(dev.alloc_device(8u * topk * 4u, &d_mid_ws));
        CHECK_OK(dev.alloc_device(T32 * H * 4u, &d_y_t1));
        CHECK_OK(dev.alloc_device(T32 * H * 4u, &d_y_t32));

        Fitq2MoeParams p13{};
        p13.num_experts = E; p13.topk = topk; p13.hidden_size = H; p13.inter_size = I;
        p13.rot_in = 128u; p13.rot_out = 128u; p13.a8_block_size = 128u;
        p13.activation = FitqMoeActivation::SiluSwiglu;
        p13.code_mask  = mask_w13;
        Fitq2MoeParams p2 = p13;
        p2.code_mask      = mask_w2;

        // Per-row T=1 ground truth for all 32 rows
        for (uint32_t t = 0u; t < T32; ++t) {
            p13.num_rows = 1u; p2.num_rows = 1u;
            launch_fitq2_moe_w13_het_a8_simt(
                st.native_handle(),
                static_cast<const int8_t*>(d_a8.dev_ptr()) + uint64_t(t) * H,
                static_cast<const float*>(d_sc.dev_ptr()) + uint64_t(t) * num_blks_h,
                static_cast<const float*>(d_ws.dev_ptr()) + t,
                static_cast<const int32_t*>(d_eids.dev_ptr()) + uint64_t(t) * topk,
                static_cast<const float*>(d_ewts.dev_ptr()) + uint64_t(t) * topk,
                d_w13_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w13_desc.dev_ptr()),
                d_w13_sr.dev_ptr(), d_w13_os.dev_ptr(), d_w2_sin.dev_ptr(), 128u,
                d_mid_bf.dev_ptr(), d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(), d_mid_ws.dev_ptr(),
                p13, d_splitk.dev_ptr(), d_splitk.size(), nullptr);
            launch_fitq2_moe_w2_het_a8_simt_combine(
                st.native_handle(), d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(), d_mid_ws.dev_ptr(),
                static_cast<const int32_t*>(d_eids.dev_ptr()) + uint64_t(t) * topk,
                d_w2_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w2_desc.dev_ptr()),
                d_w2_sr.dev_ptr(), d_w2_os.dev_ptr(),
                static_cast<float*>(d_y_t1.dev_ptr()) + uint64_t(t) * H,
                true, p2, d_splitk.dev_ptr(), d_splitk.size(), nullptr);
        }
        // Chunked-8 batch T=32 (exact verify batch=4 path!)
        for (uint32_t t0 = 0u; t0 < T32; t0 += 8u) {
            const uint32_t ct = std::min(8u, T32 - t0);
            p13.num_rows = ct; p2.num_rows = ct;
            launch_fitq2_moe_w13_het_a8_simt(
                st.native_handle(),
                static_cast<const int8_t*>(d_a8.dev_ptr()) + uint64_t(t0) * H,
                static_cast<const float*>(d_sc.dev_ptr()) + uint64_t(t0) * num_blks_h,
                static_cast<const float*>(d_ws.dev_ptr()) + t0,
                static_cast<const int32_t*>(d_eids.dev_ptr()) + uint64_t(t0) * topk,
                static_cast<const float*>(d_ewts.dev_ptr()) + uint64_t(t0) * topk,
                d_w13_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w13_desc.dev_ptr()),
                d_w13_sr.dev_ptr(), d_w13_os.dev_ptr(), d_w2_sin.dev_ptr(), 128u,
                d_mid_bf.dev_ptr(), d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(), d_mid_ws.dev_ptr(),
                p13, d_splitk.dev_ptr(), d_splitk.size(), nullptr);
            launch_fitq2_moe_w2_het_a8_simt_combine(
                st.native_handle(), d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(), d_mid_ws.dev_ptr(),
                static_cast<const int32_t*>(d_eids.dev_ptr()) + uint64_t(t0) * topk,
                d_w2_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w2_desc.dev_ptr()),
                d_w2_sr.dev_ptr(), d_w2_os.dev_ptr(),
                static_cast<float*>(d_y_t32.dev_ptr()) + uint64_t(t0) * H,
                true, p2, d_splitk.dev_ptr(), d_splitk.size(), nullptr);
        }
        CHECK_OK(st.synchronize());
        std::vector<uint8_t> h1(T32 * H * 4u), h32(T32 * H * 4u);
        CHECK_OK(st.download_sync(d_y_t1.view(), h1.data(), h1.size()));
        CHECK_OK(st.download_sync(d_y_t32.view(), h32.data(), h32.size()));
        CHECK(std::memcmp(h1.data(), h32.data(), h1.size()) == 0,
              "MoE SIMT rows_exact property FAIL: chunked-8 T=32 != T=1");
    }

    // 4b. SIMT MoE with BF16 shared-expert co-dispatch & fused combine (T=4, Is=128)
    {
        const uint32_t Ts = 4u;
        const uint32_t Is = 128u;
        const auto h_sh_gw   = make_random_bf16(Is * H, 0.2f, rng);
        const auto h_sh_uw   = make_random_bf16(Is * H, 0.2f, rng);
        const auto h_sh_dw   = make_random_bf16(H * Is, 0.2f, rng);
        const auto h_sh_ginp = make_random_bf16(H, 0.2f, rng);

        DeviceBuffer d_gw, d_uw, d_dw, d_ginp, d_sh_mid, d_sh_sg, d_sh_out;
        DeviceBuffer d_mid_bf, d_mid_a8, d_mid_sc, d_mid_ws, d_dummy_y;
        CHECK_OK(dev.alloc_device(h_sh_gw.size() * 2u, &d_gw));
        CHECK_OK(dev.alloc_device(h_sh_uw.size() * 2u, &d_uw));
        CHECK_OK(dev.alloc_device(h_sh_dw.size() * 2u, &d_dw));
        CHECK_OK(dev.alloc_device(h_sh_ginp.size() * 2u, &d_ginp));
        CHECK_OK(dev.alloc_device(Ts * Is * 2u, &d_sh_mid));
        CHECK_OK(dev.alloc_device(Ts * 4u, &d_sh_sg));
        CHECK_OK(dev.alloc_device(Ts * H * 2u, &d_sh_out));
        CHECK_OK(dev.alloc_device(Ts * topk * I * 2u, &d_mid_bf));
        CHECK_OK(dev.alloc_device(Ts * topk * I, &d_mid_a8));
        CHECK_OK(dev.alloc_device(Ts * topk * num_blks_i * 4u, &d_mid_sc));
        CHECK_OK(dev.alloc_device(Ts * topk * 4u, &d_mid_ws));
        CHECK_OK(dev.alloc_device(Ts * H * 2u, &d_dummy_y));

        CHECK_OK(st.upload_sync(h_sh_gw.data(), d_gw.view(), d_gw.size()));
        CHECK_OK(st.upload_sync(h_sh_uw.data(), d_uw.view(), d_uw.size()));
        CHECK_OK(st.upload_sync(h_sh_dw.data(), d_dw.view(), d_dw.size()));
        CHECK_OK(st.upload_sync(h_sh_ginp.data(), d_ginp.view(), d_ginp.size()));

        FitqBf16SharedArgs sh{};
        sh.x_bf16        = d_x.dev_ptr();
        sh.gate_w        = d_gw.dev_ptr();
        sh.up_w          = d_uw.dev_ptr();
        sh.down_w        = d_dw.dev_ptr();
        sh.gate_inp      = d_ginp.dev_ptr();
        sh.mid_bf16      = d_sh_mid.dev_ptr();
        sh.sg_f32        = d_sh_sg.dev_ptr();
        sh.sh_out        = d_sh_out.dev_ptr();
        sh.Is            = Is;
        sh.sh_out_is_f32 = false;
        sh.enable        = true;

        Fitq2MoeParams p13{};
        p13.num_rows = Ts; p13.num_experts = E; p13.topk = topk; p13.hidden_size = H; p13.inter_size = I;
        p13.rot_in = 128u; p13.rot_out = 128u; p13.a8_block_size = 128u;
        p13.activation = FitqMoeActivation::SiluSwiglu;
        p13.code_mask  = mask_w13;
        Fitq2MoeParams p2 = p13;
        p2.code_mask      = mask_w2;

        launch_fitq2_moe_w13_het_a8_simt(
            st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
            d_eids.dev_ptr(), d_ewts.dev_ptr(),
            d_w13_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w13_desc.dev_ptr()),
            d_w13_sr.dev_ptr(), d_w13_os.dev_ptr(), d_w2_sin.dev_ptr(), 128u,
            d_mid_bf.dev_ptr(), d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(), d_mid_ws.dev_ptr(),
            p13, d_splitk.dev_ptr(), d_splitk.size(), &sh);
        launch_fitq2_moe_w2_het_a8_simt_combine(
            st.native_handle(), d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(), d_mid_ws.dev_ptr(),
            d_eids.dev_ptr(), d_w2_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w2_desc.dev_ptr()),
            d_w2_sr.dev_ptr(), d_w2_os.dev_ptr(), d_dummy_y.dev_ptr(),
            false, p2, d_splitk.dev_ptr(), d_splitk.size(), &sh);
        CHECK_OK(st.synchronize());

        std::vector<uint16_t> gpu_sh(Ts * H);
        CHECK_OK(st.download_sync(d_sh_out.view(), gpu_sh.data(), d_sh_out.size()));

        // CPU reference for routed + BF16 shared expert
        float max_abs = 0.0f, max_ref = 1e-6f;
        for (uint32_t t = 0u; t < Ts; ++t) {
            float gdot = 0.0f;
            for (uint32_t h = 0u; h < H; ++h) gdot += host_bf16_to_f32(h_sh_ginp[h]) * h_x_f32[t * H + h];
            const float sg = host_sigmoid_f32(gdot);
            std::vector<float> smid(Is, 0.0f);
            for (uint32_t i = 0u; i < Is; ++i) {
                float gv = 0.0f, uv = 0.0f;
                for (uint32_t h = 0u; h < H; ++h) {
                    gv += host_bf16_to_f32(h_sh_gw[i * H + h]) * h_x_f32[t * H + h];
                    uv += host_bf16_to_f32(h_sh_uw[i * H + h]) * h_x_f32[t * H + h];
                }
                smid[i] = host_bf16_to_f32(host_f32_to_bf16_rne(host_silu_f32(gv) * uv));
            }
            for (uint32_t h = 0u; h < H; ++h) {
                float down = 0.0f;
                for (uint32_t i = 0u; i < Is; ++i) down += host_bf16_to_f32(h_sh_dw[h * Is + i]) * smid[i];
                const float ref_v = host_bf16_to_f32(host_f32_to_bf16_rne(ref_y[t * H + h] + sg * down));
                const float gpu_v = host_bf16_to_f32(gpu_sh[t * H + h]);
                max_abs = std::max(max_abs, std::fabs(gpu_v - ref_v));
                max_ref = std::max(max_ref, std::fabs(ref_v));
            }
        }
        CHECK(max_abs <= 2e-2f * max_ref + 2e-3f,
              "MoE SIMT shared-expert fusion parity FAIL: max_abs=%.6g max_ref=%.6g", max_abs, max_ref);
    }

    // 4c. Grouped WMMA MoE at T=16 (BM=16), T=64 (BM=16), and T=80 (BM=32 w13 / BM=64 w2)
    const uint32_t wmma_ts[] = {16u, 64u, 80u};
    for (uint32_t T : wmma_ts) {
        const uint32_t P = T * topk;
        DeviceBuffer d_counts, d_off, d_pair_pos, d_src_pair, d_tile_ws;
        DeviceBuffer d_a_sort, d_sc_sort, d_ws_sort, d_wts_sort;
        DeviceBuffer d_mid_bf, d_mid_a8, d_mid_sc, d_mid_ws, d_y_pair, d_y_out;

        CHECK_OK(dev.alloc_device(E * sizeof(int32_t), &d_counts));
        CHECK_OK(dev.alloc_device((E + 1u) * sizeof(int32_t), &d_off));
        CHECK_OK(dev.alloc_device(P * sizeof(int32_t), &d_pair_pos));
        CHECK_OK(dev.alloc_device(P * sizeof(int32_t), &d_src_pair));
        CHECK_OK(dev.alloc_device(fitq_moe_tile_ws_bytes(P, E), &d_tile_ws));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * H, &d_a_sort));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * num_blks_h * sizeof(float), &d_sc_sort));
        CHECK_OK(dev.alloc_device(P * sizeof(float), &d_ws_sort));
        CHECK_OK(dev.alloc_device(P * sizeof(float), &d_wts_sort));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * I * sizeof(uint16_t), &d_mid_bf));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * I, &d_mid_a8));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * num_blks_i * sizeof(float), &d_mid_sc));
        CHECK_OK(dev.alloc_device(P * sizeof(float), &d_mid_ws));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(P) * H * sizeof(uint16_t), &d_y_pair));
        CHECK_OK(dev.alloc_device(static_cast<size_t>(T) * H * sizeof(uint16_t), &d_y_out));

        launch_fitq_moe_group_prep(st.native_handle(), d_eids.dev_ptr(), d_counts.dev_ptr(),
                                   d_off.dev_ptr(), d_pair_pos.dev_ptr(), d_src_pair.dev_ptr(),
                                   T, E, topk);
        launch_fitq2_moe_gather_a8_b128(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                        d_ewts.dev_ptr(), d_src_pair.dev_ptr(),
                                        d_a_sort.dev_ptr(), d_sc_sort.dev_ptr(), d_ws_sort.dev_ptr(),
                                        d_wts_sort.dev_ptr(), P, topk, H, num_blks_h);

        Fitq2MoeParams p13{};
        p13.num_rows = T; p13.num_experts = E; p13.topk = topk; p13.hidden_size = H; p13.inter_size = I;
        p13.rot_in = 128u; p13.rot_out = 128u; p13.a8_block_size = 128u;
        p13.activation = FitqMoeActivation::SiluSwiglu;
        p13.code_mask  = mask_w13;
        Fitq2MoeParams p2 = p13;
        p2.code_mask      = mask_w2;

        launch_fitq2_moe_w13_het_a8_wmma(
            st.native_handle(), d_a_sort.dev_ptr(), d_sc_sort.dev_ptr(), d_ws_sort.dev_ptr(),
            d_wts_sort.dev_ptr(), d_off.dev_ptr(),
            d_w13_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w13_desc.dev_ptr()),
            d_w13_sr.dev_ptr(), d_w13_os.dev_ptr(), d_w2_sin.dev_ptr(), 128u,
            d_tile_ws.dev_ptr(), d_mid_bf.dev_ptr(), d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(),
            d_mid_ws.dev_ptr(), P, T, p13);
        launch_fitq2_moe_w2_het_a8_wmma(
            st.native_handle(), d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(), d_mid_ws.dev_ptr(),
            d_off.dev_ptr(), d_w2_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w2_desc.dev_ptr()),
            d_w2_sr.dev_ptr(), d_w2_os.dev_ptr(), d_tile_ws.dev_ptr(), d_y_pair.dev_ptr(), P, T, p2);
        launch_fitq_moe_scatter_combine_bf16(st.native_handle(), d_y_pair.dev_ptr(), d_pair_pos.dev_ptr(),
                                             d_y_out.dev_ptr(), T, topk, H, false, nullptr);
        CHECK_OK(st.synchronize());

        std::vector<uint16_t> h_out(static_cast<size_t>(T) * H);
        CHECK_OK(st.download_sync(d_y_out.view(), h_out.data(), d_y_out.size()));

        float max_abs = 0.0f, max_ref = 1e-6f;
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t h = 0u; h < H; ++h) {
                const float gv = host_bf16_to_f32(h_out[static_cast<size_t>(t) * H + h]);
                const float rv = host_bf16_to_f32(host_f32_to_bf16_rne(ref_y[static_cast<size_t>(t) * H + h]));
                CHECK(std::isfinite(gv), "MoE WMMA T=%u non-finite (%u,%u)", T, t, h);
                max_abs = std::max(max_abs, std::fabs(gv - rv));
                max_ref = std::max(max_ref, std::fabs(rv));
            }
        }
        CHECK(max_abs <= 2e-2f * max_ref + 2e-3f,
              "MoE WMMA T=%u parity FAIL: max_abs=%.6g max_ref=%.6g", T, max_abs, max_ref);
    }

    // Silence unused helper warning for SiTU reference check (also run quick SiTU smoke test!)
    {
        const uint16_t s = host_situ_bf16(0.5f, -0.25f, 0.3f, 4.0f, 25.0f);
        CHECK(std::isfinite(host_bf16_to_f32(s)), "host_situ_bf16 finite check");
    }

    std::printf("  [PASS] Het MoE SIMT (single+Split-K+shared, rows_exact T=1==T=4) & WMMA (T=16/64/80)\n");
}

} // namespace

int main() {
    std::unique_ptr<HipDevice> dev;
    const Status st = HipDevice::create(0, 64ULL << 20, &dev);
    if (!st.ok() || !dev) {
        std::fprintf(stderr, "test_fitq2_kernels_gpu: HipDevice::create failed: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("test_fitq2_kernels_gpu: running on %s\n", dev->caps().name.c_str());

    test_g0_decode_rings(*dev);
    if (g_failures == 0) test_rotate_quant_a8_b128(*dev);
    if (g_failures == 0) test_dense_simt_and_wmma(*dev);
    if (g_failures == 0) test_het_moe_simt_and_wmma(*dev);

    std::printf("test_fitq2_kernels_gpu: %d checks, %d failures\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}

#endif // MAGNETO_ENABLE_HIP
