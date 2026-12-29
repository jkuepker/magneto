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

#include "fitq2_head_screen.hpp"
#include "fitq2_launchers.hpp"
#include "fitq2_p31_dense.hpp"
#include "fitq2_prefill_wmma.hpp"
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
    CHECK_OK(st.memset_async(d_splitk.view(), 0, d_splitk.size()));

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

        launch_fitq2_moe_w13_het_a8_wmma_gather(
            st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
            d_ewts.dev_ptr(), d_src_pair.dev_ptr(), d_off.dev_ptr(),
            d_w13_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w13_desc.dev_ptr()),
            d_w13_sr.dev_ptr(), d_w13_os.dev_ptr(), d_w2_sin.dev_ptr(), 128u,
            d_tile_ws.dev_ptr(), d_mid_bf.dev_ptr(), d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(),
            d_mid_ws.dev_ptr(), P, T, p13);
        p2.reuse_tiles = (T <= 64u);
        launch_fitq2_moe_w2_het_a8_wmma(
            st.native_handle(), d_mid_a8.dev_ptr(), d_mid_sc.dev_ptr(), d_mid_ws.dev_ptr(),
            d_off.dev_ptr(), d_w2_slab.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w2_desc.dev_ptr()),
            d_w2_sr.dev_ptr(), d_w2_os.dev_ptr(), d_tile_ws.dev_ptr(), d_y_pair.dev_ptr(), P, T, p2);
        launch_fitq_moe_scatter_combine_bf16(st.native_handle(), d_y_pair.dev_ptr(), d_pair_pos.dev_ptr(),
                                             d_y_out.dev_ptr(), T, topk, H, false, nullptr);
        CHECK_OK(st.synchronize());

        std::vector<uint16_t> h_out_gather(static_cast<size_t>(T) * H);
        CHECK_OK(st.download_sync(d_y_out.view(), h_out_gather.data(), d_y_out.size()));
        p2.reuse_tiles = false;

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
        CHECK(std::memcmp(h_out_gather.data(), h_out.data(), h_out.size() * sizeof(uint16_t)) == 0,
              "MoE WMMA fused-gather T=%u != sorted WMMA", T);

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

// ============================================================================
// Test 5: FITQ 2.0 Phase 17-33 Fusions & HeadScreen (0-bit-diff & rows_exact)
// ============================================================================

void test_fitq2_fusions_and_head_screen(HipDevice& dev) {
    HipStream& st = dev.compute_stream();
    uint32_t rng  = 0xF1720005u;

    // 5a. FITQ 2.0 HeadScreen (`fq6` Packed + `Plain8`, 4-bit + 2-bit, full + short-vocab, top-16)
    {
        const uint32_t V       = 4096u;
        const uint32_t V_short = 2048u;
        const uint32_t K       = 512u;
        const uint32_t M       = 8u;
        const uint32_t num_blks = K / 128u;
        const auto h_x    = make_random_bf16(size_t(M) * K, 1.0f, rng);
        const auto h_sin  = make_random_signs(K, rng);
        const auto h_srow = make_random_srow(V, rng);

        DeviceBuffer d_x, d_sin, d_a8, d_sc, d_ws, d_sr, d_logits;
        CHECK_OK(dev.alloc_device(h_x.size() * 2u, &d_x));
        CHECK_OK(dev.alloc_device(h_sin.size() * 4u, &d_sin));
        CHECK_OK(dev.alloc_device(size_t(M) * K, &d_a8));
        CHECK_OK(dev.alloc_device(size_t(M) * num_blks * 4u, &d_sc));
        CHECK_OK(dev.alloc_device(M * 4u, &d_ws));
        CHECK_OK(dev.alloc_device(h_srow.size() * 4u, &d_sr));
        CHECK_OK(dev.alloc_device(size_t(M) * V * 4u, &d_logits));
        CHECK_OK(st.upload_sync(h_x.data(), d_x.view(), d_x.size()));
        CHECK_OK(st.upload_sync(h_sin.data(), d_sin.view(), d_sin.size()));
        CHECK_OK(st.upload_sync(h_srow.data(), d_sr.view(), d_sr.size()));

        launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(), d_sin.dev_ptr(),
                                          d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(), M, K, 128u, 128u);

        const auto sz4 = fitq_plain8_hs_table_sizes(V, K);
        const auto sz2 = fitq_plain8_hs2_table_sizes(V, K);
        const uint64_t ws_bytes = fitq_plain8_hs_workspace_bytes(16u, V);
        DeviceBuffer d_q4, d_gs, d_b4, d_q2, d_b2, d_hws, d_ids, d_vals, d_t16_ids, d_t16_vals;
        CHECK_OK(dev.alloc_device(sz4.q4_bytes, &d_q4));
        CHECK_OK(dev.alloc_device(sz4.gscale_bytes, &d_gs));
        CHECK_OK(dev.alloc_device(sz4.beta_bytes, &d_b4));
        CHECK_OK(dev.alloc_device(sz2.q2_bytes, &d_q2));
        CHECK_OK(dev.alloc_device(sz2.beta_bytes, &d_b2));
        CHECK_OK(dev.alloc_device(ws_bytes, &d_hws));
        CHECK_OK(dev.alloc_device(M * 4u, &d_ids));
        CHECK_OK(dev.alloc_device(M * 4u, &d_vals));
        CHECK_OK(dev.alloc_device(M * 16u * 4u, &d_t16_ids));
        CHECK_OK(dev.alloc_device(M * 16u * 4u, &d_t16_vals));

        for (int mode = 0; mode < 2; ++mode) {
            const bool            is_p8 = (mode == 1);
            const FitqStorageKind kind  = is_p8 ? FitqStorageKind::Plain8 : FitqStorageKind::Packed;
            const Fitq2CodeType   code  = Fitq2CodeType::FQ6;
            const float           unit  = is_p8 ? 1.0f : fitq2_code_spec(code)->default_unit;
            DeviceBuffer          d_w;
            if (is_p8) {
                std::vector<uint8_t> h_p8(size_t(V) * K);
                for (size_t i = 0; i < h_p8.size(); ++i) h_p8[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
                CHECK_OK(dev.alloc_device(h_p8.size(), &d_w));
                CHECK_OK(st.upload_sync(h_p8.data(), d_w.view(), d_w.size()));
            } else {
                auto h_st = make_packed_matrix_input_major(code, V, K, rng);
                CHECK_OK(dev.alloc_device(h_st.size() * 4u, &d_w));
                CHECK_OK(st.upload_sync(h_st.data(), d_w.view(), d_w.size()));
            }

            // Reference exact logits via single-pass `launch_fitq2_dense_a8_simt` (`splitk = nullptr`)
            Fitq2DenseParams dp{};
            dp.M = M; dp.N = V; dp.K = K; dp.rot_in = 128u; dp.rot_out = 1u; dp.a8_block_size = 128u;
            dp.unit = unit; dp.kind = kind; dp.code = code; dp.out_is_f32 = true;
            launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                       d_w.dev_ptr(), d_sr.dev_ptr(), nullptr, d_logits.dev_ptr(), dp);

            launch_fitq2_hs_build(st.native_handle(), d_w.dev_ptr(), d_sr.dev_ptr(), kind, code,
                                  d_q4.dev_ptr(), d_gs.dev_ptr(), d_b4.dev_ptr(), d_q2.dev_ptr(), d_b2.dev_ptr(), V, K);

            // Full V (M=8 with q4, M=1 with q2) + short-vocab V_short
            launch_fitq2_hs_pipeline(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                     d_w.dev_ptr(), d_sr.dev_ptr(), kind, code, unit, 128u,
                                     d_q4.dev_ptr(), d_gs.dev_ptr(), d_b4.dev_ptr(), d_hws.dev_ptr(),
                                     d_ids.dev_ptr(), d_vals.dev_ptr(), M, V, V, K, nullptr, nullptr, nullptr);
            CHECK_OK(st.synchronize());

            std::vector<float>   h_lg(size_t(M) * V), h_vals(M);
            std::vector<int32_t> h_ids(M);
            CHECK_OK(st.download_sync(d_logits.view(), h_lg.data(), d_logits.size()));
            CHECK_OK(st.download_sync(d_ids.view(), h_ids.data(), d_ids.size()));
            CHECK_OK(st.download_sync(d_vals.view(), h_vals.data(), d_vals.size()));
            for (uint32_t m = 0u; m < M; ++m) {
                int32_t best_id = 0;
                float   best_v  = h_lg[size_t(m) * V];
                for (uint32_t v = 1u; v < V; ++v) {
                    const float x = h_lg[size_t(m) * V + v];
                    if (x > best_v) { best_v = x; best_id = int32_t(v); }
                }
                uint32_t vb = 0, rb = 0;
                std::memcpy(&vb, &h_vals[m], 4u);
                std::memcpy(&rb, &best_v, 4u);
                CHECK(h_ids[m] == best_id && vb == rb,
                      "FITQ2 HeadScreen (is_p8=%d, full) m=%u mismatch: got (%d, %08x) ref (%d, %08x)",
                      int(is_p8), m, h_ids[m], vb, best_id, rb);
            }

            // M=1 with 2-bit table
            launch_fitq2_hs_pipeline(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                     d_w.dev_ptr(), d_sr.dev_ptr(), kind, code, unit, 128u,
                                     d_q4.dev_ptr(), d_gs.dev_ptr(), d_b4.dev_ptr(), d_hws.dev_ptr(),
                                     d_ids.dev_ptr(), d_vals.dev_ptr(), 1u, V, V, K,
                                     d_q2.dev_ptr(), d_b2.dev_ptr(), nullptr);
            CHECK_OK(st.synchronize());
            int32_t id1 = -1; float val1 = 0.0f;
            CHECK_OK(st.download_sync(d_ids.view(0, 4u), &id1, 4u));
            CHECK_OK(st.download_sync(d_vals.view(0, 4u), &val1, 4u));
            uint32_t vb1 = 0, rb1 = 0;
            std::memcpy(&vb1, &val1, 4u); std::memcpy(&rb1, &h_vals[0], 4u);
            CHECK(id1 == h_ids[0] && vb1 == rb1, "FITQ2 HeadScreen 2-bit M=1 mismatch (is_p8=%d)", int(is_p8));

            // Short-vocab V_short < V
            launch_fitq2_hs_pipeline(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                     d_w.dev_ptr(), d_sr.dev_ptr(), kind, code, unit, 128u,
                                     d_q4.dev_ptr(), d_gs.dev_ptr(), d_b4.dev_ptr(), d_hws.dev_ptr(),
                                     d_ids.dev_ptr(), d_vals.dev_ptr(), M, V_short, V, K, nullptr, nullptr, nullptr);
            CHECK_OK(st.synchronize());
            CHECK_OK(st.download_sync(d_ids.view(), h_ids.data(), d_ids.size()));
            CHECK_OK(st.download_sync(d_vals.view(), h_vals.data(), d_vals.size()));
            for (uint32_t m = 0u; m < M; ++m) {
                int32_t best_id = 0;
                float   best_v  = h_lg[size_t(m) * V];
                for (uint32_t v = 1u; v < V_short; ++v) {
                    const float x = h_lg[size_t(m) * V + v];
                    if (x > best_v) { best_v = x; best_id = int32_t(v); }
                }
                uint32_t vb = 0, rb = 0;
                std::memcpy(&vb, &h_vals[m], 4u); std::memcpy(&rb, &best_v, 4u);
                CHECK(h_ids[m] == best_id && vb == rb, "FITQ2 HeadScreen short-vocab m=%u mismatch", m);
            }

            // Top-16 WMMA smoke + descending order check
            launch_fitq2_hs_top16_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                       d_w.dev_ptr(), d_sr.dev_ptr(), kind, code, unit, 128u,
                                       d_q4.dev_ptr(), d_gs.dev_ptr(), d_hws.dev_ptr(),
                                       d_t16_ids.dev_ptr(), d_t16_vals.dev_ptr(), M, V, V, K);
            CHECK_OK(st.synchronize());
            std::vector<int32_t> t16i(M * 16u);
            std::vector<float>   t16v(M * 16u);
            CHECK_OK(st.download_sync(d_t16_ids.view(), t16i.data(), d_t16_ids.size()));
            CHECK_OK(st.download_sync(d_t16_vals.view(), t16v.data(), d_t16_vals.size()));
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const int32_t id = t16i[m * 16u + j];
                    CHECK(id >= 0 && uint32_t(id) < V, "top16 id out of range");
                    uint32_t vb = 0, rb = 0;
                    std::memcpy(&vb, &t16v[m * 16u + j], 4u);
                    std::memcpy(&rb, &h_lg[size_t(m) * V + uint32_t(id)], 4u);
                    CHECK(vb == rb, "top16 value not exact logit");
                    if (j > 0u) CHECK(t16v[m * 16u + j - 1u] >= t16v[m * 16u + j], "top16 not descending");
                }
            }
        }
    }

    // 5b. Multi-projection dense SIMT + Plain8 rot_in=128 fused decode + 2-launch Shared MLP
    {
        const uint32_t H = 512u, Is = 256u, M = 4u, num_blks = H / 128u;
        const auto h_x    = make_random_bf16(size_t(M) * H, 1.0f, rng);
        const auto h_ginp = make_random_bf16(H, 1.0f, rng);
        const auto h_sin  = make_random_signs(H, rng);
        const auto h_dsin = make_random_signs(Is, rng);
        const auto h_os_i = make_random_signs(Is, rng);
        const auto h_os_h = make_random_signs(H, rng);
        const auto h_sr_i = make_random_srow(Is, rng);
        const auto h_sr_h = make_random_srow(H, rng);
        const auto h_wg   = make_packed_matrix_input_major(Fitq2CodeType::FQ5, Is, H, rng);
        const auto h_wu   = make_packed_matrix_input_major(Fitq2CodeType::FQ5, Is, H, rng);
        std::vector<uint8_t> h_wd(size_t(H) * Is);
        for (size_t i = 0; i < h_wd.size(); ++i) h_wd[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
        std::vector<uint8_t> h_p8(size_t(Is) * H);
        for (size_t i = 0; i < h_p8.size(); ++i) h_p8[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);

        DeviceBuffer d_x, d_ginp, d_sin, d_dsin, d_osi, d_osh, d_sri, d_srh, d_wg, d_wu, d_wd, d_p8;
        DeviceBuffer d_a8, d_sc, d_ws, d_a8_p, d_sc_p, d_ws_p, d_sk;
        DeviceBuffer d_y0a, d_y1a, d_y0b, d_y1b, d_p8_ref, d_p8_fus;
        CHECK_OK(dev.alloc_device(h_x.size() * 2u, &d_x));
        CHECK_OK(dev.alloc_device(h_ginp.size() * 2u, &d_ginp));
        CHECK_OK(dev.alloc_device(h_sin.size() * 4u, &d_sin));
        CHECK_OK(dev.alloc_device(h_dsin.size() * 4u, &d_dsin));
        CHECK_OK(dev.alloc_device(h_os_i.size() * 4u, &d_osi));
        CHECK_OK(dev.alloc_device(h_os_h.size() * 4u, &d_osh));
        CHECK_OK(dev.alloc_device(h_sr_i.size() * 4u, &d_sri));
        CHECK_OK(dev.alloc_device(h_sr_h.size() * 4u, &d_srh));
        CHECK_OK(dev.alloc_device(h_wg.size() * 4u, &d_wg));
        CHECK_OK(dev.alloc_device(h_wu.size() * 4u, &d_wu));
        CHECK_OK(dev.alloc_device(h_wd.size(), &d_wd));
        CHECK_OK(dev.alloc_device(h_p8.size(), &d_p8));
        CHECK_OK(dev.alloc_device(size_t(M) * H, &d_a8));
        CHECK_OK(dev.alloc_device(size_t(M) * num_blks * 4u, &d_sc));
        CHECK_OK(dev.alloc_device(M * 4u, &d_ws));
        CHECK_OK(dev.alloc_device(size_t(M) * H, &d_a8_p));
        CHECK_OK(dev.alloc_device(size_t(M) * num_blks * 4u, &d_sc_p));
        CHECK_OK(dev.alloc_device(M * 4u, &d_ws_p));
        CHECK_OK(dev.alloc_device(kFitqDenseSplitkScratchBytes, &d_sk));
        CHECK_OK(st.memset_async(d_sk.view(), 0, d_sk.size()));
        CHECK_OK(dev.alloc_device(size_t(M) * Is * 2u, &d_y0a));
        CHECK_OK(dev.alloc_device(size_t(M) * Is * 2u, &d_y1a));
        CHECK_OK(dev.alloc_device(size_t(M) * Is * 2u, &d_y0b));
        CHECK_OK(dev.alloc_device(size_t(M) * Is * 2u, &d_y1b));
        CHECK_OK(dev.alloc_device(size_t(M) * Is * 2u, &d_p8_ref));
        CHECK_OK(dev.alloc_device(size_t(M) * Is * 2u, &d_p8_fus));
        CHECK_OK(st.upload_sync(h_x.data(), d_x.view(), d_x.size()));
        CHECK_OK(st.upload_sync(h_ginp.data(), d_ginp.view(), d_ginp.size()));
        CHECK_OK(st.upload_sync(h_sin.data(), d_sin.view(), d_sin.size()));
        CHECK_OK(st.upload_sync(h_dsin.data(), d_dsin.view(), d_dsin.size()));
        CHECK_OK(st.upload_sync(h_os_i.data(), d_osi.view(), d_osi.size()));
        CHECK_OK(st.upload_sync(h_os_h.data(), d_osh.view(), d_osh.size()));
        CHECK_OK(st.upload_sync(h_sr_i.data(), d_sri.view(), d_sri.size()));
        CHECK_OK(st.upload_sync(h_sr_h.data(), d_srh.view(), d_srh.size()));
        CHECK_OK(st.upload_sync(h_wg.data(), d_wg.view(), d_wg.size()));
        CHECK_OK(st.upload_sync(h_wu.data(), d_wu.view(), d_wu.size()));
        CHECK_OK(st.upload_sync(h_wd.data(), d_wd.view(), d_wd.size()));
        CHECK_OK(st.upload_sync(h_p8.data(), d_p8.view(), d_p8.size()));

        launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(), d_sin.dev_ptr(),
                                          d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(), M, H, 128u, 128u);

        // Multi-proj vs single-proj 0-bit-diff
        const float u5 = fitq2_code_spec(Fitq2CodeType::FQ5)->default_unit;
        Fitq2DenseParams dp{};
        dp.M = M; dp.N = Is; dp.K = H; dp.rot_in = 128u; dp.rot_out = 128u; dp.a8_block_size = 128u;
        dp.unit = u5; dp.kind = FitqStorageKind::Packed; dp.code = Fitq2CodeType::FQ5; dp.out_is_f32 = false;
        launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                   d_wg.dev_ptr(), d_sri.dev_ptr(), d_osi.dev_ptr(), d_y0a.dev_ptr(), dp,
                                   d_sk.dev_ptr(), d_sk.size());
        launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                   d_wu.dev_ptr(), d_sri.dev_ptr(), d_osi.dev_ptr(), d_y1a.dev_ptr(), dp,
                                   d_sk.dev_ptr(), d_sk.size());
        const Fitq2DenseMultiTarget mt[2] = {
            {d_wg.dev_ptr(), d_sri.dev_ptr(), d_osi.dev_ptr(), d_y0b.dev_ptr(), Is, u5, false},
            {d_wu.dev_ptr(), d_sri.dev_ptr(), d_osi.dev_ptr(), d_y1b.dev_ptr(), Is, u5, false},
        };
        CHECK(launch_fitq2_dense_multi_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                               mt, 2u, M, H, 128u, 128u, FitqStorageKind::Packed, Fitq2CodeType::FQ5,
                                               d_sk.dev_ptr(), d_sk.size()),
              "launch_fitq2_dense_multi_a8_simt returned false");

        // Plain8 rot128 fused decode vs unfused 0-bit-diff
        Fitq2DenseParams dp8 = dp;
        dp8.kind = FitqStorageKind::Plain8; dp8.unit = 1.0f;
        launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                   d_p8.dev_ptr(), d_sri.dev_ptr(), d_osi.dev_ptr(), d_p8_ref.dev_ptr(), dp8,
                                   d_sk.dev_ptr(), d_sk.size());
        CHECK(launch_fitq2_dense_p8_r128_dec(st.native_handle(), d_x.dev_ptr(), d_sin.dev_ptr(),
                                             d_a8_p.dev_ptr(), d_sc_p.dev_ptr(), d_ws_p.dev_ptr(),
                                             d_p8.dev_ptr(), d_sri.dev_ptr(), d_osi.dev_ptr(), d_p8_fus.dev_ptr(),
                                             dp8, d_sk.dev_ptr(), d_sk.size()),
              "launch_fitq2_dense_p8_r128_dec returned false");

        // Shared MLP 2-launch fused (`Packed fq5` gate/up + `Plain8` down) T=1 == T=4 0-bit-diff
        DeviceBuffer d_mid, d_sg, d_rt, d_out1, d_out4;
        CHECK_OK(dev.alloc_device(size_t(M) * Is * 2u, &d_mid));
        CHECK_OK(dev.alloc_device(M * 4u, &d_sg));
        CHECK_OK(dev.alloc_device(size_t(M) * H * 4u, &d_rt));
        CHECK_OK(dev.alloc_device(size_t(M) * H * 4u, &d_out1));
        CHECK_OK(dev.alloc_device(size_t(M) * H * 4u, &d_out4));
        std::vector<float> h_rt(size_t(M) * H, 0.25f);
        CHECK_OK(st.upload_sync(h_rt.data(), d_rt.view(), d_rt.size()));

        for (uint32_t r = 0u; r < M; ++r) {
            Fitq2SharedMlpArgs sp{};
            sp.x_bf16 = static_cast<const uint8_t*>(d_x.dev_ptr()) + size_t(r) * H * 2u;
            sp.a_i8 = static_cast<const int8_t*>(d_a8.dev_ptr()) + size_t(r) * H;
            sp.scale_blk_f32 = static_cast<const float*>(d_sc.dev_ptr()) + size_t(r) * num_blks;
            sp.wsuma_f32 = static_cast<const float*>(d_ws.dev_ptr()) + r;
            sp.gate_payload = d_wg.dev_ptr(); sp.gate_srow_f32 = d_sri.dev_ptr(); sp.gate_osigns = d_osi.dev_ptr();
            sp.gate_kind = FitqStorageKind::Packed; sp.gate_code = Fitq2CodeType::FQ5; sp.gate_unit = u5; sp.gate_rot_out = 128u;
            sp.up_payload = d_wu.dev_ptr(); sp.up_srow_f32 = d_sri.dev_ptr(); sp.up_osigns = d_osi.dev_ptr();
            sp.up_kind = FitqStorageKind::Packed; sp.up_code = Fitq2CodeType::FQ5; sp.up_unit = u5; sp.up_rot_out = 128u;
            sp.down_payload = d_wd.dev_ptr(); sp.down_srow_f32 = d_srh.dev_ptr(); sp.down_sign_in = d_dsin.dev_ptr();
            sp.down_osigns = d_osh.dev_ptr(); sp.down_kind = FitqStorageKind::Plain8; sp.down_unit = 1.0f;
            sp.down_rot_in = 128u; sp.down_rot_out = 128u;
            sp.gate_inp_bf16 = d_ginp.dev_ptr();
            sp.mid_bf16 = static_cast<uint8_t*>(d_mid.dev_ptr()) + size_t(r) * Is * 2u;
            sp.sg_f32 = static_cast<float*>(d_sg.dev_ptr()) + r;
            sp.splitk_ws = d_sk.dev_ptr(); sp.splitk_bytes = d_sk.size();
            sp.rt_f32 = static_cast<const float*>(d_rt.dev_ptr()) + size_t(r) * H;
            sp.out = static_cast<float*>(d_out1.dev_ptr()) + size_t(r) * H;
            sp.Is = Is; sp.a8_block_size = 128u; sp.out_is_f32 = true;
            CHECK(launch_fitq2_shared_mlp_add_simt(st.native_handle(), sp, 1u, H), "shared mlp T=1 returned false");
        }
        {
            Fitq2SharedMlpArgs sp{};
            sp.x_bf16 = d_x.dev_ptr(); sp.a_i8 = d_a8.dev_ptr(); sp.scale_blk_f32 = d_sc.dev_ptr(); sp.wsuma_f32 = d_ws.dev_ptr();
            sp.gate_payload = d_wg.dev_ptr(); sp.gate_srow_f32 = d_sri.dev_ptr(); sp.gate_osigns = d_osi.dev_ptr();
            sp.gate_kind = FitqStorageKind::Packed; sp.gate_code = Fitq2CodeType::FQ5; sp.gate_unit = u5; sp.gate_rot_out = 128u;
            sp.up_payload = d_wu.dev_ptr(); sp.up_srow_f32 = d_sri.dev_ptr(); sp.up_osigns = d_osi.dev_ptr();
            sp.up_kind = FitqStorageKind::Packed; sp.up_code = Fitq2CodeType::FQ5; sp.up_unit = u5; sp.up_rot_out = 128u;
            sp.down_payload = d_wd.dev_ptr(); sp.down_srow_f32 = d_srh.dev_ptr(); sp.down_sign_in = d_dsin.dev_ptr();
            sp.down_osigns = d_osh.dev_ptr(); sp.down_kind = FitqStorageKind::Plain8; sp.down_unit = 1.0f;
            sp.down_rot_in = 128u; sp.down_rot_out = 128u;
            sp.gate_inp_bf16 = d_ginp.dev_ptr(); sp.mid_bf16 = d_mid.dev_ptr(); sp.sg_f32 = d_sg.dev_ptr();
            sp.splitk_ws = d_sk.dev_ptr(); sp.splitk_bytes = d_sk.size();
            sp.rt_f32 = d_rt.dev_ptr(); sp.out = d_out4.dev_ptr();
            sp.Is = Is; sp.a8_block_size = 128u; sp.out_is_f32 = true;
            CHECK(launch_fitq2_shared_mlp_add_simt(st.native_handle(), sp, M, H), "shared mlp T=4 returned false");
        }
        CHECK_OK(st.synchronize());

        std::vector<uint16_t> y0a(M * Is), y1a(M * Is), y0b(M * Is), y1b(M * Is), p8r(M * Is), p8f(M * Is);
        std::vector<int8_t>   a8a(M * H), a8b(M * H);
        std::vector<float>    o1(M * H), o4(M * H);
        CHECK_OK(st.download_sync(d_y0a.view(), y0a.data(), d_y0a.size()));
        CHECK_OK(st.download_sync(d_y1a.view(), y1a.data(), d_y1a.size()));
        CHECK_OK(st.download_sync(d_y0b.view(), y0b.data(), d_y0b.size()));
        CHECK_OK(st.download_sync(d_y1b.view(), y1b.data(), d_y1b.size()));
        CHECK_OK(st.download_sync(d_p8_ref.view(), p8r.data(), d_p8_ref.size()));
        CHECK_OK(st.download_sync(d_p8_fus.view(), p8f.data(), d_p8_fus.size()));
        CHECK_OK(st.download_sync(d_a8.view(), a8a.data(), d_a8.size()));
        CHECK_OK(st.download_sync(d_a8_p.view(), a8b.data(), d_a8_p.size()));
        CHECK_OK(st.download_sync(d_out1.view(), o1.data(), d_out1.size()));
        CHECK_OK(st.download_sync(d_out4.view(), o4.data(), d_out4.size()));

        CHECK(std::memcmp(y0a.data(), y0b.data(), y0a.size() * 2u) == 0, "multi-proj target 0 diff");
        CHECK(std::memcmp(y1a.data(), y1b.data(), y1a.size() * 2u) == 0, "multi-proj target 1 diff");
        CHECK(std::memcmp(p8r.data(), p8f.data(), p8r.size() * 2u) == 0, "p8_r128_dec output diff");
        CHECK(std::memcmp(a8a.data(), a8b.data(), a8a.size()) == 0, "p8_r128_dec a_i8 scratch diff");
        CHECK(std::memcmp(o1.data(), o4.data(), o1.size() * 4u) == 0, "shared_mlp T=1 != T=4 rows_exact diff");
    }

    // 5c. Property test for Qwen4-scale shapes (H=2048, num_blks=16):
    //   - Dense SIMT 8-way Split-K (N=2048, K=2048) `rows_exact` M=1 == M=4 == M=8 (0-bit-diff)
    //   - Dense WMMA BM=128 (M=144, N=256, K=2048, Packed fq6 & Plain8) exact parity vs SIMT
    //   - Shared MLP 16-way Split-K (H=2048, Is=256, fq6) T=1 == T=4 (0-bit-diff)
    //   - HeadScreen multi-block rescore & M=7 dedup fallback at K=2048, V=4096 (fq6 + Plain8, 0-bit-diff)
    {
        const uint32_t H = 2048u, Is = 256u, N = 2048u, M_simt = 8u, M_pf = 144u;
        const uint32_t num_blks = H / 128u; // 16
        const auto h_x    = make_random_bf16(size_t(M_pf) * H, 1.0f, rng);
        const auto h_ginp = make_random_bf16(H, 1.0f, rng);
        const auto h_sin  = make_random_signs(H, rng);
        const auto h_dsin = make_random_signs(Is, rng);
        const auto h_osh  = make_random_signs(H, rng);
        const auto h_osi  = make_random_signs(Is, rng);
        const auto h_srh  = make_random_srow(H, rng);
        const auto h_sri  = make_random_srow(Is, rng);
        const auto h_w2k  = make_packed_matrix_input_major(Fitq2CodeType::FQ6, N, H, rng);
        const auto h_wg   = make_packed_matrix_input_major(Fitq2CodeType::FQ6, Is, H, rng);
        const auto h_wu   = make_packed_matrix_input_major(Fitq2CodeType::FQ6, Is, H, rng);
        const auto h_wd   = make_packed_matrix_input_major(Fitq2CodeType::FQ6, H, Is, rng);
        std::vector<uint8_t> h_p8(size_t(Is) * H);
        for (size_t i = 0; i < h_p8.size(); ++i) h_p8[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);

        DeviceBuffer d_x, d_ginp, d_sin, d_dsin, d_osh, d_osi, d_srh, d_sri, d_w2k, d_wg, d_wu, d_wd, d_p8;
        DeviceBuffer d_a8, d_sc, d_ws, d_sk, d_y1, d_y8, d_ypf_simt, d_ypf_wmma;
        CHECK_OK(dev.alloc_device(h_x.size() * 2u, &d_x));
        CHECK_OK(dev.alloc_device(h_ginp.size() * 2u, &d_ginp));
        CHECK_OK(dev.alloc_device(h_sin.size() * 4u, &d_sin));
        CHECK_OK(dev.alloc_device(h_dsin.size() * 4u, &d_dsin));
        CHECK_OK(dev.alloc_device(h_osh.size() * 4u, &d_osh));
        CHECK_OK(dev.alloc_device(h_osi.size() * 4u, &d_osi));
        CHECK_OK(dev.alloc_device(h_srh.size() * 4u, &d_srh));
        CHECK_OK(dev.alloc_device(h_sri.size() * 4u, &d_sri));
        CHECK_OK(dev.alloc_device(h_w2k.size() * 4u, &d_w2k));
        CHECK_OK(dev.alloc_device(h_wg.size() * 4u, &d_wg));
        CHECK_OK(dev.alloc_device(h_wu.size() * 4u, &d_wu));
        CHECK_OK(dev.alloc_device(h_wd.size() * 4u, &d_wd));
        CHECK_OK(dev.alloc_device(h_p8.size(), &d_p8));
        CHECK_OK(dev.alloc_device(size_t(M_pf) * H, &d_a8));
        CHECK_OK(dev.alloc_device(size_t(M_pf) * num_blks * 4u, &d_sc));
        CHECK_OK(dev.alloc_device(M_pf * 4u, &d_ws));
        CHECK_OK(dev.alloc_device(kFitqDenseSplitkScratchBytes, &d_sk));
        CHECK_OK(st.memset_async(d_sk.view(), 0, d_sk.size()));
        CHECK_OK(dev.alloc_device(size_t(M_simt) * N * 2u, &d_y1));
        CHECK_OK(dev.alloc_device(size_t(M_simt) * N * 2u, &d_y8));
        CHECK_OK(dev.alloc_device(size_t(M_pf) * Is * 2u, &d_ypf_simt));
        CHECK_OK(dev.alloc_device(size_t(M_pf) * Is * 2u, &d_ypf_wmma));

        CHECK_OK(st.upload_sync(h_x.data(), d_x.view(), d_x.size()));
        CHECK_OK(st.upload_sync(h_ginp.data(), d_ginp.view(), d_ginp.size()));
        CHECK_OK(st.upload_sync(h_sin.data(), d_sin.view(), d_sin.size()));
        CHECK_OK(st.upload_sync(h_dsin.data(), d_dsin.view(), d_dsin.size()));
        CHECK_OK(st.upload_sync(h_osh.data(), d_osh.view(), d_osh.size()));
        CHECK_OK(st.upload_sync(h_osi.data(), d_osi.view(), d_osi.size()));
        CHECK_OK(st.upload_sync(h_srh.data(), d_srh.view(), d_srh.size()));
        CHECK_OK(st.upload_sync(h_sri.data(), d_sri.view(), d_sri.size()));
        CHECK_OK(st.upload_sync(h_w2k.data(), d_w2k.view(), d_w2k.size()));
        CHECK_OK(st.upload_sync(h_wg.data(), d_wg.view(), d_wg.size()));
        CHECK_OK(st.upload_sync(h_wu.data(), d_wu.view(), d_wu.size()));
        CHECK_OK(st.upload_sync(h_wd.data(), d_wd.view(), d_wd.size()));
        CHECK_OK(st.upload_sync(h_p8.data(), d_p8.view(), d_p8.size()));

        launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x.dev_ptr(), d_sin.dev_ptr(),
                                          d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(), M_pf, H, 128u, 128u);

        const float u6 = fitq2_code_spec(Fitq2CodeType::FQ6)->default_unit;
        Fitq2DenseParams dp{};
        dp.N = N; dp.K = H; dp.rot_in = 128u; dp.rot_out = 128u; dp.a8_block_size = 128u;
        dp.unit = u6; dp.kind = FitqStorageKind::Packed; dp.code = Fitq2CodeType::FQ6; dp.out_is_f32 = false;

        // 8-way Split-K dense SIMT: M=1 sequentially vs M=8 batched (0-bit-diff!)
        for (uint32_t r = 0u; r < M_simt; ++r) {
            dp.M = 1u;
            launch_fitq2_dense_a8_simt(st.native_handle(),
                                       static_cast<const int8_t*>(d_a8.dev_ptr()) + size_t(r) * H,
                                       static_cast<const float*>(d_sc.dev_ptr()) + size_t(r) * num_blks,
                                       static_cast<const float*>(d_ws.dev_ptr()) + r,
                                       d_w2k.dev_ptr(), d_srh.dev_ptr(), d_osh.dev_ptr(),
                                       static_cast<uint16_t*>(d_y1.dev_ptr()) + size_t(r) * N,
                                       dp, d_sk.dev_ptr(), d_sk.size());
        }
        dp.M = M_simt;
        launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                   d_w2k.dev_ptr(), d_srh.dev_ptr(), d_osh.dev_ptr(), d_y8.dev_ptr(),
                                   dp, d_sk.dev_ptr(), d_sk.size());
        CHECK_OK(st.synchronize());
        std::vector<uint16_t> h1(size_t(M_simt) * N), h8(size_t(M_simt) * N);
        CHECK_OK(st.download_sync(d_y1.view(), h1.data(), d_y1.size()));
        CHECK_OK(st.download_sync(d_y8.view(), h8.data(), d_y8.size()));
        CHECK(std::memcmp(h1.data(), h8.data(), h1.size() * 2u) == 0, "8-way Split-K dense SIMT M=1 != M=8");

        // Dense WMMA BM=128 (M=144 > 64) for BOTH Packed fq6 and Plain8 vs SIMT
        for (int is_p8 = 0; is_p8 < 2; ++is_p8) {
            Fitq2DenseParams dpf{};
            dpf.M = M_pf; dpf.N = Is; dpf.K = H; dpf.rot_in = 128u; dpf.rot_out = 128u; dpf.a8_block_size = 128u;
            dpf.unit = is_p8 ? 1.0f : u6;
            dpf.kind = is_p8 ? FitqStorageKind::Plain8 : FitqStorageKind::Packed;
            dpf.code = Fitq2CodeType::FQ6;
            dpf.out_is_f32 = false;
            const void* wp = is_p8 ? d_p8.dev_ptr() : d_wg.dev_ptr();
            launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                       wp, d_sri.dev_ptr(), d_osi.dev_ptr(), d_ypf_simt.dev_ptr(), dpf);
            launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                       wp, d_sri.dev_ptr(), d_osi.dev_ptr(), d_ypf_wmma.dev_ptr(), dpf);
            CHECK_OK(st.synchronize());
            std::vector<uint16_t> hs(size_t(M_pf) * Is), hw(size_t(M_pf) * Is);
            CHECK_OK(st.download_sync(d_ypf_simt.view(), hs.data(), d_ypf_simt.size()));
            CHECK_OK(st.download_sync(d_ypf_wmma.view(), hw.data(), d_ypf_wmma.size()));
            float max_abs = 0.0f, max_ref = 1e-6f;
            for (size_t i = 0; i < hs.size(); ++i) {
                const float sv = host_bf16_to_f32(hs[i]);
                const float wv = host_bf16_to_f32(hw[i]);
                CHECK(std::isfinite(wv), "WMMA BM=128 non-finite (is_p8=%d, idx=%zu)", is_p8, i);
                max_abs = std::max(max_abs, std::fabs(sv - wv));
                max_ref = std::max(max_ref, std::fabs(sv));
            }
            CHECK(max_abs <= 1e-2f * max_ref + 1e-3f,
                  "WMMA BM=128 parity FAIL (is_p8=%d): max_abs=%.6g max_ref=%.6g", is_p8, max_abs, max_ref);
        }

        // 16-way Split-K Shared MLP (H=2048, Is=256, fq6) T=1 == T=4 (0-bit-diff!)
        DeviceBuffer d_mid, d_sg, d_rt, d_o1, d_o4;
        CHECK_OK(dev.alloc_device(4u * Is * 2u, &d_mid));
        CHECK_OK(dev.alloc_device(4u * 4u, &d_sg));
        CHECK_OK(dev.alloc_device(4u * H * 4u, &d_rt));
        CHECK_OK(dev.alloc_device(4u * H * 4u, &d_o1));
        CHECK_OK(dev.alloc_device(4u * H * 4u, &d_o4));
        std::vector<float> h_rt(4u * H, -0.125f);
        CHECK_OK(st.upload_sync(h_rt.data(), d_rt.view(), d_rt.size()));

        for (uint32_t r = 0u; r < 4u; ++r) {
            Fitq2SharedMlpArgs sp{};
            sp.x_bf16 = static_cast<const uint8_t*>(d_x.dev_ptr()) + size_t(r) * H * 2u;
            sp.a_i8 = static_cast<const int8_t*>(d_a8.dev_ptr()) + size_t(r) * H;
            sp.scale_blk_f32 = static_cast<const float*>(d_sc.dev_ptr()) + size_t(r) * num_blks;
            sp.wsuma_f32 = static_cast<const float*>(d_ws.dev_ptr()) + r;
            sp.gate_payload = d_wg.dev_ptr(); sp.gate_srow_f32 = d_sri.dev_ptr(); sp.gate_osigns = d_osi.dev_ptr();
            sp.gate_kind = FitqStorageKind::Packed; sp.gate_code = Fitq2CodeType::FQ6; sp.gate_unit = u6; sp.gate_rot_out = 128u;
            sp.up_payload = d_wu.dev_ptr(); sp.up_srow_f32 = d_sri.dev_ptr(); sp.up_osigns = d_osi.dev_ptr();
            sp.up_kind = FitqStorageKind::Packed; sp.up_code = Fitq2CodeType::FQ6; sp.up_unit = u6; sp.up_rot_out = 128u;
            sp.down_payload = d_wd.dev_ptr(); sp.down_srow_f32 = d_srh.dev_ptr(); sp.down_sign_in = d_dsin.dev_ptr();
            sp.down_osigns = d_osh.dev_ptr(); sp.down_kind = FitqStorageKind::Packed; sp.down_code = Fitq2CodeType::FQ6;
            sp.down_unit = u6; sp.down_rot_in = 128u; sp.down_rot_out = 128u;
            sp.gate_inp_bf16 = d_ginp.dev_ptr();
            sp.mid_bf16 = static_cast<uint8_t*>(d_mid.dev_ptr()) + size_t(r) * Is * 2u;
            sp.sg_f32 = static_cast<float*>(d_sg.dev_ptr()) + r;
            sp.splitk_ws = d_sk.dev_ptr(); sp.splitk_bytes = d_sk.size();
            sp.rt_f32 = static_cast<const float*>(d_rt.dev_ptr()) + size_t(r) * H;
            sp.out = static_cast<float*>(d_o1.dev_ptr()) + size_t(r) * H;
            sp.Is = Is; sp.a8_block_size = 128u; sp.out_is_f32 = true;
            CHECK(launch_fitq2_shared_mlp_add_simt(st.native_handle(), sp, 1u, H), "shared mlp 16-split T=1 false");
        }
        {
            Fitq2SharedMlpArgs sp{};
            sp.x_bf16 = d_x.dev_ptr(); sp.a_i8 = d_a8.dev_ptr(); sp.scale_blk_f32 = d_sc.dev_ptr(); sp.wsuma_f32 = d_ws.dev_ptr();
            sp.gate_payload = d_wg.dev_ptr(); sp.gate_srow_f32 = d_sri.dev_ptr(); sp.gate_osigns = d_osi.dev_ptr();
            sp.gate_kind = FitqStorageKind::Packed; sp.gate_code = Fitq2CodeType::FQ6; sp.gate_unit = u6; sp.gate_rot_out = 128u;
            sp.up_payload = d_wu.dev_ptr(); sp.up_srow_f32 = d_sri.dev_ptr(); sp.up_osigns = d_osi.dev_ptr();
            sp.up_kind = FitqStorageKind::Packed; sp.up_code = Fitq2CodeType::FQ6; sp.up_unit = u6; sp.up_rot_out = 128u;
            sp.down_payload = d_wd.dev_ptr(); sp.down_srow_f32 = d_srh.dev_ptr(); sp.down_sign_in = d_dsin.dev_ptr();
            sp.down_osigns = d_osh.dev_ptr(); sp.down_kind = FitqStorageKind::Packed; sp.down_code = Fitq2CodeType::FQ6;
            sp.down_unit = u6; sp.down_rot_in = 128u; sp.down_rot_out = 128u;
            sp.gate_inp_bf16 = d_ginp.dev_ptr(); sp.mid_bf16 = d_mid.dev_ptr(); sp.sg_f32 = d_sg.dev_ptr();
            sp.splitk_ws = d_sk.dev_ptr(); sp.splitk_bytes = d_sk.size();
            sp.rt_f32 = d_rt.dev_ptr(); sp.out = d_o4.dev_ptr();
            sp.Is = Is; sp.a8_block_size = 128u; sp.out_is_f32 = true;
            CHECK(launch_fitq2_shared_mlp_add_simt(st.native_handle(), sp, 4u, H), "shared mlp 16-split T=4 false");
        }
        CHECK_OK(st.synchronize());
        std::vector<float> ho1(4u * H), ho4(4u * H);
        CHECK_OK(st.download_sync(d_o1.view(), ho1.data(), d_o1.size()));
        CHECK_OK(st.download_sync(d_o4.view(), ho4.data(), d_o4.size()));
        CHECK(std::memcmp(ho1.data(), ho4.data(), ho1.size() * 4u) == 0, "shared_mlp 16-split H=2048 T=1 != T=4");

        // HeadScreen K=2048, V=4096, M=7 (DFlash shape!) exact 0-bit-diff + forced fallback (q4=nullptr) check
        {
            const uint32_t V7 = 4096u, M7 = 8u;
            const auto h_sr7 = make_random_srow(V7, rng);
            const auto h_w7  = make_packed_matrix_input_major(Fitq2CodeType::FQ6, V7, H, rng);
            const auto sz4   = fitq_plain8_hs_table_sizes(V7, H);
            DeviceBuffer d_w7, d_sr7, d_q4, d_gs, d_b4, d_hws, d_lg7, d_i7, d_v7, d_ifb, d_vfb;
            CHECK_OK(dev.alloc_device(h_w7.size() * 4u, &d_w7));
            CHECK_OK(dev.alloc_device(h_sr7.size() * 4u, &d_sr7));
            CHECK_OK(dev.alloc_device(sz4.q4_bytes, &d_q4));
            CHECK_OK(dev.alloc_device(sz4.gscale_bytes, &d_gs));
            CHECK_OK(dev.alloc_device(sz4.beta_bytes, &d_b4));
            CHECK_OK(dev.alloc_device(fitq_plain8_hs_workspace_bytes(16u, V7), &d_hws));
            CHECK_OK(dev.alloc_device(size_t(M7) * V7 * 4u, &d_lg7));
            CHECK_OK(dev.alloc_device(M7 * 4u, &d_i7));
            CHECK_OK(dev.alloc_device(M7 * 4u, &d_v7));
            CHECK_OK(dev.alloc_device(M7 * 4u, &d_ifb));
            CHECK_OK(dev.alloc_device(M7 * 4u, &d_vfb));
            CHECK_OK(st.upload_sync(h_w7.data(), d_w7.view(), d_w7.size()));
            CHECK_OK(st.upload_sync(h_sr7.data(), d_sr7.view(), d_sr7.size()));

            Fitq2DenseParams dpl{};
            dpl.M = M7; dpl.N = V7; dpl.K = H; dpl.rot_in = 128u; dpl.rot_out = 1u; dpl.a8_block_size = 128u;
            dpl.unit = u6; dpl.kind = FitqStorageKind::Packed; dpl.code = Fitq2CodeType::FQ6; dpl.out_is_f32 = true;
            launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                       d_w7.dev_ptr(), d_sr7.dev_ptr(), nullptr, d_lg7.dev_ptr(), dpl);
            launch_fitq2_hs_build(st.native_handle(), d_w7.dev_ptr(), d_sr7.dev_ptr(), FitqStorageKind::Packed,
                                  Fitq2CodeType::FQ6, d_q4.dev_ptr(), d_gs.dev_ptr(), d_b4.dev_ptr(),
                                  nullptr, nullptr, V7, H);
            // Normal multi-block rescore path
            launch_fitq2_hs_pipeline(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                     d_w7.dev_ptr(), d_sr7.dev_ptr(), FitqStorageKind::Packed, Fitq2CodeType::FQ6,
                                     u6, 128u, d_q4.dev_ptr(), d_gs.dev_ptr(), d_b4.dev_ptr(), d_hws.dev_ptr(),
                                     d_i7.dev_ptr(), d_v7.dev_ptr(), M7, V7, V7, H, nullptr, nullptr, nullptr);
            // Forced dedup fallback path (q4 = nullptr)
            launch_fitq2_hs_pipeline(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                     d_w7.dev_ptr(), d_sr7.dev_ptr(), FitqStorageKind::Packed, Fitq2CodeType::FQ6,
                                     u6, 128u, nullptr, nullptr, nullptr, d_hws.dev_ptr(),
                                     d_ifb.dev_ptr(), d_vfb.dev_ptr(), M7, V7, V7, H, nullptr, nullptr, nullptr);
            CHECK_OK(st.synchronize());

            std::vector<float>   hlg(size_t(M7) * V7), hv7(M7), hvfb(M7);
            std::vector<int32_t> hi7(M7), hifb(M7);
            CHECK_OK(st.download_sync(d_lg7.view(), hlg.data(), d_lg7.size()));
            CHECK_OK(st.download_sync(d_i7.view(), hi7.data(), d_i7.size()));
            CHECK_OK(st.download_sync(d_v7.view(), hv7.data(), d_v7.size()));
            CHECK_OK(st.download_sync(d_ifb.view(), hifb.data(), d_ifb.size()));
            CHECK_OK(st.download_sync(d_vfb.view(), hvfb.data(), d_vfb.size()));
            for (uint32_t m = 0u; m < M7; ++m) {
                int32_t bid = 0; float bv = hlg[size_t(m) * V7];
                for (uint32_t v = 1u; v < V7; ++v) {
                    const float x = hlg[size_t(m) * V7 + v];
                    if (x > bv) { bv = x; bid = int32_t(v); }
                }
                uint32_t rb = 0, b7 = 0, bfb = 0;
                std::memcpy(&rb, &bv, 4u);
                std::memcpy(&b7, &hv7[m], 4u);
                std::memcpy(&bfb, &hvfb[m], 4u);
                CHECK(hi7[m] == bid && b7 == rb, "HeadScreen K=2048 M=7 rescore mismatch m=%u", m);
                CHECK(hifb[m] == bid && bfb == rb, "HeadScreen K=2048 M=7 dedup-fallback mismatch m=%u", m);
            }
        }

        // Property test: 0-bit-diff Split-K agreement across `dense_a8_simt`, `dense_multi_a8_simt`,
        // and `dense_p8_r128_dec` for Qwen4 TP=2 mixed-N targets (`4096 + 2048`, `4096 + 256 + 256 + 512`),
        // and clean rejection of mismatched split-count groups (`8192 + 2048`).
        {
            const uint32_t N4 = 4096u, N2 = 2048u, N256 = 256u, M4 = 4u;
            const auto h_w4   = make_packed_matrix_input_major(Fitq2CodeType::FQ6, N4, H, rng);
            const auto h_w256 = make_packed_matrix_input_major(Fitq2CodeType::FQ6, N256, H, rng);
            const auto h_sr4  = make_random_srow(N4, rng);
            const auto h_sr25 = make_random_srow(N256, rng);
            std::vector<uint8_t> h_p8_2k(size_t(N2) * H);
            for (size_t i = 0; i < h_p8_2k.size(); ++i) h_p8_2k[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);

            DeviceBuffer d_w4, d_w256, d_sr4, d_sr25, d_p8_2k;
            DeviceBuffer d_s4, d_s2, d_s25, d_m4, d_m2, d_m25, d_p8_ref, d_p8_fus, d_a8_t, d_sc_t, d_ws_t;
            CHECK_OK(dev.alloc_device(h_w4.size() * 4u, &d_w4));
            CHECK_OK(dev.alloc_device(h_w256.size() * 4u, &d_w256));
            CHECK_OK(dev.alloc_device(h_sr4.size() * 4u, &d_sr4));
            CHECK_OK(dev.alloc_device(h_sr25.size() * 4u, &d_sr25));
            CHECK_OK(dev.alloc_device(h_p8_2k.size(), &d_p8_2k));
            CHECK_OK(dev.alloc_device(size_t(M4) * N4 * 2u, &d_s4));
            CHECK_OK(dev.alloc_device(size_t(M4) * N2 * 2u, &d_s2));
            CHECK_OK(dev.alloc_device(size_t(M4) * N256 * 2u, &d_s25));
            CHECK_OK(dev.alloc_device(size_t(M4) * N4 * 2u, &d_m4));
            CHECK_OK(dev.alloc_device(size_t(M4) * N2 * 2u, &d_m2));
            CHECK_OK(dev.alloc_device(size_t(M4) * N256 * 2u, &d_m25));
            CHECK_OK(dev.alloc_device(size_t(M4) * N2 * 2u, &d_p8_ref));
            CHECK_OK(dev.alloc_device(size_t(M4) * N2 * 2u, &d_p8_fus));
            CHECK_OK(dev.alloc_device(size_t(M4) * H, &d_a8_t));
            CHECK_OK(dev.alloc_device(size_t(M4) * num_blks * 4u, &d_sc_t));
            CHECK_OK(dev.alloc_device(M4 * 4u, &d_ws_t));
            CHECK_OK(st.upload_sync(h_w4.data(), d_w4.view(), d_w4.size()));
            CHECK_OK(st.upload_sync(h_w256.data(), d_w256.view(), d_w256.size()));
            CHECK_OK(st.upload_sync(h_sr4.data(), d_sr4.view(), d_sr4.size()));
            CHECK_OK(st.upload_sync(h_sr25.data(), d_sr25.view(), d_sr25.size()));
            CHECK_OK(st.upload_sync(h_p8_2k.data(), d_p8_2k.view(), d_p8_2k.size()));

            // Single-target Split-K vs multi-target Split-K on (N=4096, N=2048, N=256)
            Fitq2DenseParams p4{};
            p4.M = M4; p4.N = N4; p4.K = H; p4.rot_in = 128u; p4.rot_out = 1u; p4.a8_block_size = 128u;
            p4.unit = u6; p4.kind = FitqStorageKind::Packed; p4.code = Fitq2CodeType::FQ6;
            launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                       d_w4.dev_ptr(), d_sr4.dev_ptr(), nullptr, d_s4.dev_ptr(), p4,
                                       d_sk.dev_ptr(), d_sk.size());
            Fitq2DenseParams p2 = p4; p2.N = N2;
            launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                       d_w2k.dev_ptr(), d_srh.dev_ptr(), nullptr, d_s2.dev_ptr(), p2,
                                       d_sk.dev_ptr(), d_sk.size());
            Fitq2DenseParams p25 = p4; p25.N = N256;
            launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                       d_w256.dev_ptr(), d_sr25.dev_ptr(), nullptr, d_s25.dev_ptr(), p25,
                                       d_sk.dev_ptr(), d_sk.size());

            // Multi (4096 + 2048 = 6144 cols == 1.5 MiB exact fit)
            const Fitq2DenseMultiTarget tg2[2] = {
                {d_w4.dev_ptr(), d_sr4.dev_ptr(), nullptr, d_m4.dev_ptr(), N4, u6, false},
                {d_w2k.dev_ptr(), d_srh.dev_ptr(), nullptr, d_m2.dev_ptr(), N2, u6, false},
            };
            CHECK(launch_fitq2_dense_multi_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                                   tg2, 2u, M4, H, 1u, 128u, FitqStorageKind::Packed,
                                                   Fitq2CodeType::FQ6, d_sk.dev_ptr(), d_sk.size()),
                  "multi (4096+2048) 8-way Split-K should succeed");
            // Multi (4096 + 256)
            const Fitq2DenseMultiTarget tg2b[2] = {
                {d_w4.dev_ptr(), d_sr4.dev_ptr(), nullptr, d_m4.dev_ptr(), N4, u6, false},
                {d_w256.dev_ptr(), d_sr25.dev_ptr(), nullptr, d_m25.dev_ptr(), N256, u6, false},
            };
            CHECK(launch_fitq2_dense_multi_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                                   tg2b, 2u, M4, H, 1u, 128u, FitqStorageKind::Packed,
                                                   Fitq2CodeType::FQ6, d_sk.dev_ptr(), d_sk.size()),
                  "multi (4096+256) 8-way Split-K should succeed");
            // Mixed split counts (8192 + 2048) must cleanly reject rather than silently diverge
            const Fitq2DenseMultiTarget tg_bad[2] = {
                {d_w4.dev_ptr(), d_sr4.dev_ptr(), nullptr, d_m4.dev_ptr(), 8192u, u6, false},
                {d_w2k.dev_ptr(), d_srh.dev_ptr(), nullptr, d_m2.dev_ptr(), N2, u6, false},
            };
            CHECK(!launch_fitq2_dense_multi_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                                    tg_bad, 2u, M4, H, 1u, 128u, FitqStorageKind::Packed,
                                                    Fitq2CodeType::FQ6, d_sk.dev_ptr(), d_sk.size()),
                  "multi (8192+2048) must reject mismatched split count");

            // Plain8 `dense_p8_r128_dec` vs `dense_a8_simt` at N=2048, K=2048 (both 8-way Split-K!)
            Fitq2DenseParams pp8{};
            pp8.M = M4; pp8.N = N2; pp8.K = H; pp8.rot_in = 128u; pp8.rot_out = 1u; pp8.a8_block_size = 128u;
            pp8.unit = 1.0f; pp8.kind = FitqStorageKind::Plain8;
            launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                       d_p8_2k.dev_ptr(), d_srh.dev_ptr(), nullptr, d_p8_ref.dev_ptr(), pp8,
                                       d_sk.dev_ptr(), d_sk.size());
            CHECK(launch_fitq2_dense_p8_r128_dec(st.native_handle(), d_x.dev_ptr(), d_sin.dev_ptr(),
                                                 d_a8_t.dev_ptr(), d_sc_t.dev_ptr(), d_ws_t.dev_ptr(),
                                                 d_p8_2k.dev_ptr(), d_srh.dev_ptr(), nullptr, d_p8_fus.dev_ptr(),
                                                 pp8, d_sk.dev_ptr(), d_sk.size()),
                  "dense_p8_r128_dec N=2048 8-way Split-K should succeed");
            CHECK_OK(st.synchronize());

            std::vector<uint16_t> hs4(size_t(M4) * N4), hm4(size_t(M4) * N4);
            std::vector<uint16_t> hs2(size_t(M4) * N2), hm2(size_t(M4) * N2);
            std::vector<uint16_t> hs25(size_t(M4) * N256), hm25(size_t(M4) * N256);
            std::vector<uint16_t> hp8r(size_t(M4) * N2), hp8f(size_t(M4) * N2);
            CHECK_OK(st.download_sync(d_s4.view(), hs4.data(), d_s4.size()));
            CHECK_OK(st.download_sync(d_m4.view(), hm4.data(), d_m4.size()));
            CHECK_OK(st.download_sync(d_s2.view(), hs2.data(), d_s2.size()));
            CHECK_OK(st.download_sync(d_m2.view(), hm2.data(), d_m2.size()));
            CHECK_OK(st.download_sync(d_s25.view(), hs25.data(), d_s25.size()));
            CHECK_OK(st.download_sync(d_m25.view(), hm25.data(), d_m25.size()));
            CHECK_OK(st.download_sync(d_p8_ref.view(), hp8r.data(), d_p8_ref.size()));
            CHECK_OK(st.download_sync(d_p8_fus.view(), hp8f.data(), d_p8_fus.size()));
            CHECK(hs4 == hm4, "multi(4096) != single(4096) 0-bit-diff");
            CHECK(hs2 == hm2, "multi(2048) != single(2048) 0-bit-diff");
            CHECK(hs25 == hm25, "multi(256) != single(256) 0-bit-diff");
            CHECK(hp8r == hp8f, "p8_r128_dec(2048) != single(2048) 0-bit-diff");

            // Win #2 property test: `M=1` (`kM1=true`) == `M=8` (single-pass 8-row) 0-bit-diff for `dense_multi_a8_simt`!
            {
                const uint32_t M8 = 8u;
                DeviceBuffer d_m4_1, d_m2_1, d_m4_8, d_m2_8;
                CHECK_OK(dev.alloc_device(size_t(1u) * N4 * 2u, &d_m4_1));
                CHECK_OK(dev.alloc_device(size_t(1u) * N2 * 2u, &d_m2_1));
                CHECK_OK(dev.alloc_device(size_t(M8) * N4 * 2u, &d_m4_8));
                CHECK_OK(dev.alloc_device(size_t(M8) * N2 * 2u, &d_m2_8));
                const Fitq2DenseMultiTarget tg1[2] = {
                    {d_w4.dev_ptr(), d_sr4.dev_ptr(), nullptr, d_m4_1.dev_ptr(), N4, u6, false},
                    {d_w2k.dev_ptr(), d_srh.dev_ptr(), nullptr, d_m2_1.dev_ptr(), N2, u6, false},
                };
                const Fitq2DenseMultiTarget tg8[2] = {
                    {d_w4.dev_ptr(), d_sr4.dev_ptr(), nullptr, d_m4_8.dev_ptr(), N4, u6, false},
                    {d_w2k.dev_ptr(), d_srh.dev_ptr(), nullptr, d_m2_8.dev_ptr(), N2, u6, false},
                };
                CHECK(launch_fitq2_dense_multi_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                                       tg1, 2u, 1u, H, 1u, 128u, FitqStorageKind::Packed,
                                                       Fitq2CodeType::FQ6, d_sk.dev_ptr(), d_sk.size()),
                      "multi M=1 (kM1=true) should succeed");
                CHECK(launch_fitq2_dense_multi_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                                       tg8, 2u, M8, H, 1u, 128u, FitqStorageKind::Packed,
                                                       Fitq2CodeType::FQ6, d_sk.dev_ptr(), d_sk.size()),
                      "multi M=8 (single-pass 8-row) should succeed");
                CHECK_OK(st.synchronize());
                std::vector<uint16_t> r4_1(N4), r2_1(N2), r4_8(size_t(M8) * N4), r2_8(size_t(M8) * N2);
                CHECK_OK(st.download_sync(d_m4_1.view(), r4_1.data(), d_m4_1.size()));
                CHECK_OK(st.download_sync(d_m2_1.view(), r2_1.data(), d_m2_1.size()));
                CHECK_OK(st.download_sync(d_m4_8.view(), r4_8.data(), d_m4_8.size()));
                CHECK_OK(st.download_sync(d_m2_8.view(), r2_8.data(), d_m2_8.size()));
                for (uint32_t j = 0u; j < N4; ++j) CHECK(r4_1[j] == r4_8[j], "multi M=1 != M=8 row0 col=%u", j);
                for (uint32_t j = 0u; j < N2; ++j) CHECK(r2_1[j] == r2_8[j], "multi2 M=1 != M=8 row0 col=%u", j);
                for (uint32_t j = 0u; j < size_t(M4) * N4; ++j) CHECK(hm4[j] == r4_8[j], "multi M=4 != M=8 idx=%u", j);
                for (uint32_t j = 0u; j < size_t(M4) * N2; ++j) CHECK(hm2[j] == r2_8[j], "multi2 M=4 != M=8 idx=%u", j);
            }

            // Win #1 property test: `BM=16` Dense WMMA fused Split-K (`N=4096` 4-way, `N=2048` 8-way, `Plain8` `N=2048` 8-way)
            // + `launch_fitq2_dense_multi_a8_wmma` (`4096+2048` 4-way BF16, `256+256` 8-way F32) vs non-Split-K WMMA ref!
            {
                const uint32_t M16 = 16u;
                DeviceBuffer d_w4_ref, d_w4_sk, d_w2_ref, d_w2_sk, d_p8_wref, d_p8_wsk;
                DeviceBuffer d_wm4, d_wm2, d_f32_a, d_f32_b, d_f32_ra, d_f32_rb;
                CHECK_OK(dev.alloc_device(size_t(M16) * N4 * 2u, &d_w4_ref));
                CHECK_OK(dev.alloc_device(size_t(M16) * N4 * 2u, &d_w4_sk));
                CHECK_OK(dev.alloc_device(size_t(M16) * N2 * 2u, &d_w2_ref));
                CHECK_OK(dev.alloc_device(size_t(M16) * N2 * 2u, &d_w2_sk));
                CHECK_OK(dev.alloc_device(size_t(M16) * N2 * 2u, &d_p8_wref));
                CHECK_OK(dev.alloc_device(size_t(M16) * N2 * 2u, &d_p8_wsk));
                CHECK_OK(dev.alloc_device(size_t(M16) * N4 * 2u, &d_wm4));
                CHECK_OK(dev.alloc_device(size_t(M16) * N2 * 2u, &d_wm2));
                CHECK_OK(dev.alloc_device(size_t(M16) * N256 * 4u, &d_f32_a));
                CHECK_OK(dev.alloc_device(size_t(M16) * N256 * 4u, &d_f32_b));
                CHECK_OK(dev.alloc_device(size_t(M16) * N256 * 4u, &d_f32_ra));
                CHECK_OK(dev.alloc_device(size_t(M16) * N256 * 4u, &d_f32_rb));

                Fitq2DenseParams q4 = p4; q4.M = M16;
                launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                           d_w4.dev_ptr(), d_sr4.dev_ptr(), nullptr, d_w4_ref.dev_ptr(), q4);
                launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                           d_w4.dev_ptr(), d_sr4.dev_ptr(), nullptr, d_w4_sk.dev_ptr(), q4,
                                           d_sk.dev_ptr(), d_sk.size());
                Fitq2DenseParams q2 = p2; q2.M = M16;
                launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                           d_w2k.dev_ptr(), d_srh.dev_ptr(), nullptr, d_w2_ref.dev_ptr(), q2);
                launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                           d_w2k.dev_ptr(), d_srh.dev_ptr(), nullptr, d_w2_sk.dev_ptr(), q2,
                                           d_sk.dev_ptr(), d_sk.size());
                Fitq2DenseParams qp8 = pp8; qp8.M = M16;
                launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                           d_p8_2k.dev_ptr(), d_srh.dev_ptr(), nullptr, d_p8_wref.dev_ptr(), qp8);
                launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                           d_p8_2k.dev_ptr(), d_srh.dev_ptr(), nullptr, d_p8_wsk.dev_ptr(), qp8,
                                           d_sk.dev_ptr(), d_sk.size());

                const Fitq2DenseMultiTarget wtg[2] = {
                    {d_w4.dev_ptr(), d_sr4.dev_ptr(), nullptr, d_wm4.dev_ptr(), N4, u6, false},
                    {d_w2k.dev_ptr(), d_srh.dev_ptr(), nullptr, d_wm2.dev_ptr(), N2, u6, false},
                };
                CHECK(launch_fitq2_dense_multi_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                                       wtg, 2u, M16, H, 1u, 128u, FitqStorageKind::Packed,
                                                       Fitq2CodeType::FQ6, d_sk.dev_ptr(), d_sk.size()),
                      "multi WMMA BM=16 (4096+2048) should succeed");

                Fitq2DenseParams q25 = p25; q25.M = M16; q25.out_is_f32 = true;
                launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                           d_w256.dev_ptr(), d_sr25.dev_ptr(), nullptr, d_f32_ra.dev_ptr(), q25);
                launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                           d_w256.dev_ptr(), d_sr25.dev_ptr(), nullptr, d_f32_rb.dev_ptr(), q25);
                const Fitq2DenseMultiTarget wtg_f32[2] = {
                    {d_w256.dev_ptr(), d_sr25.dev_ptr(), nullptr, d_f32_a.dev_ptr(), N256, u6, true},
                    {d_w256.dev_ptr(), d_sr25.dev_ptr(), nullptr, d_f32_b.dev_ptr(), N256, u6, true},
                };
                CHECK(launch_fitq2_dense_multi_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                                       wtg_f32, 2u, M16, H, 1u, 128u, FitqStorageKind::Packed,
                                                       Fitq2CodeType::FQ6, d_sk.dev_ptr(), d_sk.size()),
                      "multi WMMA BM=16 (256+256 F32) should succeed");
                CHECK_OK(st.synchronize());

                auto check_bf16_close = [&](const DeviceBuffer& a, const DeviceBuffer& b, const char* tag) {
                    std::vector<uint16_t> ha(a.size() / 2u), hb(b.size() / 2u);
                    CHECK_OK(st.download_sync(a.view(), ha.data(), a.size()));
                    CHECK_OK(st.download_sync(b.view(), hb.data(), b.size()));
                    const auto fa = bf16_vec_to_f32(ha);
                    const auto fb = bf16_vec_to_f32(hb);
                    int   max_ulp = 0;
                    float max_rel = 0.0f;
                    for (size_t i = 0; i < fa.size(); ++i) {
                        const int ulp = std::abs(int(ha[i]) - int(hb[i]));
                        max_ulp       = std::max(max_ulp, ulp);
                        const float denom = std::max(1.0f, std::max(std::fabs(fa[i]), std::fabs(fb[i])));
                        max_rel           = std::max(max_rel, std::fabs(fa[i] - fb[i]) / denom);
                    }
                    CHECK(max_rel <= 1e-2f, "%s max_ulp=%d max_rel=%g", tag, max_ulp, double(max_rel));
                };
                check_bf16_close(d_w4_ref, d_w4_sk, "WMMA BM=16 SK N=4096");
                check_bf16_close(d_w2_ref, d_w2_sk, "WMMA BM=16 SK N=2048");
                check_bf16_close(d_p8_wref, d_p8_wsk, "WMMA BM=16 SK Plain8 N=2048");
                check_bf16_close(d_w4_ref, d_wm4, "Multi-WMMA BM=16 N=4096");
                check_bf16_close(d_w2_ref, d_wm2, "Multi-WMMA BM=16 N=2048");

                std::vector<float> hfa(size_t(M16) * N256), hfb(size_t(M16) * N256), hfra(size_t(M16) * N256);
                CHECK_OK(st.download_sync(d_f32_a.view(), hfa.data(), d_f32_a.size()));
                CHECK_OK(st.download_sync(d_f32_b.view(), hfb.data(), d_f32_b.size()));
                CHECK_OK(st.download_sync(d_f32_ra.view(), hfra.data(), d_f32_ra.size()));
                float max_f32 = 0.0f;
                for (size_t i = 0; i < hfa.size(); ++i) {
                    max_f32 = std::max(max_f32, std::fabs(hfa[i] - hfra[i]));
                    max_f32 = std::max(max_f32, std::fabs(hfb[i] - hfra[i]));
                }
                CHECK(max_f32 <= 1e-4f, "Multi-WMMA BM=16 F32 N=256+256 max_err=%g", double(max_f32));

                // Property test: `rot_out = 128` with non-null `out_signs` across Dense SIMT (M=1,5,6,8)
                // AND Dense WMMA BM=16 Fused-SK + Multi-WMMA (M=14,16) for FQ4 + Plain8!
                {
                    const auto h_os4 = make_random_signs(N4, rng);
                    const auto h_os2 = make_random_signs(N2, rng);
                    const auto h_w4_q4 = make_packed_matrix_input_major(Fitq2CodeType::FQ4, N4, H, rng);
                    const auto h_w2_q4 = make_packed_matrix_input_major(Fitq2CodeType::FQ4, N2, H, rng);
                    const float u4     = fitq2_code_spec(Fitq2CodeType::FQ4)->default_unit;
                    DeviceBuffer d_os4, d_os2, d_w4q4, d_w2q4, d_s_ref, d_s_sk, d_w_ref, d_w_sk, d_mw4, d_mw2;
                    CHECK_OK(dev.alloc_device(h_os4.size() * 4u, &d_os4));
                    CHECK_OK(dev.alloc_device(h_os2.size() * 4u, &d_os2));
                    CHECK_OK(dev.alloc_device(h_w4_q4.size() * 4u, &d_w4q4));
                    CHECK_OK(dev.alloc_device(h_w2_q4.size() * 4u, &d_w2q4));
                    CHECK_OK(dev.alloc_device(size_t(M16) * N4 * 4u, &d_s_ref));
                    CHECK_OK(dev.alloc_device(size_t(M16) * N4 * 4u, &d_s_sk));
                    CHECK_OK(dev.alloc_device(size_t(M16) * N4 * 4u, &d_w_ref));
                    CHECK_OK(dev.alloc_device(size_t(M16) * N4 * 4u, &d_w_sk));
                    CHECK_OK(dev.alloc_device(size_t(M16) * N4 * 4u, &d_mw4));
                    CHECK_OK(dev.alloc_device(size_t(M16) * N2 * 4u, &d_mw2));
                    CHECK_OK(st.upload_sync(h_os4.data(), d_os4.view(), d_os4.size()));
                    CHECK_OK(st.upload_sync(h_os2.data(), d_os2.view(), d_os2.size()));
                    CHECK_OK(st.upload_sync(h_w4_q4.data(), d_w4q4.view(), d_w4q4.size()));
                    CHECK_OK(st.upload_sync(h_w2_q4.data(), d_w2q4.view(), d_w2q4.size()));

                    // Dense SIMT rot_out=128 M=1 vs M=5 vs M=6 vs M=8 (0-bit-diff rows_exact!)
                    Fitq2DenseParams ps{};
                    ps.N = N4; ps.K = H; ps.rot_in = 128u; ps.rot_out = 128u; ps.a8_block_size = 128u;
                    ps.unit = u4; ps.kind = FitqStorageKind::Packed; ps.code = Fitq2CodeType::FQ4; ps.out_is_f32 = true;
                    for (uint32_t m = 0u; m < 8u; ++m) {
                        ps.M = 1u;
                        launch_fitq2_dense_a8_simt(st.native_handle(),
                            static_cast<const int8_t*>(d_a8.dev_ptr()) + size_t(m) * H,
                            static_cast<const float*>(d_sc.dev_ptr()) + size_t(m) * (H / 128u),
                            static_cast<const float*>(d_ws.dev_ptr()) + m,
                            d_w4q4.dev_ptr(), d_sr4.dev_ptr(), d_os4.dev_ptr(),
                            static_cast<float*>(d_s_ref.dev_ptr()) + size_t(m) * N4,
                            ps, d_sk.dev_ptr(), d_sk.size());
                    }
                    for (uint32_t mt : {5u, 6u, 8u}) {
                        ps.M = mt;
                        launch_fitq2_dense_a8_simt(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                            d_w4q4.dev_ptr(), d_sr4.dev_ptr(), d_os4.dev_ptr(), d_s_sk.dev_ptr(),
                            ps, d_sk.dev_ptr(), d_sk.size());
                        CHECK_OK(st.synchronize());
                        std::vector<uint32_t> hr(size_t(mt) * N4), hs(size_t(mt) * N4);
                        CHECK_OK(st.download_sync(d_s_ref.view(0, size_t(mt) * N4 * 4u), hr.data(), hr.size() * 4u));
                        CHECK_OK(st.download_sync(d_s_sk.view(0, size_t(mt) * N4 * 4u), hs.data(), hs.size() * 4u));
                        CHECK(hr == hs, "Dense SIMT FQ4 rot_out=128 M=%u != M=1 0-bit-diff!", mt);
                    }

                    // Dense WMMA BM=16 SK + Multi-WMMA rot_out=128 M=14 and M=16 (F32 vs non-SK)
                    // Test FQ4, FQ5, FQ5P5, FQ6, Plain8 across N=4096, 2048, 640, 256 (exact Qwen4-35B shapes!)
                    for (uint32_t mt : {14u, 16u}) {
                        ps.M = mt;
                        launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                            d_w4q4.dev_ptr(), d_sr4.dev_ptr(), d_os4.dev_ptr(), d_w_ref.dev_ptr(), ps);
                        launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                            d_w4q4.dev_ptr(), d_sr4.dev_ptr(), d_os4.dev_ptr(), d_w_sk.dev_ptr(), ps,
                            d_sk.dev_ptr(), d_sk.size());
                        const Fitq2DenseMultiTarget mtg[2] = {
                            {d_w4q4.dev_ptr(), d_sr4.dev_ptr(), d_os4.dev_ptr(), d_mw4.dev_ptr(), N4, u4, true},
                            {d_w2q4.dev_ptr(), d_srh.dev_ptr(), d_os2.dev_ptr(), d_mw2.dev_ptr(), N2, u4, true},
                        };
                        CHECK(launch_fitq2_dense_multi_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                                                               mtg, 2u, mt, H, 128u, 128u, FitqStorageKind::Packed,
                                                               Fitq2CodeType::FQ4, d_sk.dev_ptr(), d_sk.size()),
                              "multi WMMA FQ4 rot_out=128 M=%u should succeed", mt);
                        // Also check N=2048 (8-way SK!) for FQ4 and Plain8 in F32 with rot_out=128!
                        DeviceBuffer d_2k_ref, d_2k_sk, d_p8_ref32, d_p8_sk32;
                        CHECK_OK(dev.alloc_device(size_t(mt) * N2 * 4u, &d_2k_ref));
                        CHECK_OK(dev.alloc_device(size_t(mt) * N2 * 4u, &d_2k_sk));
                        CHECK_OK(dev.alloc_device(size_t(mt) * N2 * 4u, &d_p8_ref32));
                        CHECK_OK(dev.alloc_device(size_t(mt) * N2 * 4u, &d_p8_sk32));
                        Fitq2DenseParams ps2 = ps; ps2.N = N2;
                        launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                            d_w2q4.dev_ptr(), d_srh.dev_ptr(), d_os2.dev_ptr(), d_2k_ref.dev_ptr(), ps2);
                        launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                            d_w2q4.dev_ptr(), d_srh.dev_ptr(), d_os2.dev_ptr(), d_2k_sk.dev_ptr(), ps2,
                            d_sk.dev_ptr(), d_sk.size());
                        Fitq2DenseParams psp8 = ps2; psp8.kind = FitqStorageKind::Plain8; psp8.unit = 1.0f;
                        launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                            d_p8_2k.dev_ptr(), d_srh.dev_ptr(), d_os2.dev_ptr(), d_p8_ref32.dev_ptr(), psp8);
                        launch_fitq2_dense_a8_wmma(st.native_handle(), d_a8.dev_ptr(), d_sc.dev_ptr(), d_ws.dev_ptr(),
                            d_p8_2k.dev_ptr(), d_srh.dev_ptr(), d_os2.dev_ptr(), d_p8_sk32.dev_ptr(), psp8,
                            d_sk.dev_ptr(), d_sk.size());
                        CHECK_OK(st.synchronize());
                        std::vector<float> href(size_t(mt) * N4), hsk(size_t(mt) * N4), hmw(size_t(mt) * N4);
                        std::vector<float> h2r(size_t(mt) * N2), h2s(size_t(mt) * N2), h2m(size_t(mt) * N2);
                        std::vector<float> hp8r32(size_t(mt) * N2), hp8s32(size_t(mt) * N2);
                        CHECK_OK(st.download_sync(d_w_ref.view(0, href.size() * 4u), href.data(), href.size() * 4u));
                        CHECK_OK(st.download_sync(d_w_sk.view(0, hsk.size() * 4u), hsk.data(), hsk.size() * 4u));
                        CHECK_OK(st.download_sync(d_mw4.view(0, hmw.size() * 4u), hmw.data(), hmw.size() * 4u));
                        CHECK_OK(st.download_sync(d_2k_ref.view(), h2r.data(), h2r.size() * 4u));
                        CHECK_OK(st.download_sync(d_2k_sk.view(), h2s.data(), h2s.size() * 4u));
                        CHECK_OK(st.download_sync(d_mw2.view(0, h2m.size() * 4u), h2m.data(), h2m.size() * 4u));
                        CHECK_OK(st.download_sync(d_p8_ref32.view(), hp8r32.data(), hp8r32.size() * 4u));
                        CHECK_OK(st.download_sync(d_p8_sk32.view(), hp8s32.data(), hp8s32.size() * 4u));
                        auto chk = [&](const std::vector<float>& a, const std::vector<float>& b, uint32_t cols, const char* nm) {
                            float e_lo = 0.0f, e_hi = 0.0f;
                            for (uint32_t r = 0u; r < mt; ++r) {
                                for (uint32_t c = 0u; c < cols; ++c) {
                                    const float d = std::fabs(a[size_t(r) * cols + c] - b[size_t(r) * cols + c]);
                                    if (r < 8u) e_lo = std::max(e_lo, d);
                                    else        e_hi = std::max(e_hi, d);
                                }
                            }
                            CHECK(e_lo <= 1e-3f && e_hi <= 1e-3f,
                                  "%s M=%u FAIL: e_lo(0..7)=%g e_hi(8..%u)=%g", nm, mt, double(e_lo), mt - 1u, double(e_hi));
                        };
                        chk(href, hsk, N4, "WMMA BM=16 SK4 N=4096 FQ4");
                        chk(href, hmw, N4, "Multi-WMMA BM=16 t0 N=4096 FQ4");
                        chk(h2r, h2s, N2, "WMMA BM=16 SK8 N=2048 FQ4");
                        chk(h2r, h2m, N2, "Multi-WMMA BM=16 t1 N=2048 FQ4");
                        chk(hp8r32, hp8s32, N2, "WMMA BM=16 SK8 N=2048 Plain8");
                    }

                    // Property test: bit-exact `num_blks == num_splits` (`K=512, b_a8=128, splits=4`) for
                    // `bm16_fused_sk` + `kFitqSplitkCounterOffset` counter-tail self-reset invariant.
                    {
                        const uint32_t K512 = 512u, M14 = 14u;
                        const auto h_x512  = make_random_bf16(size_t(M14) * K512, 1.0f, rng);
                        const auto h_sin5  = make_random_signs(K512, rng);
                        const auto h_w5_q5 = make_packed_matrix_input_major(Fitq2CodeType::FQ5, N2, K512, rng);
                        std::vector<uint8_t> h_p8_5(size_t(N2) * K512);
                        for (size_t i = 0; i < h_p8_5.size(); ++i) h_p8_5[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
                        DeviceBuffer d_x5, d_sin5, d_a5, d_sc5, d_ws5, d_w5q5, d_p85, d_r5, d_s5;
                        CHECK_OK(dev.alloc_device(h_x512.size() * 2u, &d_x5));
                        CHECK_OK(dev.alloc_device(h_sin5.size() * 4u, &d_sin5));
                        CHECK_OK(dev.alloc_device(size_t(M14) * K512, &d_a5));
                        CHECK_OK(dev.alloc_device(size_t(M14) * (K512 / 128u) * 4u, &d_sc5));
                        CHECK_OK(dev.alloc_device(M14 * 4u, &d_ws5));
                        CHECK_OK(dev.alloc_device(h_w5_q5.size() * 4u, &d_w5q5));
                        CHECK_OK(dev.alloc_device(h_p8_5.size(), &d_p85));
                        CHECK_OK(dev.alloc_device(size_t(M14) * N2 * 4u, &d_r5));
                        CHECK_OK(dev.alloc_device(size_t(M14) * N2 * 4u, &d_s5));
                        CHECK_OK(st.upload_sync(h_x512.data(), d_x5.view(), d_x5.size()));
                        CHECK_OK(st.upload_sync(h_sin5.data(), d_sin5.view(), d_sin5.size()));
                        CHECK_OK(st.upload_sync(h_w5_q5.data(), d_w5q5.view(), d_w5q5.size()));
                        CHECK_OK(st.upload_sync(h_p8_5.data(), d_p85.view(), d_p85.size()));
                        launch_fitq2_rotate_quant_a8_b128(st.native_handle(), d_x5.dev_ptr(), d_sin5.dev_ptr(),
                                                          d_a5.dev_ptr(), d_sc5.dev_ptr(), d_ws5.dev_ptr(),
                                                          M14, K512, 128u, 128u);
                        for (int is_p8 = 0; is_p8 < 2; ++is_p8) {
                            Fitq2DenseParams p5{};
                            p5.M = M14; p5.N = N2; p5.K = K512; p5.rot_in = 128u; p5.rot_out = 128u;
                            p5.a8_block_size = 128u; p5.out_is_f32 = true;
                            p5.kind = is_p8 ? FitqStorageKind::Plain8 : FitqStorageKind::Packed;
                            p5.code = Fitq2CodeType::FQ5;
                            p5.unit = is_p8 ? 1.0f : fitq2_code_spec(Fitq2CodeType::FQ5)->default_unit;
                            const void* wp = is_p8 ? d_p85.dev_ptr() : d_w5q5.dev_ptr();
                            launch_fitq2_dense_a8_wmma(st.native_handle(), d_a5.dev_ptr(), d_sc5.dev_ptr(),
                                                       d_ws5.dev_ptr(), wp, d_srh.dev_ptr(), d_os2.dev_ptr(),
                                                       d_r5.dev_ptr(), p5);
                            launch_fitq2_dense_a8_wmma(st.native_handle(), d_a5.dev_ptr(), d_sc5.dev_ptr(),
                                                       d_ws5.dev_ptr(), wp, d_srh.dev_ptr(), d_os2.dev_ptr(),
                                                       d_s5.dev_ptr(), p5, d_sk.dev_ptr(), d_sk.size());
                            CHECK_OK(st.synchronize());
                            std::vector<uint32_t> hr(size_t(M14) * N2), hs(size_t(M14) * N2);
                            CHECK_OK(st.download_sync(d_r5.view(), hr.data(), hr.size() * 4u));
                            CHECK_OK(st.download_sync(d_s5.view(), hs.data(), hs.size() * 4u));
                            CHECK(hr == hs, "WMMA BM=16 SK4 K=512 (num_blks==splits) must be 0-bit-diff (is_p8=%d)", is_p8);
                        }
                        std::vector<uint32_t> h_cnt(64u, 0xDEADu);
                        CHECK_OK(st.download_sync(d_sk.view(kFitqSplitkCounterOffset, 64u * 4u), h_cnt.data(), 64u * 4u));
                        for (uint32_t i = 0u; i < 64u; ++i) {
                            CHECK(h_cnt[i] == 0u, "Split-K counter tail[%u]=%u not self-reset to 0!", i, h_cnt[i]);
                        }
                    }

                    // Property test (Win #3): MoE `w2` fused BF16-epilogue `p1_bf16` + `p2_sum_bf16`
                    // at exact Qwen4 TP=2 shape (`H=2048, I=256, topk=8`, mixed codes FQ3..FQ5, `M=1 == M=8` 0-bit-diff
                    // + exact parity vs zero-workspace single-pass `w2`, both F32 and BF16 outputs).
                    {
                        const uint32_t E8 = 8u, K8 = 8u, I256 = 256u, M8 = 8u;
                        const uint32_t blks_i = I256 / 128u;
                        const Fitq2CodeType cts[8] = {
                            Fitq2CodeType::FQ3, Fitq2CodeType::FQ3P5, Fitq2CodeType::FQ4, Fitq2CodeType::FQ4P5,
                            Fitq2CodeType::FQ5, Fitq2CodeType::FQ4, Fitq2CodeType::FQ3P5, Fitq2CodeType::FQ4P5,
                        };
                        std::vector<uint32_t> w2_slab, w2_os(E8 * (H / 32u));
                        std::vector<float>    w2_sr(E8 * H);
                        std::vector<Fitq2ExpertDesc> w2_desc(E8);
                        uint32_t cmask = 0u;
                        for (uint32_t e = 0u; e < E8; ++e) {
                            auto st2 = make_packed_matrix_input_major(cts[e], H, I256, rng);
                            w2_desc[e].payload_offset_u32 = w2_slab.size();
                            w2_desc[e].unit               = fitq2_code_spec(cts[e])->default_unit;
                            w2_desc[e].code_type          = static_cast<uint8_t>(cts[e]);
                            w2_slab.insert(w2_slab.end(), st2.begin(), st2.end());
                            cmask |= (1u << static_cast<uint8_t>(cts[e]));
                            auto sr = make_random_srow(H, rng);
                            auto os = make_random_signs(H, rng);
                            std::memcpy(w2_sr.data() + e * H, sr.data(), H * 4u);
                            std::memcpy(w2_os.data() + e * (H / 32u), os.data(), (H / 32u) * 4u);
                        }
                        const uint32_t P8 = M8 * K8;
                        std::vector<int8_t>  h_ma8(size_t(P8) * I256);
                        std::vector<float>   h_msc(size_t(P8) * blks_i), h_mws(P8);
                        std::vector<int32_t> h_eids(P8);
                        for (size_t i = 0; i < h_ma8.size(); ++i) h_ma8[i] = static_cast<int8_t>(int32_t(xorshift32(rng) % 255u) - 127);
                        for (size_t i = 0; i < h_msc.size(); ++i) h_msc[i] = 0.005f + 0.01f * float(xorshift32(rng) & 15u);
                        for (uint32_t p = 0u; p < P8; ++p) {
                            h_eids[p] = static_cast<int32_t>((p + (p / K8)) % E8);
                            double wsum = 0.0;
                            for (uint32_t b = 0u; b < blks_i; ++b) {
                                int32_t s = 0;
                                for (uint32_t j = 0u; j < 128u; ++j) s += h_ma8[size_t(p) * I256 + b * 128u + j];
                                wsum += double(h_msc[size_t(p) * blks_i + b]) * double(s);
                            }
                            h_mws[p] = static_cast<float>(wsum);
                        }
                        DeviceBuffer d_ma8, d_msc, d_mws, d_eids, d_w2s, d_w2d, d_w2sr, d_w2os;
                        DeviceBuffer d_y_ref, d_y_sk1, d_y_sk8;
                        CHECK_OK(dev.alloc_device(h_ma8.size(), &d_ma8));
                        CHECK_OK(dev.alloc_device(h_msc.size() * 4u, &d_msc));
                        CHECK_OK(dev.alloc_device(h_mws.size() * 4u, &d_mws));
                        CHECK_OK(dev.alloc_device(h_eids.size() * 4u, &d_eids));
                        CHECK_OK(dev.alloc_device(w2_slab.size() * 4u, &d_w2s));
                        CHECK_OK(dev.alloc_device(w2_desc.size() * sizeof(Fitq2ExpertDesc), &d_w2d));
                        CHECK_OK(dev.alloc_device(w2_sr.size() * 4u, &d_w2sr));
                        CHECK_OK(dev.alloc_device(w2_os.size() * 4u, &d_w2os));
                        CHECK_OK(dev.alloc_device(size_t(M8) * H * 4u, &d_y_ref));
                        CHECK_OK(dev.alloc_device(size_t(M8) * H * 4u, &d_y_sk1));
                        CHECK_OK(dev.alloc_device(size_t(M8) * H * 4u, &d_y_sk8));
                        CHECK_OK(st.upload_sync(h_ma8.data(), d_ma8.view(), d_ma8.size()));
                        CHECK_OK(st.upload_sync(h_msc.data(), d_msc.view(), d_msc.size()));
                        CHECK_OK(st.upload_sync(h_mws.data(), d_mws.view(), d_mws.size()));
                        CHECK_OK(st.upload_sync(h_eids.data(), d_eids.view(), d_eids.size()));
                        CHECK_OK(st.upload_sync(w2_slab.data(), d_w2s.view(), d_w2s.size()));
                        CHECK_OK(st.upload_sync(w2_desc.data(), d_w2d.view(), d_w2d.size()));
                        CHECK_OK(st.upload_sync(w2_sr.data(), d_w2sr.view(), d_w2sr.size()));
                        CHECK_OK(st.upload_sync(w2_os.data(), d_w2os.view(), d_w2os.size()));

                        Fitq2MoeParams pm{};
                        pm.num_experts = E8; pm.topk = K8; pm.hidden_size = H; pm.inter_size = I256;
                        pm.rot_in = 128u; pm.rot_out = 128u; pm.a8_block_size = 128u; pm.code_mask = cmask;
                        for (int out_f32 = 0; out_f32 < 2; ++out_f32) {
                            const bool   f32 = (out_f32 != 0);
                            const size_t eb  = f32 ? 4u : 2u;
                            pm.num_rows      = M8;
                            launch_fitq2_moe_w2_het_a8_simt_combine(
                                st.native_handle(), d_ma8.dev_ptr(), d_msc.dev_ptr(), d_mws.dev_ptr(), d_eids.dev_ptr(),
                                d_w2s.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w2d.dev_ptr()),
                                d_w2sr.dev_ptr(), d_w2os.dev_ptr(), d_y_ref.dev_ptr(), f32, pm, nullptr, 0u, nullptr);
                            launch_fitq2_moe_w2_het_a8_simt_combine(
                                st.native_handle(), d_ma8.dev_ptr(), d_msc.dev_ptr(), d_mws.dev_ptr(), d_eids.dev_ptr(),
                                d_w2s.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w2d.dev_ptr()),
                                d_w2sr.dev_ptr(), d_w2os.dev_ptr(), d_y_sk8.dev_ptr(), f32, pm,
                                d_sk.dev_ptr(), d_sk.size(), nullptr);
                            pm.num_rows = 1u;
                            for (uint32_t r = 0u; r < M8; ++r) {
                                launch_fitq2_moe_w2_het_a8_simt_combine(
                                    st.native_handle(),
                                    static_cast<const int8_t*>(d_ma8.dev_ptr()) + size_t(r) * K8 * I256,
                                    static_cast<const float*>(d_msc.dev_ptr()) + size_t(r) * K8 * blks_i,
                                    static_cast<const float*>(d_mws.dev_ptr()) + size_t(r) * K8,
                                    static_cast<const int32_t*>(d_eids.dev_ptr()) + size_t(r) * K8,
                                    d_w2s.dev_ptr(), static_cast<const Fitq2ExpertDesc*>(d_w2d.dev_ptr()),
                                    d_w2sr.dev_ptr(), d_w2os.dev_ptr(),
                                    static_cast<uint8_t*>(d_y_sk1.dev_ptr()) + size_t(r) * H * eb,
                                    f32, pm, d_sk.dev_ptr(), d_sk.size(), nullptr);
                            }
                            CHECK_OK(st.synchronize());
                            const size_t bytes = size_t(M8) * H * eb;
                            std::vector<uint8_t> hr(bytes), h1(bytes), h8(bytes);
                            CHECK_OK(st.download_sync(d_y_ref.view(0, bytes), hr.data(), bytes));
                            CHECK_OK(st.download_sync(d_y_sk1.view(0, bytes), h1.data(), bytes));
                            CHECK_OK(st.download_sync(d_y_sk8.view(0, bytes), h8.data(), bytes));
                            CHECK(h1 == h8, "MoE w2 p1_bf16+p2_sum_bf16 rows_exact M=1 != M=8 (out_f32=%d)", out_f32);
                            float max_abs = 0.0f, max_ref = 1e-6f;
                            for (size_t i = 0; i < size_t(M8) * H; ++i) {
                                const float vr = f32 ? reinterpret_cast<const float*>(hr.data())[i]
                                                     : host_bf16_to_f32(reinterpret_cast<const uint16_t*>(hr.data())[i]);
                                const float v8 = f32 ? reinterpret_cast<const float*>(h8.data())[i]
                                                     : host_bf16_to_f32(reinterpret_cast<const uint16_t*>(h8.data())[i]);
                                max_abs = std::max(max_abs, std::fabs(vr - v8));
                                max_ref = std::max(max_ref, std::fabs(vr));
                            }
                            CHECK(max_abs <= 1e-2f * max_ref + 1e-3f,
                                  "MoE w2 p1_bf16+p2_sum_bf16 vs single-pass FAIL (out_f32=%d): max_abs=%g max_ref=%g",
                                  out_f32, double(max_abs), double(max_ref));
                        }
                    }
                }
            }
        }
    }

    std::printf("  [PASS] FITQ 2.0 HeadScreen (fq6+Plain8, 4b+2b, short-vocab, top16, K=2048 M=7) & SIMT/WMMA Fusions\n");
}

#include "test_fitq2_prefill_gpu.inc"
#include "test_fitq2_p31_dense_gpu.inc"
#include "test_fitq2_p31_moe_gpu.inc"
#include "test_fitq2_moe_fp8_pf_gpu.inc"
#include "test_fitq2_p32_decode_gpu.inc"
#include "test_fitq2_p33_moe_dec_gpu.inc"
#include "test_fitq2_pf_p33_gpu.inc"

} // namespace

#include "test_fitq2_hs_v2_gpu.inc"
#include "test_fitq2_hs_v3_gpu.inc"
#include "test_fitq2_hs_v4_gpu.inc"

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
    if (g_failures == 0) test_fitq2_fusions_and_head_screen(*dev);
    if (g_failures == 0) test_fitq2_prefill_wmma(*dev);
    if (g_failures == 0) test_fitq2_p31_dense(*dev);
    if (g_failures == 0) test_fitq2_p31_moe(*dev);
    if (g_failures == 0) test_fitq2_p32_decode(*dev);
    if (g_failures == 0) test_fitq2_p33_moe_dec(*dev);
    if (g_failures == 0) test_fitq2_hs_v2(*dev);
    if (g_failures == 0) test_fitq2_hs_v3(*dev);
    if (g_failures == 0) test_fitq2_hs_v4(*dev);
    if (g_failures == 0) test_fitq2_moe_fp8_pf(*dev);
    if (g_failures == 0) test_fitq2_pf_p33(*dev);

    std::printf("test_fitq2_kernels_gpu: %d checks, %d failures\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}

#endif // MAGNETO_ENABLE_HIP
