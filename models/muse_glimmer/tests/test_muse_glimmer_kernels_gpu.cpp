// models/muse_glimmer/tests/test_muse_glimmer_kernels_gpu.cpp — AMD R9700 (gfx1201) GPU parity tests
// for Muse-Glimmer-1.5 target HIP kernels, DFlash-2 assistant HIP kernels, deferred-commit verify,
// tiny-model GPU vs CPU oracle parity, and optional live 30B checkpoint + DFlash-2 T=0 bitwise parity.

#include "check.hpp"
#include "mg_c2r1_plan.hpp"
#include "mg_device_weights.hpp"
#include "mg_dflash_ops.hpp"
#include "mg_graph.hpp"
#include "mg_ops.hpp"
#include "mg_prefill_wmma.hpp"
#include "p2p_allreduce.hpp"

#include "magneto/engine.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/model.hpp"
#include "muse_glimmer/mg_forward.hpp"
#include "muse_glimmer/muse_glimmer_tokenizer.hpp"
#include "muse_glimmer/nvfp4.hpp"
#include "muse_glimmer/register_model.hpp"
#include "muse_glimmer/weights_muse_glimmer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace magneto;
using namespace magneto::muse_glimmer;

namespace {

uint16_t f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<uint16_t> to_bf16(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) out[i] = f32_to_bf16(src[i]);
    return out;
}

std::vector<float> from_bf16(const std::vector<uint16_t>& src) {
    std::vector<float> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) out[i] = bf16_to_f32(src[i]);
    return out;
}

bool approx(float a, float b, float tol) {
    return std::fabs(a - b) <= tol * std::max(1.0f, std::max(std::fabs(a), std::fabs(b)));
}

void upload_vec(HipDevice& dev, const void* src, uint64_t bytes, DeviceBuffer* dst) {
    CHECK_OK(dev.alloc_device(std::max<uint64_t>(bytes, 256u), dst));
    if (bytes > 0) CHECK_OK(dev.compute_stream().upload_sync(src, dst->view(), bytes));
}

template <typename T>
std::vector<T> download_vec(HipDevice& dev, const DeviceBuffer& src, size_t count) {
    std::vector<T> out(count);
    if (count > 0) CHECK_OK(dev.compute_stream().download_sync(src.view(), out.data(), count * sizeof(T)));
    return out;
}

// ============================================================================
// 1. Target HIP Kernel Parity Tests (non-256 cols, non-8 out_n, rows > 1, GQA)
// ============================================================================
void test_target_kernels(HipDevice& dev) {
    HipStream& s = dev.compute_stream();
    std::mt19937 rng(0xBEEF15u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // 1a. All 3 RMSNorm variants + residual centered RMSNorm with cols=300 (not multiple of 256), rows=3.
    {
        const uint32_t R = 3, C = 300;
        std::vector<float> hx(R * C), hw(C), hres(R * C);
        for (float& v : hx) v = bf16_to_f32(f32_to_bf16(dist(rng)));
        for (float& v : hw) v = bf16_to_f32(f32_to_bf16(dist(rng) * 0.2f));
        for (float& v : hres) v = bf16_to_f32(f32_to_bf16(dist(rng)));

        auto bx = to_bf16(hx), bw = to_bf16(hw), bres = to_bf16(hres);
        DeviceBuffer dx, dw, dout, dres;
        upload_vec(dev, bx.data(), bx.size() * 2, &dx);
        upload_vec(dev, bw.data(), bw.size() * 2, &dw);
        upload_vec(dev, bres.data(), bres.size() * 2, &dres);
        CHECK_OK(dev.alloc_device(bx.size() * 2, &dout));

        // Weightless RMSNorm with qk_scale_factor.
        CHECK_OK(launch_mg_rmsnorm_noscale(s, dx.view(), dout.view(), R, C, kRmsNormEps, kQkScaleFactor));
        auto got_ns = from_bf16(download_vec<uint16_t>(dev, dout, R * C));
        for (uint32_t r = 0; r < R; ++r) {
            std::vector<float> ref(C);
            mg_rmsnorm_noscale(std::span<const float>(hx.data() + r * C, C), kRmsNormEps, kQkScaleFactor, ref);
            for (uint32_t c = 0; c < C; ++c) CHECK(approx(got_ns[r * C + c], ref[c], 2e-2f));
        }

        // Centered RMSNorm (1 + w, eps=1e-5) and Residual Centered RMSNorm (eps=1e-8).
        CHECK_OK(launch_mg_centered_rmsnorm(s, dx.view(), dw.view(), dout.view(), R, C, kRmsNormEps));
        auto got_c = from_bf16(download_vec<uint16_t>(dev, dout, R * C));
        CHECK_OK(launch_mg_residual_centered_rmsnorm(s, dx.view(), dw.view(), dres.view(), R, C, kPostNormEps));
        auto got_rc = from_bf16(download_vec<uint16_t>(dev, dres, R * C));
        for (uint32_t r = 0; r < R; ++r) {
            std::vector<float> ref_c(C), ref_p(C);
            mg_centered_rmsnorm(std::span<const float>(hx.data() + r * C, C), hw, kRmsNormEps, ref_c);
            mg_centered_rmsnorm(std::span<const float>(hx.data() + r * C, C), hw, kPostNormEps, ref_p);
            for (uint32_t c = 0; c < C; ++c) {
                CHECK(approx(got_c[r * C + c], ref_c[c], 2e-2f));
                CHECK(approx(got_rc[r * C + c], hres[r * C + c] + ref_p[c], 2e-2f));
            }
        }

        // Standard RMSNorm (w, NOT 1 + w).
        CHECK_OK(launch_mg_standard_rmsnorm(s, dx.view(), dw.view(), dout.view(), R, C, kRmsNormEps));
        auto got_s = from_bf16(download_vec<uint16_t>(dev, dout, R * C));
        for (uint32_t r = 0; r < R; ++r) {
            std::vector<float> ref_s(C);
            mg_standard_rmsnorm(std::span<const float>(hx.data() + r * C, C), hw, kRmsNormEps, ref_s);
            for (uint32_t c = 0; c < C; ++c) CHECK(approx(got_s[r * C + c], ref_s[c], 2e-2f));
        }
    }

    // 1b. QK-Norm + NeoX RoPE (apply_rope=true vs false) across multiple rows & heads.
    {
        const uint32_t R = 3, Hq = 4, Dh = 32, pos0 = 7;
        std::vector<float> hq(R * Hq * Dh);
        for (float& v : hq) v = bf16_to_f32(f32_to_bf16(dist(rng)));
        auto bq = to_bf16(hq);
        DeviceBuffer dq;
        upload_vec(dev, bq.data(), bq.size() * 2, &dq);
        CHECK_OK(launch_mg_qk_norm_rope(s, dq.view(), R, Hq, Dh, pos0, kRmsNormEps, kQkScaleFactor, kRopeTheta, true));
        auto got = from_bf16(download_vec<uint16_t>(dev, dq, R * Hq * Dh));
        for (uint32_t r = 0; r < R; ++r) {
            std::vector<float> ref(hq.begin() + r * Hq * Dh, hq.begin() + (r + 1) * Hq * Dh);
            for (uint32_t h = 0; h < Hq; ++h) {
                std::span<float> sp(ref.data() + h * Dh, Dh);
                mg_rmsnorm_noscale(sp, kRmsNormEps, kQkScaleFactor, sp);
            }
            mg_apply_rope_neox(ref, Hq, Dh, pos0 + r, kRopeTheta);
            for (size_t i = 0; i < ref.size(); ++i) CHECK(approx(got[r * Hq * Dh + i], ref[i], 3e-2f));
        }
    }

    // 1c. Multi-row shared-weight NVFP4 GEMV property & 0-ULP bitwise parity across M in {1..19}
    //     (out_n=19 not divisible by 8) + Dequant->BF16 + direct weight_scale_2!
    {
        const uint32_t max_M = 19, N = 19, K = 64;
        std::vector<float> hx(max_M * K);
        for (float& v : hx) v = bf16_to_f32(f32_to_bf16(dist(rng)));
        std::vector<uint8_t> hw_u8(N * (K / 2)), hs_f8(N * (K / 16), 0x38u);
        for (uint8_t& b : hw_u8) b = static_cast<uint8_t>(rng() & 0xFFu);
        const float w_scale_2 = 0.03125f;

        std::vector<float> hw_f32(N * K);
        CHECK_OK(decode_nvfp4(hw_u8, hs_f8, w_scale_2, N, K, hw_f32));

        auto bx = to_bf16(hx);
        DeviceBuffer dx, dw, ds, dout_f32, dout_r1, ddeq;
        upload_vec(dev, bx.data(), bx.size() * 2, &dx);
        upload_vec(dev, hw_u8.data(), hw_u8.size(), &dw);
        upload_vec(dev, hs_f8.data(), hs_f8.size(), &ds);
        CHECK_OK(dev.alloc_device(max_M * N * sizeof(float), &dout_f32));
        CHECK_OK(dev.alloc_device(N * sizeof(float), &dout_r1));
        CHECK_OK(dev.alloc_device(N * K * sizeof(uint16_t), &ddeq));

        // Capture R=1 exact outputs per row to assert 0-ULP bitwise identity across every tiled M!
        std::vector<std::vector<float>> exact_r1(max_M);
        for (uint32_t m = 0; m < max_M; ++m) {
            DeviceView x_row = dx.view(static_cast<uint64_t>(m) * K * sizeof(uint16_t), K * sizeof(uint16_t));
            CHECK_OK(launch_mg_nvfp4_gemv(s, x_row, dw.view(), ds.view(), w_scale_2, dout_r1.view(), 1u, N, K, true));
            exact_r1[m] = download_vec<float>(dev, dout_r1, N);
        }

        for (uint32_t M : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 15u, 16u, 17u, 19u}) {
            CHECK_OK(launch_mg_nvfp4_gemv(s, dx.view(), dw.view(), ds.view(), w_scale_2, dout_f32.view(), M, N, K, true));
            auto got_gemv = download_vec<float>(dev, dout_f32, M * N);
            for (uint32_t m = 0; m < M; ++m) {
                std::vector<float> ref_y(N);
                mg_matvec_f32(hw_f32, std::span<const float>(hx.data() + m * K, K), N, K, ref_y);
                for (uint32_t n = 0; n < N; ++n) {
                    CHECK(approx(got_gemv[m * N + n], ref_y[n], 2e-3f));
                    // Bitwise 0-ULP parity between multi-row verify tile and R=1 decode!
                    CHECK(got_gemv[m * N + n] == exact_r1[m][n]);
                }
            }
        }

        CHECK_OK(launch_mg_dequant_nvfp4_to_bf16(s, dw.view(), ds.view(), w_scale_2, ddeq.view(), 0, N, K));
        auto got_deq = from_bf16(download_vec<uint16_t>(dev, ddeq, N * K));
        for (size_t i = 0; i < hw_f32.size(); ++i) CHECK(approx(got_deq[i], hw_f32[i], 1e-2f));
    }

    // 1d. Causal GQA + fused sigmoid(gate): SWA window eviction vs Full causal attention + deferred step KV!
    {
        const uint32_t Hq = 4, Hkv = 2, Dh = 16, hist = 3, step_r = 2, window = 3;
        const uint32_t total_t = hist + step_r;
        std::vector<float> hq(step_r * Hq * Dh), hg(step_r * Hq * Dh);
        std::vector<float> hk(total_t * Hkv * Dh), hv(total_t * Hkv * Dh);
        for (float& v : hq) v = bf16_to_f32(f32_to_bf16(dist(rng)));
        for (float& v : hg) v = bf16_to_f32(f32_to_bf16(dist(rng))); // nonzero gates!
        for (float& v : hk) v = bf16_to_f32(f32_to_bf16(dist(rng)));
        for (float& v : hv) v = bf16_to_f32(f32_to_bf16(dist(rng)));

        auto bq = to_bf16(hq), bg = to_bf16(hg);
        auto bk_hist = to_bf16(std::vector<float>(hk.begin(), hk.begin() + hist * Hkv * Dh));
        auto bv_hist = to_bf16(std::vector<float>(hv.begin(), hv.begin() + hist * Hkv * Dh));
        auto bk_step = to_bf16(std::vector<float>(hk.begin() + hist * Hkv * Dh, hk.end()));
        auto bv_step = to_bf16(std::vector<float>(hv.begin() + hist * Hkv * Dh, hv.end()));

        DeviceBuffer dq, dg, dk_c, dv_c, dk_s, dv_s, dout;
        upload_vec(dev, bq.data(), bq.size() * 2, &dq);
        upload_vec(dev, bg.data(), bg.size() * 2, &dg);
        upload_vec(dev, bk_step.data(), bk_step.size() * 2, &dk_s);
        upload_vec(dev, bv_step.data(), bv_step.size() * 2, &dv_s);
        CHECK_OK(dev.alloc_device(total_t * Hkv * Dh * 2, &dk_c));
        CHECK_OK(dev.alloc_device(total_t * Hkv * Dh * 2, &dv_c));
        CHECK_OK(dev.alloc_device(bq.size() * 2, &dout));

        // Write hist tokens to cache via launch_mg_kv_write.
        DeviceBuffer dk_h_in, dv_h_in;
        upload_vec(dev, bk_hist.data(), bk_hist.size() * 2, &dk_h_in);
        upload_vec(dev, bv_hist.data(), bv_hist.size() * 2, &dv_h_in);

        for (bool is_full : {false, true}) {
            const uint32_t cap = is_full ? total_t : window;
            CHECK_OK(launch_mg_kv_write(s, dk_h_in.view(), dv_h_in.view(), dk_c.view(), dv_c.view(),
                                        hist, Hkv, Dh, 0, cap, !is_full));
            // Run twice to verify determinism (catches LDS races in attention reduction).
            CHECK_OK(launch_mg_gqa_attn(s, dq.view(), dg.view(), dk_s.view(), dv_s.view(),
                                        dk_c.view(), dv_c.view(), dout.view(),
                                        step_r, Hq, Hkv, Dh, hist, cap, window, is_full));
            auto got1 = from_bf16(download_vec<uint16_t>(dev, dout, step_r * Hq * Dh));
            CHECK_OK(launch_mg_gqa_attn(s, dq.view(), dg.view(), dk_s.view(), dv_s.view(),
                                        dk_c.view(), dv_c.view(), dout.view(),
                                        step_r, Hq, Hkv, Dh, hist, cap, window, is_full));
            auto got = from_bf16(download_vec<uint16_t>(dev, dout, step_r * Hq * Dh));
            CHECK(got == got1);
            for (uint32_t r = 0; r < step_r; ++r) {
                std::vector<float> ref_o(Hq * Dh);
                CHECK_OK(mg_gqa_gated_attention_step(
                    std::span<const float>(hq.data() + r * Hq * Dh, Hq * Dh),
                    std::span<const float>(hg.data() + r * Hq * Dh, Hq * Dh),
                    std::span<const float>(hk.data(), (hist + r + 1) * Hkv * Dh),
                    std::span<const float>(hv.data(), (hist + r + 1) * Hkv * Dh),
                    hist + r + 1, Hq, Hkv, Dh, window, is_full, ref_o));
                for (size_t i = 0; i < ref_o.size(); ++i) CHECK(approx(got[r * Hq * Dh + i], ref_o[i], 2e-2f));
            }
        }
    }

    // 1e. Argmax deterministic tie-break + NaN immunity + Softcap parity.
    {
        std::vector<float> hl = {
            std::numeric_limits<float>::quiet_NaN(), 3.0f, 5.0f, 5.0f, -1.0f, 2.0f,
            -50.0f, -50.0f, std::numeric_limits<float>::quiet_NaN(), -10.0f, -10.0f, -20.0f,
        };
        DeviceBuffer dl, did, dval, dcap;
        upload_vec(dev, hl.data(), hl.size() * sizeof(float), &dl);
        CHECK_OK(dev.alloc_device(2 * sizeof(int32_t), &did));
        CHECK_OK(dev.alloc_device(2 * sizeof(float), &dval));
        CHECK_OK(dev.alloc_device(hl.size() * sizeof(float), &dcap));
        CHECK_OK(launch_mg_argmax_f32(s, dl.view(), did.view(), dval.view(), 2, 6, 100));
        auto ids = download_vec<int32_t>(dev, did, 2);
        auto vals = download_vec<float>(dev, dval, 2);
        CHECK(ids[0] == 102 && vals[0] == 5.0f);  // lowest ID wins tie (col 2 < col 3), ignores NaN!
        CHECK(ids[1] == 103 && vals[1] == -10.0f); // col 3 < col 4!

        std::vector<float> fin = {-30.0f, 0.0f, 15.0f, 40.0f};
        DeviceBuffer dfin, dfout;
        upload_vec(dev, fin.data(), fin.size() * sizeof(float), &dfin);
        CHECK_OK(dev.alloc_device(fin.size() * sizeof(float), &dfout));
        CHECK_OK(launch_mg_logit_softcap(s, dfin.view(), dfout.view(), 4, kOutputMultiplier, kFinalSoftcap));
        auto got_cap = download_vec<float>(dev, dfout, 4);
        std::vector<float> ref_cap(4);
        mg_final_logits_softcap(fin, kOutputMultiplier, kFinalSoftcap, ref_cap);
        for (size_t i = 0; i < 4; ++i) CHECK(approx(got_cap[i], ref_cap[i], 1e-5f));
    }
}

// ============================================================================
// 2. DFlash-2 HIP Kernel Parity Tests (dyn_conv, top16, selector)
// ============================================================================
void test_dflash_kernels(HipDevice& dev) {
    HipStream& s = dev.compute_stream();

    // 2a. Dynamic conv side 0 & side 1 + residual.
    {
        const uint32_t R = 2, H = 32, Kc = 2, Gg = 16, G = H / Gg;
        std::vector<uint16_t> x(R * H, f32_to_bf16(2.0f));
        std::vector<uint16_t> kp(R * 2 * Kc * G, f32_to_bf16(0.5f));
        std::vector<uint16_t> base(2 * Kc * H, f32_to_bf16(1.0f));
        DeviceBuffer dx, dkp, dbase, dout;
        upload_vec(dev, x.data(), x.size() * 2, &dx);
        upload_vec(dev, kp.data(), kp.size() * 2, &dkp);
        upload_vec(dev, base.data(), base.size() * 2, &dbase);
        CHECK_OK(dev.alloc_device(x.size() * 2, &dout));

        CHECK_OK(launch_mg_df_dyn_conv(s, dx.view(), dkp.view(), dbase.view(), dout.view(), R, H, Kc, Gg, 0, false));
        auto got = from_bf16(download_vec<uint16_t>(dev, dout, R * H));
        // row 0: w0 = 1.0 + 0.5 = 1.5 -> 1.5 * 2.0 = 3.0; row 1: 1.5*2 + 1.5*2 = 6.0!
        CHECK(approx(got[0], 3.0f, 1e-3f));
        CHECK(approx(got[H], 6.0f, 1e-3f));
    }

    // 2b. Top-16 + Candidate Selector chain.
    {
        const uint32_t K = 2, V = 128, R = 16;
        std::vector<float> logits(K * V, -5.0f);
        logits[0 * V + 7]  = 10.0f;
        logits[0 * V + 19] = 9.0f;
        logits[1 * V + 42] = 12.0f;
        logits[1 * V + 3]  = 11.0f;

        DeviceBuffer dl, sids, svals, oids, ovals;
        upload_vec(dev, logits.data(), logits.size() * sizeof(float), &dl);
        CHECK_OK(dev.alloc_device(kMgDfTopChunks * K * kMgDfTopK * sizeof(int32_t), &sids));
        CHECK_OK(dev.alloc_device(kMgDfTopChunks * K * kMgDfTopK * sizeof(float), &svals));
        CHECK_OK(dev.alloc_device(K * kMgDfTopK * sizeof(int32_t), &oids));
        CHECK_OK(dev.alloc_device(K * kMgDfTopK * sizeof(float), &ovals));

        CHECK_OK(launch_mg_df_top16(s, dl.view(), sids.view(), svals.view(), oids.view(), ovals.view(), K, V, 0));
        auto got_ids = download_vec<int32_t>(dev, oids, K * kMgDfTopK);
        CHECK(got_ids[0] == 7 && got_ids[1] == 19);
        CHECK(got_ids[kMgDfTopK + 0] == 42 && got_ids[kMgDfTopK + 1] == 3);

        // Selector with zero codebooks must pick exact top-1 per step (7 then 42)!
        std::vector<float> hp(K * R, 0.0f);
        std::vector<uint16_t> cb(V * R, 0u);
        DeviceBuffer dhp, dpcb, dscb, dpack;
        upload_vec(dev, hp.data(), hp.size() * sizeof(float), &dhp);
        upload_vec(dev, cb.data(), cb.size() * 2, &dpcb);
        upload_vec(dev, cb.data(), cb.size() * 2, &dscb);
        CHECK_OK(dev.alloc_device(33 * sizeof(int32_t), &dpack));
        CHECK_OK(launch_mg_df_selector(s, dhp.view(), dpcb.view(), dscb.view(), oids.view(), ovals.view(),
                                       /*anchor=*/1, K, V, R, kOutputMultiplier, kFinalSoftcap, dpack.view()));
        auto pack = download_vec<int32_t>(dev, dpack, 33);
        CHECK(pack[0] == 2 && pack[1] == 7 && pack[2] == 42);
    }

    // 2c. Multi-row vectorized DFlash BF16 linear parity across M in {1, 4, 8, 15, 16}.
    {
        std::mt19937 rng(0xDF15u);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        const uint32_t max_M = 16, N = 13, K = 64;
        std::vector<float> hx(max_M * K), hw(N * K);
        for (float& v : hx) v = bf16_to_f32(f32_to_bf16(dist(rng)));
        for (float& v : hw) v = bf16_to_f32(f32_to_bf16(dist(rng)));
        auto bx = to_bf16(hx), bw = to_bf16(hw);
        DeviceBuffer dx, dw, dout;
        upload_vec(dev, bx.data(), bx.size() * 2, &dx);
        upload_vec(dev, bw.data(), bw.size() * 2, &dw);
        CHECK_OK(dev.alloc_device(max_M * N * sizeof(float), &dout));
        for (uint32_t M : {1u, 4u, 8u, 15u, 16u}) {
            CHECK_OK(launch_mg_df_bf16_linear(s, dx.view(), dw.view(), dout.view(), M, N, K, true));
            auto got = download_vec<float>(dev, dout, M * N);
            for (uint32_t m = 0; m < M; ++m) {
                std::vector<float> ref(N);
                mg_matvec_f32(hw, std::span<const float>(hx.data() + m * K, K), N, K, ref);
                for (uint32_t n = 0; n < N; ++n) CHECK(approx(got[m * N + n], ref[n], 2e-3f));
            }
        }
    }
}

// ============================================================================
// 2b. Phase 3 Kernel Parity & Property Tests (Split-KV, FlashAttn WMMA, NVFP4 Prefill WMMA, P2P Top16)
// ============================================================================
void test_phase3_kernels(HipDevice& dev) {
    HipStream& s = dev.compute_stream();
    std::mt19937 rng(0xFA5715u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    // A. Split-KV GQA Decode/Verify Attention (Dh=128): parity vs exact + 0-bit-diff R=1 == R=16 + d_pos0!
    {
        const uint32_t Hq = 16, Hkv = 1, Dh = 128, window = 2048;
        const uint32_t max_pos = 4120, max_rows = 16;
        std::vector<uint16_t> bk_all(max_pos * Hkv * Dh), bv_all(max_pos * Hkv * Dh);
        for (auto& v : bk_all) v = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& v : bv_all) v = f32_to_bf16(dist(rng) * 0.5f);
        std::vector<uint16_t> bq(max_rows * Hq * Dh), bg(max_rows * Hq * Dh);
        for (auto& v : bq) v = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& v : bg) v = f32_to_bf16(dist(rng));

        DeviceBuffer dq, dg, dk_c, dv_c, dk_s, dv_s, dsplit, dout_sk, dout_ref, dpos0;
        upload_vec(dev, bq.data(), bq.size() * 2, &dq);
        upload_vec(dev, bg.data(), bg.size() * 2, &dg);
        CHECK_OK(dev.alloc_device(max_pos * Hkv * Dh * 2, &dk_c));
        CHECK_OK(dev.alloc_device(max_pos * Hkv * Dh * 2, &dv_c));
        CHECK_OK(dev.alloc_device(max_rows * Hkv * Dh * 2, &dk_s));
        CHECK_OK(dev.alloc_device(max_rows * Hkv * Dh * 2, &dv_s));
        CHECK_OK(dev.alloc_device(max_rows * Hq * kMgAttnMaxSplits * kMgAttnSplitStrideF * sizeof(float), &dsplit));
        CHECK_OK(dev.alloc_device(max_rows * Hq * Dh * 2, &dout_sk));
        CHECK_OK(dev.alloc_device(max_rows * Hq * Dh * 2, &dout_ref));
        CHECK_OK(dev.alloc_device(sizeof(uint32_t), &dpos0));

        for (bool is_full : {false, true}) {
            const uint32_t cap = is_full ? max_pos : window;
            // Populate KV cache up to pos0 = 4096.
            DeviceBuffer dk_in, dv_in;
            upload_vec(dev, bk_all.data(), 4096ULL * Hkv * Dh * 2, &dk_in);
            upload_vec(dev, bv_all.data(), 4096ULL * Hkv * Dh * 2, &dv_in);
            for (uint32_t pos0 : {0u, 63u, 128u, 1024u, 2100u, 4096u}) {
                if (pos0 > 0u) {
                    CHECK_OK(launch_mg_kv_write(s, dk_in.view(), dv_in.view(), dk_c.view(), dv_c.view(),
                                                pos0, Hkv, Dh, 0u, cap, !is_full));
                }
                const uint32_t R = 16u;
                CHECK_OK(s.upload_sync(bk_all.data() + static_cast<size_t>(pos0) * Hkv * Dh, dk_s.view(),
                                       static_cast<uint64_t>(R) * Hkv * Dh * 2));
                CHECK_OK(s.upload_sync(bv_all.data() + static_cast<size_t>(pos0) * Hkv * Dh, dv_s.view(),
                                       static_cast<uint64_t>(R) * Hkv * Dh * 2));
                CHECK_OK(s.upload_sync(&pos0, dpos0.view(), sizeof(uint32_t)));

                // Run Split-KV with d_pos0 (host pos0 intentionally passed as 0 to prove device read!).
                CHECK_OK(launch_mg_gqa_attn_splitk(s, dq.view(), dg.view(), dk_s.view(), dv_s.view(),
                                                   dk_c.view(), dv_c.view(), dsplit.view(), dout_sk.view(),
                                                   R, Hq, Hkv, Dh, /*pos0=*/0u, cap, window, is_full, dpos0.view()));
                auto got_sk_u16 = download_vec<uint16_t>(dev, dout_sk, R * Hq * Dh);

                // Compare against exact serial reference.
                CHECK_OK(launch_mg_gqa_attn(s, dq.view(), dg.view(), dk_s.view(), dv_s.view(),
                                            dk_c.view(), dv_c.view(), dout_ref.view(),
                                            R, Hq, Hkv, Dh, pos0, cap, window, is_full));
                auto ref_f = from_bf16(download_vec<uint16_t>(dev, dout_ref, R * Hq * Dh));
                auto got_f = from_bf16(got_sk_u16);
                for (size_t i = 0; i < ref_f.size(); ++i) {
                    CHECK(std::isfinite(got_f[i]));
                    CHECK(approx(got_f[i], ref_f[i], 2e-2f));
                }

                // 0-bit-diff rows-exact property: R=1 decode at pos0+r == row r of R=16 verify!
                if (pos0 == 128u || pos0 == 4096u) {
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t pr = pos0 + r;
                        if (r > 0u) {
                            DeviceView k_prev = dk_s.view(static_cast<uint64_t>(r - 1u) * Hkv * Dh * 2, Hkv * Dh * 2);
                            DeviceView v_prev = dv_s.view(static_cast<uint64_t>(r - 1u) * Hkv * Dh * 2, Hkv * Dh * 2);
                            CHECK_OK(launch_mg_kv_write(s, k_prev, v_prev, dk_c.view(), dv_c.view(),
                                                        1u, Hkv, Dh, pr - 1u, cap, !is_full));
                        }
                        CHECK_OK(s.upload_sync(&pr, dpos0.view(), sizeof(uint32_t)));
                        DeviceView qr = dq.view(static_cast<uint64_t>(r) * Hq * Dh * 2, Hq * Dh * 2);
                        DeviceView gr = dg.view(static_cast<uint64_t>(r) * Hq * Dh * 2, Hq * Dh * 2);
                        DeviceView kr = dk_s.view(static_cast<uint64_t>(r) * Hkv * Dh * 2, Hkv * Dh * 2);
                        DeviceView vr = dv_s.view(static_cast<uint64_t>(r) * Hkv * Dh * 2, Hkv * Dh * 2);
                        CHECK_OK(launch_mg_gqa_attn_splitk(s, qr, gr, kr, vr, dk_c.view(), dv_c.view(),
                                                           dsplit.view(), dout_ref.view(),
                                                           1u, Hq, Hkv, Dh, 0u, cap, window, is_full, dpos0.view()));
                        auto r1_u16 = download_vec<uint16_t>(dev, dout_ref, Hq * Dh);
                        for (size_t j = 0; j < Hq * Dh; ++j) {
                            CHECK(got_sk_u16[static_cast<size_t>(r) * Hq * Dh + j] == r1_u16[j]);
                        }
                    }
                }
            }
        }
        std::printf("[mg_gpu] Phase 3 Split-KV GQA (Dh=128, SWA+Full, pos0<=4096, 0-bit R=1==R=16) PASS\n");
    }

    // B. Split-KV DFlash-2 Block Attention (Dh=128, non-causal + causal, d_pos0).
    {
        const uint32_t R = 16, Hq = 32, Hkv = 8, Dh = 128, window = 2048, ring_cap = 2064;
        std::vector<uint16_t> bq(R * Hq * Dh), bkr(ring_cap * Hkv * Dh), bvr(ring_cap * Hkv * Dh);
        for (auto& v : bq) v = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& v : bkr) v = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& v : bvr) v = f32_to_bf16(dist(rng) * 0.5f);
        DeviceBuffer dq, dkr, dvr, dsplit, dout_sk, dout_ref, dpos0;
        upload_vec(dev, bq.data(), bq.size() * 2, &dq);
        upload_vec(dev, bkr.data(), bkr.size() * 2, &dkr);
        upload_vec(dev, bvr.data(), bvr.size() * 2, &dvr);
        CHECK_OK(dev.alloc_device(R * Hq * kMgDfAttnMaxSplits * kMgDfSplitStrideF * sizeof(float), &dsplit));
        CHECK_OK(dev.alloc_device(R * Hq * Dh * 2, &dout_sk));
        CHECK_OK(dev.alloc_device(R * Hq * Dh * 2, &dout_ref));
        CHECK_OK(dev.alloc_device(sizeof(uint32_t), &dpos0));

        for (bool is_causal : {false, true}) {
            for (uint32_t pos0 : {0u, 128u, 2060u}) {
                CHECK_OK(s.upload_sync(&pos0, dpos0.view(), sizeof(uint32_t)));
                CHECK_OK(launch_mg_df_block_attn_splitk(s, dq.view(), dkr.view(), dvr.view(),
                                                        dsplit.view(), dout_sk.view(), R, Hq, Hkv, Dh,
                                                        0u, ring_cap, window, is_causal, dpos0.view()));
                CHECK_OK(launch_mg_df_block_attn(s, dq.view(), dkr.view(), dvr.view(), dout_ref.view(),
                                                 R, Hq, Hkv, Dh, pos0, ring_cap, window, is_causal));
                auto got = from_bf16(download_vec<uint16_t>(dev, dout_sk, R * Hq * Dh));
                auto ref = from_bf16(download_vec<uint16_t>(dev, dout_ref, R * Hq * Dh));
                for (size_t i = 0; i < ref.size(); ++i) {
                    CHECK(std::isfinite(got[i]));
                    CHECK(approx(got[i], ref[i], 2e-2f));
                }
            }
        }
        std::printf("[mg_gpu] Phase 3 Split-KV DFlash Block Attn (Dh=128, non-causal+causal) PASS\n");
    }

    // C. BF16 WMMA FlashAttention Prefill (Dh=128, SWA+Full, non-64 rows + historical KV).
    {
        const uint32_t Hq = 16, Hkv = 1, Dh = 128, window = 2048, max_cap = 2560, max_r = 256;
        std::vector<uint16_t> bq(max_r * Hq * Dh), bg(max_r * Hq * Dh);
        std::vector<uint16_t> bks(max_r * Hkv * Dh), bvs(max_r * Hkv * Dh);
        std::vector<uint16_t> bkc(max_cap * Hkv * Dh), bvc(max_cap * Hkv * Dh);
        for (auto& v : bq) v = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& v : bg) v = f32_to_bf16(dist(rng));
        for (auto& v : bks) v = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& v : bvs) v = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& v : bkc) v = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& v : bvc) v = f32_to_bf16(dist(rng) * 0.5f);

        DeviceBuffer dq, dg, dks, dvs, dkc, dvc, dout_fa, dout_ref;
        upload_vec(dev, bq.data(), bq.size() * 2, &dq);
        upload_vec(dev, bg.data(), bg.size() * 2, &dg);
        upload_vec(dev, bks.data(), bks.size() * 2, &dks);
        upload_vec(dev, bvs.data(), bvs.size() * 2, &dvs);
        upload_vec(dev, bkc.data(), bkc.size() * 2, &dkc);
        upload_vec(dev, bvc.data(), bvc.size() * 2, &dvc);
        CHECK_OK(dev.alloc_device(max_r * Hq * Dh * 2, &dout_fa));
        CHECK_OK(dev.alloc_device(max_r * Hq * Dh * 2, &dout_ref));

        for (bool is_full : {false, true}) {
            const uint32_t cap = is_full ? max_cap : window;
            for (uint32_t pos0 : {0u, 128u, 2050u}) {
                for (uint32_t R : {32u, 97u, 256u}) {
                    CHECK_OK(launch_mg_gqa_prefill_wmma(s, dq.view(), dg.view(), dks.view(), dvs.view(),
                                                        dkc.view(), dvc.view(), dout_fa.view(),
                                                        R, Hq, Hkv, Dh, pos0, cap, window, is_full));
                    CHECK_OK(launch_mg_gqa_attn(s, dq.view(), dg.view(), dks.view(), dvs.view(),
                                                dkc.view(), dvc.view(), dout_ref.view(),
                                                R, Hq, Hkv, Dh, pos0, cap, window, is_full));
                    auto got = from_bf16(download_vec<uint16_t>(dev, dout_fa, R * Hq * Dh));
                    auto ref = from_bf16(download_vec<uint16_t>(dev, dout_ref, R * Hq * Dh));
                    for (size_t i = 0; i < ref.size(); ++i) {
                        CHECK(std::isfinite(got[i]));
                        CHECK(approx(got[i], ref[i], 3e-2f));
                    }
                }
            }
        }
        std::printf("[mg_gpu] Phase 3 BF16 WMMA FlashAttention Prefill (SWA+Full, R={32,97,256}) PASS\n");
    }

    // D. Fused NVFP4 -> BF16 WMMA Prefill GEMM (non-64 M/N + BF16/F32 outputs).
    {
        for (auto [M, N, K] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{{73, 195, 128}, {128, 256, 256}}) {
            std::vector<uint16_t> bx(M * K);
            for (auto& v : bx) v = f32_to_bf16(dist(rng) * 0.5f);
            std::vector<uint8_t> wu8(N * (K / 2)), sf8(N * (K / 16), 0x38u);
            for (auto& b : wu8) b = static_cast<uint8_t>(rng() & 0xFFu);
            const float sc2 = 0.0625f;

            DeviceBuffer dx, dw, ds, dout_p, dout_r;
            upload_vec(dev, bx.data(), bx.size() * 2, &dx);
            upload_vec(dev, wu8.data(), wu8.size(), &dw);
            upload_vec(dev, sf8.data(), sf8.size(), &ds);
            CHECK_OK(dev.alloc_device(M * N * sizeof(float), &dout_p));
            CHECK_OK(dev.alloc_device(M * N * sizeof(float), &dout_r));

            for (bool f32_out : {false, true}) {
                CHECK_OK(launch_mg_nvfp4_prefill_wmma(s, dx.view(), dw.view(), ds.view(), sc2,
                                                      dout_p.view(), M, N, K, f32_out));
                CHECK_OK(launch_mg_nvfp4_gemv(s, dx.view(), dw.view(), ds.view(), sc2,
                                              dout_r.view(), M, N, K, f32_out));
                if (f32_out) {
                    auto got = download_vec<float>(dev, dout_p, M * N);
                    auto ref = download_vec<float>(dev, dout_r, M * N);
                    for (size_t i = 0; i < ref.size(); ++i) CHECK(approx(got[i], ref[i], 2e-3f));
                } else {
                    auto got = from_bf16(download_vec<uint16_t>(dev, dout_p, M * N));
                    auto ref = from_bf16(download_vec<uint16_t>(dev, dout_r, M * N));
                    for (size_t i = 0; i < ref.size(); ++i) CHECK(approx(got[i], ref[i], 2e-2f));
                }
            }
        }
        std::printf("[mg_gpu] Phase 3 Fused NVFP4 BF16-WMMA Prefill GEMM PASS\n");
    }

    // E. TP=2 P2P Top-16 Pack & Merge (vocab IDs up to 202047, ties prefer lower ID, NaN-safe).
    {
        const uint32_t R = 2, cnt = R * kMgDfTopK;
        std::vector<int32_t> id0(cnt, -1), id1(cnt, -1);
        std::vector<float>   v0(cnt, -100.0f), v1(cnt, -100.0f);
        // Row 0: tie at 10.0f between rank0 id=50 and rank1 id=202047 -> id=50 must come first!
        id0[0] = 50;  v0[0] = 10.0f; id0[1] = 10; v0[1] = 8.0f;
        id1[0] = 202047; v1[0] = 10.0f; id1[1] = 101024; v1[1] = 9.0f;
        // Row 1: NaN in rank0 must lose to finite in rank1.
        id0[16] = 7; v0[16] = std::numeric_limits<float>::quiet_NaN();
        id1[16] = 200001; v1[16] = -5.0f;

        DeviceBuffer did0, dv0, did1, dv1, dp0, dp1, dout_id, dout_v;
        upload_vec(dev, id0.data(), id0.size() * 4, &did0);
        upload_vec(dev, v0.data(), v0.size() * 4, &dv0);
        upload_vec(dev, id1.data(), id1.size() * 4, &did1);
        upload_vec(dev, v1.data(), v1.size() * 4, &dv1);
        CHECK_OK(dev.alloc_device(4u * cnt * sizeof(float), &dp0));
        CHECK_OK(dev.alloc_device(4u * cnt * sizeof(float), &dp1));
        CHECK_OK(dev.alloc_device(cnt * sizeof(int32_t), &dout_id));
        CHECK_OK(dev.alloc_device(cnt * sizeof(float), &dout_v));

        CHECK_OK(launch_mg_df_top16_pack_p2p(s, did0.view(), dv0.view(), dp0.view(), R, 0u));
        CHECK_OK(launch_mg_df_top16_pack_p2p(s, did1.view(), dv1.view(), dp1.view(), R, 1u));
        // Simulate P2P F32 sum on host for single-GPU unit test.
        auto hp0 = download_vec<float>(dev, dp0, 4u * cnt);
        auto hp1 = download_vec<float>(dev, dp1, 4u * cnt);
        for (size_t i = 0; i < hp0.size(); ++i) hp0[i] += hp1[i];
        CHECK_OK(s.upload_sync(hp0.data(), dp0.view(), hp0.size() * sizeof(float)));

        CHECK_OK(launch_mg_df_top16_merge_tp2(s, dp0.view(), dout_id.view(), dout_v.view(), R));
        auto mid = download_vec<int32_t>(dev, dout_id, cnt);
        CHECK(mid[0] == 50 && mid[1] == 202047 && mid[2] == 101024 && mid[3] == 10);
        CHECK(mid[16] == 200001);
        std::printf("[mg_gpu] Phase 3 TP=2 P2P Top-16 Pack & Merge PASS\n");
    }

    // F. Enigma-labz Draft-Tree GPU Kernels: Tree-aware Split-KV GQA + RoPE (0-bit R=1==Tree),
    //    non-contiguous mg_kv_commit_path (SWA ring + Full cache), mg_df_gather_taps, and mg_df_lattice.
    {
        const uint32_t R = 16, Hq = 16, Hkv = 1, Dh = 128, window = 64, full_cap = 256;
        const uint32_t pos0 = 40;
        // Build a branching 16-node tree:
        //   0 (pos 40) -> 1 (41) -> 2 (42) -> 3 (43)
        //              -> 4 (41) -> 5 (42) -> 6 (43) -> 7 (44)
        //              -> 8 (41) -> 9 (42), plus deeper branches on 2/5/9.
        const std::array<int32_t, 16>  parents = {-1, 0, 1, 2, 0, 4, 5, 6, 0, 8, 2, 5, 9, 10, 11, 12};
        std::array<uint32_t, 16> depths{}, ancs{};
        for (uint32_t i = 0; i < R; ++i) {
            if (i == 0u) {
                depths[i] = pos0;
                ancs[i]   = 1u;
            } else {
                const uint32_t p = static_cast<uint32_t>(parents[i]);
                depths[i] = depths[p] + 1u;
                ancs[i]   = ancs[p] | (1u << i);
            }
        }
        std::vector<uint16_t> bq(R * Hq * Dh), bg(R * Hq * Dh), bks(R * Hkv * Dh), bvs(R * Hkv * Dh);
        std::vector<uint16_t> bkc(full_cap * Hkv * Dh), bvc(full_cap * Hkv * Dh);
        for (auto& v : bq) v = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& v : bg) v = f32_to_bf16(dist(rng));
        for (auto& v : bks) v = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& v : bvs) v = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& v : bkc) v = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& v : bvc) v = f32_to_bf16(dist(rng) * 0.5f);

        DeviceBuffer dq, dg, dks, dvs, dkc, dvc, dsplit, dout_tree, dpos0, ddepth, danc;
        upload_vec(dev, bq.data(), bq.size() * 2, &dq);
        upload_vec(dev, bg.data(), bg.size() * 2, &dg);
        upload_vec(dev, bks.data(), bks.size() * 2, &dks);
        upload_vec(dev, bvs.data(), bvs.size() * 2, &dvs);
        upload_vec(dev, bkc.data(), bkc.size() * 2, &dkc);
        upload_vec(dev, bvc.data(), bvc.size() * 2, &dvc);
        upload_vec(dev, &pos0, sizeof(pos0), &dpos0);
        upload_vec(dev, depths.data(), depths.size() * 4, &ddepth);
        upload_vec(dev, ancs.data(), ancs.size() * 4, &danc);
        CHECK_OK(dev.alloc_device(R * Hq * kMgAttnMaxSplits * kMgAttnSplitStrideF * sizeof(float), &dsplit));
        CHECK_OK(dev.alloc_device(R * Hq * Dh * 2, &dout_tree));

        for (bool is_full : {false, true}) {
            const uint32_t cap = is_full ? full_cap : window;
            CHECK_OK(launch_mg_gqa_attn_splitk(s, dq.view(), dg.view(), dks.view(), dvs.view(),
                                               dkc.view(), dvc.view(), dsplit.view(), dout_tree.view(),
                                               R, Hq, Hkv, Dh, 0u, cap, window, is_full,
                                               dpos0.view(), ddepth.view(), danc.view()));
            auto got_tree = download_vec<uint16_t>(dev, dout_tree, R * Hq * Dh);

            // Compare a non-contiguous branch path [0, 4, 5, 11, 14] against sequential R=1 runs!
            const std::array<uint32_t, 5> branch = {0u, 4u, 5u, 11u, 14u};
            std::vector<uint16_t> seq_kc(bkc.begin(), bkc.begin() + cap * Hkv * Dh);
            std::vector<uint16_t> seq_vc(bvc.begin(), bvc.begin() + cap * Hkv * Dh);
            for (size_t step = 0; step < branch.size(); ++step) {
                const uint32_t node = branch[step];
                const uint32_t cur_pos = pos0 + static_cast<uint32_t>(step);
                CHECK(depths[node] == cur_pos);
                DeviceBuffer d1q, d1g, d1ks, d1vs, d1kc, d1vc, d1out, d1pos;
                upload_vec(dev, bq.data() + node * Hq * Dh, Hq * Dh * 2, &d1q);
                upload_vec(dev, bg.data() + node * Hq * Dh, Hq * Dh * 2, &d1g);
                upload_vec(dev, bks.data() + node * Hkv * Dh, Hkv * Dh * 2, &d1ks);
                upload_vec(dev, bvs.data() + node * Hkv * Dh, Hkv * Dh * 2, &d1vs);
                upload_vec(dev, seq_kc.data(), cap * Hkv * Dh * 2, &d1kc);
                upload_vec(dev, seq_vc.data(), cap * Hkv * Dh * 2, &d1vc);
                upload_vec(dev, &cur_pos, sizeof(cur_pos), &d1pos);
                CHECK_OK(dev.alloc_device(Hq * Dh * 2, &d1out));
                CHECK_OK(launch_mg_gqa_attn_splitk(s, d1q.view(), d1g.view(), d1ks.view(), d1vs.view(),
                                                   d1kc.view(), d1vc.view(), dsplit.view(), d1out.view(),
                                                   1u, Hq, Hkv, Dh, 0u, cap, window, is_full, d1pos.view()));
                auto got_r1 = download_vec<uint16_t>(dev, d1out, Hq * Dh);
                for (uint32_t i = 0; i < Hq * Dh; ++i) {
                    CHECK(got_tree[node * Hq * Dh + i] == got_r1[i]);
                }
                // Commit node's K/V into sequential cache at cur_pos % cap.
                const uint32_t dst_slot = cur_pos % cap;
                std::memcpy(seq_kc.data() + dst_slot * Hkv * Dh, bks.data() + node * Hkv * Dh, Hkv * Dh * 2);
                std::memcpy(seq_vc.data() + dst_slot * Hkv * Dh, bvs.data() + node * Hkv * Dh, Hkv * Dh * 2);
            }

            // Test mg_kv_commit_path on the exact same non-contiguous branch [0, 4, 5, 11, 14].
            std::vector<uint32_t> path_words(2u + R, 0u);
            path_words[0] = 5u;
            path_words[1] = pos0;
            path_words[2] = 0u; path_words[3] = 4u; path_words[4] = 5u; path_words[5] = 11u; path_words[6] = 14u;
            DeviceBuffer dpath, dkc2, dvc2;
            upload_vec(dev, path_words.data(), path_words.size() * 4, &dpath);
            upload_vec(dev, bkc.data(), cap * Hkv * Dh * 2, &dkc2);
            upload_vec(dev, bvc.data(), cap * Hkv * Dh * 2, &dvc2);
            CHECK_OK(launch_mg_kv_commit_path(s, dks.view(), dvs.view(), dkc2.view(), dvc2.view(),
                                              dpath.view(), R, Hkv, Dh, cap, !is_full));
            auto got_kc = download_vec<uint16_t>(dev, dkc2, cap * Hkv * Dh);
            auto got_vc = download_vec<uint16_t>(dev, dvc2, cap * Hkv * Dh);
            CHECK(got_kc == seq_kc);
            CHECK(got_vc == seq_vc);
        }

        // Test launch_mg_df_gather_taps on non-contiguous branch [0, 4, 5, 11, 14].
        {
            const uint32_t tap_dim = 256;
            std::vector<uint16_t> taps(R * tap_dim);
            for (size_t i = 0; i < taps.size(); ++i) taps[i] = static_cast<uint16_t>(i & 0xFFFFu);
            std::vector<uint32_t> path_words(2u + R, 0u);
            path_words[0] = 5u;
            path_words[1] = pos0;
            path_words[2] = 0u; path_words[3] = 4u; path_words[4] = 5u; path_words[5] = 11u; path_words[6] = 14u;
            DeviceBuffer dtaps, dpath, dout;
            upload_vec(dev, taps.data(), taps.size() * 2, &dtaps);
            upload_vec(dev, path_words.data(), path_words.size() * 4, &dpath);
            CHECK_OK(dev.alloc_device(R * tap_dim * 2, &dout));
            CHECK_OK(launch_mg_df_gather_taps(s, dtaps.view(), dpath.view(), dout.view(), R, tap_dim));
            auto got = download_vec<uint16_t>(dev, dout, 5u * tap_dim);
            const std::array<uint32_t, 5> branch = {0u, 4u, 5u, 11u, 14u};
            for (uint32_t r = 0; r < 5u; ++r) {
                for (uint32_t c = 0; c < tap_dim; ++c) {
                    CHECK(got[r * tap_dim + c] == taps[branch[r] * tap_dim + c]);
                }
            }
        }
        std::printf("[mg_gpu] Enigma Draft-Tree Split-KV (0-bit R=1==Tree), CommitPath & GatherTaps PASS\n");
    }
}

// ============================================================================
// 4. Wave 7: fused decode kernels (0-bit vs unfused) and FP8-activation prefill accuracy
// ============================================================================
struct W7Linear {
    DeviceBuffer         w, sc;
    std::vector<uint8_t> hw, hs;
    float                scale_2 = 0.03125f;
};

void w7_make_linear(HipDevice& dev, std::mt19937& rng, uint32_t n, uint32_t k, W7Linear* out) {
    out->hw.resize(static_cast<size_t>(n) * (k / 2u));
    out->hs.resize(static_cast<size_t>(n) * (k / 16u));
    for (auto& b : out->hw) b = static_cast<uint8_t>(rng() & 0xFFu);
    for (auto& b : out->hs) b = static_cast<uint8_t>(0x30u + (rng() % 16u)); // E4M3 scales in [0.5, 2)
    upload_vec(dev, out->hw.data(), out->hw.size(), &out->w);
    upload_vec(dev, out->hs.data(), out->hs.size(), &out->sc);
}

void test_w7_fused_gemv(HipDevice& dev) {
    HipStream& s = dev.compute_stream();
    std::mt19937 rng(0x5747u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const uint32_t max_M = 16;

    // Split-K shapes (K >= 512, N <= 4096; unaligned N) and BN=64 shapes, mixed in one call.
    struct Geo { uint32_t k; std::array<uint32_t, 4> n; };
    for (const Geo& g : {Geo{640, {256, 200, 128, 19}}, Geo{128, {200, 64, 19, 130}}, Geo{512, {4160, 64, 4096, 128}}}) {
        const uint32_t K = g.k;
        std::vector<uint16_t> bx(max_M * K);
        for (auto& v : bx) v = f32_to_bf16(dist(rng));
        DeviceBuffer dx;
        upload_vec(dev, bx.data(), bx.size() * 2, &dx);
        std::array<W7Linear, 4>     lin;
        std::array<DeviceBuffer, 4> fused, ref;
        for (size_t i = 0; i < 4; ++i) {
            w7_make_linear(dev, rng, g.n[i], K, &lin[i]);
            CHECK_OK(dev.alloc_device(max_M * g.n[i] * 2u, &fused[i]));
            CHECK_OK(dev.alloc_device(max_M * g.n[i] * 2u, &ref[i]));
        }
        for (uint32_t M : {1u, 2u, 7u, 16u}) {
            std::array<MgGemvTarget, 4> t;
            for (size_t i = 0; i < 4; ++i) {
                t[i] = MgGemvTarget{lin[i].w.view(), lin[i].sc.view(), lin[i].scale_2, fused[i].view(), g.n[i]};
            }
            CHECK_OK(launch_mg_nvfp4_gemv_multi(s, dx.view(), t, M, K));
            for (size_t i = 0; i < 4; ++i) {
                CHECK_OK(launch_mg_nvfp4_gemv(s, dx.view(), lin[i].w.view(), lin[i].sc.view(), lin[i].scale_2,
                                              ref[i].view(), M, g.n[i], K, false));
                CHECK(download_vec<uint16_t>(dev, fused[i], M * g.n[i]) ==
                      download_vec<uint16_t>(dev, ref[i], M * g.n[i]));
            }
        }
    }

    // gate + up + SwiGLU, including R=1 decode == row r of the R=16 verify tile.
    // N = 9984 (30B TP=2) and 8256: BN=32 SK=2 tile. N = 10304 and the small shape: BN=64 tile.
    for (auto [N, K] : std::vector<std::pair<uint32_t, uint32_t>>{{9984, 640}, {8256, 640}, {10304, 640}, {200, 128}}) {
        std::vector<uint16_t> bx(max_M * K);
        for (auto& v : bx) v = f32_to_bf16(dist(rng));
        DeviceBuffer dx, dfused, dg, du;
        upload_vec(dev, bx.data(), bx.size() * 2, &dx);
        W7Linear gate, up;
        w7_make_linear(dev, rng, N, K, &gate);
        w7_make_linear(dev, rng, N, K, &up);
        CHECK_OK(dev.alloc_device(max_M * N * 2u, &dfused));
        CHECK_OK(dev.alloc_device(max_M * N * 2u, &dg));
        CHECK_OK(dev.alloc_device(max_M * N * 2u, &du));
        const MgGemvTarget tg{gate.w.view(), gate.sc.view(), gate.scale_2, DeviceView{}, N};
        const MgGemvTarget tu{up.w.view(), up.sc.view(), up.scale_2, DeviceView{}, N};

        std::vector<uint16_t> all16;
        for (uint32_t M : {16u, 1u, 2u, 7u}) {
            CHECK_OK(launch_mg_nvfp4_gate_up_swiglu(s, dx.view(), tg, tu, dfused.view(), M, K));
            auto got = download_vec<uint16_t>(dev, dfused, M * N);
            CHECK_OK(launch_mg_nvfp4_gemv(s, dx.view(), gate.w.view(), gate.sc.view(), gate.scale_2,
                                          dg.view(), M, N, K, false));
            CHECK_OK(launch_mg_nvfp4_gemv(s, dx.view(), up.w.view(), up.sc.view(), up.scale_2,
                                          du.view(), M, N, K, false));
            CHECK_OK(launch_mg_swiglu(s, dg.view(), du.view(), dg.view(), M * N));
            CHECK(got == download_vec<uint16_t>(dev, dg, M * N));
            if (M == 16u) all16 = got;
        }
        for (uint32_t r = 0; r < max_M; ++r) {
            CHECK_OK(launch_mg_nvfp4_gate_up_swiglu(s, dx.view(static_cast<uint64_t>(r) * K * 2u, K * 2u), tg, tu,
                                                    dfused.view(), 1u, K));
            auto one = download_vec<uint16_t>(dev, dfused, N);
            CHECK(std::equal(one.begin(), one.end(), all16.begin() + static_cast<size_t>(r) * N));
        }
    }
    std::printf("[mg_gpu] W7 fused q/gate/k/v GEMV + gate/up/SwiGLU (0-bit vs unfused) PASS\n");
}

// Loopback states: the "peer" payload is this rank's own, so the AllReduce result is 2x the input. The fused kernel
// and the unfused AllReduce + RMSNorm chain each own a state, as in the graph.
void test_w7_ar_norm(HipDevice& dev) {
    HipStream& s = dev.compute_stream();
    std::mt19937 rng(0xA77u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const uint32_t C = 6656, max_R = 16;

    k_p2p::P2PAllReduceState ar_fused, ar_ref;
    for (k_p2p::P2PAllReduceState* st : {&ar_fused, &ar_ref}) {
        CHECK_OK(k_p2p::p2p_allreduce_create(dev, 0, max_R * mg_w7_ar_row_stride(C), 8u, st));
        CHECK_OK(k_p2p::p2p_allreduce_connect_loopback(*st));
        st->spin_limit = 1ULL << 26; // a protocol bug must fail the test, not hang the GPU
        CHECK_OK(k_p2p::p2p_allreduce_reset(s, *st, s, *st));
    }

    auto rnd = [&](size_t n, float mul) {
        std::vector<uint16_t> v(n);
        for (auto& e : v) e = f32_to_bf16(dist(rng) * mul);
        return v;
    };
    auto w_post = rnd(C, 0.2f), w_next = rnd(C, 0.2f);
    DeviceBuffer dwp, dwn, dproj, dh0, dh1, dsum0, dsum1, dnext;
    upload_vec(dev, w_post.data(), C * 2u, &dwp);
    upload_vec(dev, w_next.data(), C * 2u, &dwn);
    CHECK_OK(dev.alloc_device(max_R * C * 2u, &dsum0));
    CHECK_OK(dev.alloc_device(max_R * C * 2u, &dsum1));
    CHECK_OK(dev.alloc_device(max_R * C * 2u, &dnext));

    // Varying row counts exercise the per-row epoch / parity protocol.
    for (uint32_t R : {16u, 1u, 16u, 3u, 1u, 1u, 16u}) {
        for (bool use_ar : {true, false}) {
            for (bool with_next : {true, false}) {
                auto proj = rnd(static_cast<size_t>(R) * C, 0.5f), h = rnd(static_cast<size_t>(R) * C, 1.0f);
                upload_vec(dev, proj.data(), proj.size() * 2, &dproj);
                upload_vec(dev, h.data(), h.size() * 2, &dh0);
                upload_vec(dev, h.data(), h.size() * 2, &dh1);

                MgArNormArgs a{};
                a.proj = dproj.view();  a.sum_out = dsum0.view();  a.w_post = dwp.view();  a.h = dh0.view();
                a.rows = R;             a.cols = C;                a.post_eps = kPostNormEps;
                if (with_next) {
                    a.w_next   = dwn.view();
                    a.next_out = use_ar ? dsum0.view() : dnext.view(); // the graph aliases sum_out
                    a.next_eps = kRmsNormEps;
                }
                CHECK_OK(launch_mg_ar_norm(s, use_ar ? &ar_fused : nullptr, a));

                DeviceView ref_proj = dproj.view();
                if (use_ar) {
                    k_p2p::P2PAllReduceArgs p{};
                    p.input = dproj.view();  p.output = dsum1.view();  p.num_elems = static_cast<uint64_t>(R) * C;
                    p.in_dtype = k_p2p::P2PDType::BF16;  p.out_dtype = k_p2p::P2PDType::BF16;
                    CHECK_OK(k_p2p::launch_p2p_allreduce(s, ar_ref, p));
                    ref_proj = dsum1.view();
                }
                CHECK_OK(launch_mg_residual_centered_rmsnorm(s, ref_proj, dwp.view(), dh1.view(), R, C, kPostNormEps));
                CHECK(download_vec<uint16_t>(dev, dh0, static_cast<size_t>(R) * C) ==
                      download_vec<uint16_t>(dev, dh1, static_cast<size_t>(R) * C));
                if (with_next) {
                    auto got = download_vec<uint16_t>(dev, use_ar ? dsum0 : dnext, static_cast<size_t>(R) * C);
                    CHECK_OK(launch_mg_centered_rmsnorm(s, dh1.view(), dwn.view(), dsum1.view(), R, C, kRmsNormEps));
                    CHECK(got == download_vec<uint16_t>(dev, dsum1, static_cast<size_t>(R) * C));
                } else if (use_ar) {
                    CHECK(download_vec<uint16_t>(dev, dsum0, static_cast<size_t>(R) * C) ==
                          download_vec<uint16_t>(dev, dsum1, static_cast<size_t>(R) * C));
                }
            }
        }
    }
    std::printf("[mg_gpu] W7 fused P2P AllReduce + Residual-RMSNorm (0-bit vs unfused, loopback) PASS\n");
}

// [C2R1] Split-K for 4096 < out_n <= 8192: R=1 == row r of the R=16 tile (0-bit), fused multi == single (0-bit), and
// agreement with the rollback BN=64 tile within FP32 accumulation-order noise. Plus the 64-block prefill AllReduce
// state vs the 8-block one on a 4096-row BF16 payload (0-bit, loopback).
void test_c2r1_splitk_and_prefill_p2p(HipDevice& dev) {
    HipStream& s = dev.compute_stream();
    std::mt19937 rng(0xC251u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const uint32_t M = 16, N = 6656;

    for (uint32_t K : {2048u, 9984u}) {
        std::vector<uint16_t> bx(static_cast<size_t>(M) * K);
        for (auto& v : bx) v = f32_to_bf16(dist(rng));
        DeviceBuffer dx, y16, y1, yoff;
        upload_vec(dev, bx.data(), bx.size() * 2, &dx);
        W7Linear lin;
        w7_make_linear(dev, rng, N, K, &lin);
        for (DeviceBuffer* b : {&y16, &y1, &yoff}) CHECK_OK(dev.alloc_device(uint64_t{M} * N * 2u, b));

        g_mg_c2r1_decode_sk_override.store(1);
        CHECK_OK(launch_mg_nvfp4_gemv(s, dx.view(), lin.w.view(), lin.sc.view(), lin.scale_2, y16.view(), M, N, K,
                                      false));
        const auto all = download_vec<uint16_t>(dev, y16, size_t{M} * N);
        for (uint32_t r = 0; r < M; ++r) {
            CHECK_OK(launch_mg_nvfp4_gemv(s, dx.view(uint64_t{r} * K * 2u, uint64_t{K} * 2u), lin.w.view(),
                                          lin.sc.view(), lin.scale_2, y1.view(), 1u, N, K, false));
            const auto one = download_vec<uint16_t>(dev, y1, N);
            CHECK(std::equal(one.begin(), one.end(), all.begin() + static_cast<std::ptrdiff_t>(size_t{r} * N)));
        }
        std::array<DeviceBuffer, 4> multi;
        std::array<MgGemvTarget, 4> t;
        for (size_t i = 0; i < 4; ++i) {
            CHECK_OK(dev.alloc_device(uint64_t{M} * N * 2u, &multi[i]));
            t[i] = MgGemvTarget{lin.w.view(), lin.sc.view(), lin.scale_2, multi[i].view(), N};
        }
        CHECK_OK(launch_mg_nvfp4_gemv_multi(s, dx.view(), t, M, K));
        for (size_t i = 0; i < 4; ++i) CHECK(download_vec<uint16_t>(dev, multi[i], size_t{M} * N) == all);

        g_mg_c2r1_decode_sk_override.store(0);
        CHECK_OK(launch_mg_nvfp4_gemv(s, dx.view(), lin.w.view(), lin.sc.view(), lin.scale_2, yoff.view(), M, N, K,
                                      false));
        const auto off = from_bf16(download_vec<uint16_t>(dev, yoff, size_t{M} * N));
        const auto on  = from_bf16(all);
        double diff = 0.0, norm = 0.0;
        for (size_t i = 0; i < on.size(); ++i) {
            diff += double(on[i] - off[i]) * double(on[i] - off[i]);
            norm += double(off[i]) * double(off[i]);
        }
        CHECK(std::sqrt(diff / std::max(norm, 1e-30)) < 1e-2);
        g_mg_c2r1_decode_sk_override.store(-1);
    }

    const uint64_t elems = uint64_t{4096} * N;
    std::vector<uint16_t> in(elems);
    for (auto& v : in) v = f32_to_bf16(dist(rng));
    DeviceBuffer din, o8, o64;
    upload_vec(dev, in.data(), elems * 2u, &din);
    CHECK_OK(dev.alloc_device(elems * 2u, &o8));
    CHECK_OK(dev.alloc_device(elems * 2u, &o64));
    for (const auto& [blocks, out] : {std::pair<uint32_t, DeviceBuffer*>{8u, &o8},
                                      std::pair<uint32_t, DeviceBuffer*>{64u, &o64}}) {
        k_p2p::P2PAllReduceState st;
        CHECK_OK(k_p2p::p2p_allreduce_create(dev, 0, elems * 2u, blocks, &st));
        CHECK_OK(k_p2p::p2p_allreduce_connect_loopback(st));
        st.spin_limit = 1ULL << 26;
        CHECK_OK(k_p2p::p2p_allreduce_reset(s, st, s, st));
        k_p2p::P2PAllReduceArgs p{};
        p.input = din.view();  p.output = out->view();  p.num_elems = elems;
        p.in_dtype = k_p2p::P2PDType::BF16;  p.out_dtype = k_p2p::P2PDType::BF16;
        CHECK_OK(k_p2p::launch_p2p_allreduce(s, st, p));
        // The state must outlive the kernel, so drain the stream before it is destroyed.
        CHECK(download_vec<uint16_t>(dev, *out, 16).size() == 16u);
    }
    CHECK(download_vec<uint16_t>(dev, o8, elems) == download_vec<uint16_t>(dev, o64, elems));
    std::printf("[mg_gpu] C2R1 split-K rows-exact + 64-block prefill AllReduce PASS\n");
}

// Two activation sets: (a) every value is FP8-exact after per-row scaling, which checks the kernel arithmetic and
// lane layout (rel_l2 < 5e-3); (b) random values, where E4M3's 3-bit mantissa bounds accuracy to a few percent.
// [C2R2] SK=2 tile (out_n = 9984): R=1 == row r of R=16 (0-bit), fused == unfused with the tile forced on and off, multi
// routing, and agreement with the BN=64 tile up to the FP32 sum order.
void test_c2r2_sk2(HipDevice& dev) {
    HipStream& s = dev.compute_stream();
    std::mt19937 rng(0xC252u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const uint32_t M = 16, N = 9984, K = 6656;
    std::vector<uint16_t> bx(size_t{M} * K);
    for (auto& v : bx) v = f32_to_bf16(dist(rng));
    DeviceBuffer dx, dg, du, df;
    upload_vec(dev, bx.data(), bx.size() * 2, &dx);
    W7Linear gate, up;
    w7_make_linear(dev, rng, N, K, &gate);
    w7_make_linear(dev, rng, N, K, &up);
    for (DeviceBuffer* b : {&dg, &du, &df}) CHECK_OK(dev.alloc_device(uint64_t{M} * N * 2u, b));
    const MgGemvTarget tg{gate.w.view(), gate.sc.view(), gate.scale_2, dg.view(), N};
    const MgGemvTarget tu{up.w.view(), up.sc.view(), up.scale_2, du.view(), N};
    auto gemv = [&](const MgGemvTarget& t, DeviceView x, uint32_t rows) {
        CHECK_OK(launch_mg_nvfp4_gemv(s, x, t.weight_u8, t.block_scale_f8, t.weight_scale_2, t.out_bf16, rows, N, K, false));
    };

    std::array<std::vector<uint16_t>, 2> raw;
    for (int on : {0, 1}) {
        g_mg_c2r2_gu_sk2_override.store(on);
        CHECK(mg_w7_gemv_split_k(N, K) == (on ? 2u : 1u));
        gemv(tg, dx.view(), M);
        gemv(tu, dx.view(), M);
        raw[on] = download_vec<uint16_t>(dev, dg, size_t{M} * N);
        const auto raw_up = download_vec<uint16_t>(dev, du, size_t{M} * N);
        const std::array<MgGemvTarget, 2> multi = {tg, tu};
        CHECK_OK(launch_mg_nvfp4_gemv_multi(s, dx.view(), multi, M, K));
        CHECK(download_vec<uint16_t>(dev, dg, size_t{M} * N) == raw[on]);
        CHECK(download_vec<uint16_t>(dev, du, size_t{M} * N) == raw_up);

        CHECK_OK(launch_mg_nvfp4_gate_up_swiglu(s, dx.view(), tg, tu, df.view(), M, K));
        const auto fused = download_vec<uint16_t>(dev, df, size_t{M} * N);
        CHECK_OK(launch_mg_swiglu(s, dg.view(), du.view(), dg.view(), M * N));
        CHECK(download_vec<uint16_t>(dev, dg, size_t{M} * N) == fused);
        for (uint32_t r = 0; r < M; ++r) {
            const DeviceView x_row = dx.view(uint64_t{r} * K * 2u, uint64_t{K} * 2u);
            const auto       off   = static_cast<std::ptrdiff_t>(size_t{r} * N);
            gemv(tg, x_row, 1u);
            auto one = download_vec<uint16_t>(dev, dg, N);
            CHECK(std::equal(one.begin(), one.end(), raw[on].begin() + off));
            CHECK_OK(launch_mg_nvfp4_gate_up_swiglu(s, x_row, tg, tu, df.view(), 1u, K));
            one = download_vec<uint16_t>(dev, df, N);
            CHECK(std::equal(one.begin(), one.end(), fused.begin() + off));
        }
    }
    g_mg_c2r2_gu_sk2_override.store(-1);
    const auto a = from_bf16(raw[0]), b = from_bf16(raw[1]);
    for (size_t i = 0; i < a.size(); ++i) CHECK(std::isfinite(b[i]) && approx(a[i], b[i], 1e-2f));
    std::printf("[mg_gpu] C2R2 SK=2 gate/up tile (rows-exact, fused == unfused, vs BN=64) PASS\n");
}

// [C2R2] Four heads per workgroup against one head per workgroup, over ring wrap, partial rows and 1 or 2 KV heads. The
// kernel is a fast-math TU, so the bound is a tolerance; the count of differing BF16 values is printed (0 expected).
void test_c2r2_gqa_prefill(HipDevice& dev) {
    HipStream& s = dev.compute_stream();
    std::mt19937 rng(0xC26Au);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const uint32_t Dh = 128, window = 2048, max_cap = 4608, max_r = 1024;
    auto rnd = [&](size_t n, DeviceBuffer* dst) {
        std::vector<uint16_t> v(n);
        for (auto& e : v) e = f32_to_bf16(dist(rng));
        upload_vec(dev, v.data(), v.size() * 2, dst);
    };
    size_t diff = 0, total = 0;
    for (auto [Hq, Hkv] : std::vector<std::pair<uint32_t, uint32_t>>{{16, 1}, {32, 2}}) {
        CHECK(mg_c2r2_prefill_head_group(true, Hq, Hkv) == 4u);
        DeviceBuffer dq, dg, dks, dvs, dkc, dvc, o1, o4;
        rnd(size_t{max_r} * Hq * Dh, &dq);
        rnd(size_t{max_r} * Hq * Dh, &dg);
        rnd(size_t{max_r} * Hkv * Dh, &dks);
        rnd(size_t{max_r} * Hkv * Dh, &dvs);
        rnd(size_t{max_cap} * Hkv * Dh, &dkc);
        rnd(size_t{max_cap} * Hkv * Dh, &dvc);
        for (DeviceBuffer* b : {&o1, &o4}) CHECK_OK(dev.alloc_device(uint64_t{max_r} * Hq * Dh * 2u, b));
        for (bool is_full : {false, true}) {
            const uint32_t cap = is_full ? max_cap : window;
            for (uint32_t pos0 : {0u, 100u, 2050u}) {
                for (uint32_t R : {17u, 97u, 1024u}) {
                    for (auto [hg, out] : {std::pair<uint32_t, DeviceBuffer*>{1u, &o1}, {4u, &o4}}) {
                        CHECK_OK(launch_mg_gqa_prefill_wmma(s, dq.view(), dg.view(), dks.view(), dvs.view(), dkc.view(),
                                                            dvc.view(), out->view(), R, Hq, Hkv, Dh, pos0, cap, window,
                                                            is_full, hg));
                    }
                    const auto b1 = download_vec<uint16_t>(dev, o1, size_t{R} * Hq * Dh);
                    const auto b4 = download_vec<uint16_t>(dev, o4, size_t{R} * Hq * Dh);
                    for (size_t i = 0; i < b1.size(); ++i) {
                        diff += (b1[i] != b4[i]) ? 1u : 0u;
                        CHECK(std::isfinite(bf16_to_f32(b4[i])));
                        CHECK(approx(bf16_to_f32(b1[i]), bf16_to_f32(b4[i]), 1e-2f));
                    }
                    total += b1.size();
                }
            }
        }
        // 6 heads per KV head cannot form groups of 4.
        CHECK(!launch_mg_gqa_prefill_wmma(s, dq.view(), dg.view(), dks.view(), dvs.view(), dkc.view(), dvc.view(),
                                          o4.view(), 17u, 6u, 1u, Dh, 0u, window, window, false, 4u).ok());
    }
    std::printf("[mg_gpu] C2R2 GQA prefill attention, 4 vs 1 heads per group: %zu / %zu BF16 values differ PASS\n", diff,
                total);
}

// [C2R2] FP8-activation WMMA on the 30B TP=2 attention projection shapes against the BF16-activation path in use before.
void test_c2r2_fp8_attn_proj(HipDevice& dev) {
    HipStream& s = dev.compute_stream();
    std::mt19937 rng(0xC2F8u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const uint32_t M = 200;
    for (auto [N, K] : std::vector<std::pair<uint32_t, uint32_t>>{{2048, 6656}, {128, 6656}, {6656, 2048}}) {
        W7Linear lin;
        w7_make_linear(dev, rng, N, K, &lin);
        std::vector<uint16_t> bx(size_t{M} * K);
        for (auto& v : bx) v = f32_to_bf16(dist(rng));
        DeviceBuffer dx, dq, dscale, y8, y16;
        upload_vec(dev, bx.data(), bx.size() * 2, &dx);
        CHECK_OK(dev.alloc_device(uint64_t{M} * K, &dq));
        CHECK_OK(dev.alloc_device(uint64_t{M} * sizeof(float), &dscale));
        for (DeviceBuffer* b : {&y8, &y16}) CHECK_OK(dev.alloc_device(uint64_t{M} * N * 2u, b));
        CHECK_OK(launch_mg_fp8_quant_rows(s, dx.view(), dq.view(), dscale.view(), M, K));
        CHECK_OK(launch_mg_nvfp4_prefill_fp8_wmma(s, dq.view(), dscale.view(), lin.w.view(), lin.sc.view(), lin.scale_2,
                                                  y8.view(), M, N, K, false));
        CHECK_OK(launch_mg_nvfp4_prefill_wmma(s, dx.view(), lin.w.view(), lin.sc.view(), lin.scale_2, y16.view(), M, N, K,
                                              false));
        const auto got = from_bf16(download_vec<uint16_t>(dev, y8, size_t{M} * N));
        const auto ref = from_bf16(download_vec<uint16_t>(dev, y16, size_t{M} * N));
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(std::isfinite(got[i]));
            num += (double(got[i]) - ref[i]) * (double(got[i]) - ref[i]);
            den += double(ref[i]) * ref[i];
        }
        const double rel = std::sqrt(num / std::max(den, 1e-30));
        std::printf("[mg_gpu] C2R2 FP8 attention projection %ux%ux%u: rel_l2=%.3e\n", M, N, K, rel);
        CHECK(rel < 5e-2);
    }
}

void test_w7_fp8_prefill(HipDevice& dev) {
    HipStream& s = dev.compute_stream();
    std::mt19937 rng(0xF8u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    for (auto [M, N, K] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{{73, 195, 144}, {128, 256, 256}, {200, 64, 512}}) {
        W7Linear lin;
        w7_make_linear(dev, rng, N, K, &lin);
        std::vector<float> hw_f32(static_cast<size_t>(N) * K);
        CHECK_OK(decode_nvfp4(lin.hw, lin.hs, lin.scale_2, N, K, hw_f32));
        DeviceBuffer dq, dscale, dout;
        CHECK_OK(dev.alloc_device(static_cast<uint64_t>(M) * K, &dq));
        CHECK_OK(dev.alloc_device(static_cast<uint64_t>(M) * sizeof(float), &dscale));
        CHECK_OK(dev.alloc_device(static_cast<uint64_t>(M) * N * sizeof(float), &dout));
        for (bool exact : {true, false}) {
            std::vector<float> hx(static_cast<size_t>(M) * K);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t k = 0; k < K; ++k) {
                    float v = bf16_to_f32(f32_to_bf16(dist(rng)));
                    if (exact) v = 0.25f * static_cast<float>(static_cast<int>(rng() % 13u) - 6); // {0, +-.25 .. +-1.5}
                    hx[static_cast<size_t>(m) * K + k] = v;
                }
                if (exact) hx[static_cast<size_t>(m) * K + (m % K)] = 1.75f; // amax = 448 / 256
            }
            auto bx = to_bf16(hx);
            DeviceBuffer dx;
            upload_vec(dev, bx.data(), bx.size() * 2, &dx);
            CHECK_OK(launch_mg_fp8_quant_rows(s, dx.view(), dq.view(), dscale.view(), M, K));
            CHECK_OK(launch_mg_nvfp4_prefill_fp8_wmma(s, dq.view(), dscale.view(), lin.w.view(), lin.sc.view(),
                                                      lin.scale_2, dout.view(), M, N, K, true));
            auto   got = download_vec<float>(dev, dout, static_cast<size_t>(M) * N);
            double num = 0.0, den = 0.0;
            for (uint32_t m = 0; m < M; ++m) {
                std::vector<float> ref(N);
                mg_matvec_f32(hw_f32, std::span<const float>(hx.data() + static_cast<size_t>(m) * K, K), N, K, ref);
                for (uint32_t n = 0; n < N; ++n) {
                    const float y = got[static_cast<size_t>(m) * N + n];
                    CHECK(std::isfinite(y));
                    num += (static_cast<double>(y) - ref[n]) * (static_cast<double>(y) - ref[n]);
                    den += static_cast<double>(ref[n]) * ref[n];
                }
            }
            const double rel = std::sqrt(num / std::max(den, 1e-30));
            std::printf("[mg_gpu] W7 FP8 prefill %ux%ux%u %s: rel_l2=%.3e\n", M, N, K,
                        exact ? "fp8-exact" : "random", rel);
            CHECK(rel < (exact ? 5e-3 : 5e-2));
        }
    }
}

// ============================================================================
// 3. Optional Real 30B Checkpoint + DFlash-2 End-to-End Parity on tatooine
// ============================================================================
void test_real_checkpoint_if_configured() {
    const char* model_dir = std::getenv("MAGNETO_MG_MODEL_DIR");
    if (!model_dir || model_dir[0] == '\0') {
        std::printf("[mg_gpu] MAGNETO_MG_MODEL_DIR unset; skipping live 30B checkpoint parity.\n");
        return;
    }
    const char* dflash_dir = std::getenv("MAGNETO_MG_DFLASH_DIR");

    // 3a. Validate real 5-shard safetensors contract + ModelOpt NVFP4 dequant stats.
    MuseGlimmerCheckpoint ckpt;
    MuseGlimmerOpenOptions opts;
    opts.tp               = 1;
    opts.require_contract = true;
    Status st_open = open_muse_glimmer_checkpoint(model_dir, opts, &ckpt);
    CHECK_OK(st_open);
    if (!st_open.ok()) return;
    CHECK_OK(verify_nvfp4_dequant(ckpt.index, ckpt.plan, /*max_rows=*/8));
    std::printf("[mg_gpu] Real 30B checkpoint verified: %zu tensors, vision_skipped=%llu, text_bytes=%.2f GiB\n",
                ckpt.plan.entries.size(), static_cast<unsigned long long>(ckpt.plan.vision_skipped),
                double(ckpt.plan.text_bytes) / double(1ULL << 30));

    // 3b. Real canonical 202,048-vocab tokenizer check.
    std::unique_ptr<MuseGlimmerTokenizer> tok;
    Status st_tok = MuseGlimmerTokenizer::load(model_dir, &tok);
    CHECK_OK(st_tok);
    if (!st_tok.ok() || !tok) return;
    CHECK(tok->vocab_size() == kVocabSize);

    std::vector<ChatMessage> msgs(2);
    msgs[0].role    = "system";
    msgs[0].content = "Answer concisely.";
    msgs[1].role    = "user";
    msgs[1].content = "Explain in 2 short sentences how sliding-window attention saves GPU memory.";
    ChatRenderOptions ropts;
    ropts.enable_thinking       = false;
    ropts.add_generation_prompt = true;
    std::vector<int32_t> prompt_ids;
    CHECK_OK(tok->chat().render(msgs, ropts, &prompt_ids));
    CHECK(!prompt_ids.empty() && prompt_ids.front() == 200000);

    // 3c. Build real MuseGlimmerEngine (with DFlash-2 if MAGNETO_MG_DFLASH_DIR is set).
    register_model(ModelRegistry::global());
    EngineConfig ecfg;
    ecfg.model_path       = model_dir;
    ecfg.tokenizer_dir    = model_dir;
    ecfg.max_model_len    = 8192;
    ecfg.max_num_seqs     = 2;
    ecfg.prefill_chunk    = 512;
    ecfg.spec.max_draft_k = 15; // exercises full 16-row verify path (P0 #3 regression!)
    if (dflash_dir && dflash_dir[0] != '\0') {
        ecfg.dflash_model_dir = dflash_dir;
        ecfg.spec.mode        = SpecMode::DFlash2;
    }

    std::unique_ptr<Engine> eng;
    Status st_eng = Engine::create(ecfg, &eng);
    CHECK_OK(st_eng);
    if (!st_eng.ok() || !eng) return;
    CHECK_OK(eng->start());

    auto run_greedy = [&](bool enable_spec, uint32_t max_toks, RequestMetrics* out_m) {
        CHECK_OK(eng->set_runtime_ab_flags(enable_spec, false, 0.0f));
        GenerationRequest req;
        req.request_id           = enable_spec ? 2u : 1u;
        req.prompt_tokens        = prompt_ids;
        req.sampling.temperature = 0.0f;
        req.sampling.max_tokens  = max_toks;
        req.sampling.ignore_eos  = false;

        std::vector<int32_t> out_ids;
        std::promise<void> done;
        CHECK_OK(eng->submit(req, [&](const TokenStreamEvent& ev) {
            out_ids.insert(out_ids.end(), ev.token_ids.begin(), ev.token_ids.end());
            if (ev.finish_reason != FinishReason::None) {
                CHECK(ev.finish_reason != FinishReason::Error);
                if (out_m) *out_m = ev.metrics;
                done.set_value();
            }
        }));
        done.get_future().wait();
        return out_ids;
    };

    RequestMetrics m_off{}, m_df{};
    auto ids_off = run_greedy(/*enable_spec=*/false, 48u, &m_off);
    CHECK(ids_off.size() >= 16u);
    const std::string text_off = tok->decode(ids_off, /*skip_special=*/false);
    std::printf("[mg_gpu] spec=off  (%zu toks, prefill=%.1fms, decode=%.1fms, %.1f tok/s): %s\n",
                ids_off.size(), m_off.prompt_ms, m_off.decode_ms,
                m_off.decode_ms > 0.0 ? (1000.0 * ids_off.size() / m_off.decode_ms) : 0.0,
                text_off.c_str());

    if (dflash_dir && dflash_dir[0] != '\0') {
        auto ids_df = run_greedy(/*enable_spec=*/true, 48u, &m_df);
        const std::string text_df = tok->decode(ids_df, /*skip_special=*/false);
        std::printf("[mg_gpu] spec=df15 (%zu toks, prefill=%.1fms, decode=%.1fms, %.1f tok/s, steps=%u, prop=%u, acc=%u, mean_emit=%.2f): %s\n",
                    ids_df.size(), m_df.prompt_ms, m_df.decode_ms,
                    m_df.decode_ms > 0.0 ? (1000.0 * ids_df.size() / m_df.decode_ms) : 0.0,
                    m_df.spec_steps, m_df.spec_proposed, m_df.spec_accepted,
                    m_df.spec_steps > 0 ? (double(m_df.spec_steps + m_df.spec_accepted) / double(m_df.spec_steps)) : 0.0,
                    text_df.c_str());
        // 100% bitwise exact T=0 parity between spec=off and spec=dflash (k=15 -> 16 verify rows)!
        CHECK(ids_off == ids_df);
        CHECK(m_df.spec_proposed > 0u);
        CHECK(m_df.spec_accepted > 0u);
        // Repeat once to prove zero LDS nondeterminism on real 52-layer 30B checkpoint.
        RequestMetrics m_df2{};
        auto ids_df2 = run_greedy(/*enable_spec=*/true, 48u, &m_df2);
        CHECK(ids_off == ids_df2);
    }

    // 3d. Teacher-forced prompt_logprobs sanity check.
    PromptLogprobsResult lp;
    CHECK_OK(eng->eval_prompt_logprobs(prompt_ids, 5u, &lp));
    CHECK(lp.rows.size() == prompt_ids.size());
    CHECK(lp.rows[0].empty());
    for (size_t i = 1; i < lp.rows.size(); ++i) {
        CHECK(!lp.rows[i].empty());
        CHECK(std::isfinite(lp.rows[i][0].logprob) && lp.rows[i][0].logprob <= 0.0f);
    }
    std::printf("[mg_gpu] eval_prompt_logprobs OK (%zu tokens in %.1fms)\n", lp.rows.size(), lp.eval_ms);

    eng->stop();
    eng.reset();

    // 3e. Optional TP=2 PCIe P2P end-to-end 30B + DFlash-2 parity & speed test across 2x R9700.
    const char* tp2_env = std::getenv("MAGNETO_MG_TEST_TP2");
    if (tp2_env && std::string(tp2_env) == "1") {
        EngineConfig tp2_cfg = ecfg;
        tp2_cfg.tp_size           = 2;
        tp2_cfg.device_id         = 0;
        tp2_cfg.tp_peer_device_id = 1;
        std::unique_ptr<Engine> eng2;
        Status st_tp2 = Engine::create(tp2_cfg, &eng2);
        CHECK_OK(st_tp2);
        if (st_tp2.ok() && eng2) {
            CHECK_OK(eng2->start());
            auto run_tp2 = [&](bool enable_spec, uint32_t max_toks, RequestMetrics* out_m) {
                CHECK_OK(eng2->set_runtime_ab_flags(enable_spec, false, 0.0f));
                GenerationRequest req;
                req.request_id           = enable_spec ? 12u : 11u;
                req.prompt_tokens        = prompt_ids;
                req.sampling.temperature = 0.0f;
                req.sampling.max_tokens  = max_toks;
                req.sampling.ignore_eos  = false;
                std::vector<int32_t> out_ids;
                std::promise<void> done;
                CHECK_OK(eng2->submit(req, [&](const TokenStreamEvent& ev) {
                    out_ids.insert(out_ids.end(), ev.token_ids.begin(), ev.token_ids.end());
                    if (ev.finish_reason != FinishReason::None) {
                        CHECK(ev.finish_reason != FinishReason::Error);
                        if (out_m) *out_m = ev.metrics;
                        done.set_value();
                    }
                }));
                done.get_future().wait();
                return out_ids;
            };
            // [C2R2] c=4 == c=1 at T=0: four different prompts (different lengths and output lengths) alone, then together.
            {
                std::array<GenerationRequest, 4> reqs;
                for (size_t i = 0; i < reqs.size(); ++i) {
                    auto& q = reqs[i];
                    q.request_id = 31u + i;
                    for (size_t n = 0; n < 1u + 2u * i; ++n) {
                        q.prompt_tokens.insert(q.prompt_tokens.end(), prompt_ids.begin(), prompt_ids.end());
                    }
                    q.sampling.temperature = 0.0f;
                    q.sampling.max_tokens  = static_cast<uint32_t>(24u + 16u * i); // batches shrink 4 -> 3 -> 2 -> solo
                    q.sampling.ignore_eos  = true;
                }
                auto run_set = [&](std::span<const GenerationRequest> set) {
                    std::vector<std::vector<int32_t>> ids(set.size());
                    std::vector<std::promise<void>>   done(set.size());
                    for (size_t i = 0; i < set.size(); ++i) {
                        CHECK_OK(eng2->submit(set[i], [&, i](const TokenStreamEvent& ev) {
                            ids[i].insert(ids[i].end(), ev.token_ids.begin(), ev.token_ids.end());
                            if (ev.finish_reason != FinishReason::None) {
                                CHECK(ev.finish_reason == FinishReason::Length);
                                done[i].set_value();
                            }
                        }));
                    }
                    for (auto& d : done) d.get_future().wait();
                    return ids;
                };
                const bool has_df = dflash_dir && dflash_dir[0] != '\0';
                for (bool spec : {false, true}) {
                    if (spec && !has_df) continue;
                    CHECK_OK(eng2->set_runtime_ab_flags(spec, false, 0.0f));
                    std::vector<std::vector<int32_t>> solo;
                    for (const auto& q : reqs) solo.push_back(run_set({&q, 1u})[0]);
                    for (int rep = 0; rep < 2; ++rep) CHECK(run_set(reqs) == solo); // rep 1 replays captured graphs
                    std::printf("[mg_gpu] TP=2 c=4 vs c=1 T=0 parity (slots=%u, spec=%d) checked\n",
                                eng2->server_info().max_num_seqs, int(spec));
                }
            }

            RequestMetrics m2_off{}, m2_df{};
            auto ids2_off = run_tp2(false, 48u, &m2_off);
            CHECK(ids2_off.size() >= 16u);
            std::printf("[mg_gpu] TP=2 spec=off  (%zu toks, prefill=%.1fms, decode=%.1fms, %.1f tok/s): %s\n",
                        ids2_off.size(), m2_off.prompt_ms, m2_off.decode_ms,
                        m2_off.decode_ms > 0.0 ? (1000.0 * ids2_off.size() / m2_off.decode_ms) : 0.0,
                        tok->decode(ids2_off, false).c_str());
            if (dflash_dir && dflash_dir[0] != '\0') {
                auto ids2_df = run_tp2(true, 48u, &m2_df);
                std::printf("[mg_gpu] TP=2 spec=df15 (%zu toks, prefill=%.1fms, decode=%.1fms, %.1f tok/s, steps=%u, prop=%u, acc=%u, mean_emit=%.2f): %s\n",
                            ids2_df.size(), m2_df.prompt_ms, m2_df.decode_ms,
                            m2_df.decode_ms > 0.0 ? (1000.0 * ids2_df.size() / m2_df.decode_ms) : 0.0,
                            m2_df.spec_steps, m2_df.spec_proposed, m2_df.spec_accepted,
                            m2_df.spec_steps > 0 ? (double(m2_df.spec_steps + m2_df.spec_accepted) / double(m2_df.spec_steps)) : 0.0,
                            tok->decode(ids2_df, false).c_str());
                // 100% bitwise exact T=0 parity between TP=2 spec=off and TP=2 spec=df15!
                CHECK(ids2_off == ids2_df);
                CHECK(m2_df.spec_accepted > 0u);

                // Long-context (~4K) TP=2 T=0 bitwise parity & speed check (exercises Split-KV >2048 + FlashAttn + HipGraph)!
                std::vector<int32_t> long_prompt;
                long_prompt.reserve(4096);
                while (long_prompt.size() + prompt_ids.size() <= 4096) {
                    long_prompt.insert(long_prompt.end(), prompt_ids.begin(), prompt_ids.end());
                }
                auto run_tp2_prompt = [&](const std::vector<int32_t>& ptoks, bool enable_spec, uint32_t max_toks,
                                          RequestMetrics* out_m) {
                    CHECK_OK(eng2->set_runtime_ab_flags(enable_spec, false, 0.0f));
                    GenerationRequest req;
                    req.request_id           = enable_spec ? 22u : 21u;
                    req.prompt_tokens        = ptoks;
                    req.sampling.temperature = 0.0f;
                    req.sampling.max_tokens  = max_toks;
                    req.sampling.ignore_eos  = true;
                    std::vector<int32_t> out_ids;
                    std::promise<void> done;
                    CHECK_OK(eng2->submit(req, [&](const TokenStreamEvent& ev) {
                        out_ids.insert(out_ids.end(), ev.token_ids.begin(), ev.token_ids.end());
                        if (ev.finish_reason != FinishReason::None) {
                            CHECK(ev.finish_reason != FinishReason::Error);
                            if (out_m) *out_m = ev.metrics;
                            done.set_value();
                        }
                    }));
                    done.get_future().wait();
                    return out_ids;
                };
                RequestMetrics m4k_off{}, m4k_df{};
                auto ids4k_off = run_tp2_prompt(long_prompt, false, 64u, &m4k_off);
                auto ids4k_df  = run_tp2_prompt(long_prompt, true,  64u, &m4k_df);
                std::printf("[mg_gpu] TP=2 4K (%zu prompt): off pf=%.1fms (%.0f tok/s) dec=%.1f tok/s | "
                            "df15 pf=%.1fms (%.0f tok/s) dec=%.1f tok/s (acc=%u/%u)\n",
                            long_prompt.size(),
                            m4k_off.prompt_ms, 1000.0 * long_prompt.size() / std::max(1e-3, m4k_off.prompt_ms),
                            1000.0 * ids4k_off.size() / std::max(1e-3, m4k_off.decode_ms),
                            m4k_df.prompt_ms, 1000.0 * long_prompt.size() / std::max(1e-3, m4k_df.prompt_ms),
                            1000.0 * ids4k_df.size() / std::max(1e-3, m4k_df.decode_ms),
                            m4k_df.spec_accepted, m4k_df.spec_proposed);
                CHECK(ids4k_off == ids4k_df);
                CHECK(m4k_df.spec_accepted > 0u);
            }
            eng2->stop();
        }
    }
}

} // namespace

int main() {
    std::unique_ptr<HipDevice> dev;
    Status st = HipDevice::create(0, 64ULL << 20, &dev);
    if (!st.ok()) {
        std::printf("[mg_gpu] HipDevice::create failed: %s\n", st.message.c_str());
        CHECK_OK(st);
        return finish("test_muse_glimmer_kernels_gpu");
    }
    std::printf("[mg_gpu] Device 0: %s (%s, %.1f GiB)\n",
                dev->caps().name.c_str(), dev->caps().gcn_arch_name.c_str(),
                double(dev->caps().total_global_mem_bytes) / double(1ULL << 30));

    test_target_kernels(*dev);
    test_dflash_kernels(*dev);
    test_phase3_kernels(*dev);
    test_w7_fused_gemv(*dev);
    test_w7_ar_norm(*dev);
    test_c2r1_splitk_and_prefill_p2p(*dev);
    test_w7_fp8_prefill(*dev);
    test_c2r2_sk2(*dev);
    test_c2r2_gqa_prefill(*dev);
    test_c2r2_fp8_attn_proj(*dev);
    test_real_checkpoint_if_configured();

    return finish("test_muse_glimmer_kernels_gpu");
}
