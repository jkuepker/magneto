// src/kernels/fitq_bench.cpp — Standalone R9700 (`gfx1201`) FITQ v1.0 GPU Microbenchmark Runner
//
// Measures real GPU-side `HipEvent` throughput across all 7 FITQ code types (`t2`..`t6`) + `plain8`:
//   1. Dense GEMV (`M = 1`, `v_dot4_i32_iu8`) & Dense INT8 WMMA (`M = 1024, 4096`, `v_wmma_i32_16x16x16_iu8`)
//      on Inkling-2-Mini shapes (`8608x2304` in_proj, `4096x4096` square, `2304x3072` wo_proj).
//   2. Inkling-2-Mini MoE (`E = 128, topk = 8, H = 2304, I = 1152`):
//      - `R = 1` single-stream decode (`w13 + SiTU + w2 R_in + w2`) -> ms/visit, GB/s, projected 48-visit MoE ms
//      - `T = 1024` & `T = 4096` grouped INT8 WMMA prefill -> ms/visit, effective INT8 TOPS, projected 48-visit MoE tok/s

#include "fitq_launchers.hpp"
#include "inkling2/constants.hpp"
#include "magneto/fitq.hpp"
#include "magneto/hip_ctx.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

namespace magneto {

namespace {

using namespace magneto::kernels;

struct BenchCode {
    FitqStorageKind kind;
    FitqCodeType    code;
    const char*     name;
    double          bpw;
    float           unit;
};

constexpr BenchCode kBenchCodes[] = {
    {FitqStorageKind::Packed, FitqCodeType::T2,   "t2",     2.0, 0.01878815f},
    {FitqStorageKind::Packed, FitqCodeType::T2P5, "t2p5",   2.5, 0.020539405f},
    {FitqStorageKind::Packed, FitqCodeType::T3,   "t3",     3.0, 0.020899745f},
    {FitqStorageKind::Packed, FitqCodeType::T3P5, "t3p5",   3.5, 0.14546478f},
    {FitqStorageKind::Packed, FitqCodeType::T4,   "t4",     4.0, 0.12019884f},
    {FitqStorageKind::Packed, FitqCodeType::T5,   "t5",     5.0, 0.03301749f},
    {FitqStorageKind::Packed, FitqCodeType::T6,   "t6",     6.0, 0.03677842f},
    {FitqStorageKind::Plain8, FitqCodeType::T2,   "plain8", 8.0, 1.0f},
};

template <typename Fn>
float time_gpu_ms(HipDevice& dev, int warmup, int iters, Fn&& fn) {
    HipStream& s = dev.compute_stream();
    for (int i = 0; i < warmup; ++i) fn(s.native_handle());
    s.synchronize();

    std::unique_ptr<HipEvent> ev0, ev1;
    HipEvent::create(true, &ev0);
    HipEvent::create(true, &ev1);
    s.record_event(*ev0);
    for (int i = 0; i < iters; ++i) fn(s.native_handle());
    s.record_event(*ev1);
    ev1->synchronize();
    float ms = 0.0f;
    HipEvent::elapsed_ms(*ev0, *ev1, &ms);
    return ms / static_cast<float>(iters);
}

DeviceBuffer alloc_random_u32(HipDevice& dev, size_t bytes, uint32_t seed) {
    DeviceBuffer buf;
    Status st = dev.alloc_device(std::max<size_t>(bytes, 16u), &buf);
    if (!st.ok()) throw std::runtime_error("alloc_device failed: " + st.message);
    std::vector<uint32_t> host((bytes + 3u) / 4u);
    std::mt19937 rng(seed);
    for (auto& w : host) w = rng();
    dev.compute_stream().upload_sync(host.data(), buf.view(0, bytes), bytes);
    return buf;
}

DeviceBuffer alloc_const_f16(HipDevice& dev, size_t elems, uint16_t val) {
    DeviceBuffer buf;
    const size_t bytes = std::max<size_t>(elems * 2u, 16u);
    dev.alloc_device(bytes, &buf);
    std::vector<uint16_t> host(elems, val);
    dev.compute_stream().upload_sync(host.data(), buf.view(0, elems * 2u), elems * 2u);
    return buf;
}

} // namespace

int run_fitq_gpu_benchmark(int32_t device_id) {
    std::unique_ptr<HipDevice> dev_ptr;
    Status st = HipDevice::create(device_id, kDefaultPinnedCapBytes, &dev_ptr);
    if (!st.ok() || !dev_ptr) {
        std::cerr << "FITQ bench: HipDevice::create failed: " << st.message << "\n";
        return 1;
    }
    HipDevice& dev = *dev_ptr;
    std::cout << "=== FITQ v1.0 GPU Benchmark on " << dev.caps().name
              << " (" << dev.caps().gcn_arch_name << ", "
              << dev.caps().multi_processor_count << " CUs) ===\n\n";

    // ------------------------------------------------------------------------
    // Part 1: Dense GEMV (M=1, v_dot4_i32_iu8) & INT8 WMMA GEMM (M=1024, 4096)
    // Shape: 8608 x 2304 (Inkling-2-Mini in_proj) and 4096 x 4096 (square roofline)
    // ------------------------------------------------------------------------
    const uint32_t N_sq = 4096, K_sq = 4096;
    const uint32_t M_max = 4096;

    DeviceBuffer d_x_bf16 = alloc_const_f16(dev, static_cast<size_t>(M_max) * K_sq, 0x3C00u);
    DeviceBuffer d_sin    = alloc_random_u32(dev, (K_sq / 32u) * 4u, 11u);
    DeviceBuffer d_os     = alloc_random_u32(dev, (N_sq / 32u) * 4u, 22u);
    DeviceBuffer d_sr     = alloc_const_f16(dev, N_sq, 0x3555u);
    // Max weight buffer size: plain8 4096x4096 = 16 MiB (reused for all code types!)
    DeviceBuffer d_w_sq   = alloc_random_u32(dev, static_cast<size_t>(N_sq) * K_sq, 33u);

    DeviceBuffer d_a8, d_amax, d_suma, d_y;
    dev.alloc_device(static_cast<size_t>(M_max) * K_sq, &d_a8);
    dev.alloc_device(M_max * 4u, &d_amax);
    dev.alloc_device(M_max * 4u, &d_suma);
    dev.alloc_device(static_cast<size_t>(M_max) * N_sq * 2u, &d_y);

    // Pre-quantize input activations once
    launch_fitq_rotate_quant_a8(dev.compute_stream().native_handle(),
                                d_x_bf16.dev_ptr(), d_sin.dev_ptr(),
                                d_a8.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                M_max, K_sq, 128u);
    dev.compute_stream().synchronize();

    const float rot_quant_1_ms = time_gpu_ms(dev, 5, 50, [&](void* s) {
        launch_fitq_rotate_quant_a8(s, d_x_bf16.dev_ptr(), d_sin.dev_ptr(),
                                    d_a8.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                    1u, 2304u, 256u);
    });
    const float rot_quant_4096_ms = time_gpu_ms(dev, 3, 20, [&](void* s) {
        launch_fitq_rotate_quant_a8(s, d_x_bf16.dev_ptr(), d_sin.dev_ptr(),
                                    d_a8.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                    4096u, 2304u, 256u);
    });
    std::cout << "[R_in + A8 Quant (K=2304, rot_in=256)]  M=1: " << std::fixed << std::setprecision(3)
              << (rot_quant_1_ms * 1000.0f) << " us   M=4096: " << rot_quant_4096_ms << " ms\n\n";

    std::cout << "1) Dense 4096x4096 (rot_out=128) — SIMT M=1 (`v_dot4_i32_iu8`) & INT8 WMMA M=4096 (`v_wmma_i32_16x16x16_iu8`):\n";
    std::cout << "   Code    bpw   WeightMB   M=1 SIMT (us | eff GB/s)   M=1024 WMMA (ms | TOPS)   M=4096 WMMA (ms | TOPS)\n";
    std::cout << "   ------  ---   --------   ------------------------   -----------------------   -----------------------\n";

    for (const auto& bc : kBenchCodes) {
        const double w_bytes = (bc.kind == FitqStorageKind::Plain8)
            ? static_cast<double>(N_sq) * K_sq
            : static_cast<double>(N_sq / 16u) * (K_sq / 16u) * fitq_code_spec(bc.code)->W * 4.0;
        FitqDenseParams dp;
        dp.N = N_sq; dp.K = K_sq; dp.rot_in = 128u; dp.rot_out = 128u;
        dp.unit = bc.unit; dp.kind = bc.kind; dp.code = bc.code;

        dp.M = 1u;
        const float t1_ms = time_gpu_ms(dev, 5, 50, [&](void* s) {
            launch_fitq_dense_a8_simt(s, d_a8.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                      d_w_sq.dev_ptr(), d_sr.dev_ptr(), d_os.dev_ptr(),
                                      d_y.dev_ptr(), dp);
        });
        const double gb_s_1 = (w_bytes / 1e9) / (t1_ms / 1e3);

        dp.M = 1024u;
        const float t1k_ms = time_gpu_ms(dev, 3, 20, [&](void* s) {
            launch_fitq_dense_a8_wmma(s, d_a8.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                      d_w_sq.dev_ptr(), d_sr.dev_ptr(), d_os.dev_ptr(),
                                      d_y.dev_ptr(), dp);
        });
        const double tops_1k = (2.0 * 1024.0 * N_sq * K_sq / 1e12) / (t1k_ms / 1e3);

        dp.M = 4096u;
        const float t4k_ms = time_gpu_ms(dev, 3, 15, [&](void* s) {
            launch_fitq_dense_a8_wmma(s, d_a8.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                      d_w_sq.dev_ptr(), d_sr.dev_ptr(), d_os.dev_ptr(),
                                      d_y.dev_ptr(), dp);
        });
        const double tops_4k = (2.0 * 4096.0 * N_sq * K_sq / 1e12) / (t4k_ms / 1e3);

        std::printf("   %-6s  %3.1f   %7.2f MB   %6.1f us | %6.1f GB/s   %6.3f ms | %6.1f TOPS   %6.3f ms | %6.1f TOPS\n",
                    bc.name, bc.bpw, w_bytes / (1024.0 * 1024.0),
                    t1_ms * 1000.0f, gb_s_1, t1k_ms, tops_1k, t4k_ms, tops_4k);
    }

    // ------------------------------------------------------------------------
    // Part 2: Inkling-2-Mini MoE Shape (`E = 128, topk = 8, H = 2304, I = 1152`)
    //   - Single-token decode `R = 1` (8 active experts, w13 + SiTU + w2 R_in + w2)
    //   - Prefill `T = 4096` (32,768 pairs -> 256 pairs/expert balanced)
    // ------------------------------------------------------------------------
    const uint32_t E = 128u, topk = 8u, H = 2304u, I = 1152u;
    const uint32_t T_pf = 4096u;
    const uint32_t total_pairs_pf = T_pf * topk; // 32768
    const uint32_t per_exp_pf     = total_pairs_pf / E; // 256

    // Allocate 1 MoE layer's weights for the largest code type (t6: 6 bpw -> w13=509 MB, w2=255 MB -> 764 MB total)
    const size_t max_w13_bytes = static_cast<size_t>(E) * (2u * I / 16u) * (H / 16u) * 48u * 4u;
    const size_t max_w2_bytes  = static_cast<size_t>(E) * (H / 16u) * (I / 16u) * 48u * 4u;
    DeviceBuffer d_w13    = alloc_random_u32(dev, max_w13_bytes, 101u);
    DeviceBuffer d_w2     = alloc_random_u32(dev, max_w2_bytes, 202u);
    DeviceBuffer d_w13_sr = alloc_const_f16(dev, static_cast<size_t>(E) * 2u * I, 0x3555u);
    DeviceBuffer d_w2_sr  = alloc_const_f16(dev, static_cast<size_t>(E) * H, 0x3555u);
    DeviceBuffer d_w13_os = alloc_random_u32(dev, static_cast<size_t>(E) * ((2u * I + 31u) / 32u) * 4u, 303u);
    DeviceBuffer d_w2_sin = alloc_random_u32(dev, static_cast<size_t>(E) * ((I + 31u) / 32u) * 4u, 404u);
    DeviceBuffer d_w2_os  = alloc_random_u32(dev, static_cast<size_t>(E) * ((H + 31u) / 32u) * 4u, 505u);

    // Balanced routing tables for R=1 and T=4096
    std::vector<int32_t> h_eids_r1(topk);
    std::vector<float>   h_ewts_r1(topk, 0.125f);
    for (uint32_t k = 0; k < topk; ++k) h_eids_r1[k] = static_cast<int32_t>(k * 16u);
    DeviceBuffer d_eids_r1, d_ewts_r1;
    dev.alloc_device(topk * 4u, &d_eids_r1);
    dev.alloc_device(topk * 4u, &d_ewts_r1);
    dev.compute_stream().upload_sync(h_eids_r1.data(), d_eids_r1.view(0, topk * 4u), topk * 4u);
    dev.compute_stream().upload_sync(h_ewts_r1.data(), d_ewts_r1.view(0, topk * 4u), topk * 4u);

    std::vector<int32_t> h_off(E + 1u);
    for (uint32_t e = 0; e <= E; ++e) h_off[e] = static_cast<int32_t>(e * per_exp_pf);
    DeviceBuffer d_off;
    dev.alloc_device((E + 1u) * 4u, &d_off);
    dev.compute_stream().upload_sync(h_off.data(), d_off.view(0, (E + 1u) * 4u), (E + 1u) * 4u);

    DeviceBuffer d_as_pf, d_ams_pf, d_sms_pf, d_ws_pf, d_mid_bf16, d_mid_a8, d_mid_am, d_mid_sm, d_yp;
    dev.alloc_device(static_cast<size_t>(total_pairs_pf) * H, &d_as_pf);
    dev.alloc_device(total_pairs_pf * 4u, &d_ams_pf);
    dev.alloc_device(total_pairs_pf * 4u, &d_sms_pf);
    dev.alloc_device(total_pairs_pf * 4u, &d_ws_pf);
    dev.alloc_device(static_cast<size_t>(total_pairs_pf) * I * 2u, &d_mid_bf16);
    dev.alloc_device(static_cast<size_t>(total_pairs_pf) * I, &d_mid_a8);
    dev.alloc_device(total_pairs_pf * 4u, &d_mid_am);
    dev.alloc_device(total_pairs_pf * 4u, &d_mid_sm);
    dev.alloc_device(static_cast<size_t>(total_pairs_pf) * H * 2u, &d_yp);
    {
        std::vector<float> ones(total_pairs_pf, 0.25f);
        std::vector<int32_t> zeros(total_pairs_pf, 0);
        dev.compute_stream().upload_sync(ones.data(), d_ams_pf.view(0, total_pairs_pf * 4u), total_pairs_pf * 4u);
        dev.compute_stream().upload_sync(ones.data(), d_ws_pf.view(0, total_pairs_pf * 4u), total_pairs_pf * 4u);
        dev.compute_stream().upload_sync(zeros.data(), d_sms_pf.view(0, total_pairs_pf * 4u), total_pairs_pf * 4u);
    }

    std::cout << "\n2) Inkling-2-Mini MoE Layer (E=128, topk=8, H=2304, I=1152, rot_out=128, w2_rot_in=128):\n";
    std::cout << "   Code    bpw   24-L MoE GB   R=1 Decode/visit (us | eff GB/s)   T=4096 Prefill/visit (ms | TOPS | 48v tok/s)\n";
    std::cout << "   ------  ---   -----------   --------------------------------   --------------------------------------------\n";

    // Benchmark all 7 trellis code types (`t2`..`t6`) on MoE
    for (int ci = 0; ci < 7; ++ci) {
        const auto& bc = kBenchCodes[ci];
        const FitqCodeSpec* sp = fitq_code_spec(bc.code);
        const double active_w_bytes = static_cast<double>(topk) *
            ((2.0 * I / 16.0) * (H / 16.0) + (H / 16.0) * (I / 16.0)) * sp->W * 4.0;
        const double total_24l_gb = 24.0 * (static_cast<double>(E) / topk) * active_w_bytes / 1e9;

        FitqMoeParams mp;
        mp.num_rows = 1u; mp.num_experts = E; mp.topk = topk;
        mp.hidden_size = H; mp.inter_size = I;
        mp.gate_cap = inkling2::kMlpGateSoftcap; mp.up_cap = inkling2::kMlpUpSoftcap;
        mp.activation = FitqMoeActivation::SituCapped;
        mp.rot_in = 128u; mp.rot_out = 128u; mp.unit = bc.unit;
        mp.kind = bc.kind; mp.code = bc.code;

        const float dec_ms = time_gpu_ms(dev, 5, 40, [&](void* s) {
            launch_fitq_moe_w13_a8_simt(s, d_a8.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                        d_eids_r1.dev_ptr(), d_ewts_r1.dev_ptr(),
                                        d_w13.dev_ptr(), d_w13_sr.dev_ptr(), d_w13_os.dev_ptr(),
                                        d_w2_sin.dev_ptr(), 128u,
                                        d_mid_bf16.dev_ptr(), d_mid_a8.dev_ptr(), d_mid_am.dev_ptr(), d_mid_sm.dev_ptr(),
                                        mp);
            launch_fitq_moe_w2_a8_simt(s, d_mid_a8.dev_ptr(), d_mid_am.dev_ptr(), d_mid_sm.dev_ptr(),
                                       d_eids_r1.dev_ptr(), d_w2.dev_ptr(), d_w2_sr.dev_ptr(), d_w2_os.dev_ptr(),
                                       d_yp.dev_ptr(), mp);
        });
        const double dec_gbs = (active_w_bytes / 1e9) / (dec_ms / 1e3);

        const float pf_ms = time_gpu_ms(dev, 2, 10, [&](void* s) {
            launch_fitq_moe_w13_a8_wmma(s, d_as_pf.dev_ptr(), d_ams_pf.dev_ptr(), d_sms_pf.dev_ptr(), d_ws_pf.dev_ptr(),
                                        d_off.dev_ptr(), d_w13.dev_ptr(), d_w13_sr.dev_ptr(), d_w13_os.dev_ptr(),
                                        d_w2_sin.dev_ptr(), 128u,
                                        d_mid_bf16.dev_ptr(), d_mid_a8.dev_ptr(), d_mid_am.dev_ptr(), d_mid_sm.dev_ptr(),
                                        total_pairs_pf, per_exp_pf, mp);
            launch_fitq_moe_w2_a8_wmma(s, d_mid_a8.dev_ptr(), d_mid_am.dev_ptr(), d_mid_sm.dev_ptr(),
                                       d_off.dev_ptr(), d_w2.dev_ptr(), d_w2_sr.dev_ptr(), d_w2_os.dev_ptr(),
                                       d_yp.dev_ptr(), per_exp_pf, mp);
        });
        // Total FLOPs per visit for MoE w13 + w2: 2 * total_pairs * (2*I*H + H*I) = 6 * total_pairs * H * I
        const double moe_flops = 6.0 * static_cast<double>(total_pairs_pf) * H * I;
        const double pf_tops   = (moe_flops / 1e12) / (pf_ms / 1e3);
        const double pf_48v_tok_s = static_cast<double>(T_pf) / (48.0 * pf_ms / 1e3);

        std::printf("   %-6s  %3.1f   %8.2f GB   %8.1f us | %6.1f GB/s       %6.3f ms | %5.1f TOPS | %7.0f tok/s\n",
                    bc.name, bc.bpw, total_24l_gb,
                    dec_ms * 1000.0f, dec_gbs,
                    pf_ms, pf_tops, pf_48v_tok_s);
    }
    return 0;
}

} // namespace magneto
