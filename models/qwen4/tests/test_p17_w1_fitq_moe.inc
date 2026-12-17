// models/qwen4/tests/test_p17_w1_fitq_moe.inc — [p17w1] FITQ MoE / Dense P17 A/B 0-bit-diff property tests (gfx1201).
//
// NOT a standalone TU: `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (after the
// `test_p16_*.inc` includes, before `main`), so it reuses that file's harness (`gpu`, `dalloc`, `dup`, `dl`, `sync`,
// `Rng`, `rand_bf16`, `rand_u32`, `f2h_pos`, `check_bits`, `CHECK`). The owner of that file must add:
//     #include "test_p17_w1_fitq_moe.inc"          (next to `test_p16_w16_dec_fuse.inc`)
//     test_p17_w1_fitq_moe_property();             (in `main`, after the other FITQ property tests)
//
// Every check runs the SAME launcher twice in one process, once with the P17 path forced OFF (pre-P17 reference) and
// once forced ON, via the test-only overrides declared in `fitq_launchers.hpp`, and compares the raw output BITS:
//   [p17w1-1] `MAGNETO_FITQ_MOE_T46_PF_P17`: tiled BM = 64 prefill MoE `w13` (mid_a8 / mid_amax / mid_suma) and `w2`
//             (y_pair bf16), mixed / all-t4 / all-t6 / all-7-codes expert slabs, I = 256 / 512, T in {1,16,17,64,200,1024}.
//             Only the BM = 64 paths differ between OFF and ON: `w13` reaches BM = 64 when `T >= 1024` or
//             `T * 8 >= 32 * E` (E = 32 => T = 200, 1024); `w2` when `max_rows_per_expert > 16` (T = 17..1024).
//             The smaller T values run the unchanged BM = 16 / BM = 32 kernels in both modes (identity sanity checks).
//             The FP32-atomic w2 variant (`MAGNETO_FITQ_MOE_ATOMIC_W2=1`, opt-in) is intentionally NOT split => untested here.
//   [p17w1-2] `MAGNETO_FITQ_DEC_NT_P17`: decode split-K het MoE `w13` + `w2` combine (mixed / t4 / t6 / all codes), R = 1..5.
//   [p17w1-3] `MAGNETO_FITQ_P8_R128_P17`: dense `rot_in == 128` rotate+A8 (a8 / amax / suma) for K = 128..4096, plus the
//             Plain8 dense SIMT GEMV on top of it with `rot_out` in {1, 128} (BF16 output).
// (No test / no flag for `MAGNETO_FITQ_FWHT2048_8K_P17`: `k_fitq_rotate_quant_a8_fast2048` in moe_fitq.hip ALREADY uses
//  `float s_buf[8][256]` = 8 KiB of LDS with in-register WHT stages, so the "16 KiB -> 8 KiB" premise does not apply;
//  nothing was changed there. See the p17w1 report.)

constexpr float kP17w1Units[kFitqNumCodeTypes] = {0.0188f, 0.0205f, 0.0209f, 0.1455f, 0.1202f, 0.0330f, 0.0368f};
constexpr FitqCodeType kP17w1Codes[kFitqNumCodeTypes] = {FitqCodeType::T2, FitqCodeType::T2P5, FitqCodeType::T3,
                                                         FitqCodeType::T3P5, FitqCodeType::T4, FitqCodeType::T5,
                                                         FitqCodeType::T6};

// Code-type layout of an expert slab: 0 = t4/t6 interleaved with other codes, 1 = all t4, 2 = all t6, 3 = all 7 codes.
inline uint32_t p17w1_ct_for(uint32_t e, uint32_t layout) {
    static constexpr uint32_t kMixed[8] = {4u, 6u, 4u, 2u, 6u, 5u, 0u, 3u};
    switch (layout) {
        case 1u:  return 4u;
        case 2u:  return 6u;
        case 3u:  return e % 7u;
        default:  return kMixed[e & 7u];
    }
}

// Random expert slabs (`w13 [2I, H]` + `w2 [H, I]` per expert) + per-row scales + sign tables, uploaded once.
struct P17w1Experts {
    uint32_t E = 0u, H = 0u, I = 0u, mask13 = 0u, mask2 = 0u;
    DeviceBuffer d_s13, d_s2, d_d13, d_d2, d_sr13, d_sr2, d_sin13, d_os13, d_sin2, d_os2;
};

inline P17w1Experts p17w1_make_experts(Rng& r, uint32_t E, uint32_t H, uint32_t I, uint32_t layout) {
    namespace fk = magneto::kernels;
    P17w1Experts X;
    X.E = E; X.H = H; X.I = I;
    std::vector<uint32_t> slab13, slab2;
    std::vector<fk::FitqExpertDesc> d13(E), d2(E);
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t c13 = p17w1_ct_for(e, layout), c2 = p17w1_ct_for(e + 3u, layout);
        while (slab13.size() % 16u != 0u) slab13.push_back(0u);
        while (slab2.size() % 16u != 0u) slab2.push_back(0u);
        d13[e] = {slab13.size(), kP17w1Units[c13], c13};
        d2[e]  = {slab2.size(), kP17w1Units[c2], c2};
        X.mask13 |= 1u << c13;
        X.mask2  |= 1u << c2;
        for (size_t i = 0; i < size_t(2u * I / 16u) * (H / 16u) * fitq_code_spec(kP17w1Codes[c13])->W; ++i)
            slab13.push_back(rand_u32(r));
        for (size_t i = 0; i < size_t(H / 16u) * (I / 16u) * fitq_code_spec(kP17w1Codes[c2])->W; ++i)
            slab2.push_back(rand_u32(r));
    }
    std::vector<uint16_t> sr13(size_t(E) * 2u * I), sr2(size_t(E) * H);
    for (auto& v : sr13) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    for (auto& v : sr2) v = f2h_pos(0.05f + 0.20f * static_cast<float>(r.uni()));
    std::vector<uint32_t> sin13(H / 32u), os13(size_t(E) * (2u * I / 32u)), sin2(size_t(E) * (I / 32u)),
        os2(size_t(E) * (H / 32u));
    for (auto& w : sin13) w = rand_u32(r);
    for (auto& w : os13) w = rand_u32(r);
    for (auto& w : sin2) w = rand_u32(r);
    for (auto& w : os2) w = rand_u32(r);
    X.d_s13 = dup(slab13); X.d_s2 = dup(slab2); X.d_d13 = dup(d13); X.d_d2 = dup(d2);
    X.d_sr13 = dup(sr13); X.d_sr2 = dup(sr2); X.d_sin13 = dup(sin13); X.d_os13 = dup(os13);
    X.d_sin2 = dup(sin2); X.d_os2 = dup(os2);
    return X;
}

// [p17w1-1] Tiled prefill het MoE: `MAGNETO_FITQ_MOE_T46_PF_P17` OFF vs ON, bitwise.
void p17w1_prefill_t46_case(uint32_t I, uint32_t layout) {
    namespace fk = magneto::kernels;
    constexpr uint32_t E = 32u, topk = 8u, H = 512u, rot_in = 512u, rot_out = 128u, w2_rot_in = 256u;
    Rng r(0x17A10000ULL + uint64_t(I) * 16u + layout);
    P17w1Experts X = p17w1_make_experts(r, E, H, I, layout);
    void* st = gpu.st->native_handle();
    const auto* p13 = static_cast<const fk::FitqExpertDesc*>(X.d_d13.dev_ptr());
    const auto* p2  = static_cast<const fk::FitqExpertDesc*>(X.d_d2.dev_ptr());

    for (const uint32_t T : {1u, 16u, 17u, 64u, 200u, 1024u}) {
        const uint32_t P = T * topk;
        const auto     x = rand_bf16(r, size_t(T) * H, 1.0);
        std::vector<int32_t> eids(P);
        std::vector<float>   ewts(P);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < topk; ++k) {
                eids[t * topk + k] = int32_t((t * 7u + k * 5u + (t >> 3)) % 24u);  // distinct per token; experts 24..31 empty
                ewts[t * topk + k] = 0.125f + 0.01f * float(k);
            }
        }
        auto d_x = dup(x), d_eids = dup(eids), d_ewts = dup(ewts);
        auto d_a = dalloc(size_t(T) * H), d_amax = dalloc(T * 4u), d_suma = dalloc(T * 4u);
        auto d_as = dalloc(size_t(P) * H), d_amaxs = dalloc(P * 4u), d_sumas = dalloc(P * 4u), d_wts = dalloc(P * 4u);
        auto d_cnt = dalloc(E * 4u), d_off = dalloc((E + 1u) * 4u), d_pos = dalloc(P * 4u), d_src = dalloc(P * 4u);
        auto d_mid = dalloc(size_t(P) * I * 2u);
        auto d_tile = dalloc(fk::fitq_moe_tile_ws_bytes(P, E));
        DeviceBuffer d_mid8[2], d_midmax[2], d_midsum[2], d_y[2];
        for (int v = 0; v < 2; ++v) {
            d_mid8[v] = dalloc(size_t(P) * I);
            d_midmax[v] = dalloc(P * 4u);
            d_midsum[v] = dalloc(P * 4u);
            d_y[v] = dalloc(size_t(P) * H * 2u);
        }

        fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), X.d_sin13.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                        d_suma.dev_ptr(), T, H, rot_in);
        fk::launch_fitq_moe_group_prep(st, d_eids.dev_ptr(), d_cnt.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                       d_src.dev_ptr(), T, E, topk);
        fk::launch_fitq_moe_gather_a8(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_ewts.dev_ptr(),
                                      d_src.dev_ptr(), d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                      d_wts.dev_ptr(), P, topk, H);
        fk::FitqMoeParams mp{};
        mp.num_rows = T; mp.num_experts = E; mp.topk = topk; mp.hidden_size = H; mp.inter_size = I;
        mp.rot_in = rot_in; mp.rot_out = rot_out; mp.activation = fk::FitqMoeActivation::SiluSwiglu;

        for (int v = 0; v < 2; ++v) {
            fk::fitq_set_t46_pf_p17_override_for_test(v);  // 0 = pre-P17 single launch, 1 = {all-but-t4/t6, t4, t6}
            fk::launch_fitq_moe_w13_het_a8_wmma_tiled(st, d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                                      d_wts.dev_ptr(), d_off.dev_ptr(), X.d_s13.dev_ptr(), p13,
                                                      X.d_sr13.dev_ptr(), X.d_os13.dev_ptr(), X.d_sin2.dev_ptr(),
                                                      w2_rot_in, d_tile.dev_ptr(), d_mid.dev_ptr(),
                                                      d_mid8[v].dev_ptr(), d_midmax[v].dev_ptr(),
                                                      d_midsum[v].dev_ptr(), P, T, mp);
            fk::launch_fitq_moe_w2_het_a8_wmma_tiled(st, d_mid8[v].dev_ptr(), d_midmax[v].dev_ptr(),
                                                     d_midsum[v].dev_ptr(), d_off.dev_ptr(), X.d_s2.dev_ptr(), p2,
                                                     X.d_sr2.dev_ptr(), X.d_os2.dev_ptr(), d_tile.dev_ptr(),
                                                     d_y[v].dev_ptr(), P, T, mp);
        }
        fk::fitq_set_t46_pf_p17_override_for_test(-1);
        sync();

        const std::string tag = "p17w1 t46 prefill I=" + std::to_string(I) + " layout=" + std::to_string(layout) +
                                " T=" + std::to_string(T);
        check_bits((tag + " mid_a8").c_str(), dl<int8_t>(d_mid8[1].view(), size_t(P) * I).data(),
                   dl<int8_t>(d_mid8[0].view(), size_t(P) * I).data(), size_t(P) * I);
        check_bits((tag + " mid_amax").c_str(), dl<float>(d_midmax[1].view(), P).data(),
                   dl<float>(d_midmax[0].view(), P).data(), size_t(P) * 4u);
        check_bits((tag + " mid_suma").c_str(), dl<int32_t>(d_midsum[1].view(), P).data(),
                   dl<int32_t>(d_midsum[0].view(), P).data(), size_t(P) * 4u);
        check_bits((tag + " y_pair").c_str(), dl<uint16_t>(d_y[1].view(), size_t(P) * H).data(),
                   dl<uint16_t>(d_y[0].view(), size_t(P) * H).data(), size_t(P) * H * 2u);
    }
}

// [p17w1-2] Decode split-K het MoE (`w13` split-K p1 -> p2 quant, `w2` split-K p1 -> p2 combine): NT loads OFF vs ON.
void p17w1_decode_nt_case(uint32_t I, uint32_t layout) {
    namespace fk = magneto::kernels;
    constexpr uint32_t E = 16u, topk = 8u, H = 2048u, rot_in = 2048u, rot_out = 128u, w2_rot_in = 256u;
    Rng r(0x17B10000ULL + uint64_t(I) * 16u + layout);
    P17w1Experts X = p17w1_make_experts(r, E, H, I, layout);
    void* st = gpu.st->native_handle();
    const auto* p13 = static_cast<const fk::FitqExpertDesc*>(X.d_d13.dev_ptr());
    const auto* p2  = static_cast<const fk::FitqExpertDesc*>(X.d_d2.dev_ptr());

    for (const uint32_t R : {1u, 2u, 3u, 5u}) {
        const uint32_t P = R * topk;
        const auto     x = rand_bf16(r, size_t(R) * H, 1.0);
        std::vector<int32_t> eids(P);
        std::vector<float>   ewts(P);
        for (uint32_t t = 0; t < R; ++t) {
            for (uint32_t k = 0; k < topk; ++k) {
                eids[t * topk + k] = int32_t((t * 3u + k * 2u) % E);  // 8 distinct experts per row
                ewts[t * topk + k] = 0.20f - 0.015f * float(k);
            }
        }
        auto d_x = dup(x), d_eids = dup(eids), d_ewts = dup(ewts);
        auto d_a = dalloc(size_t(R) * H), d_amax = dalloc(R * 4u), d_suma = dalloc(R * 4u);
        auto d_mid = dalloc(size_t(P) * I * 2u);
        auto d_ws1 = dalloc(size_t(16u) * P * H * 4u), d_ws2 = dalloc(size_t(16u) * P * H * 4u);
        DeviceBuffer d_mid8[2], d_midmax[2], d_midsum[2], d_out[2];
        for (int v = 0; v < 2; ++v) {
            d_mid8[v] = dalloc(size_t(P) * I);
            d_midmax[v] = dalloc(P * 4u);
            d_midsum[v] = dalloc(P * 4u);
            d_out[v] = dalloc(size_t(R) * H * 2u);
        }
        fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), X.d_sin13.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                        d_suma.dev_ptr(), R, H, rot_in);
        fk::FitqMoeParams mp{};
        mp.num_rows = R; mp.num_experts = E; mp.topk = topk; mp.hidden_size = H; mp.inter_size = I;
        mp.rot_in = rot_in; mp.rot_out = rot_out; mp.activation = fk::FitqMoeActivation::SiluSwiglu;

        for (int v = 0; v < 2; ++v) {
            fk::fitq_set_dec_nt_p17_override_for_test(v);  // 0 = temporal weight loads, 1 = non-temporal
            fk::launch_fitq_moe_w13_het_a8_simt(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(),
                                                d_eids.dev_ptr(), d_ewts.dev_ptr(), X.d_s13.dev_ptr(), p13, X.mask13,
                                                X.d_sr13.dev_ptr(), X.d_os13.dev_ptr(), X.d_sin2.dev_ptr(), w2_rot_in,
                                                d_mid.dev_ptr(), d_mid8[v].dev_ptr(), d_midmax[v].dev_ptr(),
                                                d_midsum[v].dev_ptr(), mp, d_ws1.dev_ptr());
            fk::launch_fitq_moe_w2_het_a8_simt_combine(st, d_mid8[v].dev_ptr(), d_midmax[v].dev_ptr(),
                                                       d_midsum[v].dev_ptr(), d_eids.dev_ptr(), X.d_s2.dev_ptr(), p2,
                                                       X.mask2, X.d_sr2.dev_ptr(), X.d_os2.dev_ptr(), d_ws2.dev_ptr(),
                                                       d_out[v].dev_ptr(), mp, false);
        }
        fk::fitq_set_dec_nt_p17_override_for_test(-1);
        sync();

        const std::string tag = "p17w1 dec_nt I=" + std::to_string(I) + " layout=" + std::to_string(layout) +
                                " R=" + std::to_string(R);
        check_bits((tag + " mid_a8").c_str(), dl<int8_t>(d_mid8[1].view(), size_t(P) * I).data(),
                   dl<int8_t>(d_mid8[0].view(), size_t(P) * I).data(), size_t(P) * I);
        check_bits((tag + " mid_amax").c_str(), dl<float>(d_midmax[1].view(), P).data(),
                   dl<float>(d_midmax[0].view(), P).data(), size_t(P) * 4u);
        check_bits((tag + " mid_suma").c_str(), dl<int32_t>(d_midsum[1].view(), P).data(),
                   dl<int32_t>(d_midsum[0].view(), P).data(), size_t(P) * 4u);
        check_bits((tag + " out").c_str(), dl<uint16_t>(d_out[1].view(), size_t(R) * H).data(),
                   dl<uint16_t>(d_out[0].view(), size_t(R) * H).data(), size_t(R) * H * 2u);
    }
}

// [p17w1-3a] Dense `rot_in == 128` rotate + A8 quantizer: `MAGNETO_FITQ_P8_R128_P17` OFF (generic LDS) vs ON.
void p17w1_rot128_case(uint32_t K, uint32_t M) {
    namespace fk = magneto::kernels;
    Rng r(0x17C10000ULL + uint64_t(K) * 64u + M);
    void* st = gpu.st->native_handle();
    auto x = rand_bf16(r, size_t(M) * K, 2.0);
    if (M > 1u) {
        for (uint32_t i = 0; i < K; ++i) x[size_t(K) + i] = 0u;  // all-zero row: amax == 1e-8 floor
    }
    std::vector<uint32_t> sin((K + 31u) / 32u);
    for (auto& w : sin) w = rand_u32(r);
    auto d_x = dup(x), d_sin = dup(sin);
    DeviceBuffer d_a[2], d_amax[2], d_suma[2];
    for (int v = 0; v < 2; ++v) {
        d_a[v] = dalloc(size_t(M) * K);
        d_amax[v] = dalloc(M * 4u);
        d_suma[v] = dalloc(M * 4u);
        fk::fitq_set_p8_r128_p17_override_for_test(v);
        fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin.dev_ptr(), d_a[v].dev_ptr(), d_amax[v].dev_ptr(),
                                        d_suma[v].dev_ptr(), M, K, 128u);
    }
    fk::fitq_set_p8_r128_p17_override_for_test(-1);
    sync();
    const std::string tag = "p17w1 rot128 K=" + std::to_string(K) + " M=" + std::to_string(M);
    check_bits((tag + " a8").c_str(), dl<int8_t>(d_a[1].view(), size_t(M) * K).data(),
               dl<int8_t>(d_a[0].view(), size_t(M) * K).data(), size_t(M) * K);
    check_bits((tag + " amax").c_str(), dl<float>(d_amax[1].view(), M).data(),
               dl<float>(d_amax[0].view(), M).data(), size_t(M) * 4u);
    check_bits((tag + " suma").c_str(), dl<int32_t>(d_suma[1].view(), M).data(),
               dl<int32_t>(d_suma[0].view(), M).data(), size_t(M) * 4u);
}

// [p17w1-3b] Plain8 trunk GEMV (`rot_in == 128`, `rot_out` in {1, 128}) on top of the P17 rotation, BF16 output.
void p17w1_plain8_r128_case(uint32_t K, uint32_t M) {
    namespace fk = magneto::kernels;
    constexpr uint32_t N = 2048u;
    Rng r(0x17D10000ULL + uint64_t(K) * 64u + M);
    void* st = gpu.st->native_handle();
    std::vector<uint8_t>  w(size_t(N) * K);
    std::vector<uint16_t> sr(N);
    std::vector<uint32_t> os(N / 32u), sin(K / 32u);
    for (auto& b : w) b = static_cast<uint8_t>(r.u64() >> 24);
    for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
    for (auto& v : os) v = rand_u32(r);
    for (auto& v : sin) v = rand_u32(r);
    auto d_w = dup(w), d_sr = dup(sr), d_os = dup(os), d_sin = dup(sin);
    const auto x = rand_bf16(r, size_t(M) * K, 1.0);
    auto d_x = dup(x);
    for (const uint32_t rot_out : {1u, 128u}) {
        DeviceBuffer d_a[2], d_amax[2], d_suma[2], d_y[2];
        for (int v = 0; v < 2; ++v) {
            d_a[v] = dalloc(size_t(M) * K);
            d_amax[v] = dalloc(M * 4u);
            d_suma[v] = dalloc(M * 4u);
            d_y[v] = dalloc(size_t(M) * N * 2u);
            fk::fitq_set_p8_r128_p17_override_for_test(v);
            fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), d_sin.dev_ptr(), d_a[v].dev_ptr(), d_amax[v].dev_ptr(),
                                            d_suma[v].dev_ptr(), M, K, 128u);
            fk::FitqDenseParams dp{};
            dp.M = M; dp.N = N; dp.K = K; dp.rot_in = 128u; dp.rot_out = rot_out;
            dp.kind = FitqStorageKind::Plain8; dp.out_is_f32 = false;
            fk::launch_fitq_dense_a8_simt(st, d_a[v].dev_ptr(), d_amax[v].dev_ptr(), d_suma[v].dev_ptr(),
                                          d_w.dev_ptr(), d_sr.dev_ptr(), rot_out > 1u ? d_os.dev_ptr() : nullptr,
                                          d_y[v].dev_ptr(), dp, nullptr);
        }
        fk::fitq_set_p8_r128_p17_override_for_test(-1);
        sync();
        const std::string tag = "p17w1 plain8 r128 K=" + std::to_string(K) + " M=" + std::to_string(M) +
                                " rot_out=" + std::to_string(rot_out);
        check_bits((tag + " y").c_str(), dl<uint16_t>(d_y[1].view(), size_t(M) * N).data(),
                   dl<uint16_t>(d_y[0].view(), size_t(M) * N).data(), size_t(M) * N * 2u);
    }
}

void test_p17_w1_fitq_moe_property() {
    std::printf("[p17w1] FITQ MoE / Dense P17: t4+t6 prefill split, decode NT loads, rot_in=128 dense (A/B 0-bit-diff)\n");
    for (const uint32_t I : {256u, 512u}) {
        for (uint32_t layout = 0u; layout < 4u; ++layout) p17w1_prefill_t46_case(I, layout);
    }
    for (const uint32_t I : {256u, 512u}) {
        for (uint32_t layout = 0u; layout < 4u; ++layout) p17w1_decode_nt_case(I, layout);
    }
    for (const uint32_t K : {128u, 1024u, 1152u, 2048u, 3072u, 4096u}) {
        for (const uint32_t M : {1u, 7u, 33u}) p17w1_rot128_case(K, M);
    }
    for (const uint32_t K : {2048u, 4096u}) {
        for (const uint32_t M : {1u, 4u, 16u}) p17w1_plain8_r128_case(K, M);
    }
}
