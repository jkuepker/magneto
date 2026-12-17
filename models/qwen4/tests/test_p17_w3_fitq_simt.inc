// models/qwen4/tests/test_p17_w3_fitq_simt.inc — [p17w3] FITQ SIMT decode P17 A/B 0-bit-diff property tests (gfx1201).
//
// NOT a standalone TU: `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp`, AFTER
// `test_p17_w1_fitq_moe.inc` and `test_p17_w2_fitq_p2p.inc` (it reuses `P17w1Experts` and `p17w2_make_experts`). The owner of
// that file must add:
//     #include "test_p17_w3_fitq_simt.inc"        (after test_p17_w2_fitq_p2p.inc)
//     test_p17_w3_fitq_simt();                    (in `main`, after the p17w2 tests)
//
//   [p17w3-1] `MAGNETO_FITQ_MOE_T46_SIMT_P17`: decode split-K het MoE `w13` (mid_a8 / mid_amax / mid_suma) + `w2` combine (out)
//             with the t4 / t6 compile-time specialization ON is 0-bit-diff vs the generic 7-way dispatch (override 0), for
//             exact code masks 0x10 (t4), 0x40 (t6), 0x50 (t4+t6), 0x7F (all codes => generic in both modes), R in {1, 2, 4, 5},
//             `I` in {256, 512} (SiLU-SwiGLU rot256 `p2_quant`) and `I = 1152` (SiTU-capped `p2_quant`).
//   [p17w3-2] `MAGNETO_FITQ_P8_FUSED_SK_P17`: dense Plain8 GEMV (`launch_fitq_dense_a8_simt`, caller-zeroed counter tail,
//             `splitk_has_counters`) with the single-launch fused Split-K ON is 0-bit-diff vs OFF (`m1_2row + p2` at `M == 1`,
//             `plain8_splitk_p1 + p2` otherwise; shapes that reach an earlier single-pass kernel are identity checks), for
//             M in {1, 2, 4, 7, 8, 16}, N in {512, 2048, 3456, 8192}, rot_out in {1, 128}, BF16 / F32 output; plus 8 consecutive
//             launches with DIFFERENT activations on ONE never-re-zeroed workspace (counters must self-reset), the counter tail
//             all-zero afterwards, and 4 `hipGraph` replays of the captured fused launch.
//   [p17w3-3] `launch_fitq_swiglu_rot_quant_a8` vs `launch_fitq_swiglu_bf16_inplace` + `launch_fitq_rotate_quant_a8`
//             (a8 / amax / suma), M in {1, 4, 8}, K in {512, 2048, 6144}, rot_in in {1, 128}, sign table null / non-null.

struct P17w3Set {
    const char*           name;
    std::vector<uint32_t> cts;
    uint32_t              mask;  // exact `code_mask` of BOTH projections
};

// [p17w3-1] ---------------------------------------------------------------------------------------------------------------
void p17w3_t46_case(const P17w3Set& set, uint32_t I, bool situ) {
    namespace fk = magneto::kernels;
    constexpr uint32_t E = 16u, topk = 8u, H = 2048u, rot_in = 2048u, rot_out = 128u;
    const uint32_t     w2_rot_in = situ ? 128u : 256u;
    Rng r(0x17E10000ULL + uint64_t(I) * 64u + set.mask + (situ ? 1ULL : 0ULL));
    P17w1Experts X = p17w2_make_experts(r, E, H, I, set.cts);
    CHECK(X.mask13 == set.mask);
    CHECK(X.mask2 == set.mask);
    void* st = gpu.st->native_handle();
    const auto* p13 = static_cast<const fk::FitqExpertDesc*>(X.d_d13.dev_ptr());
    const auto* p2  = static_cast<const fk::FitqExpertDesc*>(X.d_d2.dev_ptr());

    for (const uint32_t R : {1u, 2u, 4u, 5u}) {
        const uint32_t P = R * topk;
        const auto     x = rand_bf16(r, size_t(R) * H, 1.0);
        std::vector<int32_t> eids(P);
        std::vector<float>   ewts(P);
        for (uint32_t t = 0; t < R; ++t) {
            for (uint32_t k = 0; k < topk; ++k) {
                eids[t * topk + k] = int32_t((t * 3u + k * 2u) % E);
                ewts[t * topk + k] = 0.20f - 0.015f * float(k);
            }
        }
        auto d_x = dup(x), d_eids = dup(eids), d_ewts = dup(ewts);
        auto d_a = dalloc(size_t(R) * H), d_amax = dalloc(R * 4u), d_suma = dalloc(R * 4u);
        auto d_mid = dalloc(size_t(P) * I * 2u);
        const uint64_t ws_bytes = uint64_t(16u) * P * std::max(H, 2u * I) * 4u;
        auto d_ws1 = dalloc(ws_bytes), d_ws2 = dalloc(ws_bytes);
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
        mp.rot_in = rot_in; mp.rot_out = rot_out;
        mp.activation = situ ? fk::FitqMoeActivation::SituCapped : fk::FitqMoeActivation::SiluSwiglu;
        mp.gate_cap = 4.0f; mp.up_cap = 25.0f;  // SituCapped only (defaults are 0 => degenerate NaN / 0 outputs)

        for (int v = 0; v < 2; ++v) {
            fk::fitq_set_t46_simt_p17_override_for_test(v);  // 0 = generic 7-way dispatch, 1 = t4 / t6 specialization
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
        fk::fitq_set_t46_simt_p17_override_for_test(-1);
        sync();

        const std::string tag = std::string("p17w3 t46_simt ") + set.name + (situ ? " situ" : " silu") +
                                " I=" + std::to_string(I) + " R=" + std::to_string(R);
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

// [p17w3-2] ---------------------------------------------------------------------------------------------------------------
// One (N, K) weight set; every M / rot_out / output type / multi-launch / graph combination reuses ONE never-re-zeroed workspace.
void p17w3_p8_fused_case(uint32_t N, uint32_t K, const std::vector<uint32_t>& Ms, bool full_cross) {
    namespace fk = magneto::kernels;
    Rng r(0x17F10000ULL + uint64_t(N) * 8192u + K);
    void* st = gpu.st->native_handle();
    std::vector<uint8_t>  w(size_t(N) * K);
    std::vector<uint16_t> sr(N);
    std::vector<uint32_t> os((N + 31u) / 32u);
    for (auto& b : w) b = static_cast<uint8_t>(r.u64() >> 24);
    for (auto& v : sr) v = f2h_pos(0.05f + 0.25f * static_cast<float>(r.uni()));
    for (auto& v : os) v = rand_u32(r);
    auto d_w = dup(w), d_sr = dup(sr), d_os = dup(os);
    auto d_ws = dalloc(fk::kFitqDenseSplitkScratchBytes);  // zeroed ONCE: counter tail must stay all-zero across launches

    for (const uint32_t M : Ms) {
        // 8 different activation sets (int8 rows, their exact row sums, positive amax).
        constexpr int kIters = 8;
        DeviceBuffer d_a[kIters], d_amax[kIters], d_suma[kIters];
        for (int it = 0; it < kIters; ++it) {
            std::vector<int8_t>  a(size_t(M) * K);
            std::vector<float>   amax(M);
            std::vector<int32_t> suma(M, 0);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t k = 0; k < K; ++k) {
                    const int v = int((r.u64() >> 24) % 255u) - 127;
                    a[size_t(m) * K + k] = static_cast<int8_t>(v);
                    suma[m] += v;
                }
                amax[m] = 0.5f + 3.0f * static_cast<float>(r.uni());
            }
            d_a[it] = dup(a);
            d_amax[it] = dup(amax);
            d_suma[it] = dup(suma);
        }
        for (const uint32_t rot_out : {1u, 128u}) {
            for (const bool f32 : {false, true}) {
                if (!full_cross && f32) continue;
                const size_t ybytes = size_t(M) * N * (f32 ? 4u : 2u);
                auto launch = [&](int ov, int it, void* y) {
                    fk::fitq_set_p8_fused_sk_p17_override_for_test(ov);
                    fk::FitqDenseParams dp{};
                    dp.M = M; dp.N = N; dp.K = K; dp.rot_in = 128u; dp.rot_out = rot_out;
                    dp.kind = FitqStorageKind::Plain8; dp.out_is_f32 = f32;
                    dp.splitk_has_counters = true;
                    fk::launch_fitq_dense_a8_simt(st, d_a[it].dev_ptr(), d_amax[it].dev_ptr(), d_suma[it].dev_ptr(),
                                                  d_w.dev_ptr(), d_sr.dev_ptr(), d_os.dev_ptr(), y, dp, d_ws.dev_ptr());
                };
                const std::string tag = "p17w3 p8_fused_sk N=" + std::to_string(N) + " K=" + std::to_string(K) +
                                        " M=" + std::to_string(M) + " rot_out=" + std::to_string(rot_out) +
                                        (f32 ? " f32" : " bf16");
                // Routing probe: poison the counter tail with 0x40404040, run ONE fused-enabled launch, read the counters
                // back. If the fused kernel ran, tile `t` holds sentinel + (blocks in tile) * kSplits (the last arrival
                // never matches a poisoned counter, so nothing is reset); otherwise the tail is untouched. Proves that
                // this combo really exercises (or really bypasses) `k_fitq_dense_plain8_fused_sk` before the A/B.
                {
                    constexpr uint32_t kSentinel = 0x40404040u;
                    const uint32_t nb_t = (N + 127u) / 128u;
                    const uint64_t tail_bytes = uint64_t(nb_t) * 4u;
                    // Plain8 Split-K branch reached? (see `launch_fitq_dense_a8_simt` dispatch order)
                    const bool reg_rot128 = rot_out == 128u && M == 1u && (N & 127u) == 0u && nb_t >= 32u && K == 2048u;
                    const bool reach_sk   = (rot_out == 128u) ? !reg_rot128 : (!f32 && N < 2048u);
                    const uint32_t kSp    = (N <= 1024u) ? 4u : ((N <= 3456u) ? 2u : 1u);
                    CHECK_OK(gpu.st->memset_async(d_ws.view().slice(fk::kFitqSplitkCounterOffset, tail_bytes), 0x40,
                                                  tail_bytes));
                    auto d_yp = dalloc(ybytes);
                    launch(1, 0, d_yp.dev_ptr());
                    sync();
                    const auto cnt = dl<uint32_t>(d_ws.view().slice(fk::kFitqSplitkCounterOffset, tail_bytes), nb_t);
                    bool probe_ok = true;
                    const uint32_t nb8 = (N + 7u) / 8u;
                    for (uint32_t t = 0; t < nb_t; ++t) {
                        const uint32_t nblk = std::min(16u, nb8 - t * 16u);
                        const uint32_t want = kSentinel + (reach_sk ? nblk * kSp : 0u);
                        probe_ok = probe_ok && (cnt[t] == want);
                    }
                    if (!probe_ok) std::fprintf(stderr, "p17w3 routing probe mismatch: %s (reach_sk=%d)\n", tag.c_str(), int(reach_sk));
                    CHECK(probe_ok);
                    CHECK_OK(gpu.st->memset_async(d_ws.view().slice(fk::kFitqSplitkCounterOffset, tail_bytes), 0, tail_bytes));
                }
                DeviceBuffer d_y0[kIters], d_y1[kIters];
                // Interleave OFF / ON on the SAME workspace, never re-zeroing it: any stale counter breaks a later launch.
                for (int it = 0; it < kIters; ++it) {
                    d_y0[it] = dalloc(ybytes);
                    d_y1[it] = dalloc(ybytes);
                    launch(0, it, d_y0[it].dev_ptr());
                    launch(1, it, d_y1[it].dev_ptr());
                }
                fk::fitq_set_p8_fused_sk_p17_override_for_test(-1);
                sync();
                for (int it = 0; it < kIters; ++it) {
                    check_bits((tag + " launch " + std::to_string(it)).c_str(),
                               dl<uint8_t>(d_y1[it].view(), ybytes).data(), dl<uint8_t>(d_y0[it].view(), ybytes).data(),
                               ybytes);
                }
                if (!full_cross) continue;
                // 4 hipGraph replays of the captured fused launch (host-side dispatch baked in at capture time).
                auto d_yg = dalloc(ybytes);
                std::unique_ptr<HipGraphExec> exec;
                const int it_g = kIters - 1;
                fk::fitq_set_p8_fused_sk_p17_override_for_test(1);
                CHECK_OK(gpu.st->begin_capture());
                launch(1, it_g, d_yg.dev_ptr());
                CHECK_OK(gpu.st->end_capture(&exec));
                fk::fitq_set_p8_fused_sk_p17_override_for_test(-1);
                CHECK(exec != nullptr && exec->valid());
                if (exec != nullptr && exec->valid()) {
                    for (int rep = 0; rep < 4; ++rep) {
                        CHECK_OK(gpu.st->memset_async(d_yg.view(), 0xFF, ybytes));
                        CHECK_OK(gpu.st->launch_graph(*exec));
                        sync();
                        check_bits((tag + " graph replay " + std::to_string(rep)).c_str(),
                                   dl<uint8_t>(d_yg.view(), ybytes).data(), dl<uint8_t>(d_y0[it_g].view(), ybytes).data(),
                                   ybytes);
                    }
                }
            }
        }
    }
    // The counter tail of the shared workspace must be all-zero (every tile's last arrival reset it).
    const uint32_t nb = (N + 127u) / 128u;
    const auto tail = dl<uint32_t>(d_ws.view().slice(fk::kFitqSplitkCounterOffset, uint64_t(nb) * 4u), nb);
    bool all_zero = true;
    for (const uint32_t c : tail) all_zero = all_zero && (c == 0u);
    CHECK(all_zero);
}

// [p17w3-3] ---------------------------------------------------------------------------------------------------------------
void p17w3_swiglu_case(uint32_t M, uint32_t K, uint32_t rot_in, bool with_signs) {
    namespace fk = magneto::kernels;
    Rng r(0x17F90000ULL + uint64_t(K) * 64u + M * 4u + rot_in + (with_signs ? 1ULL : 0ULL));
    void* st = gpu.st->native_handle();
    auto gate = rand_bf16(r, size_t(M) * K, 4.0);
    auto up   = rand_bf16(r, size_t(M) * K, 2.0);
    if (M > 1u) {  // all-zero row: amax == 1e-8 floor
        for (uint32_t i = 0; i < K; ++i) { gate[size_t(K) + i] = 0u; up[size_t(K) + i] = 0u; }
    }
    std::vector<uint32_t> sin((K + 31u) / 32u);
    for (auto& wd : sin) wd = rand_u32(r);
    auto d_gate_ref = dup(gate), d_gate = dup(gate), d_up = dup(up), d_sin = dup(sin);
    const void* sp = with_signs ? d_sin.dev_ptr() : nullptr;
    auto d_a_ref = dalloc(size_t(M) * K), d_amax_ref = dalloc(M * 4u), d_suma_ref = dalloc(M * 4u);
    auto d_a = dalloc(size_t(M) * K), d_amax = dalloc(M * 4u), d_suma = dalloc(M * 4u);

    fk::launch_fitq_swiglu_bf16_inplace(st, d_gate_ref.dev_ptr(), d_up.dev_ptr(), uint64_t(M) * K);
    fk::launch_fitq_rotate_quant_a8(st, d_gate_ref.dev_ptr(), sp, d_a_ref.dev_ptr(), d_amax_ref.dev_ptr(),
                                    d_suma_ref.dev_ptr(), M, K, rot_in);
    fk::launch_fitq_swiglu_rot_quant_a8(st, d_gate.dev_ptr(), d_up.dev_ptr(), sp, d_a.dev_ptr(), d_amax.dev_ptr(),
                                        d_suma.dev_ptr(), M, K, rot_in);
    sync();

    const std::string tag = "p17w3 swiglu_rot_quant M=" + std::to_string(M) + " K=" + std::to_string(K) +
                            " rot_in=" + std::to_string(rot_in) + (with_signs ? " signs" : " nosigns");
    check_bits((tag + " a8").c_str(), dl<int8_t>(d_a.view(), size_t(M) * K).data(),
               dl<int8_t>(d_a_ref.view(), size_t(M) * K).data(), size_t(M) * K);
    check_bits((tag + " amax").c_str(), dl<float>(d_amax.view(), M).data(),
               dl<float>(d_amax_ref.view(), M).data(), size_t(M) * 4u);
    check_bits((tag + " suma").c_str(), dl<int32_t>(d_suma.view(), M).data(),
               dl<int32_t>(d_suma_ref.view(), M).data(), size_t(M) * 4u);
    // gate / up are read-only for the fused launcher.
    check_bits((tag + " gate untouched").c_str(), dl<uint16_t>(d_gate.view(), size_t(M) * K).data(), gate.data(),
               size_t(M) * K * 2u);
}

[[maybe_unused]] void test_p17_w3_fitq_simt() {
    namespace fk = magneto::kernels;
    std::printf("[p17w3] FITQ SIMT decode P17: t4/t6 het-MoE specialization, fused Plain8 Split-K, fused SwiGLU+rot+A8 (A/B 0-bit-diff)\n");
    struct Reset {
        ~Reset() {
            fk::fitq_set_t46_simt_p17_override_for_test(-1);
            fk::fitq_set_p8_fused_sk_p17_override_for_test(-1);
            fk::fitq_set_dec_nt_p17_override_for_test(-1);
        }
    } reset_guard;
    // The t4 / t6 specialization only exists on the temporal (non-NT) loads: pin NT off so an inherited
    // `MAGNETO_FITQ_DEC_NT_P17=1` cannot make the A/B vacuous.
    fk::fitq_set_dec_nt_p17_override_for_test(0);

    const std::vector<P17w3Set> sets = {
        {"t4", {4u}, 0x10u},
        {"t6", {6u}, 0x40u},
        {"t4+t6", {4u, 6u}, 0x50u},
        {"all7", {0u, 1u, 2u, 3u, 4u, 5u, 6u}, 0x7Fu},
    };
    for (const auto& set : sets) {
        for (const uint32_t I : {256u, 512u}) p17w3_t46_case(set, I, /*situ=*/false);
        p17w3_t46_case(set, 1152u, /*situ=*/true);
    }

    const std::vector<uint32_t> Ms = {1u, 2u, 4u, 7u, 8u, 16u};
    for (const uint32_t N : {512u, 2048u, 3456u, 8192u}) p17w3_p8_fused_case(N, 2048u, Ms, /*full_cross=*/true);
    // Ragged K (65 chunks of 16, odd split chunks) and a K that is not a multiple of 128.
    for (const uint32_t N : {512u, 3456u}) p17w3_p8_fused_case(N, 1040u, {1u, 7u}, /*full_cross=*/false);

    for (const uint32_t M : {1u, 4u, 8u}) {
        for (const uint32_t K : {512u, 2048u, 6144u}) {
            p17w3_swiglu_case(M, K, 1u, /*with_signs=*/false);
            p17w3_swiglu_case(M, K, 1u, /*with_signs=*/true);
            p17w3_swiglu_case(M, K, 128u, /*with_signs=*/true);
        }
    }
}
