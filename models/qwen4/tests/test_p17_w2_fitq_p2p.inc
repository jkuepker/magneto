// models/qwen4/tests/test_p17_w2_fitq_p2p.inc — [p17w2] FITQ MoE t46 `code_mask` + INT8-bulk P2P ack-fusion GPU property tests (gfx1201).
//
// NOT a standalone TU: `#include`d INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp`, AFTER
// `test_p17_w1_fitq_moe.inc` (it reuses `P17w1Experts`, `kP17w1Units`, `kP17w1Codes`) and `test_p17_w1_hc_p2p.inc`. The owner of that
// file must add:
//     #include "test_p17_w2_fitq_p2p.inc"        (after test_p17_w1_hc_p2p.inc)
//     p17w2_fitq_p2p_test();                      (in `main`, after the p17w1 tests)
//   (or the two parts separately: `p17w2_fitq_moe_mask_test();`, `p17w2_p2p_sdma_bulk_test();`)
//
//   [p17w2-1] `MAGNETO_FITQ_MOE_T46_MASK_P17` / `FitqMoeParams::code_mask`: tiled BM = 64 prefill `w13` + `w2` (mid_a8 / mid_amax /
//             mid_suma / y_pair) with the mask honoured (exact per-projection `code_mask`, plus the conservative `0` = unknown) is
//             0-bit-diff vs the mask ignored (override 0) and vs `MAGNETO_FITQ_MOE_T46_PF_P17=0` (single all-code launch), for expert
//             sets {t4+t6, t4 only, t6 only, other only, all 7 codes}. T = 200 / 1024 reach the BM = 64 kernels.
//   [p17w2-2] `MAGNETO_Q4_P2P_SDMA_BULK_P17`: loopback `launch_p2p_allreduce_bulk_i8_out` with the knob ON (ack fused into the reduce
//             kernel) is 0-bit-diff vs OFF and vs BULK_OPT = 1, calls interleaved with toggled knobs on ONE state (counters / acks stay
//             in sync, no stale buffer reads, error word 0), and tight vs the exact 2 * x reference (non-finite == 0 outside the NaN group).

constexpr uint32_t kP17w2MaskT4T6 = (1u << 4) | (1u << 6);

// Expert set -> list of code types cycled over experts.
struct P17w2Set {
    const char*           name;
    std::vector<uint32_t> cts;
};

// `w13` expert e uses cts[e % n], `w2` expert e uses cts[(e + 3) % n] (different layouts per projection => masks may differ).
inline P17w1Experts p17w2_make_experts(Rng& r, uint32_t E, uint32_t H, uint32_t I, const std::vector<uint32_t>& cts) {
    namespace fk = magneto::kernels;
    P17w1Experts X;
    X.E = E; X.H = H; X.I = I;
    std::vector<uint32_t> slab13, slab2;
    std::vector<fk::FitqExpertDesc> d13(E), d2(E);
    const uint32_t n = static_cast<uint32_t>(cts.size());
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t c13 = cts[e % n], c2 = cts[(e + 3u) % n];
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

[[maybe_unused]] void p17w2_fitq_moe_mask_test() {
    namespace fk = magneto::kernels;
    std::printf("[p17-w2] FITQ MoE t46 code_mask pass skipping: bit-equal vs mask ignored / vs T46_PF off\n");
    struct Reset {
        ~Reset() {
            fk::fitq_set_t46_mask_p17_override_for_test(-1);
            fk::fitq_set_t46_pf_p17_override_for_test(-1);
        }
    } reset_guard;

    const std::vector<P17w2Set> sets = {
        {"t4+t6", {4u, 6u}},
        {"t4", {4u}},
        {"t6", {6u}},
        {"other", {0u, 1u, 3u, 5u, 2u}},
        {"all7", {0u, 1u, 2u, 3u, 4u, 5u, 6u}},
        {"t4+other", {4u, 3u, 4u, 0u}},
    };
    constexpr uint32_t E = 32u, topk = 8u, H = 512u, I = 256u, rot_in = 512u, rot_out = 128u, w2_rot_in = 256u;
    void* st = gpu.st->native_handle();

    for (size_t si = 0; si < sets.size(); ++si) {
        const P17w2Set& S = sets[si];
        Rng r(0x17D20000ULL + si);
        P17w1Experts X = p17w2_make_experts(r, E, H, I, S.cts);
        const auto* p13 = static_cast<const fk::FitqExpertDesc*>(X.d_d13.dev_ptr());
        const auto* p2  = static_cast<const fk::FitqExpertDesc*>(X.d_d2.dev_ptr());

        // Sanity of the host-side bookkeeping itself: t4/t6 sets never carry other bits.
        if (S.cts.size() <= 2u && (S.cts[0] == 4u || S.cts[0] == 6u)) CHECK((X.mask13 & ~kP17w2MaskT4T6) == 0u);

        for (const uint32_t T : {200u, 1024u}) {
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
            constexpr int kV = 4;  // 0 = PF off (reference), 1 = mask ignored, 2 = exact masks, 3 = mask 0 (unknown => all passes)
            DeviceBuffer d_mid8[kV], d_midmax[kV], d_midsum[kV], d_y[kV];
            for (int v = 0; v < kV; ++v) {
                d_mid8[v]   = dalloc(size_t(P) * I);
                d_midmax[v] = dalloc(P * 4u);
                d_midsum[v] = dalloc(P * 4u);
                d_y[v]      = dalloc(size_t(P) * H * 2u);
            }
            fk::launch_fitq_rotate_quant_a8(st, d_x.dev_ptr(), X.d_sin13.dev_ptr(), d_a.dev_ptr(), d_amax.dev_ptr(),
                                            d_suma.dev_ptr(), T, H, rot_in);
            fk::launch_fitq_moe_group_prep(st, d_eids.dev_ptr(), d_cnt.dev_ptr(), d_off.dev_ptr(), d_pos.dev_ptr(),
                                           d_src.dev_ptr(), T, E, topk);
            fk::launch_fitq_moe_gather_a8(st, d_a.dev_ptr(), d_amax.dev_ptr(), d_suma.dev_ptr(), d_ewts.dev_ptr(),
                                          d_src.dev_ptr(), d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                          d_wts.dev_ptr(), P, topk, H);
            for (int v = 0; v < kV; ++v) {
                fk::FitqMoeParams mp13{};
                mp13.num_rows = T; mp13.num_experts = E; mp13.topk = topk; mp13.hidden_size = H; mp13.inter_size = I;
                mp13.rot_in = rot_in; mp13.rot_out = rot_out; mp13.activation = fk::FitqMoeActivation::SiluSwiglu;
                fk::FitqMoeParams mp2 = mp13;
                fk::fitq_set_t46_pf_p17_override_for_test(v == 0 ? 0 : 1);
                fk::fitq_set_t46_mask_p17_override_for_test(v == 1 ? 0 : 1);
                if (v == 2) { mp13.code_mask = X.mask13; mp2.code_mask = X.mask2; }
                if (v == 3) { mp13.code_mask = 0u;       mp2.code_mask = 0u; }
                fk::launch_fitq_moe_w13_het_a8_wmma_tiled(st, d_as.dev_ptr(), d_amaxs.dev_ptr(), d_sumas.dev_ptr(),
                                                          d_wts.dev_ptr(), d_off.dev_ptr(), X.d_s13.dev_ptr(), p13,
                                                          X.d_sr13.dev_ptr(), X.d_os13.dev_ptr(), X.d_sin2.dev_ptr(),
                                                          w2_rot_in, d_tile.dev_ptr(), d_mid.dev_ptr(),
                                                          d_mid8[v].dev_ptr(), d_midmax[v].dev_ptr(),
                                                          d_midsum[v].dev_ptr(), P, T, mp13);
                // Poison y_pair so a skipped-but-needed pass (unwritten tiles) cannot hide behind a zero-initialised buffer.
                CHECK_OK(gpu.st->memset_async(d_y[v].view(), 0xA5, size_t(P) * H * 2u));
                fk::launch_fitq_moe_w2_het_a8_wmma_tiled(st, d_mid8[v].dev_ptr(), d_midmax[v].dev_ptr(),
                                                         d_midsum[v].dev_ptr(), d_off.dev_ptr(), X.d_s2.dev_ptr(), p2,
                                                         X.d_sr2.dev_ptr(), X.d_os2.dev_ptr(), d_tile.dev_ptr(),
                                                         d_y[v].dev_ptr(), P, T, mp2);
            }
            fk::fitq_set_t46_pf_p17_override_for_test(-1);
            fk::fitq_set_t46_mask_p17_override_for_test(-1);
            sync();

            const char* const vname[kV] = {"pf_off", "mask_ignored", "exact_mask", "mask0"};
            for (int v = 1; v < kV; ++v) {
                const std::string tag = std::string("p17w2 t46 mask set=") + S.name + " T=" + std::to_string(T) + " " + vname[v] +
                                        " vs pf_off";
                check_bits((tag + " mid_a8").c_str(), dl<int8_t>(d_mid8[v].view(), size_t(P) * I).data(),
                           dl<int8_t>(d_mid8[0].view(), size_t(P) * I).data(), size_t(P) * I);
                check_bits((tag + " mid_amax").c_str(), dl<float>(d_midmax[v].view(), P).data(),
                           dl<float>(d_midmax[0].view(), P).data(), size_t(P) * 4u);
                check_bits((tag + " mid_suma").c_str(), dl<int32_t>(d_midsum[v].view(), P).data(),
                           dl<int32_t>(d_midsum[0].view(), P).data(), size_t(P) * 4u);
                check_bits((tag + " y_pair").c_str(), dl<uint16_t>(d_y[v].view(), size_t(P) * H).data(),
                           dl<uint16_t>(d_y[0].view(), size_t(P) * H).data(), size_t(P) * H * 2u);
            }
        }
    }
}

[[maybe_unused]] void p17w2_p2p_sdma_bulk_test() {
    std::printf("[p17-w2] INT8-bulk P2P ack fused into reduce (MAGNETO_Q4_P2P_SDMA_BULK_P17): bit-equal vs legacy / BULK_OPT, "
                "interleaved knobs, exact-2x tolerance\n");
    struct Reset {
        ~Reset() {
            k_p2p::p2p_set_sdma_bulk_p17_override_for_test(-1);
            k_p2p::p2p_set_bulk_opt_override_for_test(-1);
            k_p2p::p2p_set_defer_prefill_w15_override_for_test(-1);
            k_p2p::p2p_set_prefill_mode_override_for_test(-1);
        }
    } reset_guard;

    k_p2p::p2p_set_sdma_bulk_p17_override_for_test(0);
    CHECK(!k_p2p::p2p_sdma_bulk_p17());
    k_p2p::p2p_set_sdma_bulk_p17_override_for_test(1);
    CHECK(k_p2p::p2p_sdma_bulk_p17());
    k_p2p::p2p_set_sdma_bulk_p17_override_for_test(-1);

    k_p2p::p2p_set_prefill_mode_override_for_test(3);  // the bulk buffers are allocated only while the requested prefill mode >= 2
    k_p2p::p2p_set_defer_prefill_w15_override_for_test(1);
    k_p2p::p2p_set_bulk_opt_override_for_test(0);

    constexpr uint32_t kPTmax = 1024u, kPHmax = 2112u;
    Rng rg(0x17D2A1ULL);
    for (const int rank : {0, 1}) {
        k_p2p::P2PAllReduceState st;
        CHECK_OK(k_p2p::p2p_allreduce_create(*gpu.dev, rank, uint64_t(kPTmax) * kPHmax * 4u, 8u, &st));
        st.spin_limit = 4000000u;
        CHECK_OK(k_p2p::p2p_allreduce_connect_loopback(st));
        CHECK_OK(k_p2p::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
        const auto err_word = [&]() {
            uint32_t e = 0u;
            CHECK_OK(k_p2p::p2p_allreduce_read_error(*gpu.st, st, &e));
            return e;
        };
        const std::string rk = " rank=" + std::to_string(rank);

        struct Shape { uint32_t T, H; };
        for (const Shape sh : {Shape{256u, 2048u}, Shape{257u, 2048u}, Shape{300u, 2112u}, Shape{1024u, 2048u}, Shape{256u, 64u}}) {
            const uint32_t T = sh.T, H = sh.H;
            const size_t   n = size_t(T) * H;
            CHECK(k_p2p::p2p_bulk_i8_out_supported(*gpu.st, st, T, H, true));
            std::vector<float> in(n);
            for (auto& v : in) v = static_cast<float>(rg.gauss() * 1.5);
            in[64] = std::numeric_limits<float>::quiet_NaN();    // group 1: NaN group => whole group NaN
            for (size_t i = 128; i < 192; ++i) in[i] = 0.0f;     // group 2: all zero => exactly 0
            in[192 + 5] = 3000.0f;                               // group 3: outlier
            in[n - 1u] = 1e-40f;                                 // subnormal tail
            auto din = dup(in);

            // Reference sequences: 0 = knob OFF (legacy 5 launches), 1 = knob ON, 2 = BULK_OPT = 1 (gated pack + fused ack).
            std::vector<uint8_t> ref[2][3];  // [bf16][seq]
            const std::string base = rk + " T=" + std::to_string(T) + " H=" + std::to_string(H);
            for (int rep = 0; rep < 3; ++rep) {
                for (int bf = 0; bf < 2; ++bf) {
                    for (int sq = 0; sq < 3; ++sq) {
                        // Rotate the sequence order per rep so every transition (OFF->ON, ON->OPT, OPT->OFF, ...) is exercised.
                        const int seq = (sq + rep) % 3;
                        k_p2p::p2p_set_sdma_bulk_p17_override_for_test(seq == 1 ? 1 : 0);
                        k_p2p::p2p_set_bulk_opt_override_for_test(seq == 2 ? 1 : 0);
                        const size_t ob = size_t(bf != 0 ? 2u : 4u);
                        auto         dy = dalloc(n * ob);
                        CHECK_OK(gpu.st->memset_async(dy.view(), 0xFF, n * ob));
                        k_p2p::P2PAllReduceBulkOutArgs a;
                        a.input      = din.view();
                        a.y_out      = dy.view();
                        a.num_tokens = T;
                        a.hidden     = H;
                        a.round_bf16 = bf != 0;
                        CHECK_OK(k_p2p::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, a));
                        sync();
                        CHECK(err_word() == 0u);
                        const auto y = dl<uint8_t>(dy.view(), n * ob);
                        const std::string tg = base + (bf != 0 ? " bf16" : " f32") + " rep=" + std::to_string(rep) + " seq=" + std::to_string(seq);
                        if (ref[bf][seq].empty()) ref[bf][seq] = y;
                        check_bits(("p17w2 bulk_i8_out stable " + tg).c_str(), y.data(), ref[bf][seq].data(), y.size());
                        if (seq != 0 && !ref[bf][0].empty()) {
                            check_bits(("p17w2 bulk_i8_out vs legacy " + tg).c_str(), y.data(), ref[bf][0].data(), y.size());
                        }
                        if (rep == 0) {
                            // loopback: the peer partial == ours => y ~= 2 x within the INT8 group quantization error.
                            size_t nonfinite = 0, bad = 0;
                            for (size_t g = 0; g < n / 64u; ++g) {
                                float amax = 0.0f;
                                bool  grp_nan = false;
                                for (size_t j = 0; j < 64u; ++j) {
                                    const float v = in[g * 64u + j];
                                    if (std::isnan(v)) grp_nan = true; else amax = std::max(amax, std::fabs(v));
                                }
                                for (size_t j = 0; j < 64u; ++j) {
                                    const size_t i = g * 64u + j;
                                    float        yv;
                                    if (bf != 0) {
                                        uint32_t u = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(y.data())[i]) << 16;
                                        std::memcpy(&yv, &u, 4);
                                    } else {
                                        std::memcpy(&yv, y.data() + i * 4u, 4);
                                    }
                                    if (grp_nan) {
                                        if (!std::isnan(yv)) ++bad;
                                        continue;
                                    }
                                    if (!std::isfinite(yv)) { ++nonfinite; continue; }
                                    const float tol = amax * 0.0082f + (bf != 0 ? std::fabs(yv) * 0.0079f : 0.0f) + 1e-30f;
                                    if (std::fabs(yv - 2.0f * in[i]) > tol) ++bad;
                                }
                            }
                            CHECK(nonfinite == 0u);
                            CHECK(bad == 0u);
                        }
                    }
                }
            }
        }
        // after all the toggling the bulk channel is still in sync: one more legacy call completes cleanly
        k_p2p::p2p_set_sdma_bulk_p17_override_for_test(1);
        k_p2p::p2p_set_bulk_opt_override_for_test(0);
        {
            const uint32_t T = 256u, H = 2048u;
            const size_t   n = size_t(T) * H;
            std::vector<float> in(n, 1.0f);
            auto din = dup(in);
            auto dy  = dalloc(n * 4u);
            k_p2p::P2PAllReduceBulkOutArgs a;
            a.input = din.view(); a.y_out = dy.view(); a.num_tokens = T; a.hidden = H; a.round_bf16 = false;
            CHECK_OK(k_p2p::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, a));
            sync();
            CHECK(err_word() == 0u);
            const auto y = dl<float>(dy.view(), n);
            size_t bad = 0;
            for (const float v : y) if (std::fabs(v - 2.0f) > 0.02f) ++bad;
            CHECK(bad == 0u);
        }
    }
}

[[maybe_unused]] void p17w2_fitq_p2p_test() {
    p17w2_fitq_moe_mask_test();
    p17w2_p2p_sdma_bulk_test();
}
