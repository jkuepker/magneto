// models/qwen4/tests/test_p15_w4.inc — [p15-w4] 1wg fused P2P AllReduce + hc_write + zero-centered RMSNorm
// (`k_p2p_allreduce_hc_write_norm_1wg`, dispatched by `launch_p2p_allreduce_hc_write_norm` for T <= 16 when
// MAGNETO_Q4_P2P_1WG != 0; mode 1 = 1 WG / token, mode 2 = 2 WGs / token for T <= kP2P1wg2MaxTokens) vs the production
// unfused pair it replaces: the vec8 fused AllReduce + hc_write (`launch_p2p_allreduce_hc_write`) followed by
// `k_hc_norm_w32_x` (`launch_hc_norm_w32_x`, hn at workspace + 0). GPU, single device.
//
// NOT a standalone TU: `#include` it from `test_qwen4_kernels_gpu.cpp` INSIDE the anonymous namespace, AFTER the
// harness helpers it uses (`gpu`, `dalloc`, `dup`, `dl`, `f2b`, `Rng`, `rand_bf16`, `CHECK`, `CHECK_OK`, `sync`) and
// after `#include "p2p_allreduce.hpp"` (i.e. next to `test_p14_w4.inc`). Then call `test_p15_w4_p2p_1wg();` from
// `main` (both lines together: an uncalled function in the anonymous namespace trips -Wunused-function -Werror).
//
//   1. Loopback (peer == self, y = x + x), rank 0 AND rank 1 states (both reduction-order code paths), 1-block
//      (ar_tiny_ shape) and 8-block (ar_ shape) states: T = 1..16 x wire_bf16 x round_bf16 x 1wg mode {1, 2}. h' AND hn
//      must be 0-bit-diff vs vec8 + k_hc_norm_w32_x (both TUs are IEEE-strict, identical expressions / reduction
//      order), and mode 2 vs mode 1 directly. The reference vec8 launch runs on the SAME state between 1wg launches, so
//      the main and 1wg channels interleave (and mode-1 / mode-2 launches reuse overlapping 1wg indices).
//      MAGNETO_Q4_P2P_SPIN_SLEEP alternates 0 / 1 per T (loopback polls almost always hit first, so this is mostly
//      plumbing; the real sleep = 1 spin coverage lives in test_p2p_allreduce_gpu.cpp).
//   2. Two ranks on one GPU (rank 0: compute stream, rank 1: transfer stream, distinct partials x0 != x1), nb = 1 and
//      nb = 8 pairs, T in {1, 2, 4, 8, 9, 16} x mode {1, 2}: both ranks' h' / hn bit-identical to each other, to the
//      reference and to mode 1. Skipped with a warning when the runtime serializes the two streams (rank 0 times out,
//      rank 1 completes).
//   3. Knob plumbing (p2p_hc_write_norm_uses_1wg / p2p_hc_write_norm_1wg_blocks_per_token / p2p_spin_sleep) and clean
//      error words.

void test_p15_w4_p2p_1wg() {
    std::printf("[p15-w4] P2P 1wg fused hc_write+RMSNorm (modes 1, 2) vs vec8 hc_write + k_hc_norm_w32_x (0-bit-diff)\n");
    constexpr uint32_t H = 2048u, HC = 4u, LR = 256u, K = H * HC, kMaxT = k_p2p::kP2P1wgMaxTokens;  // 16
    constexpr uint32_t kMax2 = k_p2p::kP2P1wg2MaxTokens;                                          // 4
    const uint64_t     slot = uint64_t(kMaxT) * H * 4u;
    Rng                r(15004);

    // HcWeights for launch_hc_norm_w32_x: the real norm_w plus zero placeholder INT8 shadows / scales / w_inj (the norm
    // launch reads only norm_w; the others just satisfy hc_from_hn_geometry_ok).
    const auto norm_w = rand_bf16(r, K, 0.3);
    auto       dnw    = dup(norm_w);
    auto       d_wd   = dalloc(uint64_t(LR) * K);
    auto       d_wds  = dalloc(uint64_t(LR) * 4u);
    auto       d_wu   = dalloc(uint64_t(K) * LR);
    auto       d_wus  = dalloc(uint64_t(K) * 4u);
    auto       d_winj = dalloc(uint64_t(HC) * K * 2u);
    HcWeights  hw;
    hw.norm_w    = dnw.view();
    hw.w_inj     = d_winj.view();
    hw.w_down_i8 = d_wd.view();
    hw.w_down_s  = d_wds.view();
    hw.w_up_i8   = d_wu.view();
    hw.w_up_s    = d_wus.view();
    hw.hidden    = H;
    hw.hc        = HC;
    hw.lowrank   = LR;

    // ---- 3. knob plumbing ----
    k_p2p::p2p_set_1wg_override_for_test(0);
    CHECK(!k_p2p::p2p_hc_write_norm_uses_1wg(1u));
    CHECK(k_p2p::p2p_hc_write_norm_1wg_blocks_per_token(1u) == 0u);
    k_p2p::p2p_set_1wg_override_for_test(1);
    CHECK(k_p2p::p2p_hc_write_norm_uses_1wg(1u) && k_p2p::p2p_hc_write_norm_uses_1wg(kMaxT));
    CHECK(!k_p2p::p2p_hc_write_norm_uses_1wg(0u) && !k_p2p::p2p_hc_write_norm_uses_1wg(kMaxT + 1u));
    CHECK(k_p2p::p2p_hc_write_norm_1wg_blocks_per_token(1u) == 1u &&
          k_p2p::p2p_hc_write_norm_1wg_blocks_per_token(kMax2) == 1u);
    k_p2p::p2p_set_1wg_override_for_test(2);
    CHECK(k_p2p::p2p_1wg_mode() == 2);
    CHECK(k_p2p::p2p_hc_write_norm_1wg_blocks_per_token(0u) == 0u);
    CHECK(k_p2p::p2p_hc_write_norm_1wg_blocks_per_token(1u) == 2u);
    CHECK(k_p2p::p2p_hc_write_norm_1wg_blocks_per_token(kMax2) == 2u);
    CHECK(k_p2p::p2p_hc_write_norm_1wg_blocks_per_token(kMax2 + 1u) == (kMax2 < kMaxT ? 1u : 0u));
    CHECK(k_p2p::p2p_hc_write_norm_1wg_blocks_per_token(kMaxT) == (kMaxT <= kMax2 ? 2u : 1u));
    CHECK(k_p2p::p2p_hc_write_norm_1wg_blocks_per_token(kMaxT + 1u) == 0u);
    k_p2p::p2p_set_1wg_override_for_test(-1);
    k_p2p::p2p_set_spin_sleep_override_for_test(1);
    CHECK(k_p2p::p2p_spin_sleep() == 1u);
    k_p2p::p2p_set_spin_sleep_override_for_test(0);
    CHECK(k_p2p::p2p_spin_sleep() == 0u);
    k_p2p::p2p_set_spin_sleep_override_for_test(-1);

    struct Case {
        uint32_t              T = 0;
        std::vector<float>    x0, x1;
        std::vector<uint16_t> h;
        std::vector<float>    inj;
    };
    const auto make_case = [&](uint32_t T, bool loopback) {
        Case c;
        c.T  = T;
        c.x0.resize(size_t(T) * H);
        for (auto& v : c.x0) v = static_cast<float>(r.gauss() * 1.5);
        c.x0[0] = -0.0f;
        if (loopback) {
            c.x1 = c.x0;
        } else {
            c.x1.resize(size_t(T) * H);
            for (auto& v : c.x1) v = static_cast<float>(r.gauss() * 1.5);
        }
        c.h = rand_bf16(r, size_t(T) * K, 1.0);
        c.inj.resize(size_t(T) * HC);
        for (auto& v : c.inj) v = static_cast<float>(0.1 + 1.8 * r.uni());
        return c;
    };
    const auto bits_eq = [](const void* a, const void* b, size_t bytes) { return std::memcmp(a, b, bytes) == 0; };
    const auto err_word = [&](HipStream& st, const k_p2p::P2PAllReduceState& s) {
        uint32_t e = 0xFFFFFFFFu;
        CHECK_OK(k_p2p::p2p_allreduce_read_error(st, s, &e));
        return e;
    };

    // Per-rank device buffers of one launch.
    struct RankDev {
        DeviceBuffer x, inj, h_ref, h_1wg, hn_1wg, ws;
    };
    const auto make_rank = [&](const Case& c, int rank) {
        RankDev d;
        d.x      = dup(rank == 0 ? c.x0 : c.x1);
        d.inj    = dup(c.inj);
        d.h_ref  = dup(c.h);
        d.h_1wg  = dup(c.h);
        d.hn_1wg = dalloc(uint64_t(c.T) * K * 4u);
        d.ws     = dalloc(hc_workspace_bytes(c.T, H, HC, LR));
        return d;
    };
    const auto ref_args = [&](RankDev& d, uint32_t T, bool rnd, bool wire) {
        k_p2p::P2PAllReduceHcWriteArgs a;
        a.input      = d.x.view();
        a.h          = d.h_ref.view();
        a.inj        = d.inj.view();
        a.num_tokens = T;
        a.hidden     = H;
        a.hc         = HC;
        a.round_bf16 = rnd;
        a.wire_bf16  = wire;
        return a;
    };
    const auto fused_args = [&](RankDev& d, uint32_t T, bool rnd, bool wire) {
        k_p2p::P2PHcWriteNormArgs a;
        a.input      = d.x.view();
        a.h          = d.h_1wg.view();
        a.inj        = d.inj.view();
        a.norm_w     = dnw.view();
        a.hn         = d.hn_1wg.view();
        a.num_tokens = T;
        a.hidden     = H;
        a.hc         = HC;
        a.eps        = kQ4RmsEps;
        a.round_bf16 = rnd;
        a.wire_bf16  = wire;
        return a;
    };
    // 0-bit-diff of one rank's 1wg h' / hn vs its reference h' (vec8) / hn (k_hc_norm_w32_x at ws + 0).
    const auto compare = [&](const RankDev& d, uint32_t T, std::vector<uint16_t>* h_out, std::vector<float>* hn_out) {
        const size_t n   = size_t(T) * K;
        const auto   hr  = dl<uint16_t>(d.h_ref.view(), n);
        const auto   hf  = dl<uint16_t>(d.h_1wg.view(), n);
        const auto   nr  = dl<float>(d.ws.view(0, n * 4u), n);
        const auto   nf  = dl<float>(d.hn_1wg.view(), n);
        size_t       bad = 0;
        for (size_t i = 0; i < n; ++i) {
            uint32_t ua = 0, ub = 0;
            std::memcpy(&ua, &nr[i], 4);
            std::memcpy(&ub, &nf[i], 4);
            bad += (ua != ub) ? 1u : 0u;
        }
        const bool h_ok = bits_eq(hr.data(), hf.data(), n * 2u);
        if (!h_ok || bad != 0u) {
            std::fprintf(stderr, "  1wg T=%u: h' %s, hn bit-diff elems %zu / %zu\n", T, h_ok ? "bit-exact" : "MISMATCH",
                         bad, n);
        }
        if (h_out != nullptr) *h_out = hf;
        if (hn_out != nullptr) *hn_out = nf;
        return h_ok && bad == 0u;
    };
    // Mode-2 outputs vs the same case's mode-1 outputs (bitwise).
    const auto same_as_mode1 = [&](const std::vector<uint16_t>& h2, const std::vector<float>& n2,
                                   const std::vector<uint16_t>& h1, const std::vector<float>& n1) {
        return h2.size() == h1.size() && n2.size() == n1.size() && !h1.empty() && h2 == h1 &&
               bits_eq(n2.data(), n1.data(), n1.size() * 4u);
    };

    // ------------------------------------------------------------------------------------------------------------
    // 1. loopback, rank 0 and rank 1, nb = 1 and nb = 8, T = 1..16 x wire x round x mode {1, 2}
    // ------------------------------------------------------------------------------------------------------------
    for (const int rank : {0, 1}) {
        for (const uint32_t nb : {1u, 8u}) {
            k_p2p::P2PAllReduceState st;
            CHECK_OK(k_p2p::p2p_allreduce_create(*gpu.dev, rank, slot, nb, &st));
            st.spin_limit = 4000000u;
            CHECK_OK(k_p2p::p2p_allreduce_connect_loopback(st));
            CHECK_OK(k_p2p::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
            size_t n_ok = 0, n_all = 0;
            for (uint32_t T = 1u; T <= kMaxT; ++T) {
                const Case c = make_case(T, true);
                k_p2p::p2p_set_spin_sleep_override_for_test(static_cast<int>(T & 1u));
                for (const bool wire : {false, true}) {
                    for (const bool rnd : {false, true}) {
                        std::vector<uint16_t> h_m1;
                        std::vector<float>    n_m1;
                        for (const int mode : {1, 2}) {
                            RankDev d = make_rank(c, rank);
                            sync();
                            CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write(*gpu.st, st, ref_args(d, T, rnd, wire)));
                            CHECK_OK(launch_hc_norm_w32_x(*gpu.st, hw, d.h_ref.view(), d.ws.view(), T, kQ4RmsEps));
                            k_p2p::p2p_set_1wg_override_for_test(mode);
                            CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write_norm(*gpu.st, st, fused_args(d, T, rnd, wire)));
                            k_p2p::p2p_set_1wg_override_for_test(-1);
                            sync();
                            std::vector<uint16_t> hm;
                            std::vector<float>    nm;
                            bool                  ok = compare(d, T, &hm, &nm);
                            if (mode == 1) {
                                h_m1 = hm;
                                n_m1 = nm;
                            } else {
                                ok = same_as_mode1(hm, nm, h_m1, n_m1) && ok;
                            }
                            if (!ok) {
                                std::fprintf(stderr, "  FAIL p15 1wg loopback rank=%d nb=%u mode=%d T=%u%s%s\n", rank, nb,
                                             mode, T, wire ? " wire_bf16" : " wire_f32", rnd ? " round" : " exact");
                            }
                            n_ok += ok ? 1u : 0u;
                            ++n_all;
                        }
                    }
                }
            }
            k_p2p::p2p_set_spin_sleep_override_for_test(-1);
            const uint32_t e = err_word(*gpu.st, st);
            CHECK(e == 0u);
            CHECK(n_ok == n_all);
            std::printf("  %s   p15 1wg loopback rank=%d nb=%u: h' + hn 0-bit-diff vs vec8 + k_hc_norm_w32_x (and mode 2 "
                        "== mode 1) in %zu / %zu cases (T=1..16 x wire x round x mode{1,2}), err=%u\n",
                        (n_ok == n_all && e == 0u) ? "ok" : "FAIL", rank, nb, n_ok, n_all, e);
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // 2. two ranks on one GPU (distinct partials), rank 0 on the compute stream, rank 1 on the transfer stream
    // ------------------------------------------------------------------------------------------------------------
    HipStream& st0 = *gpu.st;
    HipStream& st1 = gpu.dev->transfer_stream();
    bool       serialized = false;
    for (const uint32_t nb : {1u, 8u}) {
        if (serialized) break;
        k_p2p::P2PAllReduceState s0, s1;
        CHECK_OK(k_p2p::p2p_allreduce_create(*gpu.dev, 0, slot, nb, &s0));
        CHECK_OK(k_p2p::p2p_allreduce_create(*gpu.dev, 1, slot, nb, &s1));
        CHECK_OK(k_p2p::p2p_allreduce_connect(s0, s1));
        s0.spin_limit = 4000000u;
        s1.spin_limit = 4000000u;
        CHECK_OK(k_p2p::p2p_allreduce_reset(st0, s0, st1, s1));
        size_t n_ok = 0, n_all = 0;
        for (const uint32_t T : {1u, 2u, 4u, 8u, 9u, 16u}) {
            if (serialized) break;
            const Case c = make_case(T, false);
            for (const bool wire : {false, true}) {
                if (serialized) break;
                for (const bool rnd : {false, true}) {
                    if (serialized) break;
                    std::vector<uint16_t> h_m1;
                    std::vector<float>    n_m1;
                    for (const int mode : {1, 2}) {
                        RankDev d0 = make_rank(c, 0);
                        RankDev d1 = make_rank(c, 1);
                        sync();
                        // Reference collective (main channel) on both ranks, then rank 0's k_hc_norm_w32_x and rank 1's.
                        CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write(st0, s0, ref_args(d0, T, rnd, wire)));
                        CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write(st1, s1, ref_args(d1, T, rnd, wire)));
                        CHECK_OK(launch_hc_norm_w32_x(st0, hw, d0.h_ref.view(), d0.ws.view(), T, kQ4RmsEps));
                        CHECK_OK(launch_hc_norm_w32_x(st1, hw, d1.h_ref.view(), d1.ws.view(), T, kQ4RmsEps));
                        // 1wg collective (1wg channel) on both ranks, same mode on both (required by the protocol).
                        k_p2p::p2p_set_1wg_override_for_test(mode);
                        CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write_norm(st0, s0, fused_args(d0, T, rnd, wire)));
                        CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write_norm(st1, s1, fused_args(d1, T, rnd, wire)));
                        k_p2p::p2p_set_1wg_override_for_test(-1);
                        CHECK_OK(st0.synchronize());
                        CHECK_OK(st1.synchronize());
                        const uint32_t e0 = err_word(st0, s0);
                        const uint32_t e1 = err_word(st1, s1);
                        if (e0 == k_p2p::kP2PErrSpinTimeout && e1 == 0u) {
                            std::printf("  [WARN] p15 two-rank: streams serialized on one GPU (rank 0 timed out, rank 1 "
                                        "completed); single-GPU two-rank 1wg coverage skipped\n");
                            CHECK_OK(k_p2p::p2p_allreduce_reset(st0, s0, st1, s1));
                            serialized = true;
                            break;
                        }
                        CHECK(e0 == 0u && e1 == 0u);
                        std::vector<uint16_t> h0, h1;
                        std::vector<float>    n0, n1;
                        bool ok = compare(d0, T, &h0, &n0);
                        ok      = compare(d1, T, &h1, &n1) && ok;
                        ok      = ok && h0 == h1 && bits_eq(n0.data(), n1.data(), n0.size() * 4u);
                        if (mode == 1) {
                            h_m1 = h0;
                            n_m1 = n0;
                        } else {
                            ok = same_as_mode1(h0, n0, h_m1, n_m1) && ok;
                        }
                        if (!ok) {
                            std::fprintf(stderr, "  FAIL p15 1wg two-rank nb=%u mode=%d T=%u%s%s\n", nb, mode, T,
                                         wire ? " wire_bf16" : " wire_f32", rnd ? " round" : " exact");
                        }
                        n_ok += ok ? 1u : 0u;
                        ++n_all;
                    }
                }
            }
        }
        if (!serialized) {
            CHECK(n_ok == n_all);
            std::printf("  %s   p15 1wg two-rank (one GPU) nb=%u: rank0 == rank1 == vec8 + k_hc_norm_w32_x (h' + hn), "
                        "mode 2 == mode 1, in %zu / %zu cases\n",
                        n_ok == n_all ? "ok" : "FAIL", nb, n_ok, n_all);
        }
    }
    k_p2p::p2p_set_1wg_override_for_test(-1);
    k_p2p::p2p_set_spin_sleep_override_for_test(-1);
    CHECK_OK(st1.synchronize());
}
