// models/qwen4/tests/test_p14_w4.inc — [p14-w4] P2P AllReduce: single-block (512 T) path, fast spin, wire_bf16 for any T,
// and the fused hc_write + zero-centered RMSNorm launcher. GPU, single device (`p2p_allreduce_connect_loopback`).
//
// NOT a standalone TU: `#include` it from `test_qwen4_kernels_gpu.cpp` INSIDE the anonymous namespace, AFTER the harness
// helpers it uses (`gpu`, `dalloc`, `dup`, `dl`, `f2b`, `b2f`, `Rng`, `rand_bf16`, `check_bits`, `CHECK`, `CHECK_OK`,
// `sync`) and after `#include "p2p_allreduce.hpp"`. Then call `test_p14_w4_p2p();` from `main`.
//
// Loopback: the peer is the state itself, so y = x_rank0 + x_rank1 = x + x (wire_bf16: bf16(x) + bf16(x)).
//   1. launch_p2p_allreduce vs the scalar host reference (0-bit-diff), T in {1, 4, 8, 16} (+ an odd tail), every
//      dtype / residual combination, on a 1-block (512-thread) state AND a multi-block state, 3 calls each (both parities).
//   2. launch_p2p_allreduce_hc_write, wire_bf16 in {false, true} x round_bf16 in {false, true}, T in {1, 4, 8, 16}:
//      h' is 0-bit-diff vs the scalar host reference h' = bf16(bf16(h) + inj * y).
//   3. launch_p2p_allreduce_hc_write_norm vs launch_p2p_allreduce_hc_write + launch_zero_centered_rmsnorm
//      (weight_groups = hc): h' 0-bit-diff, hn max_abs < 1e-6 (the bit-exact count is printed); T in {1, 2, 4, 8, 16}.
//      Fused T in {1, 2, 4, 8, 16, 17, 24, 32} on the 1-block (512 T) and 8-block states (T > 8 on nb=1 exceeds 16384 elems).
//   4. optional `done_buf`: 256 B slice poisoned 0xFFFFFFFF (guard words around it), all 64 words 0u after the launch
//      (T = 1, 4, 8, both wires, both states); neighbours untouched.
//   5. argument validation (T > 32, hidden != 2048, hc != 4, small hn) and a clean error word.

void test_p14_w4_p2p() {
    std::printf("[p14-w4] P2P AllReduce single-block path + wire_bf16 + fused hc_write+RMSNorm (loopback)\n");
    constexpr uint32_t H = 2048u, HC = 4u, kMaxT = k_p2p::kP2PNormMaxTokens;  // 32
    const uint64_t     max_bytes = uint64_t(kMaxT) * H * 4u + 256u;
    Rng                r(14004);

    const auto make_state = [&](uint32_t nb, k_p2p::P2PAllReduceState* st) {
        CHECK_OK(k_p2p::p2p_allreduce_create(*gpu.dev, 0, max_bytes, nb, st));
        st->spin_limit = 4000000u;
        CHECK_OK(k_p2p::p2p_allreduce_connect_loopback(*st));
        CHECK_OK(k_p2p::p2p_allreduce_reset(*gpu.st, *st, *gpu.st, *st));
    };
    k_p2p::P2PAllReduceState st1, st8;
    make_state(1u, &st1);  // single 512-thread block (ar_tiny_ shape)
    make_state(8u, &st8);  // 8 x 256 threads
    struct NamedState {
        const char*                  name;
        k_p2p::P2PAllReduceState*    st;
    };
    const NamedState states[] = {{"nb=1", &st1}, {"nb=8", &st8}};

    const auto err_clean = [&](const NamedState& ns, const std::string& tag) {
        uint32_t e = 0xFFFFFFFFu;
        CHECK_OK(k_p2p::p2p_allreduce_read_error(*gpu.st, *ns.st, &e));
        if (e != 0u) std::fprintf(stderr, "p2p error word %u after %s\n", e, tag.c_str());
        CHECK(e == 0u);
    };

    // ------------------------------------------------------------------------------------------------------------
    // 1. generic AllReduce, all dtype / residual combinations, 0-bit-diff vs the scalar reference
    // ------------------------------------------------------------------------------------------------------------
    for (const NamedState& ns : states) {
        for (const uint32_t T : {1u, 4u, 8u, 16u}) {
            for (const uint32_t extra : {0u, 5u}) {
                const size_t n = size_t(T) * H + extra;
                for (const bool in_bf16 : {false, true}) {
                    for (const bool out_bf16 : {false, true}) {
                        for (const bool has_res : {false, true}) {
                            std::vector<float>    xf(n);
                            std::vector<uint16_t> xb(n), rb16(n);
                            std::vector<float>    rf(n);
                            for (size_t i = 0; i < n; ++i) {
                                xf[i]   = static_cast<float>(r.gauss() * 1.5);
                                xb[i]   = f2b(xf[i]);
                                rf[i]   = static_cast<float>(r.gauss());
                                rb16[i] = f2b(rf[i]);
                            }
                            xf[0] = -0.0f;
                            // Scalar reference.
                            std::vector<float> ref_f(n);
                            std::vector<uint16_t> ref_b(n);
                            for (size_t i = 0; i < n; ++i) {
                                const float x = in_bf16 ? b2f(xb[i]) : xf[i];
                                float       s = x + x;
                                if (has_res) s = s + (out_bf16 ? b2f(rb16[i]) : rf[i]);
                                ref_f[i] = s;
                                ref_b[i] = f2b(s);
                            }
                            DeviceBuffer din  = in_bf16 ? dup(xb) : dup(xf);
                            DeviceBuffer dres = has_res ? (out_bf16 ? dup(rb16) : dup(rf)) : DeviceBuffer();
                            DeviceBuffer dout = dalloc(n * (out_bf16 ? 2u : 4u) + 16u);
                            const std::string tag = std::string("p2p ar ") + ns.name + " T=" + std::to_string(T) +
                                                    (extra ? "+tail" : "") + (in_bf16 ? " inB" : " inF") +
                                                    (out_bf16 ? " outB" : " outF") + (has_res ? " res" : "");
                            for (int call = 0; call < 3; ++call) {  // both parities, repeated epochs
                                k_p2p::P2PAllReduceArgs a;
                                a.input     = din.view();
                                a.output    = dout.view();
                                if (has_res) a.residual = dres.view();
                                a.num_elems = n;
                                a.in_dtype  = in_bf16 ? k_p2p::P2PDType::BF16 : k_p2p::P2PDType::F32;
                                a.out_dtype = out_bf16 ? k_p2p::P2PDType::BF16 : k_p2p::P2PDType::F32;
                                CHECK_OK(k_p2p::launch_p2p_allreduce(*gpu.st, *ns.st, a));
                            }
                            sync();
                            if (out_bf16) {
                                const auto got = dl<uint16_t>(dout.view(), n);
                                check_bits(tag.c_str(), got.data(), ref_b.data(), n * 2u);
                            } else {
                                const auto got = dl<float>(dout.view(), n);
                                check_bits(tag.c_str(), got.data(), ref_f.data(), n * 4u);
                            }
                        }
                    }
                }
            }
        }
        err_clean(ns, "generic allreduce");
    }

    // ------------------------------------------------------------------------------------------------------------
    // 2. launch_p2p_allreduce_hc_write: wire_bf16 x round_bf16 x T, 0-bit-diff vs the scalar host reference
    // ------------------------------------------------------------------------------------------------------------
    const auto hc_upd = [](uint16_t hb, float w, float y) -> uint16_t {
        // bf16(bf16f(h) + (w * y)) with the product rounded to FP32 first (no contraction); the double steps are
        // exact (product) / innocuous (53 >= 2 * 24 + 2) double rounding.
        const float  pf  = static_cast<float>(static_cast<double>(w) * static_cast<double>(y));
        const double sum = static_cast<double>(b2f(hb)) + static_cast<double>(pf);
        return f2b(static_cast<float>(sum));
    };
    for (const NamedState& ns : states) {
        for (const uint32_t T : {1u, 4u, 8u, 16u}) {
            const size_t       n = size_t(T) * H;
            std::vector<float> xin(n);
            for (auto& v : xin) v = static_cast<float>(r.gauss() * 1.5);
            xin[0] = -0.0f;
            const auto         h_init = rand_bf16(r, size_t(T) * HC * H, 1.0);
            std::vector<float> inj(size_t(T) * HC);
            for (auto& v : inj) v = static_cast<float>(0.1 + 1.8 * r.uni());
            auto din = dup(xin), dinj = dup(inj);
            for (const bool wire : {false, true}) {
                for (const bool rnd : {false, true}) {
                    std::vector<uint16_t> href = h_init;
                    for (size_t t = 0; t < T; ++t) {
                        for (size_t c = 0; c < H; ++c) {
                            const float x = wire ? b2f(f2b(xin[t * H + c])) : xin[t * H + c];
                            float       y = x + x;
                            if (rnd) y = b2f(f2b(y));
                            for (size_t s = 0; s < HC; ++s) {
                                uint16_t& hb = href[(t * HC + s) * H + c];
                                hb           = hc_upd(hb, inj[t * HC + s], y);
                            }
                        }
                    }
                    auto h_dev = dup(h_init);
                    for (int call = 0; call < 2; ++call) {
                        if (call == 1) h_dev = dup(h_init);  // second epoch, other parity, same inputs
                        k_p2p::P2PAllReduceHcWriteArgs fa;
                        fa.input = din.view(); fa.h = h_dev.view(); fa.inj = dinj.view();
                        fa.num_tokens = T; fa.hidden = H; fa.hc = HC; fa.round_bf16 = rnd; fa.wire_bf16 = wire;
                        CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write(*gpu.st, *ns.st, fa));
                        sync();
                        const auto hg = dl<uint16_t>(h_dev.view(), href.size());
                        const std::string tag = std::string("p2p hc_write ") + ns.name + " T=" + std::to_string(T) +
                                                (wire ? " wire_bf16" : " wire_f32") + (rnd ? " round" : " exact") +
                                                " call" + std::to_string(call);
                        check_bits(tag.c_str(), hg.data(), href.data(), href.size() * 2u);
                    }
                }
            }
        }
        err_clean(ns, "hc_write");
    }

    // ------------------------------------------------------------------------------------------------------------
    // 3. fused hc_write + RMSNorm vs hc_write + launch_zero_centered_rmsnorm
    // ------------------------------------------------------------------------------------------------------------
    const auto norm_w = rand_bf16(r, size_t(HC) * H, 0.3);
    auto       dnw    = dup(norm_w);
    for (const NamedState& ns : states) {
        for (const uint32_t T : {1u, 2u, 4u, 8u, 16u, 17u, 24u, 32u}) {
            const size_t       n = size_t(T) * H;
            std::vector<float> xin(n);
            for (auto& v : xin) v = static_cast<float>(r.gauss() * 1.5);
            xin[0] = -0.0f;
            const auto         h_init = rand_bf16(r, size_t(T) * HC * H, 1.0);
            std::vector<float> inj(size_t(T) * HC);
            for (auto& v : inj) v = static_cast<float>(0.1 + 1.8 * r.uni());
            auto din = dup(xin), dinj = dup(inj);
            for (const bool wire : {false, true}) {
                for (const bool rnd : {false, true}) {
                    const std::string tag = std::string("p2p fused ") + ns.name + " T=" + std::to_string(T) +
                                            (wire ? " wire_bf16" : " wire_f32") + (rnd ? " round" : " exact");
                    for (int call = 0; call < 2; ++call) {  // both parities
                        auto h_ref = dup(h_init);
                        auto h_fus = dup(h_init);
                        auto hn_ref = dalloc(size_t(T) * HC * H * 4u);
                        auto hn_fus = dalloc(size_t(T) * HC * H * 4u);

                        k_p2p::P2PAllReduceHcWriteArgs ra;
                        ra.input = din.view(); ra.h = h_ref.view(); ra.inj = dinj.view();
                        ra.num_tokens = T; ra.hidden = H; ra.hc = HC; ra.round_bf16 = rnd; ra.wire_bf16 = wire;
                        CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write(*gpu.st, *ns.st, ra));
                        CHECK_OK(launch_zero_centered_rmsnorm(*gpu.st, h_ref.view(), Q4DType::BF16, dnw.view(),
                                                              hn_ref.view(), Q4DType::F32, T * HC, H, 1e-6f, HC));

                        k_p2p::P2PHcWriteNormArgs fa;
                        fa.input = din.view(); fa.h = h_fus.view(); fa.inj = dinj.view(); fa.norm_w = dnw.view();
                        fa.hn = hn_fus.view(); fa.num_tokens = T; fa.hidden = H; fa.hc = HC; fa.eps = 1e-6f;
                        fa.round_bf16 = rnd; fa.wire_bf16 = wire;
                        CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write_norm(*gpu.st, *ns.st, fa));
                        sync();

                        const size_t nh = size_t(T) * HC * H;
                        const auto   hr = dl<uint16_t>(h_ref.view(), nh);
                        const auto   hf = dl<uint16_t>(h_fus.view(), nh);
                        check_bits((tag + " h").c_str(), hf.data(), hr.data(), nh * 2u);
                        const auto nr = dl<float>(hn_ref.view(), nh);
                        const auto nf = dl<float>(hn_fus.view(), nh);
                        double     max_abs = 0.0;
                        size_t     bit_diff = 0;
                        for (size_t i = 0; i < nh; ++i) {
                            max_abs = std::max(max_abs, std::fabs(static_cast<double>(nr[i]) - static_cast<double>(nf[i])));
                            uint32_t ua = 0, ub = 0;
                            std::memcpy(&ua, &nr[i], 4);
                            std::memcpy(&ub, &nf[i], 4);
                            bit_diff += (ua != ub) ? 1u : 0u;
                        }
                        CHECK(max_abs < 1e-6);
                        if (call == 0) {
                            std::printf("  %s: hn max_abs=%.3g bit-diff elems=%zu / %zu\n", tag.c_str(), max_abs, bit_diff, nh);
                        }
                    }
                }
            }
        }
        err_clean(ns, "fused hc_write_norm");
    }

    // ------------------------------------------------------------------------------------------------------------
    // 4. optional done_buf: poisoned 0xFFFFFFFF before the launch, all 64 words 0u after it (no other writer)
    // ------------------------------------------------------------------------------------------------------------
    for (const NamedState& ns : states) {
        for (const uint32_t T : {1u, 4u, 8u}) {
            for (const bool wire : {false, true}) {
                const size_t       n = size_t(T) * H;
                std::vector<float> xin(n);
                for (auto& v : xin) v = static_cast<float>(r.gauss());
                const auto         h_init = rand_bf16(r, size_t(T) * HC * H, 1.0);
                std::vector<float> inj(size_t(T) * HC, 1.0f);
                auto din = dup(xin), dinj = dup(inj), dh = dup(h_init);
                auto dhn = dalloc(size_t(T) * HC * H * 4u);
                // A poisoned 256 B slice with 256 B guard words on each side: only [256, 512) may change.
                const std::vector<uint32_t> poison(192u, 0xFFFFFFFFu);
                auto ddone = dup(poison);
                k_p2p::P2PHcWriteNormArgs fa;
                fa.input = din.view(); fa.h = dh.view(); fa.inj = dinj.view(); fa.norm_w = dnw.view();
                fa.hn = dhn.view(); fa.num_tokens = T; fa.wire_bf16 = wire;
                fa.done_buf = static_cast<uint8_t*>(ddone.view().dev_ptr) + 256u;
                CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write_norm(*gpu.st, *ns.st, fa));
                sync();
                const auto d = dl<uint32_t>(ddone.view(), poison.size());
                bool       lo_ok = true, mid_ok = true, hi_ok = true;
                for (size_t i = 0; i < 64u; ++i) lo_ok = lo_ok && (d[i] == 0xFFFFFFFFu);
                for (size_t i = 64u; i < 128u; ++i) mid_ok = mid_ok && (d[i] == 0u);
                for (size_t i = 128u; i < 192u; ++i) hi_ok = hi_ok && (d[i] == 0xFFFFFFFFu);
                const std::string tag = std::string("p2p done_buf ") + ns.name + " T=" + std::to_string(T) +
                                        (wire ? " wire_bf16" : " wire_f32");
                if (!mid_ok) std::fprintf(stderr, "%s: done[] not zeroed\n", tag.c_str());
                CHECK(mid_ok);
                CHECK(lo_ok && hi_ok);  // neighbours untouched
            }
        }
        err_clean(ns, "done_buf");
    }

    // ------------------------------------------------------------------------------------------------------------
    // 5. argument validation (must not advance any epoch)
    // ------------------------------------------------------------------------------------------------------------
    {
        auto din  = dalloc(size_t(kMaxT + 1u) * H * 4u);
        auto dh   = dalloc(size_t(kMaxT + 1u) * HC * H * 2u);
        auto dinj = dalloc(size_t(kMaxT + 1u) * HC * 4u);
        auto dnw2 = dalloc(size_t(HC) * H * 2u);
        auto dhn  = dalloc(size_t(kMaxT + 1u) * HC * H * 4u);
        k_p2p::P2PHcWriteNormArgs fa;
        fa.input = din.view(); fa.h = dh.view(); fa.inj = dinj.view(); fa.norm_w = dnw2.view(); fa.hn = dhn.view();
        fa.num_tokens = kMaxT + 1u;
        CHECK(!k_p2p::launch_p2p_allreduce_hc_write_norm(*gpu.st, st8, fa).ok());  // T > 16
        fa.num_tokens = 2u;
        fa.hidden     = 1024u;
        CHECK(!k_p2p::launch_p2p_allreduce_hc_write_norm(*gpu.st, st8, fa).ok());  // hidden != 2048
        fa.hidden = H;
        fa.hc     = 2u;
        CHECK(!k_p2p::launch_p2p_allreduce_hc_write_norm(*gpu.st, st8, fa).ok());  // hc != 4
        fa.hc         = HC;
        fa.hn         = dhn.view(0, 16u);
        CHECK(!k_p2p::launch_p2p_allreduce_hc_write_norm(*gpu.st, st8, fa).ok());  // hn too small
        fa.hn         = dhn.view();
        fa.num_tokens = 0u;
        CHECK_OK(k_p2p::launch_p2p_allreduce_hc_write_norm(*gpu.st, st8, fa));     // symmetric no-op
        sync();
    }
    for (const NamedState& ns : states) err_clean(ns, "validation");
}
