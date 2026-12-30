// models/qwen4/tests/test_q4_w10_prefill.inc -- Wave 10 GPU oracle tests for the Qwen4 prefill levers:
//   1. token-sliced Class F mHC (launch_hc_{write_read,collapse}_f_w10, BM = 32 and BM = 64 slices) 0-bit vs the unsliced call;
//   2. GDN W10 AUTO slice (2048 @ nv <= 16) 0-bit vs the 1024 AUTO slice (o and the final S);
//   3. 4K P2P pipe threshold override (loopback): predicate table and y_out 0-bit vs launch_p2p_allreduce_bulk_i8_out.
}  // namespace
#include "../kernels/qwen4_gdn.hpp"
#include "../kernels/qwen4_mhc.hpp"
namespace {
namespace w10_q4t {

namespace mq = ::magneto::qwen4;
namespace kp = ::magneto::k_p2p;

struct OverrideGuard {
    ~OverrideGuard() {
        mq::qwen4_set_w10_mhc_slice_override_for_test(-1, -1);
        mq::qwen4_gdn_set_w10_opt_override_for_test(-1);
        kp::set_p2p_pipe_mhc_4k_override(-1);
        kp::set_p2p_pipe_mhc_p21_override(-1);
        kp::p2p_set_prefill_mode_override_for_test(-1);
        kp::p2p_set_defer_prefill_w15_override_for_test(-1);
    }
};

inline void mhc_slices() {
    using namespace ::magneto::qwen4;
    Rng          rg(0x10AC10ULL);
    const size_t H = kQ4Hidden, HC = kQ4HcCount, LR = kQ4HcLowrank, N = HC * H;
    auto         dnw = dup(uni_bf16(rg, N, -0.5, 1.0));
    auto         dwd = dup(rand_bf16(rg, LR * N, 3.0 / std::sqrt(static_cast<double>(N))));
    auto         dwu = dup(rand_bf16(rg, N * LR, 3.0 / std::sqrt(static_cast<double>(LR))));
    auto         dwi = dup(rand_bf16(rg, HC * N, 3.0 / std::sqrt(static_cast<double>(N))));
    auto dwd_i8 = dalloc(LR * N), dwd_s = dalloc(LR * 4u), dwu_i8 = dalloc(N * LR), dwu_s = dalloc(N * 4u);
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwd.view(), dwd_i8.view(), dwd_s.view(), uint32_t(LR), uint32_t(N)));
    CHECK_OK(launch_hc_quantize_i8(*gpu.st, dwu.view(), dwu_i8.view(), dwu_s.view(), uint32_t(N), uint32_t(LR)));
    sync();
    const HcWeights   hw{dnw.view(),    dwd.view(),   dwu.view(),  dwi.view(),  dwd_i8.view(), dwd_s.view(),
                       dwu_i8.view(), dwu_s.view(), uint32_t(H), uint32_t(HC), uint32_t(LR)};
    HipBlasLtContext& bl = gpu.dev->blaslt();

    struct Out {
        std::vector<uint16_t> h, x;
        std::vector<float>    inj, rinv, dws;
    };
    // T = 4096: two full slices; 4160: a 64-token tail slice; 4159: the tail merges into the previous slice.
    for (const uint32_t T : {4096u, 4159u, 4160u}) {
        const auto h0   = rand_bf16(rg, size_t(T) * N, 1.5);
        auto       inj0 = std::vector<float>(size_t(T) * HC);
        for (float& v : inj0) v = static_cast<float>(rg.uni() * 2.0);
        std::vector<float> y0(size_t(T) * H);
        for (float& v : y0) v = static_cast<float>(rg.gauss() * 0.75);
        auto           dy  = dup(y0);
        const uint64_t wsb = hc_class_f_workspace_bytes(T, uint32_t(H), uint32_t(HC), uint32_t(LR));

        // kind 0 = write_read_f, 1 = read_f (inj), 2 = mixer_f
        const auto run = [&](int kind, int slice, int bm) {
            auto dh = dup(h0), dinj = dup(inj0), dx = dalloc(size_t(T) * H * 2u), ws = dalloc(wsb);
            CHECK_OK(gpu.st->memset_async(dx.view(), 0xFF, uint64_t(T) * H * 2u));
            CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
            mq::qwen4_set_w10_mhc_slice_override_for_test(slice, bm);
            mq::qwen4_reset_w10_mhc_slice_launches_for_test();
            const DeviceView iv = dinj.view();
            if (kind == 0) {
                CHECK_OK(launch_hc_write_read_f_w10(*gpu.st, bl, hw, dh.view(), dy.view(), Q4DType::F32, iv, dx.view(),
                                                    ws.view(), T, kQ4RmsEps));
            } else {
                CHECK_OK(launch_hc_collapse_f_w10(*gpu.st, bl, hw, dh.view(), dx.view(), kind == 1 ? &iv : nullptr,
                                                  ws.view(), T, kQ4RmsEps));
            }
            sync();
            const uint64_t exp_slices = slice != 0 && T > uint32_t(slice) ? q4_w10_mhc_num_slices(T, uint32_t(slice)) : 0u;
            CHECK(mq::qwen4_w10_mhc_slice_launches_for_test() == exp_slices);
            const uint64_t rb = q4_align256(uint64_t(T) * 4u * sizeof(float));
            Out            o;
            o.h    = dl<uint16_t>(dh.view(), size_t(T) * N);
            o.x    = dl<uint16_t>(dx.view(), size_t(T) * H);
            o.inj  = dl<float>(dinj.view(), size_t(T) * HC);
            o.rinv = dl<float>(ws.view(0, uint64_t(T) * 16u), size_t(T) * 4u);
            o.dws  = dl<float>(ws.view(rb, uint64_t(T) * LR * 4u), size_t(T) * LR);
            return o;
        };
        const auto same = [](const auto& a, const auto& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
        };
        for (const int kind : {0, 1, 2}) {
            const Out ref = run(kind, 0, -1);
            for (const int slice : {1024, 2048}) {
                for (const int bm : {32, 64}) {
                    const Out  got = run(kind, slice, bm);
                    const bool ok  = same(got.h, ref.h) && same(got.x, ref.x) && same(got.inj, ref.inj) &&
                                    same(got.rinv, ref.rinv) && same(got.dws, ref.dws);
                    CHECK(ok);
                    std::printf("  w10 mHC kind=%d T=%u slice=%d bm=%d 0-bit: %s\n", kind, T, slice, bm, ok ? "PASS" : "FAIL");
                }
            }
        }
        mq::qwen4_set_w10_mhc_slice_override_for_test(-1, -1);
    }
}

inline void gdn_slice() {
    using namespace ::magneto::qwen4;
    if (std::getenv("MAGNETO_Q4_GDN_PREFILL_SUBCHUNK") != nullptr || std::getenv("MAGNETO_Q4_GDN_SCAN_P22") != nullptr) {
        std::printf("  w10 GDN slice: SKIP (explicit GDN slicing env set)\n");
        return;
    }
    Rng     rng(0x10AD11ULL);
    GdnDims d;
    d.num_k_heads          = 8u;
    d.num_v_heads          = 16u;
    d.qk_repeated_by_ratio = true;
    const size_t   nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
    const uint64_t rec = uint64_t(SZ) * 4u;
    for (const uint32_t T : {2048u, 4096u, 4160u}) {
        GdnIn in = gdn_gen(rng, T, d);
        p22w4_repeat_qk(in, T, d);
        GdnDev               dv = gdn_upload(in);
        std::vector<int32_t> so(T, -1);
        so[T - 1u]        = 1;  // record 1 = output state, record 0 = initial state
        auto           bt = make_batch({0, int32_t(T)}, {0}, so, iota_i(T), std::vector<int32_t>(T, 0));
        const uint64_t qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
        const uint64_t wsb = gdn_chunk64_workspace_bytes(T, d);
        std::vector<float> init(SZ);
        for (auto& x : init) x = static_cast<float>(rng.gauss() * 0.1);

        const auto run = [&](int w10, std::vector<uint16_t>& o, std::vector<float>& s, uint64_t& engaged) {
            auto dstate = dalloc(2u * rec), ws = dalloc(wsb), o_buf = dalloc(T * orow);
            upload_bytes(dstate.view(0, rec), init.data(), rec);
            const SlotStateView sv{dstate.view(), rec};
            mq::qwen4_gdn_set_w10_opt_override_for_test(w10);
            const uint64_t before = mq::qwen4_gdn_w10_engaged_for_test();
            CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, bt.b, d, dv.q.view(0, T * qrow), dv.k.view(0, T * qrow),
                                                dv.v.view(0, T * qrow), dv.beta.view(0, T * brow), dv.g.view(0, T * brow), sv,
                                                o_buf.view(), ws.view()));
            sync();
            engaged = mq::qwen4_gdn_w10_engaged_for_test() - before;
            o       = dl<uint16_t>(o_buf.view(), size_t(T) * ROW);
            s       = dl<float>(dstate.view(rec, rec), SZ);
        };
        std::vector<uint16_t> o0, o1;
        std::vector<float>    s0, s1;
        uint64_t              e0 = 0u, e1 = 0u;
        run(0, o0, s0, e0);
        run(1, o1, s1, e1);
        CHECK(e0 == 0u && e1 == 1u);
        const bool ok = o0.size() == o1.size() && std::memcmp(o0.data(), o1.data(), o0.size() * 2u) == 0 &&
                        std::memcmp(s0.data(), s1.data(), s0.size() * 4u) == 0;
        CHECK(ok);
        std::printf("  w10 GDN slice 2048 vs 1024 T=%u 0-bit o + S: %s\n", T, ok ? "PASS" : "FAIL");
    }
    mq::qwen4_gdn_set_w10_opt_override_for_test(-1);
}

inline void p2p_pipe_4k() {
    kp::p2p_set_prefill_mode_override_for_test(3);
    kp::p2p_set_defer_prefill_w15_override_for_test(1);
    kp::set_p2p_pipe_mhc_p21_override(1);
    Rng                rg(0x10A4BULL);
    constexpr uint32_t T  = 4096u;
    const uint32_t     PH = 2048u;
    kp::P2PAllReduceState st;
    CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, uint64_t(T) * PH * 4u, 8u, &st));
    st.spin_limit = 4000000u;
    CHECK_OK(kp::p2p_allreduce_connect_loopback(st));
    CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
    if (!st.pipe_connected) {
        std::printf("  w10 4K pipe: state has no symmetric pipe -> SKIP\n");
        return;
    }
    kp::set_p2p_pipe_mhc_4k_override(0);
    CHECK(kp::p2p_pipe_mhc_min_tokens() == kp::kP2PPipeMhcMinTokens);
    CHECK(!kp::p2p_bulk_i8_pipe_supported(*gpu.st, st, T, PH, true));
    kp::set_p2p_pipe_mhc_4k_override(1);
    CHECK(kp::p2p_pipe_mhc_min_tokens() == kp::kP2PPipeMhcMinTokens4K);
    CHECK(kp::p2p_bulk_i8_pipe_supported(*gpu.st, st, T, PH, true));
    CHECK(!kp::p2p_bulk_i8_pipe_supported(*gpu.st, st, T - 4u, PH, true));

    std::vector<float> xin(size_t(T) * PH);
    for (float& f : xin) f = static_cast<float>(rg.gauss() * 1.5);
    auto           din = dup(xin);
    const uint64_t yb  = uint64_t(T) * PH * 4u;
    auto           y_ref = dalloc(yb), y_pip = dalloc(yb);
    kp::P2PAllReduceBulkOutArgs a;
    a.input      = din.view();
    a.y_out      = y_ref.view();
    a.num_tokens = T;
    a.hidden     = PH;
    a.round_bf16 = false;
    CHECK_OK(kp::launch_p2p_allreduce_bulk_i8_out(*gpu.st, st, a));
    a.y_out          = y_pip.view();
    uint32_t covered = 0u;
    CHECK_OK(kp::launch_p2p_bulk_i8_out_pipe(*gpu.st, st, a, [&](uint32_t, uint32_t off, uint32_t cnt) {
        CHECK(off == covered);
        covered += cnt;
        return Status::Ok();
    }));
    sync();
    uint32_t err = 0u;
    CHECK_OK(kp::p2p_allreduce_read_error(*gpu.st, st, &err));
    CHECK(err == 0u && covered == T);
    const auto r = dl<uint8_t>(y_ref.view(), yb), p = dl<uint8_t>(y_pip.view(), yb);
    const bool ok = r.size() == p.size() && std::memcmp(r.data(), p.data(), r.size()) == 0;
    CHECK(ok);
    std::printf("  w10 4K pipe y_out vs bulk_i8_out 0-bit: %s\n", ok ? "PASS" : "FAIL");
}

}  // namespace w10_q4t

[[maybe_unused]] bool qwen4_q4_w10_prefill_gpu_test() {
    std::printf("[q4-w10] sliced mHC / GDN slice / 4K P2P pipe\n");
    const int                before = g_failures;
    w10_q4t::OverrideGuard   guard;
    w10_q4t::mhc_slices();
    w10_q4t::gdn_slice();
    w10_q4t::p2p_pipe_4k();
    return g_failures == before;
}
