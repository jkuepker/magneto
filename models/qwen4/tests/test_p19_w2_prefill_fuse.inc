// models/qwen4/tests/test_p19_w2_prefill_fuse.inc -- [p19-w2] exact F32 bulk P2P hc_write (MAGNETO_Q4_P2P_BULK_ATTN_P19) and the GDN 1024-token
// prefill sub-chunk default (MAGNETO_Q4_GDN_SUBCHUNK_P19): GPU unit + HipGraph replay + 0-bit-diff tests.
//
// NOT a standalone TU and it #includes nothing. Include it INSIDE `test_qwen4_kernels_gpu.cpp`'s anonymous namespace AFTER
// `test_p15_w3.inc` (GDN helpers gdn_gen / gdn_upload / make_batch / iota_i) and `test_p18_w4_p2p_ple.inc` (it needs the same
// harness: gpu, dalloc, dup, dl, upload_bytes, f2b, b2f, Rng, rand_bf16, sync, CHECK, CHECK_OK, `#include "p2p_allreduce.hpp"`), e.g.
// right after `#include "test_p18_w2_fuse.inc"`:
//         #include "test_p19_w2_prefill_fuse.inc"
// and call `test_p19_w2_prefill_fuse_gpu();` from main() after `test_p18_w2_fuse();`. (The .cpp is not owned by this wave: the two lines
// above are the only wiring needed; no forward declarations, the GDN hooks live in qwen4_kernels.hpp.)
//
// NOT IMPLEMENTED in this wave (and therefore NOT tested here): MAGNETO_Q4_GQA_SPARSE_P19, MAGNETO_Q4_GDN_PF_P19 (prep / scan kernel
// bodies) and MAGNETO_Q4_MHC_WMMA_DEC_P19 -- see the wave hand-off notes.
//
// BULK (loopback, rank 0 and rank 1; the peer of the state is the state itself so y = x + x):
//   * `p2p_hc_write_bulk_f32_supported` truth table: on for T >= 512 (hidden 2048, !wire_bf16, bulk channel, eager); off for T = 511, for
//     wire_bf16 calls, for hidden % 8 != 0, for payloads > slot_bytes, for a stream under HipGraph capture and with the knob off.
//   * eager F32-wire `launch_p2p_allreduce_hc_write` (round_bf16 false AND true) at T = 512 / 1024 with the knob ON takes the bulk channel
//     (the bulk call counter advances once per call, the main-channel seq word does NOT) and its h is byte-identical to (a) the host
//     reference, (b) the knob-OFF run (vec8 BAR-write kernel). The knob OFF run never touches the bulk counter.
//   * protocol interleave with NO reset: F32 bulk (T = 512) -> mode-3 wire_bf16 call (T = 256) -> F32 bulk (T = 1024) -> generic
//     main-channel AllReduce -> F32 bulk (T = 512): every F32 call's h exact, bulk counter == 4, error word clean.
//   * HipGraph: a T = 512 F32 call CAPTURED with the knob ON falls back to the vec8 kernel (predicate false under capture) and replays
//     4x with fresh x / h interleaved with eager bulk calls: every replay's h exact.
// GDN (MAGNETO_Q4_GDN_SUBCHUNK_P19): `qwen4_gdn_prefill_subchunk_for_test` = 1024 (P19 on) / 512 (off) / explicit values win (env unset);
//   T = 1100 and 2600 chunk64 prefill: o (bf16) and the final S bytes are identical for (P19 default 1024, P19 off 512, sub = 0, sub = 256).

[[maybe_unused]] void test_p19_w2_prefill_fuse_gpu() {
    namespace kp = k_p2p;
    std::printf("[p19-w2] exact F32 bulk P2P hc_write (BULK_ATTN_P19) + GDN 1024-token sub-chunk default (SUBCHUNK_P19)\n");
    constexpr uint32_t H = 2048u, HC = 4u;
    struct Guard {
        ~Guard() {
            kp::p2p_set_bulk_attn_p19_override_for_test(-1);
            kp::p2p_set_vec8_chunk_override_for_test(-1);
            kp::p2p_set_prefill_mode_override_for_test(-1);
            kp::p2p_set_bulk_opt_override_for_test(-1);
            kp::p2p_set_sdma_bulk_p17_override_for_test(-1);
            qwen4_gdn_set_subchunk_p19_override_for_test(-1);
            gdn_wmma_set_subchunk_override_for_test(-1);
        }
    } guard;

    // ======================================================================================== Part A: bulk F32 hc_write
    kp::p2p_set_prefill_mode_override_for_test(3);  // the bulk buffers are allocated only while the requested prefill mode >= 2
    kp::p2p_set_bulk_opt_override_for_test(0);      // legacy mode-3 sequence for the interleaved wire_bf16 call
    kp::p2p_set_sdma_bulk_p17_override_for_test(0);
    kp::p2p_set_vec8_chunk_override_for_test(0);    // the OFF reference is the single-slice vec8 kernel

    const auto hc_upd = [](uint16_t hb, float w, float y) -> uint16_t {
        const float  pf  = static_cast<float>(static_cast<double>(w) * static_cast<double>(y));
        const double sum = static_cast<double>(b2f(hb)) + static_cast<double>(pf);
        return f2b(static_cast<float>(sum));
    };
    const auto host_h = [&](const std::vector<float>& x, const std::vector<uint16_t>& h0, const std::vector<float>& inj, uint32_t T,
                            bool rnd) {
        std::vector<uint16_t> out = h0;
        for (size_t t = 0; t < T; ++t) {
            for (size_t c = 0; c < H; ++c) {
                float y = x[t * H + c] + x[t * H + c];
                if (rnd) y = b2f(f2b(y));
                for (size_t s = 0; s < HC; ++s) {
                    uint16_t& hb = out[(t * HC + s) * H + c];
                    hb           = hc_upd(hb, inj[t * HC + s], y);
                }
            }
        }
        return out;
    };

    constexpr uint32_t kTmax = 8192u;  // slot = 64 MiB: the production 8K prefill payload (no chunking: slot_bytes == max_tokens * H * 4)
    Rng                r(19002);
    for (const int rank : {0, 1}) {
        kp::P2PAllReduceState st;
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, rank, uint64_t(kTmax) * H * 4u, 8u, &st));
        st.spin_limit = 4000000u;
        CHECK_OK(kp::p2p_allreduce_connect_loopback(st));
        CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
        const std::string rk = std::string("rank=") + std::to_string(rank);
        const auto        err_clean = [&](const std::string& tag) {
            uint32_t e = 0xFFFFFFFFu;
            CHECK_OK(kp::p2p_allreduce_read_error(*gpu.st, st, &e));
            if (e != 0u) std::fprintf(stderr, "p2p error word %u after %s\n", e, tag.c_str());
            CHECK(e == 0u);
        };
        const auto bulk_counter = [&]() { return dl<uint64_t>(st.ctrl.view(kp::kP2PCtrlBulkOffset, 8u), 1)[0]; };
        const auto seq0         = [&]() { return dl<uint64_t>(st.ctrl.view(0, 8u), 1)[0]; };

        // ---- predicate truth table ----
        kp::p2p_set_bulk_attn_p19_override_for_test(1);
        CHECK(kp::p2p_bulk_attn_p19());
        CHECK(kp::p2p_hc_write_bulk_f32_supported(*gpu.st, st, kp::kP2PBulkF32MinTokens, H, false));
        CHECK(kp::p2p_hc_write_bulk_f32_supported(*gpu.st, st, kTmax, H, false));
        CHECK(!kp::p2p_hc_write_bulk_f32_supported(*gpu.st, st, kp::kP2PBulkF32MinTokens - 1u, H, false));  // below the threshold
        CHECK(!kp::p2p_hc_write_bulk_f32_supported(*gpu.st, st, 512u, H, true));                            // wire_bf16 keeps its wire
        CHECK(!kp::p2p_hc_write_bulk_f32_supported(*gpu.st, st, 512u, H + 4u, false));                      // hidden % 8 != 0
        CHECK(!kp::p2p_hc_write_bulk_f32_supported(*gpu.st, st, 2u * kTmax, H, false));                     // payload > slot_bytes
        {
            auto                          scratch = dalloc(256u);
            std::unique_ptr<HipGraphExec> gexec;
            CHECK_OK(gpu.st->begin_capture());
            const bool cap = kp::p2p_hc_write_bulk_f32_supported(*gpu.st, st, 512u, H, false);
            CHECK_OK(gpu.st->memset_async(scratch.view(), 0u, 256u));
            CHECK_OK(gpu.st->end_capture(&gexec));
            CHECK(!cap);  // never under capture
        }
        kp::p2p_set_bulk_attn_p19_override_for_test(0);
        CHECK(!kp::p2p_bulk_attn_p19());
        CHECK(!kp::p2p_hc_write_bulk_f32_supported(*gpu.st, st, 512u, H, false));
        kp::p2p_set_bulk_attn_p19_override_for_test(-1);

        struct In {
            std::vector<float>    x, inj;
            std::vector<uint16_t> h0;
            DeviceBuffer          dx, dinj;
        };
        const auto make_in = [&](uint32_t T) {
            In q;
            q.x.resize(size_t(T) * H);
            for (auto& v : q.x) v = static_cast<float>(r.gauss() * 1.5);
            q.x[0] = -0.0f;
            q.h0   = rand_bf16(r, size_t(T) * HC * H, 1.0);
            q.inj.resize(size_t(T) * HC);
            for (auto& v : q.inj) v = static_cast<float>(0.1 + 1.8 * r.uni());
            q.dx   = dup(q.x);
            q.dinj = dup(q.inj);
            return q;
        };
        const auto hc_write = [&](const In& q, const DeviceBuffer& dh, uint32_t T, bool rnd, bool wire) {
            kp::P2PAllReduceHcWriteArgs a;
            a.input      = q.dx.view();
            a.h          = dh.view();
            a.inj        = q.dinj.view();
            a.num_tokens = T;
            a.hidden     = H;
            a.hc         = HC;
            a.round_bf16 = rnd;
            a.wire_bf16  = wire;
            return kp::launch_p2p_allreduce_hc_write(*gpu.st, st, a);
        };

        // ---- knob ON vs OFF vs host reference, both round modes ----
        for (const bool rnd : {false, true}) {
            CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
            uint64_t calls = 0;
            for (const uint32_t T : {512u, 1024u, 512u}) {
                const In     q   = make_in(T);
                const auto   ref = host_h(q.x, q.h0, q.inj, T, rnd);
                const size_t nh  = size_t(T) * HC * H;
                auto         d_on = dup(q.h0), d_off = dup(q.h0);
                const uint64_t seq_before = seq0();
                kp::p2p_set_bulk_attn_p19_override_for_test(1);
                CHECK_OK(hc_write(q, d_on, T, rnd, false));
                ++calls;
                sync();
                CHECK(bulk_counter() == calls);      // the bulk channel ran
                CHECK(seq0() == seq_before);         // the main-channel epoch did NOT advance
                kp::p2p_set_bulk_attn_p19_override_for_test(0);
                CHECK_OK(hc_write(q, d_off, T, rnd, false));
                sync();
                CHECK(bulk_counter() == calls);      // OFF never touches the bulk counter
                CHECK(seq0() == seq_before + 1u);    // ... and the vec8 kernel advances the main-channel epoch
                kp::p2p_set_bulk_attn_p19_override_for_test(-1);
                const auto g_on = dl<uint16_t>(d_on.view(), nh), g_off = dl<uint16_t>(d_off.view(), nh);
                const bool ok_ref = std::memcmp(g_on.data(), ref.data(), nh * 2u) == 0;
                const bool ok_off = std::memcmp(g_on.data(), g_off.data(), nh * 2u) == 0;
                CHECK(ok_ref);
                CHECK(ok_off);
                err_clean(rk + " on/off");
                std::printf("  p19 bulk f32 %s T=%-4u %-5s: h == host ref %s, h == vec8 (knob off) %s\n", rk.c_str(), T,
                            rnd ? "round" : "exact", ok_ref ? "BITEXACT" : "MISMATCH", ok_off ? "BITEXACT" : "MISMATCH");
            }
        }

        // ---- T = 8192 (64 MiB F32 payload == slot_bytes): bulk ON vs the vec8 kernel, device bytes compared, both round modes ----
        for (const bool rnd : {false, true}) {
            CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
            const uint32_t T = kTmax;
            CHECK(kp::p2p_hc_write_bulk_f32_supported(*gpu.st, st, T, H, false));
            const In     q  = make_in(T);
            const size_t nh = size_t(T) * HC * H;
            auto         d_on = dup(q.h0), d_off = dup(q.h0);
            kp::p2p_set_bulk_attn_p19_override_for_test(1);
            CHECK_OK(hc_write(q, d_on, T, rnd, false));
            kp::p2p_set_bulk_attn_p19_override_for_test(0);
            CHECK_OK(hc_write(q, d_off, T, rnd, false));
            kp::p2p_set_bulk_attn_p19_override_for_test(-1);
            sync();
            CHECK(bulk_counter() == 1u);
            const auto g_on = dl<uint16_t>(d_on.view(), nh), g_off = dl<uint16_t>(d_off.view(), nh);
            const bool ok   = std::memcmp(g_on.data(), g_off.data(), nh * 2u) == 0;
            CHECK(ok);
            err_clean(rk + " T=8192");
            std::printf("  p19 bulk f32 %s T=8192 %-5s: bulk h == vec8 h %s\n", rk.c_str(), rnd ? "round" : "exact",
                        ok ? "BITEXACT" : "MISMATCH");
        }

        // ---- protocol interleave without reset: F32 bulk / mode-3 wire_bf16 / generic AllReduce ----
        {
            CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
            const uint64_t     n_ar = 5u * 2048u + 3u;
            std::vector<float> axv(n_ar);
            for (auto& v : axv) v = static_cast<float>(r.gauss());
            auto  dax = dup(axv);
            auto  dao = dalloc(n_ar * 2u);
            const In q512a = make_in(512u), q1024 = make_in(1024u), q512b = make_in(512u), q256 = make_in(256u);
            auto     h_a = dup(q512a.h0), h_b = dup(q1024.h0), h_c = dup(q512b.h0), h_w = dup(q256.h0);
            kp::p2p_set_bulk_attn_p19_override_for_test(1);
            CHECK_OK(hc_write(q512a, h_a, 512u, false, false));
            CHECK_OK(hc_write(q256, h_w, 256u, true, true));  // mode 3 INT8 wire: lossy, only its protocol side effects are checked
            CHECK_OK(hc_write(q1024, h_b, 1024u, true, false));
            kp::P2PAllReduceArgs aa;
            aa.input     = dax.view();
            aa.output    = dao.view();
            aa.num_elems = n_ar;
            aa.in_dtype  = kp::P2PDType::F32;
            aa.out_dtype = kp::P2PDType::BF16;
            CHECK_OK(kp::launch_p2p_allreduce(*gpu.st, st, aa));
            CHECK_OK(hc_write(q512b, h_c, 512u, false, false));
            kp::p2p_set_bulk_attn_p19_override_for_test(-1);
            sync();
            err_clean(rk + " interleave");
            CHECK(bulk_counter() == 4u);  // 3 F32 bulk calls + 1 mode-3 call, all on the shared bulk counter
            CHECK(seq0() == 1u);          // only the generic AllReduce advanced the main-channel epoch
            const auto chk = [&](const In& q, const DeviceBuffer& dh, uint32_t T, bool rnd) {
                const size_t nh = size_t(T) * HC * H;
                const auto   g  = dl<uint16_t>(dh.view(), nh);
                const auto   e  = host_h(q.x, q.h0, q.inj, T, rnd);
                return std::memcmp(g.data(), e.data(), nh * 2u) == 0;
            };
            const bool ok = chk(q512a, h_a, 512u, false) && chk(q1024, h_b, 1024u, true) && chk(q512b, h_c, 512u, false);
            CHECK(ok);
            std::printf("  p19 bulk f32 %s interleave (F32 / mode-3 / generic, no reset): F32 h exact %s, bulk counter 4, seq 1\n",
                        rk.c_str(), ok ? "BITEXACT" : "MISMATCH");
        }

        // ---- HipGraph: a captured T = 512 call falls back to vec8; replay x4 interleaved with eager bulk calls ----
        {
            CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
            const uint32_t T   = 512u;
            In             q   = make_in(T);
            auto           dh  = dup(q.h0);
            const In       qe  = make_in(T);
            auto           dhe = dup(qe.h0);
            kp::p2p_set_bulk_attn_p19_override_for_test(1);
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            CHECK_OK(hc_write(q, dh, T, false, false));
            CHECK_OK(gpu.st->end_capture(&exec));
            CHECK(exec != nullptr && exec->valid());
            if (exec != nullptr && exec->valid()) {
                bool ok = true;
                for (int rep = 0; rep < 4; ++rep) {
                    for (auto& v : q.x) v = static_cast<float>(r.gauss() * 1.5);
                    upload_bytes(q.dx.view(), q.x.data(), q.x.size() * 4u);
                    upload_bytes(dh.view(), q.h0.data(), q.h0.size() * 2u);
                    upload_bytes(dhe.view(), qe.h0.data(), qe.h0.size() * 2u);
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    CHECK_OK(hc_write(qe, dhe, T, false, false));  // eager call between replays: takes the bulk channel
                    sync();
                    const size_t nh = size_t(T) * HC * H;
                    const auto   g  = dl<uint16_t>(dh.view(), nh);
                    const auto   e  = host_h(q.x, q.h0, q.inj, T, false);
                    const auto   ge = dl<uint16_t>(dhe.view(), nh);
                    const auto   ee = host_h(qe.x, qe.h0, qe.inj, T, false);
                    ok              = ok && std::memcmp(g.data(), e.data(), nh * 2u) == 0 && std::memcmp(ge.data(), ee.data(), nh * 2u) == 0;
                }
                CHECK(ok);
                CHECK(bulk_counter() == 4u);  // only the 4 eager calls used the bulk channel; the replays used the vec8 kernel
                std::printf("  p19 bulk f32 %s graph replay x4 (+ eager bulk interleave): h exact %s\n", rk.c_str(),
                            ok ? "BITEXACT" : "MISMATCH");
            }
            kp::p2p_set_bulk_attn_p19_override_for_test(-1);
            err_clean(rk + " graph");
        }
    }
    kp::p2p_set_prefill_mode_override_for_test(-1);
    kp::p2p_set_bulk_opt_override_for_test(-1);
    kp::p2p_set_sdma_bulk_p17_override_for_test(-1);
    kp::p2p_set_vec8_chunk_override_for_test(-1);

    // ============================================================================================ Part B: GDN sub-chunk default
    {
        const char*  env_sub    = std::getenv("MAGNETO_Q4_GDN_PREFILL_SUBCHUNK");
        const bool   env_clean  = env_sub == nullptr || *env_sub == '\0';
        const char*  env_p19    = std::getenv("MAGNETO_Q4_GDN_SUBCHUNK_P19");
        const bool   p19_clean  = env_p19 == nullptr || *env_p19 == '\0';
        if (env_clean && p19_clean) {
            qwen4_gdn_set_subchunk_p19_override_for_test(-1);
            gdn_wmma_set_subchunk_override_for_test(-1);
            CHECK(qwen4_gdn_prefill_subchunk_for_test() == 1024u);  // production default
            qwen4_gdn_set_subchunk_p19_override_for_test(0);
            CHECK(qwen4_gdn_prefill_subchunk_for_test() == 512u);   // knob off: the pre-P19 default
            qwen4_gdn_set_subchunk_p19_override_for_test(1);
            CHECK(qwen4_gdn_prefill_subchunk_for_test() == 1024u);
            gdn_wmma_set_subchunk_override_for_test(256);           // explicit sizes always win
            CHECK(qwen4_gdn_prefill_subchunk_for_test() == 256u);
            gdn_wmma_set_subchunk_override_for_test(0);
            CHECK(qwen4_gdn_prefill_subchunk_for_test() == 0u);
            gdn_wmma_set_subchunk_override_for_test(-1);
            qwen4_gdn_set_subchunk_p19_override_for_test(-1);
        }

        Rng                r2(0x19C2ULL);
        const GdnDims      d{};
        const size_t       nv = d.num_v_heads, HD = d.head_dim, SZ = nv * HD * HD, ROW = nv * HD;
        const uint64_t     rec = static_cast<uint64_t>(SZ) * 4u;
        auto               dstate = dalloc(3u * rec);
        const SlotStateView sv{dstate.view(), rec};
        std::vector<float> init(SZ);
        for (auto& x : init) x = static_cast<float>(r2.gauss() * 0.1);
        upload_bytes(dstate.view(0, rec), init.data(), rec);

        for (const size_t T : {size_t(1100), size_t(2600)}) {
            GdnIn          in = gdn_gen(r2, T, d);
            const GdnDev   dv = gdn_upload(in);
            std::vector<int32_t> so(T, -1);
            so[T - 1u] = 1;
            auto             b    = make_batch({0, static_cast<int32_t>(T)}, {0}, so, iota_i(T), std::vector<int32_t>(T, 0));
            const uint64_t   qrow = ROW * 4u, brow = nv * 4u, orow = ROW * 2u;
            const uint64_t   wsb  = gdn_chunk64_workspace_bytes(static_cast<uint32_t>(T), d);
            auto             ws   = dalloc(wsb);
            auto             o    = dalloc(T * orow);
            struct Res {
                std::vector<uint16_t> o;
                std::vector<float>    s;
            };
            const auto run = [&](int p19, int sub) {
                CHECK_OK(gpu.st->memset_async(ws.view(), 0xFF, wsb));
                qwen4_gdn_set_subchunk_p19_override_for_test(p19);
                gdn_wmma_set_subchunk_override_for_test(sub);
                CHECK_OK(launch_gdn_chunk64_prefill(*gpu.st, b.b, d, dv.q.view(0, T * qrow), dv.k.view(0, T * qrow),
                                                    dv.v.view(0, T * qrow), dv.beta.view(0, T * brow), dv.g.view(0, T * brow), sv,
                                                    o.view(0, T * orow), ws.view(0, wsb)));
                sync();
                qwen4_gdn_set_subchunk_p19_override_for_test(-1);
                gdn_wmma_set_subchunk_override_for_test(-1);
                Res res;
                res.o = dl<uint16_t>(o.view(), T * ROW);
                res.s = dl<float>(dstate.view(rec, rec), SZ);
                return res;
            };
            const Res a  = run(1, -1);   // P19 default: 1024-token slices
            const Res b0 = run(0, -1);   // pre-P19 default: 512-token slices
            const Res c  = run(-1, 0);   // no sub-chunking
            const Res e  = run(1, 256);  // explicit small slices
            const auto same = [&](const Res& x, const Res& y) {
                return x.o.size() == y.o.size() && std::memcmp(x.o.data(), y.o.data(), x.o.size() * 2u) == 0 &&
                       std::memcmp(x.s.data(), y.s.data(), x.s.size() * 4u) == 0;
            };
            size_t nonfinite = 0;
            for (const uint16_t v : a.o) nonfinite += std::isfinite(b2f(v)) ? 0u : 1u;
            for (const float v : a.s) nonfinite += std::isfinite(v) ? 0u : 1u;
            const bool ok = same(a, b0) && same(a, c) && same(a, e) && nonfinite == 0u;
            CHECK(ok);
            std::printf("  p19 gdn subchunk T=%-4zu: o / S identical across sub = 1024 (P19) / 512 / 0 / 256: %s (nonfinite %zu)\n", T,
                        ok ? "BITEXACT" : "MISMATCH", nonfinite);
        }
    }
}
